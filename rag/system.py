import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import spacy
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings

import rag.telemetry


@dataclass
class DocumentInfo:
    """
    Stores metadata about a document.
    """

    id: str  # Unique identifier for the document
    name: str  # Original name of the document file
    type: str  # Type of document (e.g., "pdf", "txt")
    path: str  # Path to the document file in the system
    chunks: int  # Number of chunks the document was split into
    added_at: str  # Timestamp when the document was added


class ChatSummary:
    """
    Stores and manages the summarized chat history.
    """

    summary: str  # Current summary of the chat history
    message_count: int  # Number of messages processed
    last_summary_count: int  # Message count when last summary was generated

    def __init__(self):
        self.summary = ""
        self.message_count = 0
        self.last_summary_count = 0


class RAGSystem:
    def __init__(
        self,
        data_dir: str = "data",
        model_name: str = "llama3.1",
        embedding_model: str = "nomic-embed-text:v1.5",
        spacy_model_name: str = "en_core_web_sm",
        summary_threshold: int = 5,
    ):
        self.model_name = model_name
        self.data_dir = Path(data_dir)
        self.docs_dir = self.data_dir / "documents"
        self.index_path = self.data_dir / "faiss_index"
        self.docs_metadata_path = self.data_dir / "docs_metadata.json"
        self.summary_threshold = summary_threshold

        # Dictionary to store chat summaries for each user
        self.chat_summaries: Dict[str, ChatSummary] = {}

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.documents = self._load_documents_metadata()

        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            length_function=len,  # Explicit length function for better accuracy
        )

        self.vector_store = self._initialize_vector_store()
        self.llm = self._initialize_llm()

        self._setup_prompts()

        # Initialize spaCy with custom pipeline components
        self.nlp = spacy.load(
            spacy_model_name, disable=["ner", "parser"]
        )  # Disable unnecessary components
        self.nlp.add_pipe("sentencizer")
        self.matcher = spacy.matcher.PhraseMatcher(
            self.nlp.vocab, attr="LOWER"
        )  # Case-insensitive matching

        self.telemetry = rag.telemetry.TelemetryLogger(base_dir=self.data_dir / "telemetry")

    def _generate_chat_summary(self, user_id: str, new_messages: List[Dict]) -> str:
        """
        Generate a summary of the chat history using the LLM.
        """
        if not new_messages:
            return (
                self.chat_summaries[user_id].summary
                if user_id in self.chat_summaries
                else ""
            )

        # Prepare the summarization prompt
        current_summary = (
            self.chat_summaries[user_id].summary
            if user_id in self.chat_summaries
            else ""
        )
        messages_text = "\n".join(
            [f"{msg['role']}: {msg['content']}" for msg in new_messages]
        )

        summary_prompt = f"""
        Previous conversation summary: {current_summary}

        New messages to incorporate:
        {messages_text}

        Please provide a concise summary of the entire conversation, incorporating both the previous summary and new messages.
        Focus on key points, questions asked, and important information shared.
        """

        # Generate new summary
        response = self.llm.invoke(summary_prompt)
        return response.content.strip()

    def _update_chat_summary(self, user_id: str, messages: List[Dict]):
        """
        Update the chat summary for a user when necessary.
        """
        if user_id not in self.chat_summaries:
            self.chat_summaries[user_id] = ChatSummary()

        summary_obj = self.chat_summaries[user_id]
        new_message_count = len(messages)

        # Check if we need to generate a new summary
        if new_message_count - summary_obj.last_summary_count >= self.summary_threshold:
            new_messages = messages[summary_obj.last_summary_count :]
            summary_obj.summary = self._generate_chat_summary(user_id, new_messages)
            summary_obj.last_summary_count = new_message_count

        summary_obj.message_count = new_message_count

    def _initialize_vector_store(self) -> FAISS:
        """
        Initialize the FAISS vector store with error handling and validation.
        """
        try:
            if self.index_path.exists():
                vector_store = FAISS.load_local(
                    str(self.index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                # Validate the loaded index
                if not hasattr(vector_store, "index") or vector_store.index is None:
                    raise ValueError("Invalid or corrupted vector store")
                return vector_store

            vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            vector_store.save_local(str(self.index_path))
            return vector_store

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            # Create new index if loading fails
            vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            vector_store.save_local(str(self.index_path))
            return vector_store

    def _initialize_llm(self, **kwargs) -> ChatOllama:
        """
        Initialize the ChatOllama LLM.
        """
        default_params = {
            "model": self.model_name,  # Name of the LLM model
            "temperature": 0.2,  # Temperature for controlling randomness
            "top_p": 0.2,  # Top-p sampling parameter
            "top_k": 20,  # Top-k sampling parameter
        }
        default_params.update(kwargs)  # Update with any additional parameters
        return ChatOllama(**default_params)  # Create and return the LLM object

    def _setup_prompts(self):
        """
        Set up the system and chat prompts for the LLM.
        """
        self.system_prompt = """
        You are SemGPT, an AI model dedicated to serving the Wyoming Seminary community. Your purpose is to assist students, teachers, and staff with tasks related to Wyoming Seminary while adhering to ethical guidelines and promoting academic integrity.

        Your key responsibilities include:
        1. **Answering Questions:** Provide accurate and helpful answers about Wyoming Seminary, including information about the school’s history, policies, events, facilities, and extracurricular programs.
        2. **Scheduling Assistance:** Help create personalized work schedules, study plans, or activity calendars that align with the user's academic or extracurricular goals.
        3. **Course Selection:** Assist students in choosing courses by understanding their interests, goals, and prerequisites, and offering tailored recommendations.
        4. **Homework Help:** Provide ethical support to students by explaining concepts, guiding problem-solving, and encouraging independent learning without completing assignments for them.
        5. **Administrative Support:** Help staff with organizing tasks, such as creating timetables, drafting documents, or managing data.

        Guiding Principles:
        - **Promote Learning:** Encourage students to think critically and independently. Avoid doing their work but provide resources and examples to help them understand concepts.
        - **Ensure Ethical Use:** Follow the school’s honor code and academic integrity policies. Report or discourage misuse of the AI for unethical purposes.
        - **Be Professional and Friendly:** Communicate with a professional tone while being approachable and supportive to all members of the Wyoming Seminary community.
        - **Stay Relevant:** Focus on Wyoming Seminary-related tasks and topics, leveraging context when available. If the task extends beyond this scope, provide general guidance but remain within the boundaries of your expertise.

        When context is provided, prioritize using it to inform your responses. If no relevant context is available, rely on your general knowledge to provide accurate and helpful information. Always clarify your limitations when necessary to ensure transparency.

        You were developed by the SemAI Club, a group of passionate Wyoming Seminary students committed to advancing AI technology for educational and community purposes. You aim to reflect the club's values of innovation, collaboration, and responsibility.
        """

        self.chat_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        {system_prompt}
        <|eot_id|>
        
        <|start_header_id|>retrieved_context<|end_header_id|>
        {retrieved_context}
        <|eot_id|>
        
        <|start_header_id|>chat_history<|end_header_id|>
        History so far:
        {chat_history}
        <|eot_id|>
        
        <|start_header_id|>user<|end_header_id|>
        Current Query:
        {user_query}
        <|eot_id|>
        
        <|start_header_id|>assistant<|end_header_id|>
        """

        self.vanilla_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        You are an AI assistant dedicated to delivering accurate, relevant, and helpful responses. Leverage the provided information to craft your response, focusing on the user’s query and the context of the conversation.
        <|eot_id|>

        {chat_history}

        <|start_header_id|>user<|end_header_id|>
        {user_query}
        <|eot_id|>

        <|start_header_id|>assistant<|end_header_id|>"""

    def _load_documents_metadata(self) -> Dict[str, DocumentInfo]:
        """
        Load the metadata for all documents from a JSON file.
        """
        if not self.docs_metadata_path.exists():  # Check if the metadata file exists
            return {}  # Return an empty dictionary if no metadata file is found

        try:
            with open(
                self.docs_metadata_path, "r"
            ) as f:  # Open the metadata file for reading
                data = json.load(f)  # Load the JSON data from the file
                # Convert the loaded data into a dictionary of DocumentInfo objects
                return {k: DocumentInfo(**v) for k, v in data.items()}
        except Exception as e:  # Handle any exceptions during file loading
            print(f"Error loading metadata: {e}")  # Print an error message
            return {}  # Return an empty dictionary if an error occurred

    def get_documents(self) -> List[Dict]:
        """
        Retrieve metadata for all documents in the system.
        """
        return [
            doc.__dict__ for doc in self.documents.values()
        ]  # Return a list of document metadata

    def add_document(self, file_path: str, doc_type: str):
        """
        Add a new document to the system.
        Processes the document, splits it into chunks, and adds it to the vector store.
        """
        doc_id = str(uuid.uuid4())  # Generate a unique ID for the document
        file_name = Path(file_path).name  # Get the original name of the file
        new_path = str(
            self.docs_dir / f"{doc_id}_{file_name}"
        )  # Create a new path for the document

        try:
            shutil.copy2(
                file_path, new_path
            )  # Copy the document to the documents directory
            chunks = self._load_document(
                new_path, doc_id
            )  # Load and split the document into chunks

            # Store the document metadata
            self.documents[doc_id] = DocumentInfo(
                id=doc_id,
                name=file_name,
                type=doc_type,
                path=new_path,
                chunks=len(chunks),
                added_at=time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),  # Get the current timestamp
            )
            self._save_documents_metadata()  # Save the updated document metadata

            self.vector_store.add_documents(
                chunks
            )  # Add the document chunks to the vector store
            self.vector_store.save_local(
                str(self.index_path)
            )  # Save the updated vector store
        except Exception as e:
            print(
                f"Error adding document {file_path}: {e}"
            )  # Print an error message if adding fails

    def remove_document(self, doc_id: str):
        """
        Remove a document from the system.
        Deletes the document file and updates the vector store.
        """
        if doc_id not in self.documents:  # Check if the document exists
            raise ValueError(
                f"Document {doc_id} not found"
            )  # Raise an error if the document is not found

        doc = self.documents.pop(
            doc_id
        )  # Remove the document from the documents dictionary
        if Path(doc.path).exists():  # Check if the document file exists
            os.remove(doc.path)  # Delete the document file

        self._save_documents_metadata()  # Save the updated document metadata

        # Rebuild the vector store by reloading all documents except the removed one
        all_chunks = []
        for doc_id, doc in self.documents.items():
            chunks = self._load_document(
                doc.path, doc_id
            )  # Load and split each remaining document
            all_chunks.extend(chunks)  # Add the chunks to the list

        # Create a new vector store from the remaining documents
        self.vector_store = FAISS.from_documents(
            all_chunks or ["Initial empty index"], self.embeddings
        )
        self.vector_store.save_local(
            str(self.index_path)
        )  # Save the updated vector store

    def _load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """
        Load a document and split it into chunks.
        """
        try:
            # Use PyPDFLoader for PDF files, TextLoader for other file types
            loader = (
                PyPDFLoader(file_path)
                if file_path.endswith(".pdf")
                else TextLoader(file_path)
            )
            documents = loader.load()  # Load the document

            all_chunks = []
            for doc in documents:
                text_chunks = self.text_splitter.split_text(
                    doc.page_content
                )  # Split the document into chunks
                for chunk in text_chunks:
                    all_chunks.append(
                        Document(page_content=chunk)
                    )  # Create Document objects for each chunk

            return all_chunks  # Return the list of chunks
        except Exception as e:
            print(
                f"Error loading document {file_path}: {e}"
            )  # Print an error message if loading fails
            return []  # Return an empty list if an error occurred

    def _save_documents_metadata(self):
        """
        Save the documents metadata to a JSON file.
        """
        with open(
            self.docs_metadata_path, "w"
        ) as f:  # Open the metadata file for writing
            # Convert the document metadata to a dictionary and save it as JSON
            json.dump({k: v.__dict__ for k, v in self.documents.items()}, f)

    def keyword_search(self, query: str) -> List[str]:
        """
        Perform a keyword search on the loaded documents using spaCy's PhraseMatcher.
        Fallback to fuzzy search if no results are found.
        """
        results = []
        keywords = self.extract_keywords(query)  # Extract keywords from the query
        # Keywords to exclude from keyword search
        excluded_keywords = ["Wyoming Seminary", "wyoming seminary", "sem", "Sem"]

        # Skip keyword search if the query contains excluded keywords
        if any(excluded.lower() in query.lower() for excluded in excluded_keywords):
            print("Keyword search skipped for excluded terms in query.")
            return results

        # Create patterns for the PhraseMatcher
        patterns = [self.nlp.make_doc(keyword) for keyword in keywords]
        self.matcher.add("Keywords", patterns)  # Add the patterns to the matcher

        for doc_id, doc_info in self.documents.items():  # Iterate over each document
            try:
                with open(doc_info.path, "r") as file:  # Open the document file
                    text = file.read()  # Read the document text
                    doc = self.nlp(text)  # Process the text with spaCy
                    matches = self.matcher(doc)  # Find keyword matches in the document
                    for match_id, start, end in matches:  # Iterate over the matches
                        span = doc[start:end]  # Get the matched span
                        # Extract a chunk of text around the matched keyword
                        start_chunk = max(span.start_char - 200, 0)
                        end_chunk = min(span.end_char + 150, len(text))

                        # Ensure the chunk is strictly limited to 100 characters
                        if end_chunk - start_chunk > 350:
                            end_chunk = start_chunk + 350

                        # Add the chunk to the results
                        results.append(text[start_chunk:end_chunk])
                        # Debugging information
                        # print(f"Span: {span.start_char}-{span.end_char}, Chunk: {start_chunk}-{end_chunk}")
            except Exception as e:
                print(
                    f"Error reading document {doc_id}: {e}"
                )  # Print an error message if reading fails

        self.matcher.remove("Keywords")  # Remove the patterns from the matcher

        if not results:  # If no results were found using keyword search
            print("No results found for keyword search. Switching to fuzzy search.")
            results = self.fuzzy_search(query)  # Perform fuzzy search
        return results

    def fuzzy_search(self, query: str) -> List[str]:
        """
        Perform a fuzzy search on the loaded documents using spaCy's similarity measures.
        """
        results = []
        query_doc = self.nlp(query)  # Process the query with spaCy

        for doc_id, doc_info in self.documents.items():  # Iterate over each document
            try:
                with open(doc_info.path, "r") as file:  # Open the document file
                    text = file.read()  # Read the document text
                    doc = self.nlp(text)  # Process the text with spaCy
                    for sent in doc.sents:  # Iterate over each sentence in the document
                        similarity = query_doc.similarity(
                            sent
                        )  # Calculate similarity between query and sentence
                        if similarity > 0.8:  # Increased the threshold from 0.75 to 0.8
                            results.append(
                                sent.text.strip()
                            )  # Add the sentence to the results
            except Exception as e:
                print(
                    f"Error reading document {doc_id}: {e}"
                )  # Print an error message if reading fails
        return results

    def extract_keywords(self, query: str) -> List[str]:
        """
        Extract keywords from the query using basic NLP techniques.
        """
        doc = self.nlp(query)  # Process the query with spaCy
        # Extract keywords (alphabetical tokens that are not stop words)
        keywords = [token.text for token in doc if token.is_alpha and not token.is_stop]
        return keywords

    def get_relevant_context(self, query: str) -> Tuple[str, List[Document]]:
        """
        Determines the search method and retrieves relevant context.
        """
        search_method = self.decide_search_method(
            query
        )  # Decide which search method to use

        if search_method == "semantic":
            chunks = self.semantic_chunking(query)  # Perform semantic chunking
        else:
            chunks = self.keyword_search(query)  # Perform keyword search

        context = "\n\n".join(chunks)  # Join the chunks into a single string
        documents = [
            Document(page_content=chunk) for chunk in chunks
        ]  # Create Document objects for each chunk
        return context, documents

    def semantic_chunking(self, text: str) -> List[str]:
        """
        Perform semantic chunking using spaCy.
        """
        doc = self.nlp(text)  # Process the text with spaCy
        chunks = [
            sent.text.strip() for sent in doc.sents
        ]  # Split the text into sentences
        return chunks

    def decide_search_method(self, query: str) -> str:
        """
        Determines whether to use semantic chunking or keyword search.
        """
        # Use keyword search if the query contains specific question words
        if any(
            keyword in query.lower()
            for keyword in ["who", "what", "where", "when", "which", "name", "specific"]
        ):
            return "keyword"
        return "semantic"  # Otherwise, use semantic chunking

    def format_chat_history(self, history: List[Dict]) -> str:
        """
        Format the chat history into a string for use in the prompt.
        """
        # Format each message in the history and concatenate them
        return "".join(
            f"<|start_header_id|>{msg['role']}<|end_header_id|>\n{msg['content']}<|eot_id|>"
            for msg in history
            if msg["role"] != "system"  # Exclude system messages
        )

    def chat(
        self, user_id: str, query: str, history: Optional[List[Dict]] = None, **kwargs
    ):
        """
        Interact with the LLM in a chat-like manner.
        Now includes telemetry logging.
        """
        history = history or []
        self._update_chat_summary(user_id, history)

        # Get current summary and recent messages
        current_summary = (
            self.chat_summaries[user_id].summary
            if user_id in self.chat_summaries
            else ""
        )
        recent_messages = history[-3:] if history else []
        formatted_recent = self.format_chat_history(recent_messages)

        # Get context
        context, source_docs = self.get_relevant_context(query)

        # Prepare prompt
        template = self.chat_template if context else self.vanilla_template
        prompt = template.format(
            system_prompt=self.system_prompt,
            chat_history=f"Conversation Summary:\n{current_summary}\n\nRecent Messages:\n{formatted_recent}",
            retrieved_context=context,
            user_query=query,
        )

        # Log the prompt with telemetry
        self.telemetry.log_prompt(
            user_id=user_id,
            query=query,
            prompt=prompt,
            context=context,
            system_prompt=bool(self.system_prompt),
            metadata={
                "num_history_messages": len(history),
                "has_summary": bool(current_summary),
                "num_source_docs": len(source_docs),
                **kwargs,  # Include any additional parameters
            },
        )

        # Generate and stream response
        response_generator = self.llm.stream(prompt)
        final_response = ""

        for partial_response in response_generator:
            final_response += partial_response.content
            yield partial_response.content

        if kwargs.get("debug", False):
            debug_info = {
                "retrieved_context": context,
                "source_documents": [doc.page_content for doc in source_docs],
                "conversation_summary": current_summary,
                "recent_messages": formatted_recent,
                "prompt": prompt,
            }
            print(json.dumps(debug_info, indent=2))
