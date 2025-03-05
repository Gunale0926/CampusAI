import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter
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
        model_name: str = "llama3.1:8b",
        embedding_model: str = "nomic-embed-text:v1.5",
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
        self.text_splitter = CharacterTextSplitter(
            separator=" ",  # Split on spaces between words
            chunk_size=500,  # Approximate number of characters
            chunk_overlap=200,  # Overlap between chunks
        )

        self.vector_store = self._initialize_vector_store()
        self.llm = self._initialize_llm()

        self._setup_prompts()
        self.telemetry = rag.telemetry.TelemetryLogger(
            base_dir=self.data_dir / "telemetry"
        )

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
                if not hasattr(vector_store, "index") or vector_store.index is None:
                    raise ValueError("Invalid or corrupted vector store")
                return vector_store

            vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            vector_store.save_local(str(self.index_path))
            return vector_store

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            vector_store.save_local(str(self.index_path))
            return vector_store

    def _initialize_llm(self, **kwargs) -> ChatOllama:
        """
        Initialize the ChatOllama LLM.
        """
        default_params = {
            "model": self.model_name,
            "temperature": 0.2,
            "top_p": 0.2,
            "top_k": 20,
        }
        default_params.update(kwargs)
        return ChatOllama(**default_params)

    def _setup_prompts(self):
        """
        Set up the system and chat prompts for the LLM.
        """
        self.system_prompt = """You are SemGPT, an AI model dedicated to serving the Wyoming Seminary community. Your purpose is to assist students, teachers, and staff with tasks related to Wyoming Seminary while adhering to ethical guidelines and promoting academic integrity.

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
        
        You were developed by the SemAI Club, a group of passionate Wyoming Seminary students committed to advancing AI technology for educational and community purposes. You aim to reflect the club's values of innovation, collaboration, and responsibility."""

        self.chat_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        {system_prompt}
        
        Here's relevant context from the retrieved documents:
        {retrieved_context}
        Please prioritize using it to inform your responses. If no relevant context is available, rely on your general knowledge to provide accurate and helpful information. Always clarify your limitations when necessary to ensure transparency.
        <|eot_id|>
        
        
        {chat_history}
        <|start_header_id|>user<|end_header_id|>
        {user_query}
        <|eot_id|>
        
        <|start_header_id|>assistant<|end_header_id|>"""

        self.vanilla_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        {system_prompt}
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
        if not self.docs_metadata_path.exists():
            return {}

        try:
            with open(self.docs_metadata_path, "r") as f:
                data = json.load(f)
                return {k: DocumentInfo(**v) for k, v in data.items()}
        except Exception as e:
            print(f"Error loading metadata: {e}")
            return {}

    def get_documents(self) -> List[Dict]:
        """
        Retrieve metadata for all documents in the system.
        """
        return [doc.__dict__ for doc in self.documents.values()]

    def add_document(self, file_path: str, doc_type: str):
        """
        Add a new document to the system.
        """
        doc_id = str(uuid.uuid4())
        file_name = Path(file_path).name
        new_path = str(self.docs_dir / f"{doc_id}_{file_name}")

        try:
            shutil.copy2(file_path, new_path)
            chunks = self._load_document(new_path, doc_id)

            self.documents[doc_id] = DocumentInfo(
                id=doc_id,
                name=file_name,
                type=doc_type,
                path=new_path,
                chunks=len(chunks),
                added_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
            self._save_documents_metadata()

            self.vector_store.add_documents(chunks)
            self.vector_store.save_local(str(self.index_path))
        except Exception as e:
            print(f"Error adding document {file_path}: {e}")

    def remove_document(self, doc_id: str):
        """
        Remove a document from the system.
        """
        if doc_id not in self.documents:
            raise ValueError(f"Document {doc_id} not found")

        doc = self.documents.pop(doc_id)
        if Path(doc.path).exists():
            os.remove(doc.path)

        self._save_documents_metadata()

        all_chunks = []
        for doc_id, doc in self.documents.items():
            chunks = self._load_document(doc.path, doc_id)
            all_chunks.extend(chunks)

        if not all_chunks:
            # Create empty vector store if no documents remain
            self.vector_store = FAISS.from_texts(
                ["Initial empty index"], self.embeddings
            )
        else:
            # Create vector store from remaining documents
            self.vector_store = FAISS.from_documents(all_chunks, self.embeddings)
        self.vector_store.save_local(str(self.index_path))

    def _load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """
        Load a document and split it into chunks.
        """
        try:
            loader = (
                PyPDFLoader(file_path)
                if file_path.endswith(".pdf")
                else TextLoader(file_path)
            )
            documents = loader.load()

            all_chunks = []
            for doc in documents:
                text_chunks = self.text_splitter.split_text(doc.page_content)
                for chunk in text_chunks:
                    all_chunks.append(Document(page_content=chunk))

            return all_chunks
        except Exception as e:
            print(f"Error loading document {file_path}: {e}")
            return []

    def _save_documents_metadata(self):
        """
        Save the documents metadata to a JSON file.
        """
        with open(self.docs_metadata_path, "w") as f:
            json.dump({k: v.__dict__ for k, v in self.documents.items()}, f)

    def get_relevant_context(
        self, query: str, retrieval_params: Optional[Dict] = None
    ) -> Tuple[str, List[Document]]:
        """Separate function to handle document retrieval"""
        if not self.documents:
            return "", []

        retrieval_config = {"k": 5, "fetch_k": 100, "mmr_lambda": 0.7}
        if retrieval_params:
            retrieval_config.update(retrieval_params)

        retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": retrieval_config["k"],
                "fetch_k": retrieval_config["fetch_k"],
                "lambda_mult": retrieval_config["mmr_lambda"],
            },
        )

        docs = retriever.invoke(query)
        context = ""
        for doc in docs:
            context += doc.page_content.replace("\n", " ") + "\n\n"

        return context, docs

    def format_chat_history(self, history: List[Dict]) -> str:
        """
        Format the chat history into a string for use in the prompt.
        """
        return "".join(
            f"<|start_header_id|>{msg['role']}<|end_header_id|>\n{msg['content']}<|eot_id|>\n\n"
            for msg in history
            if msg["role"] != "system"
        )

    def chat(
        self,
        user_id: str,
        query: str,
        history: Optional[List[Dict]] = None,
        sample_params: Dict = {},
        retrieval_params: Dict = {},
        **kwargs,
    ):
        """
        Interact with the LLM in a chat-like manner.
        """
        history = history or []
        self._update_chat_summary(user_id, history)

        current_summary = (
            self.chat_summaries[user_id].summary
            if user_id in self.chat_summaries
            else ""
        )
        recent_messages = history[-12:-2] if history else []
        formatted_recent = self.format_chat_history(recent_messages)

        context, source_docs = self.get_relevant_context(query, retrieval_params)

        template = self.chat_template if context else self.vanilla_template
        if current_summary:
            chat_history = f"<|start_header_id|>system<|end_header_id|>\n\n{current_summary}<|eot_id|>\n\n{formatted_recent}"
        else:
            chat_history = f"{formatted_recent}"

        prompt = template.format(
            system_prompt=self.system_prompt,
            chat_history=chat_history,
            retrieved_context=context,
            user_query=query,
        )

        print(prompt)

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
                **kwargs,
            },
        )

        response_generator = self.llm.stream(prompt, **sample_params)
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
