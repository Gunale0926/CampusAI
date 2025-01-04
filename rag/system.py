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
from fuzzywuzzy import process


@dataclass
class DocumentInfo:
    id: str
    name: str
    type: str
    path: str
    chunks: int
    added_at: str


class RAGSystem:
    def __init__(
        self,
        data_dir: str = "data",
        model_name: str = "llama3.1",
        embedding_model: str = "nomic-embed-text:v1.5",
    ):
        self.model_name = model_name
        self.data_dir = Path(data_dir)
        self.docs_dir = self.data_dir / "documents"
        self.index_path = self.data_dir / "faiss_index"
        self.docs_metadata_path = self.data_dir / "docs_metadata.json"

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.documents = self._load_documents_metadata()

        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

        self.vector_store = self._initialize_vector_store()
        self.llm = self._initialize_llm()

        self._setup_prompts()

        self.nlp = spacy.load("en_core_web_sm")

    def _initialize_vector_store(self) -> FAISS:
        if self.index_path.exists():
            return FAISS.load_local(
                str(self.index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
        vector_store.save_local(str(self.index_path))
        return vector_store

    def _initialize_llm(self, **kwargs) -> ChatOllama:
        default_params = {
            "model": self.model_name,
            "temperature": 0.2,
            "top_p": 0.2,
            "top_k": 20,
        }
        default_params.update(kwargs)
        return ChatOllama(**default_params)

    def _setup_prompts(self):
        self.system_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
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

        <|eot_id|>"""

        self.chat_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        You are an AI assistant dedicated to delivering accurate, relevant, and helpful responses. Leverage the provided information to craft your response, focusing on the user’s query, the context of the conversation, and external knowledge retrieved from a knowledge base.
        If the user query mentions a person's name, please find this person's name in the retrieved context and answer the user query accordingly.
        There might be lots of irrelevant information within the retrieved context, find the most relevant information based on the user's query, while ignoring irrelevant information.

        <|start_header_id|>user_query<|end_header_id|>
        {user_query}

        <|start_header_id|>chat_history<|end_header_id|>
        {chat_history}

        <|start_header_id|>retrieved_context<|end_header_id|>
        {retrieved_context}

        <|start_header_id|>instructions<|end_header_id|>
        - **Continuity and Coherence:** Use the chat history to maintain a logical flow and address previous interactions, if applicable.
        - **Conciseness and Clarity:** Respond clearly and succinctly, directly addressing the user’s query with relevant details.
        - **Fallback to Knowledge:** If the retrieved context does not fully cover the query, provide a response based on general knowledge while clarifying any limitations."""

        self.vanilla_template = """<|begin_of_text|>
        <|start_header_id|>system<|end_header_id|>
        You are an AI assistant dedicated to delivering accurate, relevant, and helpful responses. Leverage the provided information to craft your response, focusing on the user’s query and the context of the conversation.

        <|start_header_id|>chat_history<|end_header_id|>
        {chat_history}

        <|start_header_id|>user_query<|end_header_id|>
        {user_query}

        <|start_header_id|>instructions<|end_header_id|>
        - **Continuity and Coherence:** Use the chat history to maintain a logical flow and address previous interactions, if applicable.
        - **Conciseness and Clarity:** Respond clearly and succinctly, directly addressing the user’s query with relevant details.
        - **Fallback to Knowledge:** If the retrieved context does not fully cover the query, provide a response based on general knowledge while clarifying any limitations.

        <|start_header_id|>response<|end_header_id|>"""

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

        # Rebuild index
        all_chunks = []
        for doc_id, doc in self.documents.items():
            chunks = self._load_document(doc.path, doc_id)
            all_chunks.extend(chunks)

        self.vector_store = FAISS.from_documents(
            all_chunks or ["Initial empty index"], self.embeddings
        )
        self.vector_store.save_local(str(self.index_path))

    def _load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """
        Load a document and split it into chunks.
        """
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

    def _save_documents_metadata(self):
        """
        Save the documents metadata to a JSON file.
        """
        with open(self.docs_metadata_path, "w") as f:
            json.dump({k: v.__dict__ for k, v in self.documents.items()}, f)

    def keyword_search(self, query: str) -> List[str]:
        """
        Perform a keyword search on the loaded documents.
        Fallback to fuzzy search if no results are found.
        """
        results = []
        keywords = self.extract_keywords(query)
        excluded_keywords = ["Wyoming Seminary", "wyoming weminary", "sem", "Sem"]

        if any(excluded.lower() in query.lower() for excluded in excluded_keywords):
            print("Keyword search skipped for excluded terms in query.")
            return results

        for doc_id, doc_info in self.documents.items():
            try:
                with open(doc_info.path, "r") as file:
                    text = file.read()
                    for keyword in keywords:
                        start = 0
                        while (
                            match_index := text.lower().find(keyword.lower(), start)
                        ) != -1:
                            start_chunk = max(match_index - 150, 0)
                            end_chunk = min(match_index + len(keyword) + 150, len(text))
                            results.append(text[start_chunk:end_chunk])
                            start = match_index + len(keyword)
            except Exception as e:
                print(f"Error reading document {doc_id}: {e}")

        if not results:
            print("No results found for keyword search. Switching to fuzzy search.")
            results = self.fuzzy_search(query)
        return results

    def fuzzy_search(self, query: str) -> List[str]:
        """
        Perform a fuzzy search on the loaded documents.
        """
        results = []
        for doc_id, doc_info in self.documents.items():
            try:
                with open(doc_info.path, "r") as file:
                    text = file.read()
                    best_matches = process.extract(query, text.splitlines(), limit=5)
                    for match, score in best_matches:
                        if score > 75:  # Threshold for fuzzy match
                            results.append(match)
            except Exception as e:
                print(f"Error reading document {doc_id}: {e}")
        return results

    def extract_keywords(self, query: str) -> List[str]:
        """
        Extract keywords from the query using basic NLP techniques.
        """
        doc = self.nlp(query)
        keywords = [token.text for token in doc if token.is_alpha and not token.is_stop]
        return keywords

    def get_relevant_context(self, query: str) -> Tuple[str, List[Document]]:
        """
        Determines the search method and retrieves relevant context.
        """
        search_method = self.decide_search_method(query)

        if search_method == "semantic":
            chunks = self.semantic_chunking(query)
        else:
            chunks = self.keyword_search(query)

        context = "\n\n".join(chunks)
        documents = [Document(page_content=chunk) for chunk in chunks]

        return context, documents

    def semantic_chunking(self, text: str) -> List[str]:
        """
        Perform semantic chunking using spaCy.
        """
        doc = self.nlp(text)
        chunks = [sent.text.strip() for sent in doc.sents]
        return chunks

    def decide_search_method(self, query: str) -> str:
        """
        Determines whether to use semantic chunking or keyword search.
        """
        if any(
            keyword in query.lower()
            for keyword in ["who", "what", "where", "when", "which", "name", "specific"]
        ):
            return "keyword"
        return "semantic"

    def format_chat_history(self, history: List[Dict]) -> str:
        """
        Format the chat history into a string for use in the prompt.
        """
        return "".join(
            f"<|start_header_id|>{msg['role']}<|end_header_id|>\n{msg['content']}<|eot_id|>"
            for msg in history
            if msg["role"] != "system"
        )

    def chat(
        self, user_id: str, query: str, history: Optional[List[Dict]] = None, **kwargs
    ):
        formatted_history = self.format_chat_history(history or [])
        context, source_docs = self.get_relevant_context(query)

        template = self.chat_template if context else self.vanilla_template
        prompt = template.format(
            chat_history=formatted_history,
            retrieved_context=context,
            user_query=query,
        )

        response_generator = self.llm.stream(prompt)
        final_response = ""

        for partial_response in response_generator:
            final_response += partial_response.content
            yield partial_response.content

        debug_info = {
            "retrieved_context": context,
            "source_documents": [doc.page_content for doc in source_docs],
            "prompt": prompt,
        }
        print(json.dumps(debug_info, indent=2))
