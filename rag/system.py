import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings

import spacy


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

        # Load spaCy model for semantic chunking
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
        You are a helpful AI assistant that answers questions based on provided context. You are dedicated to Wyoming Seminary Upper School. You are developed by SemAI. SemAI is a club focused on AI research at Wyoming Seminary.

        The main developers of this project are Yang Cao, Jichen Li, Yicheng Li and Richard Qian, four students at SemAI Club. Other members of SemAI are also involved in this project. They are all high school students at Wyoming Seminary.

        When context is provided, focus on that information, but no need to stress "following the text". When there's no context is suitable for answering this question, you should only use your general knowledge to provide accurate responses.<|eot_id|>"""

        self.chat_template = """{history}<|start_header_id|>system<|end_header_id|>
{context}<|eot_id|>{system_prompt}<|start_header_id|>user<|end_header_id|>
{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

        self.vanilla_template = """{history}{system_prompt}<|start_header_id|>user<|end_header_id|>
{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

    def semantic_chunking(self, text: str) -> List[str]:
        """Perform semantic chunking using spaCy"""
        doc = self.nlp(text)
        chunks = []
        for sent in doc.sents:
            chunks.append(sent.text.strip())
        return chunks

    def _load_document(self, file_path: str, doc_id: str) -> List[Document]:
        loader = (
            PyPDFLoader(file_path)
            if file_path.endswith(".pdf")
            else TextLoader(file_path)
        )
        documents = loader.load()

        all_chunks = []
        for doc in documents:
            text_chunks = self.semantic_chunking(doc.page_content)
            for chunk in text_chunks:
                all_chunks.append(Document(page_content=chunk))

        file_name = Path(file_path).name
        for i, chunk in enumerate(all_chunks):
            chunk.metadata.update(
                {
                    "source": file_name,
                    "doc_id": doc_id,
                    "chunk_id": i,
                    "total_chunks": len(all_chunks),
                }
            )
        return all_chunks

    def _load_documents_metadata(self) -> Dict[str, DocumentInfo]:
        if not self.docs_metadata_path.exists():
            return {}

        try:
            with open(self.docs_metadata_path, "r") as f:
                data = json.load(f)
                return {k: DocumentInfo(**v) for k, v in data.items()}
        except Exception as e:
            print(f"Error loading metadata: {e}")
            return {}

    def _save_documents_metadata(self):
        with open(self.docs_metadata_path, "w") as f:
            json.dump({k: v.__dict__ for k, v in self.documents.items()}, f)

    def add_document(self, file_path: str, doc_type: str) -> str:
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

        if not self.vector_store:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)

        self.vector_store.save_local(str(self.index_path))
        return doc_id

    def remove_document(self, doc_id: str):
        if doc_id not in self.documents:
            raise ValueError(f"Document {doc_id} not found")

        doc = self.documents[doc_id]
        if Path(doc.path).exists():
            os.remove(doc.path)

        del self.documents[doc_id]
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

    def get_documents(self) -> List[Dict]:
        return [doc.__dict__ for doc in self.documents.values()]

    def get_relevant_context(
        self,
        query: str,
        retrieval_params: Optional[Dict] = None,
        mixing_weight: float = 0.5,
    ) -> Tuple[str, List[Document]]:
        """
        Retrieves context using a mix of keyword-based and relevance-based search.

        Args:
            query: User's query.
            retrieval_params: Parameters for retrieval configuration.
            mixing_weight: Weight for relevance-based scores (0.0 to 1.0).
                           Higher weight prioritizes relevance-based results.

        Returns:
            A tuple of concatenated context and list of source documents.
        """
        if not self.documents:
            return "", []

        config = {
            "k": 20,
            "fetch_k": 100,
            "mmr_lambda": 0.7,
            **(retrieval_params or {}),
        }

        # Perform relevance-based search
        retriever_relevance = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": config["k"],
                "fetch_k": config["fetch_k"],
                "lambda_mult": config["mmr_lambda"],
            },
        )
        docs_relevance = retriever_relevance.invoke(query)

        # Perform keyword-based search
        retriever_keyword = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config["k"]},
        )
        docs_keyword = retriever_keyword.invoke(query)

        # Combine results with weighted scores
        doc_scores = {}
        for doc in docs_relevance:
            score = doc.metadata.get("score", 1.0) * mixing_weight
            doc_scores[doc.page_content] = score

        for doc in docs_keyword:
            score = doc.metadata.get("score", 1.0) * (1 - mixing_weight)
            if doc.page_content in doc_scores:
                doc_scores[doc.page_content] += score
            else:
                doc_scores[doc.page_content] = score

        # Sort by combined score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        selected_docs = [
            Document(page_content=doc[0]) for doc in sorted_docs[: config["k"]]
        ]

        # Concatenate content
        context = "\n\n".join(doc.page_content for doc in selected_docs)
        return context, selected_docs

    def format_chat_history(self, history: List[Dict]) -> str:
        return "".join(
            f"<|start_header_id|>{msg['role']}<|end_header_id|>\n{msg['content']}<|eot_id|>"
            for msg in history
            if msg["role"] != "system"
        )

    def chat(
        self,
        user_id: str,
        query: str,
        history: Optional[List[Dict]] = None,
        sampling_params: Optional[Dict] = None,
        retrieval_params: Optional[Dict] = None,
        mixing_weight: float = 0.5,
    ) -> Dict:
        """
        Handles the chat interface, retrieving context and generating responses.
        """
        if sampling_params:
            self.llm = self._initialize_llm(**sampling_params)

        formatted_history = self.format_chat_history(history or [])
        context, source_docs = self.get_relevant_context(
            query, retrieval_params, mixing_weight
        )

        template = self.chat_template if context else self.vanilla_template
        prompt = template.format(
            system_prompt=self.system_prompt,
            history=formatted_history,
            context=context,
            query=query,
        )

        response = self.llm.invoke(prompt)

        return {
            "answer": response,
            "source_documents": source_docs,
            "context": context,
            "prompt": prompt,
        }
