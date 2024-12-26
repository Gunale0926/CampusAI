import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.schema.runnable import RunnablePassthrough
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama


@dataclass
class DocumentInfo:
    id: str
    name: str
    type: str  # 'pdf' or 'text'
    path: str
    chunks: int
    added_at: str


class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

    def load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """Load and split a document into chunks."""
        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        else:
            loader = TextLoader(file_path, encoding="utf-8")
            documents = loader.load()

        chunks = self.text_splitter.split_documents(documents)

        file_name = Path(file_path).name
        for i, chunk in enumerate(chunks):
            chunk.metadata.update(
                {
                    "source": file_name,
                    "doc_id": doc_id,
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                }
            )

        return chunks


class RAGSystem:
    def __init__(
        self,
        data_dir: str = "data",
        model_name: str = "llama3.2",
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        temperature: float = 0.2,
        top_p: float = 0.2,
        top_k: int = 20,
    ):
        self.model_name = model_name
        self.data_dir = Path(data_dir)
        self.docs_dir = self.data_dir / "documents"
        self.index_path = self.data_dir / "faiss_index"
        self.docs_metadata_path = self.data_dir / "docs_metadata.json"
        self.chat_histories_path = self.data_dir / "chat_histories"

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.chat_histories_path.mkdir(parents=True, exist_ok=True)

        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.documents: Dict[str, DocumentInfo] = self._load_documents_metadata()
        self.doc_processor = DocumentProcessor()

        self.llm = ChatOllama(
            model=model_name, temperature=temperature, top_p=top_p, top_k=top_k
        )

        if self.index_path.exists():
            self.vector_store = FAISS.load_local(
                str(self.index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            self.vector_store = FAISS.from_texts(
                ["Initial empty index"], self.embeddings
            )
            self.vector_store.save_local(str(self.index_path))

        self.vanilla_prompt = PromptTemplate(
            input_variables=["query"], template="Question: {query}\n\nAnswer:"
        )
        self.vanilla_chain = (
            {"query": RunnablePassthrough()} | self.vanilla_prompt | self.llm
        )

        self.system_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
        Cutting Knowledge Date: December 2023
        Today Date: {current_date}
        You are a helpful assistant that answers questions based on provided context.
        When context is provided, focus on that information. When no context is available, 
        use your general knowledge to provide accurate responses.<|eot_id|>"""

        # Updated chat template for context-based queries with history
        self.chat_template = """{system_prompt}{history}<|start_header_id|>system<|end_header_id|>
{context}<|eot_id|><|start_header_id|>user<|end_header_id|>
{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

        # Template for no-context queries with history
        self.vanilla_template = """{system_prompt}{history}<|start_header_id|>user<|end_header_id|>
{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

    def format_chat_history(self, history):
        """Format chat history into the required format with headers."""
        formatted_history = ""
        for msg in history:
            role = msg.get("role")
            content = msg.get("content")
            
            # Skip system messages as they're for display only
            if role == "system":
                continue
                
            formatted_history += f"<|start_header_id|>{role}<|end_header_id|>\n{content}<|eot_id|>"
        
        return formatted_history

    def _load_documents_metadata(self) -> Dict[str, DocumentInfo]:
        if self.docs_metadata_path.exists():
            try:
                with open(self.docs_metadata_path, "r") as f:
                    data = json.load(f)
                    documents = {}
                    for k, v in data.items():
                        if isinstance(v, dict):
                            doc_info = DocumentInfo(
                                id=v.get("id", k),
                                name=v.get("name", ""),
                                type=v.get("type", ""),
                                path=v.get("path", ""),
                                chunks=v.get("chunks", 0),
                                added_at=v.get("added_at", ""),
                            )
                            documents[k] = doc_info
                    return documents
            except Exception as e:
                print(f"Error loading metadata: {e}")
                return {}
        return {}

    def _save_documents_metadata(self):
        with open(self.docs_metadata_path, "w") as f:
            json.dump({k: v.__dict__ for k, v in self.documents.items()}, f)

    def add_document(self, file_path: str, doc_type: str) -> str:
        doc_id = str(uuid.uuid4())
        file_name = Path(file_path).name
        new_path = str(self.docs_dir / f"{doc_id}_{file_name}")
        shutil.copy2(file_path, new_path)

        chunks = self.doc_processor.load_document(new_path, doc_id)

        doc = DocumentInfo(
            id=doc_id,
            name=file_name,
            type=doc_type,
            path=new_path,
            chunks=len(chunks),
            added_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self.documents[doc_id] = doc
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

        all_chunks = []
        for doc_id_iter, doc in self.documents.items():
            chunks = self.doc_processor.load_document(doc.path, doc_id_iter)
            all_chunks.extend(chunks)

        if all_chunks:
            self.vector_store = FAISS.from_documents(all_chunks, self.embeddings)
        else:
            self.vector_store = FAISS.from_texts(
                ["Initial empty index"], self.embeddings
            )

        self.vector_store.save_local(str(self.index_path))

    def get_documents(self) -> List[Dict]:
        return [
            {
                "name": doc.name,
                "type": doc.type,
                "id": doc.id,
                "chunks": doc.chunks,
                "added_at": doc.added_at,
            }
            for doc in self.documents.values()
        ]

    def get_relevant_context(self, query: str, retrieval_params: Optional[Dict] = None) -> Tuple[str, List[Document]]:
        """Separate function to handle document retrieval"""
        if not self.documents:
            return "", []

        retrieval_config = {
            "k": 20,
            "fetch_k": 100,
            "mmr_lambda": 0.7
        }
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
        context = "\n\n".join([doc.page_content for doc in docs])
        
        return context, docs

    def chat(self, user_id: str, query: str, 
             history: Optional[List[Dict]] = None,
             sampling_params: Optional[Dict] = None,
             retrieval_params: Optional[Dict] = None) -> Dict:
        """Updated chat function with multi-turn support"""
        if sampling_params:
            self.llm = ChatOllama(model=self.model_name, **sampling_params)

        # Initialize history if None
        if history is None:
            history = []

        # Format existing chat history
        formatted_history = self.format_chat_history(history)
        print(formatted_history)

        # Get current date for system prompt
        current_date = time.strftime("%d %B %Y")
        formatted_system_prompt = self.system_prompt.format(current_date=current_date)

        # Get relevant context
        context, source_docs = self.get_relevant_context(query, retrieval_params)

        # Generate response using appropriate template
        if not context:
            # Use vanilla template for no-context queries
            prompt = self.vanilla_template.format(
                system_prompt=formatted_system_prompt,
                history=formatted_history,
                query=query
            )
        else:
            # Use context-aware template
            prompt = self.chat_template.format(
                system_prompt=formatted_system_prompt,
                history=formatted_history,
                context=context,
                query=query
            )

        response = self.llm.invoke(prompt)
        
        return {
            "answer": response,
            "source_documents": source_docs,
            "context": context,
            "prompt": prompt
        }
