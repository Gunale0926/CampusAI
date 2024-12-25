# rag_system.py

from typing import List, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from typing import List, Optional
import pypdf  # More lightweight PDF handling
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.redis import Redis
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from langchain.schema import Document
import os

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
    def load_document(self, file_path: str) -> List[Document]:
        """Load and split a document into chunks."""
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding='utf-8')
            
        documents = loader.load()
        return self.text_splitter.split_documents(documents)

class RAGSystem:
    def __init__(self, redis_url: str = "redis://localhost:6379", 
                 model_name: str = "llama2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
        self.vector_store = None
        self.redis_url = redis_url
        self.llm = ChatOllama(model=model_name)
        self.doc_processor = DocumentProcessor()
        
    def initialize_vector_store(self, index_name: str = "document_store"):
        """Initialize or connect to Redis vector store."""
        self.vector_store = Redis.from_existing_index(
            embedding=self.embeddings,
            redis_url=self.redis_url,
            index_name=index_name
        )
        
    def add_documents(self, file_paths: List[str]) -> None:
        """Add documents to the vector store."""
        all_chunks = []
        for file_path in file_paths:
            chunks = self.doc_processor.load_document(file_path)
            all_chunks.extend(chunks)
            
        if not self.vector_store:
            self.vector_store = Redis.from_documents(
                all_chunks,
                embedding=self.embeddings,
                redis_url=self.redis_url,
                index_name="document_store"
            )
        else:
            self.vector_store.add_documents(all_chunks)
            
    def query(self, question: str, k: int = 4) -> str:
        """Query the RAG system."""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Please add documents first.")
            
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": k}),
            return_source_documents=True
        )
        
        result = qa_chain({"query": question})
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
        
    def clear_vector_store(self) -> None:
        """Clear all documents from the vector store."""
        if self.vector_store:
            self.vector_store.delete_keys()
            self.vector_store = None

# Example usage
if __name__ == "__main__":
    # Initialize RAG system
    rag = RAGSystem()
    
    # Add documents
    rag.add_documents(["sample1.txt", "sample2.pdf"])
    
    # Query the system
    response = rag.query("What is the main topic of the documents?")
    print(response["answer"])
    print("\nSources:")
    for doc in response["source_documents"]:
        print(f"- {doc.metadata['source']}")
