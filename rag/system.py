from typing import List, Optional
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.redis import Redis
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import json
import os
import time
import pypdf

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
            documents = loader.load()
        else:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        
        # Ensure each chunk has the source filename in its metadata
        for chunk in chunks:
            # Preserve existing metadata
            if not chunk.metadata:
                chunk.metadata = {}
            # Always ensure source is set to the filename
            chunk.metadata['source'] = file_path
            # For PDFs, page number should already be in metadata from PyPDFLoader
            
        return chunks

class RAGSystem:
    def __init__(self, redis_url: str = "redis://localhost:6379", 
                 model_name: str = "llama3.2",
                 temperature: float = 0.7,
                 top_p: float = 0.9,
                 top_k: int = 50):
        from redis import Redis as RedisClient
        
        # Initialize Redis client and embedding model
        self.redis_url = redis_url
        self.redis_client = RedisClient.from_url(redis_url)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
        
        # Initialize vector store from existing Redis data
        try:
            self.vector_store = Redis(
                redis_url=redis_url,
                index_name="document_store",
                embedding=self.embeddings
            )
        except Exception:
            self.vector_store = None
        
        # Initialize LLM with sampling parameters
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k
        )
        
        # Initialize document processor
        self.doc_processor = DocumentProcessor()
        
        # Create vanilla LLM chain
        self.vanilla_prompt = PromptTemplate(
            input_variables=["query"],
            template="Question: {query}\n\nAnswer:"
        )
        self.vanilla_chain = LLMChain(
            llm=self.llm,
            prompt=self.vanilla_prompt
        )
        
        # Load file metadata from Redis
        self.file_metadata = {}
        try:
            metadata = self.redis_client.get('file_metadata')
            if metadata:
                self.file_metadata = json.loads(metadata)
        except Exception as e:
            print(f"Error loading metadata: {e}")

    def _save_metadata(self):
        """Save file metadata to Redis."""
        try:
            self.redis_client.set('file_metadata', json.dumps(self.file_metadata))
        except Exception as e:
            print(f"Error saving metadata: {e}")

    def add_documents(self, file_paths: List[str]) -> None:
        """Add documents to the vector store."""
        all_chunks = []
        for file_path in file_paths:
            chunks = self.doc_processor.load_document(file_path)
            self.file_metadata[os.path.basename(file_path)] = {
                'path': file_path,
                'chunks': len(chunks),
                'added_at': time.strftime('%Y-%m-%d %H:%M:%S')
            }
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
            
        # Save metadata after updating
        self._save_metadata()

    def get_document_list(self) -> List[dict]:
        """Get list of all documents in the system."""
        return [
            {
                'filename': filename,
                'chunks': metadata['chunks'],
                'added_at': metadata['added_at']
            }
            for filename, metadata in self.file_metadata.items()
        ]

    def delete_document(self, filename: str) -> None:
        """Delete a specific document from the system."""
        if filename in self.file_metadata:
            from redis import Redis as RedisClient
            redis_client = RedisClient.from_url(self.redis_url)
            
            del self.file_metadata[filename]
            self._save_metadata()
            
            remaining_docs = []
            for fname, metadata in self.file_metadata.items():
                chunks = self.doc_processor.load_document(metadata['path'])
                remaining_docs.extend(chunks)
            
            redis_client.flushall()
            self.vector_store = None
            
            if remaining_docs:
                self.vector_store = Redis.from_documents(
                    remaining_docs,
                    embedding=self.embeddings,
                    redis_url=self.redis_url,
                    index_name="document_store"
                )
            
    def query(self, question: str, k: int = 4) -> dict:
        """Query the RAG system, falling back to vanilla LLM if no documents are present."""
        if not self.vector_store:
            # Use vanilla LLM when no documents are present
            result = self.vanilla_chain.run(query=question)
            return {
                "answer": result,
                "source_documents": []  # Empty list since no sources were used
            }
            
        # Use RAG system when documents are present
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
            from redis import Redis as RedisClient
            redis_client = RedisClient.from_url(self.redis_url)
            redis_client.flushall()
            self.vector_store = None
            self.file_metadata = {}
            self._save_metadata()
