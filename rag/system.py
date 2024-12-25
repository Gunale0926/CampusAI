import os
from typing import List, Dict, Optional
from dataclasses import dataclass
import json
import pickle
from pathlib import Path
import uuid
import shutil
import time

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA, LLMChain
from langchain.prompts import PromptTemplate
from langchain.schema import Document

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
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        
    def load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """Load and split a document into chunks."""
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        else:
            loader = TextLoader(file_path, encoding='utf-8')
            documents = loader.load()
            
        # Split documents into chunks
        chunks = self.text_splitter.split_documents(documents)
        
        file_name = Path(file_path).name
        # Enhance metadata for each chunk
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                'source': file_name,
                'doc_id': doc_id,
                'chunk_id': i,
                'total_chunks': len(chunks)
            })
            
        return chunks

class RAGSystem:
    def __init__(self, 
                 data_dir: str = "data",
                 model_name: str = "llama3.1",
                 embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
                 temperature: float = 0.2,
                 top_p: float = 0.2,
                 top_k: int = 20):
        self.model_name = model_name
        # Initialize directories
        self.data_dir = Path(data_dir)
        self.docs_dir = self.data_dir / "documents"
        self.index_path = self.data_dir / "faiss_index"
        self.docs_metadata_path = self.data_dir / "docs_metadata.json"
        self.chat_histories_path = self.data_dir / "chat_histories"
        
        # Create necessary directories
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.chat_histories_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.documents: Dict[str, DocumentInfo] = self._load_documents_metadata()
        self.doc_processor = DocumentProcessor()
        
        # Initialize LLM with sampling parameters
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k
        )
        
        # Initialize vector store
        if self.index_path.exists():
            self.vector_store = FAISS.load_local(str(self.index_path), self.embeddings, allow_dangerous_deserialization=True)
        else:
            self.vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            self.vector_store.save_local(str(self.index_path))
            
        # Create vanilla LLM chain for fallback
        self.vanilla_prompt = PromptTemplate(
            input_variables=["query"],
            template="Question: {query}\n\nAnswer:"
        )
        self.vanilla_chain = LLMChain(
            llm=self.llm,
            prompt=self.vanilla_prompt
        )
        
    def _load_documents_metadata(self) -> Dict[str, DocumentInfo]:
        if self.docs_metadata_path.exists():
            try:
                with open(self.docs_metadata_path, 'r') as f:
                    data = json.load(f)
                    documents = {}
                    for k, v in data.items():
                        # Handle both new and old format
                        if isinstance(v, dict):
                            doc_info = DocumentInfo(
                                id=v.get('id', k),
                                name=v.get('name', ''),
                                type=v.get('type', ''),
                                path=v.get('path', ''),
                                chunks=v.get('chunks', 0),
                                added_at=v.get('added_at', '')
                            )
                            documents[k] = doc_info
                    return documents
            except Exception as e:
                print(f"Error loading metadata: {e}")
                return {}
        return {}
    
    def _save_documents_metadata(self):
        with open(self.docs_metadata_path, 'w') as f:
            json.dump({
                k: v.__dict__ for k, v in self.documents.items()
            }, f)
    
    def add_document(self, file_path: str, doc_type: str) -> str:
        # Generate unique ID for document
        doc_id = str(uuid.uuid4())
        
        # Copy document to data directory
        file_name = Path(file_path).name
        new_path = str(self.docs_dir / f"{doc_id}_{file_name}")
        shutil.copy2(file_path, new_path)
        
        # Process document and get chunks
        chunks = self.doc_processor.load_document(new_path, doc_id)
        
        # Create document metadata
        doc = DocumentInfo(
            id=doc_id,
            name=file_name,
            type=doc_type,
            path=new_path,
            chunks=len(chunks),
            added_at=time.strftime('%Y-%m-%d %H:%M:%S')
        )
        self.documents[doc_id] = doc
        self._save_documents_metadata()
        
        # Add to vector store
        if not self.vector_store:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)
        
        self.vector_store.save_local(str(self.index_path))
        return doc_id
    
    def remove_document(self, doc_id: str):
        if doc_id not in self.documents:
            raise ValueError(f"Document {doc_id} not found")
            
        # Remove physical file
        doc = self.documents[doc_id]
        if Path(doc.path).exists():
            os.remove(doc.path)
            
        # Remove from metadata
        del self.documents[doc_id]
        self._save_documents_metadata()
        
        # Rebuild vector store without the removed document
        all_chunks = []
        for doc_id_iter, doc in self.documents.items():
            chunks = self.doc_processor.load_document(doc.path, doc_id_iter)
            all_chunks.extend(chunks)
        
        # Create new vector store
        if all_chunks:
            self.vector_store = FAISS.from_documents(all_chunks, self.embeddings)
        else:
            self.vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            
        self.vector_store.save_local(str(self.index_path))
        
    def get_documents(self) -> List[Dict]:
        """Get list of all documents in the system."""
        return [
            {
                'name': doc.name,
                'type': doc.type,
                'id': doc.id,
                'chunks': doc.chunks,
                'added_at': doc.added_at
            }
            for doc in self.documents.values()
        ]
    
    def chat(self, user_id: str, query: str, sampling_params: Optional[Dict] = None, retrieval_params: Optional[Dict] = None) -> Dict:
        """Enhanced chat function with better retrieval and fallback"""
        if sampling_params:
            self.llm = ChatOllama(model=self.model_name, **sampling_params)
            
        # If no documents, use vanilla LLM
        if not self.documents:
            result = self.vanilla_chain.run(query=query)
            return {
                "answer": result,
                "source_documents": []
            }
            
        retrieval_config = {
        'k': 10,
        'fetch_k': 20,
        'mmr_lambda': 0.7
        }
        if retrieval_params:
            retrieval_config.update(retrieval_params)
                
        # Configure retriever with user-specified parameters
        retriever = self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                'k': retrieval_config['k'],
                'fetch_k': retrieval_config['fetch_k'],
                'lambda_mult': retrieval_config['mmr_lambda']
            }
        )
        
        # Create QA chain with custom prompt
        template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer or can't find it in the context, just say that you don't know. 
        Don't try to make up an answer.

        Context:
        {context}

        Question: {question}

        Answer:"""
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": PromptTemplate(
                    template=template,
                    input_variables=["context", "question"]
                )
            }
        )
        
        # Get response
        result = qa_chain.invoke({"query": query})
        
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
