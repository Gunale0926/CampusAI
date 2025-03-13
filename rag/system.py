"""
Refactored RAG System with improved architecture, error handling, and logging.
"""

import json
import shutil
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterator

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings

from config import get_settings
from rag.telemetry import TelemetryLogger
from utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class DocumentInfo:
    """Metadata for a stored document."""

    id: str
    name: str
    type: str
    path: str
    chunks: int
    added_at: str
    size_bytes: int


@dataclass
class ChatSummary:
    """Chat history summary for a user."""

    summary: str = ""
    message_count: int = 0
    last_summary_count: int = 0


class DocumentProcessingError(Exception):
    """Exception raised for document processing errors."""

    pass


class VectorStoreError(Exception):
    """Exception raised for vector store errors."""

    pass


class RAGSystem:
    """
    Production-ready RAG system with proper error handling and logging.

    Features:
    - Robust document management (add/remove/list)
    - FAISS vector store with automatic persistence
    - Ollama LLM integration with streaming
    - Chat history summarization
    - Comprehensive telemetry logging
    - Configuration-driven design
    """

    def __init__(self, config_override: Optional[Dict] = None):
        """
        Initialize the RAG system.

        Args:
            config_override: Optional configuration overrides
        """
        self.settings = get_settings()

        # Apply configuration overrides
        if config_override:
            for key, value in config_override.items():
                if hasattr(self.settings, key):
                    setattr(self.settings, key, value)

        # Create directories
        self.settings.create_directories()

        # Initialize paths
        self.docs_dir = self.settings.documents_dir
        self.index_path = self.settings.vector_store_dir
        self.docs_metadata_path = self.settings.data_dir / "docs_metadata.json"

        # Initialize components
        self.documents: Dict[str, DocumentInfo] = self._load_documents_metadata()
        self.chat_summaries: Dict[str, ChatSummary] = {}

        # Initialize embeddings and text splitter
        try:
            self.embeddings = OllamaEmbeddings(
                model=self.settings.embedding_model,
                base_url=self.settings.embedding_base_url,
            )
            logger.info(f"Initialized embeddings with model: {self.settings.embedding_model}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise

        # Use RecursiveCharacterTextSplitter for better chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        # Initialize vector store
        self.vector_store = self._initialize_vector_store()

        # Initialize LLM
        self.llm = self._initialize_llm()

        # Setup prompts
        self._setup_prompts()

        # Initialize telemetry
        self.telemetry = TelemetryLogger(base_dir=str(self.settings.telemetry_dir))

        logger.info("RAG system initialized successfully")

    def _initialize_vector_store(self) -> FAISS:
        """Initialize the FAISS vector store with error handling."""
        try:
            if self.index_path.exists():
                logger.info(f"Loading existing vector store from {self.index_path}")
                vector_store = FAISS.load_local(
                    str(self.index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                if not hasattr(vector_store, "index") or vector_store.index is None:
                    raise VectorStoreError("Invalid or corrupted vector store")
                logger.info(f"Loaded vector store with {vector_store.index.ntotal} vectors")
                return vector_store
            else:
                logger.info("Creating new vector store")
                vector_store = FAISS.from_texts(
                    ["Initial empty index"], self.embeddings
                )
                vector_store.save_local(str(self.index_path))
                return vector_store

        except Exception as e:
            logger.error(f"Error initializing vector store: {e}")
            logger.warning("Creating new vector store as fallback")
            vector_store = FAISS.from_texts(["Initial empty index"], self.embeddings)
            vector_store.save_local(str(self.index_path))
            return vector_store

    def _initialize_llm(self, **kwargs) -> ChatOllama:
        """Initialize the ChatOllama LLM without sampling parameters."""
        default_params = {
            "model": self.settings.llm_model,
            "base_url": self.settings.llm_base_url,
        }
        default_params.update(kwargs)

        try:
            llm = ChatOllama(**default_params)
            logger.info(f"Initialized LLM with model: {self.settings.llm_model}")
            return llm
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            raise

    def _setup_prompts(self):
        """Set up the system and chat prompts."""
        self.system_prompt = """You are SemGPT, an AI model dedicated to serving the Wyoming Seminary community. Your purpose is to assist students, teachers, and staff with tasks related to Wyoming Seminary while adhering to ethical guidelines and promoting academic integrity.

Your key responsibilities include:
    1. **Answering Questions:** Provide accurate and helpful answers about Wyoming Seminary, including information about the school's history, policies, events, facilities, and extracurricular programs.
    2. **Scheduling Assistance:** Help create personalized work schedules, study plans, or activity calendars that align with the user's academic or extracurricular goals.
    3. **Course Selection:** Assist students in choosing courses by understanding their interests, goals, and prerequisites, and offering tailored recommendations.
    4. **Homework Help:** Provide ethical support to students by explaining concepts, guiding problem-solving, and encouraging independent learning without completing assignments for them.
    5. **Administrative Support:** Help staff with organizing tasks, such as creating timetables, drafting documents, or managing data.

Guiding Principles:
    - **Promote Learning:** Encourage students to think critically and independently. Avoid doing their work but provide resources and examples to help them understand concepts.
    - **Ensure Ethical Use:** Follow the school's honor code and academic integrity policies. Report or discourage misuse of the AI for unethical purposes.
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
        """Load documents metadata from JSON file."""
        if not self.docs_metadata_path.exists():
            logger.info("No existing documents metadata found")
            return {}

        try:
            with open(self.docs_metadata_path, "r") as f:
                data = json.load(f)
                docs = {}
                for k, v in data.items():
                    # Handle legacy documents without size_bytes field
                    if "size_bytes" not in v:
                        v["size_bytes"] = 0
                    docs[k] = DocumentInfo(**v)
                logger.info(f"Loaded metadata for {len(docs)} documents")
                return docs
        except Exception as e:
            logger.error(f"Error loading documents metadata: {e}")
            return {}

    def _save_documents_metadata(self):
        """Save documents metadata to JSON file."""
        try:
            with open(self.docs_metadata_path, "w") as f:
                json.dump(
                    {k: asdict(v) for k, v in self.documents.items()},
                    f,
                    indent=2,
                )
            logger.debug("Saved documents metadata")
        except Exception as e:
            logger.error(f"Error saving documents metadata: {e}")
            raise

    def get_documents(self) -> List[Dict]:
        """Get list of all documents."""
        return [asdict(doc) for doc in self.documents.values()]

    def add_document(self, file_path: str, doc_type: str) -> str:
        """
        Add a new document to the system.

        Args:
            file_path: Path to the document file
            doc_type: Document type (pdf/txt)

        Returns:
            Document ID

        Raises:
            DocumentProcessingError: If document processing fails
        """
        doc_id = str(uuid.uuid4())
        file_path_obj = Path(file_path)
        file_name = file_path_obj.name
        new_path = self.docs_dir / f"{doc_id}_{file_name}"

        try:
            # Copy file
            shutil.copy2(file_path, new_path)
            logger.info(f"Copied document to {new_path}")

            # Get file size
            size_bytes = new_path.stat().st_size

            # Load and process document
            chunks = self._load_document(str(new_path), doc_id)

            if not chunks:
                raise DocumentProcessingError("No content extracted from document")

            # Store metadata
            self.documents[doc_id] = DocumentInfo(
                id=doc_id,
                name=file_name,
                type=doc_type,
                path=str(new_path),
                chunks=len(chunks),
                added_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                size_bytes=size_bytes,
            )
            self._save_documents_metadata()

            # Add to vector store
            self.vector_store.add_documents(chunks)
            self.vector_store.save_local(str(self.index_path))

            logger.info(
                f"Added document {file_name} (ID: {doc_id}) with {len(chunks)} chunks"
            )
            return doc_id

        except Exception as e:
            # Cleanup on failure
            if new_path.exists():
                new_path.unlink()
            logger.error(f"Error adding document {file_name}: {e}")
            raise DocumentProcessingError(f"Failed to add document: {e}") from e

    def remove_document(self, doc_id: str):
        """
        Remove a document from the system.

        Args:
            doc_id: Document ID to remove

        Raises:
            ValueError: If document not found
        """
        if doc_id not in self.documents:
            raise ValueError(f"Document {doc_id} not found")

        doc = self.documents.pop(doc_id)

        # Remove file
        file_path = Path(doc.path)
        if file_path.exists():
            file_path.unlink()
            logger.info(f"Removed document file: {doc.path}")

        self._save_documents_metadata()

        # Rebuild vector store
        try:
            all_chunks = []
            for remaining_doc_id, remaining_doc in self.documents.items():
                chunks = self._load_document(remaining_doc.path, remaining_doc_id)
                all_chunks.extend(chunks)

            if not all_chunks:
                self.vector_store = FAISS.from_texts(
                    ["Initial empty index"], self.embeddings
                )
            else:
                self.vector_store = FAISS.from_documents(all_chunks, self.embeddings)

            self.vector_store.save_local(str(self.index_path))
            logger.info(f"Removed document {doc.name} and rebuilt vector store")

        except Exception as e:
            logger.error(f"Error rebuilding vector store after document removal: {e}")
            raise

    def _load_document(self, file_path: str, doc_id: str) -> List[Document]:
        """
        Load and chunk a document.

        Args:
            file_path: Path to document
            doc_id: Document ID

        Returns:
            List of document chunks
        """
        try:
            # Select appropriate loader
            if file_path.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith(".txt"):
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                raise DocumentProcessingError(f"Unsupported file type: {file_path}")

            # Load document
            documents = loader.load()
            logger.debug(f"Loaded {len(documents)} pages from {file_path}")

            # Split into chunks
            chunks = self.text_splitter.split_documents(documents)
            logger.debug(f"Split into {len(chunks)} chunks")

            # Add metadata
            for chunk in chunks:
                chunk.metadata["doc_id"] = doc_id
                chunk.metadata["source"] = file_path

            return chunks

        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise DocumentProcessingError(f"Failed to load document: {e}") from e

    def get_relevant_context(
        self, query: str, retrieval_params: Optional[Dict] = None
    ) -> Tuple[str, List[Document]]:
        """
        Retrieve relevant context for a query.

        Args:
            query: User query
            retrieval_params: Optional retrieval parameters

        Returns:
            Tuple of (context_string, source_documents)
        """
        if not self.documents:
            logger.debug("No documents available for retrieval")
            return "", []

        # Build retrieval config
        retrieval_config = {
            "k": self.settings.retrieval_k,
            "fetch_k": self.settings.retrieval_fetch_k,
            "mmr_lambda": self.settings.retrieval_mmr_lambda,
        }
        if retrieval_params:
            retrieval_config.update(retrieval_params)

        try:
            # Create retriever
            retriever = self.vector_store.as_retriever(
                search_type=self.settings.retrieval_search_type,
                search_kwargs={
                    "k": retrieval_config["k"],
                    "fetch_k": retrieval_config["fetch_k"],
                    "lambda_mult": retrieval_config["mmr_lambda"],
                },
            )

            # Retrieve documents
            docs = retriever.invoke(query)
            logger.debug(f"Retrieved {len(docs)} documents for query")

            # Format context
            context = "\n\n".join(
                [doc.page_content.replace("\n", " ") for doc in docs]
            )

            return context, docs

        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return "", []

    def _generate_chat_summary(
        self, user_id: str, new_messages: List[Dict]
    ) -> str:
        """Generate a summary of chat history using the LLM."""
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

        summary_prompt = f"""Previous conversation summary: {current_summary}

New messages to incorporate:
{messages_text}

Please provide a concise summary of the entire conversation, incorporating both the previous summary and new messages.
Focus on key points, questions asked, and important information shared."""

        try:
            response = self.llm.invoke(summary_prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"Error generating chat summary: {e}")
            return current_summary

    def _update_chat_summary(self, user_id: str, messages: List[Dict]):
        """Update chat summary for a user when necessary."""
        if user_id not in self.chat_summaries:
            self.chat_summaries[user_id] = ChatSummary()

        summary_obj = self.chat_summaries[user_id]
        new_message_count = len(messages)

        if (
            new_message_count - summary_obj.last_summary_count
            >= self.settings.summary_threshold
        ):
            new_messages = messages[summary_obj.last_summary_count :]
            summary_obj.summary = self._generate_chat_summary(user_id, new_messages)
            summary_obj.last_summary_count = new_message_count
            logger.debug(f"Updated chat summary for user {user_id}")

        summary_obj.message_count = new_message_count

    def format_chat_history(self, history: List[Dict]) -> str:
        """Format chat history into a string for the prompt."""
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
        sample_params: Optional[Dict] = None,
        retrieval_params: Optional[Dict] = None,
        **kwargs,
    ) -> Iterator[str]:
        """
        Chat with the RAG system (streaming).

        Args:
            user_id: User identifier
            query: User query
            history: Chat history
            sample_params: LLM sampling parameters
            retrieval_params: Retrieval parameters
            **kwargs: Additional parameters

        Yields:
            Response tokens
        """
        history = history or []

        # Set default sampling parameters if not provided
        if not sample_params:
            sample_params = {
                "temperature": self.settings.llm_temperature,
                "top_p": self.settings.llm_top_p,
                "top_k": self.settings.llm_top_k,
            }

        # Update chat summary
        self._update_chat_summary(user_id, history)

        # Get summary and recent messages
        current_summary = (
            self.chat_summaries[user_id].summary
            if user_id in self.chat_summaries
            else ""
        )
        recent_messages = history[-(self.settings.max_history_messages - 2) : -2] if history else []
        formatted_recent = self.format_chat_history(recent_messages)

        # Retrieve context
        context, source_docs = self.get_relevant_context(query, retrieval_params)

        # Select template
        template = self.chat_template if context else self.vanilla_template

        # Format chat history with summary
        if current_summary:
            chat_history = f"<|start_header_id|>system<|end_header_id|>\n\n{current_summary}<|eot_id|>\n\n{formatted_recent}"
        else:
            chat_history = formatted_recent

        # Build prompt
        prompt = template.format(
            system_prompt=self.system_prompt,
            chat_history=chat_history,
            retrieved_context=context,
            user_query=query,
        )

        # Log telemetry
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

        # Stream response
        try:
            # Wrap sampling parameters in 'options' dict for Ollama client
            llm = self.llm.bind(options=sample_params)
            response_generator = llm.stream(prompt)

            for chunk in response_generator:
                yield chunk.content
        except Exception as e:
            logger.error(f"Error during chat streaming: {e}")
            yield f"Error: {str(e)}"
