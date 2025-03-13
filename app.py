"""
Improved Gradio UI for CampusAI with better UX and error handling.
"""

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Optional, List, Dict

import gradio as gr

from config import get_settings
from rag.system import RAGSystem, DocumentProcessingError, VectorStoreError
from utils.logging import setup_logging, get_logger


# Setup logging
setup_logging()
logger = get_logger(__name__)


def create_gui():
    """Create and configure the Gradio interface."""
    settings = get_settings()

    # Initialize RAG system
    try:
        rag_system = RAGSystem()
        logger.info("RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise

    def get_current_documents():
        """Get formatted list of current documents."""
        try:
            docs = rag_system.get_documents()
            return [
                [
                    doc["name"],
                    doc["type"].upper(),
                    doc["id"][:8] + "...",  # Shortened ID
                    doc["chunks"],
                    f"{doc['size_bytes'] / 1024:.1f} KB",
                    doc["added_at"],
                ]
                for doc in docs
            ]
        except Exception as e:
            logger.error(f"Error getting documents: {e}")
            return []

    def add_document(file, doc_type: str):
        """
        Add a document to the RAG system.

        Args:
            file: Uploaded file
            doc_type: Document type (pdf/txt)

        Returns:
            Tuple of (updated documents list, status message)
        """
        if not file:
            return get_current_documents(), "⚠️ Please select a file to upload"

        temp_dir = tempfile.mkdtemp()
        temp_path = None

        try:
            # Handle file upload
            if isinstance(file, str):
                file_path = file
                file_name = Path(file).name
            else:
                temp_path = Path(temp_dir) / Path(file.name).name
                shutil.copy2(file.name, temp_path)
                file_path = str(temp_path)
                file_name = file.name

            # Validate file type
            if doc_type == "pdf" and not file_name.endswith(".pdf"):
                return get_current_documents(), "⚠️ Please upload a PDF file"
            elif doc_type == "txt" and not file_name.endswith(".txt"):
                return get_current_documents(), "⚠️ Please upload a text file"

            # Add document
            logger.info(f"Adding document: {file_name}")
            doc_id = rag_system.add_document(file_path, doc_type)

            return get_current_documents(), f"✅ Successfully added '{file_name}'"

        except DocumentProcessingError as e:
            logger.error(f"Document processing error: {e}")
            return get_current_documents(), f"❌ Error processing document: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error adding document: {e}")
            return get_current_documents(), f"❌ Unexpected error: {str(e)}"
        finally:
            # Cleanup
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
            if Path(temp_dir).exists():
                try:
                    Path(temp_dir).rmdir()
                except:
                    pass

    def remove_document(event: gr.SelectData):
        """
        Remove a document from the RAG system.

        Args:
            event: Gradio select event

        Returns:
            Tuple of (updated documents list, status message)
        """
        try:
            docs = get_current_documents()
            if not docs:
                return get_current_documents(), "⚠️ No documents to remove"

            if 0 <= event.index[0] < len(docs):
                # Extract full doc_id from the stored documents
                doc_list = rag_system.get_documents()
                doc_id = doc_list[event.index[0]]["id"]
                doc_name = doc_list[event.index[0]]["name"]

                logger.info(f"Removing document: {doc_name} ({doc_id})")
                rag_system.remove_document(doc_id)

                return get_current_documents(), f"✅ Successfully removed '{doc_name}'"

            return get_current_documents(), "⚠️ Invalid selection"

        except ValueError as e:
            logger.error(f"Document not found: {e}")
            return get_current_documents(), f"❌ Document not found: {str(e)}"
        except Exception as e:
            logger.error(f"Error removing document: {e}")
            return get_current_documents(), f"❌ Error removing document: {str(e)}"

    def chat_stream(
        message: str,
        history: List[Dict],
        user_id: str,
        temperature: float,
        top_p: float,
        top_k: int,
        retrieval_k: int,
        mmr_lambda: float,
        fetch_k: int,
    ):
        """
        Stream chat responses from the RAG system.

        Args:
            message: User message
            history: Chat history
            user_id: User identifier
            temperature: LLM temperature
            top_p: LLM top-p
            top_k: LLM top-k
            retrieval_k: Number of documents to retrieve
            mmr_lambda: MMR diversity parameter
            fetch_k: Initial fetch size for MMR

        Yields:
            Updated chat history
        """
        if not message or not message.strip():
            yield history
            return

        # Generate user ID if not provided
        if not user_id:
            user_id = str(uuid.uuid4())

        # Prepare parameters
        sampling_params = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
        retrieval_params = {
            "k": retrieval_k,
            "fetch_k": fetch_k,
            "mmr_lambda": mmr_lambda,
        }

        # Add user message to history
        history = history or []
        history.append({"role": "user", "content": message})
        yield history

        # Add assistant message placeholder
        history.append({"role": "assistant", "content": ""})

        try:
            # Stream response
            response_generator = rag_system.chat(
                user_id=user_id,
                query=message,
                history=history,
                sample_params=sampling_params,
                retrieval_params=retrieval_params,
            )

            for partial_response in response_generator:
                history[-1]["content"] += partial_response
                yield history

        except Exception as e:
            logger.error(f"Error during chat: {e}")
            history[-1]["content"] = f"❌ Error: {str(e)}\n\nPlease try again or contact support."
            yield history

    # Build Gradio interface
    with gr.Blocks(
        title="CampusAI - Wyoming Seminary AI Assistant",
        theme=gr.themes.Soft(),
    ) as demo:
        # Header
        gr.Markdown("# 🎓 CampusAI - Wyoming Seminary AI Assistant")
        gr.Markdown(
            "*Developed by the SemAI Club • Powered by LLaMA 3.1 via Ollama*"
        )
        gr.Markdown(
            "**Note:** CampusAI can make mistakes. Please verify critical information."
        )

        # Hidden user ID state
        user_id = gr.State(value="")

        with gr.Row():
            # Left column: Chat interface
            with gr.Column(scale=2):
                gr.Markdown("## 💬 Chat")

                chatbot = gr.Chatbot(
                    height=550,
                    type="messages",
                    layout="bubble",
                    show_copy_button=True,
                    show_copy_all_button=True,
                    avatar_images=(None, "./assets/assistant.svg"),
                    placeholder="Start a conversation with CampusAI...",
                )

                with gr.Row():
                    msg = gr.Textbox(
                        show_label=False,
                        placeholder="Type your message here...",
                        scale=4,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    with gr.Tab("🤖 LLM Parameters"):
                        gr.Markdown(
                            "*Adjust these parameters to control the model's response generation*"
                        )
                        temperature = gr.Slider(
                            0.0,
                            2.0,
                            value=settings.llm_temperature,
                            step=0.01,
                            label="Temperature",
                            info="Higher = more creative, Lower = more focused",
                        )
                        top_p = gr.Slider(
                            0.0,
                            1.0,
                            value=settings.llm_top_p,
                            step=0.01,
                            label="Top P",
                            info="Nucleus sampling threshold",
                        )
                        top_k = gr.Slider(
                            1,
                            100,
                            value=settings.llm_top_k,
                            step=1,
                            label="Top K",
                            info="Number of top tokens to consider",
                        )

                    with gr.Tab("📚 Retrieval Parameters"):
                        gr.Markdown(
                            "*Configure how documents are retrieved and ranked*"
                        )
                        retrieval_k = gr.Slider(
                            1,
                            20,
                            value=settings.retrieval_k,
                            step=1,
                            label="Retrieved Documents",
                            info="Number of document chunks to retrieve",
                        )
                        mmr_lambda = gr.Slider(
                            0.0,
                            1.0,
                            value=settings.retrieval_mmr_lambda,
                            step=0.01,
                            label="MMR Diversity (λ)",
                            info="0 = maximum diversity, 1 = maximum relevance",
                        )
                        fetch_k = gr.Slider(
                            10,
                            400,
                            value=settings.retrieval_fetch_k,
                            step=10,
                            label="Initial Fetch Size",
                            info="Number of candidates before MMR reranking",
                        )

            # Right column: Document management
            with gr.Column(scale=1):
                gr.Markdown("## 📄 Document Management")
                gr.Markdown("*Click on a document row to remove it*")

                docs_table = gr.Dataframe(
                    headers=["Name", "Type", "ID", "Chunks", "Size", "Added At"],
                    datatype=["str", "str", "str", "number", "str", "str"],
                    interactive=False,
                    wrap=True,
                    value=get_current_documents,
                )

                status_msg = gr.Textbox(
                    label="Status",
                    interactive=False,
                    placeholder="Status messages will appear here...",
                )

                with gr.Accordion("➕ Add Documents", open=True):
                    with gr.Tab("PDF"):
                        pdf_upload = gr.File(
                            label="Upload PDF",
                            file_types=[".pdf"],
                            type="filepath",
                        )
                        add_pdf_btn = gr.Button("Add PDF", variant="primary")

                    with gr.Tab("Text"):
                        text_upload = gr.File(
                            label="Upload Text File",
                            file_types=[".txt"],
                            type="filepath",
                        )
                        add_text_btn = gr.Button("Add Text", variant="primary")

                # System info
                gr.Markdown("---")
                gr.Markdown("### ℹ️ System Information")
                gr.Markdown(f"**LLM Model:** {settings.llm_model}")
                gr.Markdown(f"**Embedding Model:** {settings.embedding_model}")
                gr.Markdown(f"**Vector Store:** FAISS")

        # Event handlers
        chat_inputs = [
            msg,
            chatbot,
            user_id,
            temperature,
            top_p,
            top_k,
            retrieval_k,
            mmr_lambda,
            fetch_k,
        ]

        # Chat events
        send_btn.click(chat_stream, inputs=chat_inputs, outputs=[chatbot])
        msg.submit(chat_stream, inputs=chat_inputs, outputs=[chatbot])

        # Clear message box after sending
        send_btn.click(lambda: "", inputs=[], outputs=[msg])
        msg.submit(lambda: "", inputs=[], outputs=[msg])

        # Document management events
        add_pdf_btn.click(
            add_document,
            inputs=[pdf_upload, gr.Textbox(value="pdf", visible=False)],
            outputs=[docs_table, status_msg],
        )

        add_text_btn.click(
            add_document,
            inputs=[text_upload, gr.Textbox(value="txt", visible=False)],
            outputs=[docs_table, status_msg],
        )

        docs_table.select(remove_document, None, [docs_table, status_msg])

    return demo


def main():
    """Main entry point."""
    settings = get_settings()

    logger.info("Starting CampusAI application")
    logger.info(f"Environment: {settings.environment}")
    logger.info(f"Debug mode: {settings.debug}")

    try:
        demo = create_gui()
        demo.launch(
            server_name=settings.gradio_server_name,
            server_port=settings.gradio_server_port,
            share=settings.gradio_share,
            auth=settings.get_gradio_auth(),
        )
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise


if __name__ == "__main__":
    main()
