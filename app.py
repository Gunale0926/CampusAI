import shutil
import tempfile
import uuid
from pathlib import Path

import gradio as gr

from rag.system import RAGSystem

rag_system = RAGSystem()


def get_current_documents():
    docs = rag_system.get_documents()
    return [
        [doc["name"], doc["type"], doc["id"], doc["chunks"], doc["added_at"]]
        for doc in docs
    ]


def add_document(file, doc_type):
    if not file:
        return get_current_documents(), "Please select a file to upload"

    temp_dir = tempfile.mkdtemp()
    temp_path = None

    try:
        # Handle uploaded file
        if isinstance(file, str):
            # File is already a path
            file_path = file
            file_name = Path(file).name
        else:
            # Create temp file from upload
            temp_path = Path(temp_dir) / Path(file.name).name
            shutil.copy2(file.name, temp_path)
            file_path = str(temp_path)
            file_name = file.name

        rag_system.add_document(file_path, doc_type)
        return get_current_documents(), f"Successfully added {file_name}"

    except Exception as e:
        return get_current_documents(), f"Error adding document: {str(e)}"

    finally:
        # Cleanup
        if temp_path:
            temp_path.unlink(missing_ok=True)
        Path(temp_dir).rmdir()


def remove_document(event: gr.SelectData):
    try:
        # Get the selected row data
        docs = get_current_documents()
        if 0 <= event.index[0] < len(docs):  # event.index[0] gives the row index
            doc_id = docs[event.index[0]][2]  # ID is in the third column
            rag_system.remove_document(doc_id)
            return get_current_documents(), "Successfully removed document"
        else:
            return get_current_documents(), "Invalid selection"
    except Exception as e:
        return get_current_documents(), f"Error removing document: {str(e)}"


def chat(
    message,
    history,
    user_id,
    temperature,
    top_p,
    top_k,
    retrieval_k,
    mmr_lambda,
    fetch_k,
):
    """Updated Gradio chat function that keeps sources separate from chat history"""
    if not user_id:
        user_id = str(uuid.uuid4())

    sampling_params = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k
    }

    retrieval_params = {
        "k": retrieval_k,
        "fetch_k": fetch_k,
        "mmr_lambda": mmr_lambda
    }

    # Initialize history if None
    if history is None:
        history = []

    # Get chat response with history
    response = rag_system.chat(
        user_id=user_id,
        query=message,
        history=history,
        sampling_params=sampling_params,
        retrieval_params=retrieval_params
    )
    
    # Extract the actual response content
    if hasattr(response["answer"], "content"):
        answer_content = response["answer"].content
    else:
        answer_content = str(response["answer"])

    # Format sources for display in UI (but don't include in history)
    sources = [doc.metadata.get('source', 'Unknown source') 
              for doc in response["source_documents"]]
    sources_text = ""
    if sources:
        sources_text = "\n\nSources:\n" + "\n".join(f"- {source}" for source in sources)

    if response.get("context"):
        # Add context as system message if available
        context_preview = (response["context"][:500] + "..." 
                         if len(response["context"]) > 500 
                         else response["context"])
        history.append({
            "role": "system",
            "content": f"Context:\n{context_preview}"
        })

    # Add user message
    history.append({
        "role": "user",
        "content": message
    })

    # Add assistant response WITHOUT sources in the history
    history.append({
        "role": "assistant",
        "content": answer_content
    })

    # Add sources as additional information in the UI
    if sources_text:
        history.append({
            "role": "system",
            "content": sources_text
        })

    return "", history, user_id

with gr.Blocks() as demo:
    gr.Markdown("# SemGPT Demo")
    gr.Markdown("Copyright (c) SemAI 2024. Work in progress.")

    with gr.Row():
        # Chat Section
        with gr.Column(scale=2):
            gr.Markdown("## Chat")
            
            # Update Chatbot component to use message format
            chatbot = gr.Chatbot(
                height=600,
                type="messages",
                layout="bubble",
            )
            user_id = gr.Textbox(visible=False)

            with gr.Row():
                msg = gr.Textbox(
                    show_label=False,
                    placeholder="Enter your message...",
                    scale=4,
                    container=False,
                )
                send = gr.Button("Send", scale=1)

            with gr.Accordion("Advanced Settings", open=False):
                with gr.Tab("LLM Parameters"):
                    temperature = gr.Slider(
                        minimum=0.0,
                        maximum=2.0,
                        value=0.3,
                        step=0.01,
                        label="Temperature",
                    )
                    top_p = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.2, step=0.01, label="Top P"
                    )
                    top_k = gr.Slider(
                        minimum=1, maximum=100, value=20, step=1, label="Top K"
                    )

                with gr.Tab("Retrieval Parameters"):
                    retrieval_k = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=20,
                        step=1,
                        label="Number of Retrieved Documents",
                    )
                    mmr_lambda = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.8,
                        step=0.05,
                        label="MMR Diversity (λ)",
                    )
                    fetch_k = gr.Slider(
                        minimum=10,
                        maximum=200,
                        value=60,
                        step=5,
                        label="Initial Fetch Size",
                    )

        # Document Management Section
        with gr.Column(scale=1):
            gr.Markdown("## Document Management")
            gr.Markdown("Click on a document to remove it from the system.")

            docs_table = gr.Dataframe(
                headers=["Name", "Type", "ID", "Chunks", "Added At"],
                interactive=False,
                wrap=True,
                value=get_current_documents,
            )

            status_msg = gr.Textbox(label="Status", interactive=False)

            with gr.Tab("Add PDF"):
                pdf_upload = gr.File(label="Upload PDF", file_types=[".pdf"])
                add_pdf_btn = gr.Button("Add PDF")

            with gr.Tab("Add Text"):
                text_upload = gr.File(label="Upload Text", file_types=[".txt"])
                add_text_btn = gr.Button("Add Text")

    # Event handlers
    send.click(
        chat,
        inputs=[
            msg,
            chatbot,
            user_id,
            temperature,
            top_p,
            top_k,
            retrieval_k,
            mmr_lambda,
            fetch_k,
        ],
        outputs=[msg, chatbot, user_id],
    )

    msg.submit(
        chat,
        inputs=[
            msg,
            chatbot,
            user_id,
            temperature,
            top_p,
            top_k,
            retrieval_k,
            mmr_lambda,
            fetch_k,
        ],
        outputs=[msg, chatbot, user_id],
    )

    add_pdf_btn.click(
        add_document,
        inputs=[pdf_upload, gr.Textbox(value="pdf", visible=False)],
        outputs=[docs_table, status_msg],
    )

    add_text_btn.click(
        add_document,
        inputs=[text_upload, gr.Textbox(value="text", visible=False)],
        outputs=[docs_table, status_msg],
    )

    docs_table.select(remove_document, None, [docs_table, status_msg])

if __name__ == "__main__":
    demo.launch(share=True)
