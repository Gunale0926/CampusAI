import shutil
import tempfile
import uuid
from pathlib import Path
import gradio as gr
from rag.system import RAGSystem

def create_gui():
    rag_system = RAGSystem()

    def get_current_documents():
        return [
            [doc["name"], doc["type"], doc["id"], doc["chunks"], doc["added_at"]]
            for doc in rag_system.get_documents()
        ]

    def add_document(file, doc_type):
        if not file:
            return get_current_documents(), "Please select a file to upload"

        temp_dir = tempfile.mkdtemp()
        temp_path = None

        try:
            if isinstance(file, str):
                file_path = file
                file_name = Path(file).name
            else:
                temp_path = Path(temp_dir) / Path(file.name).name
                shutil.copy2(file.name, temp_path)
                file_path = str(temp_path)
                file_name = file.name

            rag_system.add_document(file_path, doc_type)
            return get_current_documents(), f"Successfully added {file_name}"

        except Exception as e:
            return get_current_documents(), f"Error adding document: {str(e)}"
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
            Path(temp_dir).rmdir()

    def remove_document(event: gr.SelectData):
        try:
            docs = get_current_documents()
            if 0 <= event.index[0] < len(docs):
                doc_id = docs[event.index[0]][2]
                rag_system.remove_document(doc_id)
                return get_current_documents(), "Successfully removed document"
            return get_current_documents(), "Invalid selection"
        except Exception as e:
            return get_current_documents(), f"Error removing document: {str(e)}"

    def chat_stream(
        message,
        history,
        user_id,
        temperature,
        top_p,
        top_k,
        retrieval_k,
        mmr_lambda,
        fetch_k,
        semantic_weight,
        keyword_weight,
    ):
        if not user_id:
            user_id = str(uuid.uuid4())

        sampling_params = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        retrieval_params = {
            "k": retrieval_k,
            "fetch_k": fetch_k,
            "mmr_lambda": mmr_lambda,
        }

        history = history or []
        history.append({"role": "user", "content": message})  # Add the user message
        history.append({"role": "assistant", "content": ""})  # Placeholder for bot response

        response_generator = rag_system.chat(
            user_id=user_id,
            query=message,
            history=history,
            sampling_params=sampling_params,
            retrieval_params=retrieval_params,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        for partial_response in response_generator:
            history[-1]["content"] += partial_response  # Append to the last assistant message
            yield history

    with gr.Blocks() as demo:
        gr.Markdown("# SemGPT Chatbot Interface")
        gr.Markdown("Copyright (c) SemAI 2024. Work in progress.")
        gr.Markdown("*SemGPT can make mistakes. Please verify the information before using it.*")

        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("## Chat")
                chatbot = gr.Chatbot(
                    height=600,
                    type="messages",
                    layout="bubble",
                    show_copy_button=True,
                    show_copy_all_button=True,
                    avatar_images=(None, "./assets/assistant.svg"),
                )
                user_id = gr.Textbox(visible=False)

                with gr.Row():
                    msg = gr.Textbox(
                        show_label=False, placeholder="Enter your message...", scale=4
                    )
                    send = gr.Button("Send", scale=1)

                with gr.Accordion("Advanced Settings", open=False):
                    with gr.Tab("LLM Parameters"):
                        temperature = gr.Slider(
                            0.0, 2.0, 0.3, step=0.01, label="Temperature"
                        )
                        top_p = gr.Slider(0.0, 1.0, 0.2, step=0.01, label="Top P")
                        top_k = gr.Slider(1, 100, 20, step=1, label="Top K")

                    with gr.Tab("Retrieval Parameters"):
                        retrieval_k = gr.Slider(
                            1, 100, 10, step=1, label="Retrieved Documents"
                        )
                        mmr_lambda = gr.Slider(
                            0.0, 1.0, 0.8, step=0.05, label="MMR Diversity (λ)"
                        )
                        fetch_k = gr.Slider(
                            10, 200, 60, step=5, label="Initial Fetch Size"
                        )

                    with gr.Tab("Weights"):
                        semantic_weight = gr.Slider(
                            0.0, 1.0, 0.6, step=0.1, label="Semantic Weight"
                        )
                        keyword_weight = gr.Slider(
                            0.0, 1.0, 0.4, step=0.1, label="Keyword Weight"
                        )

            with gr.Column(scale=1):
                gr.Markdown("## Document Management")
                gr.Markdown("Click on a document to remove it")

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

            with gr.Column(scale=1):
                gr.Markdown("## Debugging Information")
                debug_info_display = gr.Textbox(
                    label="Debugging Info",
                    interactive=False,
                    lines=15,
                    value="No debug info available.",
                )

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
            semantic_weight,
            keyword_weight,
        ]

        chat_outputs = chatbot

        send.click(chat_stream, inputs=chat_inputs, outputs=chat_outputs)
        msg.submit(chat_stream, inputs=chat_inputs, outputs=chat_outputs)

        send.click(lambda *args: "", inputs=[], outputs=[msg])  # Clear the input box after sending
        msg.submit(lambda *args: "", inputs=[], outputs=[msg])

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

    return demo


if __name__ == "__main__":
    create_gui().launch(share=True)
