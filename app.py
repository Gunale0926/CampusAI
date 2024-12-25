import gradio as gr
from rag.system import RAGSystem
import os

# Initialize the RAG system
rag = RAGSystem()


def add_files(files):
    """Add files to the RAG system."""
    file_paths = [file.name for file in files]
    try:
        rag.add_documents(file_paths)
        return f"Successfully added {len(files)} documents to the system."
    except Exception as e:
        return f"Error adding documents: {str(e)}"


def query_system(question):
    """Query the RAG system."""
    try:
        response = rag.query(question)

        # Format the response with sources
        answer = response["answer"]
        sources = "\n\nSources:\n" + "\n".join(
            f"- {doc.metadata['source']}" for doc in response["source_documents"]
        )

        return answer + sources
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"Error querying the system: {str(e)}"


def clear_system():
    """Clear all documents from the system."""
    try:
        rag.clear_vector_store()
        return "Successfully cleared all documents from the system."
    except Exception as e:
        return f"Error clearing the system: {str(e)}"


# Create the Gradio interface
with gr.Blocks(title="RAG Document Management System") as demo:
    gr.Markdown("# RAG Document Management System")

    with gr.Tab("Add Documents"):
        file_input = gr.File(file_count="multiple", label="Upload Documents")
        add_button = gr.Button("Add to RAG System")
        add_output = gr.Textbox(label="Status")
        add_button.click(add_files, inputs=[file_input], outputs=[add_output])

    with gr.Tab("Query System"):
        question_input = gr.Textbox(
            label="Your Question", placeholder="Ask a question about your documents..."
        )
        query_button = gr.Button("Ask")
        query_output = gr.Textbox(label="Answer")
        query_button.click(
            query_system, inputs=[question_input], outputs=[query_output]
        )

    with gr.Tab("System Management"):
        clear_button = gr.Button("Clear All Documents")
        clear_output = gr.Textbox(label="Status")
        clear_button.click(clear_system, outputs=[clear_output])

if __name__ == "__main__":
    demo.launch()
