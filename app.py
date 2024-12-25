import gradio as gr
from rag.system import RAGSystem
import os
from typing import List

# Initialize the RAG system
rag = RAGSystem()

def add_files(files) -> dict:
    """Add files to the RAG system."""
    file_paths = [file.name for file in files]
    try:
        rag.add_documents(file_paths)
        return {
            status_box: f"Successfully added {len(files)} documents to the system.",
            file_list: get_file_list(),
            file_input: None,  # Clear the file input
            selected_file: None  # Clear the selected file
        }
    except Exception as e:
        return {
            status_box: f"Error adding documents: {str(e)}",
            file_list: get_file_list(),
            file_input: None,
            selected_file: None
        }

def get_file_list() -> List[List[str]]:
    """Get list of files for the dataframe."""
    documents = rag.get_document_list()
    return [[doc['filename'], doc['chunks'], doc['added_at']] for doc in documents]

def refresh_file_list():
    """Refresh the file list display."""
    try:
        files = get_file_list()
        return {
            file_list: files,
            status_box: "Document list refreshed.",
            file_input: None,  # Clear the file input
            selected_file: None  # Clear the selected file
        }
    except Exception as e:
        return {
            status_box: f"Error refreshing the list: {str(e)}",
            file_list: [],  # Show empty list on error
            file_input: None,
            selected_file: None
        }

def delete_file(filename: str):
    """Delete a specific file from the system."""
    try:
        rag.delete_document(filename)
        return {
            status_box: f"Successfully deleted {filename}",
            file_list: get_file_list(),
            file_input: None,
            selected_file: None
        }
    except Exception as e:
        return {
            status_box: f"Error deleting {filename}: {str(e)}",
            file_list: get_file_list(),
            file_input: None,
            selected_file: None
        }

def query_system(question):
    """Query the RAG system."""
    try:
        response = rag.query(question)
        answer = response["answer"]
        sources = "\n\nSources:\n"
        for doc in response["source_documents"]:
            filename = os.path.basename(doc.metadata.get('source', 'Unknown source'))
            page_num = doc.metadata.get('page', '')
            sources += f"- {filename} (page {page_num})\n" if page_num else f"- {filename}\n"
        return answer + sources
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"Error querying the system: {str(e)}"

def clear_system():
    """Clear all documents from the system."""
    try:
        rag.clear_vector_store()
        return {
            status_box: "Successfully cleared all documents from the system.",
            file_list: get_file_list(),
            file_input: None,
            selected_file: None
        }
    except Exception as e:
        return {
            status_box: f"Error clearing the system: {str(e)}",
            file_list: get_file_list(),
            file_input: None,
            selected_file: None
        }

# Create the Gradio interface
with gr.Blocks(title="RAG Document Management System") as demo:
    gr.Markdown("# RAG Document Management System")
    
    # Global status box for all operations
    status_box = gr.Textbox(label="Status", interactive=False)
    
    with gr.Tab("Document Management"):
        with gr.Row():
            # Left column for adding files
            with gr.Column():
                gr.Markdown("### Add New Documents")
                file_input = gr.File(
                    file_count="multiple",
                    label="Upload Documents"
                )
                add_button = gr.Button("Add to RAG System")
            
            # Right column for file list and management
            with gr.Column():
                gr.Markdown("### Managed Documents")
                with gr.Row():
                    refresh_button = gr.Button("🔄 Refresh", size="sm")
                file_list = gr.Dataframe(
                    headers=["Filename", "Chunks", "Added At"],
                    interactive=False,
                    wrap=True
                )
                with gr.Row():
                    delete_button = gr.Button("Delete Selected", variant="stop")
                    clear_button = gr.Button("Clear All Documents", variant="stop")
        
        # Hidden textbox for selected filename
        selected_file = gr.Textbox(visible=False)  # Store selected filename
        
        # Setup event handlers for document management
        add_button.click(
            add_files,
            inputs=[file_input],
            outputs=[status_box, file_list, file_input, selected_file]
        )
        
        refresh_button.click(
            refresh_file_list,
            outputs=[file_list, status_box, file_input, selected_file]
        )
        
        # Update selected file when clicking on dataframe
        def handle_selection(evt: gr.SelectData):
            return evt.value[0] if evt and hasattr(evt, 'value') else None
            
        file_list.select(
            handle_selection,
            None,
            selected_file
        )
        
        delete_button.click(
            delete_file,
            inputs=[selected_file],
            outputs=[status_box, file_list, file_input, selected_file]
        )
        
        clear_button.click(
            clear_system,
            outputs=[status_box, file_list, file_input, selected_file]
        )
        
    with gr.Tab("Query System"):
        question_input = gr.Textbox(
            label="Your Question",
            placeholder="Ask a question about your documents..."
        )
        query_button = gr.Button("Ask")
        query_output = gr.Textbox(label="Answer", lines=10)
        query_button.click(
            query_system,
            inputs=[question_input],
            outputs=[query_output]
        )

if __name__ == "__main__":
    demo.launch()
