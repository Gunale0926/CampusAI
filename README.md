## About This Project

**CampusAI** is an advanced AI-powered chatbot system designed to provide comprehensive support for the Wyoming Seminary community. Built with a focus on innovation, ethical usage, and user-centric design, SemGPT leverages state-of-the-art AI technologies to assist students, faculty, and staff in various tasks, from administrative support to academic guidance. 

CampusAI is a blend of cutting-edge large language models, semantic search techniques, and intuitive user interfaces, designed to deliver accurate, relevant, and contextually rich responses.

---

## Features

1. **AI-Powered Chatbot**  
   - Responds to user queries with precision and relevance.
   - Maintains conversational context for continuity and clarity.
   - Balances semantic and keyword-based retrieval methods for optimal results.

2. **Document Management**  
   - Seamless upload and indexing of PDF and text documents.
   - Efficient search and retrieval of document chunks using FAISS-based vector stores.

3. **Customizable Settings**  
   - Advanced controls for temperature, top-k, top-p, and other LLM parameters.
   - Flexible retrieval configurations with adjustable semantic and keyword weights.

4. **GUI Integration**  
   - User-friendly interface built with Gradio.
   - Interactive document table with upload and deletion capabilities.

5. **Debugging and Transparency**  
   - Debugging info displayed in real-time for traceability.
   - Context and sources previewed for user awareness.

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/stardust-blue/CampusAI.git
   cd CampusAI/
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure the following are pre-installed:
   - Python 3.8+
   - spaCy language model (`en_core_web_sm`):  
     ```bash
     python -m spacy download en_core_web_sm
     ```

4. Configure paths for documents and vector store in `system.py`.

5. Launch the application:
   ```bash
   python app.py
   ```

---

## Usage

1. **Chat Interface**:  
   Start a conversation by entering a message. Adjust LLM and retrieval settings as needed via the "Advanced Settings" panel.

2. **Document Management**:  
   - Upload PDFs or text files to add them to the system.
   - Select and remove documents as necessary.

3. **Debugging**:  
   - View retrieved contexts, sources, and system responses for better insights.

4. **Automatic Data Processing Pipeline**:  
   To process data automatically from a website, use the provided script as follows:
   ```bash
   python tools/auto_cleaning.py "https://example.com" tmp_data "data.txt"
   ```

---

## Contributions

We welcome contributions to enhance SemGPT. Follow these steps to get started:
1. Fork the repository.
2. Create a new branch:
   ```bash
   git checkout -b feature-branch
   ```
3. Submit a pull request with detailed descriptions.

---

## TODOs

See [ROADMAP.md](./ROADMAP.md)

---

## Acknowledgments

CampusAI is a collaborative effort by the SemAI Club, dedicated to fostering innovation within the Wyoming Seminary community. Special thanks to all contributors for their expertise and dedication.

---

## Contact

For inquiries or support, please contact:  
email
