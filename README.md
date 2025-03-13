# 🎓 CampusAI - Wyoming Seminary AI Assistant

<div align="center">

**An advanced, production-ready RAG (Retrieval-Augmented Generation) system designed for the Wyoming Seminary community**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.20-green.svg)](https://github.com/langchain-ai/langchain)
[![Gradio](https://img.shields.io/badge/Gradio-5.20.0-orange.svg)](https://gradio.app/)
[![License](https://img.shields.io/badge/license-Proprietary-red.svg)]()

*Developed by the SemAI Club at Wyoming Seminary*

</div>

---

## 📋 Table of Contents

- [About](#about)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

---

## 🌟 About

**CampusAI** is an advanced, production-ready AI-powered chatbot system designed to provide comprehensive support for the Wyoming Seminary community. Built with a focus on innovation, ethical usage, and user-centric design, CampusAI leverages state-of-the-art AI technologies to assist students, faculty, and staff in various tasks, from administrative support to academic guidance.

CampusAI combines cutting-edge large language models (LLaMA 3.1), semantic search using FAISS vector stores, and an intuitive Gradio-based user interface to deliver accurate, relevant, and contextually rich responses.

### Key Capabilities

- **Academic Support**: Help with course selection, scheduling, and homework guidance
- **Information Retrieval**: Quick access to school policies, events, and facilities information
- **Administrative Tasks**: Support for creating schedules, timetables, and document management
- **Ethical AI**: Designed to promote learning while maintaining academic integrity

---

## ✨ Features

### 🤖 **AI-Powered Chat Interface**
- **Context-Aware Conversations**: Maintains chat history with automatic summarization
- **Streaming Responses**: Real-time response generation for better UX
- **Hybrid Retrieval**: Combines semantic search and MMR (Maximal Marginal Relevance) for optimal results
- **Configurable Parameters**: Adjust temperature, top-p, top-k for fine-tuned responses

### 📚 **Document Management**
- **Multi-Format Support**: Upload and index PDF and text documents
- **Automatic Chunking**: Intelligent text splitting using RecursiveCharacterTextSplitter
- **Vector Store**: FAISS-based vector database for fast similarity search
- **Document Metadata**: Track document size, chunks, and timestamps

### ⚙️ **Production-Ready Architecture**
- **Configuration Management**: Environment-based settings with Pydantic
- **Comprehensive Logging**: Structured logging throughout the application
- **Error Handling**: Robust exception handling with user-friendly error messages
- **Telemetry**: Built-in usage tracking and analytics

### 🎨 **Modern Web Interface**
- **Gradio UI**: Clean, responsive interface with dark/light mode support
- **Real-Time Updates**: Live document table and status messages
- **Advanced Controls**: Collapsible settings panel for power users
- **Mobile Friendly**: Responsive design works on all devices

---

## 🏗️ Architecture

CampusAI uses a modern, modular architecture built on industry-standard frameworks:

```
┌─────────────────────────────────────────────┐
│          Gradio Web Interface               │
│  (app_v2.py - Enhanced UX & Error Handling) │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│         RAG System (rag/system_v2.py)       │
├─────────────────────────────────────────────┤
│  • Document Processing (PDF/TXT)            │
│  • Text Chunking (RecursiveCharacterSplitter)│
│  • Vector Store (FAISS)                     │
│  • Embeddings (Ollama - nomic-embed-text)   │
│  • LLM Integration (Ollama - LLaMA 3.1)     │
│  • Chat History & Summarization             │
└──────────────────┬──────────────────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│        Supporting Components                 │
├─────────────────────────────────────────────┤
│  • Configuration (config.py)                 │
│  • Logging (utils/logging.py)                │
│  • Telemetry (rag/telemetry.py)             │
│  • Data Processing Pipeline (tools/)         │
└─────────────────────────────────────────────┘
```

### Technology Stack

- **LLM Framework**: LangChain 0.3.20
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Ollama (nomic-embed-text:v1.5)
- **Language Model**: Ollama (llama3.1:8b)
- **Web Interface**: Gradio 5.20.0
- **Configuration**: Pydantic Settings
- **Data Processing**: pandas, spaCy

---

## 🚀 Installation

### Prerequisites

- **Python**: 3.9 or higher
- **Ollama**: Installed and running locally
- **Git**: For cloning the repository
- **Memory**: At least 8GB RAM recommended

### Step 1: Install Ollama

Download and install Ollama from [ollama.ai](https://ollama.ai/)

```bash
# Pull required models
ollama pull llama3.1:8b
ollama pull nomic-embed-text:v1.5
```

### Step 2: Clone the Repository

```bash
git clone https://github.com/Gunale0926/CampusAI.git
cd CampusAI
```

### Step 3: Install Dependencies

#### Option A: Using UV (Recommended - 10x faster!)

[UV](https://docs.astral.sh/uv/) is an extremely fast Python package manager. See [UV_GUIDE.md](UV_GUIDE.md) for details.

```bash
# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create environment and install all dependencies
uv sync

# Install spaCy language model
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

#### Option B: Using pip (Traditional method)

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install spaCy language model
python -m spacy download en_core_web_sm
```

### Step 4: Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your preferred settings
nano .env  # or use your preferred editor
```

### Step 5: Initialize Data Directories

```bash
# The application will create these automatically, but you can create them manually:
mkdir -p data/documents data/faiss_index data/telemetry
```

---

## ⚙️ Configuration

CampusAI uses environment variables for configuration. Edit `.env` to customize:

### Core Settings

```bash
# Application
APP_NAME=CampusAI
ENVIRONMENT=production
DEBUG=false

# LLM Configuration
LLM_MODEL=llama3.1:8b
LLM_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.3
LLM_TOP_P=0.2
LLM_TOP_K=20

# Embedding Configuration
EMBEDDING_MODEL=nomic-embed-text:v1.5
EMBEDDING_BASE_URL=http://localhost:11434

# Retrieval Configuration
RETRIEVAL_K=5
RETRIEVAL_FETCH_K=100
RETRIEVAL_MMR_LAMBDA=0.7

# Gradio UI
GRADIO_SHARE=false
GRADIO_SERVER_NAME=127.0.0.1
GRADIO_SERVER_PORT=7860
# GRADIO_AUTH=username:password  # Uncomment for authentication
```

### Advanced Configuration

For detailed configuration options, see [config.py](config.py).

---

## 💻 Usage

### Running the Application

#### Using UV (Recommended)

```bash
uv run python app_v2.py
# OR use the configured entry point
uv run campusai
```

#### Using the New Refactored Version

```bash
python app_v2.py
```

#### Using the Legacy Version

```bash
python app.py
```

The application will be available at `http://localhost:7860`

### Chat Interface

1. **Start a Conversation**: Type your message in the chat box
2. **Upload Documents**: Use the document management panel to add PDFs or text files
3. **Adjust Settings**: Open "Advanced Settings" to fine-tune LLM and retrieval parameters
4. **View Status**: Monitor document uploads and system status in the status panel

### Document Management

#### Adding Documents

1. Click on the "Add Documents" accordion
2. Select "PDF" or "Text" tab
3. Choose a file to upload
4. Click "Add PDF" or "Add Text"

#### Removing Documents

1. Click on any row in the documents table
2. The document will be removed and the vector store will be rebuilt

### Command-Line Tools

#### Automatic Data Processing Pipeline

Process documents from a website:

```bash
python tools/auto_cleaning.py "https://example.com" tmp_data "output.txt"
```

This pipeline includes:
- Web crawling
- Duplicate removal
- File combination
- Text chunking with spaCy
- Ollama-based text cleaning

---

## 📁 Project Structure

```
CampusAI/
├── app.py                      # Legacy Gradio application
├── app_v2.py                   # Refactored Gradio application (recommended)
├── config.py                   # Configuration management
├── gendata.py                  # Claude batch API dataset generator
├── prompts.json                # Prompt configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Example environment configuration
├── .gitignore                  # Git ignore file
│
├── rag/                        # RAG system modules
│   ├── __init__.py
│   ├── system.py              # Legacy RAG system
│   ├── system_v2.py           # Refactored RAG system (recommended)
│   └── telemetry.py           # Telemetry and logging
│
├── utils/                      # Utility modules
│   ├── __init__.py
│   └── logging.py             # Centralized logging
│
├── tools/                      # Data processing utilities
│   ├── auto_cleaning.py       # Orchestration pipeline
│   ├── crawler.py             # Web crawler
│   ├── remove_duplicates.py   # Deduplication
│   ├── combine_files.py       # File merger
│   ├── chunker.py             # Text chunking
│   └── data_cleaner.py        # Ollama-based cleaning
│
├── data/                       # Data storage (gitignored)
│   ├── documents/             # Uploaded documents
│   ├── faiss_index/           # Vector store
│   ├── docs_metadata.json     # Document metadata
│   └── telemetry/             # Usage logs
│
└── assets/                     # Static assets
    └── assistant.svg          # Chat avatar
```

---

## 🛠️ Development

### Code Structure

The refactored codebase (`app_v2.py` and `rag/system_v2.py`) includes:

- **Type Hints**: Full type annotations for better IDE support
- **Error Handling**: Custom exceptions and comprehensive error messages
- **Logging**: Structured logging with configurable levels
- **Configuration**: Environment-based configuration with validation
- **Modularity**: Clear separation of concerns

### Running in Development Mode

```bash
# Enable debug mode in .env
DEBUG=true
LOG_LEVEL=DEBUG

python app_v2.py
```

### Code Quality

```bash
# Format code with ruff
ruff format .

# Lint code
ruff check .
```

### Adding New Features

1. Create a new branch: `git checkout -b feature-name`
2. Make your changes following the existing code structure
3. Test thoroughly with both `app_v2.py` and the legacy `app.py`
4. Update documentation as needed
5. Submit a pull request

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Ollama Connection Error

**Problem**: `Failed to initialize LLM: Connection refused`

**Solution**:
```bash
# Check if Ollama is running
ollama list

# Start Ollama if not running
ollama serve

# Verify models are installed
ollama pull llama3.1:8b
ollama pull nomic-embed-text:v1.5
```

#### 2. Vector Store Error

**Problem**: `Invalid or corrupted vector store`

**Solution**:
```bash
# Remove corrupted vector store
rm -rf data/faiss_index

# Restart the application (it will rebuild)
python app_v2.py
```

#### 3. Document Upload Fails

**Problem**: `Error adding document: not enough values to unpack`

**Solution**: This was a bug in the legacy telemetry system. Use `app_v2.py` which has this fixed.

#### 4. Import Errors

**Problem**: `ModuleNotFoundError: No module named 'config'`

**Solution**:
```bash
# Ensure you're in the project root directory
pwd  # Should show /path/to/CampusAI

# Reinstall dependencies
pip install -r requirements.txt
```

### Getting Help

- **Issues**: Report bugs on [GitHub Issues](https://github.com/Gunale0926/CampusAI/issues)
- **Logs**: Check `campusai.log` for detailed error messages
- **Community**: Contact the SemAI Club

---

## 🤝 Contributing

We welcome contributions to enhance CampusAI! Follow these steps:

1. **Fork the Repository**
   ```bash
   # Fork on GitHub, then clone your fork
   git clone https://github.com/YOUR_USERNAME/CampusAI.git
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Your Changes**
   - Follow the existing code style
   - Add type hints
   - Include proper error handling
   - Update documentation

4. **Test Your Changes**
   ```bash
   # Test with the new application
   python app_v2.py

   # Verify backward compatibility
   python app.py
   ```

5. **Commit and Push**
   ```bash
   git add .
   git commit -m "feat: your feature description"
   git push origin feature/your-feature-name
   ```

6. **Submit a Pull Request**
   - Provide a clear description of your changes
   - Reference any related issues
   - Wait for review from maintainers

### Development Guidelines

- **Code Style**: Follow PEP 8
- **Type Hints**: Use type annotations
- **Documentation**: Update README and docstrings
- **Testing**: Test thoroughly before submitting
- **Commits**: Use conventional commit messages

---

## 📝 License

**Copyright © 2024-2025 Wyoming Seminary, SemAI Club**

This is proprietary software. Do not distribute without authorization.

**PROPRIETARY DATA - WORK IN PROGRESS**

---

## 🙏 Acknowledgments

CampusAI is a collaborative effort by the **SemAI Club**, dedicated to fostering innovation within the Wyoming Seminary community.

### Special Thanks

- **SemAI Club Members**: For their expertise and dedication
- **Wyoming Seminary**: For supporting innovation
- **Open Source Community**: For the amazing tools (LangChain, Ollama, Gradio)

### Built With

- [LangChain](https://github.com/langchain-ai/langchain) - RAG framework
- [Ollama](https://ollama.ai/) - Local LLM inference
- [Gradio](https://gradio.app/) - Web interface
- [FAISS](https://github.com/facebookresearch/faiss) - Vector similarity search
- [spaCy](https://spacy.io/) - NLP processing

---

## 📬 Contact

For inquiries, support, or collaboration opportunities:

- **Email**: [Contact Information]
- **GitHub Issues**: [https://github.com/Gunale0926/CampusAI/issues](https://github.com/Gunale0926/CampusAI/issues)
- **SemAI Club**: Wyoming Seminary

---

<div align="center">

**Made with ❤️ by the SemAI Club at Wyoming Seminary**

*Empowering education through ethical AI*

</div>
