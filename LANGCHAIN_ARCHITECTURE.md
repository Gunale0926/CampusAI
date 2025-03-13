# LangChain Architecture for CampusAI

## Why LangChain Over Direct Ollama?

We use **LangChain** as the framework for CampusAI's RAG system instead of the direct Ollama client. Here's why:

### ✅ Advantages of LangChain

1. **Industry Standard**
   - LangChain is the de-facto framework for production RAG systems
   - Used by thousands of companies worldwide
   - Continuous updates and improvements

2. **Better Abstractions**
   - Consistent APIs for chains, retrievers, and prompts
   - Built-in support for complex RAG patterns
   - Easier to understand and maintain code

3. **Provider Agnostic**
   - Easy to switch between Ollama, OpenAI, Anthropic, Azure, etc.
   - Same code works with different LLM providers
   - Just change configuration, not implementation

4. **Production Features**
   - Built-in callbacks and monitoring
   - Error handling and retry logic
   - Streaming support
   - Token usage tracking
   - Async operations

5. **Ecosystem Integration**
   - Seamless integration with vector stores (FAISS, Chroma, Pinecone, etc.)
   - Document loaders for various formats
   - Text splitters and embeddings
   - Pre-built chains and templates

6. **Community & Support**
   - Extensive documentation
   - Active community
   - Many examples and tutorials
   - Regular bug fixes

### ❌ Why Not Direct Ollama?

1. **More Boilerplate**: Need to implement RAG patterns manually
2. **Less Flexible**: Harder to switch LLM providers
3. **Reinventing the Wheel**: Have to rebuild standard RAG functionality
4. **Limited Ecosystem**: No integration with vector stores, loaders, etc.
5. **Maintenance**: More code to maintain and update

---

## Our LangChain Implementation

### Core Components

```python
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
```

### 1. **LLM - ChatOllama**

```python
self.llm = ChatOllama(
    model="llama3.1:8b",
    base_url="http://localhost:11434",
    temperature=0.3,
    top_p=0.2,
    top_k=20,
)
```

**Features:**
- Streaming responses
- Parameter binding with `.bind()`
- Consistent API across providers

### 2. **Embeddings - OllamaEmbeddings**

```python
self.embeddings = OllamaEmbeddings(
    model="nomic-embed-text:v1.5",
    base_url="http://localhost:11434",
)
```

**Features:**
- Batch processing
- Caching
- Consistent API for all embedding models

### 3. **Vector Store - FAISS**

```python
self.vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=self.embeddings,
)
```

**Features:**
- Fast similarity search
- MMR (Maximal Marginal Relevance) retrieval
- Persistence to disk
- Easy to swap with other vector stores

### 4. **Document Processing**

```python
# Loading
loader = PyPDFLoader(file_path)
documents = loader.load()

# Splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200,
)
chunks = text_splitter.split_documents(documents)
```

**Features:**
- Supports multiple formats (PDF, TXT, HTML, etc.)
- Intelligent chunking strategies
- Metadata preservation

### 5. **Retrieval**

```python
retriever = self.vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 100,
        "lambda_mult": 0.7,
    },
)
docs = retriever.invoke(query)
```

**Features:**
- Multiple search types (similarity, MMR, similarity score threshold)
- Configurable parameters
- Metadata filtering

---

## Key Fix: Parameter Binding

### ❌ Wrong Way (Direct Kwargs)

```python
# This DOESN'T work!
response_generator = self.llm.stream(prompt, temperature=0.5, top_p=0.9)
```

**Error:** `Client.chat() got an unexpected keyword argument 'temperature'`

### ✅ Correct Way (Using bind())

```python
# This WORKS!
if sample_params:
    llm = self.llm.bind(**sample_params)
else:
    llm = self.llm

response_generator = llm.stream(prompt)
```

**Why `bind()` Works:**
- Creates a new LLM instance with parameters bound
- LangChain's standard way to pass runtime parameters
- Works consistently across all LLM providers

---

## RAG Flow in CampusAI

```
┌─────────────────────────────────────────────────┐
│           User Query                            │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│     Embedding Generation (OllamaEmbeddings)     │
│         nomic-embed-text:v1.5                   │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│       Vector Similarity Search (FAISS)          │
│       - MMR Retrieval                           │
│       - Top K Documents                         │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│           Context Assembly                      │
│       - Format retrieved documents              │
│       - Add chat history summary                │
│       - Build prompt template                   │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│      LLM Generation (ChatOllama)                │
│         llama3.1:8b                             │
│       - Streaming response                      │
│       - Parameter binding                       │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│           Response to User                      │
└─────────────────────────────────────────────────┘
```

---

## Code Examples

### Basic Chat

```python
# Initialize RAG system
rag = RAGSystem()

# Chat with custom parameters
for token in rag.chat(
    user_id="user123",
    query="What courses are available?",
    sample_params={
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 40,
    },
    retrieval_params={
        "k": 10,
        "mmr_lambda": 0.8,
    },
):
    print(token, end="", flush=True)
```

### Adding Documents

```python
# Add a document
doc_id = rag.add_document(
    file_path="/path/to/document.pdf",
    doc_type="pdf",
)

# List documents
documents = rag.get_documents()

# Remove document
rag.remove_document(doc_id)
```

### Custom Retrieval

```python
# Get relevant context
context, source_docs = rag.get_relevant_context(
    query="What is the graduation requirement?",
    retrieval_params={
        "k": 5,
        "fetch_k": 100,
        "mmr_lambda": 0.7,
    },
)

print(f"Found {len(source_docs)} relevant documents")
print(f"Context length: {len(context)} characters")
```

---

## Benefits for CampusAI

1. **Maintainability**: Clean, standard code that's easy to understand
2. **Scalability**: Easy to add more documents and users
3. **Flexibility**: Can switch to cloud LLMs (OpenAI, Anthropic) without major changes
4. **Features**: Built-in streaming, error handling, and monitoring
5. **Community**: Lots of examples and support for common issues

---

## Future Enhancements

With LangChain, we can easily add:

- **LangSmith**: Monitoring and debugging
- **LangServe**: API deployment
- **Memory**: Long-term conversation memory
- **Agents**: Multi-step reasoning with tools
- **Caching**: Response and embedding caching
- **Async**: Concurrent request handling
- **Custom Chains**: Complex RAG patterns

---

## References

- **LangChain Docs**: https://python.langchain.com/docs/
- **LangChain Ollama**: https://python.langchain.com/docs/integrations/llms/ollama
- **RAG Tutorial**: https://python.langchain.com/docs/use_cases/question_answering/
- **Vector Stores**: https://python.langchain.com/docs/integrations/vectorstores/

---

## Summary

**LangChain is the right choice for CampusAI** because it provides:
- ✅ Industry-standard RAG framework
- ✅ Production-ready features
- ✅ Easy provider switching
- ✅ Rich ecosystem
- ✅ Better maintainability

The fix for the parameter error was simple: use `.bind()` instead of passing kwargs directly to `.stream()`. This is the LangChain way and works consistently across all providers.
