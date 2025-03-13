# CampusAI Changelog

## Version 2.0.0 - Major Refactoring (2025-10-27)

### 🎯 Summary
Complete refactoring of CampusAI with production-ready architecture, UV package management, and industry-standard RAG framework using LangChain.

---

## ✨ New Features

### 1. **UV Package Manager Integration**
- Added `pyproject.toml` for modern Python package management
- 10-100x faster dependency installation compared to pip
- Created comprehensive `UV_GUIDE.md` documentation
- Added `.python-version` for consistent Python 3.11 usage

### 2. **Configuration Management System**
- New `config.py` with Pydantic-based settings
- Environment variable support via `.env` files
- Created `.env.example` template
- Validation and type safety for all configuration options

### 3. **Centralized Logging System**
- New `utils/logging.py` module
- Structured logging with configurable levels
- File and console output support
- Module-specific loggers throughout the application

### 4. **Refactored RAG System**
- New `rag/system_v2.py` with improved architecture
- Custom exceptions (`DocumentProcessingError`, `VectorStoreError`)
- Full type hints and docstrings
- Better error handling and recovery
- RecursiveCharacterTextSplitter for improved chunking
- Legacy document metadata migration

### 5. **Improved Gradio UI**
- New `app_v2.py` with enhanced UX
- Better error messages with emoji indicators
- System information panel
- Improved document management interface
- Mobile-friendly responsive design

### 6. **LangChain Architecture Documentation**
- Created `LANGCHAIN_ARCHITECTURE.md`
- Explains why LangChain > direct Ollama
- Complete RAG flow documentation
- Code examples and best practices

---

## 🐛 Bug Fixes

### 1. **Telemetry Filename Parsing Error**
**Error:** `not enough values to unpack (expected 2, got 1)`
- **Location:** `rag/telemetry.py` lines 126 and 166
- **Cause:** Assumed all prompt files followed `prompts_YYYY-MM-DD.jsonl` pattern
- **Fix:** Added validation to check filename parts before splitting
- **Impact:** System now handles non-standard filename formats gracefully

### 2. **LLM Parameter Passing Error**
**Error:** `Client.chat() got an unexpected keyword argument 'temperature'`
- **Location:** `rag/system_v2.py` line 604
- **Cause:** Passing sampling parameters directly to `stream()` method
- **Fix:** Used LangChain's `.bind()` method to attach parameters
- **Impact:** Proper LangChain pattern, works consistently across providers

### 3. **Missing pypdf Dependency**
**Error:** `pypdf package not found`
- **Cause:** PyPDFLoader requires pypdf but it wasn't in dependencies
- **Fix:** Added `pypdf>=5.1.0` to `pyproject.toml`
- **Impact:** PDF document loading now works correctly

### 4. **Gradio Dataframe Height Parameter**
**Error:** `Dataframe.__init__() got an unexpected keyword argument 'height'`
- **Cause:** Gradio 5.20.0 removed the `height` parameter
- **Fix:** Removed `height=400` from Dataframe initialization
- **Impact:** Document table renders correctly

### 5. **Legacy Document Metadata**
**Error:** `DocumentInfo.__init__() missing 1 required positional argument: 'size_bytes'`
- **Cause:** Added `size_bytes` field but old documents didn't have it
- **Fix:** Added migration logic to set default value of 0 for legacy documents
- **Impact:** Backward compatibility with existing documents

### 6. **Yanked aiohttp Version**
**Warning:** `aiohttp==3.11.13 is yanked`
- **Cause:** Version 3.11.13 has a regression bug
- **Fix:** Changed to `aiohttp>=3.11.0,!=3.11.13`
- **Impact:** Avoids problematic version

---

## 📁 New Files

### Core Files
- `config.py` - Configuration management
- `.env.example` - Environment configuration template
- `.python-version` - Python 3.11 specification
- `pyproject.toml` - Modern Python project configuration

### Application Files
- `app_v2.py` - Refactored Gradio application
- `rag/system_v2.py` - Refactored RAG system

### Utility Modules
- `utils/__init__.py` - Utils package init
- `utils/logging.py` - Centralized logging

### Documentation
- `UV_GUIDE.md` - Comprehensive UV package manager guide
- `LANGCHAIN_ARCHITECTURE.md` - LangChain architecture documentation
- `CHANGELOG.md` - This file
- Updated `README.md` - Enhanced with UV instructions

### Configuration
- Updated `.gitignore` - Better patterns and organization

---

## 🔧 Technical Improvements

### Architecture
- **Clean separation of concerns** with modular design
- **Type safety** with full type hints throughout
- **Error handling** with custom exceptions and try-catch blocks
- **Logging** at appropriate levels (DEBUG, INFO, ERROR)
- **Configuration-driven** design for easy customization

### Code Quality
- **PEP 8 compliance** enforced with Ruff
- **Docstrings** for all public methods
- **Type annotations** for better IDE support
- **Error messages** that guide users to solutions

### Performance
- **UV package manager** for 10-100x faster installs
- **RecursiveCharacterTextSplitter** for better chunking
- **Efficient vector operations** with FAISS
- **Streaming responses** for better UX

### Maintainability
- **Clear project structure** with logical organization
- **Comprehensive documentation** for all features
- **Migration path** from legacy to new version
- **Backward compatibility** preserved

---

## 📊 Statistics

### Lines of Code
- **Added:** ~3,500 lines
- **Modified:** ~500 lines
- **Files Changed:** 15+

### Dependencies
- **Total Packages:** 111+
- **Installation Time (UV):** 15-30 seconds
- **Installation Time (pip):** 2-3 minutes

### Documentation
- **New Docs:** 4 comprehensive guides
- **Updated Docs:** 1 (README.md)
- **Total Doc Lines:** ~1,500 lines

---

## 🚀 Migration Guide

### From Legacy to v2

#### Old Way
```bash
pip install -r requirements.txt
python app.py
```

#### New Way
```bash
uv sync
uv run python app_v2.py
# OR
uv run campusai
```

### Backward Compatibility

Both versions work:
- **Legacy:** `app.py` + `rag/system.py`
- **New:** `app_v2.py` + `rag/system_v2.py`

Existing data (documents, vector store, telemetry) works with both versions.

---

## 📝 Breaking Changes

None! All changes are backward compatible.

- Legacy files still work
- Existing data still loads
- Same ports and endpoints

---

## 🎯 Future Roadmap

### Planned Features
- [ ] LangSmith integration for monitoring
- [ ] Async operations for better performance
- [ ] Custom chain implementations
- [ ] Advanced retrieval strategies
- [ ] Multi-modal support (images, audio)
- [ ] API deployment with LangServe
- [ ] Docker containerization
- [ ] Kubernetes deployment configs

### Potential Improvements
- [ ] Response caching
- [ ] Multi-user authentication
- [ ] Usage analytics dashboard
- [ ] A/B testing framework
- [ ] Automated testing suite
- [ ] CI/CD pipeline
- [ ] Performance benchmarks

---

## 👥 Contributors

- **SemAI Club** - Development and testing
- **Wyoming Seminary** - Support and guidance

---

## 📄 License

Copyright © 2024-2025 Wyoming Seminary, SemAI Club
Proprietary - Do not distribute

---

## 🙏 Acknowledgments

### Technologies Used
- **LangChain** - RAG framework
- **Ollama** - Local LLM inference
- **Gradio** - Web interface
- **FAISS** - Vector similarity search
- **UV** - Fast package management
- **Pydantic** - Data validation
- **spaCy** - NLP processing

### Inspiration
- LangChain community examples
- Modern Python project patterns
- Industry RAG best practices

---

## 📞 Support

For issues or questions:
- **GitHub Issues:** https://github.com/Gunale0926/CampusAI/issues
- **Logs:** Check `campusai.log` for detailed error messages
- **Documentation:** See `README.md`, `UV_GUIDE.md`, `LANGCHAIN_ARCHITECTURE.md`

---

*This changelog represents a major milestone in CampusAI's evolution from a prototype to a production-ready RAG system.*
