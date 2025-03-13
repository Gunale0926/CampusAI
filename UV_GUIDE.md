# UV Package Manager Guide for CampusAI

This guide explains how to use UV as the package manager for CampusAI.

## What is UV?

UV is an extremely fast Python package installer and resolver written in Rust by Astral (creators of Ruff). It's designed as a drop-in replacement for pip and pip-tools, with significantly faster dependency resolution and installation.

## Benefits of Using UV

- **10-100x faster** than pip for package installation
- **Built-in virtual environment management**
- **Reproducible builds** with lockfiles
- **Compatible with PyPI** and existing requirements.txt
- **Single tool** for managing dependencies and environments

## Project Setup

The CampusAI project has been configured with:

1. **`pyproject.toml`** - Modern Python project configuration with all dependencies
2. **`.python-version`** - Specifies Python 3.11 for consistency
3. **`.venv/`** - UV-managed virtual environment

## Common UV Commands

### Installation & Environment Management

```bash
# Create/update virtual environment
uv venv

# Sync dependencies from pyproject.toml
uv sync

# Sync with dev dependencies
uv sync --all-groups

# Install a new package
uv pip install package-name

# Install from requirements.txt (if needed)
uv pip install -r requirements.txt
```

### Running the Application

```bash
# Run Python scripts with UV's environment
uv run python app_v2.py

# Or activate the environment first
source .venv/bin/activate
python app_v2.py

# Run using the configured entry point
uv run campusai
```

### Development Workflow

```bash
# Add a new dependency
uv pip install new-package
# Then add it to pyproject.toml [project.dependencies]

# Add a dev dependency
uv pip install --dev pytest
# Then add it to [dependency-groups.dev]

# Format code with Ruff
uv run ruff format .

# Lint code
uv run ruff check .
```

### Updating Dependencies

```bash
# Update all dependencies to latest compatible versions
uv pip install --upgrade -r pyproject.toml

# Update a specific package
uv pip install --upgrade package-name

# Regenerate lockfile
uv sync --upgrade
```

## Project Structure

```
CampusAI/
├── pyproject.toml          # Project metadata and dependencies
├── .python-version         # Python version (3.11)
├── .venv/                  # Virtual environment (UV-managed)
├── UV_GUIDE.md            # This guide
├── app_v2.py              # Main application
├── config.py              # Configuration
├── rag/                   # RAG system modules
├── utils/                 # Utility modules
└── tools/                 # Data processing tools
```

## Configuration Files

### pyproject.toml

The main configuration file containing:
- **Project metadata** (name, version, description)
- **Dependencies** (all required packages)
- **Optional dependencies** (dev tools)
- **Entry points** (command-line scripts)
- **Tool configurations** (Ruff settings)

### Key Sections

```toml
[project]
name = "campusai"
requires-python = ">=3.10"
dependencies = [
    "langchain==0.3.20",
    "gradio==5.20.0",
    # ... more dependencies
]

[project.scripts]
campusai = "app_v2:main"                # Run: uv run campusai
campusai-legacy = "app:create_gui"      # Run: uv run campusai-legacy

[dependency-groups]
dev = ["ruff>=0.9.9"]
```

## Common Tasks

### First-Time Setup

```bash
# Clone the repository
git clone https://github.com/Gunale0926/CampusAI.git
cd CampusAI

# Create virtual environment and install dependencies
uv sync

# Install spaCy model
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Run the application
uv run python app_v2.py
```

### Daily Development

```bash
# Activate environment (optional, UV can run without activation)
source .venv/bin/activate

# Run the application
python app_v2.py
# OR
uv run python app_v2.py

# Run with different entry points
uv run campusai              # New version
uv run campusai-legacy       # Legacy version
```

### Adding New Dependencies

1. Install the package:
   ```bash
   uv pip install new-package
   ```

2. Add to `pyproject.toml`:
   ```toml
   [project]
   dependencies = [
       "new-package==1.0.0",
       # ... other packages
   ]
   ```

3. Sync to update lockfile:
   ```bash
   uv sync
   ```

## Troubleshooting

### Virtual Environment Issues

```bash
# Recreate virtual environment
rm -rf .venv
uv venv
uv sync
```

### Dependency Conflicts

```bash
# See detailed resolution
uv sync --verbose

# Force refresh
uv sync --refresh
```

### Cache Issues

```bash
# Clear UV cache
uv cache clean

# Reinstall everything
rm -rf .venv
uv venv
uv sync
```

## Migrating from pip

If you were using pip before:

```bash
# Old way
pip install -r requirements.txt

# New way
uv sync
```

All dependencies are now managed in `pyproject.toml`. The `requirements.txt` is kept for compatibility but UV uses `pyproject.toml` as the source of truth.

## Performance Comparison

| Task | pip | UV |
|------|-----|-----|
| Install CampusAI deps | ~2-3 min | ~15-30 sec |
| Resolve dependencies | ~30-60 sec | ~1-2 sec |
| Virtual env creation | ~10 sec | ~2 sec |

## Resources

- **UV Documentation**: https://docs.astral.sh/uv/
- **GitHub**: https://github.com/astral-sh/uv
- **pyproject.toml Guide**: https://packaging.python.org/en/latest/guides/writing-pyproject-toml/

## Quick Reference

```bash
# Essential commands
uv venv                          # Create virtual environment
uv sync                          # Install dependencies
uv run python app_v2.py          # Run application
uv pip install package           # Add package
uv pip list                      # List installed packages
uv pip show package              # Show package info

# Development
uv run ruff format .             # Format code
uv run ruff check .              # Lint code
uv sync --all-groups             # Include dev dependencies

# Maintenance
uv pip install --upgrade pkg     # Update package
uv sync --upgrade                # Update all
uv cache clean                   # Clear cache
```

## Notes

- UV is fully compatible with PyPI and existing Python tools
- The virtual environment is managed in `.venv/` (gitignored)
- UV automatically uses the Python version specified in `.python-version`
- All dependencies are pinned for reproducibility
- UV supports both pyproject.toml and requirements.txt

---

**Pro Tip**: You can use `uv run` to run any command in the UV environment without activating it first!

Example:
```bash
uv run python -c "import gradio; print(gradio.__version__)"
```
