"""
Configuration management for CampusAI RAG system.
Supports environment variables and provides sensible defaults.
"""

import os
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="CampusAI", description="Application name")
    environment: str = Field(default="development", description="Environment (development/production)")
    debug: bool = Field(default=False, description="Enable debug mode")

    # Data directories
    data_dir: Path = Field(default=Path("data"), description="Base data directory")
    documents_dir: Optional[Path] = Field(default=None, description="Documents storage directory")
    vector_store_dir: Optional[Path] = Field(default=None, description="Vector store directory")
    telemetry_dir: Optional[Path] = Field(default=None, description="Telemetry data directory")

    # LLM Configuration
    llm_model: str = Field(default="llama3.1:8b", description="LLM model name")
    llm_base_url: str = Field(default="http://localhost:11434", description="Ollama base URL")
    llm_temperature: float = Field(default=0.3, ge=0.0, le=2.0, description="LLM temperature")
    llm_top_p: float = Field(default=0.2, ge=0.0, le=1.0, description="LLM top-p")
    llm_top_k: int = Field(default=20, ge=1, le=100, description="LLM top-k")

    # Embedding Configuration
    embedding_model: str = Field(default="nomic-embed-text:v1.5", description="Embedding model name")
    embedding_base_url: str = Field(default="http://localhost:11434", description="Ollama embedding base URL")

    # Vector Store Configuration
    vector_store_type: str = Field(default="faiss", description="Vector store type (faiss/chroma)")
    chunk_size: int = Field(default=500, ge=100, le=2000, description="Text chunk size")
    chunk_overlap: int = Field(default=200, ge=0, le=1000, description="Text chunk overlap")

    # Retrieval Configuration
    retrieval_k: int = Field(default=5, ge=1, le=200, description="Number of documents to retrieve")
    retrieval_fetch_k: int = Field(default=100, ge=10, le=400, description="Initial fetch size for MMR")
    retrieval_mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0, description="MMR diversity parameter")
    retrieval_search_type: str = Field(default="mmr", description="Search type (similarity/mmr)")

    # Chat Configuration
    summary_threshold: int = Field(default=5, ge=1, description="Messages before generating summary")
    max_history_messages: int = Field(default=12, ge=2, description="Maximum history messages to include")

    # Gradio UI Configuration
    gradio_share: bool = Field(default=False, description="Enable Gradio share link")
    gradio_server_name: str = Field(default="127.0.0.1", description="Gradio server name")
    gradio_server_port: int = Field(default=7860, ge=1024, le=65535, description="Gradio server port")
    gradio_auth: Optional[str] = Field(default=None, description="Gradio auth (username:password)")

    # Logging Configuration
    log_level: str = Field(default="INFO", description="Logging level")
    log_to_file: bool = Field(default=True, description="Enable file logging")
    log_file: str = Field(default="campusai.log", description="Log file name")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Set default subdirectories if not specified
        if self.documents_dir is None:
            self.documents_dir = self.data_dir / "documents"
        if self.vector_store_dir is None:
            self.vector_store_dir = self.data_dir / "faiss_index"
        if self.telemetry_dir is None:
            self.telemetry_dir = self.data_dir / "telemetry"

    def create_directories(self):
        """Create necessary directories if they don't exist."""
        for directory in [
            self.data_dir,
            self.documents_dir,
            self.vector_store_dir,
            self.telemetry_dir,
        ]:
            if directory:
                directory.mkdir(parents=True, exist_ok=True)

    def get_gradio_auth(self) -> Optional[tuple]:
        """Parse Gradio authentication string."""
        if self.gradio_auth:
            parts = self.gradio_auth.split(":")
            if len(parts) == 2:
                return tuple(parts)
        return None


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings


def reload_settings():
    """Reload settings from environment."""
    global settings
    settings = Settings()
    return settings
