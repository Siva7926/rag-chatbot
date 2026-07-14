import os
from pathlib import Path
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Base Directory of the Project
BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

    PROJECT_NAME: str = "Production RAG Chatbot"
    API_V1_STR: str = "/api/v1"
    
    # Security
    SECRET_API_KEY: str = "dev_secret_key_12345"
    RATE_LIMIT_PER_MINUTE: int = 60
    
    # Model Configuration
    LLM_PROVIDER: Literal["openai", "gemini", "ollama"] = "openai"
    LLM_MODEL: str = "gpt-4o"
    
    EMBEDDING_PROVIDER: Literal["openai", "huggingface", "ollama"] = "openai"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None
    
    # Local Providers
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    
    # Vectorstore & Upload directories
    VECTORSTORE_DIR: str = "data/chroma"
    UPLOAD_DIR: str = "data/uploads"

    @property
    def vectorstore_path(self) -> Path:
        path = BASE_DIR / self.VECTORSTORE_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def upload_path(self) -> Path:
        path = BASE_DIR / self.UPLOAD_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path

settings = Settings()
