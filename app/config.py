"""Application settings, loaded from environment variables / .env file.

Every tunable value lives here so the rest of the code never reads
os.environ directly and secrets never end up hard-coded.
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Google Gemini (free tier key: https://aistudio.google.com/apikey)
    gemini_api_key: str = ""

    # LLM
    llm_model: str = "gemini-3.5-flash-lite"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.2

    # Embeddings
    #   gemini -> Gemini embedding API (free tier, no local download)
    #   local  -> sentence-transformers on your CPU (pip install -r requirements-local.txt)
    embedding_provider: Literal["gemini", "local"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768  # Gemini only: 768 / 1536 / 3072

    # Vector store
    chroma_path: str = "./data/chroma"

    # Chunking / retrieval
    chunk_size: int = 700
    chunk_overlap: int = 100
    top_k: int = 5

    # Uploads
    max_upload_mb: int = 20


settings = Settings()
