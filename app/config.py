from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment or .env."""

    # Groq configuration
    groq_api_key: str = Field(..., alias="GROQ_API_KEY")
    # Example default Groq model – change if you prefer another one
    model_name: str = Field("llama-3.1-8b-instant", alias="RAG_MODEL")
    temperature: float = Field(0.0, alias="RAG_TEMPERATURE")
    chunk_size: int = Field(800, alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(100, alias="RAG_CHUNK_OVERLAP")
    top_k: int = Field(12, alias="RAG_TOP_K")  # Increased for comprehensive context retrieval - ensures all categories are found
    data_dir: Path = Field(default=Path("data/pdfs"), alias="RAG_DATA_DIR")
    tabular_dir: Path = Field(default=Path("data/tabular"), alias="RAG_TABULAR_DIR")
    vector_dir: Path = Field(default=Path("storage/faiss_index"), alias="RAG_VECTOR_DIR")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        populate_by_name = True


settings = Settings()  # type: ignore[arg-type]

