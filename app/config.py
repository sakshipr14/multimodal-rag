from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")
    data_dir: Path = Path("data")
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vision_model: str = "openai/clip-vit-base-patch32"
    top_k: int = 10
    candidate_k: int = 40
    dense_weight: float = 0.72
    enable_generation: bool = False
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


settings = Settings()
