
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Private Markets Agentic AI & LLMOps Platform"
    environment: str = "development"
    log_level: str = "INFO"
    data_dir: str = "data/sample_docs"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
