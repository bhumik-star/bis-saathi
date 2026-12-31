from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # `none` keeps the deterministic extractive response path; Gemini calls
    # run remotely and therefore need a Google AI Studio API key.
    llm_provider: str = "none"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_semantic_retrieval: bool = False
    gemini_request_timeout_ms: int = 30000
    app_env: str = "development"


@lru_cache
def get_settings() -> Settings:
    return Settings()
