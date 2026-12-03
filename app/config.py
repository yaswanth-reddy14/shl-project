"""Application configuration.

Centralizes all runtime settings and loads them from environment variables
(and an optional local ``.env`` file). Keeping configuration in one typed,
validated place means no module reaches for ``os.getenv`` directly, which keeps
the rest of the codebase testable and free of scattered environment lookups.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from llm.schemas import GenerationConfig

class Settings(BaseSettings):
    """Typed application settings sourced from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SHL Assessment Recommender"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    # Gemini / generation.
    gemini_api_key: str = ""
    gemini_model: str = GenerationConfig().model

    # Retrieval.
    retrieval_top_k: int = 10


@lru_cache
def get_settings() -> Settings:
    """Return a cached ``Settings`` instance.

    Caching avoids re-parsing the environment on every access and gives the
    whole app a single, consistent configuration object.
    """

    return Settings()
