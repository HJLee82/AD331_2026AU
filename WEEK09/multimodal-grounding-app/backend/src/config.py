"""Application settings, loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    vlm_provider: Literal["openai", "anthropic"] = "openai"
    openai_vlm_model: str = "gpt-4o"
    anthropic_vlm_model: str = "claude-sonnet-5-5"
    whisper_model: str = "whisper-1"

    max_image_side: int = 2048
    max_image_bytes: int = 20 * 1024 * 1024
    max_audio_bytes: int = 25 * 1024 * 1024  # Whisper API hard limit
    max_output_tokens: int = 2048

    cors_origins: list[str] = ["http://localhost:3000"]
    sse_ping_seconds: int = 15


@lru_cache
def get_settings() -> Settings:
    return Settings()
