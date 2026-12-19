"""Pydantic Settings configuration for the Sirkulyr FastAPI Backend.

Reads exclusively from environment variables / `.env` with zero hardcoded secrets.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

ROOT = Path(__file__).resolve().parent.parent


def _is_placeholder(val: str | None) -> bool:
    if not val:
        return True
    cleaned = val.strip()
    low = cleaned.lower()
    return (
        not cleaned
        or low in {"change_me", "your_gemini_api_key_here"}
        or low.startswith("change_me")
        or low.startswith("your_")
    )


class BackendSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_host: str = Field(default="127.0.0.1", validation_alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, validation_alias="POSTGRES_PORT")
    postgres_db: str = Field(default="sirkulyr", validation_alias="POSTGRES_DB")
    postgres_user: str = Field(default="sirkulyr_admin", validation_alias="POSTGRES_USER")
    postgres_password: str = Field(default="", validation_alias="POSTGRES_PASSWORD")

    sirkulyr_ro_user: str = Field(default="sirkulyr_readonly", validation_alias="SIRKULYR_RO_USER")
    sirkulyr_ro_password: str = Field(default="", validation_alias="SIRKULYR_RO_PASSWORD")

    sirkulyr_agent_user: str = Field(default="sirkulyr_agent_writer", validation_alias="SIRKULYR_AGENT_USER")
    sirkulyr_agent_password: str = Field(default="", validation_alias="SIRKULYR_AGENT_PASSWORD")
    database_agent_url: str = Field(default="", validation_alias="DATABASE_AGENT_URL")

    internal_backend_token: str = Field(default="", validation_alias="INTERNAL_BACKEND_TOKEN")
    cors_allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:8501,http://127.0.0.1:3000,http://127.0.0.1:8501",
        validation_alias="CORS_ALLOWED_ORIGINS",
    )
    max_payload_bytes: int = Field(default=65_536, validation_alias="MAX_PAYLOAD_BYTES")
    verify_artifact_sha256: bool = Field(default=True, validation_alias="VERIFY_ARTIFACT_SHA256")
    artifact_dir: Path = Field(default=ROOT / "ml" / "artifacts", validation_alias="ARTIFACT_DIR")

    mlflow_tracking_uri: str = Field(default="http://127.0.0.1:5000", validation_alias="MLFLOW_TRACKING_URI")
    rag_prompt_version: str = Field(default="v2", validation_alias="RAG_PROMPT_VERSION")
    rag_top_k: int = Field(default=6, validation_alias="RAG_TOP_K")
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    copilot_offline_fallback: bool = Field(default=False, validation_alias="COPILOT_OFFLINE_FALLBACK")
    enable_mlflow_tracing: bool = Field(default=True, validation_alias="ENABLE_MLFLOW_TRACING")

    agent_max_iterations: int = Field(default=6, ge=1, le=16, validation_alias="AGENT_MAX_ITERATIONS")
    agent_timeout_seconds: float = Field(default=45.0, ge=5.0, le=180.0, validation_alias="AGENT_TIMEOUT_SECONDS")
    automation_webhook_url: str = Field(default="", validation_alias="AUTOMATION_WEBHOOK_URL")

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' is forbidden in CORS_ALLOWED_ORIGINS by security baseline.")
        return origins

    @property
    def has_live_gemini_key(self) -> bool:
        return not _is_placeholder(self.gemini_api_key)

    def ro_sqlalchemy_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg2",
            username=self.sirkulyr_ro_user,
            password=self.sirkulyr_ro_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    def writer_sqlalchemy_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg2",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )

    def agent_sqlalchemy_url(self) -> URL:
        raw_url = self.database_agent_url.strip()
        if raw_url:
            parsed = make_url(raw_url)
            if not _is_placeholder(parsed.password):
                url_host = parsed.host or self.postgres_host
                if self.postgres_host != "127.0.0.1" and url_host in {"127.0.0.1", "localhost"}:
                    url_host = self.postgres_host
                url_db = parsed.database or self.postgres_db
                if url_db == "sirkulyr_db" and self.postgres_db != "sirkulyr_db":
                    url_db = self.postgres_db
                return URL.create(
                    "postgresql+psycopg2",
                    username=parsed.username or self.sirkulyr_agent_user,
                    password=str(parsed.password),
                    host=url_host,
                    port=int(parsed.port or self.postgres_port),
                    database=url_db,
                )

        if not _is_placeholder(self.sirkulyr_agent_password):
            pw = self.sirkulyr_agent_password.strip()
        else:
            seed = self.internal_backend_token.strip() or self.sirkulyr_ro_password.strip()
            pw = hashlib.sha256(f"{seed}:sirkulyr_agent_writer_v1".encode("utf-8")).hexdigest()[:32]

        return URL.create(
            "postgresql+psycopg2",
            username=self.sirkulyr_agent_user.strip() or "sirkulyr_agent_writer",
            password=pw,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    return BackendSettings()
