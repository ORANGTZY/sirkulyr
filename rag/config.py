"""Centralised configuration and database/embedding helpers for Sirkulyr RAG and Agentic workflows.

Security baseline:
- Zero hardcoded secrets (read exclusively from environment variables / `.env`).
- Least-privilege DB access:
  * `ro_engine()` uses `sirkulyr_readonly` (SELECT-only) for retrieval and telemetry inspection.
  * `agent_writer_engine()` uses `sirkulyr_agent_writer` (SELECT on `gpu_racks`;
    SELECT/INSERT/UPDATE on `agent_action_logs` only).
  * `admin_conn()` is used exclusively by offline setup/migration scripts.
"""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import psycopg2
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine, make_url

ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = Path(__file__).resolve().parent
SOP_DIR = RAG_DIR / "sop_docs"
PROMPTS_DIR = RAG_DIR / "prompts"
EVAL_DIR = RAG_DIR / "eval"

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
load_dotenv(ROOT / ".env")

EMBEDDING_DIM = 384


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


def _require_env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if _is_placeholder(val):
        raise RuntimeError(
            f"Environment variable {name} is missing or still a placeholder. "
            f"Configure it in .env (see .env.example)."
        )
    return str(val).strip()


def gemini_api_key(required: bool = True) -> str | None:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if _is_placeholder(key):
        if required:
            raise RuntimeError(
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Set a valid Gemini API key in .env to run live LLM calls."
            )
        return None
    return key


def gemini_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()


def embedding_model_name() -> str:
    return os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()


def default_prompt_version() -> str:
    return os.environ.get("RAG_PROMPT_VERSION", "v2").strip()


def default_top_k() -> int:
    return int(os.environ.get("RAG_TOP_K", "4"))


def agent_max_iterations() -> int:
    val = int(os.environ.get("AGENT_MAX_ITERATIONS", "6"))
    return max(1, min(val, 16))


def agent_timeout_seconds() -> float:
    val = float(os.environ.get("AGENT_TIMEOUT_SECONDS", "45"))
    return max(5.0, min(val, 180.0))


def automation_webhook_url() -> str:
    return os.environ.get("AUTOMATION_WEBHOOK_URL", "").strip()


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000").strip()


def resolve_agent_db_credentials() -> tuple[str, str, str, int, str]:
    """Resolve `(user, password, host, port, database)` for `sirkulyr_agent_writer` without hardcoded secrets."""
    env_host = os.environ.get("POSTGRES_HOST", "127.0.0.1").strip() or "127.0.0.1"
    env_port = int(os.environ.get("POSTGRES_PORT", "5432"))
    env_db = os.environ.get("POSTGRES_DB", "sirkulyr").strip() or "sirkulyr"

    raw_url = os.environ.get("DATABASE_AGENT_URL", "").strip()
    if raw_url:
        parsed = make_url(raw_url)
        if not _is_placeholder(parsed.password):
            url_host = parsed.host or env_host
            # Inside Docker Compose `POSTGRES_HOST=postgres`, rewrite host loopback URLs automatically.
            if env_host != "127.0.0.1" and url_host in {"127.0.0.1", "localhost"}:
                url_host = env_host
            url_db = parsed.database or env_db
            if url_db == "sirkulyr_db" and env_db != "sirkulyr_db":
                url_db = env_db
            return (
                parsed.username or "sirkulyr_agent_writer",
                str(parsed.password),
                url_host,
                int(parsed.port or env_port),
                url_db,
            )

    agent_user = os.environ.get("SIRKULYR_AGENT_USER", "sirkulyr_agent_writer").strip() or "sirkulyr_agent_writer"
    explicit_pw = os.environ.get("SIRKULYR_AGENT_PASSWORD", "").strip()
    if not _is_placeholder(explicit_pw):
        return (agent_user, explicit_pw, env_host, env_port, env_db)

    # Derive a scoped credential from the runtime deployment secret when explicit agent DB password is unset.
    seed_secret = os.environ.get("INTERNAL_BACKEND_TOKEN", "").strip() or _require_env("SIRKULYR_RO_PASSWORD")
    derived_pw = hashlib.sha256(f"{seed_secret}:sirkulyr_agent_writer_v1".encode("utf-8")).hexdigest()[:32]
    return (agent_user, derived_pw, env_host, env_port, env_db)


def build_agent_sqlalchemy_url() -> URL:
    user, pw, host, port, db = resolve_agent_db_credentials()
    return URL.create(
        "postgresql+psycopg2",
        username=user,
        password=pw,
        host=host,
        port=port,
        database=db,
    )


@lru_cache(maxsize=1)
def ro_engine() -> Engine:
    """Read-only SQLAlchemy engine (`sirkulyr_readonly`) for vector retrieval & telemetry queries."""
    return create_engine(
        URL.create(
            "postgresql+psycopg2",
            username=_require_env("SIRKULYR_RO_USER", "sirkulyr_readonly"),
            password=_require_env("SIRKULYR_RO_PASSWORD"),
            host=_require_env("POSTGRES_HOST", "127.0.0.1"),
            port=int(_require_env("POSTGRES_PORT", "5432")),
            database=_require_env("POSTGRES_DB", "sirkulyr"),
        ),
        pool_pre_ping=True,
    )


@lru_cache(maxsize=1)
def agent_writer_engine() -> Engine:
    """Least-privilege SQLAlchemy engine (`sirkulyr_agent_writer`) scoped to `agent_action_logs`."""
    return create_engine(build_agent_sqlalchemy_url(), pool_pre_ping=True)


def admin_conn():
    """Admin psycopg2 connection used only by offline ingestion and schema migrations."""
    return psycopg2.connect(
        host=_require_env("POSTGRES_HOST", "127.0.0.1"),
        port=int(_require_env("POSTGRES_PORT", "5432")),
        dbname=_require_env("POSTGRES_DB", "sirkulyr"),
        user=_require_env("POSTGRES_USER"),
        password=_require_env("POSTGRES_PASSWORD"),
    )


@lru_cache(maxsize=1)
def get_embeddings():
    """Cached local HuggingFace embedding model (384-d all-MiniLM-L6-v2 on CPU)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=embedding_model_name(),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
