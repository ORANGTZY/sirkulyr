# syntax=docker/dockerfile:1
# Multi-stage build for Sirkulyr Phase 4 FastAPI Inference & RAG Copilot Service.
# Stage 1 compiles the C++17 `sirkulyr_core` wheel and installs runtime Python packages;
# Stage 2 runs as an unprivileged non-root user (UID 10001).

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Install CPU-only PyTorch first (avoids ~2.5 GB CUDA libraries in inference container)
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<2.7"
RUN pip install \
        "numpy>=1.26,<3" \
        "pandas>=2.2" \
        "scikit-learn>=1.4" \
        "scipy>=1.12" \
        "xgboost>=2.1" \
        "shap>=0.46" \
        "matplotlib>=3.8" \
        "mlflow>=3.0,<4" \
        "psycopg2-binary>=2.9.9" \
        "SQLAlchemy>=2.0" \
        "pgvector>=0.3" \
        "python-dotenv>=1.0" \
        "pyyaml>=6.0" \
        "pydantic>=2.7" \
        "pydantic-settings>=2.4" \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30" \
        "httpx>=0.27" \
        "pybind11>=2.12" \
        "setuptools>=68" \
        "wheel" \
        "langchain-core>=0.3" \
        "langchain-google-genai>=2.0" \
        "langchain-huggingface>=0.1" \
        "langgraph>=1.0" \
        "sentence-transformers>=3.0"

# Compile C++17 pybind11 module (`sirkulyr_core`) into a wheel and install into /opt/venv
COPY cpp_core /build/cpp_core
RUN pip wheel --no-deps -w /build/wheels /build/cpp_core \
    && pip install --no-deps /build/wheels/sirkulyr_core-*.whl


# ------------------------------------------------------------------ Stage 2: Runtime (non-root)
FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 sirkulyr \
    && useradd -u 10001 -g 10001 -m -s /usr/sbin/nologin sirkulyr

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/home/sirkulyr/.cache/huggingface" \
    HF_HUB_DISABLE_SYMLINKS_WARNING="1" \
    MLFLOW_DISABLE_AGENT_HINT="1"

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Pre-warm local 384-d sentence-transformer weights into the non-root user cache during image build
USER sirkulyr
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy application packages & SHA-256 verified model artifacts
COPY --chown=sirkulyr:sirkulyr ml/__init__.py ml/config.py ml/stats_guardrails.py ml/train_lstm_ae.py /app/ml/
COPY --chown=sirkulyr:sirkulyr ml/artifacts/xgb_throttle.json ml/artifacts/xgb_throttle_meta.json \
     ml/artifacts/lstm_ae.pt ml/artifacts/lstm_ae_meta.json ml/artifacts/sha256_manifest.json /app/ml/artifacts/
COPY --chown=sirkulyr:sirkulyr rag /app/rag
COPY --chown=sirkulyr:sirkulyr backend /app/backend

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
