"""API & artifact security primitives for Sirkulyr Phase 4 FastAPI Backend.

Implements:
- SHA-256 model artifact integrity verification prior to deserialization.
- Timing-safe `X-Internal-Token` authentication between Go Gateway and FastAPI.
- Payload byte-size enforcement middleware (`413 Payload Too Large`).
- Defensive HTTP security headers middleware.
- Sanitized exception handlers (zero stack-trace, SQL, or secret leakage).
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import uuid
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.config import BackendSettings, get_settings

logger = logging.getLogger("sirkulyr.backend.security")

REQUIRED_ARTIFACTS = (
    "xgb_throttle.json",
    "xgb_throttle_meta.json",
    "lstm_ae.pt",
    "lstm_ae_meta.json",
)


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model file is missing or its SHA-256 digest mismatches the signed manifest."""


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65_536), b""):
            h.update(block)
    return h.hexdigest()


def verify_artifact_integrity(
    artifact_dir: Path,
    manifest_path: Path | None = None,
    required_files: tuple[str, ...] = REQUIRED_ARTIFACTS,
) -> dict[str, str]:
    """Verify SHA-256 digests of all model artifacts BEFORE loading weights into memory."""
    mpath = manifest_path or (artifact_dir / "sha256_manifest.json")
    if not mpath.exists():
        raise ArtifactIntegrityError(f"Artifact SHA-256 manifest not found at {mpath.name}")

    try:
        expected_map = json.loads(mpath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactIntegrityError("Malformed SHA-256 manifest JSON") from exc

    verified: dict[str, str] = {}
    for fname in required_files:
        if fname not in expected_map:
            raise ArtifactIntegrityError(f"Artifact '{fname}' missing from SHA-256 manifest")
        fpath = artifact_dir / fname
        if not fpath.exists():
            raise ArtifactIntegrityError(f"Required model artifact '{fname}' does not exist")
        actual = compute_sha256(fpath)
        expected = str(expected_map[fname]).strip().lower()
        if not secrets.compare_digest(actual, expected):
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for '{fname}': expected {expected[:12]}..., got {actual[:12]}..."
            )
        verified[fname] = actual
    return verified


def require_internal_token(
    x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
) -> None:
    """Authenticate internal requests originating from the Go Gateway using constant-time comparison."""
    settings: BackendSettings = get_settings()
    expected = settings.internal_backend_token.strip()
    if not expected or expected.startswith("change_me") or expected.startswith("CHANGE_ME"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Backend internal authentication token is not configured.",
        )
    if not x_internal_token or not secrets.compare_digest(x_internal_token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing internal authentication token.",
        )


class PayloadLimitMiddleware(BaseHTTPMiddleware):
    """Reject oversized HTTP request bodies with 413 before JSON/Pydantic parsing."""

    def __init__(self, app, max_bytes: int = 65_536) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > self.max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request payload exceeds {self.max_bytes} bytes limit."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Malformed Content-Length header."},
                )

        body = await request.body()
        if len(body) > self.max_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={"detail": f"Request payload exceeds {self.max_bytes} bytes limit."},
            )
        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach standard API hardening headers and correlation `X-Request-ID`."""

    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response


def register_exception_handlers(app: FastAPI) -> None:
    """Ensure validation and runtime errors never leak tracebacks, SQL, file paths, or secrets."""

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", "unknown")
        sanitized_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": "Payload validation failed", "errors": sanitized_errors, "request_id": req_id},
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException):
        req_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail), "request_id": req_id},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", "unknown")
        logger.error("Unhandled backend error [request_id=%s]: %s", req_id, type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal inference service error.", "request_id": req_id},
        )
