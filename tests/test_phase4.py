"""Phase 4 test suite: FastAPI Inference Backend, SHA-256 artifact integrity, physics-range
validation, X-Internal-Token auth, CORS/payload limits, sanitized errors, and Copilot endpoint."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.security import (  # noqa: E402
    ArtifactIntegrityError,
    verify_artifact_integrity,
)


def test_sha256_artifact_verifier_accepts_valid_and_rejects_tampered(tmp_path: Path):
    f1 = tmp_path / "model_a.json"
    f2 = tmp_path / "model_b.pt"
    f1.write_bytes(b'{"trees": [1, 2, 3]}')
    f2.write_bytes(b"pytorch-weights-bytes")

    manifest = {
        "model_a.json": hashlib.sha256(f1.read_bytes()).hexdigest(),
        "model_b.pt": hashlib.sha256(f2.read_bytes()).hexdigest(),
    }
    mpath = tmp_path / "sha256_manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    verified = verify_artifact_integrity(tmp_path, mpath, required_files=("model_a.json", "model_b.pt"))
    assert len(verified) == 2

    # Tamper 1 byte in model_b.pt -> MUST raise ArtifactIntegrityError
    f2.write_bytes(b"pytorch-weights-TAMPERED")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        verify_artifact_integrity(tmp_path, mpath, required_files=("model_a.json", "model_b.pt"))


def test_real_model_artifacts_pass_sha256_manifest():
    settings = get_settings()
    verified = verify_artifact_integrity(settings.artifact_dir)
    assert set(verified) == {
        "xgb_throttle.json",
        "xgb_throttle_meta.json",
        "lstm_ae.pt",
        "lstm_ae_meta.json",
    }


@pytest.fixture(scope="module")
def api_client(monkeypatch_module=None):
    # Ensure a deterministic test internal token and disable MLflow network flush during unit tests
    import os

    old_tok = os.environ.get("INTERNAL_BACKEND_TOKEN")
    old_tr = os.environ.get("ENABLE_MLFLOW_TRACING")
    os.environ["INTERNAL_BACKEND_TOKEN"] = os.environ.get("INTERNAL_BACKEND_TOKEN") or "unit-test-internal-token-123456"
    os.environ["ENABLE_MLFLOW_TRACING"] = "false"
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            yield client, get_settings().internal_backend_token
    finally:
        if old_tok is not None:
            os.environ["INTERNAL_BACKEND_TOKEN"] = old_tok
        if old_tr is not None:
            os.environ["ENABLE_MLFLOW_TRACING"] = old_tr
        else:
            os.environ.pop("ENABLE_MLFLOW_TRACING", None)
        get_settings.cache_clear()


def _valid_telemetry(**overrides):
    base = {
        "rack_id": "RACK-004",
        "gpu_model": "NVIDIA GB200 NVL72",
        "rated_power_kw": 120.0,
        "supply_temp_c": 32.1,
        "return_temp_c": 41.8,
        "flow_lpm": 146.0,
        "pump_rpm": 3050.0,
        "pump_power_w": 2100.0,
        "pump_vibration_mm_s": 4.35,
        "inlet_pressure_kpa": 248.5,
        "outlet_pressure_kpa": 139.0,
        "gpu_temp_max_c": 85.8,
        "gpu_power_kw": 114.0,
        "ambient_temp_c": 24.9,
        "leak_sensor": False,
    }
    base.update(overrides)
    return base


def test_health_and_security_headers(api_client):
    client, _ = api_client
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["artifact_sha256_verified"] is True
    assert body["cpp_core_loaded"] is True
    assert body["xgboost_loaded"] is True
    assert body["lstm_ae_loaded"] is True
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in res.headers


def test_internal_token_auth_rejects_missing_or_wrong_token(api_client):
    client, _ = api_client
    r_missing = client.post("/api/v1/predict", json=_valid_telemetry())
    assert r_missing.status_code == 401
    r_wrong = client.post(
        "/api/v1/predict",
        json=_valid_telemetry(),
        headers={"X-Internal-Token": "wrong-token"},
    )
    assert r_wrong.status_code == 401
    assert "Traceback" not in r_wrong.text


def test_physics_range_validation_and_payload_size_limit(api_client):
    client, tok = api_client
    headers = {"X-Internal-Token": tok}

    # 1. Impossible negative flow or >125 C GPU temp -> 422 sanitized validation error
    r_bad_temp = client.post("/api/v1/predict", json=_valid_telemetry(gpu_temp_max_c=250.0), headers=headers)
    assert r_bad_temp.status_code == 422
    assert r_bad_temp.json()["detail"] == "Payload validation failed"

    # 2. Thermodynamic inconsistency: return_temp_c far below supply_temp_c -> 422
    r_thermo = client.post(
        "/api/v1/predict",
        json=_valid_telemetry(supply_temp_c=40.0, return_temp_c=30.0),
        headers=headers,
    )
    assert r_thermo.status_code == 422

    # 3. Oversized payload (> 64 KB) -> 413 Payload Too Large
    huge = '{"pad":"' + ("X" * 70_000) + '"}'
    r_big = client.post(
        "/api/v1/predict",
        content=huge,
        headers={**headers, "Content-Type": "application/json"},
    )
    assert r_big.status_code == 413


def test_predict_single_and_batch_inference(api_client):
    client, tok = api_client
    headers = {"X-Internal-Token": tok}

    r_single = client.post("/api/v1/predict", json=_valid_telemetry(), headers=headers)
    assert r_single.status_code == 200, r_single.text
    out = r_single.json()
    assert out["rack_id"] == "RACK-004"
    assert "RULE_HIGH_VIBRATION" in out["cpp_hard_rule_flags"]
    assert 0.0 <= out["xgb_throttle_prob_15m"] <= 1.0
    assert len(out["top_shap_drivers"]) == 3
    assert out["severity"] in {"WARNING", "CRITICAL", "EMERGENCY"}
    assert out["requires_alert_dispatch"] is True

    r_batch = client.post(
        "/api/v1/predict/batch",
        json={
            "items": [
                _valid_telemetry(rack_id="RACK-001", gpu_temp_max_c=71.0, pump_vibration_mm_s=1.5),
                _valid_telemetry(rack_id="RACK-002", inlet_pressure_kpa=169.0, leak_sensor=True),
            ]
        },
        headers=headers,
    )
    assert r_batch.status_code == 200, r_batch.text
    b = r_batch.json()
    assert b["count"] == 2
    assert b["alerts_triggered"] >= 1
    assert b["results"][1]["severity"] == "EMERGENCY"


def test_copilot_endpoint_offline_mode(api_client):
    """Runs against pgvector if localhost Postgres is reachable; otherwise skips gracefully."""
    client, tok = api_client
    if not client.get("/health").json()["postgres_ro_ok"]:
        pytest.skip("PostgreSQL not reachable from current test sandbox")

    r = client.post(
        "/api/v1/copilot/diagnose",
        json={
            "operator_query": "RACK-004 vibration is 4.35 mm/s and GPU temp is 85.8 C. What SOP mitigation applies?",
            "telemetry": _valid_telemetry(),
            "prompt_version": "v2",
            "offline": True,
        },
        headers={"X-Internal-Token": tok},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["report"]["primary_diagnosis"] == "PUMP_DEGRADATION"
    assert data["report"]["grounding_verified"] is True
    assert data["citation_precision"] == 1.0
    assert "SOP-CDU-003" in data["report"]["recommended_action"]
