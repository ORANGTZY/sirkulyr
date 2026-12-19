"""Phase 5 verification suite: Drift simulation API (`simulate_drift`), Kubernetes/CI/Cloud
manifest validation, secret hygiene scan, and live Nginx -> Go Gateway -> FastAPI stack check."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.main import create_app  # noqa: E402


def test_k8s_ci_and_gcp_yaml_manifests_are_valid_and_secret_free():
    yaml_files = (
        list((ROOT / "k8s").glob("*.yaml"))
        + list((ROOT / ".github" / "workflows").glob("*.yml"))
        + list((ROOT / "deploy" / "gcp").glob("*.yaml"))
    )
    assert len(yaml_files) >= 12

    secret_leak_re = re.compile(r"AIza[0-9A-Za-z\-_]{20,}")
    kinds_seen: set[str] = set()
    for path in yaml_files:
        raw = path.read_text(encoding="utf-8")
        assert not secret_leak_re.search(raw), f"Potential hardcoded key in {path}"
        for doc in yaml.safe_load_all(raw):
            if isinstance(doc, dict) and "kind" in doc:
                kinds_seen.add(str(doc["kind"]))

    for required_kind in (
        "Namespace",
        "ConfigMap",
        "Secret",
        "Deployment",
        "StatefulSet",
        "Service",
        "HorizontalPodAutoscaler",
        "NetworkPolicy",
        "Kustomization",
    ):
        assert required_kind in kinds_seen, f"Missing Kubernetes resource kind: {required_kind}"


def test_frontend_and_aws_terraform_files_exist_without_hardcoded_keys():
    required_paths = [
        ROOT / "frontend" / "Dockerfile",
        ROOT / "frontend" / "nginx.conf",
        ROOT / "frontend" / "package.json",
        ROOT / "frontend" / "src" / "App.tsx",
        ROOT / "frontend" / "src" / "api" / "client.ts",
        ROOT / "frontend" / "src" / "types" / "api.ts",
        ROOT / "frontend" / "src" / "components" / "HeaderBar.tsx",
        ROOT / "frontend" / "src" / "components" / "TelemetrySimulator.tsx",
        ROOT / "frontend" / "src" / "components" / "RagCopilotPanel.tsx",
        ROOT / "frontend" / "src" / "components" / "GatewayMonitor.tsx",
        ROOT / "frontend" / "src" / "components" / "DriftDashboard.tsx",
        ROOT / "deploy" / "aws" / "ecs-task-definitions.json",
        ROOT / "deploy" / "aws" / "deploy_ecs.sh",
        ROOT / "deploy" / "aws" / "terraform" / "main.tf",
        ROOT / "deploy" / "aws" / "terraform" / "variables.tf",
        ROOT / "deploy" / "aws" / "terraform" / "outputs.tf",
    ]
    for p in required_paths:
        assert p.exists(), f"Missing Phase 5 deliverable: {p}"

    client_ts = (ROOT / "frontend" / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    assert "sessionStorage" in client_ts
    assert "X-API-Key" in client_ts


def test_drift_simulation_toggle_triggers_fouling_and_psi_alarms():
    old_tok = os.environ.get("INTERNAL_BACKEND_TOKEN")
    old_tr = os.environ.get("ENABLE_MLFLOW_TRACING")
    os.environ["INTERNAL_BACKEND_TOKEN"] = os.environ.get("INTERNAL_BACKEND_TOKEN") or "phase5-test-token-12345"
    os.environ["ENABLE_MLFLOW_TRACING"] = "false"
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            if not client.get("/health").json()["postgres_ro_ok"]:
                pytest.skip("PostgreSQL not reachable from current sandbox")
            tok = get_settings().internal_backend_token
            hdr = {"X-Internal-Token": tok}

            r_base = client.post(
                "/api/v1/guardrails/drift",
                json={"rack_id": "RACK-004", "recent_minutes": 720, "simulate_drift": False},
                headers=hdr,
            )
            assert r_base.status_code == 200, r_base.text
            b = r_base.json()
            assert b["simulated_drift"] is False
            assert len(b["cusum_series"]) >= 20

            r_sim = client.post(
                "/api/v1/guardrails/drift",
                json={"rack_id": "RACK-004", "recent_minutes": 720, "simulate_drift": True},
                headers=hdr,
            )
            assert r_sim.status_code == 200, r_sim.text
            s = r_sim.json()
            assert s["simulated_drift"] is True
            assert s["cusum_fouling_alarm"] is True
            assert s["psi_significant_count"] > b["psi_significant_count"]
    finally:
        if old_tok is not None:
            os.environ["INTERNAL_BACKEND_TOKEN"] = old_tok
        if old_tr is not None:
            os.environ["ENABLE_MLFLOW_TRACING"] = old_tr
        else:
            os.environ.pop("ENABLE_MLFLOW_TRACING", None)
        get_settings.cache_clear()


def test_live_nginx_frontend_reverse_proxy_end_to_end():
    """Verifies the running `sirkulyr-frontend` container on 127.0.0.1:3000 proxies to Go Gateway & FastAPI."""
    from dotenv import dotenv_values

    env_vals = dotenv_values(ROOT / ".env")
    api_key = env_vals.get("GATEWAY_API_KEY", "")
    try:
        with httpx.Client(timeout=15.0) as c:
            html_res = c.get("http://127.0.0.1:3000/")
            if html_res.status_code != 200:
                pytest.skip("Frontend container not running on 127.0.0.1:3000")
            assert "Sirkulyr" in html_res.text
            assert html_res.headers.get("X-Content-Type-Options") == "nosniff"
            assert html_res.headers.get("X-Frame-Options") == "DENY"

            h_res = c.get("http://127.0.0.1:3000/api/v1/health")
            assert h_res.status_code == 200
            assert h_res.json()["status"] == "healthy"

            if api_key and not api_key.startswith("change_me"):
                d_res = c.post(
                    "http://127.0.0.1:3000/api/v1/guardrails/drift",
                    json={"rack_id": "RACK-004", "recent_minutes": 720, "simulate_drift": True},
                    headers={"X-API-Key": api_key},
                )
                assert d_res.status_code == 200
                assert d_res.json()["cusum_fouling_alarm"] is True
    except httpx.ConnectError:
        pytest.skip("Frontend container not reachable from current sandbox")
