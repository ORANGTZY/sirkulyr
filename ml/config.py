"""Shared configuration & data access for Sirkulyr Phase 2.

Secrets come only from environment / `.env`. All SQL uses bound parameters.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ARTIFACT_DIR = ROOT / "ml" / "artifacts"
SNAPSHOT_DIR = ROOT / "data" / "snapshots"
SEED = 42

TARGET = "label_throttle_15m"
# `is_throttling_now` is excluded on purpose: the model is an *early-warning* system and the
# persistence rule on that column is evaluated separately as a baseline.
FEATURES = [
    "hour_of_day", "gpu_temp_max_c", "gpu_power_kw", "supply_temp_c", "delta_t_c", "heat_load_kw",
    "pressure_drop_kpa", "thermal_resistance", "flow_per_kw", "gpu_temp_mean_15m", "gpu_temp_std_15m",
    "gpu_temp_max_15m", "gpu_temp_slope_5m", "gpu_power_mean_15m", "flow_mean_15m", "flow_std_15m",
    "flow_drop_pct_60m", "inlet_pressure_mean_15m", "inlet_pressure_slope_5m", "pump_rpm_mean_15m",
    "pump_power_per_rpm", "vibration_mean_15m",
]
TELEMETRY_SENSORS = [
    "supply_temp_c", "return_temp_c", "flow_lpm", "pump_rpm", "pump_power_w", "pump_vibration_mm_s",
    "inlet_pressure_kpa", "outlet_pressure_kpa", "gpu_temp_max_c", "gpu_power_kw",
]


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if not value or value.startswith("CHANGE_ME"):
        raise RuntimeError(f"Environment variable {name} is missing; see .env.example")
    return value


def ro_engine():
    """SQLAlchemy engine using the least-privilege `sirkulyr_readonly` role."""
    return create_engine(
        URL.create(
            "postgresql+psycopg2",
            username=_env("SIRKULYR_RO_USER", "sirkulyr_readonly"),
            password=_env("SIRKULYR_RO_PASSWORD"),
            host=_env("POSTGRES_HOST", "127.0.0.1"),
            port=int(_env("POSTGRES_PORT", "5432")),
            database=_env("POSTGRES_DB"),
        ),
        pool_pre_ping=True,
    )


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


def load_features(source: str = "db") -> pd.DataFrame:
    """Feature table, sorted by (ts, rack_id). source: 'db' or a CSV path (DVC snapshot)."""
    if source == "db":
        df = pd.read_sql(text("SELECT * FROM ml_features_cdu WHERE ts >= :t0 ORDER BY ts, rack_id"),
                         ro_engine(), params={"t0": "1970-01-01T00:00:00Z"}, parse_dates=["ts"])
    else:
        df = pd.read_csv(source, parse_dates=["ts"]).sort_values(["ts", "rack_id"])
    for c in ("label_throttle_15m", "label_anomaly_60m", "is_throttling_now", "leak_sensor_any_15m"):
        df[c] = df[c].astype(bool)
    return df.reset_index(drop=True)


def load_telemetry(source: str = "db") -> pd.DataFrame:
    if source == "db":
        df = pd.read_sql(text("SELECT * FROM cdu_telemetry WHERE ts >= :t0 ORDER BY rack_id, ts"),
                         ro_engine(), params={"t0": "1970-01-01T00:00:00Z"}, parse_dates=["ts"])
    else:
        df = pd.read_csv(source, parse_dates=["ts"]).sort_values(["rack_id", "ts"])
    return df.reset_index(drop=True)


def time_split(df: pd.DataFrame, fracs=(0.6, 0.2, 0.2), purge_minutes: int = 60):
    """Chronological train/val/test split with a purge gap (labels look up to 60 min ahead)."""
    ts_sorted = np.sort(df["ts"].unique())
    c1 = ts_sorted[int(len(ts_sorted) * fracs[0])]
    c2 = ts_sorted[int(len(ts_sorted) * (fracs[0] + fracs[1]))]
    gap = pd.Timedelta(minutes=purge_minutes)
    ts = df["ts"]
    train = df[ts < c1 - gap]
    val = df[(ts >= c1) & (ts < c2 - gap)]
    test = df[ts >= c2]
    return train, val, test
