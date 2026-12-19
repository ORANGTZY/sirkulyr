#!/usr/bin/env python3
"""Synthetic CDU telemetry generator + PostgreSQL loader for Sirkulyr (Phase 1).

Usage
-----
    python data/generate_dummy_data.py                 # CSV snapshots only -> data/raw/
    python data/generate_dummy_data.py --load          # CSV + load into PostgreSQL
    python data/generate_dummy_data.py --load --racks 12 --days 21 --seed 7

Credentials are read exclusively from environment variables / `.env`
(see `.env.example`). All SQL uses static statements, bound parameters,
`psycopg2.sql` composition (identifiers / literals) or COPY - never string formatting.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

FREQ_MIN = 1  # sampling cadence (minutes); feature_engineering.sql assumes 1-minute rows
THROTTLE_TEMP_C = 85.0
RACK_MODELS = [  # gpu_model, gpu_count, rated_power_kw
    ("NVIDIA GB200 NVL72", 72, 120.0),
    ("NVIDIA HGX B200", 64, 90.0),
    ("NVIDIA HGX H100", 32, 42.0),
]
TELEMETRY_COLS = [
    "rack_id", "ts", "supply_temp_c", "return_temp_c", "flow_lpm", "pump_rpm",
    "pump_power_w", "pump_vibration_mm_s", "inlet_pressure_kpa", "outlet_pressure_kpa",
    "gpu_temp_max_c", "gpu_power_kw", "ambient_temp_c", "leak_sensor",
    "throttle_event", "anomaly_label",
]
RACK_COLS = ["rack_id", "site", "row_label", "gpu_model", "gpu_count",
             "rated_power_kw", "cdu_model", "commissioned_at"]


# ------------------------------------------------------------------ simulation
def make_racks(n_racks: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(n_racks):
        model, count, kw = RACK_MODELS[i % len(RACK_MODELS)]
        rows.append({
            "rack_id": f"RACK-{i + 1:03d}",
            "site": "JKT-DC1" if i % 2 == 0 else "JKT-DC2",
            "row_label": f"R{i // 4 + 1}",
            "gpu_model": model,
            "gpu_count": count,
            "rated_power_kw": kw,
            "cdu_model": "CDU-250kW-LC",
            "commissioned_at": (pd.Timestamp("2025-01-01")
                                + pd.Timedelta(days=int(rng.integers(0, 365)))).date(),
        })
    return pd.DataFrame(rows, columns=RACK_COLS)


def _utilisation(n: int, rng: np.random.Generator) -> np.ndarray:
    """Piecewise-constant job blocks + diurnal drift + noise, in [0.05, 1]."""
    u = np.empty(n)
    i = 0
    while i < n:
        length = int(rng.integers(30, 300))
        u[i:i + length] = rng.choice([0.25, 0.45, 0.65, 0.85, 0.95, 1.0],
                                     p=[0.10, 0.15, 0.20, 0.25, 0.15, 0.15])
        i += length
    minutes = np.arange(n)
    u = u + 0.06 * np.sin(2 * np.pi * minutes / 1440) + rng.normal(0, 0.02, n)
    return np.clip(u, 0.05, 1.0)


def _inject_events(n: int, rng: np.random.Generator):
    """Return per-minute arrays: pump health, leak loss fraction, fouling factor, label."""
    health = np.ones(n)
    leak = np.zeros(n)
    foul = np.ones(n)
    label = np.full(n, "normal", dtype=object)
    # One event per time zone, so train / validation / test periods all contain incidents
    # (a purely random placement can leave later chronological splits without any positives).
    zones = [(0.03, 0.30), (0.30, 0.57), (0.62, 0.78), (0.84, 0.98)]
    for z0, z1 in zones:
        kind = rng.choice(["pump_degradation", "leak", "fouling"], p=[0.4, 0.3, 0.3])
        dur = {"pump_degradation": int(rng.integers(360, 1080)),
               "leak": int(rng.integers(60, 180)),
               "fouling": int(rng.integers(720, 1440))}[kind]
        lo, hi = int(z0 * n), int(z1 * n) - dur - 30
        if hi <= lo:
            continue
        s = int(rng.integers(lo, hi)); e = s + dur
        ramp = np.linspace(0, 1, dur)
        if kind == "pump_degradation":
            health[s:e] = 1 - rng.uniform(0.35, 0.50) * ramp
        elif kind == "leak":
            leak[s:e] = rng.uniform(0.15, 0.30) * ramp ** 1.5
        else:
            foul[s:e] = 1 + rng.uniform(0.30, 0.50) * ramp
        label[s:e] = kind
    return health, leak, foul, label


def simulate_rack(rack: pd.Series, index: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(index)
    kw_rated = float(rack["rated_power_kw"])
    minutes = np.arange(n)

    util = _utilisation(n, rng)
    health, leak_loss, foul, label = _inject_events(n, rng)

    gpu_power = kw_rated * (0.15 + 0.85 * util) + rng.normal(0, kw_rated * 0.005, n)
    ambient = 24 + 3 * np.sin(2 * np.pi * (minutes - 360) / 1440) + rng.normal(0, 0.3, n)

    # facility water supply with occasional warm excursions (chiller disturbances)
    supply = 32 + 0.8 * np.sin(2 * np.pi * minutes / 1440) + rng.normal(0, 0.25, n)
    for z0, z1, cnt in [(0.02, 0.58, 3), (0.62, 0.78, 2), (0.84, 0.98, 2)]:
        for _ in range(cnt):
            d = int(rng.integers(60, 200))
            s = int(rng.integers(int(z0 * n), int(z1 * n) - d))
            supply[s:s + d] += rng.uniform(5, 9) * np.hanning(d)

    # pump: rpm follows heat load; flow drops with pump wear and leaks
    rpm_cmd = 1500 + 2000 * np.clip(gpu_power / kw_rated, 0, 1)
    pump_rpm = rpm_cmd + rng.normal(0, 15, n)
    flow_max = kw_rated / 0.637 * 1.1              # L/min at 3500 rpm
    flow = flow_max * (pump_rpm / 3500) * health * (1 - leak_loss) + rng.normal(0, 0.8, n)
    flow = np.clip(flow, 5, None)

    heat_liq = 0.8 * gpu_power                     # 80% of heat goes into the liquid loop
    delta_t = heat_liq / (flow * 0.98 / 60.0 * 3.9)
    ret = supply + delta_t + rng.normal(0, 0.1, n)

    pump_power = 3000 * (pump_rpm / 3500) ** 3 * (1 + 0.35 * (1 - health)) + rng.normal(0, 20, n)
    vibration = 1.5 + 6.0 * (1 - health) + 0.3 * (pump_rpm / 3500) + rng.normal(0, 0.1, n)

    inlet_p = 250 - 90 * leak_loss / 0.3 + rng.normal(0, 1.2, n)
    dp = 120 * (flow / (flow_max * 0.9)) ** 2
    outlet_p = inlet_p - dp + rng.normal(0, 1.0, n)

    # GPU temperature: steady-state target with first-order lag (tau ~ 3 min)
    r_th = 40.0
    target = supply + delta_t + r_th * (gpu_power / kw_rated) * foul
    gpu_temp = np.empty(n)
    gpu_temp[0] = target[0]
    alpha = 1 - np.exp(-FREQ_MIN / 3.0)
    for i in range(1, n):
        gpu_temp[i] = gpu_temp[i - 1] + alpha * (target[i] - gpu_temp[i - 1])
    gpu_temp += rng.normal(0, 0.4, n)

    throttle = gpu_temp >= THROTTLE_TEMP_C
    leak_sensor = (leak_loss > 0.12) & (rng.random(n) > 0.15)   # 15% missed detections
    leak_sensor |= rng.random(n) < 0.0003                         # rare false alarms

    df = pd.DataFrame({
        "rack_id": rack["rack_id"], "ts": index,
        "supply_temp_c": supply, "return_temp_c": ret, "flow_lpm": flow,
        "pump_rpm": pump_rpm, "pump_power_w": pump_power,
        "pump_vibration_mm_s": vibration, "inlet_pressure_kpa": inlet_p,
        "outlet_pressure_kpa": outlet_p, "gpu_temp_max_c": gpu_temp,
        "gpu_power_kw": gpu_power, "ambient_temp_c": ambient,
        "leak_sensor": leak_sensor, "throttle_event": throttle, "anomaly_label": label,
    })
    # realistic sensor dropouts (~0.3%) on a few channels; rows themselves are never skipped
    for col in ["flow_lpm", "inlet_pressure_kpa", "ambient_temp_c", "pump_vibration_mm_s"]:
        df.loc[rng.random(n) < 0.003, col] = np.nan
    num_cols = df.select_dtypes("float").columns
    df[num_cols] = df[num_cols].round(3)
    return df


def generate(n_racks: int, days: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    racks = make_racks(n_racks, rng)
    end = pd.Timestamp("2026-01-15", tz="UTC")
    index = pd.date_range(end=end, periods=days * 24 * 60 // FREQ_MIN, freq=f"{FREQ_MIN}min")
    frames = [simulate_rack(r, index, rng) for _, r in racks.iterrows()]
    return racks, pd.concat(frames, ignore_index=True)[TELEMETRY_COLS]


# ------------------------------------------------------------------ database loader
def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value or value.startswith("CHANGE_ME"):
        sys.exit(f"Environment variable {name} is missing or still a placeholder. "
                 f"Copy .env.example to .env and set real values.")
    return value


def load_to_postgres(racks_csv: Path, telemetry_csv: Path) -> None:
    import psycopg2
    from psycopg2 import sql
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=_require_env("POSTGRES_DB"),
        user=_require_env("POSTGRES_USER"),
        password=_require_env("POSTGRES_PASSWORD"),
    )
    ro_user = os.environ.get("SIRKULYR_RO_USER", "sirkulyr_readonly")
    ro_password = _require_env("SIRKULYR_RO_PASSWORD")
    try:
        with conn, conn.cursor() as cur:
            cur.execute((ROOT / "data" / "schema.sql").read_text(encoding="utf-8"))
            # ALTER ROLE cannot take bind parameters -> safe composition of identifier + literal
            cur.execute(sql.SQL("ALTER ROLE {} WITH PASSWORD {}").format(
                sql.Identifier(ro_user), sql.Literal(ro_password)))
            cur.execute("TRUNCATE cdu_telemetry, ml_features_cdu, gpu_racks RESTART IDENTITY CASCADE")

            racks = pd.read_csv(racks_csv)
            execute_values(
                cur,
                "INSERT INTO gpu_racks (rack_id, site, row_label, gpu_model, gpu_count, "
                "rated_power_kw, cdu_model, commissioned_at) VALUES %s",
                [tuple(r) for r in racks[RACK_COLS].itertuples(index=False, name=None)],
            )
            with telemetry_csv.open("r", encoding="utf-8") as fh:
                cur.copy_expert(
                    "COPY cdu_telemetry (" + ", ".join(TELEMETRY_COLS) +
                    ") FROM STDIN WITH (FORMAT csv, HEADER true)", fh)  # constant column list
            cur.execute((ROOT / "data" / "feature_engineering.sql").read_text(encoding="utf-8"))
            cur.execute("SELECT (SELECT count(*) FROM cdu_telemetry), (SELECT count(*) FROM ml_features_cdu)")
            n_tel, n_feat = cur.fetchone()
        print(f"Loaded cdu_telemetry={n_tel:,} rows, ml_features_cdu={n_feat:,} rows")
    finally:
        conn.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--racks", type=int, default=10)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--load", action="store_true", help="load into PostgreSQL and build features")
    args = p.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    racks, telemetry = generate(args.racks, args.days, args.seed)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    racks_csv, telemetry_csv = RAW_DIR / "gpu_racks.csv", RAW_DIR / "cdu_telemetry.csv"
    racks.to_csv(racks_csv, index=False)
    telemetry.to_csv(telemetry_csv, index=False)
    print(f"Wrote {len(racks)} racks, {len(telemetry):,} telemetry rows to {RAW_DIR}")
    print(f"Throttle rate: {telemetry['throttle_event'].mean():.2%} | "
          f"anomaly share: {(telemetry['anomaly_label'] != 'normal').mean():.2%}")

    if args.load:
        load_to_postgres(racks_csv, telemetry_csv)


if __name__ == "__main__":
    main()

