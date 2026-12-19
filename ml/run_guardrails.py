"""Run statistical guardrails: feature drift (KS/PSI), CUSUM change-point detection on raw
telemetry and a drift-detector sanity check with an injected shift. Logs to MLflow.

    python ml/run_guardrails.py --features data/raw/ml_features_cdu.csv --telemetry data/raw/cdu_telemetry.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg  # noqa: E402
import stats_guardrails as sg  # noqa: E402


def episodes(g: pd.DataFrame, label: str) -> list[tuple[int, int]]:
    """(start_idx, end_idx) of contiguous runs of `label` within a rack-sorted frame."""
    m = (g["anomaly_label"].to_numpy() == label).astype(int)
    d = np.diff(np.r_[0, m, 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="db")
    ap.add_argument("--telemetry", default="db")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}

    feats = cfg.load_features(args.features)
    train, _, test = cfg.time_split(feats)
    cols = [c for c in cfg.FEATURES if c != "hour_of_day"]
    ks = sg.ks_drift(train, test, cols)
    ps = sg.psi_table(train, test, cols)
    print("== KS drift train vs test (top 6)\n", ks.head(6).round(4).to_string(index=False))
    print("\n== PSI train vs test (top 6)\n", ps.head(6).round(4).to_string(index=False))
    metrics["ks_features_flagged"] = float(ks.drift.sum())
    metrics["psi_max"] = float(ps.psi.max())
    metrics["psi_features_significant"] = float((ps.status == "significant").sum())

    shifted = test.copy()
    shifted["supply_temp_c"] += 3.0
    shifted["flow_mean_15m"] *= 0.9
    ks_s = sg.ks_drift(train, shifted, ["supply_temp_c", "flow_mean_15m", "gpu_power_kw"])
    ps_s = sg.psi_table(train, shifted, ["supply_temp_c", "flow_mean_15m", "gpu_power_kw"])
    print("\n== injected shift (supply +3 C, flow x0.9): detector must flag these two, not gpu_power_kw")
    print(ks_s.merge(ps_s, on="feature").round(4).to_string(index=False))
    metrics["injected_shift_detected"] = float(
        ks_s.set_index("feature").loc[["supply_temp_c", "flow_mean_15m"], "drift"].all()
        and ps_s.set_index("feature").loc[["supply_temp_c", "flow_mean_15m"], "psi"].min() > 0.25)

    tel = cfg.load_telemetry(args.telemetry)
    tel["flow_per_rpm"] = tel["flow_lpm"] / tel["pump_rpm"]   # load-independent pump-health proxy
    K, H, REF, PRE = 0.5, 8.0, 200, 300   # ref window 200 min, then 100 min of in-control monitoring
    arl0 = sg.cusum_arl0(K, H, n=300_000)
    print(f"\n== CUSUM (k={K}, h={H}) in-control ARL0 ~ {arl0:,.0f} samples (Monte-Carlo)")
    # Per episode: calibrate on the PRE minutes before onset (must be normal), monitor through the episode.
    rows = []
    for rack, g in tel.groupby("rack_id"):
        g = g.sort_values("ts").reset_index(drop=True)
        lab = g["anomaly_label"].to_numpy()
        for label, col in (("pump_degradation", "flow_per_rpm"), ("leak", "inlet_pressure_kpa")):
            for s, e in episodes(g, label):
                if s < PRE or (lab[s - PRE:s] != "normal").any():
                    continue
                res = sg.cusum(g[col].to_numpy()[s - PRE:e], ref_n=REF, k=K, h=H)
                a = res.alarm_index
                rows.append({"rack_id": rack, "type": label, "onset": s, "duration_min": e - s,
                             "delay_min": np.nan if a is None else a - PRE,
                             "false_alarm": a is not None and a < PRE})
    cu = pd.DataFrame(rows)
    print(cu.to_string(index=False))
    for label in ("pump_degradation", "leak"):
        sub = cu[cu.type == label]
        if len(sub):
            det = sub[(~sub.false_alarm) & sub.delay_min.notna()]
            print(f"{label}: detected {len(det)}/{len(sub)}, median delay {det.delay_min.median():.0f} min, "
                  f"false alarms before onset {int(sub.false_alarm.sum())}")
            metrics[f"cusum_{label}_detect_rate"] = len(det) / len(sub)
            metrics[f"cusum_{label}_median_delay_min"] = float(det.delay_min.median()) if len(det) else float("nan")
            metrics[f"cusum_{label}_false_alarms"] = float(sub.false_alarm.sum())
    metrics["cusum_arl0"] = arl0

    ks.to_csv(cfg.ARTIFACT_DIR / "drift_ks.csv", index=False)
    ps.to_csv(cfg.ARTIFACT_DIR / "drift_psi.csv", index=False)
    cu.to_csv(cfg.ARTIFACT_DIR / "cusum_events.csv", index=False)

    if args.no_mlflow:
        return
    mlflow.set_tracking_uri(cfg.tracking_uri())
    mlflow.set_experiment("sirkulyr-guardrails")
    with mlflow.start_run(run_name="drift-and-cusum"):
        mlflow.log_params({"cusum_k": K, "cusum_h": H, "cusum_ref_n": REF, "ks_alpha": 0.01})
        mlflow.log_metrics({k: v for k, v in metrics.items() if not np.isnan(v)})
        for f in ("drift_ks.csv", "drift_psi.csv", "cusum_events.csv"):
            mlflow.log_artifact(str(cfg.ARTIFACT_DIR / f))


if __name__ == "__main__":
    main()
