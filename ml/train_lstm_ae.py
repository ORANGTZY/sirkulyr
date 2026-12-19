"""LSTM autoencoder for unsupervised CDU anomaly detection (PyTorch + MLflow).

Trained on NORMAL telemetry windows only; the reconstruction error is the anomaly score.

    python ml/train_lstm_ae.py --source db          # or: --source data/raw/cdu_telemetry.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import config as cfg  # noqa: E402

SEQ_LEN = 30
STRIDE = 5
MODEL_NAME = "sirkulyr-lstm-ae"


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, latent: int = 16):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        dec_in = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.decoder(dec_in)
        return self.out(y)


def build_windows(df: pd.DataFrame, mean: pd.Series | None, std: pd.Series | None):
    """Return windows [N, T, F], metadata frame. NaNs are forward/back-filled per rack."""
    xs, meta = [], []
    for rack, g in df.groupby("rack_id", sort=False):
        g = g.sort_values("ts")
        vals = g[cfg.TELEMETRY_SENSORS].ffill().bfill()
        if mean is not None:
            vals = (vals - mean) / std
        a = vals.to_numpy(np.float32)
        ends = np.arange(SEQ_LEN - 1, len(g), STRIDE)
        idx = ends[:, None] - np.arange(SEQ_LEN - 1, -1, -1)[None, :]
        xs.append(a[idx])
        lab = g["anomaly_label"].to_numpy()
        thr = g["throttle_event"].to_numpy()
        anyabn = pd.Series(lab != "normal").rolling(SEQ_LEN, min_periods=1).max().to_numpy()[ends].astype(bool)
        anythr = pd.Series(thr).rolling(SEQ_LEN, min_periods=1).max().to_numpy()[ends].astype(bool)
        meta.append(pd.DataFrame({"rack_id": rack, "ts": g["ts"].to_numpy()[ends], "label": lab[ends],
                                  "any_abnormal": anyabn, "any_throttle": anythr, "row": g.index.to_numpy()[ends]}))
    return np.concatenate(xs), pd.concat(meta, ignore_index=True)


@torch.no_grad()
def recon_error(model, x: np.ndarray, bs: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs])
        out.append(((model(xb) - xb) ** 2).mean(dim=(1, 2)).numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="db")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--quantile", type=float, default=0.995, help="validation-normal quantile used as threshold")
    ap.add_argument("--experiment", default="sirkulyr-anomaly")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(cfg.SEED); np.random.seed(cfg.SEED)
    cfg.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tel = cfg.load_telemetry(args.source)

    ts_sorted = np.sort(tel["ts"].unique())
    c1, c2 = ts_sorted[int(len(ts_sorted) * 0.6)], ts_sorted[int(len(ts_sorted) * 0.8)]
    normal_train = tel[(tel.ts < c1) & (tel.anomaly_label == "normal") & (~tel.throttle_event)]
    mean, std = normal_train[cfg.TELEMETRY_SENSORS].mean(), normal_train[cfg.TELEMETRY_SENSORS].std().replace(0, 1)

    X, meta = build_windows(tel, mean, std)
    is_normal = ~(meta.any_abnormal | meta.any_throttle)
    tr = (meta.ts < c1).to_numpy() & is_normal.to_numpy()
    va = ((meta.ts >= c1) & (meta.ts < c2)).to_numpy()
    te = (meta.ts >= c2).to_numpy()
    va_norm = va & is_normal.to_numpy()
    print(f"windows: train(normal) {tr.sum():,} | val {va.sum():,} (normal {va_norm.sum():,}) | test {te.sum():,}")

    model = LSTMAutoencoder(len(cfg.TELEMETRY_SENSORS))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()
    xt = torch.from_numpy(X[tr])
    best, best_state, hist, bad = np.inf, None, [], 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(0, len(xt), 256):
            xb = xt[perm[i:i + 256]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        v = float(recon_error(model, X[va_norm]).mean())
        hist.append((tot / len(xt), v))
        print(f"epoch {ep + 1:02d} train {tot / len(xt):.4f} val(normal) {v:.4f}")
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(best_state)

    err_va = recon_error(model, X[va_norm])
    thr = float(np.quantile(err_va, args.quantile))
    err_te = recon_error(model, X[te])
    mt = meta[te].reset_index(drop=True)
    y = mt.any_abnormal.to_numpy()
    pred = err_te >= thr
    res = {"auroc": roc_auc_score(y, err_te), "pr_auc": average_precision_score(y, err_te),
           "recall": float((pred & y).sum() / max(y.sum(), 1)),
           "false_alarm_rate": float((pred & ~y).sum() / max((~y).sum(), 1)), "threshold": thr,
           "base_rate": float(y.mean())}
    per_type = {k: float(pred[(mt.label == k).to_numpy()].mean()) for k in ("pump_degradation", "leak", "fouling")}
    print("\ntest:", {k: round(v, 4) for k, v in res.items()})
    print("recall at last step by anomaly type:", {k: round(v, 3) for k, v in per_type.items()})

    try:
        import sirkulyr_core as sc
        rows = tel.loc[mt.row.to_numpy()]
        flags = sc.hard_rule_flags(
            rows.gpu_temp_max_c.to_numpy(float), rows.flow_lpm.to_numpy(float), rows.inlet_pressure_kpa.to_numpy(float),
            rows.supply_temp_c.to_numpy(float), rows.return_temp_c.to_numpy(float),
            rows.pump_vibration_mm_s.to_numpy(float), rows.gpu_power_kw.to_numpy(float),
            rows.leak_sensor.to_numpy(np.uint8))
        rule = flags > 0
        res["hard_rule_recall"] = float((rule & y).sum() / max(y.sum(), 1))
        res["hard_rule_false_alarm_rate"] = float((rule & ~y).sum() / max((~y).sum(), 1))
        hy = rule | pred
        res["hybrid_recall"] = float((hy & y).sum() / max(y.sum(), 1))
        res["hybrid_false_alarm_rate"] = float((hy & ~y).sum() / max((~y).sum(), 1))
        print({k: round(v, 4) for k, v in res.items() if k.startswith(("hard", "hybrid"))})
    except ImportError:
        print("sirkulyr_core not installed; skipping hard-rule comparison")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot([h[0] for h in hist], label="train"); ax[0].plot([h[1] for h in hist], label="val (normal)")
    ax[0].set_title("Reconstruction loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].hist(np.log10(err_te[~y] + 1e-9), bins=60, alpha=0.6, label="normal", density=True)
    ax[1].hist(np.log10(err_te[y] + 1e-9), bins=60, alpha=0.6, label="anomalous", density=True)
    ax[1].axvline(np.log10(thr), color="r", ls="--", label="threshold"); ax[1].set_title("log10 reconstruction error (test)")
    ax[1].legend(); plt.tight_layout()
    png = cfg.ARTIFACT_DIR / "lstm_ae_diagnostics.png"; plt.savefig(png, dpi=130); plt.close()
    torch.save(model.state_dict(), cfg.ARTIFACT_DIR / "lstm_ae.pt")
    meta_json = {"threshold": thr, "seq_len": SEQ_LEN, "sensors": cfg.TELEMETRY_SENSORS,
                 "mean": mean.to_dict(), "std": std.to_dict(), "metrics": res, "recall_by_type": per_type}
    (cfg.ARTIFACT_DIR / "lstm_ae_meta.json").write_text(json.dumps(meta_json, indent=2))

    if args.no_mlflow:
        return
    mlflow.set_tracking_uri(cfg.tracking_uri())
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="lstm-autoencoder"):
        mlflow.log_params({"seq_len": SEQ_LEN, "stride": STRIDE, "hidden": 64, "latent": 16,
                           "epochs_run": len(hist), "threshold_quantile": args.quantile,
                           "n_train_windows": int(tr.sum())})
        mlflow.log_metrics({k: float(v) for k, v in res.items()})
        mlflow.log_metrics({f"recall_{k}": v for k, v in per_type.items()})
        for i, (a, b) in enumerate(hist):
            mlflow.log_metric("train_loss", a, step=i); mlflow.log_metric("val_loss", b, step=i)
        mlflow.log_artifact(str(png)); mlflow.log_artifact(str(cfg.ARTIFACT_DIR / "lstm_ae_meta.json"))
        mlflow.pytorch.log_model(model, name="model", serialization_format="pickle", input_example=X[:2],
                                 registered_model_name=None if args.no_register else MODEL_NAME)
        if not args.no_register:
            c = mlflow.MlflowClient()
            ver = max(int(v.version) for v in c.search_model_versions(f"name='{MODEL_NAME}'"))
            c.set_registered_model_alias(MODEL_NAME, "candidate", str(ver))
            print(f"registered {MODEL_NAME} v{ver} alias=candidate")


if __name__ == "__main__":
    main()
