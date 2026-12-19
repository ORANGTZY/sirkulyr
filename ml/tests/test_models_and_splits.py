import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from train_lstm_ae import LSTMAutoencoder, recon_error  # noqa: E402
from train_xgb import cost_curve  # noqa: E402


def test_time_split_enforces_chronological_order_and_purge_gap():
    ts = pd.date_range("2026-01-01", periods=1000, freq="1min", tz="UTC")
    df = pd.DataFrame({"ts": np.tile(ts, 2), "rack_id": np.repeat(["R1", "R2"], 1000), "x": 1.0})
    tr, va, te = cfg.time_split(df, fracs=(0.6, 0.2, 0.2), purge_minutes=60)
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert (va["ts"].min() - tr["ts"].max()) >= pd.Timedelta(minutes=60)
    assert (te["ts"].min() - va["ts"].max()) >= pd.Timedelta(minutes=60)


def test_cost_curve_selects_expected_threshold():
    y = np.array([False] * 90 + [True] * 10)
    score = np.linspace(0.0, 1.0, 100)
    cc = cost_curve(y, score, cost_fn=10.0, cost_fp=1.0, n_grid=100)
    best = cc.loc[cc["cost"].idxmin()]
    assert best["cost"] == 0.0
    assert best["recall"] == 1.0 and best["precision"] == 1.0


def test_lstm_autoencoder_shapes_and_recon_error():
    n_features = len(cfg.TELEMETRY_SENSORS)
    model = LSTMAutoencoder(n_features=n_features, hidden=16, latent=4)
    x = np.random.default_rng(0).normal(size=(12, 30, n_features)).astype(np.float32)
    out = model(torch.from_numpy(x))
    assert out.shape == (12, 30, n_features)
    err = recon_error(model, x, bs=5)
    assert err.shape == (12,)
    assert np.all(np.isfinite(err)) and np.all(err >= 0.0)
