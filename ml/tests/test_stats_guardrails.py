import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats_guardrails as sg  # noqa: E402


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20_000)
    assert sg.psi(a, rng.normal(0, 1, 20_000)) < 0.02
    assert sg.psi(a, rng.normal(1.5, 1, 20_000)) > 0.25


def test_ks_flags_only_shifted_column():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(size=5000)})
    cur = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.normal(1, 1, 5000)})
    out = sg.ks_drift(ref, cur, ["a", "b"]).set_index("feature")
    assert out.loc["b", "drift"] and not out.loc["a", "drift"]


def test_cusum_detects_mean_shift_quickly_without_false_alarm():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(10, 1, 1000), rng.normal(11.5, 1, 200)]
    res = sg.cusum(x, ref_n=500, k=0.5, h=8)
    assert res.alarm_index is not None and 1000 <= res.alarm_index < 1040


def test_cusum_quiet_on_in_control_data():
    x = np.random.default_rng(3).normal(size=3000)
    assert sg.cusum(x, ref_n=500, k=0.5, h=8).alarm_index is None


def test_mcnemar_and_wilson():
    y = np.array([1] * 50 + [0] * 50)
    perfect, bad = y.copy(), 1 - y
    assert sg.mcnemar_exact(y, perfect, bad)["p_value"] < 1e-10
    assert sg.mcnemar_exact(y, perfect, perfect)["p_value"] == 1.0
    lo, hi = sg.wilson_ci(50, 100)
    assert lo < 0.5 < hi


def test_cluster_bootstrap_prefers_better_scorer():
    rng = np.random.default_rng(4)
    y = rng.random(4000) < 0.1
    good = y + rng.normal(0, 0.3, 4000)
    noise = rng.normal(size=4000)
    groups = np.repeat(np.arange(40), 100)
    r = sg.cluster_bootstrap_pr_auc_diff(y, good, noise, groups, n_boot=100)
    assert r["diff"] > 0.3 and r["ci95_low"] > 0
