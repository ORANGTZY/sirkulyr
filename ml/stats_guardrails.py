"""Statistical guardrails: drift tests (KS, PSI), CUSUM change-point detection and
hypothesis tests for model comparison. Pure NumPy/SciPy, no I/O."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score


def ks_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], alpha: float = 0.01,
             min_effect: float = 0.10) -> pd.DataFrame:
    """Two-sample KS per feature. Drift = Bonferroni-significant AND KS statistic >= `min_effect`.

    With ~10^4-10^5 strongly autocorrelated samples the p-value alone flags everything, so an
    effect-size floor on the KS distance keeps the alarm practically meaningful.
    """
    rows = []
    thr = alpha / max(len(cols), 1)
    for c in cols:
        a, b = ref[c].dropna().to_numpy(), cur[c].dropna().to_numpy()
        res = stats.ks_2samp(a, b)
        rows.append({"feature": c, "ks_stat": res.statistic, "p_value": res.pvalue,
                     "drift": bool(res.pvalue < thr and res.statistic >= min_effect)})
    return pd.DataFrame(rows).sort_values("ks_stat", ascending=False).reset_index(drop=True)


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins fitted on the reference sample.

    Rule of thumb: <0.1 stable, 0.1-0.25 moderate shift, >0.25 significant shift.
    """
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame({"feature": cols, "psi": [psi(ref[c], cur[c]) for c in cols]})
    out["status"] = pd.cut(out.psi, [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "significant"])
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


@dataclass
class CusumResult:
    alarm_index: int | None   # first index where an alarm fires (None if never)
    s_pos: np.ndarray
    s_neg: np.ndarray
    mu: float
    sigma: float


def cusum(x: np.ndarray, ref_n: int, k: float = 0.5, h: float = 8.0) -> CusumResult:
    """Two-sided tabular CUSUM on standardised data.

    The in-control mean/std are estimated on the first `ref_n` samples. `k` is the allowance
    (in sigmas, ~half the shift to detect) and `h` the decision interval (in sigmas).
    NaNs are skipped (the statistic is carried forward).
    """
    x = np.asarray(x, float)
    ref = x[:ref_n][~np.isnan(x[:ref_n])]
    mu, sigma = float(ref.mean()), float(ref.std(ddof=1)) or 1.0
    z = (x - mu) / sigma
    s_pos, s_neg = np.zeros(len(x)), np.zeros(len(x))
    sp = sn = 0.0
    alarm = None
    for i, zi in enumerate(z):
        if not np.isnan(zi):
            sp = max(0.0, sp + zi - k)
            sn = max(0.0, sn - zi - k)
        s_pos[i], s_neg[i] = sp, sn
        if alarm is None and i >= ref_n and (sp > h or sn > h):
            alarm = i
    return CusumResult(alarm, s_pos, s_neg, mu, sigma)


def cusum_arl0(k: float, h: float, n: int = 200_000, seed: int = 0) -> float:
    """Monte-Carlo in-control average run length (samples between false alarms)."""
    z = np.random.default_rng(seed).normal(size=n)
    sp = sn = 0.0
    runs, last = [], 0
    for i, zi in enumerate(z):
        sp, sn = max(0.0, sp + zi - k), max(0.0, sn - zi - k)
        if sp > h or sn > h:
            runs.append(i - last); last = i; sp = sn = 0.0
    return float(np.mean(runs)) if runs else float("inf")


def mcnemar_exact(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness of two classifiers (H0: equal error rate)."""
    ca, cb = (pred_a == y), (pred_b == y)
    b01 = int(np.sum(ca & ~cb))   # A right, B wrong
    b10 = int(np.sum(~ca & cb))   # A wrong, B right
    n = b01 + b10
    p = 1.0 if n == 0 else float(stats.binomtest(min(b01, b10), n, 0.5).pvalue)
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": p}


def cluster_bootstrap_pr_auc_diff(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                                  groups: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict:
    """Paired cluster bootstrap for PR-AUC(A) - PR-AUC(B).

    Rows are resampled by cluster (e.g. rack-day) because 1-minute samples are strongly
    autocorrelated; a plain row bootstrap would give over-optimistic confidence intervals.
    One-sided p-value for H0: PR-AUC(A) <= PR-AUC(B).
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    point = average_precision_score(y, score_a) - average_precision_score(y, score_b)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_g[g] for g in pick])
        if y[idx].sum() == 0:
            continue
        diffs.append(average_precision_score(y[idx], score_a[idx]) - average_precision_score(y[idx], score_b[idx]))
    d = np.array(diffs)
    return {"diff": float(point), "ci95_low": float(np.percentile(d, 2.5)),
            "ci95_high": float(np.percentile(d, 97.5)), "p_one_sided": float(np.mean(d <= 0)),
            "n_valid_boot": int(len(d))}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion (e.g. recall at a fixed threshold)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)
