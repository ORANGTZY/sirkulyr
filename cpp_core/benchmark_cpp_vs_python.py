"""Benchmark: pure-Python loops vs NumPy vs the C++ core (`sirkulyr_core`).

    pip install ./cpp_core
    python cpp_core/benchmark_cpp_vs_python.py [--n 1000000]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import sirkulyr_core as sc

RHO, CP = 0.98, 3.9


def make_data(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    supply = rng.normal(32, 0.8, n)
    flow = rng.normal(130, 40, n).clip(20, None)
    power = rng.uniform(20, 120, n)
    return {
        "gpu_temp": rng.normal(70, 8, n), "flow": flow,
        "pressure": rng.normal(250, 5, n), "supply": supply,
        "ret": supply + 0.8 * power / (flow * RHO / 60 * CP) + rng.normal(0, 0.2, n),
        "vib": rng.normal(1.8, 0.5, n), "power": power,
        "leak": (rng.random(n) < 0.001).astype(np.uint8),
    }


def heat_py(flow, supply, ret):
    return [f * RHO / 60.0 * CP * (r - s) for f, s, r in zip(flow, supply, ret)]


def heat_np(flow, supply, ret):
    return flow * RHO / 60.0 * CP * (ret - supply)


def rules_py(d, th):
    out = []
    for gt, fl, pr, su, re, vi, pw, lk in zip(d["gpu_temp"], d["flow"], d["pressure"], d["supply"],
                                              d["ret"], d["vib"], d["power"], d["leak"]):
        f = 0
        if lk: f |= 1
        if gt >= th.gpu_temp_critical_c: f |= 2
        if fl < th.min_flow_lpm: f |= 4
        if pr < th.min_inlet_pressure_kpa: f |= 8
        if re - su > th.max_delta_t_c: f |= 16
        if vi > th.max_vibration_mm_s: f |= 32
        q = fl * RHO / 60.0 * CP * (re - su)
        e = th.liquid_capture_ratio * pw
        if e > 0 and abs(q - e) / e > th.heat_balance_tol: f |= 64
        out.append(f)
    return out


def rules_np(d, th):
    q = d["flow"] * RHO / 60.0 * CP * (d["ret"] - d["supply"])
    e = th.liquid_capture_ratio * d["power"]
    f = (d["leak"].astype(np.uint8) * 1)
    f |= (d["gpu_temp"] >= th.gpu_temp_critical_c) * np.uint8(2)
    f |= (d["flow"] < th.min_flow_lpm) * np.uint8(4)
    f |= (d["pressure"] < th.min_inlet_pressure_kpa) * np.uint8(8)
    f |= ((d["ret"] - d["supply"]) > th.max_delta_t_c) * np.uint8(16)
    f |= (d["vib"] > th.max_vibration_mm_s) * np.uint8(32)
    f |= ((e > 0) & (np.abs(q - e) / e > th.heat_balance_tol)) * np.uint8(64)
    return f.astype(np.uint8)


def slope_np(x, w):
    """Vectorised rolling OLS slope via cumulative sums."""
    t = np.arange(w) - (w - 1) / 2
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(x, w)
    out = np.full(len(x), np.nan)
    out[w - 1:] = win @ t / (t @ t)
    return out


def slope_py(x, w):
    out = [float("nan")] * len(x)
    tm = (w - 1) / 2
    sxx = sum((j - tm) ** 2 for j in range(w))
    for i in range(w - 1, len(x)):
        seg = x[i - w + 1:i + 1]
        ym = sum(seg) / w
        out[i] = sum((j - tm) * (v - ym) for j, v in enumerate(seg)) / sxx
    return out


def timeit(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t0)
    return best, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    args = ap.parse_args()
    n = args.n
    n_py = min(n, 200_000)          # pure-Python is slow; run it on a prefix and extrapolate
    d = make_data(n)
    d_py = {k: v[:n_py] for k, v in d.items()}
    th = sc.RuleThresholds()
    rows = []

    t_py, r_py = timeit(lambda: heat_py(d_py["flow"].tolist(), d_py["supply"].tolist(), d_py["ret"].tolist()), 1)
    t_np, r_np = timeit(lambda: heat_np(d["flow"], d["supply"], d["ret"]))
    t_cc, r_cc = timeit(lambda: sc.heat_load_kw_array(d["flow"], d["supply"], d["ret"]))
    assert np.allclose(r_cc, r_np) and np.allclose(r_cc[:n_py], r_py)
    rows.append(("heat_load_kw", t_py * n / n_py, t_np, t_cc))

    args_cc = (d["gpu_temp"], d["flow"], d["pressure"], d["supply"], d["ret"], d["vib"], d["power"], d["leak"])
    t_py, r_py = timeit(lambda: rules_py({k: v.tolist() for k, v in d_py.items()}, th), 1)
    t_np, r_np = timeit(lambda: rules_np(d, th))
    t_cc, r_cc = timeit(lambda: sc.hard_rule_flags(*args_cc, th))
    assert np.array_equal(r_cc, r_np), "numpy vs C++ rule mismatch"
    assert np.array_equal(r_cc[:n_py], np.array(r_py, dtype=np.uint8)), "python vs C++ rule mismatch"
    rows.append(("hard_rule_flags", t_py * n / n_py, t_np, t_cc))

    x = d["gpu_temp"]
    t_py, r_py = timeit(lambda: slope_py(x[:20_000].tolist(), 15), 1)
    t_np, r_np = timeit(lambda: slope_np(x, 15))
    t_cc, r_cc = timeit(lambda: sc.rolling_slope(x, 15))
    assert np.allclose(r_cc, r_np, equal_nan=True, atol=1e-8)
    rows.append(("rolling_slope(w=15)", t_py * n / 20_000, t_np, t_cc))

    print(f"\nrows = {n:,}  (pure-Python times extrapolated from a prefix)\n")
    print(f"{'function':<22}{'python [s]':>12}{'numpy [s]':>12}{'C++ [s]':>12}{'vs python':>12}{'vs numpy':>10}")
    for name, a, b, c in rows:
        print(f"{name:<22}{a:>12.3f}{b:>12.4f}{c:>12.4f}{a / c:>11.0f}x{b / c:>9.1f}x")


if __name__ == "__main__":
    main()
