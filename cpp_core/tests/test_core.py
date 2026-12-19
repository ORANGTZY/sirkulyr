import numpy as np
import pytest

sc = pytest.importorskip("sirkulyr_core")


def test_heat_load_scalar_matches_formula():
    q = sc.heat_load_kw(130.0, 32.0, 40.0)
    assert q == pytest.approx(130 * 0.98 / 60 * 3.9 * 8)


def test_heat_load_array_and_length_check():
    f, s, r = np.array([100.0, 200.0]), np.array([30.0, 30.0]), np.array([40.0, 38.0])
    out = sc.heat_load_kw_array(f, s, r)
    assert out == pytest.approx(f * 0.98 / 60 * 3.9 * (r - s))
    with pytest.raises(ValueError):
        sc.heat_load_kw_array(f, s[:1], r)


def test_thermal_resistance():
    assert sc.thermal_resistance(70.0, 30.0, 20.0) == pytest.approx(2.0)
    assert np.isnan(sc.thermal_resistance(70.0, 30.0, 0.0))


def test_rolling_mean_ignores_nan():
    x = np.array([1.0, np.nan, 3.0, 5.0])
    out = sc.rolling_mean(x, 2)
    assert out == pytest.approx([1.0, 1.0, 3.0, 4.0])


def test_rolling_slope_linear_signal():
    x = 2.0 * np.arange(20) + 5
    out = sc.rolling_slope(x, 5)
    assert np.isnan(out[:4]).all()
    assert out[4:] == pytest.approx(2.0)


def test_rolling_slope_with_nans_matches_bruteforce():
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000).cumsum()
    x[rng.integers(0, 5000, 40)] = np.nan
    w = 15
    out = sc.rolling_slope(x, w)
    t = np.arange(w) - (w - 1) / 2
    for i in range(len(x)):
        if i < w - 1 or np.isnan(x[i - w + 1:i + 1]).any():
            assert np.isnan(out[i])
        else:
            assert out[i] == pytest.approx(t @ x[i - w + 1:i + 1] / (t @ t), abs=1e-7)


def test_hard_rules_flags():
    one = lambda v: np.array([v], dtype=float)
    healthy = dict(gpu_temp_c=one(70), flow_lpm=one(130), inlet_pressure_kpa=one(250), supply_c=one(32),
                   return_c=one(32 + 0.8 * 80 / (130 * 0.98 / 60 * 3.9)), vibration_mm_s=one(1.5),
                   gpu_power_kw=one(80), leak_sensor=np.array([0], dtype=np.uint8))
    assert sc.hard_rule_flags(**healthy)[0] == 0
    bad = {**healthy, "gpu_temp_c": one(95), "leak_sensor": np.array([1], dtype=np.uint8),
           "vibration_mm_s": one(6.0)}
    f = int(sc.hard_rule_flags(**bad)[0])
    assert f & sc.RULE_GPU_CRITICAL and f & sc.RULE_LEAK_SENSOR and f & sc.RULE_HIGH_VIBRATION
    nan = {**healthy, "flow_lpm": one(np.nan)}
    assert int(sc.hard_rule_flags(**nan)[0]) == 0  # missing data is not a violation
