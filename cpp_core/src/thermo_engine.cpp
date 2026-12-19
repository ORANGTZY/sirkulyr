#include "thermo_engine.hpp"

#include <cmath>
#include <limits>

namespace sirkulyr {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}

double heat_load_kw(double flow_lpm, double supply_c, double return_c, const Coolant& c) noexcept {
    return flow_lpm * c.rho_kg_per_l / 60.0 * c.cp_kj_per_kg_k * (return_c - supply_c);
}

void heat_load_kw_array(const double* flow, const double* supply, const double* ret,
                        double* out, std::size_t n, const Coolant& c) noexcept {
    const double k = c.rho_kg_per_l / 60.0 * c.cp_kj_per_kg_k;
    for (std::size_t i = 0; i < n; ++i) out[i] = flow[i] * k * (ret[i] - supply[i]);
}

double thermal_resistance(double gpu_temp_c, double supply_c, double power_kw) noexcept {
    if (!(power_kw > 0.0)) return kNaN;
    return (gpu_temp_c - supply_c) / power_kw;
}

void rolling_mean(const double* x, double* out, std::size_t n, std::size_t window) noexcept {
    if (window == 0) window = 1;
    double sum = 0.0;
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isnan(x[i])) { sum += x[i]; ++cnt; }
        if (i >= window && !std::isnan(x[i - window])) { sum -= x[i - window]; --cnt; }
        out[i] = cnt ? sum / static_cast<double>(cnt) : kNaN;
    }
}

void rolling_slope(const double* x, double* out, std::size_t n, std::size_t window) noexcept {
    if (window < 2) window = 2;
    const double w = static_cast<double>(window);
    const double xm = (w - 1.0) / 2.0;
    const double sxx = w * (w * w - 1.0) / 12.0;  // sum (t - tm)^2
    // O(1) sliding update of S1 = sum(y_j) and S2 = sum(j * y_j); exact recompute when the
    // window becomes NaN-free again and every 2048 steps to bound floating-point drift.
    double s1 = 0.0, s2 = 0.0;
    std::size_t nan_cnt = 0, since_rebuild = 0;
    bool valid = false;  // sums currently describe the window ending at i-1
    for (std::size_t i = 0; i < n; ++i) {
        if (i + 1 < window) { if (std::isnan(x[i])) ++nan_cnt; out[i] = kNaN; continue; }
        if (i + 1 == window) { if (std::isnan(x[i])) ++nan_cnt; }
        else {
            if (std::isnan(x[i])) ++nan_cnt;
            if (std::isnan(x[i - window])) --nan_cnt;
        }
        if (nan_cnt > 0) { valid = false; out[i] = kNaN; continue; }
        if (!valid || since_rebuild >= 2048) {
            const double* p = x + (i + 1 - window);
            s1 = 0.0; s2 = 0.0;
            for (std::size_t j = 0; j < window; ++j) { s1 += p[j]; s2 += static_cast<double>(j) * p[j]; }
            valid = true; since_rebuild = 0;
        } else {
            const double y0 = x[i - window];
            const double s1_old = s1;
            s1 = s1_old - y0 + x[i];
            s2 = s2 - s1_old + y0 + (w - 1.0) * x[i];
            ++since_rebuild;
        }
        out[i] = (s2 - xm * s1) / sxx;
    }
}

void hard_rule_flags(const double* gpu_temp, const double* flow, const double* inlet_pressure,
                     const double* supply, const double* ret, const double* vibration,
                     const double* gpu_power, const std::uint8_t* leak_sensor,
                     std::uint8_t* out, std::size_t n,
                     const RuleThresholds& th, const Coolant& c) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        std::uint8_t f = 0;
        if (leak_sensor[i]) f |= RULE_LEAK_SENSOR;
        if (gpu_temp[i] >= th.gpu_temp_critical_c) f |= RULE_GPU_CRITICAL;           // NaN -> false
        if (flow[i] < th.min_flow_lpm) f |= RULE_LOW_FLOW;
        if (inlet_pressure[i] < th.min_inlet_pressure_kpa) f |= RULE_LOW_PRESSURE;
        const double dt = ret[i] - supply[i];
        if (dt > th.max_delta_t_c) f |= RULE_HIGH_DELTA_T;
        if (vibration[i] > th.max_vibration_mm_s) f |= RULE_HIGH_VIBRATION;
        const double q = heat_load_kw(flow[i], supply[i], ret[i], c);
        const double expected = th.liquid_capture_ratio * gpu_power[i];
        if (expected > 0.0 && std::fabs(q - expected) / expected > th.heat_balance_tol)
            f |= RULE_HEAT_IMBALANCE;                                                   // NaN -> false
        out[i] = f;
    }
}

}  // namespace sirkulyr
