// Sirkulyr thermodynamics engine + hard-rule pre-filter (header-only declarations).
// Pure C++17, no Python dependency: bindings live in src/bindings.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace sirkulyr {

// Coolant properties (PG25 glycol mix by default).
struct Coolant {
    double cp_kj_per_kg_k = 3.9;   // specific heat
    double rho_kg_per_l   = 0.98;  // density
};

// Bit flags returned by hard_rule_flags(); a non-zero value means "hard-rule hit".
enum RuleFlag : std::uint8_t {
    RULE_LEAK_SENSOR   = 1u << 0,  // physical leak sensor tripped
    RULE_GPU_CRITICAL  = 1u << 1,  // GPU temperature >= critical limit
    RULE_LOW_FLOW      = 1u << 2,  // flow below minimum
    RULE_LOW_PRESSURE  = 1u << 3,  // inlet pressure below minimum
    RULE_HIGH_DELTA_T  = 1u << 4,  // return - supply above limit
    RULE_HIGH_VIBRATION = 1u << 5, // pump vibration above limit
    RULE_HEAT_IMBALANCE = 1u << 6, // thermal energy balance does not close
};

struct RuleThresholds {
    double gpu_temp_critical_c   = 90.0;
    double min_flow_lpm          = 40.0;
    double min_inlet_pressure_kpa = 200.0;
    double max_delta_t_c         = 15.0;
    double max_vibration_mm_s    = 4.0;
    double heat_balance_tol      = 0.35;  // |Q_coolant - eta*P_gpu| / (eta*P_gpu)
    double liquid_capture_ratio  = 0.80;  // eta: share of GPU power taken by the liquid loop
};

// Q [kW] = flow[L/min] * rho[kg/L] / 60 * cp[kJ/kg.K] * dT[K]
double heat_load_kw(double flow_lpm, double supply_c, double return_c, const Coolant& c) noexcept;

// Vectorised version: out[i] = heat_load_kw(flow[i], supply[i], return[i]). NaN propagates.
void heat_load_kw_array(const double* flow, const double* supply, const double* ret,
                        double* out, std::size_t n, const Coolant& c) noexcept;

// (T_gpu - T_supply) / P  [K/kW]; NaN if power <= 0.
double thermal_resistance(double gpu_temp_c, double supply_c, double power_kw) noexcept;

// Trailing rolling mean over `window` samples (min 1 valid sample, NaN ignored). O(n).
void rolling_mean(const double* x, double* out, std::size_t n, std::size_t window) noexcept;

// Trailing rolling least-squares slope (units per sample) over `window` samples.
// NaN until `window` samples are available; NaN inside the window yields NaN. O(n*window).
void rolling_slope(const double* x, double* out, std::size_t n, std::size_t window) noexcept;

// Evaluate all hard rules row-wise. NaN inputs never trigger a rule (missing != violation),
// except RULE_LEAK_SENSOR which is taken as-is from `leak_sensor`.
void hard_rule_flags(const double* gpu_temp, const double* flow, const double* inlet_pressure,
                     const double* supply, const double* ret, const double* vibration,
                     const double* gpu_power, const std::uint8_t* leak_sensor,
                     std::uint8_t* out, std::size_t n,
                     const RuleThresholds& th, const Coolant& c) noexcept;

}  // namespace sirkulyr
