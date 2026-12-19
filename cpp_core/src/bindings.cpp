#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>

#include "thermo_engine.hpp"

namespace py = pybind11;
using namespace sirkulyr;

using DArr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BArr = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

namespace {

void check_same(std::size_t n, std::size_t m, const char* what) {
    if (n != m) throw std::invalid_argument(std::string("length mismatch: ") + what);
}

DArr heat_load_np(const DArr& flow, const DArr& supply, const DArr& ret, const Coolant& c) {
    const std::size_t n = static_cast<std::size_t>(flow.size());
    check_same(n, static_cast<std::size_t>(supply.size()), "supply");
    check_same(n, static_cast<std::size_t>(ret.size()), "return");
    DArr out(n);
    {
        py::gil_scoped_release nogil;
        heat_load_kw_array(flow.data(), supply.data(), ret.data(), out.mutable_data(), n, c);
    }
    return out;
}

DArr rolling_mean_np(const DArr& x, std::size_t window) {
    const std::size_t n = static_cast<std::size_t>(x.size());
    DArr out(n);
    py::gil_scoped_release nogil;
    rolling_mean(x.data(), out.mutable_data(), n, window);
    return out;
}

DArr rolling_slope_np(const DArr& x, std::size_t window) {
    const std::size_t n = static_cast<std::size_t>(x.size());
    DArr out(n);
    py::gil_scoped_release nogil;
    rolling_slope(x.data(), out.mutable_data(), n, window);
    return out;
}

BArr hard_rules_np(const DArr& gpu_temp, const DArr& flow, const DArr& inlet_pressure,
                   const DArr& supply, const DArr& ret, const DArr& vibration,
                   const DArr& gpu_power, const BArr& leak_sensor,
                   const RuleThresholds& th, const Coolant& c) {
    const std::size_t n = static_cast<std::size_t>(gpu_temp.size());
    check_same(n, static_cast<std::size_t>(flow.size()), "flow");
    check_same(n, static_cast<std::size_t>(inlet_pressure.size()), "inlet_pressure");
    check_same(n, static_cast<std::size_t>(supply.size()), "supply");
    check_same(n, static_cast<std::size_t>(ret.size()), "return");
    check_same(n, static_cast<std::size_t>(vibration.size()), "vibration");
    check_same(n, static_cast<std::size_t>(gpu_power.size()), "gpu_power");
    check_same(n, static_cast<std::size_t>(leak_sensor.size()), "leak_sensor");
    BArr out(n);
    py::gil_scoped_release nogil;
    hard_rule_flags(gpu_temp.data(), flow.data(), inlet_pressure.data(), supply.data(), ret.data(),
                    vibration.data(), gpu_power.data(), leak_sensor.data(), out.mutable_data(), n, th, c);
    return out;
}

}  // namespace

PYBIND11_MODULE(sirkulyr_core, m) {
    m.doc() = "Sirkulyr C++ core: coolant thermodynamics and hard-rule pre-filter";
    m.attr("__version__") = "0.1.0";

    py::class_<Coolant>(m, "Coolant")
        .def(py::init<>())
        .def_readwrite("cp_kj_per_kg_k", &Coolant::cp_kj_per_kg_k)
        .def_readwrite("rho_kg_per_l", &Coolant::rho_kg_per_l);

    py::class_<RuleThresholds>(m, "RuleThresholds")
        .def(py::init<>())
        .def_readwrite("gpu_temp_critical_c", &RuleThresholds::gpu_temp_critical_c)
        .def_readwrite("min_flow_lpm", &RuleThresholds::min_flow_lpm)
        .def_readwrite("min_inlet_pressure_kpa", &RuleThresholds::min_inlet_pressure_kpa)
        .def_readwrite("max_delta_t_c", &RuleThresholds::max_delta_t_c)
        .def_readwrite("max_vibration_mm_s", &RuleThresholds::max_vibration_mm_s)
        .def_readwrite("heat_balance_tol", &RuleThresholds::heat_balance_tol)
        .def_readwrite("liquid_capture_ratio", &RuleThresholds::liquid_capture_ratio);

    m.attr("RULE_LEAK_SENSOR") = int(RULE_LEAK_SENSOR);
    m.attr("RULE_GPU_CRITICAL") = int(RULE_GPU_CRITICAL);
    m.attr("RULE_LOW_FLOW") = int(RULE_LOW_FLOW);
    m.attr("RULE_LOW_PRESSURE") = int(RULE_LOW_PRESSURE);
    m.attr("RULE_HIGH_DELTA_T") = int(RULE_HIGH_DELTA_T);
    m.attr("RULE_HIGH_VIBRATION") = int(RULE_HIGH_VIBRATION);
    m.attr("RULE_HEAT_IMBALANCE") = int(RULE_HEAT_IMBALANCE);

    m.def("heat_load_kw",
          [](double flow, double supply, double ret, const Coolant& c) { return heat_load_kw(flow, supply, ret, c); },
          py::arg("flow_lpm"), py::arg("supply_c"), py::arg("return_c"), py::arg("coolant") = Coolant{});
    m.def("heat_load_kw_array", &heat_load_np, py::arg("flow_lpm"), py::arg("supply_c"),
          py::arg("return_c"), py::arg("coolant") = Coolant{});
    m.def("thermal_resistance", &thermal_resistance, py::arg("gpu_temp_c"), py::arg("supply_c"),
          py::arg("power_kw"));
    m.def("rolling_mean", &rolling_mean_np, py::arg("x"), py::arg("window"));
    m.def("rolling_slope", &rolling_slope_np, py::arg("x"), py::arg("window"));
    m.def("hard_rule_flags", &hard_rules_np, py::arg("gpu_temp_c"), py::arg("flow_lpm"),
          py::arg("inlet_pressure_kpa"), py::arg("supply_c"), py::arg("return_c"),
          py::arg("vibration_mm_s"), py::arg("gpu_power_kw"), py::arg("leak_sensor"),
          py::arg("thresholds") = RuleThresholds{}, py::arg("coolant") = Coolant{});
}
