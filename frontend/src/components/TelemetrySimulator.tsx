import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpenCheck,
  CheckCircle,
  Cpu,
  Flame,
  Gauge,
  Play,
  Sliders,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ingestTelemetry } from "../api/client";
import type { AlertSeverity, InferenceResponse, TelemetryFrame } from "../types/api";

interface TelemetrySimulatorProps {
  telemetry: TelemetryFrame;
  onTelemetryChange: (next: TelemetryFrame) => void;
  onSendToCopilot: () => void;
}

const PRESETS: { label: string; badge: string; frame: TelemetryFrame }[] = [
  {
    label: "Nominal GB200 (120 kW)",
    badge: "NORMAL",
    frame: {
      rack_id: "RACK-001",
      gpu_model: "NVIDIA GB200 NVL72",
      rated_power_kw: 120,
      supply_temp_c: 31.8,
      return_temp_c: 39.2,
      flow_lpm: 158,
      pump_rpm: 2950,
      pump_power_w: 1810,
      pump_vibration_mm_s: 1.58,
      inlet_pressure_kpa: 250.2,
      outlet_pressure_kpa: 142.0,
      gpu_temp_max_c: 71.4,
      gpu_power_kw: 98.0,
      ambient_temp_c: 24.5,
      leak_sensor: false,
      gpu_temp_slope_5m: 0.02,
      inlet_pressure_slope_5m: 0.0,
      flow_drop_pct_60m: 0.3,
    },
  },
  {
    label: "Thermal Throttling Onset",
    badge: "SOP-001",
    frame: {
      rack_id: "RACK-004",
      gpu_model: "NVIDIA GB200 NVL72",
      rated_power_kw: 120,
      supply_temp_c: 32.4,
      return_temp_c: 42.3,
      flow_lpm: 149,
      pump_rpm: 3020,
      pump_power_w: 1940,
      pump_vibration_mm_s: 1.72,
      inlet_pressure_kpa: 249.4,
      outlet_pressure_kpa: 140.5,
      gpu_temp_max_c: 84.5,
      gpu_power_kw: 117.5,
      ambient_temp_c: 25.0,
      leak_sensor: false,
      gpu_temp_slope_5m: 0.52,
      inlet_pressure_slope_5m: -0.03,
      flow_drop_pct_60m: 1.2,
    },
  },
  {
    label: "Stealth Micro-Weep Leak",
    badge: "SOP-002",
    frame: {
      rack_id: "RACK-005",
      gpu_model: "NVIDIA HGX B200",
      rated_power_kw: 90,
      supply_temp_c: 32.0,
      return_temp_c: 41.6,
      flow_lpm: 101,
      pump_rpm: 3080,
      pump_power_w: 2040,
      pump_vibration_mm_s: 1.84,
      inlet_pressure_kpa: 184.5,
      outlet_pressure_kpa: 108.0,
      gpu_temp_max_c: 81.2,
      gpu_power_kw: 82.0,
      ambient_temp_c: 24.7,
      leak_sensor: false,
      gpu_temp_slope_5m: 0.36,
      inlet_pressure_slope_5m: -2.4,
      flow_drop_pct_60m: 18.2,
    },
  },
  {
    label: "CDU Pump Bearing Wear",
    badge: "SOP-003",
    frame: {
      rack_id: "RACK-002",
      gpu_model: "NVIDIA HGX B200",
      rated_power_kw: 90,
      supply_temp_c: 32.1,
      return_temp_c: 43.1,
      flow_lpm: 88,
      pump_rpm: 3260,
      pump_power_w: 3390,
      pump_vibration_mm_s: 4.38,
      inlet_pressure_kpa: 248.2,
      outlet_pressure_kpa: 171.0,
      gpu_temp_max_c: 83.4,
      gpu_power_kw: 83.0,
      ambient_temp_c: 25.1,
      leak_sensor: false,
      gpu_temp_slope_5m: 0.31,
      inlet_pressure_slope_5m: -0.02,
      flow_drop_pct_60m: 24.5,
    },
  },
  {
    label: "HX Cold-Plate Fouling",
    badge: "SOP-004",
    frame: {
      rack_id: "RACK-006",
      gpu_model: "NVIDIA HGX H100",
      rated_power_kw: 42,
      supply_temp_c: 32.0,
      return_temp_c: 41.0,
      flow_lpm: 58,
      pump_rpm: 3180,
      pump_power_w: 2240,
      pump_vibration_mm_s: 1.74,
      inlet_pressure_kpa: 250.3,
      outlet_pressure_kpa: 112.0,
      gpu_temp_max_c: 84.8,
      gpu_power_kw: 39.8,
      ambient_temp_c: 24.4,
      leak_sensor: false,
      gpu_temp_slope_5m: 0.24,
      inlet_pressure_slope_5m: 0.01,
      flow_drop_pct_60m: 2.1,
    },
  },
];

function severityBadge(sev: AlertSeverity): { pill: string; rail: string } {
  switch (sev) {
    case "EMERGENCY":
    case "CRITICAL":
      return {
        pill: "border-rose-500/50 bg-[#2c0b0e] text-rose-200",
        rail: "border-l-rose-500",
      };
    case "WARNING":
    case "ADVISORY":
      return {
        pill: "border-amber-500/50 bg-[#2a1c05] text-amber-200",
        rail: "border-l-amber-400",
      };
    default:
      return {
        pill: "border-emerald-500/50 bg-[#06281e] text-emerald-200",
        rail: "border-l-emerald-400",
      };
  }
}

export const TelemetrySimulator: React.FC<TelemetrySimulatorProps> = ({
  telemetry,
  onTelemetryChange,
  onSendToCopilot,
}) => {
  const [result, setResult] = useState<InferenceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [compactViewport, setCompactViewport] = useState(() =>
    typeof window !== "undefined" ? window.innerWidth < 640 : false
  );

  useEffect(() => {
    const mq = window.matchMedia("(max-width: 639px)");
    const onChange = (ev: MediaQueryListEvent) => setCompactViewport(ev.matches);
    setCompactViewport(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const updateField = <K extends keyof TelemetryFrame>(key: K, value: TelemetryFrame[K]) => {
    onTelemetryChange({ ...telemetry, [key]: value });
  };

  const runInference = async (frameToRun: TelemetryFrame = telemetry) => {
    setLoading(true);
    setError(null);
    try {
      const res = await ingestTelemetry(frameToRun);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference request failed");
    } finally {
      setLoading(false);
    }
  };

  const sevStyle = result ? severityBadge(result.severity) : null;

  return (
    <div className="space-y-6">
      <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-100">
              CDU &amp; GPU Rack Telemetry Scenario Presets
            </h2>
          </div>
          <span className="font-mono text-xs text-slate-400">
            Go Gateway &rarr; C++17 pybind11 &rarr; XGBoost/SHAP &rarr; PyTorch LSTM-AE
          </span>
        </div>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              disabled={loading}
              onClick={() => {
                onTelemetryChange(p.frame);
                void runInference(p.frame);
              }}
              className="group flex min-h-11 items-center gap-2 rounded-md border border-[#334155] bg-[#161d26] px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:border-cyan-500/60 hover:bg-[#1c2530] disabled:opacity-50"
            >
              <span>{p.label}</span>
              <span className="rounded bg-[#0b0f14] px-1.5 py-0.5 font-mono text-[11px] text-cyan-300">
                {p.badge}
              </span>
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 rounded-lg border border-[#232e3c] bg-[#11161d] p-5 lg:col-span-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232e3c] pb-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Sensor Input Controls</h2>
              <p className="font-mono text-xs tabular-nums text-slate-400">
                {telemetry.rack_id} &middot; {telemetry.gpu_model} ({telemetry.rated_power_kw} kW)
              </p>
            </div>
            <div className="flex items-center gap-2">
              <label htmlFor="sim-rack-select" className="text-xs font-medium text-slate-300">
                Rack
              </label>
              <select
                id="sim-rack-select"
                value={telemetry.rack_id}
                onChange={(e) => updateField("rack_id", e.target.value)}
                className="min-h-11 rounded-md border border-[#334155] bg-[#161d26] px-2.5 font-mono text-xs tabular-nums text-slate-100"
              >
                {Array.from({ length: 10 }, (_, i) => `RACK-${String(i + 1).padStart(3, "0")}`).map(
                  (rid) => (
                    <option key={rid} value={rid}>
                      {rid}
                    </option>
                  )
                )}
              </select>
            </div>
          </div>

          <div className="space-y-3">
            <SliderField
              id="sim-gpu-temp"
              label="Max GPU Junction Temp"
              unit="°C"
              min={55}
              max={98}
              step={0.1}
              value={telemetry.gpu_temp_max_c}
              warnAbove={83}
              onChange={(v) => updateField("gpu_temp_max_c", v)}
            />
            <SliderField
              id="sim-supply-temp"
              label="CDU Supply Temp"
              unit="°C"
              min={24}
              max={44}
              step={0.1}
              value={telemetry.supply_temp_c}
              warnAbove={35}
              onChange={(v) => {
                const ret = Math.max(telemetry.return_temp_c, Number((v + 1.5).toFixed(1)));
                onTelemetryChange({ ...telemetry, supply_temp_c: v, return_temp_c: ret });
              }}
            />
            <SliderField
              id="sim-return-temp"
              label="CDU Return Temp"
              unit="°C"
              min={28}
              max={58}
              step={0.1}
              value={telemetry.return_temp_c}
              warnAbove={46}
              onChange={(v) => updateField("return_temp_c", v)}
            />
            <SliderField
              id="sim-flow-lpm"
              label="Coolant Flow Rate"
              unit="L/min"
              min={25}
              max={220}
              step={0.5}
              value={telemetry.flow_lpm ?? 140}
              onChange={(v) => updateField("flow_lpm", v)}
            />
            <SliderField
              id="sim-inlet-kpa"
              label="Manifold Inlet Pressure"
              unit="kPa"
              min={140}
              max={290}
              step={0.5}
              value={telemetry.inlet_pressure_kpa ?? 250}
              onChange={(v) => updateField("inlet_pressure_kpa", v)}
            />
            <SliderField
              id="sim-pump-vib"
              label="Pump RMS Vibration"
              unit="mm/s"
              min={1.0}
              max={6.5}
              step={0.05}
              value={telemetry.pump_vibration_mm_s ?? 1.6}
              warnAbove={3.5}
              onChange={(v) => updateField("pump_vibration_mm_s", v)}
            />
            <SliderField
              id="sim-gpu-kw"
              label="Rack GPU Electrical Load"
              unit="kW"
              min={15}
              max={135}
              step={0.5}
              value={telemetry.gpu_power_kw}
              onChange={(v) => updateField("gpu_power_kw", v)}
            />

            <div className="flex items-center justify-between gap-3 border-t border-[#232e3c] pt-3">
              <div>
                <span id="leak-sensor-label" className="text-xs font-medium text-slate-200">
                  Physical Drip-Tray Leak Sensor
                </span>
                <p className="text-xs text-slate-400">Triggers C++ RULE_LEAK_SENSOR bitflag</p>
              </div>
              <button
                type="button"
                aria-labelledby="leak-sensor-label"
                aria-pressed={telemetry.leak_sensor}
                onClick={() => updateField("leak_sensor", !telemetry.leak_sensor)}
                className={`min-h-11 rounded-md px-3.5 font-mono text-xs font-semibold tabular-nums transition-colors ${
                  telemetry.leak_sensor
                    ? "border border-rose-500/60 bg-[#2c0b0e] text-rose-200"
                    : "border border-[#334155] bg-[#161d26] text-slate-200 hover:border-slate-500"
                }`}
              >
                {telemetry.leak_sensor ? "TRIPPED (TRUE)" : "DRY (FALSE)"}
              </button>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="rounded-md border border-rose-500/50 bg-[#2c0b0e] p-3 text-xs text-rose-200"
            >
              {error}
            </div>
          )}

          <div className="flex flex-wrap gap-2.5 pt-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => void runInference()}
              className="flex min-h-11 flex-1 items-center justify-center gap-2 rounded-md bg-cyan-500 px-4 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" aria-hidden="true" />
              <span>{loading ? "Scoring Telemetry..." : "Run Thermal Inference"}</span>
            </button>
            <button
              type="button"
              onClick={onSendToCopilot}
              className="flex min-h-11 items-center gap-2 rounded-md border border-[#334155] bg-[#161d26] px-3.5 text-xs font-medium text-cyan-300 transition-colors hover:border-cyan-500/60 hover:bg-[#1c2530]"
            >
              <BookOpenCheck className="h-4 w-4" aria-hidden="true" />
              <span>Open in SOP RAG</span>
            </button>
          </div>
        </div>

        <div className="space-y-4 lg:col-span-7">
          {!result ? (
            <div className="flex h-full min-h-[380px] flex-col items-center justify-center rounded-lg border border-[#232e3c] bg-[#11161d] p-8 text-center">
              <Gauge className="mb-3 h-9 w-9 text-cyan-400" aria-hidden="true" />
              <h2 className="text-sm font-semibold text-slate-100">
                {loading
                  ? "Scoring CDU Telemetry Frame..."
                  : "Awaiting CDU Telemetry Ingestion"}
              </h2>
              <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                Select a preset scenario above or press{" "}
                <strong className="text-slate-200">Run Thermal Inference</strong> to evaluate C++17
                thermodynamic balances, XGBoost 15-minute throttle probability with TreeSHAP, and
                PyTorch LSTM Autoencoder reconstruction error.
              </p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 divide-y divide-[#232e3c] overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
                <div className={`border-l-[3px] p-4 ${sevStyle?.rail ?? "border-l-emerald-400"}`}>
                  <div className="text-xs font-medium text-slate-400">Unified Severity</div>
                  <div className="mt-2 flex items-center justify-between gap-2">
                    <span
                      className={`rounded border px-2.5 py-1 font-mono text-xs font-bold tabular-nums ${
                        sevStyle?.pill ?? ""
                      }`}
                    >
                      {result.severity}
                    </span>
                    <span className="font-mono text-xs tabular-nums text-slate-300">
                      {result.latency_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <p className="mt-2 font-mono text-xs tabular-nums text-slate-400">
                    ID: {result.incident_id}
                  </p>
                </div>

                <div className="p-4">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-400">
                    <span>XGBoost 15m Throttle Risk</span>
                    <Flame className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                  </div>
                  <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-slate-100">
                    {(result.xgb_throttle_prob_15m * 100).toFixed(1)}%
                  </div>
                  <p className="mt-1 font-mono text-xs tabular-nums text-slate-400">
                    Threshold {(result.xgb_threshold * 100).toFixed(1)}%{" "}
                    {result.throttle_alert ? (
                      <span className="font-semibold text-rose-300">(ALERT)</span>
                    ) : (
                      <span className="font-semibold text-emerald-300">(OK)</span>
                    )}
                  </p>
                </div>

                <div className="p-4">
                  <div className="flex items-center justify-between text-xs font-medium text-slate-400">
                    <span>PyTorch LSTM-AE MSE</span>
                    <Cpu className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                  </div>
                  <div className="mt-1.5 font-mono text-2xl font-bold tabular-nums text-slate-100">
                    {result.lstm_recon_error.toFixed(4)}
                  </div>
                  <p className="mt-1 font-mono text-xs tabular-nums text-slate-400">
                    99.5% Cutoff {result.lstm_threshold.toFixed(4)}{" "}
                    {result.anomaly_alert ? (
                      <span className="font-semibold text-rose-300">(ANOMALY)</span>
                    ) : (
                      <span className="font-semibold text-emerald-300">(NORMAL)</span>
                    )}
                  </p>
                </div>
              </div>

              <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
                <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3">
                  <h3 className="text-xs font-semibold text-slate-100">
                    C++17 sirkulyr_core Thermodynamics &amp; Hard-Rule Pre-Filter
                  </h3>
                  <span className="font-mono text-xs tabular-nums text-slate-400">
                    Bitmask: 0x{result.cpp_hard_rule_mask.toString(16).padStart(2, "0")}
                  </span>
                </div>

                <dl className="grid grid-cols-1 divide-y divide-[#232e3c] border-y border-[#232e3c] bg-[#161d26]/50 sm:grid-cols-3 sm:divide-x sm:divide-y-0">
                  <div className="px-4 py-3">
                    <dt className="text-xs text-slate-400">Coolant Heat Load (Q)</dt>
                    <dd className="mt-1 font-mono text-base font-semibold tabular-nums text-slate-100">
                      {result.cpp_heat_load_kw !== null
                        ? `${result.cpp_heat_load_kw.toFixed(2)} kW`
                        : "NaN"}
                    </dd>
                  </div>
                  <div className="px-4 py-3">
                    <dt className="text-xs text-slate-400">Thermal Resistance (R_th)</dt>
                    <dd className="mt-1 font-mono text-base font-semibold tabular-nums text-slate-100">
                      {result.cpp_thermal_resistance !== null
                        ? `${result.cpp_thermal_resistance.toFixed(4)} K/kW`
                        : "N/A"}
                    </dd>
                  </div>
                  <div className="px-4 py-3">
                    <dt className="text-xs text-slate-400">Async Alert Dispatch</dt>
                    <dd className="mt-1.5 flex items-center gap-1.5 font-mono text-xs font-semibold">
                      {result.requires_alert_dispatch ? (
                        <>
                          <AlertTriangle className="h-4 w-4 text-amber-400" aria-hidden="true" />
                          <span className="text-amber-300">ENQUEUED TO NOC</span>
                        </>
                      ) : (
                        <>
                          <CheckCircle className="h-4 w-4 text-emerald-400" aria-hidden="true" />
                          <span className="text-emerald-300">NO ALERT NEEDED</span>
                        </>
                      )}
                    </dd>
                  </div>
                </dl>

                <div className="flex flex-wrap items-center gap-2 px-4 py-3">
                  <span className="text-xs text-slate-400">Active Hard Rules:</span>
                  {result.cpp_hard_rule_flags.length === 0 ? (
                    <span className="rounded border border-emerald-500/40 bg-[#06281e] px-2 py-0.5 font-mono text-xs text-emerald-300">
                      0 VIOLATIONS
                    </span>
                  ) : (
                    result.cpp_hard_rule_flags.map((flag) => (
                      <span
                        key={flag}
                        className="rounded border border-rose-500/50 bg-[#2c0b0e] px-2 py-0.5 font-mono text-xs font-semibold text-rose-200"
                      >
                        {flag}
                      </span>
                    ))
                  )}
                  {result.cusum_alert && (
                    <span className="rounded border border-amber-500/50 bg-[#2a1c05] px-2 py-0.5 font-mono text-xs text-amber-200">
                      CUSUM: {result.cusum_alert}
                    </span>
                  )}
                </div>
              </div>

              <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold text-slate-100">
                    Top-3 TreeSHAP Feature Attributions
                  </h3>
                  <span className="text-xs text-slate-400">
                    Red increases throttle risk &middot; Cyan lowers risk
                  </span>
                </div>
                {result.top_shap_drivers.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-400">
                    No TreeSHAP attributions returned for this frame.
                  </p>
                ) : (
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={result.top_shap_drivers}
                        layout="vertical"
                        margin={{
                          top: 8,
                          right: 16,
                          left: compactViewport ? 4 : 16,
                          bottom: 22,
                        }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#232e3c" />
                        <XAxis
                          type="number"
                          tick={{ fill: "#94a3b8", fontSize: 11 }}
                          stroke="#334155"
                          label={{
                            value: "SHAP log-odds contribution",
                            position: "insideBottom",
                            offset: -12,
                            fill: "#94a3b8",
                            fontSize: 11,
                          }}
                        />
                        <YAxis
                          dataKey="feature"
                          type="category"
                          width={compactViewport ? 108 : 148}
                          tick={{ fill: "#e2e8f0", fontSize: 11, fontFamily: "monospace" }}
                          stroke="#334155"
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#161d26",
                            borderColor: "#334155",
                            fontSize: "12px",
                            color: "#f1f5f9",
                          }}
                        />
                        <ReferenceLine x={0} stroke="#94a3b8" />
                        <Bar dataKey="shap_value" name="SHAP log-odds" radius={[3, 3, 3, 3]}>
                          {result.top_shap_drivers.map((entry) => (
                            <Cell
                              key={entry.feature}
                              fill={entry.shap_value >= 0 ? "#f87171" : "#22d3ee"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};

interface SliderFieldProps {
  id: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  value: number;
  warnAbove?: number;
  onChange: (val: number) => void;
}

const SliderField: React.FC<SliderFieldProps> = ({
  id,
  label,
  unit,
  min,
  max,
  step,
  value,
  warnAbove,
  onChange,
}) => {
  const isHot = warnAbove !== undefined && value >= warnAbove;
  return (
    <div>
      <div className="flex items-center justify-between text-xs">
        <label htmlFor={id} className="font-medium text-slate-300">
          {label}
        </label>
        <span
          className={`font-mono font-semibold tabular-nums ${
            isHot ? "text-rose-300" : "text-cyan-300"
          }`}
        >
          {value.toFixed(step < 1 ? 2 : 0)} {unit}
        </span>
      </div>
      <div className="flex min-h-9 items-center">
        <input
          id={id}
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="h-2 w-full rounded-md bg-[#232e3c]"
        />
      </div>
    </div>
  );
};
