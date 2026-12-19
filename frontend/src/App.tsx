import React, { useState } from "react";
import { Activity, BookOpenCheck, Gauge, TrendingUp } from "lucide-react";
import { DriftDashboard } from "./components/DriftDashboard";
import { GatewayMonitor } from "./components/GatewayMonitor";
import { HeaderBar } from "./components/HeaderBar";
import { RagCopilotPanel } from "./components/RagCopilotPanel";
import { TelemetrySimulator } from "./components/TelemetrySimulator";
import type { TelemetryFrame } from "./types/api";

type TabId = "simulator" | "copilot" | "gateway" | "drift";

const INITIAL_TELEMETRY: TelemetryFrame = {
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
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("simulator");
  const [telemetry, setTelemetry] = useState<TelemetryFrame>(INITIAL_TELEMETRY);
  const [apiKeyVersion, setApiKeyVersion] = useState(0);

  const tabs: { id: TabId; label: string; sub: string; icon: React.ReactNode }[] = [
    {
      id: "simulator",
      label: "1. Telemetry & Hybrid ML",
      sub: "C++17 + XGBoost SHAP + LSTM-AE",
      icon: <Gauge className="h-4 w-4 shrink-0" aria-hidden="true" />,
    },
    {
      id: "copilot",
      label: "2. SOP RAG & Agentic SRE",
      sub: "LangGraph Tools + HITL + Citations",
      icon: <BookOpenCheck className="h-4 w-4 shrink-0" aria-hidden="true" />,
    },
    {
      id: "gateway",
      label: "3. Go Gateway & Alerts",
      sub: "Worker Pool + Token Bucket + NOC",
      icon: <Activity className="h-4 w-4 shrink-0" aria-hidden="true" />,
    },
    {
      id: "drift",
      label: "4. Statistical Guardrails",
      sub: "KS-Test + PSI + CUSUM Fouling",
      icon: <TrendingUp className="h-4 w-4 shrink-0" aria-hidden="true" />,
    },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-[#0b0f14] text-slate-100">
      <HeaderBar
        apiKeyVersion={apiKeyVersion}
        onApiKeyChanged={() => setApiKeyVersion((v) => v + 1)}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        <div
          role="tablist"
          aria-label="Operations console workspaces"
          className="mb-6 grid grid-cols-1 divide-y divide-[#232e3c] overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
        >
          {tabs.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                id={`tab-${tab.id}`}
                role="tab"
                type="button"
                aria-selected={active}
                aria-controls={`panel-${tab.id}`}
                onClick={() => setActiveTab(tab.id)}
                className={`flex min-h-12 items-center gap-3 border-l-[3px] px-4 py-3 text-left transition-colors ${
                  active
                    ? "border-l-cyan-400 bg-[#161d26] text-slate-100"
                    : "border-l-transparent bg-[#11161d] text-slate-300 hover:bg-[#161d26]/70 hover:text-slate-100"
                }`}
              >
                <span className={active ? "text-cyan-400" : "text-slate-400"}>{tab.icon}</span>
                <span className="min-w-0">
                  <span
                    className={`block text-xs font-semibold ${
                      active ? "text-slate-100" : "text-slate-200"
                    }`}
                  >
                    {tab.label}
                  </span>
                  <span className="mt-0.5 block truncate text-[11px] text-slate-400">
                    {tab.sub}
                  </span>
                </span>
              </button>
            );
          })}
        </div>

        <section
          id={`panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`tab-${activeTab}`}
        >
          {activeTab === "simulator" && (
            <TelemetrySimulator
              telemetry={telemetry}
              onTelemetryChange={setTelemetry}
              onSendToCopilot={() => setActiveTab("copilot")}
            />
          )}
          {activeTab === "copilot" && (
            <RagCopilotPanel telemetry={telemetry} apiKeyVersion={apiKeyVersion} />
          )}
          {activeTab === "gateway" && <GatewayMonitor apiKeyVersion={apiKeyVersion} />}
          {activeTab === "drift" && <DriftDashboard apiKeyVersion={apiKeyVersion} />}
        </section>
      </main>

      <footer className="border-t border-[#232e3c] bg-[#11161d]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-slate-400 sm:px-6">
          <span>Sirkulyr Facility Telemetry Console v1.0</span>
          <span className="font-mono tabular-nums">
            C++17 pybind11 &middot; XGBoost/SHAP &middot; PyTorch LSTM-AE &middot; pgvector RAG &middot; Go 1.23 Gateway
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
