import React, { useCallback, useEffect, useState } from "react";
import { Activity, AlertOctagon, CheckCircle2, RefreshCw, TrendingUp } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { checkDrift } from "../api/client";
import type { DriftCheckResponse } from "../types/api";

interface DriftDashboardProps {
  apiKeyVersion: number;
}

export const DriftDashboard: React.FC<DriftDashboardProps> = ({ apiKeyVersion }) => {
  const [rackId, setRackId] = useState<string>("RACK-004");
  const [recentMinutes, setRecentMinutes] = useState<number>(720);
  const [simulateDrift, setSimulateDrift] = useState<boolean>(false);
  const [report, setReport] = useState<DriftCheckResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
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

  const runDriftAudit = useCallback(
    async (simOverride?: boolean) => {
      const sim = simOverride ?? simulateDrift;
      setLoading(true);
      setError(null);
      try {
        const res = await checkDrift(rackId || null, recentMinutes, sim);
        setReport(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to run statistical drift audit");
      } finally {
        setLoading(false);
      }
    },
    [rackId, recentMinutes, simulateDrift]
  );

  useEffect(() => {
    void runDriftAudit();
  }, [runDriftAudit, apiKeyVersion]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
        <div className="flex items-start gap-2.5">
          <TrendingUp className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Statistical Guardrails: KS-Test, PSI &amp; Tabular CUSUM Change-Point Monitor
            </h2>
            <p className="text-xs text-slate-400">
              Bonferroni-adjusted KS with 0.10 effect-size floor, quantile PSI, and 8&sigma; CUSUM
              for HX cold-plate fouling
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-1.5">
            <label htmlFor="drift-rack-filter" className="text-xs font-medium text-slate-300">
              Scope
            </label>
            <select
              id="drift-rack-filter"
              value={rackId}
              onChange={(e) => setRackId(e.target.value)}
              className="min-h-11 rounded-md border border-[#334155] bg-[#161d26] px-2.5 font-mono text-xs tabular-nums text-slate-100"
            >
              <option value="">All Fleet Racks</option>
              {Array.from({ length: 10 }, (_, i) => `RACK-${String(i + 1).padStart(3, "0")}`).map(
                (rid) => (
                  <option key={rid} value={rid}>
                    {rid}
                  </option>
                )
              )}
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <label htmlFor="drift-window-filter" className="text-xs font-medium text-slate-300">
              Window
            </label>
            <select
              id="drift-window-filter"
              value={recentMinutes}
              onChange={(e) => setRecentMinutes(Number(e.target.value))}
              className="min-h-11 rounded-md border border-[#334155] bg-[#161d26] px-2.5 font-mono text-xs tabular-nums text-slate-100"
            >
              <option value={360}>Last 6 Hours (360m)</option>
              <option value={720}>Last 12 Hours (720m)</option>
              <option value={1440}>Last 24 Hours (1440m)</option>
            </select>
          </div>

          <button
            type="button"
            aria-pressed={simulateDrift}
            onClick={() => {
              const next = !simulateDrift;
              setSimulateDrift(next);
              void runDriftAudit(next);
            }}
            className={`flex min-h-11 items-center gap-2 rounded-md border px-3.5 font-mono text-xs font-semibold transition-colors ${
              simulateDrift
                ? "border-rose-500/60 bg-[#2c0b0e] text-rose-200"
                : "border-[#334155] bg-[#161d26] text-slate-200 hover:border-amber-500/60"
            }`}
          >
            <Activity className="h-3.5 w-3.5" aria-hidden="true" />
            <span>
              Simulate HX Fouling Drift: {simulateDrift ? "ON (INJECTED)" : "OFF (LIVE DB)"}
            </span>
          </button>

          <button
            type="button"
            disabled={loading}
            onClick={() => void runDriftAudit()}
            className="flex min-h-11 items-center gap-1.5 rounded-md bg-cyan-500 px-3.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Run Audit</span>
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-md border border-rose-500/50 bg-[#2c0b0e] p-3.5 text-xs text-rose-200"
        >
          {error}
        </div>
      )}

      {loading && !report && !error && (
        <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-8 text-center text-xs text-slate-300">
          Computing two-sample KS statistics, quantile PSI, and 8&sigma; tabular CUSUM series...
        </div>
      )}

      {!loading && !report && !error && (
        <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-8 text-center text-xs text-slate-300">
          No drift report loaded. Configure X-API-Key and press Run Audit.
        </div>
      )}

      {report && (
        <>
          <dl className="grid grid-cols-1 divide-y divide-[#232e3c] overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-5 lg:divide-x">
            <KpiCell
              title="Reference / Current"
              value={`${report.reference_rows.toLocaleString()} / ${report.current_rows.toLocaleString()}`}
              sub="1-min observations"
              alert={false}
            />
            <KpiCell
              title="KS-Test Flagged"
              value={`${report.ks_flagged_count} features`}
              sub="Bonferroni p < 0.01/m & KS >= 0.10"
              alert={report.ks_flagged_count > 0}
            />
            <KpiCell
              title="PSI Significant"
              value={`${report.psi_significant_count} features`}
              sub="PSI > 0.25 shift threshold"
              alert={report.psi_significant_count > 0}
            />
            <KpiCell
              title="CUSUM HX Fouling"
              value={report.cusum_fouling_alarm ? "ALARM (>8σ)" : "IN-CONTROL"}
              sub="Thermal resistance R_th shift"
              alert={report.cusum_fouling_alarm}
            />
            <KpiCell
              title="CUSUM Pump / Leak"
              value={
                report.cusum_pump_alarm || report.cusum_leak_alarm
                  ? "SHIFT DETECTED"
                  : "IN-CONTROL"
              }
              sub={`Pump=${String(report.cusum_pump_alarm)} | Leak=${String(report.cusum_leak_alarm)}`}
              alert={report.cusum_pump_alarm || report.cusum_leak_alarm}
            />
          </dl>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-100">
                  Population Stability Index (PSI): Top Features
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-slate-400">
                  0.10 moderate &middot; 0.25 significant
                </span>
              </div>
              {report.top_features.length === 0 ? (
                <p className="py-12 text-center text-xs text-slate-400">
                  No feature PSI observations returned for the selected window.
                </p>
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={report.top_features.slice(0, 8)}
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
                          value: "Population Stability Index (PSI)",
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
                      <ReferenceLine x={0.1} stroke="#fbbf24" strokeDasharray="4 4" />
                      <ReferenceLine x={0.25} stroke="#f87171" strokeDasharray="4 4" />
                      <Bar dataKey="psi" name="PSI" radius={[3, 3, 3, 3]}>
                        {report.top_features.slice(0, 8).map((f) => (
                          <Cell
                            key={f.feature}
                            fill={
                              f.psi > 0.25 ? "#f87171" : f.psi > 0.1 ? "#fbbf24" : "#34d399"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-slate-100">
                  Tabular CUSUM Control Chart: HX Fouling (R_th)
                </h3>
                <span className="font-mono text-[11px] tabular-nums text-slate-400">
                  k=0.5&sigma;, h=8.0&sigma;
                </span>
              </div>
              {report.cusum_series.length === 0 ? (
                <p className="py-12 text-center text-xs text-slate-400">
                  No CUSUM observation steps returned for the selected window.
                </p>
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={report.cusum_series}
                      margin={{ top: 8, right: 16, left: 8, bottom: 22 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#232e3c" />
                      <XAxis
                        dataKey="step"
                        tick={{ fill: "#94a3b8", fontSize: 11 }}
                        stroke="#334155"
                        label={{
                          value: "Observation window step",
                          position: "insideBottom",
                          offset: -12,
                          fill: "#94a3b8",
                          fontSize: 11,
                        }}
                      />
                      <YAxis
                        tick={{ fill: "#94a3b8", fontSize: 11 }}
                        stroke="#334155"
                        label={{
                          value: "CUSUM (sigma)",
                          angle: -90,
                          position: "insideLeft",
                          fill: "#94a3b8",
                          fontSize: 11,
                        }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#161d26",
                          borderColor: "#334155",
                          fontSize: "12px",
                          color: "#f1f5f9",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px", paddingTop: "8px" }} />
                      <ReferenceLine
                        y={8.0}
                        stroke="#f87171"
                        strokeDasharray="4 4"
                        label={{ value: "h=8σ", fill: "#fca5a5", fontSize: 11 }}
                      />
                      <Line
                        type="monotone"
                        dataKey="s_pos"
                        name="CUSUM S+ (Upward R_th Shift)"
                        stroke="#22d3ee"
                        strokeWidth={2}
                        dot={false}
                      />
                      <Line
                        type="monotone"
                        dataKey="s_neg"
                        name="CUSUM S-"
                        stroke="#94a3b8"
                        strokeWidth={1.5}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>

          <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
            <div className="border-b border-[#232e3c] px-4 py-3">
              <h3 className="text-xs font-semibold text-slate-100">
                Feature-Level KS-Test &amp; PSI Statistical Report
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs tabular-nums">
                <thead className="border-b border-[#232e3c] bg-[#161d26] text-[11px] text-slate-300">
                  <tr>
                    <th scope="col" className="px-4 py-2.5">
                      Feature
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      KS Statistic
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      KS p-value
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      KS Status
                    </th>
                    <th scope="col" className="px-3 py-2.5">
                      PSI
                    </th>
                    <th scope="col" className="px-4 py-2.5">
                      PSI Regime
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#232e3c]">
                  {report.top_features.map((f) => (
                    <tr key={f.feature} className="hover:bg-[#161d26]/70">
                      <td className="px-4 py-2.5 font-semibold text-slate-100">{f.feature}</td>
                      <td className="px-3 py-2.5 text-slate-200">{f.ks_stat.toFixed(4)}</td>
                      <td className="px-3 py-2.5 text-slate-300">{f.p_value.toExponential(2)}</td>
                      <td className="px-3 py-2.5">
                        {f.ks_drift ? (
                          <span className="inline-flex items-center gap-1 text-rose-300">
                            <AlertOctagon className="h-3.5 w-3.5" aria-hidden="true" /> DRIFT
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-emerald-300">
                            <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> STABLE
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 font-semibold text-slate-100">
                        {f.psi.toFixed(4)}
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`rounded border px-2 py-0.5 text-[11px] font-bold uppercase ${
                            f.psi_status === "significant"
                              ? "border-rose-500/40 bg-[#2c0b0e] text-rose-200"
                              : f.psi_status === "moderate"
                              ? "border-amber-500/40 bg-[#2a1c05] text-amber-200"
                              : "border-emerald-500/40 bg-[#06281e] text-emerald-300"
                          }`}
                        >
                          {f.psi_status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

const KpiCell: React.FC<{ title: string; value: string; sub: string; alert: boolean }> = ({
  title,
  value,
  sub,
  alert,
}) => (
  <div
    className={`border-l-[3px] p-4 ${
      alert ? "border-l-rose-500 bg-[#2c0b0e]/40" : "border-l-emerald-400"
    }`}
  >
    <dt className="text-xs font-medium text-slate-400">{title}</dt>
    <dd
      className={`mt-1.5 font-mono text-base font-bold tabular-nums ${
        alert ? "text-rose-200" : "text-emerald-300"
      }`}
    >
      {value}
    </dd>
    <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-400">{sub}</div>
  </div>
);
