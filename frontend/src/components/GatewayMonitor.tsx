import React, { useCallback, useEffect, useState } from "react";
import { Activity, Bell, Network, RefreshCw, Server, Shield } from "lucide-react";
import {
  fetchAlerts,
  fetchGatewayStats,
  fetchRacks,
  ingestTelemetry,
} from "../api/client";
import type {
  AlertEventResponse,
  GatewayStatsResponse,
  RackStatusSummary,
} from "../types/api";

interface GatewayMonitorProps {
  apiKeyVersion: number;
}

export const GatewayMonitor: React.FC<GatewayMonitorProps> = ({ apiKeyVersion }) => {
  const [stats, setStats] = useState<GatewayStatsResponse | null>(null);
  const [alerts, setAlerts] = useState<AlertEventResponse[]>([]);
  const [racks, setRacks] = useState<RackStatusSummary[]>([]);
  const [initialLoading, setInitialLoading] = useState(true);
  const [autoRefresh, setAutoRefresh] = useState(() =>
    typeof window !== "undefined"
      ? !window.matchMedia("(prefers-reduced-motion: reduce)").matches
      : true
  );
  const [burstRunning, setBurstRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [s, a, r] = await Promise.all([
        fetchGatewayStats(),
        fetchAlerts(20),
        fetchRacks(),
      ]);
      setStats(s);
      setAlerts(a);
      setRacks(r);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch gateway telemetry");
    } finally {
      setInitialLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
    if (!autoRefresh) return undefined;
    const t = window.setInterval(() => void loadAll(), 4000);
    return () => window.clearInterval(t);
  }, [loadAll, autoRefresh, apiKeyVersion]);

  const sendConcurrentBurst = async () => {
    setBurstRunning(true);
    setError(null);
    try {
      const jobs = Array.from({ length: 12 }, (_, idx) =>
        ingestTelemetry({
          rack_id: `RACK-${String((idx % 10) + 1).padStart(3, "0")}`,
          gpu_model: "NVIDIA GB200 NVL72",
          rated_power_kw: 120,
          supply_temp_c: 32.1,
          return_temp_c: 41.8,
          flow_lpm: 145,
          pump_rpm: 3100,
          pump_power_w: 2150,
          pump_vibration_mm_s: idx % 4 === 0 ? 4.4 : 1.65,
          inlet_pressure_kpa: 248.5,
          outlet_pressure_kpa: 139.0,
          gpu_temp_max_c: idx % 4 === 0 ? 86.2 : 73.5,
          gpu_power_kw: 112.0,
          ambient_temp_c: 24.8,
          leak_sensor: false,
        }).catch(() => null)
      );
      await Promise.all(jobs);
      await loadAll();
    } finally {
      setBurstRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
        <div className="flex items-center gap-2">
          <Network className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          <h2 className="text-sm font-semibold text-slate-100">
            Go High-Concurrency Gateway, Token Bucket &amp; Async Alert Monitor
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label
            htmlFor="gw-autopoll-toggle"
            className="flex min-h-11 items-center gap-2 rounded-md border border-[#334155] bg-[#161d26] px-3 text-xs font-medium text-slate-200"
          >
            <input
              id="gw-autopoll-toggle"
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
              className="h-4 w-4 rounded border-slate-500"
            />
            <span>Auto-Poll (4s)</span>
          </label>
          <button
            type="button"
            disabled={burstRunning}
            onClick={() => void sendConcurrentBurst()}
            className="flex min-h-11 items-center gap-1.5 rounded-md bg-cyan-500 px-3.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:opacity-50"
          >
            <Activity className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{burstRunning ? "Sending 12x Burst..." : "Send 12x Concurrent Burst"}</span>
          </button>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="flex min-h-11 items-center gap-1.5 rounded-md border border-[#334155] bg-[#161d26] px-3 text-xs font-medium text-slate-200 transition-colors hover:border-slate-500"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Refresh</span>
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

      {initialLoading && !stats && !error && (
        <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-8 text-center text-xs text-slate-300">
          Loading Go Gateway worker pool counters and data hall rack telemetry...
        </div>
      )}

      {stats && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
            <div className="flex items-center justify-between border-b border-[#232e3c] px-4 py-3">
              <h3 className="text-xs font-semibold text-slate-100">Goroutine Worker Pool</h3>
              <Server className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            </div>
            <dl className="grid grid-cols-2 divide-x divide-y divide-[#232e3c] font-mono tabular-nums">
              <MetricCell label="Processed" value={stats.worker_pool.processed} />
              <MetricCell label="In-Flight" value={stats.worker_pool.in_flight} />
              <MetricCell
                label="Upstream Errs"
                value={stats.worker_pool.upstream_errors}
                warn={stats.worker_pool.upstream_errors > 0}
              />
              <MetricCell
                label="Queue Rejected"
                value={stats.worker_pool.queue_rejected}
                warn={stats.worker_pool.queue_rejected > 0}
              />
            </dl>
          </div>

          <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
            <div className="flex items-center justify-between border-b border-[#232e3c] px-4 py-3">
              <h3 className="text-xs font-semibold text-slate-100">Token Bucket Rate Limiter</h3>
              <Shield className="h-4 w-4 text-emerald-400" aria-hidden="true" />
            </div>
            <dl className="grid grid-cols-2 divide-x divide-y divide-[#232e3c] font-mono tabular-nums">
              <MetricCell label="Target RPS" value={`${stats.rate_limiter.rps}/s`} />
              <MetricCell label="Burst Cap" value={stats.rate_limiter.burst} />
              <MetricCell label="200 Allowed" value={stats.rate_limiter.allowed} />
              <MetricCell
                label="429 Throttled"
                value={stats.rate_limiter.rejected}
                warn={stats.rate_limiter.rejected > 0}
              />
            </dl>
          </div>

          <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
            <div className="flex items-center justify-between border-b border-[#232e3c] px-4 py-3">
              <h3 className="text-xs font-semibold text-slate-100">Async Alert Dispatcher</h3>
              <Bell className="h-4 w-4 text-amber-400" aria-hidden="true" />
            </div>
            <dl className="grid grid-cols-3 divide-x divide-[#232e3c] font-mono tabular-nums">
              <MetricCell label="Enqueued" value={stats.alert_dispatcher.enqueued} />
              <MetricCell label="Dispatched" value={stats.alert_dispatcher.dispatched} />
              <MetricCell
                label="Dropped"
                value={stats.alert_dispatcher.dropped}
                warn={stats.alert_dispatcher.dropped > 0}
              />
            </dl>
          </div>
        </div>
      )}

      <div className="rounded-lg border border-[#232e3c] bg-[#11161d] p-4">
        <h3 className="mb-3 text-xs font-semibold text-slate-100">
          Data Hall Fleet Snapshot ({racks.length} Liquid-Cooled GPU Racks)
        </h3>
        {racks.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-400">
            {initialLoading
              ? "Fetching rack telemetry snapshot..."
              : "No GPU rack records available. Configure X-API-Key or verify PostgreSQL connection."}
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5">
            {racks.map((rk) => {
              const hot =
                (rk.gpu_temp_max_c ?? 0) >= 83 || Boolean(rk.leak_sensor) || Boolean(rk.throttle_event);
              return (
                <div
                  key={rk.rack_id}
                  className={`rounded-md border border-l-[3px] p-3 font-mono text-xs tabular-nums ${
                    hot
                      ? "border-rose-500/40 border-l-rose-500 bg-[#2c0b0e]/60"
                      : "border-[#232e3c] border-l-emerald-400 bg-[#161d26]/60"
                  }`}
                >
                  <div className="flex items-center justify-between font-bold text-slate-100">
                    <span>{rk.rack_id}</span>
                    <span className="text-[11px] font-normal text-slate-400">{rk.site}</span>
                  </div>
                  <div className="mt-1 truncate text-[11px] text-cyan-300">{rk.gpu_model}</div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-300">
                    <span>T_gpu: {rk.gpu_temp_max_c?.toFixed(1) ?? "--"}°C</span>
                    <span>{rk.rated_power_kw} kW</span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="overflow-hidden rounded-lg border border-[#232e3c] bg-[#11161d]">
        <div className="border-b border-[#232e3c] px-4 py-3">
          <h3 className="text-xs font-semibold text-slate-100">
            Asynchronous Alert Event Log (PostgreSQL alert_events)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs tabular-nums">
            <thead className="border-b border-[#232e3c] bg-[#161d26] text-[11px] text-slate-300">
              <tr>
                <th scope="col" className="px-4 py-2.5">
                  ID
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Rack
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Severity
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Type
                </th>
                <th scope="col" className="px-3 py-2.5">
                  Summary
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Channel
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#232e3c]">
              {alerts.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center font-sans text-xs text-slate-300">
                    No asynchronous alerts recorded yet. Run an anomalous preset or trigger a 12x
                    concurrent burst.
                  </td>
                </tr>
              ) : (
                alerts.map((al) => (
                  <tr key={al.alert_id} className="hover:bg-[#161d26]/70">
                    <td className="px-4 py-2.5 text-slate-400">#{al.alert_id}</td>
                    <td className="px-3 py-2.5 font-semibold text-cyan-300">{al.rack_id}</td>
                    <td className="px-3 py-2.5">
                      <span className="rounded border border-rose-500/40 bg-[#2c0b0e] px-1.5 py-0.5 text-[11px] font-bold text-rose-200">
                        {al.severity}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 text-slate-200">{al.alert_type}</td>
                    <td className="max-w-md truncate px-3 py-2.5 text-slate-300">{al.summary}</td>
                    <td className="px-4 py-2.5 text-[11px] text-slate-400">{al.dispatched_via}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

const MetricCell: React.FC<{ label: string; value: number | string; warn?: boolean }> = ({
  label,
  value,
  warn,
}) => (
  <div className="p-3">
    <dt className="font-sans text-[11px] font-medium text-slate-400">{label}</dt>
    <dd className={`mt-1 text-base font-bold ${warn ? "text-amber-300" : "text-slate-100"}`}>
      {value}
    </dd>
  </div>
);
