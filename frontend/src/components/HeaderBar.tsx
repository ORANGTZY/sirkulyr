import React, { useEffect, useState } from "react";
import { CheckCircle2, Cpu, KeyRound, RefreshCw, ShieldAlert } from "lucide-react";
import { fetchGatewayHealth, getStoredApiKey, setStoredApiKey } from "../api/client";
import type { GatewayHealthResponse } from "../types/api";

interface HeaderBarProps {
  apiKeyVersion: number;
  onApiKeyChanged: () => void;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({ apiKeyVersion, onApiKeyChanged }) => {
  const [health, setHealth] = useState<GatewayHealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [draftKey, setDraftKey] = useState("");
  const hasKey = Boolean(getStoredApiKey());

  const loadHealth = async () => {
    setRefreshing(true);
    try {
      const h = await fetchGatewayHealth();
      setHealth(h);
      setHealthErr(null);
    } catch (err) {
      setHealth(null);
      setHealthErr(err instanceof Error ? err.message : "Gateway unreachable");
    } finally {
      setRefreshing(false);
    }
  };

  useEffect(() => {
    void loadHealth();
    const timer = window.setInterval(() => void loadHealth(), 15000);
    return () => window.clearInterval(timer);
  }, [apiKeyVersion]);

  useEffect(() => {
    if (!modalOpen) return undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setModalOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [modalOpen]);

  const openModal = () => {
    setDraftKey(getStoredApiKey());
    setModalOpen(true);
  };

  const saveKey = (e: React.FormEvent) => {
    e.preventDefault();
    setStoredApiKey(draftKey);
    setModalOpen(false);
    onApiKeyChanged();
  };

  const healthy = health?.status === "healthy" && health.backend_reachable;

  return (
    <>
      <header className="sticky top-0 z-30 border-b border-[#232e3c] bg-[#11161d]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-md border border-[#334155] bg-[#161d26] text-cyan-400">
              <Cpu className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-100">
                Sirkulyr
              </h1>
              <p className="text-xs text-slate-400">
                GPU Rack Liquid-Cooling Telemetry, C++17/ML Inference &amp; SOP RAG Console
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div
              className={`flex min-h-11 items-center gap-2 rounded-md border px-3 font-mono text-xs tabular-nums ${
                healthy
                  ? "border-emerald-500/40 bg-[#06281e] text-emerald-300"
                  : "border-rose-500/40 bg-[#2c0b0e] text-rose-300"
              }`}
              title={healthErr ?? "Go Gateway and FastAPI inference status"}
            >
              {healthy ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" aria-hidden="true" />
              ) : (
                <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-rose-400" aria-hidden="true" />
              )}
              <span>{healthy ? "STACK HEALTHY" : "DEGRADED / OFFLINE"}</span>
              {health && (
                <span className="text-slate-300">| {health.workers} Go Workers</span>
              )}
            </div>

            <button
              type="button"
              onClick={() => void loadHealth()}
              disabled={refreshing}
              className="flex min-h-11 min-w-11 items-center justify-center rounded-md border border-[#334155] bg-[#161d26] px-2.5 text-slate-300 transition-colors hover:border-slate-500 hover:text-slate-100 disabled:opacity-50"
              aria-label="Refresh stack health"
              title="Refresh stack health"
            >
              <RefreshCw
                className={`h-4 w-4 ${refreshing ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
            </button>

            <button
              type="button"
              onClick={openModal}
              className={`flex min-h-11 items-center gap-2 rounded-md border px-3.5 font-mono text-xs font-medium transition-colors ${
                hasKey
                  ? "border-[#334155] bg-[#161d26] text-slate-200 hover:border-cyan-500/60"
                  : "border-amber-500/50 bg-[#2a1c05] text-amber-200 hover:border-amber-400"
              }`}
            >
              <KeyRound className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{hasKey ? "X-API-Key: Configured" : "Set X-API-Key"}</span>
            </button>
          </div>
        </div>
      </header>

      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#0b0f14]/85 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setModalOpen(false);
          }}
        >
          <div
            role="dialog"
            aria-modal="true"
            aria-labelledby="gateway-api-key-dialog-title"
            className="w-full max-w-md rounded-lg border border-[#334155] bg-[#161d26] p-6 shadow-xl"
          >
            <form onSubmit={saveKey}>
              <div className="mb-2 flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                <h2
                  id="gateway-api-key-dialog-title"
                  className="text-sm font-semibold text-slate-100"
                >
                  Gateway X-API-Key Authentication
                </h2>
              </div>
              <p className="mb-4 text-xs leading-relaxed text-slate-300">
                Stored only in browser <code className="font-mono text-cyan-300">sessionStorage</code>{" "}
                (cleared when the tab closes; never embedded in static assets). Paste{" "}
                <code className="font-mono text-slate-100">GATEWAY_API_KEY</code> from your local{" "}
                <code className="font-mono text-slate-100">.env</code>.
              </p>

              <label
                htmlFor="gateway-api-key-input"
                className="mb-1.5 block text-xs font-medium text-slate-200"
              >
                Gateway API Key
              </label>
              <input
                id="gateway-api-key-input"
                type="password"
                value={draftKey}
                onChange={(e) => setDraftKey(e.target.value)}
                placeholder="Enter GATEWAY_API_KEY"
                autoFocus
                className="mb-4 min-h-11 w-full rounded-md border border-[#334155] bg-[#0b0f14] px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-400 focus:border-cyan-400"
              />

              <div className="flex flex-wrap justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setModalOpen(false)}
                  className="min-h-11 rounded-md border border-[#334155] bg-[#11161d] px-3.5 text-xs font-medium text-slate-200 hover:bg-[#1c2530]"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setDraftKey("");
                    setStoredApiKey("");
                    setModalOpen(false);
                    onApiKeyChanged();
                  }}
                  className="min-h-11 rounded-md border border-rose-500/40 bg-[#2c0b0e] px-3.5 text-xs font-medium text-rose-200 hover:border-rose-400"
                >
                  Clear
                </button>
                <button
                  type="submit"
                  className="min-h-11 rounded-md bg-cyan-500 px-4 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  Save to Session
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </>
  );
};
