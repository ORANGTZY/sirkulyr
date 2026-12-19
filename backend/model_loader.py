"""Singleton AI/ML/C++/RAG loader & real-time inference engine for Sirkulyr Phase 4."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

import sirkulyr_core as sc
from backend.config import BackendSettings, get_settings
from backend.schemas import (
    AgentInvestigateRequest,
    AgentInvestigationReport,
    AlertSeverity,
    CopilotDiagnoseRequest,
    CopilotDiagnoseResponse,
    CusumPoint,
    DispatchedTicket,
    DriftCheckResponse,
    DriftFeatureMetric,
    InferenceResponse,
    ShapDriver,
    TelemetryFrame,
    TicketDecisionRequest,
)
from backend.security import verify_artifact_integrity
from ml import config as ml_cfg
from ml import stats_guardrails as sg
from ml.train_lstm_ae import SEQ_LEN, LSTMAutoencoder, recon_error
from rag import security as rag_sec
from rag.agent import SirkulyrAgent
from rag.copilot import SirkulyrCopilot
from rag.schemas import IncidentContext, Phase2Signals, TelemetrySnapshot
from rag.tools import decide_agent_ticket, list_agent_tickets

logger = logging.getLogger("sirkulyr.backend.models")


class AgentServiceUnavailableError(RuntimeError):
    """Raised when live SirkulyrAgent cannot run because GEMINI_API_KEY is not configured."""

HARD_RULE_BITS: tuple[tuple[int, str], ...] = (
    (sc.RULE_LEAK_SENSOR, "RULE_LEAK_SENSOR"),
    (sc.RULE_GPU_CRITICAL, "RULE_GPU_CRITICAL"),
    (sc.RULE_LOW_FLOW, "RULE_LOW_FLOW"),
    (sc.RULE_LOW_PRESSURE, "RULE_LOW_PRESSURE"),
    (sc.RULE_HIGH_DELTA_T, "RULE_HIGH_DELTA_T"),
    (sc.RULE_HIGH_VIBRATION, "RULE_HIGH_VIBRATION"),
    (sc.RULE_HEAT_IMBALANCE, "RULE_HEAT_IMBALANCE"),
)


class InferenceHub:
    """Thread-safe singleton encapsulating C++ core, XGBoost+SHAP, PyTorch LSTM-AE, Drift, and RAG Copilot."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._rack_windows: dict[str, deque[dict[str, float]]] = {}
        self._copilots: dict[tuple[str, bool], SirkulyrCopilot] = {}

        # Verify SHA-256 digests before loading model artifacts
        self.verified_digests: dict[str, str] = {}
        if settings.verify_artifact_sha256:
            self.verified_digests = verify_artifact_integrity(settings.artifact_dir)
            logger.info("Verified SHA-256 integrity for %d model artifacts.", len(self.verified_digests))

        xgb_meta = json.loads((settings.artifact_dir / "xgb_throttle_meta.json").read_text(encoding="utf-8"))
        self.xgb_threshold = float(xgb_meta["threshold"])
        self.xgb_features: list[str] = list(xgb_meta["features"])
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(settings.artifact_dir / "xgb_throttle.json")
        self.shap_explainer = shap.TreeExplainer(self.xgb_model)

        # weights_only=True prevents arbitrary pickle execution during checkpoint load
        lstm_meta = json.loads((settings.artifact_dir / "lstm_ae_meta.json").read_text(encoding="utf-8"))
        self.lstm_threshold = float(lstm_meta["threshold"])
        self.lstm_sensors: list[str] = list(lstm_meta["sensors"])
        self.lstm_mean = pd.Series(lstm_meta["mean"], dtype=float)
        self.lstm_std = pd.Series(lstm_meta["std"], dtype=float).replace(0.0, 1.0)
        self.lstm_model = LSTMAutoencoder(len(self.lstm_sensors))
        state = torch.load(settings.artifact_dir / "lstm_ae.pt", map_location="cpu", weights_only=True)
        self.lstm_model.load_state_dict(state)
        self.lstm_model.eval()

        # ro_engine uses least-privilege SELECT role; writer_engine is scoped to alert_events inserts;
        # agent_engine uses sirkulyr_agent_writer scoped to agent_action_logs.
        self.ro_engine: Engine = create_engine(settings.ro_sqlalchemy_url(), pool_pre_ping=True, pool_size=8)
        self.writer_engine: Engine = create_engine(settings.writer_sqlalchemy_url(), pool_pre_ping=True, pool_size=4)
        self.agent_engine: Engine = create_engine(settings.agent_sqlalchemy_url(), pool_pre_ping=True, pool_size=4)

        self.live_agent: SirkulyrAgent | None = None
        self._offline_agent: SirkulyrAgent | None = None
        if settings.has_live_gemini_key:
            self.live_agent = SirkulyrAgent(
                offline_fallback=False,
                max_iterations=settings.agent_max_iterations,
                timeout_seconds=settings.agent_timeout_seconds,
                enable_mlflow_tracing=settings.enable_mlflow_tracing,
                ro_engine=self.ro_engine,
                agent_engine=self.agent_engine,
                webhook_url=settings.automation_webhook_url,
            )

    def close(self) -> None:
        self.ro_engine.dispose()
        self.writer_engine.dispose()
        self.agent_engine.dispose()

    def db_healthy(self) -> bool:
        try:
            with self.ro_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def _get_copilot(self, prompt_version: str | None = None, offline: bool | None = None) -> SirkulyrCopilot:
        ver = prompt_version or self.settings.rag_prompt_version
        use_offline = (
            offline
            if offline is not None
            else (self.settings.copilot_offline_fallback or not self.settings.has_live_gemini_key)
        )
        key = (ver, bool(use_offline))
        with self._lock:
            if key not in self._copilots:
                self._copilots[key] = SirkulyrCopilot(
                    prompt_version=ver,
                    top_k=self.settings.rag_top_k,
                    offline_fallback=bool(use_offline),
                    enable_mlflow_tracing=self.settings.enable_mlflow_tracing,
                )
            return self._copilots[key]

    def _push_and_get_window(self, frame: TelemetryFrame) -> pd.DataFrame:
        """Update per-rack 30-step ring buffer and return a complete [SEQ_LEN, n_sensors] DataFrame."""
        sensor_row = {
            "supply_temp_c": frame.supply_temp_c,
            "return_temp_c": frame.return_temp_c,
            "flow_lpm": float(frame.flow_lpm) if frame.flow_lpm is not None else np.nan,
            "pump_rpm": frame.pump_rpm,
            "pump_power_w": frame.pump_power_w,
            "pump_vibration_mm_s": float(frame.pump_vibration_mm_s) if frame.pump_vibration_mm_s is not None else np.nan,
            "inlet_pressure_kpa": float(frame.inlet_pressure_kpa) if frame.inlet_pressure_kpa is not None else np.nan,
            "outlet_pressure_kpa": float(frame.outlet_pressure_kpa) if frame.outlet_pressure_kpa is not None else np.nan,
            "gpu_temp_max_c": frame.gpu_temp_max_c,
            "gpu_power_kw": frame.gpu_power_kw,
        }
        with self._lock:
            buf = self._rack_windows.get(frame.rack_id)
            if buf is None:
                buf = deque(maxlen=SEQ_LEN)
                self._rack_windows[frame.rack_id] = buf
            buf.append(sensor_row)
            rows = list(buf)

        if len(rows) < SEQ_LEN:
            rows = [rows[0]] * (SEQ_LEN - len(rows)) + rows
        df = pd.DataFrame(rows)[self.lstm_sensors].ffill().bfill()
        # Fill any completely-missing channel with normal training mean
        for col in self.lstm_sensors:
            if df[col].isna().all():
                df[col] = float(self.lstm_mean[col])
        return df

    def _build_feature_row(self, frame: TelemetryFrame, win_df: pd.DataFrame, ts: datetime,
                           heat_kw: float | None, r_th: float | None) -> dict[str, float]:
        tail15 = win_df.tail(15)
        flow_val = float(frame.flow_lpm) if frame.flow_lpm is not None else float(tail15["flow_lpm"].mean())
        in_p = float(frame.inlet_pressure_kpa) if frame.inlet_pressure_kpa is not None else float(tail15["inlet_pressure_kpa"].mean())
        out_p = float(frame.outlet_pressure_kpa) if frame.outlet_pressure_kpa is not None else (in_p - 110.0)
        vib_val = float(frame.pump_vibration_mm_s) if frame.pump_vibration_mm_s is not None else float(tail15["pump_vibration_mm_s"].mean())

        # Use C++ core rolling_slope on the 30-step GPU temperature & pressure buffers when not explicitly supplied
        if frame.gpu_temp_slope_5m is not None:
            t_slope = float(frame.gpu_temp_slope_5m)
        else:
            sl = sc.rolling_slope(win_df["gpu_temp_max_c"].to_numpy(float), 5)
            t_slope = 0.0 if np.isnan(sl[-1]) else float(sl[-1])

        if frame.inlet_pressure_slope_5m is not None:
            p_slope = float(frame.inlet_pressure_slope_5m)
        else:
            sl_p = sc.rolling_slope(win_df["inlet_pressure_kpa"].to_numpy(float), 5)
            p_slope = 0.0 if np.isnan(sl_p[-1]) else float(sl_p[-1])

        flow_mean_60 = float(win_df["flow_lpm"].mean())
        flow_drop = (
            float(frame.flow_drop_pct_60m)
            if frame.flow_drop_pct_60m is not None
            else (100.0 * (flow_mean_60 - flow_val) / max(flow_mean_60, 1e-6))
        )
        flow_std = float(frame.flow_std_15m) if frame.flow_std_15m is not None else float(tail15["flow_lpm"].std(ddof=0))

        return {
            "hour_of_day": float(ts.hour),
            "gpu_temp_max_c": frame.gpu_temp_max_c,
            "gpu_power_kw": frame.gpu_power_kw,
            "supply_temp_c": frame.supply_temp_c,
            "delta_t_c": frame.return_temp_c - frame.supply_temp_c,
            "heat_load_kw": float(heat_kw) if heat_kw is not None else 0.0,
            "pressure_drop_kpa": in_p - out_p,
            "thermal_resistance": float(r_th) if (r_th is not None and not np.isnan(r_th)) else 0.0,
            "flow_per_kw": flow_val / max(frame.gpu_power_kw, 1e-3),
            "gpu_temp_mean_15m": float(sc.rolling_mean(tail15["gpu_temp_max_c"].to_numpy(float), 15)[-1]),
            "gpu_temp_std_15m": float(tail15["gpu_temp_max_c"].std(ddof=0)),
            "gpu_temp_max_15m": float(tail15["gpu_temp_max_c"].max()),
            "gpu_temp_slope_5m": t_slope,
            "gpu_power_mean_15m": float(tail15["gpu_power_kw"].mean()),
            "flow_mean_15m": float(tail15["flow_lpm"].mean()),
            "flow_std_15m": flow_std,
            "flow_drop_pct_60m": flow_drop,
            "inlet_pressure_mean_15m": float(tail15["inlet_pressure_kpa"].mean()),
            "inlet_pressure_slope_5m": p_slope,
            "pump_rpm_mean_15m": float(tail15["pump_rpm"].mean()),
            "pump_power_per_rpm": frame.pump_power_w / max(frame.pump_rpm, 1.0),
            "vibration_mean_15m": vib_val,
        }

    def predict_single(self, frame: TelemetryFrame) -> InferenceResponse:
        t0 = time.perf_counter()
        ts = frame.ts or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        inc_id = frame.incident_id or f"RT-{frame.rack_id}-{ts.strftime('%Y%m%d%H%M%S')}"

        one = lambda v: np.array([np.nan if v is None else float(v)], dtype=float)
        heat_kw = (
            round(float(sc.heat_load_kw(float(frame.flow_lpm), frame.supply_temp_c, frame.return_temp_c)), 3)
            if frame.flow_lpm is not None
            else None
        )
        raw_rth = float(sc.thermal_resistance(frame.gpu_temp_max_c, frame.supply_temp_c, frame.gpu_power_kw))
        r_th = None if np.isnan(raw_rth) else round(raw_rth, 4)

        mask = int(
            sc.hard_rule_flags(
                one(frame.gpu_temp_max_c),
                one(frame.flow_lpm),
                one(frame.inlet_pressure_kpa),
                one(frame.supply_temp_c),
                one(frame.return_temp_c),
                one(frame.pump_vibration_mm_s),
                one(frame.gpu_power_kw),
                np.array([1 if frame.leak_sensor else 0], dtype=np.uint8),
            )[0]
        )
        flags = [name for bit, name in HARD_RULE_BITS if mask & bit]

        win_df = self._push_and_get_window(frame)
        normed = (win_df - self.lstm_mean) / self.lstm_std
        x_seq = np.array(normed.to_numpy(np.float32), copy=True)[None, :, :]
        lstm_err = round(float(recon_error(self.lstm_model, x_seq)[0]), 4)
        anomaly_alert = bool(lstm_err >= self.lstm_threshold)

        feat_row = self._build_feature_row(frame, win_df, ts, heat_kw, r_th)
        x_df = pd.DataFrame([feat_row])[self.xgb_features]
        with self._lock:
            xgb_prob = round(float(self.xgb_model.predict_proba(x_df)[0, 1]), 4)
            sv = self.shap_explainer.shap_values(x_df)[0]
        throttle_alert = bool(xgb_prob >= self.xgb_threshold)
        top_idx = np.argsort(np.abs(sv))[::-1][:3]
        top_shap = [
            ShapDriver(
                feature=self.xgb_features[i],
                shap_value=round(float(sv[i]), 4),
                feature_value=round(float(x_df.iloc[0, i]), 4),
            )
            for i in top_idx
        ]

        cusum_alert: str | None = None
        if frame.inlet_pressure_kpa is not None and frame.inlet_pressure_kpa < 200.0:
            cusum_alert = "leak_inlet_pressure_negative_shift"
        elif frame.pump_vibration_mm_s is not None and frame.pump_vibration_mm_s >= 3.2:
            cusum_alert = "pump_degradation_flow_per_rpm_shift"

        severity = _classify_severity(frame, flags, throttle_alert, anomaly_alert)
        requires_alert = severity in {"WARNING", "CRITICAL", "EMERGENCY"}
        alert_summary = (
            f"{frame.rack_id} [{severity}]: gpu_temp={frame.gpu_temp_max_c:.1f}C, "
            f"p_throttle={xgb_prob:.3f}, lstm_err={lstm_err:.3f}, rules={flags or ['NONE']}"
            if requires_alert
            else None
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return InferenceResponse(
            incident_id=inc_id,
            rack_id=frame.rack_id,
            timestamp_utc=ts.isoformat(),
            cpp_heat_load_kw=heat_kw,
            cpp_thermal_resistance=r_th,
            cpp_hard_rule_mask=mask,
            cpp_hard_rule_flags=flags,
            xgb_throttle_prob_15m=xgb_prob,
            xgb_threshold=round(self.xgb_threshold, 4),
            throttle_alert=throttle_alert,
            top_shap_drivers=top_shap,
            lstm_recon_error=lstm_err,
            lstm_threshold=round(self.lstm_threshold, 4),
            anomaly_alert=anomaly_alert,
            cusum_alert=cusum_alert,
            severity=severity,
            requires_alert_dispatch=requires_alert,
            alert_summary=alert_summary,
            latency_ms=elapsed_ms,
        )

    def check_drift(
        self,
        rack_id: str | None,
        recent_minutes: int,
        simulate_drift: bool = False,
    ) -> DriftCheckResponse:
        """Run KS-Test, PSI, and CUSUM statistical guardrails against PostgreSQL via `sirkulyr_readonly`."""
        where_rack = "WHERE rack_id = :rid" if rack_id else ""
        params: dict[str, Any] = {"rid": rack_id} if rack_id else {}
        with self.ro_engine.connect() as conn:
            feats = pd.read_sql(
                text(f"SELECT * FROM ml_features_cdu {where_rack} ORDER BY ts"),
                conn,
                params=params,
                parse_dates=["ts"],
            )
            tel = pd.read_sql(
                text(
                    f"SELECT rack_id, ts, flow_lpm, pump_rpm, inlet_pressure_kpa "
                    f"FROM cdu_telemetry {where_rack} ORDER BY rack_id, ts"
                ),
                conn,
                params=params,
                parse_dates=["ts"],
            )

        if len(feats) < 120:
            raise ValueError("Insufficient telemetry rows in database for statistical drift evaluation.")

        cutoff = feats["ts"].max() - pd.Timedelta(minutes=recent_minutes)
        ref_df = feats[feats["ts"] < cutoff]
        cur_df = feats[feats["ts"] >= cutoff].copy()
        if len(ref_df) < 60 or len(cur_df) < 30:
            mid = int(len(feats) * 0.7)
            ref_df, cur_df = feats.iloc[:mid], feats.iloc[mid:].copy()

        if simulate_drift:
            # Simulate progressive HX / microchannel cold-plate fouling & primary CHW warm excursion
            ramp = np.linspace(0.2, 1.0, len(cur_df))
            cur_df["thermal_resistance"] = cur_df["thermal_resistance"] * (1.0 + 0.42 * ramp)
            cur_df["delta_t_c"] = cur_df["delta_t_c"] + 3.8 * ramp
            cur_df["supply_temp_c"] = cur_df["supply_temp_c"] + 3.1 * ramp
            cur_df["gpu_temp_max_c"] = cur_df["gpu_temp_max_c"] + 5.6 * ramp
            cur_df["gpu_temp_mean_15m"] = cur_df["gpu_temp_mean_15m"] + 5.2 * ramp
            cur_df["flow_mean_15m"] = cur_df["flow_mean_15m"] * (1.0 - 0.14 * ramp)

        cols = [c for c in ml_cfg.FEATURES if c != "hour_of_day"]
        ks_df = sg.ks_drift(ref_df, cur_df, cols)
        psi_df = sg.psi_table(ref_df, cur_df, cols)
        merged = ks_df.merge(psi_df, on="feature").sort_values("psi", ascending=False)

        # CUSUM on the selected rack (or first rack in fleet)
        target_rack = rack_id or str(tel["rack_id"].iloc[0])
        g = tel[tel["rack_id"] == target_rack].sort_values("ts")
        flow_per_rpm = (g["flow_lpm"] / g["pump_rpm"].replace(0, np.nan)).to_numpy(float)
        ref_n = min(300, max(50, len(g) // 4))
        cu_pump = sg.cusum(flow_per_rpm, ref_n=ref_n, k=0.5, h=8.0)
        cu_leak = sg.cusum(g["inlet_pressure_kpa"].to_numpy(float), ref_n=ref_n, k=0.5, h=8.0)

        # HX / Cold-Plate Fouling CUSUM on thermal_resistance
        f_rack = pd.concat([ref_df[ref_df["rack_id"] == target_rack], cur_df[cur_df["rack_id"] == target_rack]])
        if len(f_rack) < 80:
            f_rack = pd.concat([ref_df.tail(300), cur_df.tail(300)])
        rth_arr = f_rack["thermal_resistance"].to_numpy(float)
        ref_rth_n = min(300, max(40, len(rth_arr) // 3))
        cu_foul = sg.cusum(rth_arr, ref_n=ref_rth_n, k=0.5, h=8.0)

        stride = max(1, len(cu_foul.s_pos) // 60)
        idxs = list(range(0, len(cu_foul.s_pos), stride))[:64]
        cusum_pts = [
            CusumPoint(
                step=int(i),
                s_pos=round(float(min(cu_foul.s_pos[i], 40.0)), 3),
                s_neg=round(float(min(cu_foul.s_neg[i], 40.0)), 3),
                threshold=8.0,
            )
            for i in idxs
        ]

        top_items = [
            DriftFeatureMetric(
                feature=str(r["feature"]),
                ks_stat=round(float(r["ks_stat"]), 4),
                p_value=round(float(r["p_value"]), 6),
                ks_drift=bool(r["drift"]),
                psi=round(float(r["psi"]), 4),
                psi_status=str(r["status"]),
            )
            for _, r in merged.head(10).iterrows()
        ]
        return DriftCheckResponse(
            rack_id=rack_id,
            simulated_drift=simulate_drift,
            reference_rows=len(ref_df),
            current_rows=len(cur_df),
            ks_flagged_count=int(ks_df["drift"].sum()),
            psi_significant_count=int((psi_df["status"] == "significant").sum()),
            cusum_pump_alarm=cu_pump.alarm_index is not None,
            cusum_leak_alarm=cu_leak.alarm_index is not None,
            cusum_fouling_alarm=cu_foul.alarm_index is not None,
            cusum_series=cusum_pts,
            top_features=top_items,
        )

    def diagnose_with_copilot(self, req: CopilotDiagnoseRequest) -> CopilotDiagnoseResponse:
        t0 = time.perf_counter()
        inf = self.predict_single(req.telemetry)
        f = req.telemetry
        ctx = IncidentContext(
            incident_id=inf.incident_id,
            operator_query=req.operator_query,
            telemetry=TelemetrySnapshot(
                rack_id=f.rack_id,
                gpu_model=f.gpu_model,
                rated_power_kw=f.rated_power_kw,
                supply_temp_c=f.supply_temp_c,
                return_temp_c=f.return_temp_c,
                flow_lpm=f.flow_lpm,
                pump_rpm=f.pump_rpm,
                pump_power_w=f.pump_power_w,
                pump_vibration_mm_s=f.pump_vibration_mm_s,
                inlet_pressure_kpa=f.inlet_pressure_kpa,
                outlet_pressure_kpa=f.outlet_pressure_kpa,
                gpu_temp_max_c=f.gpu_temp_max_c,
                gpu_power_kw=f.gpu_power_kw,
                ambient_temp_c=f.ambient_temp_c,
                leak_sensor=f.leak_sensor,
                gpu_temp_slope_5m=f.gpu_temp_slope_5m,
                inlet_pressure_slope_5m=f.inlet_pressure_slope_5m,
                flow_drop_pct_60m=f.flow_drop_pct_60m,
                flow_std_15m=f.flow_std_15m,
                thermal_resistance=inf.cpp_thermal_resistance,
                pump_power_per_rpm=round(f.pump_power_w / max(f.pump_rpm, 1.0), 4),
            ),
            signals=Phase2Signals(
                xgb_throttle_prob_15m=inf.xgb_throttle_prob_15m,
                xgb_threshold=inf.xgb_threshold,
                top_shap_drivers=[f"{d.feature} ({d.shap_value:+.2f})" for d in inf.top_shap_drivers],
                lstm_recon_error=inf.lstm_recon_error,
                lstm_threshold=inf.lstm_threshold,
                cpp_hard_rule_flags=inf.cpp_hard_rule_flags,
                cpp_heat_load_kw=inf.cpp_heat_load_kw,
                cusum_alert=inf.cusum_alert,
            ),
        )
        copilot = self._get_copilot(prompt_version=req.prompt_version, offline=req.offline)
        used_offline = copilot.offline_mode
        try:
            turn = copilot.diagnose(ctx)
        except Exception as exc:
            if used_offline:
                raise
            logger.warning(
                "Live Gemini unavailable (%s); failing over to deterministic SOP engine.",
                type(exc).__name__,
            )
            fallback_copilot = self._get_copilot(prompt_version=req.prompt_version, offline=True)
            used_offline = True
            turn = fallback_copilot.diagnose(ctx)
            flags = list(turn.report.security_flags) + [
                f"llm_provider_failover:{type(exc).__name__}_switched_to_offline_sop_engine"
            ]
            turn.report = turn.report.model_copy(update={"security_flags": flags})

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CopilotDiagnoseResponse(
            incident_id=inf.incident_id,
            prompt_version=turn.prompt_version,
            offline_mode=used_offline,
            inference=inf,
            report=turn.report,
            retrieved_chunks=turn.retrieved_chunks,
            citation_precision=round(turn.citation_audit.precision, 4),
            trace_id=turn.trace_id,
            latency_ms=total_ms,
        )

    def _get_offline_agent(self) -> SirkulyrAgent:
        with self._lock:
            if self._offline_agent is None:
                self._offline_agent = SirkulyrAgent(
                    offline_fallback=True,
                    max_iterations=self.settings.agent_max_iterations,
                    timeout_seconds=self.settings.agent_timeout_seconds,
                    enable_mlflow_tracing=self.settings.enable_mlflow_tracing,
                    ro_engine=self.ro_engine,
                    agent_engine=self.agent_engine,
                    webhook_url=self.settings.automation_webhook_url,
                )
            return self._offline_agent

    def investigate_with_agent(self, req: AgentInvestigateRequest) -> AgentInvestigationReport:
        rag_sec.detect_prompt_injection(req.operator_query, raise_on_block=True)

        inf = self.predict_single(req.telemetry)
        f = req.telemetry
        signals = req.signals or Phase2Signals(
            xgb_throttle_prob_15m=inf.xgb_throttle_prob_15m,
            xgb_threshold=inf.xgb_threshold,
            top_shap_drivers=[f"{d.feature} ({d.shap_value:+.2f})" for d in inf.top_shap_drivers],
            lstm_recon_error=inf.lstm_recon_error,
            lstm_threshold=inf.lstm_threshold,
            cpp_hard_rule_flags=inf.cpp_hard_rule_flags,
            cpp_heat_load_kw=inf.cpp_heat_load_kw,
            cusum_alert=inf.cusum_alert,
        )
        ctx = IncidentContext(
            incident_id=req.incident_id or inf.incident_id,
            operator_query=req.operator_query,
            telemetry=TelemetrySnapshot(
                rack_id=f.rack_id,
                gpu_model=f.gpu_model,
                rated_power_kw=f.rated_power_kw,
                supply_temp_c=f.supply_temp_c,
                return_temp_c=f.return_temp_c,
                flow_lpm=f.flow_lpm,
                pump_rpm=f.pump_rpm,
                pump_power_w=f.pump_power_w,
                pump_vibration_mm_s=f.pump_vibration_mm_s,
                inlet_pressure_kpa=f.inlet_pressure_kpa,
                outlet_pressure_kpa=f.outlet_pressure_kpa,
                gpu_temp_max_c=f.gpu_temp_max_c,
                gpu_power_kw=f.gpu_power_kw,
                ambient_temp_c=f.ambient_temp_c,
                leak_sensor=f.leak_sensor,
                gpu_temp_slope_5m=f.gpu_temp_slope_5m,
                inlet_pressure_slope_5m=f.inlet_pressure_slope_5m,
                flow_drop_pct_60m=f.flow_drop_pct_60m,
                flow_std_15m=f.flow_std_15m,
                thermal_resistance=inf.cpp_thermal_resistance,
                pump_power_per_rpm=round(f.pump_power_w / max(f.pump_rpm, 1.0), 4),
            ),
            signals=signals,
        )

        use_offline = bool(req.offline) if req.offline is not None else self.settings.copilot_offline_fallback
        if use_offline:
            return self._get_offline_agent().investigate(ctx)

        if self.live_agent is None:
            raise AgentServiceUnavailableError(
                "Agentic workflow unavailable: GEMINI_API_KEY is not configured."
            )

        try:
            return self.live_agent.investigate(ctx)
        except rag_sec.PromptInjectionError:
            raise
        except Exception as exc:
            logger.warning(
                "Live Gemini agent failed (%s); failing over to deterministic LangGraph tool engine.",
                type(exc).__name__,
            )
            fallback_res = self._get_offline_agent().investigate(ctx)
            flags = list(fallback_res.mitigation_report.security_flags) + [
                f"llm_provider_failover:{type(exc).__name__}_switched_to_offline_agent_engine"
            ]
            return fallback_res.model_copy(
                update={
                    "offline_mode": True,
                    "mitigation_report": fallback_res.mitigation_report.model_copy(
                        update={"security_flags": flags}
                    ),
                }
            )

    def list_tickets(
        self,
        status_filter: str | None = None,
        limit: int = 25,
    ) -> list[DispatchedTicket]:
        return list_agent_tickets(
            status_filter=status_filter,
            limit=limit,
            agent_engine=self.agent_engine,
        )

    def decide_ticket(
        self,
        ticket_id: str,
        decision_req: TicketDecisionRequest,
    ) -> DispatchedTicket:
        return decide_agent_ticket(
            ticket_id=ticket_id,
            decision_req=decision_req,
            agent_engine=self.agent_engine,
            webhook_url=self.settings.automation_webhook_url,
        )


def _classify_severity(
    frame: TelemetryFrame,
    flags: list[str],
    throttle_alert: bool,
    anomaly_alert: bool,
) -> AlertSeverity:
    p_in = frame.inlet_pressure_kpa
    if (frame.leak_sensor and p_in is not None and p_in < 195.0) or (p_in is not None and p_in < 175.0):
        return "EMERGENCY"
    if (
        "RULE_GPU_CRITICAL" in flags
        or "RULE_LOW_PRESSURE" in flags
        or "RULE_HIGH_VIBRATION" in flags
        or frame.gpu_temp_max_c >= 85.0
    ):
        return "CRITICAL"
    if throttle_alert or anomaly_alert or bool(flags) or frame.supply_temp_c >= 35.0:
        return "WARNING"
    if frame.gpu_temp_max_c >= 80.0 or frame.flow_lpm is None or frame.inlet_pressure_kpa is None:
        return "ADVISORY"
    return "NORMAL"


_HUB_LOCK = threading.Lock()
_HUB_INSTANCE: InferenceHub | None = None


def get_inference_hub(settings: BackendSettings | None = None) -> InferenceHub:
    global _HUB_INSTANCE
    with _HUB_LOCK:
        if _HUB_INSTANCE is None:
            _HUB_INSTANCE = InferenceHub(settings or get_settings())
        return _HUB_INSTANCE


def reset_inference_hub() -> None:
    global _HUB_INSTANCE
    with _HUB_LOCK:
        if _HUB_INSTANCE is not None:
            _HUB_INSTANCE.close()
            _HUB_INSTANCE = None
