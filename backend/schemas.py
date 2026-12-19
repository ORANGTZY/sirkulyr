"""Strict request & response Pydantic v2 schemas with CDU/GPU thermodynamic physics bounds."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag.schemas import (
    AgentInvestigationReport,
    DispatchedTicket,
    MitigationReport,
    Phase2Signals,
    RetrievedChunk,
    TicketDecisionRequest,
    TicketStatus,
)

AlertSeverity = Literal["NORMAL", "ADVISORY", "WARNING", "CRITICAL", "EMERGENCY"]


class TelemetryFrame(BaseModel):
    """Single 1-minute CDU & GPU rack telemetry payload with strict physical plausibility bounds."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{3,48}$")
    rack_id: str = Field(pattern=r"^[A-Z0-9_-]{3,24}$", examples=["RACK-004"])
    ts: datetime | None = None
    gpu_model: str = Field(default="NVIDIA GB200 NVL72", min_length=3, max_length=64)
    rated_power_kw: float = Field(default=120.0, ge=1.0, le=500.0)

    # Thermodynamic & hydraulic bounds for direct-to-chip PG25 liquid cooling
    supply_temp_c: float = Field(ge=5.0, le=65.0, description="Coolant supply temperature (C)")
    return_temp_c: float = Field(ge=5.0, le=85.0, description="Coolant return temperature (C)")
    flow_lpm: float | None = Field(default=None, ge=0.0, le=1000.0, description="Coolant flow (L/min), None on dropout")
    pump_rpm: float = Field(ge=0.0, le=6000.0, description="CDU pump rotational speed (RPM)")
    pump_power_w: float = Field(ge=0.0, le=15000.0, description="CDU pump electrical power (W)")
    pump_vibration_mm_s: float | None = Field(default=None, ge=0.0, le=30.0, description="Pump RMS vibration (mm/s)")
    inlet_pressure_kpa: float | None = Field(default=None, ge=0.0, le=600.0, description="Rack manifold inlet pressure (kPa)")
    outlet_pressure_kpa: float | None = Field(default=None, ge=0.0, le=600.0, description="Rack manifold outlet pressure (kPa)")
    gpu_temp_max_c: float = Field(ge=10.0, le=125.0, description="Max GPU junction temperature in rack (C)")
    gpu_power_kw: float = Field(ge=0.0, le=500.0, description="Total rack GPU electrical power (kW)")
    ambient_temp_c: float | None = Field(default=25.0, ge=10.0, le=55.0, description="Data hall ambient temperature (C)")
    leak_sensor: bool = False

    # Optional pre-computed rolling context (computed from DB history / defaults if omitted)
    gpu_temp_slope_5m: float | None = Field(default=None, ge=-20.0, le=20.0)
    inlet_pressure_slope_5m: float | None = Field(default=None, ge=-100.0, le=100.0)
    flow_drop_pct_60m: float | None = Field(default=None, ge=-100.0, le=100.0)
    flow_std_15m: float | None = Field(default=None, ge=0.0, le=200.0)

    @model_validator(mode="after")
    def validate_thermodynamic_consistency(self) -> TelemetryFrame:
        if self.return_temp_c < self.supply_temp_c - 2.0:
            raise ValueError(
                f"Thermodynamic violation: return_temp_c ({self.return_temp_c}) cannot be more than "
                f"2.0 C below supply_temp_c ({self.supply_temp_c})."
            )
        if (
            self.inlet_pressure_kpa is not None
            and self.outlet_pressure_kpa is not None
            and self.outlet_pressure_kpa > self.inlet_pressure_kpa + 15.0
        ):
            raise ValueError(
                f"Hydraulic violation: outlet_pressure_kpa ({self.outlet_pressure_kpa}) exceeds "
                f"inlet_pressure_kpa ({self.inlet_pressure_kpa}) beyond sensor tolerance."
            )
        return self


class BatchTelemetryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[TelemetryFrame] = Field(min_length=1, max_length=128)


class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    feature_value: float | None = None


class InferenceResponse(BaseModel):
    incident_id: str
    rack_id: str
    timestamp_utc: str
    cpp_heat_load_kw: float | None
    cpp_thermal_resistance: float | None
    cpp_hard_rule_mask: int
    cpp_hard_rule_flags: list[str]
    xgb_throttle_prob_15m: float
    xgb_threshold: float
    throttle_alert: bool
    top_shap_drivers: list[ShapDriver]
    lstm_recon_error: float
    lstm_threshold: float
    anomaly_alert: bool
    cusum_alert: str | None = None
    severity: AlertSeverity
    requires_alert_dispatch: bool
    alert_summary: str | None = None
    latency_ms: float


class BatchInferenceResponse(BaseModel):
    count: int
    alerts_triggered: int
    results: list[InferenceResponse]
    total_latency_ms: float


class DriftCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rack_id: str | None = Field(default=None, pattern=r"^[A-Z0-9_-]{3,24}$")
    recent_minutes: int = Field(default=720, ge=60, le=10_080)
    simulate_drift: bool = False


class DriftFeatureMetric(BaseModel):
    feature: str
    ks_stat: float
    p_value: float
    ks_drift: bool
    psi: float
    psi_status: str


class CusumPoint(BaseModel):
    step: int
    s_pos: float
    s_neg: float
    threshold: float


class DriftCheckResponse(BaseModel):
    rack_id: str | None
    simulated_drift: bool = False
    reference_rows: int
    current_rows: int
    ks_flagged_count: int
    psi_significant_count: int
    cusum_pump_alarm: bool
    cusum_leak_alarm: bool
    cusum_fouling_alarm: bool = False
    cusum_series: list[CusumPoint] = Field(default_factory=list)
    top_features: list[DriftFeatureMetric]


class CopilotDiagnoseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operator_query: str = Field(min_length=3, max_length=1200)
    telemetry: TelemetryFrame
    prompt_version: Literal["v1", "v2"] | None = None
    offline: bool | None = None


class CopilotDiagnoseResponse(BaseModel):
    incident_id: str
    prompt_version: str
    offline_mode: bool
    inference: InferenceResponse
    report: MitigationReport
    retrieved_chunks: list[RetrievedChunk]
    citation_precision: float
    trace_id: str | None = None
    latency_ms: float


class AgentInvestigateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{3,48}$")
    operator_query: str = Field(min_length=3, max_length=1500)
    telemetry: TelemetryFrame
    signals: Phase2Signals | None = None
    offline: bool | None = None


class AlertCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(pattern=r"^[A-Za-z0-9_-]{3,48}$")
    rack_id: str = Field(pattern=r"^[A-Z0-9_-]{3,24}$")
    severity: Literal["ADVISORY", "WARNING", "CRITICAL", "EMERGENCY"]
    alert_type: str = Field(min_length=3, max_length=64)
    summary: str = Field(min_length=5, max_length=1000)
    payload: dict[str, Any] = Field(default_factory=dict)
    dispatched_via: str = Field(default="structured_log+db", max_length=64)


class AlertEventResponse(BaseModel):
    alert_id: int
    incident_id: str
    rack_id: str
    severity: str
    alert_type: str
    summary: str
    dispatched_via: str
    created_at: str


class RackStatusSummary(BaseModel):
    rack_id: str
    site: str
    row_label: str
    gpu_model: str
    gpu_count: int
    rated_power_kw: float
    latest_ts: str | None = None
    gpu_temp_max_c: float | None = None
    supply_temp_c: float | None = None
    flow_lpm: float | None = None
    inlet_pressure_kpa: float | None = None
    leak_sensor: bool | None = None
    throttle_event: bool | None = None


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    artifact_sha256_verified: bool
    cpp_core_loaded: bool
    xgboost_loaded: bool
    lstm_ae_loaded: bool
    postgres_ro_ok: bool
    rag_copilot_ready: bool
    agent_ready: bool = False


__all__ = [
    "AgentInvestigateRequest",
    "AgentInvestigationReport",
    "AlertCreateRequest",
    "AlertEventResponse",
    "AlertSeverity",
    "BatchInferenceResponse",
    "BatchTelemetryRequest",
    "CopilotDiagnoseRequest",
    "CopilotDiagnoseResponse",
    "CusumPoint",
    "DispatchedTicket",
    "DriftCheckRequest",
    "DriftCheckResponse",
    "DriftFeatureMetric",
    "HealthResponse",
    "InferenceResponse",
    "RackStatusSummary",
    "ShapDriver",
    "TelemetryFrame",
    "TicketDecisionRequest",
    "TicketStatus",
]
