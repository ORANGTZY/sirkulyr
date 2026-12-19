"""Pydantic v2 schemas for Sirkulyr RAG Copilot incident inputs and structured mitigation outputs."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

SeverityLevel = Literal["ADVISORY", "WARNING", "CRITICAL", "EMERGENCY"]
DiagnosisCategory = Literal[
    "THERMAL_THROTTLING_RISK",
    "COOLANT_LEAK",
    "PUMP_DEGRADATION",
    "COLD_PLATE_FOULING",
    "FACILITY_CHW_EXCURSION",
    "SENSOR_FAULT_OR_FALSE_ALARM",
]
SubsystemTarget = Literal[
    "GPU_CLUSTER",
    "CDU_HYDRAULIC",
    "FACILITY_CHW",
    "ELECTRICAL_EPO",
    "INSTRUMENTATION",
]


class TelemetrySnapshot(BaseModel):
    """Point-in-time CDU & GPU rack sensor values plus key Phase 1 engineered features."""

    model_config = ConfigDict(extra="forbid")

    rack_id: str = Field(pattern=r"^[A-Z0-9_-]{3,24}$")
    gpu_model: str = "NVIDIA GB200 NVL72"
    rated_power_kw: float = Field(default=120.0, gt=0.0)
    supply_temp_c: float
    return_temp_c: float
    flow_lpm: float | None = None
    pump_rpm: float
    pump_power_w: float
    pump_vibration_mm_s: float | None = None
    inlet_pressure_kpa: float | None = None
    outlet_pressure_kpa: float | None = None
    gpu_temp_max_c: float
    gpu_power_kw: float
    ambient_temp_c: float | None = 25.0
    leak_sensor: bool = False

    # Optional rolling features from ml_features_cdu
    gpu_temp_slope_5m: float | None = None
    inlet_pressure_slope_5m: float | None = None
    flow_drop_pct_60m: float | None = None
    flow_std_15m: float | None = None
    thermal_resistance: float | None = None
    pump_power_per_rpm: float | None = None


class Phase2Signals(BaseModel):
    """Outputs from Phase 2 C++ core, XGBoost + SHAP, PyTorch LSTM-AE, and CUSUM."""

    model_config = ConfigDict(extra="forbid")

    xgb_throttle_prob_15m: float = Field(ge=0.0, le=1.0)
    xgb_threshold: float = Field(default=0.5362, ge=0.0, le=1.0)
    top_shap_drivers: list[str] = Field(default_factory=list)
    lstm_recon_error: float = Field(default=0.08, ge=0.0)
    lstm_threshold: float = Field(default=0.3044, gt=0.0)
    cpp_hard_rule_flags: list[str] = Field(default_factory=list)
    cpp_heat_load_kw: float | None = None
    cusum_alert: str | None = None


class IncidentContext(BaseModel):
    """Full input envelope sent to SirkulyrCopilot."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(pattern=r"^[A-Za-z0-9_-]{3,40}$")
    operator_query: str = Field(min_length=3, max_length=1500)
    telemetry: TelemetrySnapshot
    signals: Phase2Signals


class RetrievedChunk(BaseModel):
    """A single SOP chunk retrieved from PostgreSQL pgvector."""

    chunk_id: str
    sop_id: str
    title: str
    section: str
    page_number: int = Field(ge=1)
    similarity: float
    content: str


class SopCitation(BaseModel):
    """Verifiable citation pointing to an exact retrieved SOP chunk."""

    chunk_id: str = Field(description="Exact chunk_id from retrieved context, e.g. SOP-CDU-002-P1-C00")
    sop_id: str = Field(description="SOP document ID, e.g. SOP-CDU-002")
    section: str = Field(description="SOP section code, e.g. 2.2")
    page_number: int = Field(ge=1, description="1-based PDF page number")
    quote_or_rule: str = Field(min_length=5, description="Short rule summary grounded in the chunk")


class MitigationAction(BaseModel):
    """Ordered operational action backed by a specific SOP citation."""

    step_order: int = Field(ge=1)
    target_subsystem: SubsystemTarget
    action: str = Field(min_length=8)
    safety_check: str = Field(min_length=5)
    citation_id: str = Field(description="Referenced chunk_id or sop_id from retrieved context")


class MitigationReport(BaseModel):
    """Structured output contract produced by SirkulyrCopilot."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def recommended_action(self) -> str:
        """One-line operator summary derived from the ordered, SOP-cited immediate actions."""
        return " -> ".join(
            f"[{a.step_order}] {a.action.rstrip('.')} ({a.citation_id})"
            for a in sorted(self.immediate_actions, key=lambda x: x.step_order)
        )

    incident_id: str
    severity: SeverityLevel
    primary_diagnosis: DiagnosisCategory
    reasoning_summary: str = Field(min_length=15)
    immediate_actions: list[MitigationAction] = Field(min_length=1)
    prohibited_actions: list[str] = Field(default_factory=list)
    escalation_target: str = Field(min_length=3)
    citations: list[SopCitation] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    grounding_verified: bool = True
    security_flags: list[str] = Field(default_factory=list)


AgentActionType = Literal[
    "INCREASE_PUMP_RPM",
    "MIGRATE_GPU_WORKLOAD",
    "FAILOVER_REDUNDANT_PUMP",
    "ISOLATE_MANIFOLD",
    "SCHEDULE_HX_FLUSH",
    "ESCALATE_MANUAL_INSPECTION",
    "MONITOR_ONLY",
]
TicketSeverity = Literal["OK", "WARNING", "CRITICAL"]
TicketStatus = Literal["EXECUTED", "PENDING_APPROVAL", "APPROVED", "REJECTED"]

HIGH_RISK_AGENT_ACTIONS: frozenset[str] = frozenset(
    {
        "ISOLATE_MANIFOLD",
        "MIGRATE_GPU_WORKLOAD",
        "FAILOVER_REDUNDANT_PUMP",
    }
)


class AgentStepTrace(BaseModel):
    """Single recorded tool execution step inside the LangGraph SirkulyrAgent loop."""

    step_number: int = Field(ge=1)
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    observation_summary: str
    duration_ms: float = Field(ge=0.0)


class DispatchedTicket(BaseModel):
    """Operational mitigation ticket persisted in `agent_action_logs`."""

    ticket_id: str
    rack_id: str
    recommended_action: AgentActionType
    severity: TicketSeverity
    status: TicketStatus
    requires_human_approval: bool
    rationale: str
    citations_json: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace_json: list[dict[str, Any]] = Field(default_factory=list)
    approved_by: str | None = None
    decision_note: str | None = None
    webhook_triggered: bool = False
    created_at: str
    updated_at: str


class TicketDecisionRequest(BaseModel):
    """Operator Human-in-the-Loop approval or rejection payload for a pending ticket."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVED", "REJECTED"]
    approved_by: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_.@-]{2,64}$")
    decision_note: str = Field(default="", max_length=500)


class AgentInvestigationReport(BaseModel):
    """Full structured envelope returned by SirkulyrAgent."""

    incident_id: str
    prompt_version: str = "v3"
    offline_mode: bool = False
    mitigation_report: MitigationReport
    agent_trace: list[AgentStepTrace] = Field(default_factory=list)
    dispatched_ticket: DispatchedTicket | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citation_precision: float = Field(default=1.0, ge=0.0, le=1.0)
    total_tool_calls: int = Field(ge=0)
    total_latency_ms: float = Field(ge=0.0)
    trace_id: str | None = None
