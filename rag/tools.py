"""Operational tools for the Phase 5.5 LangGraph SirkulyrAgent.

Security and safety invariants:
1. Strict Pydantic v2 argument validation (rack ID format, lookback window bounds, action enum).
2. Read operations (`query_rack_telemetry_history`, `check_statistical_health`, `search_sop_manual`)
   execute exclusively through the SELECT-only `sirkulyr_readonly` role with parameterized SQL.
3. Write operations (`dispatch_mitigation_ticket`) execute through `sirkulyr_agent_writer`, which
   only holds privileges on `agent_action_logs` (plus SELECT on `gpu_racks` for FK checks).
4. Human-in-the-Loop (HITL) guardrail: `CRITICAL` severity or high-risk physical actions
   (`ISOLATE_MANIFOLD`, `MIGRATE_GPU_WORKLOAD`, `FAILOVER_REDUNDANT_PUMP`) always force
   `requires_human_approval = True` and `status = "PENDING_APPROVAL"`.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import httpx
import numpy as np
import pandas as pd
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from ml import config as ml_cfg
from ml import stats_guardrails as sg
from rag import config as cfg
from rag import security as sec
from rag.schemas import (
     HIGH_RISK_AGENT_ACTIONS,
    AgentActionType,
    DispatchedTicket,
    RetrievedChunk,
    TicketDecisionRequest,
    TicketSeverity,
)

logger = logging.getLogger("sirkulyr.rag.tools")

RACK_ID_PATTERN = r"^RACK-(?:GPU-\d{2}|\d{3})$"
_RACK_GPU_ALIAS_RE = re.compile(r"^RACK-GPU-(\d{2})$")


class TicketNotFoundError(LookupError):
    """Raised when a ticket_id does not exist in `agent_action_logs`."""


class TicketStateConflictError(RuntimeError):
    """Raised when attempting an approval decision on a ticket not in `PENDING_APPROVAL`."""


class QueryRackTelemetryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rack_id: str = Field(
        pattern=RACK_ID_PATTERN,
        description="Target GPU rack ID matching RACK-001..RACK-999 or RACK-GPU-01..RACK-GPU-99",
    )
    window_minutes: int = Field(
        default=15,
        ge=5,
        le=120,
        description="Historical lookback window in minutes (bounded between 5 and 120)",
    )


class CheckStatisticalHealthInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rack_id: str = Field(
        pattern=RACK_ID_PATTERN,
        description="Target GPU rack ID matching RACK-001..RACK-999 or RACK-GPU-01..RACK-GPU-99",
    )


class SearchSopManualInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=3,
        max_length=500,
        description="Focused technical query for CDU hydraulic, thermal, or electrical SOP clauses",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of top cosine-similar SOP chunks to retrieve from pgvector",
    )


class DispatchMitigationTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rack_id: str = Field(
        pattern=RACK_ID_PATTERN,
        description="Affected GPU rack ID",
    )
    action: AgentActionType = Field(
        description=(
            "Official action enum: INCREASE_PUMP_RPM | MIGRATE_GPU_WORKLOAD | "
            "FAILOVER_REDUNDANT_PUMP | ISOLATE_MANIFOLD | SCHEDULE_HX_FLUSH | "
            "ESCALATE_MANUAL_INSPECTION | MONITOR_ONLY"
        )
    )
    severity: TicketSeverity = Field(
        description="Operational severity level: OK | WARNING | CRITICAL"
    )
    rationale: str = Field(
        min_length=10,
        max_length=1500,
        description="Concise engineering rationale grounded in telemetry trends and SOP clauses",
    )


@dataclass
class AgentToolSession:
    """Per-investigation collector capturing retrieved SOP chunks and dispatched ticket metadata."""

    retrieved_chunks: dict[str, RetrievedChunk] = field(default_factory=dict)
    dispatched_ticket: DispatchedTicket | None = None

    def record_chunks(self, chunks: list[RetrievedChunk]) -> None:
        for ch in chunks:
            self.retrieved_chunks[ch.chunk_id] = ch


def resolve_db_rack_id(conn: Connection, rack_id: str) -> str:
    """Resolve `RACK-GPU-XX` aliases to seeded `RACK-0XX` rows when needed."""
    exists = conn.execute(
        text("SELECT rack_id FROM gpu_racks WHERE rack_id = :rid"),
        {"rid": rack_id},
    ).scalar_one_or_none()
    if exists:
        return str(exists)

    m = _RACK_GPU_ALIAS_RE.match(rack_id)
    if m:
        num = int(m.group(1))
        candidate = f"RACK-{num:03d}"
        cand_exists = conn.execute(
            text("SELECT rack_id FROM gpu_racks WHERE rack_id = :rid"),
            {"rid": candidate},
        ).scalar_one_or_none()
        if cand_exists:
            return str(cand_exists)

    fallback = conn.execute(
        text("SELECT rack_id FROM gpu_racks ORDER BY rack_id LIMIT 1")
    ).scalar_one_or_none()
    return str(fallback) if fallback else rack_id


def evaluate_hitl_policy(action: AgentActionType, severity: TicketSeverity) -> tuple[bool, str]:
    """Apply deterministic Human-in-the-Loop safety rules before ticket execution."""
    requires_approval = (severity == "CRITICAL") or (action in HIGH_RISK_AGENT_ACTIONS)
    status = "PENDING_APPROVAL" if requires_approval else "EXECUTED"
    return requires_approval, status


def trigger_automation_webhook(
    event_type: str,
    payload: dict[str, Any],
    webhook_url: str | None = None,
) -> bool:
    """Send timeout-bounded JSON event payload compatible with n8n / Power Automate webhooks."""
    url = (webhook_url if webhook_url is not None else cfg.automation_webhook_url()).strip()
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        return False

    envelope = {
        "event_type": event_type,
        "source": "sirkulyr-agentic-sre",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data": payload,
    }
    try:
        resp = httpx.post(url, json=envelope, timeout=3.0)
        return 200 <= resp.status_code < 300
    except httpx.HTTPError as exc:
        logger.warning("automation_webhook_delivery_failed event=%s err=%s", event_type, type(exc).__name__)
        return False


def _metric_summary(series: pd.Series) -> dict[str, float | None]:
    clean = series.dropna().astype(float)
    if clean.empty:
        return {"min": None, "max": None, "avg": None, "delta": None, "slope_per_min": None}
    arr = clean.to_numpy()
    delta = float(arr[-1] - arr[0]) if len(arr) >= 2 else 0.0
    slope = float(np.polyfit(np.arange(len(arr), dtype=float), arr, 1)[0]) if len(arr) >= 2 else 0.0
    return {
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
        "avg": round(float(arr.mean()), 3),
        "delta": round(delta, 3),
        "slope_per_min": round(slope, 4),
    }


def execute_query_rack_telemetry_history(
    rack_id: str,
    window_minutes: int = 15,
    ro_engine: Engine | None = None,
) -> dict[str, Any]:
    validated = QueryRackTelemetryInput(rack_id=rack_id, window_minutes=window_minutes)
    engine = ro_engine or cfg.ro_engine()

    with engine.connect() as conn:
        db_rack_id = resolve_db_rack_id(conn, validated.rack_id)
        stmt = text(
            """
            WITH latest AS (
                SELECT MAX(ts) AS max_ts
                FROM cdu_telemetry
                WHERE rack_id = :rid
            )
            SELECT t.ts, t.supply_temp_c, t.return_temp_c, t.flow_lpm, t.pump_rpm,
                   t.pump_vibration_mm_s, t.inlet_pressure_kpa, t.outlet_pressure_kpa,
                   t.gpu_temp_max_c, t.gpu_power_kw, t.ambient_temp_c, t.leak_sensor,
                   t.throttle_event
            FROM cdu_telemetry t
            CROSS JOIN latest l
            WHERE t.rack_id = :rid
              AND l.max_ts IS NOT NULL
              AND t.ts > l.max_ts - (:win * INTERVAL '1 minute')
            ORDER BY t.ts ASC
            """
        )
        df = pd.read_sql(
            stmt,
            conn,
            params={"rid": db_rack_id, "win": validated.window_minutes},
            parse_dates=["ts"],
        )

    if df.empty:
        return {
            "rack_id": validated.rack_id,
            "resolved_rack_id": db_rack_id,
            "window_minutes": validated.window_minutes,
            "sample_count": 0,
            "warning_breach_rows": 0,
            "trend_classification": "no_data",
        }

    df["outlet_temp_c"] = df["return_temp_c"]
    df["pump_pressure_bar"] = df["inlet_pressure_kpa"] / 100.0
    df["flow_rate_lpm"] = df["flow_lpm"]
    # Estimate relative hall humidity proxy around 45% nominal when ambient sensor is present.
    df["rack_humidity_pct"] = 45.0 + (df["ambient_temp_c"].fillna(25.0) - 25.0) * 0.8

    warn_mask = (
        (df["gpu_temp_max_c"].fillna(0.0) >= 83.0)
        | (df["inlet_pressure_kpa"].fillna(250.0) < 210.0)
        | (df["pump_vibration_mm_s"].fillna(0.0) >= 2.8)
        | (df["return_temp_c"].fillna(0.0) >= 45.0)
        | (df["leak_sensor"].astype(bool))
    )
    warn_rows = int(warn_mask.sum())
    sample_count = int(len(df))
    warn_ratio = warn_rows / max(sample_count, 1)

    if warn_ratio >= 0.4 or warn_rows >= 4:
        trend = "persistent_degradation"
    elif warn_rows > 0:
        trend = "transient_spike"
    else:
        trend = "nominal"

    return {
        "rack_id": validated.rack_id,
        "resolved_rack_id": db_rack_id,
        "window_minutes": validated.window_minutes,
        "sample_count": sample_count,
        "warning_breach_rows": warn_rows,
        "leak_sensor_tripped_rows": int(df["leak_sensor"].astype(bool).sum()),
        "throttle_event_rows": int(df["throttle_event"].astype(bool).sum()),
        "trend_classification": trend,
        "metrics": {
            "gpu_temp_max_c": _metric_summary(df["gpu_temp_max_c"]),
            "outlet_temp_c": _metric_summary(df["outlet_temp_c"]),
            "supply_temp_c": _metric_summary(df["supply_temp_c"]),
            "pump_pressure_bar": _metric_summary(df["pump_pressure_bar"]),
            "inlet_pressure_kpa": _metric_summary(df["inlet_pressure_kpa"]),
            "flow_rate_lpm": _metric_summary(df["flow_rate_lpm"]),
            "pump_vibration_mm_s": _metric_summary(df["pump_vibration_mm_s"]),
            "rack_humidity_pct": _metric_summary(df["rack_humidity_pct"]),
        },
    }


def execute_check_statistical_health(
    rack_id: str,
    ro_engine: Engine | None = None,
) -> dict[str, Any]:
    validated = CheckStatisticalHealthInput(rack_id=rack_id)
    engine = ro_engine or cfg.ro_engine()

    with engine.connect() as conn:
        db_rack_id = resolve_db_rack_id(conn, validated.rack_id)
        feats = pd.read_sql(
            text("SELECT * FROM ml_features_cdu WHERE rack_id = :rid ORDER BY ts ASC"),
            conn,
            params={"rid": db_rack_id},
            parse_dates=["ts"],
        )
        tel = pd.read_sql(
            text(
                "SELECT ts, flow_lpm, pump_rpm, inlet_pressure_kpa "
                "FROM cdu_telemetry WHERE rack_id = :rid ORDER BY ts ASC"
            ),
            conn,
            params={"rid": db_rack_id},
            parse_dates=["ts"],
        )

    if len(feats) < 120:
        return {
            "rack_id": validated.rack_id,
            "resolved_rack_id": db_rack_id,
            "drift_status": "insufficient_history",
            "hx_fouling_indicated": False,
            "cusum_pump_shift": False,
            "cusum_leak_shift": False,
            "ks_flagged_count": 0,
            "psi_significant_count": 0,
            "top_drifted_features": [],
        }

    cutoff = feats["ts"].max() - pd.Timedelta(minutes=720)
    ref_df = feats[feats["ts"] < cutoff]
    cur_df = feats[feats["ts"] >= cutoff]
    if len(ref_df) < 60 or len(cur_df) < 30:
        mid = int(len(feats) * 0.7)
        ref_df, cur_df = feats.iloc[:mid], feats.iloc[mid:]

    cols = [c for c in ml_cfg.FEATURES if c != "hour_of_day" and c in feats.columns]
    ks_df = sg.ks_drift(ref_df, cur_df, cols)
    psi_df = sg.psi_table(ref_df, cur_df, cols)
    merged = ks_df.merge(psi_df, on="feature").sort_values("psi", ascending=False)

    rth_arr = pd.concat([ref_df["thermal_resistance"], cur_df["thermal_resistance"]]).to_numpy(float)
    ref_rth_n = min(300, max(40, len(rth_arr) // 3))
    cu_foul = sg.cusum(rth_arr, ref_n=ref_rth_n, k=0.5, h=8.0)

    flow_per_rpm = (tel["flow_lpm"] / tel["pump_rpm"].replace(0, np.nan)).to_numpy(float)
    ref_tel_n = min(300, max(50, len(tel) // 4))
    cu_pump = sg.cusum(flow_per_rpm, ref_n=ref_tel_n, k=0.5, h=8.0)
    cu_leak = sg.cusum(tel["inlet_pressure_kpa"].to_numpy(float), ref_n=ref_tel_n, k=0.5, h=8.0)

    ks_count = int(ks_df["drift"].sum())
    psi_sig_count = int((psi_df["status"] == "significant").sum())
    hx_fouling = bool(cu_foul.alarm_index is not None)

    drift_status = (
        "significant_drift"
        if (psi_sig_count > 0 or ks_count >= 2)
        else ("moderate_shift" if (psi_df["status"] == "moderate").any() else "stable")
    )

    return {
        "rack_id": validated.rack_id,
        "resolved_rack_id": db_rack_id,
        "reference_rows": int(len(ref_df)),
        "recent_rows": int(len(cur_df)),
        "drift_status": drift_status,
        "ks_flagged_count": ks_count,
        "psi_significant_count": psi_sig_count,
        "hx_fouling_indicated": hx_fouling,
        "hx_fouling_cusum_max_s_pos": round(float(np.nanmax(cu_foul.s_pos)), 3),
        "cusum_pump_shift": bool(cu_pump.alarm_index is not None),
        "cusum_leak_shift": bool(cu_leak.alarm_index is not None),
        "top_drifted_features": [
            {
                "feature": str(r["feature"]),
                "psi": round(float(r["psi"]), 4),
                "psi_status": str(r["status"]),
                "ks_stat": round(float(r["ks_stat"]), 4),
                "ks_drift": bool(r["drift"]),
            }
            for _, r in merged.head(4).iterrows()
        ],
    }


def execute_search_sop_manual(
    query: str,
    top_k: int = 3,
    ro_engine: Engine | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    session: AgentToolSession | None = None,
) -> list[dict[str, Any]]:
    validated = SearchSopManualInput(query=query, top_k=top_k)
    engine = ro_engine or cfg.ro_engine()
    vec = embed_fn(validated.query) if embed_fn is not None else cfg.get_embeddings().embed_query(validated.query)
    vec_literal = "[" + ",".join(f"{float(x):.7f}" for x in vec) + "]"

    stmt = text(
        """
        SELECT chunk_id, sop_id, title, section, page_number, content,
               1.0 - (embedding <=> CAST(:qvec AS vector)) AS similarity
        FROM sop_document_chunks
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :top_k
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt, {"qvec": vec_literal, "top_k": validated.top_k}).mappings().all()

    chunks = [
        RetrievedChunk(
            chunk_id=str(r["chunk_id"]),
            sop_id=str(r["sop_id"]),
            title=str(r["title"]),
            section=str(r["section"]),
            page_number=int(r["page_number"]),
            similarity=round(float(r["similarity"]), 4),
            content=str(r["content"]),
        )
        for r in rows
    ]
    if session is not None:
        session.record_chunks(chunks)
    return [c.model_dump() for c in chunks]


def _row_to_ticket(row: Any, webhook_triggered: bool = False) -> DispatchedTicket:
    raw_cits = row["citations_json"]
    if isinstance(raw_cits, str):
        raw_cits = json.loads(raw_cits)
    raw_trace = row["tool_trace_json"]
    if isinstance(raw_trace, str):
        raw_trace = json.loads(raw_trace)
    created = row["created_at"]
    updated = row["updated_at"]
    return DispatchedTicket(
        ticket_id=str(row["ticket_id"]),
        rack_id=str(row["rack_id"]),
        recommended_action=row["recommended_action"],
        severity=row["severity"],
        status=row["status"],
        requires_human_approval=bool(row["requires_human_approval"]),
        rationale=str(row["rationale"]),
        citations_json=list(raw_cits or []),
        tool_trace_json=list(raw_trace or []),
        approved_by=row["approved_by"],
        decision_note=row["decision_note"],
        webhook_triggered=webhook_triggered,
        created_at=created.isoformat() if hasattr(created, "isoformat") else str(created),
        updated_at=updated.isoformat() if hasattr(updated, "isoformat") else str(updated),
    )


def execute_dispatch_mitigation_ticket(
    rack_id: str,
    action: str,
    severity: str,
    rationale: str,
    agent_engine: Engine | None = None,
    webhook_url: str | None = None,
    session: AgentToolSession | None = None,
    persist_db: bool = True,
) -> dict[str, Any]:
    validated = DispatchMitigationTicketInput(
        rack_id=rack_id,
        action=action,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        rationale=rationale,
    )
    if session is not None and session.dispatched_ticket is not None:
        return session.dispatched_ticket.model_dump()

    requires_approval, status = evaluate_hitl_policy(validated.action, validated.severity)
    safe_rationale = sec.redact_sensitive_data(validated.rationale)
    ticket_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()

    if persist_db:
        engine = agent_engine or cfg.agent_writer_engine()
        with engine.begin() as conn:
            db_rack_id = resolve_db_rack_id(conn, validated.rack_id)
            row = conn.execute(
                text(
                    """
                    INSERT INTO agent_action_logs (
                        ticket_id, rack_id, recommended_action, severity, status,
                        requires_human_approval, rationale, citations_json, tool_trace_json
                    )
                    VALUES (
                        :ticket_id, :rack_id, :recommended_action, :severity, :status,
                        :requires_human_approval, :rationale, '[]'::jsonb, '[]'::jsonb
                    )
                    RETURNING ticket_id, rack_id, recommended_action, severity, status,
                              requires_human_approval, rationale, citations_json, tool_trace_json,
                              approved_by, decision_note, created_at, updated_at
                    """
                ),
                {
                    "ticket_id": ticket_id,
                    "rack_id": db_rack_id,
                    "recommended_action": validated.action,
                    "severity": validated.severity,
                    "status": status,
                    "requires_human_approval": requires_approval,
                    "rationale": safe_rationale,
                },
            ).mappings().one()
        ticket = _row_to_ticket(row, webhook_triggered=False)
    else:
        ticket = DispatchedTicket(
            ticket_id=ticket_id,
            rack_id=validated.rack_id,
            recommended_action=validated.action,
            severity=validated.severity,
            status=status,  # type: ignore[arg-type]
            requires_human_approval=requires_approval,
            rationale=safe_rationale,
            created_at=now_iso,
            updated_at=now_iso,
        )

    wh_ok = trigger_automation_webhook(
        event_type="sirkulyr.ticket.created",
        payload=ticket.model_dump(exclude={"citations_json", "tool_trace_json"}),
        webhook_url=webhook_url,
    )
    ticket = ticket.model_copy(update={"webhook_triggered": wh_ok})
    if session is not None:
        session.dispatched_ticket = ticket
    return ticket.model_dump()


def update_ticket_audit_metadata(
    ticket_id: str,
    citations: list[dict[str, Any]],
    tool_trace: list[dict[str, Any]],
    agent_engine: Engine | None = None,
) -> DispatchedTicket | None:
    """Attach verified citations and step trace JSON to an existing `agent_action_logs` row."""
    engine = agent_engine or cfg.agent_writer_engine()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                UPDATE agent_action_logs
                SET citations_json = CAST(:citations AS jsonb),
                    tool_trace_json = CAST(:tool_trace AS jsonb),
                    updated_at = NOW()
                WHERE ticket_id = :ticket_id
                RETURNING ticket_id, rack_id, recommended_action, severity, status,
                          requires_human_approval, rationale, citations_json, tool_trace_json,
                          approved_by, decision_note, created_at, updated_at
                """
            ),
            {
                "ticket_id": ticket_id,
                "citations": json.dumps(citations),
                "tool_trace": json.dumps(tool_trace),
            },
        ).mappings().one_or_none()
    return _row_to_ticket(row) if row is not None else None


def list_agent_tickets(
    status_filter: str | None = None,
    limit: int = 25,
    agent_engine: Engine | None = None,
) -> list[DispatchedTicket]:
    engine = agent_engine or cfg.agent_writer_engine()
    bounded_limit = max(1, min(int(limit), 100))
    with engine.connect() as conn:
        if status_filter:
            rows = conn.execute(
                text(
                    """
                    SELECT ticket_id, rack_id, recommended_action, severity, status,
                           requires_human_approval, rationale, citations_json, tool_trace_json,
                           approved_by, decision_note, created_at, updated_at
                    FROM agent_action_logs
                    WHERE status = :status
                    ORDER BY created_at DESC
                    LIMIT :limit
                    """
                ),
                {"status": status_filter, "limit": bounded_limit},
            ).mappings().all()
        else:
            rows = conn.execute(
                text(
                    """
                    SELECT ticket_id, rack_id, recommended_action, severity, status,
                           requires_human_approval, rationale, citations_json, tool_trace_json,
                           approved_by, decision_note, created_at, updated_at
                    FROM agent_action_logs
                    ORDER BY created_at DESC
                    LIMIT :limit
                    """
                ),
                {"limit": bounded_limit},
            ).mappings().all()
    return [_row_to_ticket(r) for r in rows]


def decide_agent_ticket(
    ticket_id: str,
    decision_req: TicketDecisionRequest,
    agent_engine: Engine | None = None,
    webhook_url: str | None = None,
) -> DispatchedTicket:
    """Apply an operator APPROVED / REJECTED decision to a PENDING_APPROVAL ticket."""
    engine = agent_engine or cfg.agent_writer_engine()
    safe_note = sec.redact_sensitive_data(decision_req.decision_note.strip())

    with engine.begin() as conn:
        existing = conn.execute(
            text("SELECT status FROM agent_action_logs WHERE ticket_id = :tid"),
            {"tid": ticket_id},
        ).scalar_one_or_none()
        if existing is None:
            raise TicketNotFoundError(f"Agent ticket '{ticket_id}' was not found.")
        if str(existing) != "PENDING_APPROVAL":
            raise TicketStateConflictError(
                f"Ticket '{ticket_id}' is in status '{existing}' and cannot be re-decided."
            )

        row = conn.execute(
            text(
                """
                UPDATE agent_action_logs
                SET status = :decision,
                    approved_by = :approved_by,
                    decision_note = :decision_note,
                    updated_at = NOW()
                WHERE ticket_id = :tid AND status = 'PENDING_APPROVAL'
                RETURNING ticket_id, rack_id, recommended_action, severity, status,
                          requires_human_approval, rationale, citations_json, tool_trace_json,
                          approved_by, decision_note, created_at, updated_at
                """
            ),
            {
                "tid": ticket_id,
                "decision": decision_req.decision,
                "approved_by": decision_req.approved_by.strip(),
                "decision_note": safe_note or None,
            },
        ).mappings().one()

    updated_ticket = _row_to_ticket(row)
    wh_ok = trigger_automation_webhook(
        event_type=f"sirkulyr.ticket.{decision_req.decision.lower()}",
        payload=updated_ticket.model_dump(exclude={"citations_json", "tool_trace_json"}),
        webhook_url=webhook_url,
    )
    return updated_ticket.model_copy(update={"webhook_triggered": wh_ok})


@tool("query_rack_telemetry_history", args_schema=QueryRackTelemetryInput)
def query_rack_telemetry_history(rack_id: str, window_minutes: int = 15) -> dict[str, Any]:
    """Query recent CDU & GPU rack telemetry trends (min, max, avg, slope, warning breach rows) to distinguish persistent degradation from transient spikes."""
    return execute_query_rack_telemetry_history(rack_id=rack_id, window_minutes=window_minutes)


@tool("check_statistical_health", args_schema=CheckStatisticalHealthInput)
def check_statistical_health(rack_id: str) -> dict[str, Any]:
    """Run KS-Test, Quantile PSI, and Tabular CUSUM statistical guardrails for a rack to detect feature drift or gradual HX cold-plate fouling."""
    return execute_check_statistical_health(rack_id=rack_id)


@tool("search_sop_manual", args_schema=SearchSopManualInput)
def search_sop_manual(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Semantic search over Sirkulyr CDU & GPU SOP manual chunks in pgvector. Call multiple times for multi-symptom incidents."""
    return execute_search_sop_manual(query=query, top_k=top_k)


@tool("dispatch_mitigation_ticket", args_schema=DispatchMitigationTicketInput)
def dispatch_mitigation_ticket(
    rack_id: str,
    action: AgentActionType,
    severity: TicketSeverity,
    rationale: str,
) -> dict[str, Any]:
    """Create and persist an operational mitigation ticket with automatic Human-in-the-Loop approval gating for CRITICAL or high-risk actions."""
    return execute_dispatch_mitigation_ticket(
        rack_id=rack_id,
        action=action,
        severity=severity,
        rationale=rationale,
    )


def build_session_tools(
    session: AgentToolSession,
    ro_engine: Engine | None = None,
    agent_engine: Engine | None = None,
    embed_fn: Callable[[str], list[float]] | None = None,
    webhook_url: str | None = None,
    persist_db: bool = True,
) -> list[BaseTool]:
    """Bind the 4 operational tools to an isolated `AgentToolSession` and optional injected engines."""

    @tool("query_rack_telemetry_history", args_schema=QueryRackTelemetryInput)
    def _query_history(rack_id: str, window_minutes: int = 15) -> dict[str, Any]:
        """Query recent CDU & GPU rack telemetry trends (min, max, avg, slope, warning breach rows) to distinguish persistent degradation from transient spikes."""
        return execute_query_rack_telemetry_history(
            rack_id=rack_id,
            window_minutes=window_minutes,
            ro_engine=ro_engine,
        )

    @tool("check_statistical_health", args_schema=CheckStatisticalHealthInput)
    def _check_stats(rack_id: str) -> dict[str, Any]:
        """Run KS-Test, Quantile PSI, and Tabular CUSUM statistical guardrails for a rack to detect feature drift or gradual HX cold-plate fouling."""
        return execute_check_statistical_health(rack_id=rack_id, ro_engine=ro_engine)

    @tool("search_sop_manual", args_schema=SearchSopManualInput)
    def _search_sop(query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Semantic search over Sirkulyr CDU & GPU SOP manual chunks in pgvector. Call multiple times for multi-symptom incidents."""
        return execute_search_sop_manual(
            query=query,
            top_k=top_k,
            ro_engine=ro_engine,
            embed_fn=embed_fn,
            session=session,
        )

    @tool("dispatch_mitigation_ticket", args_schema=DispatchMitigationTicketInput)
    def _dispatch_ticket(
        rack_id: str,
        action: AgentActionType,
        severity: TicketSeverity,
        rationale: str,
    ) -> dict[str, Any]:
        """Create and persist an operational mitigation ticket with automatic Human-in-the-Loop approval gating for CRITICAL or high-risk actions."""
        return execute_dispatch_mitigation_ticket(
            rack_id=rack_id,
            action=action,
            severity=severity,
            rationale=rationale,
            agent_engine=agent_engine,
            webhook_url=webhook_url,
            session=session,
            persist_db=persist_db,
        )

    return [_query_history, _check_stats, _search_sop, _dispatch_ticket]
