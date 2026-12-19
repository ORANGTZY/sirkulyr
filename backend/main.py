"""FastAPI Inference, Guardrails & RAG Copilot Service for Sirkulyr Phase 4."""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.config import get_settings
from backend.model_loader import (
    AgentServiceUnavailableError,
    InferenceHub,
    get_inference_hub,
    reset_inference_hub,
)
from backend.schemas import (
    AgentInvestigateRequest,
    AgentInvestigationReport,
    AlertCreateRequest,
    AlertEventResponse,
    BatchInferenceResponse,
    BatchTelemetryRequest,
    CopilotDiagnoseRequest,
    CopilotDiagnoseResponse,
    DispatchedTicket,
    DriftCheckRequest,
    DriftCheckResponse,
    HealthResponse,
    InferenceResponse,
    RackStatusSummary,
    TelemetryFrame,
    TicketDecisionRequest,
    TicketStatus,
)
from backend.security import (
    PayloadLimitMiddleware,
    SecurityHeadersMiddleware,
    register_exception_handlers,
    require_internal_token,
)
from rag.security import PromptInjectionError
from rag.tools import TicketNotFoundError, TicketStateConflictError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("sirkulyr.backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    hub = get_inference_hub(settings)
    app.state.hub = hub
    logger.info(
        "Sirkulyr FastAPI Backend started (SHA-256 verified=%s, xgb_thr=%.4f, lstm_thr=%.4f)",
        bool(hub.verified_digests),
        hub.xgb_threshold,
        hub.lstm_threshold,
    )
    try:
        yield
    finally:
        reset_inference_hub()
        logger.info("Sirkulyr FastAPI Backend stopped cleanly.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Sirkulyr Inference & Copilot Backend",
        version="1.0.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Internal-Token", "X-Request-ID"],
    )
    app.add_middleware(PayloadLimitMiddleware, max_bytes=settings.max_payload_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    register_exception_handlers(app)

    def _hub(request: Request) -> InferenceHub:
        return getattr(request.app.state, "hub", None) or get_inference_hub()

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(hub: InferenceHub = Depends(_hub)) -> HealthResponse:
        db_ok = hub.db_healthy()
        sha_ok = (not hub.settings.verify_artifact_sha256) or (len(hub.verified_digests) == 4)
        overall = "healthy" if (db_ok and sha_ok) else "degraded"
        return HealthResponse(
            status=overall,
            artifact_sha256_verified=sha_ok,
            cpp_core_loaded=True,
            xgboost_loaded=hub.xgb_model is not None,
            lstm_ae_loaded=hub.lstm_model is not None,
            postgres_ro_ok=db_ok,
            rag_copilot_ready=True,
            agent_ready=(hub.live_agent is not None) or hub.settings.copilot_offline_fallback,
        )

    @app.post(
        "/api/v1/predict",
        response_model=InferenceResponse,
        dependencies=[Depends(require_internal_token)],
        tags=["inference"],
    )
    def predict(frame: TelemetryFrame, hub: InferenceHub = Depends(_hub)) -> InferenceResponse:
        return hub.predict_single(frame)

    @app.post(
        "/api/v1/predict/batch",
        response_model=BatchInferenceResponse,
        dependencies=[Depends(require_internal_token)],
        tags=["inference"],
    )
    def predict_batch(req: BatchTelemetryRequest, hub: InferenceHub = Depends(_hub)) -> BatchInferenceResponse:
        t0 = time.perf_counter()
        results = [hub.predict_single(item) for item in req.items]
        n_alerts = sum(1 for r in results if r.requires_alert_dispatch)
        return BatchInferenceResponse(
            count=len(results),
            alerts_triggered=n_alerts,
            results=results,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @app.post(
        "/api/v1/guardrails/drift",
        response_model=DriftCheckResponse,
        dependencies=[Depends(require_internal_token)],
        tags=["guardrails"],
    )
    def check_drift(req: DriftCheckRequest, hub: InferenceHub = Depends(_hub)) -> DriftCheckResponse:
        return hub.check_drift(
            rack_id=req.rack_id,
            recent_minutes=req.recent_minutes,
            simulate_drift=req.simulate_drift,
        )

    @app.post(
        "/api/v1/copilot/diagnose",
        response_model=CopilotDiagnoseResponse,
        dependencies=[Depends(require_internal_token)],
        tags=["copilot"],
    )
    @app.post(
        "/api/v1/investigate",
        response_model=CopilotDiagnoseResponse,
        dependencies=[Depends(require_internal_token)],
        tags=["copilot"],
    )
    def copilot_diagnose(req: CopilotDiagnoseRequest, hub: InferenceHub = Depends(_hub)) -> CopilotDiagnoseResponse:
        return hub.diagnose_with_copilot(req)

    @app.post(
        "/api/v1/agent/investigate",
        response_model=AgentInvestigationReport,
        dependencies=[Depends(require_internal_token)],
        tags=["agent"],
    )
    def agent_investigate(
        req: AgentInvestigateRequest,
        hub: InferenceHub = Depends(_hub),
    ) -> AgentInvestigationReport:
        try:
            return hub.investigate_with_agent(req)
        except PromptInjectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except AgentServiceUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @app.get(
        "/api/v1/agent/tickets",
        response_model=list[DispatchedTicket],
        dependencies=[Depends(require_internal_token)],
        tags=["agent"],
    )
    def get_agent_tickets(
        status_filter: TicketStatus | None = Query(default=None, alias="status"),
        limit: int = Query(default=25, ge=1, le=100),
        hub: InferenceHub = Depends(_hub),
    ) -> list[DispatchedTicket]:
        return hub.list_tickets(status_filter=status_filter, limit=limit)

    @app.post(
        "/api/v1/agent/tickets/{ticket_id}/decision",
        response_model=DispatchedTicket,
        dependencies=[Depends(require_internal_token)],
        tags=["agent"],
    )
    def post_agent_ticket_decision(
        decision_req: TicketDecisionRequest,
        ticket_id: str = Path(pattern=r"^[A-Za-z0-9-]{8,40}$"),
        hub: InferenceHub = Depends(_hub),
    ) -> DispatchedTicket:
        try:
            return hub.decide_ticket(ticket_id=ticket_id, decision_req=decision_req)
        except TicketNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except TicketStateConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    @app.get(
        "/api/v1/racks",
        response_model=list[RackStatusSummary],
        dependencies=[Depends(require_internal_token)],
        tags=["telemetry"],
    )
    def list_racks(hub: InferenceHub = Depends(_hub)) -> list[RackStatusSummary]:
        stmt = text(
            """
            SELECT r.rack_id, r.site, r.row_label, r.gpu_model, r.gpu_count, r.rated_power_kw,
                   t.ts AS latest_ts, t.gpu_temp_max_c, t.supply_temp_c, t.flow_lpm,
                   t.inlet_pressure_kpa, t.leak_sensor, t.throttle_event
            FROM gpu_racks r
            LEFT JOIN LATERAL (
                SELECT ts, gpu_temp_max_c, supply_temp_c, flow_lpm,
                       inlet_pressure_kpa, leak_sensor, throttle_event
                FROM cdu_telemetry
                WHERE rack_id = r.rack_id
                ORDER BY ts DESC
                LIMIT 1
            ) t ON TRUE
            ORDER BY r.rack_id
            """
        )
        with hub.ro_engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [
            RackStatusSummary(
                rack_id=r["rack_id"],
                site=r["site"],
                row_label=r["row_label"],
                gpu_model=r["gpu_model"],
                gpu_count=int(r["gpu_count"]),
                rated_power_kw=float(r["rated_power_kw"]),
                latest_ts=r["latest_ts"].isoformat() if r["latest_ts"] is not None else None,
                gpu_temp_max_c=r["gpu_temp_max_c"],
                supply_temp_c=r["supply_temp_c"],
                flow_lpm=r["flow_lpm"],
                inlet_pressure_kpa=r["inlet_pressure_kpa"],
                leak_sensor=r["leak_sensor"],
                throttle_event=r["throttle_event"],
            )
            for r in rows
        ]

    @app.post(
        "/internal/alerts",
        response_model=AlertEventResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_internal_token)],
        tags=["alerts"],
    )
    def create_alert(alert: AlertCreateRequest, hub: InferenceHub = Depends(_hub)) -> AlertEventResponse:
        stmt = text(
            """
            INSERT INTO alert_events (incident_id, rack_id, severity, alert_type, summary, payload, dispatched_via)
            VALUES (:incident_id, :rack_id, :severity, :alert_type, :summary, CAST(:payload AS jsonb), :dispatched_via)
            RETURNING alert_id, incident_id, rack_id, severity, alert_type, summary, dispatched_via, created_at
            """
        )
        with hub.writer_engine.begin() as conn:
            row = conn.execute(
                stmt,
                {
                    "incident_id": alert.incident_id,
                    "rack_id": alert.rack_id,
                    "severity": alert.severity,
                    "alert_type": alert.alert_type,
                    "summary": alert.summary,
                    "payload": json.dumps(alert.payload),
                    "dispatched_via": alert.dispatched_via,
                },
            ).mappings().one()
        return AlertEventResponse(
            alert_id=int(row["alert_id"]),
            incident_id=row["incident_id"],
            rack_id=row["rack_id"],
            severity=row["severity"],
            alert_type=row["alert_type"],
            summary=row["summary"],
            dispatched_via=row["dispatched_via"],
            created_at=row["created_at"].isoformat(),
        )

    @app.get(
        "/api/v1/alerts",
        response_model=list[AlertEventResponse],
        dependencies=[Depends(require_internal_token)],
        tags=["alerts"],
    )
    def list_alerts(
        limit: int = Query(default=25, ge=1, le=200),
        rack_id: str | None = Query(default=None, pattern=r"^[A-Z0-9_-]{3,24}$"),
        hub: InferenceHub = Depends(_hub),
    ) -> list[AlertEventResponse]:
        if rack_id:
            stmt = text(
                """
                SELECT alert_id, incident_id, rack_id, severity, alert_type, summary, dispatched_via, created_at
                FROM alert_events
                WHERE rack_id = :rack_id
                ORDER BY created_at DESC
                LIMIT :limit
                """
            )
            params: dict[str, int | str] = {"rack_id": rack_id, "limit": limit}
        else:
            stmt = text(
                """
                SELECT alert_id, incident_id, rack_id, severity, alert_type, summary, dispatched_via, created_at
                FROM alert_events
                ORDER BY created_at DESC
                LIMIT :limit
                """
            )
            params = {"limit": limit}

        with hub.ro_engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        return [
            AlertEventResponse(
                alert_id=int(r["alert_id"]),
                incident_id=r["incident_id"],
                rack_id=r["rack_id"],
                severity=r["severity"],
                alert_type=r["alert_type"],
                summary=r["summary"],
                dispatched_via=r["dispatched_via"],
                created_at=r["created_at"].isoformat(),
            )
            for r in rows
        ]

    return app


app = create_app()
