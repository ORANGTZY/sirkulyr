"""LangGraph multi-step Agentic SRE workflow (`SirkulyrAgent`) with MLflow Tracing and HITL tickets.

 CLI demo:
    python -m rag.agent                 # Live Gemini tool-calling agent + MLflow trace
    python -m rag.agent --offline       # Deterministic multi-step tool-calling agent (keyless / CI)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from typing import Annotated, Any, Callable, TypedDict

import mlflow
import yaml
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mlflow.entities import SpanType
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from rag import config as cfg
from rag import security as sec
from rag.copilot import _extract_json_object, _triage_rules
from rag.schemas import (
    AgentActionType,
    AgentInvestigationReport,
    AgentStepTrace,
    IncidentContext,
    MitigationAction,
    MitigationReport,
    Phase2Signals,
    RetrievedChunk,
    SopCitation,
    TelemetrySnapshot,
    TicketSeverity,
)
from rag.tools import (
    AgentToolSession,
    build_session_tools,
    update_ticket_audit_metadata,
)


class AgentGraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int


def load_agent_prompt_spec() -> dict[str, Any]:
    path = cfg.PROMPTS_DIR / "v3_agentic_sre.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _summarize_observation(tool_name: str, result: Any) -> str:
    if isinstance(result, dict):
        if tool_name == "query_rack_telemetry_history":
            metrics = result.get("metrics", {})
            t_max = (metrics.get("gpu_temp_max_c") or {}).get("max")
            p_min = (metrics.get("inlet_pressure_kpa") or {}).get("min")
            return (
                f"window={result.get('window_minutes')}m, samples={result.get('sample_count')}, "
                f"warn_rows={result.get('warning_breach_rows')}, trend={result.get('trend_classification')}, "
                f"max_gpu_c={t_max}, min_inlet_kpa={p_min}"
            )
        if tool_name == "check_statistical_health":
            return (
                f"drift={result.get('drift_status')}, ks_flagged={result.get('ks_flagged_count')}, "
                f"psi_sig={result.get('psi_significant_count')}, hx_fouling={result.get('hx_fouling_indicated')}, "
                f"leak_cusum={result.get('cusum_leak_shift')}, pump_cusum={result.get('cusum_pump_shift')}"
            )
        if tool_name == "dispatch_mitigation_ticket":
            return (
                f"ticket_id={result.get('ticket_id')}, action={result.get('recommended_action')}, "
                f"severity={result.get('severity')}, status={result.get('status')}, "
                f"hitl={result.get('requires_human_approval')}"
            )
    if isinstance(result, list) and tool_name == "search_sop_manual":
        ids = [str(item.get("chunk_id")) for item in result if isinstance(item, dict)]
        return f"retrieved {len(ids)} SOP chunks: {', '.join(ids)}"
    raw = json.dumps(result) if not isinstance(result, str) else result
    return raw[:220]


def _select_ticket_action(
    tel: dict[str, Any],
    sig: dict[str, Any],
) -> tuple[AgentActionType, TicketSeverity]:
    leak_bit = bool(tel.get("leak_sensor", False))
    p_in = tel.get("inlet_pressure_kpa")
    vib = tel.get("pump_vibration_mm_s")
    r_th = tel.get("thermal_resistance") or 0.0
    gpu_t = float(tel.get("gpu_temp_max_c", 72.0))
    xgb_p = float(sig.get("xgb_throttle_prob_15m", 0.0))
    xgb_thr = float(sig.get("xgb_threshold", 0.5362))

    if p_in is None or tel.get("flow_lpm") is None or vib is None:
        return ("ESCALATE_MANUAL_INSPECTION", "WARNING")
    if leak_bit or (p_in is not None and float(p_in) < 200.0):
        return ("ISOLATE_MANIFOLD", "CRITICAL")
    if vib is not None and float(vib) >= 2.8:
        sev: TicketSeverity = "CRITICAL" if float(vib) >= 4.0 else "WARNING"
        return ("FAILOVER_REDUNDANT_PUMP", sev)
    if float(r_th) >= 0.44:
        sev = "CRITICAL" if gpu_t >= 85.0 else "WARNING"
        return ("SCHEDULE_HX_FLUSH", sev)
    if gpu_t >= 85.0:
        return ("MIGRATE_GPU_WORKLOAD", "CRITICAL")
    if gpu_t >= 81.0 or xgb_p >= xgb_thr:
        return ("INCREASE_PUMP_RPM", "WARNING")
    return ("MONITOR_ONLY", "OK")


class OfflineToolCallingAgentChatModel(BaseChatModel):
    """Deterministic tool-calling ChatModel exercising the full LangGraph StateGraph offline."""

    @property
    def _llm_type(self) -> str:
        return "sirkulyr-offline-agent-v3"

    def bind_tools(self, tools: Any, **kwargs: Any) -> OfflineToolCallingAgentChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        joined_human = "\n".join(str(m.content) for m in messages if isinstance(m, HumanMessage))
        m_tel = re.search(
            r"<verified_telemetry_and_ml_signals>\s*(\{.*?\})\s*</verified_telemetry_and_ml_signals>",
            joined_human,
            flags=re.DOTALL,
        )
        raw_json = (
            m_tel.group(1).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
            if m_tel
            else "{}"
        )
        payload = json.loads(raw_json) if raw_json else {}
        inc_id = payload.get("incident_id", "INC-AGENT-OFFLINE")
        tel = payload.get("telemetry", {})
        sig = payload.get("phase2_signals", {})
        rack_id = tel.get("rack_id", "RACK-004")

        called_tools: list[str] = []
        retrieved_chunks: list[dict[str, Any]] = []
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    called_tools.append(str(tc["name"]))
            elif isinstance(msg, ToolMessage) and msg.name == "search_sop_manual":
                try:
                    parsed_chunks = json.loads(str(msg.content))
                    if isinstance(parsed_chunks, list):
                        retrieved_chunks.extend(c for c in parsed_chunks if isinstance(c, dict))
                except json.JSONDecodeError:
                    pass

        sop_calls = called_tools.count("search_sop_manual")

        if "query_rack_telemetry_history" not in called_tools:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_step_1_history",
                        "name": "query_rack_telemetry_history",
                        "args": {"rack_id": rack_id, "window_minutes": 30},
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        if "check_statistical_health" not in called_tools:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_step_2_stats",
                        "name": "check_statistical_health",
                        "args": {"rack_id": rack_id},
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        diagnosis, severity, target_sop, subsys, action_txt, safety_txt, prohib, esc = _triage_rules(tel, sig)

        if sop_calls == 0:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_step_3_sop_primary",
                        "name": "search_sop_manual",
                        "args": {
                            "query": f"{target_sop} {diagnosis.lower().replace('_', ' ')} isolation safety interlock",
                            "top_k": 3,
                        },
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        # Multi-hop second SOP retrieval when elevated GPU temperature accompanies another fault.
        if sop_calls == 1 and target_sop != "SOP-CDU-001" and float(tel.get("gpu_temp_max_c", 70.0)) >= 80.0:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_step_4_sop_thermal",
                        "name": "search_sop_manual",
                        "args": {
                            "query": "SOP-CDU-001 GPU thermal throttling power cap workload drain migration",
                            "top_k": 2,
                        },
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        if "dispatch_mitigation_ticket" not in called_tools:
            ticket_action, ticket_sev = _select_ticket_action(tel, sig)
            rationale = (
                f"{rack_id} diagnosed with {diagnosis} ({severity}); "
                f"T_gpu={tel.get('gpu_temp_max_c')} C, P_in={tel.get('inlet_pressure_kpa')} kPa, "
                f"grounded in {target_sop}."
            )
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_step_5_ticket",
                        "name": "dispatch_mitigation_ticket",
                        "args": {
                            "rack_id": rack_id,
                            "action": ticket_action,
                            "severity": ticket_sev,
                            "rationale": rationale,
                        },
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        dedup: dict[str, dict[str, Any]] = {str(c["chunk_id"]): c for c in retrieved_chunks if "chunk_id" in c}
        ordered_chunks = [c for c in dedup.values() if c.get("sop_id") == target_sop] + [
            c for c in dedup.values() if c.get("sop_id") != target_sop
        ]
        chosen = ordered_chunks[:3]
        cits = [
            {
                "chunk_id": str(c["chunk_id"]),
                "sop_id": str(c["sop_id"]),
                "section": sec._section_code(str(c["section"])),
                "page_number": int(c["page_number"]),
                "quote_or_rule": re.sub(r"\s+", " ", str(c["content"])).strip()[:190],
            }
            for c in chosen
        ]
        c_primary = cits[0]["chunk_id"]
        c_secondary = cits[min(1, len(cits) - 1)]["chunk_id"]
        parts = [p.strip() for p in action_txt.split(";") if p.strip()]
        actions = [
            {
                "step_order": idx + 1,
                "target_subsystem": subsys if idx == 0 else ("GPU_CLUSTER" if subsys != "GPU_CLUSTER" else "CDU_HYDRAULIC"),
                "action": part if part.endswith(".") else f"{part}.",
                "safety_check": safety_txt,
                "citation_id": c_primary if idx == 0 else c_secondary,
            }
            for idx, part in enumerate(parts[:2])
        ]
        report_payload = {
            "incident_id": inc_id,
            "severity": severity,
            "primary_diagnosis": diagnosis,
            "reasoning_summary": (
                f"Multi-step agent verification on {rack_id} inspected 30-minute telemetry trends, "
                f"KS/PSI/CUSUM health, and {len(cits)} SOP clauses ({', '.join(c['chunk_id'] for c in cits)}). "
                f"Confirmed {diagnosis} at {severity} severity and dispatched mitigation ticket."
            ),
            "immediate_actions": actions,
            "prohibited_actions": prohib,
            "escalation_target": esc,
            "citations": cits,
            "confidence": 0.94,
        }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(report_payload)))])


def _extract_message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _build_fallback_report(
    ctx: IncidentContext,
    retrieved_chunks: list[RetrievedChunk],
    extra_flags: list[str],
) -> MitigationReport:
    """Synthesize a deterministic SOP-grounded report when the LLM hits max_iterations without final JSON."""
    tel = ctx.telemetry.model_dump()
    sig = ctx.signals.model_dump()
    diagnosis, severity, target_sop, subsys, action_txt, safety_txt, prohib, esc = _triage_rules(tel, sig)

    if retrieved_chunks:
        ordered = [c for c in retrieved_chunks if c.sop_id == target_sop] + [
            c for c in retrieved_chunks if c.sop_id != target_sop
        ]
        chosen = ordered[:2]
        cits = [
            SopCitation(
                chunk_id=c.chunk_id,
                sop_id=c.sop_id,
                section=sec._section_code(c.section),
                page_number=c.page_number,
                quote_or_rule=re.sub(r"\s+", " ", c.content).strip()[:180],
            )
            for c in chosen
        ]
        ref_id = cits[0].chunk_id
    else:
        cits = [
            SopCitation(
                chunk_id=f"{target_sop}-P1-C00",
                sop_id=target_sop,
                section="1.1",
                page_number=1,
                quote_or_rule=f"Fallback reference to {target_sop} after tool budget exhaustion.",
            )
        ]
        ref_id = cits[0].chunk_id

    first_action = action_txt.split(";")[0].strip()
    if not first_action.endswith("."):
        first_action += "."

    return MitigationReport(
        incident_id=ctx.incident_id,
        severity=severity,
        primary_diagnosis=diagnosis,
        reasoning_summary=(
            f"Agent completed bounded tool inspection on {ctx.telemetry.rack_id} "
            f"(gpu_temp_max_c={ctx.telemetry.gpu_temp_max_c} C, inlet_pressure_kpa={ctx.telemetry.inlet_pressure_kpa} kPa) "
            f"and synthesized {diagnosis} fallback guidance."
        ),
        immediate_actions=[
            MitigationAction(
                step_order=1,
                target_subsystem=subsys,
                action=first_action,
                safety_check=safety_txt,
                citation_id=ref_id,
            )
        ],
        prohibited_actions=prohib,
        escalation_target=esc,
        citations=cits,
        confidence=0.82,
        grounding_verified=bool(retrieved_chunks),
        security_flags=extra_flags,
    )


class SirkulyrAgent:
    """LangGraph-powered Agentic SRE Copilot with 4 operational tools, HITL guardrails, and MLflow tracing."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        offline_fallback: bool = False,
        max_iterations: int | None = None,
        timeout_seconds: float | None = None,
        enable_mlflow_tracing: bool = True,
        mlflow_experiment: str = "sirkulyr-agentic-copilot",
        ro_engine: Engine | None = None,
        agent_engine: Engine | None = None,
        embed_fn: Callable[[str], list[float]] | None = None,
        webhook_url: str | None = None,
        persist_db: bool = True,
    ) -> None:
        self.prompt_spec = load_agent_prompt_spec()
        self.max_iterations = max(1, int(max_iterations or cfg.agent_max_iterations()))
        self.timeout_seconds = float(timeout_seconds or cfg.agent_timeout_seconds())
        self.enable_mlflow_tracing = enable_mlflow_tracing
        self.offline_mode = offline_fallback
        self._ro_engine = ro_engine
        self._agent_engine = agent_engine
        self._embed_fn = embed_fn
        self._webhook_url = webhook_url
        self._persist_db = persist_db

        if enable_mlflow_tracing:
            mlflow.set_tracking_uri(cfg.tracking_uri())
            mlflow.set_experiment(experiment_name=mlflow_experiment)
            self.investigate = mlflow.trace(
                name="sirkulyr_agent_investigate",
                span_type=SpanType.AGENT,
            )(self._investigate)
        else:
            self.investigate = self._investigate

        if llm is not None:
            self.llm = llm
        elif offline_fallback:
            self.offline_mode = True
            self.llm = OfflineToolCallingAgentChatModel()
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = cfg.gemini_api_key(required=True)
            params = self.prompt_spec.get("model_params", {})
            extra = {"thinking_level": params["thinking_level"]} if params.get("thinking_level") else {}
            self.llm = ChatGoogleGenerativeAI(
                model=cfg.gemini_model_name(),
                google_api_key=api_key,
                temperature=float(params.get("temperature", 0.05)),
                max_output_tokens=int(params.get("max_output_tokens", 8192)),
                timeout=min(self.timeout_seconds, 30.0),
                max_retries=1,
                **extra,
            )

    def _investigate(self, ctx: IncidentContext) -> AgentInvestigationReport:
        t_start = time.perf_counter()

        # Pre-graph security screening: redact secrets and block prompt injection before LangGraph runs.
        inj = sec.detect_prompt_injection(ctx.operator_query, raise_on_block=True)
        safe_note = sec.redact_sensitive_data(inj.sanitized_text)

        span = mlflow.get_current_active_span() if self.enable_mlflow_tracing else None
        if span is not None:
            span.set_attributes(
                {
                    "incident_id": ctx.incident_id,
                    "rack_id": ctx.telemetry.rack_id,
                    "prompt_version": "v3",
                    "max_iterations": self.max_iterations,
                    "offline_mode": self.offline_mode,
                }
            )

        session = AgentToolSession()
        tools: list[BaseTool] = build_session_tools(
            session=session,
            ro_engine=self._ro_engine,
            agent_engine=self._agent_engine,
            embed_fn=self._embed_fn,
            webhook_url=self._webhook_url,
            persist_db=self._persist_db,
        )
        tools_by_name: dict[str, BaseTool] = {t.name: t for t in tools}
        llm_with_tools = self.llm.bind_tools(tools) if hasattr(self.llm, "bind_tools") else self.llm

        step_traces: list[AgentStepTrace] = []
        iteration_cap_hit = False

        def reasoner_node(state: AgentGraphState) -> dict[str, Any]:
            nonlocal iteration_cap_hit
            elapsed = time.perf_counter() - t_start
            if elapsed > self.timeout_seconds:
                iteration_cap_hit = True
                return {"messages": [AIMessage(content="")], "iterations": state["iterations"]}

            if state["iterations"] >= self.max_iterations:
                iteration_cap_hit = True
                closing_msg = HumanMessage(
                    content=(
                        "Maximum tool iteration budget reached. Do NOT call any more tools. "
                        "Emit the final MitigationReport JSON immediately using the SOP chunks already retrieved."
                    )
                )
                final_resp = self.llm.invoke(list(state["messages"]) + [closing_msg])
                if getattr(final_resp, "tool_calls", None):
                    final_resp = AIMessage(content=_extract_message_text(final_resp))
                return {"messages": [final_resp], "iterations": state["iterations"]}

            resp = llm_with_tools.invoke(state["messages"])
            return {"messages": [resp], "iterations": state["iterations"] + 1}

        def tools_node(state: AgentGraphState) -> dict[str, Any]:
            last = state["messages"][-1]
            tool_calls = getattr(last, "tool_calls", None) or []
            out_messages: list[ToolMessage] = []

            for tc in tool_calls:
                tc_name = str(tc.get("name", ""))
                tc_args = dict(tc.get("args") or {})
                tc_id = str(tc.get("id") or f"call_{len(step_traces) + 1}")
                step_num = len(step_traces) + 1
                t0 = time.perf_counter()

                target_tool = tools_by_name.get(tc_name)
                try:
                    if target_tool is None:
                        raise ValueError(f"Unknown tool '{tc_name}'.")
                    if self.enable_mlflow_tracing:
                        with mlflow.start_span(name=f"tool:{tc_name}", span_type=SpanType.TOOL) as t_span:
                            t_span.set_inputs(tc_args)
                            raw_result = target_tool.invoke(tc_args)
                            t_span.set_outputs({"summary": _summarize_observation(tc_name, raw_result)})
                    else:
                        raw_result = target_tool.invoke(tc_args)
                    serialized = json.dumps(raw_result)
                    obs_summary = _summarize_observation(tc_name, raw_result)
                except (ValidationError, ValueError, RuntimeError) as exc:
                    err_payload = {"error": f"{type(exc).__name__}: {exc}"}
                    serialized = json.dumps(err_payload)
                    obs_summary = f"validation_or_tool_error: {type(exc).__name__}"

                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                step_traces.append(
                    AgentStepTrace(
                        step_number=step_num,
                        tool_name=tc_name,
                        tool_args=tc_args,
                        observation_summary=obs_summary,
                        duration_ms=dur_ms,
                    )
                )
                out_messages.append(
                    ToolMessage(
                        content=serialized,
                        name=tc_name,
                        tool_call_id=tc_id,
                    )
                )
            return {"messages": out_messages}

        def should_continue(state: AgentGraphState) -> str:
            last = state["messages"][-1]
            if getattr(last, "tool_calls", None):
                return "tools"
            return END

        graph = StateGraph(AgentGraphState)
        graph.add_node("reasoner", reasoner_node)
        graph.add_node("tools", tools_node)
        graph.add_edge(START, "reasoner")
        graph.add_conditional_edges("reasoner", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "reasoner")
        compiled = graph.compile()

        human_body = self.prompt_spec["human_template"].format(
            fenced_telemetry_and_signals=sec.fence_telemetry_and_signals(ctx),
            fenced_operator_note=sec.fence_operator_note(safe_note),
        )
        initial_state: AgentGraphState = {
            "messages": [
                SystemMessage(content=self.prompt_spec["system_template"]),
                HumanMessage(content=human_body),
            ],
            "iterations": 0,
        }

        recursion_limit = self.max_iterations * 2 + 2
        final_state = compiled.invoke(initial_state, config={"recursion_limit": recursion_limit})

        all_chunks = list(session.retrieved_chunks.values())
        security_flags: list[str] = []
        if iteration_cap_hit:
            security_flags.append(f"agent_iteration_cap_reached:{self.max_iterations}")

        last_ai = next(
            (m for m in reversed(final_state["messages"]) if isinstance(m, AIMessage)),
            AIMessage(content=""),
        )
        raw_text = _extract_message_text(last_ai)

        try:
            parsed_json = _extract_json_object(raw_text)
            parsed_json.setdefault("incident_id", ctx.incident_id)
            report = MitigationReport.model_validate(parsed_json)
        except (ValueError, ValidationError, json.JSONDecodeError):
            security_flags.append("structured_synthesis_fallback_applied")
            report = _build_fallback_report(ctx, all_chunks, list(security_flags))

        audit = sec.verify_citations(report, all_chunks)
        if not audit.valid:
            security_flags.extend(audit.hallucinated_refs)

        merged_flags = list(dict.fromkeys([*report.security_flags, *security_flags]))
        final_report = report.model_copy(
            update={
                "incident_id": ctx.incident_id,
                "reasoning_summary": sec.redact_sensitive_data(report.reasoning_summary),
                "grounding_verified": audit.valid,
                "security_flags": merged_flags,
            }
        )

        ticket = session.dispatched_ticket
        if ticket is not None:
            cit_dicts = [c.model_dump() for c in final_report.citations]
            trace_dicts = [s.model_dump() for s in step_traces]
            if self._persist_db:
                persisted = update_ticket_audit_metadata(
                    ticket_id=ticket.ticket_id,
                    citations=cit_dicts,
                    tool_trace=trace_dicts,
                    agent_engine=self._agent_engine,
                )
                if persisted is not None:
                    ticket = persisted.model_copy(update={"webhook_triggered": ticket.webhook_triggered})
            else:
                ticket = ticket.model_copy(
                    update={"citations_json": cit_dicts, "tool_trace_json": trace_dicts}
                )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace_id = (
            (span.request_id if span is not None else mlflow.get_last_active_trace_id())
            if self.enable_mlflow_tracing
            else None
        )

        return AgentInvestigationReport(
            incident_id=ctx.incident_id,
            prompt_version="v3",
            offline_mode=self.offline_mode,
            mitigation_report=final_report,
            agent_trace=step_traces,
            dispatched_ticket=ticket,
            retrieved_chunks=all_chunks,
            citation_precision=round(audit.precision, 4),
            total_tool_calls=len(step_traces),
            total_latency_ms=total_ms,
            trace_id=trace_id,
        )


def build_multi_symptom_demo_incident() -> IncidentContext:
    """Multi-symptom scenario: stealth manifold micro-leak accompanied by rising GPU junction temperature."""
    return IncidentContext(
        incident_id="AGENT-DEMO-RACK005",
        operator_query=(
            "RACK-005 (NVIDIA HGX B200) shows manifold inlet pressure falling to 184.5 kPa (-2.4 kPa/min) "
            "while max GPU junction temperature climbed to 84.6 C under active training load. "
            "Verify rack history and statistical health, retrieve SOP guidance for both the hydraulic leak "
            "and GPU thermal protection, and dispatch the appropriate mitigation ticket."
        ),
        telemetry=TelemetrySnapshot(
            rack_id="RACK-005",
            gpu_model="NVIDIA HGX B200",
            rated_power_kw=90.0,
            supply_temp_c=32.1,
            return_temp_c=42.4,
            flow_lpm=98.5,
            pump_rpm=3090.0,
            pump_power_w=2060.0,
            pump_vibration_mm_s=1.86,
            inlet_pressure_kpa=184.5,
            outlet_pressure_kpa=107.0,
            gpu_temp_max_c=84.6,
            gpu_power_kw=83.5,
            ambient_temp_c=24.8,
            leak_sensor=False,
            gpu_temp_slope_5m=0.41,
            inlet_pressure_slope_5m=-2.4,
            flow_drop_pct_60m=18.2,
            thermal_resistance=0.39,
        ),
        signals=Phase2Signals(
            xgb_throttle_prob_15m=0.912,
            xgb_threshold=0.5362,
            top_shap_drivers=[
                "inlet_pressure_slope_5m (+1.42)",
                "flow_drop_pct_60m (+1.18)",
                "gpu_temp_max_c (+0.95)",
            ],
            lstm_recon_error=0.684,
            lstm_threshold=0.3044,
            cpp_hard_rule_flags=["RULE_LOW_PRESSURE"],
            cpp_heat_load_kw=64.9,
            cusum_alert="leak_inlet_pressure_negative_shift",
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Sirkulyr Phase 5.5 LangGraph Agentic SRE demo.")
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic tool-calling model instead of live Gemini API",
    )
    ap.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow trace export",
    )
    args = ap.parse_args()

    use_offline = args.offline or (cfg.gemini_api_key(required=False) is None)
    agent = SirkulyrAgent(
        offline_fallback=use_offline,
        enable_mlflow_tracing=not args.no_mlflow,
    )
    ctx = build_multi_symptom_demo_incident()
    result = agent.investigate(ctx)
    if not args.no_mlflow:
        mlflow.flush_trace_async_logging()

    print(
        f"\n=== Sirkulyr LangGraph Agent ({result.prompt_version}, offline={result.offline_mode}) ==="
    )
    print(f"Incident ID       : {result.incident_id}")
    print(f"MLflow Trace ID   : {result.trace_id}")
    print(f"Total Tool Calls  : {result.total_tool_calls} ({result.total_latency_ms:.1f} ms)")
    print(f"Citation Precision: {result.citation_precision:.2%}")
    print("\n--- Tool Execution Trace ---")
    for step in result.agent_trace:
        print(
            f"  [{step.step_number}] {step.tool_name} ({step.duration_ms:.1f} ms) "
            f"args={json.dumps(step.tool_args)} -> {step.observation_summary}"
        )
    if result.dispatched_ticket is not None:
        tk = result.dispatched_ticket
        print("\n--- Dispatched Operational Ticket ---")
        print(
            f"  ticket_id={tk.ticket_id} | rack={tk.rack_id} | action={tk.recommended_action} | "
            f"severity={tk.severity} | status={tk.status} | HITL={tk.requires_human_approval}"
        )
    print("\n--- Final Mitigation Report ---")
    print(result.mitigation_report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
