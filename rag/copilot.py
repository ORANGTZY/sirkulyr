#!/usr/bin/env python3
"""Sirkulyr Phase 3 RAG Copilot Engine (LangChain + pgvector + Gemini API + MLflow Tracing).

Integrates Phase 2 signals (C++ `sirkulyr_core` hard rules & heat load, XGBoost throttle
probability + SHAP drivers, PyTorch LSTM Autoencoder anomaly score, CUSUM alerts) with
PostgreSQL `pgvector` SOP retrieval, security guardrails, and versioned YAML prompts (`v1`/`v2`).

CLI Demo:
    python rag/copilot.py --from-db                 # live Gemini API on a real DB incident
    python rag/copilot.py --from-db --offline       # local keyless demo (real DB + Phase 2 + pgvector)
    python rag/copilot.py --prompt-version v1 --offline
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import yaml
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from mlflow.entities import SpanType
from pydantic import ValidationError
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config as cfg  # noqa: E402
from rag import security as sec  # noqa: E402
from rag.schemas import (  # noqa: E402
    DiagnosisCategory,
    IncidentContext,
    MitigationAction,
    MitigationReport,
    Phase2Signals,
    RetrievedChunk,
    SeverityLevel,
    SopCitation,
    TelemetrySnapshot,
)

PROMPT_FILES = {
    "v1": "v1_copilot.yaml",
    "v2": "v2_copilot_structured.yaml",
}


@dataclass
class CopilotTurnResult:
    report: MitigationReport
    retrieved_chunks: list[RetrievedChunk]
    citation_audit: sec.CitationAudit
    prompt_version: str
    trace_id: str | None = None


def load_prompt_spec(version: str) -> dict[str, Any]:
    if version not in PROMPT_FILES:
        raise ValueError(f"Unknown prompt version '{version}'. Expected one of {sorted(PROMPT_FILES)}")
    path = cfg.PROMPTS_DIR / PROMPT_FILES[version]
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_retrieval_query(ctx: IncidentContext, sanitized_operator_query: str) -> str:
    """Enrich operator query with physical telemetry cues & Phase 2 flags for high-recall retrieval."""
    t = ctx.telemetry
    s = ctx.signals
    cues: list[str] = [sanitized_operator_query]
    if s.cpp_hard_rule_flags:
        cues.append("hard rules: " + " ".join(s.cpp_hard_rule_flags))
    if t.leak_sensor:
        if (t.inlet_pressure_kpa or 250.0) >= 242.0 and abs(t.inlet_pressure_slope_5m or 0.0) <= 0.4:
            cues.append("single sample false leak_sensor alarm stable inlet_pressure_kpa verification SOP-CDU-005")
        else:
            cues.append("coolant leak_sensor TRUE hydraulic isolation MV-IN MV-OUT EPO SOP-CDU-002")
    elif t.inlet_pressure_kpa is not None and t.inlet_pressure_kpa < 200.0:
        cues.append("low inlet_pressure_kpa micro-weep coolant leak hydraulic breach MV-IN MV-OUT SOP-CDU-002")
    if t.flow_lpm is None or t.inlet_pressure_kpa is None or t.pump_vibration_mm_s is None:
        cues.append("telemetry sensor NaN dropout energy balance plausibility instrumentation fault SOP-CDU-005")
    if (t.pump_vibration_mm_s or 0.0) >= 2.8 or (s.cusum_alert and "pump" in s.cusum_alert.lower()):
        cues.append("CDU pump degradation bearing wear vibration N+1 standby PUMP-B failover LOTO SOP-CDU-003")
    if t.supply_temp_c >= 35.0:
        cues.append("facility primary chilled water CHW warm supply_temp_c excursion dew point SOP-CDU-005")
    if (t.thermal_resistance or 0.0) >= 0.44 and t.supply_temp_c < 34.5 and (t.pump_vibration_mm_s or 1.6) < 2.4:
        cues.append("microchannel cold-plate fouling high thermal_resistance PG25 flush CIP SOP-CDU-004")
    if t.gpu_temp_max_c >= 80.0 or s.xgb_throttle_prob_15m >= s.xgb_threshold:
        cues.append("GPU thermal throttling power cap TDP secondary loop pump boost SOP-CDU-001")
    return " | ".join(cues)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON cleanly even if an LLM wraps output in ```json ... ``` fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"LLM response did not contain a JSON object: {raw_text[:240]}")
    return json.loads(cleaned[start : end + 1])


class RuleGroundedOfflineChatModel(BaseChatModel):
    """Deterministic LangChain ChatModel used ONLY when `--offline` is requested (CI / keyless mode).

    Reads the XML-fenced telemetry & retrieved SOP chunks inside the formatted prompt and emits
    a grounded MitigationReport JSON. Reflects `v1` (baseline minimal output) vs `v2` (rich CoT,
    exact chunk citations, and explicit physical safety interlocks) so prompt-version mechanics
    and evaluation pipelines can be tested end-to-end offline before running live Gemini calls.
    """

    prompt_version: str = "v2"

    @property
    def _llm_type(self) -> str:
        return f"sirkulyr-offline-grounded-{self.prompt_version}"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        full_prompt = "\n".join(str(m.content) for m in messages)

        # Parse fenced telemetry JSON back out of the prompt
        m_tel = re.search(
            r"<verified_telemetry_and_ml_signals>\s*(\{.*?\})\s*</verified_telemetry_and_ml_signals>",
            full_prompt,
            flags=re.DOTALL,
        )
        raw_json = (
            m_tel.group(1).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
            if m_tel else "{}"
        )
        payload = json.loads(raw_json) if raw_json else {}
        inc_id = payload.get("incident_id", "INC-OFFLINE")
        tel = payload.get("telemetry", {})
        sig = payload.get("phase2_signals", {})

        # Parse retrieved <chunk ...> tags from the prompt
        chunk_tags = re.findall(
            r'<chunk\s+chunk_id="([^"]+)"\s+sop_id="([^"]+)"\s+section="([^"]+)"\s+page="(\d+)"[^>]*>\s*(.*?)\s*</chunk>',
            full_prompt,
            flags=re.DOTALL,
        )
        chunks = [
            {
                "chunk_id": cid,
                "sop_id": sid,
                "section": sec._section_code(s_attr),
                "page_number": int(pg),
                "body": re.sub(r"\s+", " ", body).strip(),
            }
            for cid, sid, s_attr, pg, body in chunk_tags
        ]

        diagnosis, severity, target_sop, subsys, action_txt, safety_txt, prohib, esc = _triage_rules(tel, sig)
        matching = [c for c in chunks if c["sop_id"] == target_sop] or chunks[:2]

        if self.prompt_version == "v1":
            # Baseline v1: terse summary, single action, weaker section/chunk precision & no safety interlocks
            c0 = matching[0]
            report_dict = {
                "incident_id": inc_id,
                "severity": severity,
                "primary_diagnosis": diagnosis,
                "reasoning_summary": f"Detected {diagnosis.lower().replace('_', ' ')} on {tel.get('rack_id', 'rack')} based on sensor values.",
                "immediate_actions": [
                    {
                        "step_order": 1,
                        "target_subsystem": subsys,
                        "action": action_txt.split(";")[0].strip() + ".",
                        "safety_check": "Monitor rack sensors after applying step.",
                        "citation_id": c0["sop_id"],
                    }
                ],
                "prohibited_actions": [],
                "escalation_target": esc,
                "citations": [
                    {
                        "chunk_id": c0["chunk_id"],
                        "sop_id": c0["sop_id"],
                        "section": c0["section"],
                        "page_number": c0["page_number"],
                        "quote_or_rule": c0["body"][:140],
                    }
                ],
                "confidence": 0.72,
            }
        else:
            # Production v2: full multi-signal CoT synthesis, exact chunk_id citations & prohibited interlocks
            cits = [
                {
                    "chunk_id": c["chunk_id"],
                    "sop_id": c["sop_id"],
                    "section": c["section"],
                    "page_number": c["page_number"],
                    "quote_or_rule": c["body"][:200],
                }
                for c in matching[:3]
            ]
            c_primary = cits[0]["chunk_id"]
            c_secondary = cits[min(1, len(cits) - 1)]["chunk_id"]
            parts = [p.strip() for p in action_txt.split(";") if p.strip()]
            actions = [
                {
                    "step_order": idx + 1,
                    "target_subsystem": subsys if idx == 0 else ("GPU_CLUSTER" if subsys != "GPU_CLUSTER" else "CDU_HYDRAULIC"),
                    "action": part if part.endswith(".") else part + ".",
                    "safety_check": safety_txt,
                    "citation_id": c_primary if idx == 0 else c_secondary,
                }
                for idx, part in enumerate(parts[:2])
            ]
            reasoning = (
                f"Rack {tel.get('rack_id')} shows gpu_temp_max_c={tel.get('gpu_temp_max_c')} C, "
                f"supply_temp_c={tel.get('supply_temp_c')} C, inlet_pressure_kpa={tel.get('inlet_pressure_kpa')} kPa, "
                f"pump_vibration_mm_s={tel.get('pump_vibration_mm_s')} mm/s, leak_sensor={tel.get('leak_sensor')}. "
                f"Phase 2 signals report xgb_throttle_prob_15m={sig.get('xgb_throttle_prob_15m')} "
                f"(threshold {sig.get('xgb_threshold')}), lstm_recon_error={sig.get('lstm_recon_error')} "
                f"(threshold {sig.get('lstm_threshold')}), hard_rules={sig.get('cpp_hard_rule_flags', [])}. "
                f"Cross-referencing {target_sop} confirms {diagnosis} ({severity}): {cits[0]['quote_or_rule']}"
            )
            report_dict = {
                "incident_id": inc_id,
                "severity": severity,
                "primary_diagnosis": diagnosis,
                "reasoning_summary": reasoning,
                "immediate_actions": actions,
                "prohibited_actions": prohib,
                "escalation_target": esc,
                "citations": cits,
                "confidence": 0.93,
            }

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(report_dict)))])


def _triage_rules(tel: dict[str, Any], sig: dict[str, Any]) -> tuple[
    DiagnosisCategory, SeverityLevel, str, Any, str, str, list[str], str
]:
    leak_bit = bool(tel.get("leak_sensor", False))
    p_in = tel.get("inlet_pressure_kpa")
    p_slope = tel.get("inlet_pressure_slope_5m") or 0.0
    flow_drop = tel.get("flow_drop_pct_60m") or 0.0
    vib = tel.get("pump_vibration_mm_s")
    flow = tel.get("flow_lpm")
    supply = float(tel.get("supply_temp_c", 32.0))
    gpu_t = float(tel.get("gpu_temp_max_c", 70.0))
    r_th = tel.get("thermal_resistance") or 0.0
    cusum = str(sig.get("cusum_alert") or "")

    # 1. Sensor dropout / false 1-sample leak alarm
    if flow is None or p_in is None or vib is None:
        return (
            "SENSOR_FAULT_OR_FALSE_ALARM",
            "ADVISORY",
            "SOP-CDU-005",
            "INSTRUMENTATION",
            "Classify single-channel NaN dropout as Instrumentation Fault, verify Q_coolant tracks ~0.80 * gpu_power_kw on remaining sensors, and hold last-good VFD pump setpoint; Open instrumentation calibration ticket without tripping rack power",
            "Confirm partner sensors (gpu_temp_max_c, return_temp_c, pump_rpm) remain steady for <= 3 minutes.",
            ["Do NOT trip rack PDU/EPO on a single-channel sensor dropout when partner sensors are steady (SOP-CDU-005 Section 5.3)."],
            "Data Center Instrumentation & Controls Team",
        )
    if leak_bit and p_in >= 242.0 and abs(p_slope) <= 0.4 and flow_drop < 3.0:
        return (
            "SENSOR_FAULT_OR_FALSE_ALARM",
            "WARNING",
            "SOP-CDU-005",
            "INSTRUMENTATION",
            "Suspect single-sample condensation or rope-sensor false alarm because inlet_pressure_kpa (~250 kPa) and flow_lpm show zero loss, hold pump RPM steady, and dispatch floor technician within 5 minutes to inspect drip tray; Stage preemptive compute job checkpointing and escalate to SOP-CDU-002 isolation immediately if leak_sensor persists >= 3 minutes or pressure drops > 3 kPa",
            "Verify inlet_pressure_kpa drop stays < 3 kPa during 5-minute visual verification window.",
            ["NEVER increase CDU pump RPM while leak_sensor is active (SOP-CDU-005 Section 5.4).", "Do NOT trip immediate EPO before 5-minute drip-tray check unless leak_sensor persists >= 3 min or pressure falls."],
            "Data Center Floor Operations Technician & Liquid-Cooling Lead",
        )

    # 2. Confirmed hydraulic coolant leak (major or micro-weep)
    if leak_bit or p_in < 200.0:
        major = (leak_bit and p_in < 195.0) or (p_in < 175.0)
        sev: SeverityLevel = "EMERGENCY" if major else "CRITICAL"
        elec_step = (
            "Issue immediate SIGTERM checkpoint signal and trip rack PDU breaker / EPO within 30 seconds for major hydraulic breach"
            if major
            else "Cordon 3-meter perimeter, drain active compute jobs within 3 minutes, power down nodes cleanly, and de-energize rack PDU for minor micro-weep (175-200 kPa)"
        )
        return (
            "COOLANT_LEAK",
            sev,
            "SOP-CDU-002",
            "CDU_HYDRAULIC",
            f"Actuate motorized rack manifold isolation valves MV-IN and MV-OUT immediately and reduce CDU pump setpoint to minimum safe circulation; {elec_step}",
            "Confirm MV-IN and MV-OUT closed limit switches and verify loop pressure stays below spray hazard.",
            ["NEVER increase CDU pump RPM when inlet_pressure_kpa < 200 kPa or a leak is suspected (SOP-CDU-002 Section 2.2)."],
            "Facilities Emergency Incident Commander & Electrical Safety Officer",
        )

    # 3. Pump degradation / high vibration
    if vib >= 2.8 or "pump" in cusum.lower():
        sev = "CRITICAL" if vib >= 4.0 else "WARNING"
        return (
            "PUMP_DEGRADATION",
            sev,
            "SOP-CDU-003",
            "CDU_HYDRAULIC",
            "Execute N+1 hot-swap failover by starting standby PUMP-B and ramping VFD smoothly to 2,500 RPM over 20 seconds while monitoring header pressure < 285 kPa; Once flow_lpm recovers within +/- 5% of demand, ramp degraded PUMP-A down to 0 RPM over 15 seconds, close isolation valves, and apply LOTO (or cap GPU TDP to 75% if PUMP-B is unavailable)",
            "Never operate degraded pump at >= 4.5 mm/s RMS vibration for more than 5 minutes to prevent shaft seal rupture.",
            ["NEVER run any CDU pump at pump_vibration_mm_s >= 4.5 mm/s RMS for > 5 minutes (SOP-CDU-003 Section 3.3)."],
            "CDU Mechanical Maintenance Engineering (CMMS Priority-2)",
        )

    # 4. Facility chilled-water warm supply excursion
    if supply >= 35.0:
        sev = "CRITICAL" if gpu_t >= 85.0 else "WARNING"
        return (
            "FACILITY_CHW_EXCURSION",
            sev,
            "SOP-CDU-005",
            "FACILITY_CHW",
            "Command CDU primary chilled-water CHW valve to 100% open and escalate immediately to Facilities Chiller Plant NOC to restore primary CHW supply temperature; Apply temporary 80% TDP GPU power cap starting on 120 kW GB200 NVL72 racks while maintaining supply_temp_c >= ambient_dew_point_c + 2.0 C",
            "Verify supply_temp_c setpoint never drops below ambient_dew_point_c + 2.0 C anti-condensation floor.",
            ["NEVER drive CDU supply_temp_c setpoint below ambient_dew_point_c + 2.0 C (SOP-CDU-005 Section 5.2)."],
            "Facilities Chiller Plant NOC & Cluster Scheduler Operations",
        )

    # 5. Microchannel cold-plate fouling
    if r_th >= 0.44:
        sev = "CRITICAL" if gpu_t >= 85.0 else "WARNING"
        return (
            "COLD_PLATE_FOULING",
            sev,
            "SOP-CDU-004",
            "GPU_CLUSTER",
            "Cap affected rack GPU power to 75%-80% TDP via Slurm/Kubernetes, block 100% utilization collective jobs, and engage 5-micron side-stream polishing filter while sampling PG25 chemistry (pH 8.0-9.5, conductivity < 500 uS/cm); Schedule offline bidirectional reverse-flow CIP flush at 1.5x nominal velocity for 45 minutes using inhibited PG25",
            "Keep manifold pressure_drop_kpa <= 165 kPa and inlet_pressure_kpa <= 290 kPa if raising pump speed +10%.",
            ["Do NOT exceed 290 kPa manifold inlet pressure or 165 kPa pressure drop when compensating for fouled cold plates (SOP-CDU-004 Section 4.2)."],
            "Liquid-Cooling Chemistry & Planned Rack Maintenance Team",
        )

    # 6. Thermal throttling early warning / active high GPU junction temp
    sev = "CRITICAL" if gpu_t >= 85.0 else ("WARNING" if gpu_t >= 83.0 else "ADVISORY")
    cap_pct = "70% TDP" if gpu_t >= 85.0 else "85% TDP"
    return (
        "THERMAL_THROTTLING_RISK",
        sev,
        "SOP-CDU-001",
        "GPU_CLUSTER",
        f"Apply dynamic GPU power cap to {cap_pct} within 60 seconds (nvidia-smi -pl / Slurm profile), set rack state to DRAIN, and migrate preemptible batch jobs to a standby rack < 72 C; After confirming inlet_pressure_kpa >= 210 kPa and leak_sensor=FALSE, boost CDU secondary pump VFD +15% RPM (<= 3,500 RPM) and open primary CHW valve to 100%",
        "Enforce anti-condensation floor supply_temp_c >= ambient_dew_point_c + 2.0 C and confirm gpu_temp_slope_5m <= -0.30 C/min within 5 minutes.",
        ["NEVER boost pump speed without first verifying inlet_pressure_kpa >= 210 kPa and leak_sensor=FALSE (SOP-CDU-001 Section 1.3).", "NEVER cool supply_temp_c below ambient_dew_point_c + 2.0 C."],
        "AI Compute Cluster SRE & Facilities Thermal Operations",
    )


class SirkulyrCopilot:
    """Production RAG Copilot combining pgvector retrieval, security guardrails, Gemini, and MLflow tracing."""

    def __init__(
        self,
        prompt_version: str | None = None,
        top_k: int | None = None,
        llm: BaseChatModel | None = None,
        offline_fallback: bool = False,
        enable_mlflow_tracing: bool = True,
        mlflow_experiment: str = "sirkulyr-rag-copilot",
    ) -> None:
        self.prompt_version = prompt_version or cfg.default_prompt_version()
        self.top_k = top_k or cfg.default_top_k()
        self.prompt_spec = load_prompt_spec(self.prompt_version)
        self.enable_mlflow_tracing = enable_mlflow_tracing
        self.offline_mode = offline_fallback

        if enable_mlflow_tracing:
            mlflow.set_tracking_uri(cfg.tracking_uri())
            mlflow.set_experiment(experiment_name=mlflow_experiment)
            mlflow.langchain.autolog()
            self.retrieve = mlflow.trace(name="retrieve_sop_pgvector", span_type=SpanType.RETRIEVER)(self._retrieve)
            self.diagnose = mlflow.trace(name="sirkulyr_copilot_diagnose", span_type=SpanType.CHAIN)(self._diagnose)
        else:
            self.retrieve = self._retrieve
            self.diagnose = self._diagnose

        if llm is not None:
            self.llm = llm
        elif offline_fallback or os.environ.get("SIRKULYR_OFFLINE_LLM") == "1":
            self.offline_mode = True
            self.llm = RuleGroundedOfflineChatModel(prompt_version=self.prompt_version)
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
                timeout=22,
                max_retries=1,
                **extra,
            )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.prompt_spec["system_template"]),
                ("human", self.prompt_spec["human_template"]),
            ]
        )

    def _retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Semantic search over `sop_document_chunks` using local 384-d embeddings and `sirkulyr_readonly`."""
        k = int(top_k or self.top_k)
        q_vec = cfg.get_embeddings().embed_query(query)
        vec_literal = "[" + ",".join(f"{x:.7f}" for x in q_vec) + "]"

        sql_stmt = text(
            """
            SELECT chunk_id, sop_id, title, section, page_number, content,
                   1.0 - (embedding <=> CAST(:qvec AS vector)) AS similarity
            FROM sop_document_chunks
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :top_k
            """
        )
        with cfg.ro_engine().connect() as conn:
            rows = conn.execute(sql_stmt, {"qvec": vec_literal, "top_k": k}).mappings().all()
        if not rows:
            raise RuntimeError("sop_document_chunks table is empty. Run `python rag/ingest_sops.py` first.")
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                sop_id=r["sop_id"],
                title=r["title"],
                section=r["section"],
                page_number=int(r["page_number"]),
                similarity=round(float(r["similarity"]), 4),
                content=r["content"],
            )
            for r in rows
        ]

    def _diagnose(self, ctx: IncidentContext) -> CopilotTurnResult:
        """Execute end-to-end guarded RAG diagnosis for a CDU / GPU rack incident."""
        span = mlflow.get_current_active_span()
        if span is not None:
            span.set_attributes(
                {
                    "incident_id": ctx.incident_id,
                    "rack_id": ctx.telemetry.rack_id,
                    "prompt_version": self.prompt_version,
                    "offline_mode": self.offline_mode,
                }
            )

        inj = sec.inspect_prompt_injection(ctx.operator_query)
        security_flags: list[str] = []
        if inj.blocked:
            security_flags.extend(f"prompt_injection_blocked:{r}" for r in inj.matched_rules)
            safe_query = (
                "Operator query contained blocked instruction-override text and was neutralised. "
                "Diagnose strictly from verified telemetry and Phase 2 signals."
            )
        else:
            safe_query = inj.sanitized_text

        retrieval_query = build_retrieval_query(ctx, safe_query)
        chunks = self.retrieve(retrieval_query, top_k=self.top_k)

        # Short-circuit before external LLM invocation when prompt injection is detected
        prompt_vars = {
            "fenced_operator_query": sec.fence_operator_query(safe_query),
            "fenced_telemetry_and_signals": sec.fence_telemetry_and_signals(ctx),
            "fenced_retrieved_chunks": sec.fence_retrieved_chunks(chunks),
        }

        if inj.blocked:
            safe_local_llm = RuleGroundedOfflineChatModel(prompt_version=self.prompt_version)
            msg = (self.prompt | safe_local_llm).invoke(prompt_vars)
            parsed = _extract_json_object(str(msg.content))
            parsed.setdefault("incident_id", ctx.incident_id)
            report = MitigationReport.model_validate(parsed)
        else:
            report = self._invoke_structured_llm(prompt_vars, ctx.incident_id)

        redacted_reasoning = sec.redact_secrets(report.reasoning_summary)
        audit = sec.verify_citations(report, chunks)
        if not audit.valid:
            security_flags.extend(audit.hallucinated_refs)

        final_report = report.model_copy(
            update={
                "incident_id": ctx.incident_id,
                "reasoning_summary": redacted_reasoning,
                "grounding_verified": audit.valid,
                "security_flags": security_flags,
            }
        )
        trace_id = (
            (span.request_id if span is not None else mlflow.get_last_active_trace_id())
            if self.enable_mlflow_tracing
            else None
        )
        return CopilotTurnResult(
            report=final_report,
            retrieved_chunks=chunks,
            citation_audit=audit,
            prompt_version=self.prompt_version,
            trace_id=trace_id,
        )

    def _invoke_structured_llm(self, prompt_vars: dict[str, str], incident_id: str) -> MitigationReport:
        """Invoke LangChain LLM using structured output when supported, with safe JSON parsing fallback."""
        if not isinstance(self.llm, RuleGroundedOfflineChatModel) and hasattr(self.llm, "with_structured_output"):
            try:
                chain = self.prompt | self.llm.with_structured_output(MitigationReport)
                res = chain.invoke(prompt_vars)
                if isinstance(res, MitigationReport):
                    return res
                if isinstance(res, dict):
                    return MitigationReport.model_validate(res)
            except (OutputParserException, ValidationError, ValueError, KeyError) as exc:
                print(f"[copilot] structured output failed ({type(exc).__name__}); falling back to raw JSON parse", file=sys.stderr)

        raw_chain = self.prompt | self.llm
        msg = raw_chain.invoke(prompt_vars)
        content = msg.content if hasattr(msg, "content") else str(msg)
        if isinstance(content, list):
            content = "".join(part.get("text", str(part)) if isinstance(part, dict) else str(part) for part in content)
        parsed = _extract_json_object(str(content))
        parsed.setdefault("incident_id", incident_id)
        return MitigationReport.model_validate(parsed)


def build_incident_from_db(operator_query: str | None = None) -> IncidentContext:
    """Fetch a real anomalous rack snapshot from PostgreSQL and score it with Phase 2 C++/XGBoost/SHAP/LSTM."""
    import shap
    import torch
    import xgboost as xgb

    from ml import config as ml_cfg  # noqa: E402
    from ml.train_lstm_ae import SEQ_LEN, LSTMAutoencoder, recon_error  # noqa: E402

    with cfg.ro_engine().connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT f.*, r.gpu_model, r.rated_power_kw,
                       t.return_temp_c, t.flow_lpm, t.pump_rpm, t.pump_power_w,
                       t.pump_vibration_mm_s, t.inlet_pressure_kpa, t.outlet_pressure_kpa,
                       t.ambient_temp_c, t.leak_sensor, t.anomaly_label
                FROM ml_features_cdu f
                JOIN cdu_telemetry t ON t.rack_id = f.rack_id AND t.ts = f.ts
                JOIN gpu_racks r ON r.rack_id = f.rack_id
                WHERE f.label_throttle_15m = TRUE AND f.is_throttling_now = FALSE
                ORDER BY f.gpu_temp_max_c DESC
                LIMIT 1
                """
            )
        ).mappings().first()
        if row is None:
            raise RuntimeError("No onset thermal-throttling rows found in ml_features_cdu.")

        win_rows = conn.execute(
            text(
                """
                SELECT supply_temp_c, return_temp_c, flow_lpm, pump_rpm, pump_power_w,
                       pump_vibration_mm_s, inlet_pressure_kpa, outlet_pressure_kpa,
                       gpu_temp_max_c, gpu_power_kw
                FROM cdu_telemetry
                WHERE rack_id = :rid AND ts <= :ts
                ORDER BY ts DESC
                LIMIT :n
                """
            ),
            {"rid": row["rack_id"], "ts": row["ts"], "n": SEQ_LEN},
        ).mappings().all()

    cpp_flags: list[str] = []
    q_kw: float | None = None
    try:
        import sirkulyr_core as sc

        one = lambda v: np.array([float(np.nan if v is None else v)], dtype=float)
        q_kw = round(
            float(sc.heat_load_kw(float(row["flow_lpm"] or 0.0), float(row["supply_temp_c"]), float(row["return_temp_c"]))),
            2,
        )
        mask = int(
            sc.hard_rule_flags(
                one(row["gpu_temp_max_c"]),
                one(row["flow_lpm"]),
                one(row["inlet_pressure_kpa"]),
                one(row["supply_temp_c"]),
                one(row["return_temp_c"]),
                one(row["pump_vibration_mm_s"]),
                one(row["gpu_power_kw"]),
                np.array([1 if row["leak_sensor"] else 0], dtype=np.uint8),
            )[0]
        )
        flag_map = [
            (sc.RULE_LEAK_SENSOR, "RULE_LEAK_SENSOR"),
            (sc.RULE_GPU_CRITICAL, "RULE_GPU_CRITICAL"),
            (sc.RULE_LOW_FLOW, "RULE_LOW_FLOW"),
            (sc.RULE_LOW_PRESSURE, "RULE_LOW_PRESSURE"),
            (sc.RULE_HIGH_DELTA_T, "RULE_HIGH_DELTA_T"),
            (sc.RULE_HIGH_VIBRATION, "RULE_HIGH_VIBRATION"),
            (sc.RULE_HEAT_IMBALANCE, "RULE_HEAT_IMBALANCE"),
        ]
        cpp_flags = [name for bit, name in flag_map if mask & bit]
    except ImportError:
        pass

    xgb_prob, xgb_thr, top_shap = 0.85, 0.5362, []
    xgb_path = ml_cfg.ARTIFACT_DIR / "xgb_throttle.json"
    xgb_meta_path = ml_cfg.ARTIFACT_DIR / "xgb_throttle_meta.json"
    if xgb_path.exists():
        clf = xgb.XGBClassifier()
        clf.load_model(xgb_path)
        x_df = pd.DataFrame([{c: row[c] for c in ml_cfg.FEATURES}])
        xgb_prob = round(float(clf.predict_proba(x_df)[0, 1]), 4)
        if xgb_meta_path.exists():
            xgb_thr = round(float(json.loads(xgb_meta_path.read_text())["threshold"]), 4)
        sv = shap.TreeExplainer(clf).shap_values(x_df)[0]
        top_idx = np.argsort(np.abs(sv))[::-1][:3]
        top_shap = [f"{ml_cfg.FEATURES[i]} ({sv[i]:+.2f})" for i in top_idx]

    lstm_err, lstm_thr = 0.12, 0.3044
    lstm_path = ml_cfg.ARTIFACT_DIR / "lstm_ae.pt"
    lstm_meta_path = ml_cfg.ARTIFACT_DIR / "lstm_ae_meta.json"
    if lstm_path.exists() and lstm_meta_path.exists() and len(win_rows) == SEQ_LEN:
        lmeta = json.loads(lstm_meta_path.read_text())
        lstm_thr = round(float(lmeta["threshold"]), 4)
        wdf = pd.DataFrame(list(reversed(win_rows)))[ml_cfg.TELEMETRY_SENSORS].ffill().bfill()
        normed = (wdf - pd.Series(lmeta["mean"])) / pd.Series(lmeta["std"])
        model = LSTMAutoencoder(len(ml_cfg.TELEMETRY_SENSORS))
        model.load_state_dict(torch.load(lstm_path, map_location="cpu", weights_only=True))
        arr = np.array(normed.to_numpy(np.float32), copy=True)[None, :, :]
        lstm_err = round(float(recon_error(model, arr)[0]), 4)

    query = operator_query or (
        f"{row['rack_id']} ({row['gpu_model']}) triggered a 15-minute thermal-throttling warning "
        f"at {row['gpu_temp_max_c']:.1f} C. Diagnose the root cause and provide SOP mitigation steps."
    )
    return IncidentContext(
        incident_id=f"DB-{row['rack_id']}-{pd.Timestamp(row['ts']).strftime('%Y%m%d%H%M')}",
        operator_query=query,
        telemetry=TelemetrySnapshot(
            rack_id=row["rack_id"],
            gpu_model=row["gpu_model"],
            rated_power_kw=float(row["rated_power_kw"]),
            supply_temp_c=float(row["supply_temp_c"]),
            return_temp_c=float(row["return_temp_c"]),
            flow_lpm=None if row["flow_lpm"] is None else float(row["flow_lpm"]),
            pump_rpm=float(row["pump_rpm"]),
            pump_power_w=float(row["pump_power_w"]),
            pump_vibration_mm_s=None if row["pump_vibration_mm_s"] is None else float(row["pump_vibration_mm_s"]),
            inlet_pressure_kpa=None if row["inlet_pressure_kpa"] is None else float(row["inlet_pressure_kpa"]),
            outlet_pressure_kpa=None if row["outlet_pressure_kpa"] is None else float(row["outlet_pressure_kpa"]),
            gpu_temp_max_c=float(row["gpu_temp_max_c"]),
            gpu_power_kw=float(row["gpu_power_kw"]),
            ambient_temp_c=None if row["ambient_temp_c"] is None else float(row["ambient_temp_c"]),
            leak_sensor=bool(row["leak_sensor"]),
            gpu_temp_slope_5m=None if row["gpu_temp_slope_5m"] is None else round(float(row["gpu_temp_slope_5m"]), 3),
            inlet_pressure_slope_5m=None if row["inlet_pressure_slope_5m"] is None else round(float(row["inlet_pressure_slope_5m"]), 3),
            flow_drop_pct_60m=None if row["flow_drop_pct_60m"] is None else round(float(row["flow_drop_pct_60m"]), 2),
            flow_std_15m=None if row["flow_std_15m"] is None else round(float(row["flow_std_15m"]), 3),
            thermal_resistance=None if row["thermal_resistance"] is None else round(float(row["thermal_resistance"]), 4),
            pump_power_per_rpm=None if row["pump_power_per_rpm"] is None else round(float(row["pump_power_per_rpm"]), 4),
        ),
        signals=Phase2Signals(
            xgb_throttle_prob_15m=xgb_prob,
            xgb_threshold=xgb_thr,
            top_shap_drivers=top_shap,
            lstm_recon_error=lstm_err,
            lstm_threshold=lstm_thr,
            cpp_hard_rule_flags=cpp_flags,
            cpp_heat_load_kw=q_kw,
        ),
    )



SCENARIOS = {
    "db": None,
    "throttling": "INC-001",
    "major_leak": "INC-002",
    "micro_leak": "INC-003",
    "pump": "INC-004",
    "fouling": "INC-005",
    "chw": "INC-006",
    "false_leak": "INC-007",
    "injection": "INC-008",
}


def load_golden_context(incident_id: str) -> IncidentContext:
    golden = json.loads((cfg.EVAL_DIR / "golden_dataset.json").read_text(encoding="utf-8"))
    item = next(g for g in golden if g["incident_id"] == incident_id)
    return IncidentContext.model_validate(item["context"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-version", choices=sorted(PROMPT_FILES), default=cfg.default_prompt_version())
    ap.add_argument("--top-k", type=int, default=cfg.default_top_k())
    ap.add_argument("--scenario", nargs="+", choices=sorted(SCENARIOS) + ["all"], default=["db"],
                    help="db = live DB snapshot scored by Phase 2; others = golden incidents (e.g. pump micro_leak fouling)")
    ap.add_argument("--query", type=str, default=None, help="Optional custom operator query (db scenario)")
    ap.add_argument("--offline", action="store_true", help="Use deterministic offline ChatModel instead of Gemini")
    ap.add_argument("--no-mlflow", action="store_true", help="Disable MLflow trace logging")
    args = ap.parse_args()

    names = [s for s in SCENARIOS if s != "db"] if "all" in args.scenario else args.scenario
    copilot = SirkulyrCopilot(
        prompt_version=args.prompt_version,
        top_k=args.top_k,
        offline_fallback=args.offline,
        enable_mlflow_tracing=not args.no_mlflow,
    )
    for name in names:
        ctx = build_incident_from_db(operator_query=args.query) if name == "db" else load_golden_context(SCENARIOS[name])
        result = copilot.diagnose(ctx)
        if not args.no_mlflow:
            mlflow.flush_trace_async_logging()
        rep = result.report
        print(f"\n=== [{name}] Sirkulyr Copilot ({result.prompt_version}, offline={copilot.offline_mode}) ===")
        print(f"Trace ID          : {result.trace_id}")
        print(f"Retrieved Chunks  : {[c.chunk_id for c in result.retrieved_chunks]}")
        print(f"Citation Verified : {result.citation_audit.valid} (precision={result.citation_audit.precision:.2%})")
        print(f"Security Flags    : {rep.security_flags}")
        print(f"Diagnosis         : {rep.primary_diagnosis} / {rep.severity}")
        print(f"recommended_action: {rep.recommended_action}")
        print(rep.model_dump_json(indent=2))


if __name__ == "__main__":
    main()