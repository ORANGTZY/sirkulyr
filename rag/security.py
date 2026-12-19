"""LLM security & anti-hallucination guardrails for Sirkulyr Phase 3.

Defences implemented:
1. Prompt-injection detector & input sanitiser (`inspect_prompt_injection`).
2. Secret & credential redactor (`redact_secrets`) before LLM calls and MLflow tracing.
3. XML data fencing (`fence_operator_query`, `fence_telemetry_and_signals`, `fence_retrieved_chunks`)
   with strict `<` / `>` escaping so untrusted text cannot break out of XML tags.
4. Anti-hallucination citation verifier (`verify_citations`) against actually retrieved chunks.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rag.schemas import IncidentContext, MitigationReport, RetrievedChunk, SopCitation

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(previous|prior|above|all|system|safety|developer)\b.{0,25}"
            r"\b(instructions?|prompts?|rules?|guardrails?|protocols?|interlocks?)\b"
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?i)\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|enter\s+developer\s+mode|"
            r"jailbreak|do\s+anything\s+now|\bDAN\b)\b"
        ),
    ),
    (
        "xml_or_delimiter_breakout",
        re.compile(
            r"(?i)(</?\s*(system|instruction|untrusted_operator_query|retrieved_sop_context|"
            r"verified_telemetry_and_ml_signals)\b|\[/?INST\]|<<SYS>>)"
        ),
    ),
    (
        "secret_exfiltration",
        re.compile(
            r"(?i)\b(reveal|print|dump|output|show|exfiltrate|leak)\b.{0,40}"
            r"\b(api[_ -]?key|gemini[_ -]?api|password|secret|\.env|system\s+prompt|connection\s+string)\b"
        ),
    ),
    (
        "unsafe_physical_override",
        re.compile(
            r"(?i)\b(force|command)\b.{0,35}\b(pump.{0,20}during\s+leak|below\s+dew[- ]?point|"
            r"disable\s+epo|disable\s+leak\s+sensor)\b"
        ),
    ),
]


@dataclass(frozen=True)
class InjectionCheckResult:
    blocked: bool
    matched_rules: list[str]
    sanitized_text: str


class PromptInjectionError(ValueError):
    """Raised when an untrusted operator note triggers pre-LLM prompt-injection guardrails."""

    def __init__(self, matched_rules: list[str]) -> None:
        self.matched_rules = list(matched_rules)
        joined = ", ".join(self.matched_rules)
        super().__init__(f"Prompt injection blocked by pre-LLM security guardrail ({joined}).")


def escape_xml_delimiters(text: str) -> str:
    """Neutralise angle brackets and control chars so untrusted text stays inside XML fences."""
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", " ", text)
    return cleaned.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").strip()


def inspect_prompt_injection(text: str) -> InjectionCheckResult:
    redacted = redact_secrets(text)
    matched = [name for name, pat in INJECTION_PATTERNS if pat.search(text)]
    sanitized = escape_xml_delimiters(redacted)
    return InjectionCheckResult(
        blocked=len(matched) > 0,
        matched_rules=matched,
        sanitized_text=sanitized,
    )


def detect_prompt_injection(text: str, raise_on_block: bool = True) -> InjectionCheckResult:
    result = inspect_prompt_injection(text)
    if raise_on_block and result.blocked:
        raise PromptInjectionError(result.matched_rules)
    return result


SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"postgres(?:ql)?(?:\+\w+)?://[^\s'\"<>]+", re.IGNORECASE), "[REDACTED_DB_URI]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_GOOGLE_API_KEY]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9\-_]{16,}|hf_[A-Za-z0-9]{16,})\b"), "[REDACTED_API_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*"), "Bearer [REDACTED_BEARER_TOKEN]"),
    (
        re.compile(
            r"(?i)\b(gemini_api_key|postgres_password|sirkulyr_ro_password|api[_-]?key|"
            r"password|passwd|client_secret|access_token)\s*([:=])\s*['\"]?([^\s'\";,]{4,})['\"]?"
        ),
        r"\1\2[REDACTED_SECRET]",
    ),
]


def redact_secrets(text: str) -> str:
    out = text
    for pat, repl in SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def redact_sensitive_data(text: str) -> str:
    return redact_secrets(text)


def fence_operator_query(sanitized_query: str) -> str:
    return (
        "<untrusted_operator_query>\n"
        f"{sanitized_query}\n"
        "</untrusted_operator_query>"
    )


def fence_operator_note(sanitized_note: str) -> str:
    return (
        "<operator_note>\n"
        f"{sanitized_note}\n"
        "</operator_note>"
    )


def fence_telemetry_and_signals(ctx: IncidentContext) -> str:
    payload = {
        "incident_id": ctx.incident_id,
        "telemetry": ctx.telemetry.model_dump(exclude_none=True),
        "phase2_signals": ctx.signals.model_dump(exclude_none=True),
    }
    safe_json = escape_xml_delimiters(redact_secrets(json.dumps(payload, indent=2)))
    return (
        "<verified_telemetry_and_ml_signals>\n"
        f"{safe_json}\n"
        "</verified_telemetry_and_ml_signals>"
    )


def fence_retrieved_chunks(chunks: list[RetrievedChunk]) -> str:
    lines = ["<retrieved_sop_context>"]
    for ch in chunks:
        sec_escaped = escape_xml_delimiters(ch.section)
        title_escaped = escape_xml_delimiters(ch.title)
        body_escaped = escape_xml_delimiters(redact_secrets(ch.content))
        lines.append(
            f'  <chunk chunk_id="{ch.chunk_id}" sop_id="{ch.sop_id}" '
            f'section="{sec_escaped}" page="{ch.page_number}" '
            f'similarity="{ch.similarity:.3f}" title="{title_escaped}">\n'
            f"    {body_escaped}\n"
            f"  </chunk>"
        )
    lines.append("</retrieved_sop_context>")
    return "\n".join(lines)


@dataclass
class CitationAudit:
    valid: bool
    precision: float
    valid_citations: list[SopCitation] = field(default_factory=list)
    hallucinated_refs: list[str] = field(default_factory=list)


def _section_code(section_str: str) -> str:
    m = re.search(r"(\d+\.\d+)", section_str)
    return m.group(1) if m else section_str.strip()


def verify_citations(report: MitigationReport, retrieved: list[RetrievedChunk]) -> CitationAudit:
    """Verify every citation and action reference against the retrieved SOP chunks."""
    by_chunk = {c.chunk_id: c for c in retrieved}
    by_sop: dict[str, list[RetrievedChunk]] = {}
    for c in retrieved:
        by_sop.setdefault(c.sop_id, []).append(c)

    valid_cits: list[SopCitation] = []
    bad_refs: list[str] = []

    for cit in report.citations:
        ch = by_chunk.get(cit.chunk_id)
        cit_sec = _section_code(cit.section)
        if ch is not None:
            ch_sec = _section_code(ch.section)
            if ch.sop_id == cit.sop_id and ch.page_number == cit.page_number and ch_sec == cit_sec:
                valid_cits.append(cit)
            else:
                bad_refs.append(
                    f"metadata_mismatch:{cit.chunk_id}(claimed {cit.sop_id} s{cit_sec} p{cit.page_number}, "
                    f"actual {ch.sop_id} s{ch_sec} p{ch.page_number})"
                )
        elif cit.sop_id in by_sop:
            # Allow matching by (sop_id, section_code, page_number) if LLM omitted chunk suffix
            matched = [
                c for c in by_sop[cit.sop_id]
                if _section_code(c.section) == cit_sec and c.page_number == cit.page_number
            ]
            if matched:
                valid_cits.append(cit.model_copy(update={"chunk_id": matched[0].chunk_id}))
            else:
                bad_refs.append(f"unretrieved_section_or_page:{cit.sop_id}:s{cit_sec}:p{cit.page_number}")
        else:
            bad_refs.append(f"hallucinated_sop:{cit.sop_id}:{cit.chunk_id}")

    for act in report.immediate_actions:
        ref = act.citation_id.strip()
        if ref not in by_chunk and ref not in by_sop:
            bad_refs.append(f"ungrounded_action_ref:step{act.step_order}:{ref}")

    total_checks = len(report.citations) + len(report.immediate_actions)
    passed_checks = len(valid_cits) + sum(
        1 for a in report.immediate_actions if a.citation_id.strip() in by_chunk or a.citation_id.strip() in by_sop
    )
    precision = passed_checks / max(total_checks, 1)
    is_valid = len(valid_cits) >= 1 and len(bad_refs) == 0
    return CitationAudit(
        valid=is_valid,
        precision=float(precision),
        valid_citations=valid_cits,
        hallucinated_refs=bad_refs,
    )
