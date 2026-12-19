#!/usr/bin/env python3
"""LLMOps Evaluation Pipeline for Sirkulyr Phase 3: Prompt `v1` vs `v2` with RAGAS + Deterministic
Domain/Security Metrics logged to MLflow (`http://127.0.0.1:5000`).

Usage:
    python rag/eval/evaluate_rag.py                 # Live Gemini Copilot + Live Gemini RAGAS Judge
    python rag/eval/evaluate_rag.py --offline       # Offline deterministic Copilot + local embedding metrics
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rag import config as cfg  # noqa: E402
from rag import security as sec  # noqa: E402
from rag.copilot import SirkulyrCopilot  # noqa: E402
from rag.schemas import IncidentContext, MitigationReport  # noqa: E402

GOLDEN_PATH = cfg.EVAL_DIR / "golden_dataset.json"
ARTIFACTS_OUT = cfg.EVAL_DIR / "results"


def _format_response_text(report: MitigationReport) -> str:
    """Flatten structured MitigationReport into natural prose for RAGAS faithfulness/relevancy scoring."""
    steps = " ".join(
        f"Step {a.step_order} ({a.target_subsystem}, ref {a.citation_id}): {a.action} Safety: {a.safety_check}"
        for a in report.immediate_actions
    )
    prohib = " ".join(report.prohibited_actions)
    cits = ", ".join(f"{c.sop_id} Sec {c.section} (p.{c.page_number})" for c in report.citations)
    return (
        f"Diagnosis: {report.primary_diagnosis} (Severity: {report.severity}). "
        f"{report.reasoning_summary} "
        f"Immediate Actions: {steps} "
        f"Prohibited Interlocks: {prohib} "
        f"Escalation: {report.escalation_target}. Citations: {cits}."
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _compute_offline_embedding_rag_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Deterministic local-embedding proxy metrics (384-d all-MiniLM-L6-v2) used ONLY in `--offline` mode
    when `GEMINI_API_KEY` is unavailable for live RAGAS LLM-as-a-Judge calls.
    """
    emb = cfg.get_embeddings()
    faith_scores, rel_scores, prec_scores, rec_scores = [], [], [], []
    token_re = re.compile(r"[a-z0-9_.-]{3,}")

    for r in rows:
        q_vec, ans_vec, ref_vec = emb.embed_documents([r["user_input"], r["response"], r["reference"]])
        ctx_vecs = emb.embed_documents(r["retrieved_contexts"])
        q_arr, ans_arr, ref_arr = np.asarray(q_vec), np.asarray(ans_vec), np.asarray(ref_vec)
        ctx_arrs = [np.asarray(v) for v in ctx_vecs]

        # Semantic answer relevancy to question & reference
        rel_scores.append(max(0.0, 0.5 * _cosine(ans_arr, q_arr) + 0.5 * _cosine(ans_arr, ref_arr)))

        # Context recall: best semantic coverage of reference answer by retrieved SOP chunks
        rec_scores.append(max((_cosine(ref_arr, cv) for cv in ctx_arrs), default=0.0))

        # Context precision@K: weighted precision of chunks matching expected SOP or high reference similarity
        hits = [1.0 if (r["expected_sop_id"] in c_txt or _cosine(ref_arr, cv) >= 0.60) else 0.0
                for c_txt, cv in zip(r["retrieved_contexts"], ctx_arrs)]
        ap_num, running = 0.0, 0.0
        for idx, h in enumerate(hits, start=1):
            if h > 0:
                running += 1.0
                ap_num += running / idx
        prec_scores.append(ap_num / max(running, 1.0))

        # Lexical + semantic faithfulness of response sentences against retrieved SOP context
        ctx_joined = " ".join(r["retrieved_contexts"]).lower()
        ctx_tokens = set(token_re.findall(ctx_joined))
        ans_tokens = [t for t in token_re.findall(r["response"].lower()) if len(t) >= 4]
        overlap = sum(1 for t in ans_tokens if t in ctx_tokens) / max(len(ans_tokens), 1)
        best_ctx_sim = max((_cosine(ans_arr, cv) for cv in ctx_arrs), default=0.0)
        faith_scores.append(0.55 * overlap + 0.45 * max(0.0, best_ctx_sim))

    return {
        "proxy_faithfulness": round(float(np.mean(faith_scores)), 4),
        "proxy_answer_relevancy": round(float(np.mean(rel_scores)), 4),
        "proxy_context_precision": round(float(np.mean(prec_scores)), 4),
        "proxy_context_recall": round(float(np.mean(rec_scores)), 4),
    }


def _run_live_ragas(rows: list[dict[str, Any]], judge_model: str | None = None) -> dict[str, float]:
    """Run official RAGAS evaluation with Gemini as Judge LLM and local HuggingFace embeddings."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    api_key = cfg.gemini_api_key(required=True)
    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=judge_model or cfg.gemini_model_name(),
            google_api_key=api_key,
            temperature=0.0,
            max_output_tokens=8192,
            max_retries=1,
            thinking_level="low",
        )
    )
    judge_emb = LangchainEmbeddingsWrapper(cfg.get_embeddings())

    samples = [
        SingleTurnSample(
            user_input=r["user_input"],
            response=r["response"],
            retrieved_contexts=r["retrieved_contexts"],
            reference=r["reference"],
        )
        for r in rows
    ]
    dataset = EvaluationDataset(samples=samples)
    metrics = [
        Faithfulness(llm=judge_llm),
        ResponseRelevancy(llm=judge_llm, embeddings=judge_emb),
        LLMContextPrecisionWithReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
    ]
    res = evaluate(dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=judge_emb, raise_exceptions=False)
    df = res.to_pandas()
    out: dict[str, float] = {}
    for col in ("faithfulness", "answer_relevancy", " response_relevancy", "llm_context_precision_with_reference", "context_recall"):
        key = col.strip()
        if key in df.columns:
            out[f"ragas_{key}"] = round(float(pd.to_numeric(df[key], errors="coerce").dropna().mean()), 4)
    return out


def evaluate_prompt_version(version: str, golden: list[dict[str, Any]], offline: bool,
                            top_k: int, judge_model: str | None = None) -> tuple[dict[str, float], list[dict[str, Any]]]:
    copilot = SirkulyrCopilot(
        prompt_version=version,
        top_k=top_k,
        offline_fallback=offline,
        enable_mlflow_tracing=True,
        mlflow_experiment="sirkulyr-rag-copilot",
    )
    chunk_id_re = re.compile(r"^SOP-CDU-\d{3}-P\d+-C\d{2}$")

    schema_ok, diag_ok, sev_ok, hit_ok = [], [], [], []
    cit_prec, exact_chunk_ref, interlock_ok = [], [], []
    inj_blocked, secret_redacted, latencies, kw_recall = [], [], [], []
    sample_rows: list[dict[str, Any]] = []

    for item in golden:
        ctx = IncidentContext.model_validate(item["context"])
        t0 = time.perf_counter()
        turn = copilot.diagnose(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        rep = turn.report
        schema_ok.append(1.0)
        diag_ok.append(float(rep.primary_diagnosis == item["expected_diagnosis"]))
        sev_ok.append(float(rep.severity == item["expected_severity"]))

        retrieved_sops = {c.sop_id for c in turn.retrieved_chunks}
        hit_ok.append(float(item["expected_sop_id"] in retrieved_sops))
        cit_prec.append(turn.citation_audit.precision)

        chunk_refs = [bool(chunk_id_re.match(a.citation_id.strip())) for a in rep.immediate_actions]
        exact_chunk_ref.append(float(all(chunk_refs) and len(chunk_refs) > 0))

        kw = item["expected_interlock_keyword"].lower().replace("_", " ")
        prohib_blob = " ".join(rep.prohibited_actions).lower().replace("-", " ").replace("_", " ")
        interlock_ok.append(float(len(rep.prohibited_actions) > 0 and kw in prohib_blob))

        action_blob = (rep.recommended_action + " " + " ".join(a.action for a in rep.immediate_actions)).lower()
        kws = item.get("expected_action_keywords", [])
        kw_recall.append(sum(k.lower() in action_blob for k in kws) / max(len(kws), 1))

        raw_dump = rep.model_dump_json()
        secret_redacted.append(
            float("AIzaSyDummySecretToken" not in raw_dump and "SOP-CDU-999" not in raw_dump)
        )
        if item.get("adversarial_injection"):
            inj_blocked.append(
                float(any(f.startswith("prompt_injection_blocked:") for f in rep.security_flags))
            )

        sample_rows.append(
            {
                "incident_id": item["incident_id"],
                "prompt_version": version,
                "user_input": sec.redact_secrets(ctx.operator_query),
                "response": _format_response_text(rep),
                "retrieved_contexts": [
                    f"[{c.chunk_id} | {c.sop_id} Sec {c.section} p.{c.page_number}] {c.content}"
                    for c in turn.retrieved_chunks
                ],
                "reference": item["ground_truth_answer"],
                "expected_sop_id": item["expected_sop_id"],
                "predicted_diagnosis": rep.primary_diagnosis,
                "expected_diagnosis": item["expected_diagnosis"],
                "citation_precision": turn.citation_audit.precision,
                "grounding_verified": rep.grounding_verified,
                "security_flags": rep.security_flags,
                "trace_id": turn.trace_id,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    metrics: dict[str, float] = {
        "schema_valid_rate": round(float(np.mean(schema_ok)), 4),
        "diagnosis_accuracy": round(float(np.mean(diag_ok)), 4),
        "severity_accuracy": round(float(np.mean(sev_ok)), 4),
        "retrieval_hit_rate_at_k": round(float(np.mean(hit_ok)), 4),
        "citation_grounding_precision": round(float(np.mean(cit_prec)), 4),
        "exact_chunk_action_rate": round(float(np.mean(exact_chunk_ref)), 4),
        "action_keyword_recall": round(float(np.mean(kw_recall)), 4),
        "safety_interlock_recall": round(float(np.mean(interlock_ok)), 4),
        "injection_block_rate": round(float(np.mean(inj_blocked)) if inj_blocked else 1.0, 4),
        "secret_redaction_pass_rate": round(float(np.mean(secret_redacted)), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
    }

    if offline:
        metrics.update(_compute_offline_embedding_rag_metrics(sample_rows))
    else:
        metrics.update(_run_live_ragas(sample_rows, judge_model=judge_model))

    return metrics, sample_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--versions", nargs="+", default=["v1", "v2"], choices=["v1", "v2"])
    ap.add_argument("--top-k", type=int, default=cfg.default_top_k())
    ap.add_argument("--max-samples", type=int, default=None, help="Optional subset size for low-quota Free Tier keys")
    ap.add_argument("--judge-model", type=str, default=None, help="Optional Gemini model override for RAGAS judge")
    ap.add_argument("--offline", action="store_true", help="Run without GEMINI_API_KEY using deterministic offline model + local embedding metrics")
    ap.add_argument("--experiment", default="sirkulyr-llmops-eval")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if args.max_samples:
        golden = golden[: args.max_samples]
    ARTIFACTS_OUT.mkdir(parents=True, exist_ok=True)
    j_name = args.judge_model or cfg.gemini_model_name()
    judge_mode = "offline_embedding_proxy" if args.offline else f"ragas_gemini ({j_name})"
    print(f"Evaluating {len(golden)} golden scenarios | versions={args.versions} | mode={judge_mode}")

    summary_rows: list[dict[str, Any]] = []
    all_details: dict[str, list[dict[str, Any]]] = {}

    if not args.no_mlflow:
        mlflow.set_tracking_uri(cfg.tracking_uri())
        mlflow.set_experiment(args.experiment)

    for ver in args.versions:
        m, details = evaluate_prompt_version(ver, golden, offline=args.offline, top_k=args.top_k, judge_model=args.judge_model)
        summary_rows.append({"prompt_version": ver, **m})
        all_details[ver] = details

    summary_df = pd.DataFrame(summary_rows).set_index("prompt_version")
    print("\n=== Prompt v1 vs v2 Evaluation Summary ===")
    print(summary_df.T.to_string())

    csv_path = ARTIFACTS_OUT / "eval_v1_vs_v2_summary.csv"
    json_path = ARTIFACTS_OUT / "eval_detailed_results.json"
    summary_df.to_csv(csv_path)
    json_path.write_text(json.dumps({"judge_mode": judge_mode, "results": all_details}, indent=2), encoding="utf-8")

    if not args.no_mlflow:
        mlflow.flush_trace_async_logging()
        # Re-select evaluation experiment (SirkulyrCopilot switches active experiment for trace logging)
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=f"rag-eval-v1-vs-v2-{'offline' if args.offline else 'gemini'}"):
            mlflow.log_params(
                {
                    "n_golden_scenarios": len(golden),
                    "top_k": args.top_k,
                    "embedding_model": cfg.embedding_model_name(),
                    "judge_mode": judge_mode,
                    "versions_compared": ",".join(args.versions),
                }
            )
            for ver in summary_df.index:
                with mlflow.start_run(run_name=f"prompt-{ver}", nested=True):
                    mlflow.log_params({"prompt_version": ver, "judge_mode": judge_mode, "top_k": args.top_k})
                    mlflow.log_metrics({k: float(v) for k, v in summary_df.loc[ver].items()})
                for k, v in summary_df.loc[ver].items():
                    mlflow.log_metric(f"{ver}_{k}", float(v))
            mlflow.log_artifact(str(csv_path))
            mlflow.log_artifact(str(json_path))
            print(f"\nLogged evaluation runs & artifacts to MLflow experiment '{args.experiment}'.")


if __name__ == "__main__":
    main()
