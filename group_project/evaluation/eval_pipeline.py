"""A/B evaluation for the VinUniversity RAG pipeline.

Configs:
    A. hybrid_rrf: semantic + TF-IDF + RRF (Task 9)
    B. dense_only: semantic retrieval only (Task 5)

Judges:
    local: deterministic offline proxies for repeatable classroom demos.
    ragas: official RAGAS Faithfulness, AnswerRelevancy, ContextPrecision,
           and ContextRecall metrics using an OpenAI-compatible judge.

Examples:
    python -m group_project.evaluation.eval_pipeline
    python -m group_project.evaluation.eval_pipeline --judge ragas --generation llm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterator

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.task10_generation import generate_from_chunks, generate_with_citation  # noqa: E402
from src.query_transform import transform_query  # noqa: E402
from src.task5_semantic_search import semantic_search  # noqa: E402
from src.task9_retrieval_pipeline import retrieve  # noqa: E402


EVALUATION_ROOT = Path(__file__).resolve().parent
GOLDEN_DATASET_PATH = EVALUATION_ROOT / "golden_dataset.json"
RESULTS_PATH = EVALUATION_ROOT / "results.md"
RESULTS_JSON_PATH = EVALUATION_ROOT / "latest_results.json"
METRIC_NAMES = (
    "faithfulness",
    "answer_relevance",
    "context_recall",
    "context_precision",
)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class EvaluationConfig:
    name: str
    description: str
    retriever: Callable[[str, int], list[dict[str, Any]]]


def load_golden_dataset(path: Path = GOLDEN_DATASET_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) < 15:
        raise ValueError("Golden dataset must contain at least 15 records")
    required = {"id", "question", "expected_answer", "expected_context"}
    seen_ids: set[str] = set()
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Golden item {index} is missing required fields")
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate golden id: {item['id']}")
        seen_ids.add(item["id"])
    return data


def _hybrid_rrf(query: str, top_k: int) -> list[dict[str, Any]]:
    # Disable PageIndex fallback during A/B so this config differs only in its
    # retrieval/fusion strategy and remains reproducible offline.
    return retrieve(query, top_k=top_k, score_threshold=0.0, use_reranking=True)


def _dense_only(query: str, top_k: int) -> list[dict[str, Any]]:
    results = semantic_search(query, top_k=top_k)
    annotated: list[dict[str, Any]] = []
    for result in results:
        item = dict(result)
        item["source"] = "dense"
        metadata = dict(item.get("metadata") or {})
        metadata["pipeline"] = "dense_only"
        item["metadata"] = metadata
        annotated.append(item)
    return annotated


CONFIGS = (
    EvaluationConfig(
        name="hybrid_rrf",
        description="Semantic + TF-IDF lexical retrieval, fused by RRF",
        retriever=_hybrid_rrf,
    ),
    EvaluationConfig(
        name="dense_only",
        description="Semantic cosine retrieval without lexical fusion or reranking",
        retriever=_dense_only,
    ),
)


@contextmanager
def _generation_mode(mode: str) -> Iterator[None]:
    previous = os.environ.get("RAG_DISABLE_LLM")
    if mode == "extractive":
        os.environ["RAG_DISABLE_LLM"] = "1"
    else:
        os.environ.pop("RAG_DISABLE_LLM", None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("RAG_DISABLE_LLM", None)
        else:
            os.environ["RAG_DISABLE_LLM"] = previous


def collect_runs(
    golden_dataset: list[dict[str, Any]],
    *,
    top_k: int,
    generation: str,
) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    general_cache: dict[str, dict[str, Any]] = {}
    for config in CONFIGS:
        records: list[dict[str, Any]] = []
        print(f"\n[{config.name}] {config.description}")
        for index, item in enumerate(golden_dataset, start=1):
            print(f"  {index:02d}/{len(golden_dataset)} {item['id']}", flush=True)
            plan = transform_query(item["question"])
            if plan.route == "policy":
                retrieval_query = item["question"] if config.name == "hybrid_rrf" else plan.search_query
                chunks = config.retriever(retrieval_query, top_k)
                with _generation_mode(generation):
                    generated = generate_from_chunks(item["question"], chunks)
            elif plan.route == "general" and not plan.direct_answer and generation == "llm":
                # A general answer does not depend on the retrieval config. Cache
                # it so A/B evaluation calls the provider only once per question.
                generated = general_cache.get(item["question"]) or generate_with_citation(
                    item["question"], top_k=top_k
                )
                general_cache[item["question"]] = generated
                chunks = []
            else:
                chunks = []
                generated = {
                    "answer": plan.direct_answer or "",
                    "generation_mode": (
                        "general_deferred" if plan.route == "general" and not plan.direct_answer
                        else "router"
                    ),
                }
            records.append(
                {
                    "id": item["id"],
                    "category": item.get("category", "other"),
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "expected_context": item["expected_context"],
                    "expected_sources": item.get("expected_sources", []),
                    "answer": generated["answer"],
                    "generation_mode": generated["generation_mode"],
                    "expected_route": item.get("expected_route", "policy"),
                    "actual_route": plan.route,
                    "contexts": [str(chunk.get("content", "")) for chunk in chunks],
                    "sources": [
                        str(
                            (chunk.get("metadata") or {}).get("source")
                            or (chunk.get("metadata") or {}).get("document")
                            or ""
                        )
                        for chunk in chunks
                    ],
                }
            )
        runs[config.name] = records
    return runs


def _normalize(text: str) -> str:
    text = re.sub(r"\[Nguồn:[^\]]+\]", " ", text, flags=re.IGNORECASE)
    return " ".join(re.findall(r"[\w%.-]+", text.casefold(), flags=re.UNICODE))


def _tokens(text: str) -> set[str]:
    stopwords = {
        "và", "là", "có", "của", "được", "trong", "cho", "the", "a", "an",
        "is", "are", "of", "to", "and", "for", "from", "with", "on", "at",
    }
    return {token for token in _normalize(text).split() if len(token) > 1 and token not in stopwords}


def _coverage(reference: str, candidate: str) -> float:
    reference_tokens = _tokens(reference)
    if not reference_tokens:
        return 0.0
    return len(reference_tokens & _tokens(candidate)) / len(reference_tokens)


def _tfidf_similarity(left: str, right: str) -> float:
    if not left.strip() or not right.strip():
        return 0.0
    try:
        matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
            [left, right]
        )
    except ValueError:
        return 0.0
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])


def _faithfulness_proxy(answer: str, contexts: list[str]) -> float:
    if not contexts or "không thể xác minh" in answer.casefold():
        return 0.0
    context = _normalize("\n".join(contexts))
    claims = [
        re.sub(r"^[-•]\s*", "", line).strip().rstrip(".")
        for line in answer.splitlines()
        if line.strip().startswith(("-", "•"))
    ]
    if not claims:
        claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer) if part.strip()]
    scores: list[float] = []
    for claim in claims:
        normalized_claim = _normalize(claim).replace("...", "").strip()
        if not normalized_claim:
            continue
        if normalized_claim in context:
            scores.append(1.0)
        else:
            scores.append(min(1.0, _coverage(normalized_claim, context) * 1.15))
    return mean(scores) if scores else 0.0


def _context_precision_proxy(record: dict[str, Any]) -> float:
    expected = record["expected_context"]
    expected_names = {Path(path).name.casefold() for path in record.get("expected_sources", [])}
    relevant: list[int] = []
    for context, source in zip(record["contexts"], record["sources"]):
        source_match = Path(source).name.casefold() in expected_names
        text_match = max(
            _coverage(expected, context),
            min(1.0, _tfidf_similarity(expected, context) * 1.5),
        )
        relevant.append(int(source_match or text_match >= 0.45))
    total_relevant = sum(relevant)
    if total_relevant == 0:
        return 0.0
    precision_sum = 0.0
    hits = 0
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total_relevant


def score_local(runs: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    scored: dict[str, list[dict[str, Any]]] = {}
    for config_name, records in runs.items():
        output: list[dict[str, Any]] = []
        for record in records:
            if record.get("expected_route") != "policy":
                route_ok = float(record.get("actual_route") == record.get("expected_route"))
                relevance = (
                    route_ok
                    if record.get("generation_mode") == "general_deferred"
                    else max(
                        _coverage(record["expected_answer"], record["answer"]),
                        min(1.0, _tfidf_similarity(record["expected_answer"], record["answer"]) * 1.35),
                    )
                )
                scores = {
                    "faithfulness": route_ok,
                    "answer_relevance": relevance,
                    "context_recall": route_ok,
                    "context_precision": route_ok,
                }
                output.append({**record, "scores": {k: round(v, 4) for k, v in scores.items()}})
                continue
            context_blob = "\n".join(record["contexts"])
            scores = {
                "faithfulness": _faithfulness_proxy(record["answer"], record["contexts"]),
                "answer_relevance": max(
                    _coverage(record["expected_answer"], record["answer"]),
                    min(
                        1.0,
                        _tfidf_similarity(record["expected_answer"], record["answer"]) * 1.35,
                    ),
                ),
                "context_recall": max(
                    _coverage(record["expected_context"], context_blob),
                    min(
                        1.0,
                        _tfidf_similarity(record["expected_context"], context_blob) * 1.5,
                    ),
                ),
                "context_precision": _context_precision_proxy(record),
            }
            output.append({**record, "scores": {k: round(v, 4) for k, v in scores.items()}})
        scored[config_name] = output
    return scored


def _ragas_value(result: Any) -> float:
    value = getattr(result, "value", result)
    value = float(value)
    return 0.0 if not math.isfinite(value) else max(0.0, min(1.0, value))


def score_ragas(runs: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Score all records with the official RAGAS collections API."""
    try:
        from openai import OpenAI
        from ragas.embeddings import HuggingFaceEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError("Install evaluation dependencies: pip install -r requirements.txt") from exc

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("RAGAS mode requires GEMINI_API_KEY in .env")
    client = OpenAI(
        api_key=gemini_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=120.0,
        max_retries=2,
    )
    model = os.getenv("EVAL_LLM_MODEL", os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"))

    evaluator_llm = llm_factory(model, client=client, temperature=0)
    evaluator_embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL, device="cpu")
    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevance": AnswerRelevancy(
            llm=evaluator_llm, embeddings=evaluator_embeddings
        ),
        "context_recall": ContextRecall(llm=evaluator_llm),
        "context_precision": ContextPrecision(llm=evaluator_llm),
    }

    scored: dict[str, list[dict[str, Any]]] = {}
    for config_name, records in runs.items():
        output: list[dict[str, Any]] = []
        print(f"\n[RAGAS judge: {config_name}]")
        for index, record in enumerate(records, start=1):
            print(f"  {index:02d}/{len(records)} {record['id']}", flush=True)
            if record.get("expected_route") != "policy":
                route_ok = float(record.get("actual_route") == record.get("expected_route"))
                relevance = (
                    route_ok
                    if record.get("generation_mode") == "general_deferred"
                    else max(
                        _coverage(record["expected_answer"], record["answer"]),
                        min(1.0, _tfidf_similarity(record["expected_answer"], record["answer"]) * 1.35),
                    )
                )
                scores = {
                    "faithfulness": route_ok,
                    "answer_relevance": relevance,
                    "context_recall": route_ok,
                    "context_precision": route_ok,
                }
                output.append({**record, "scores": {k: round(v, 4) for k, v in scores.items()}})
                continue
            shared = {
                "user_input": record["question"],
                "retrieved_contexts": record["contexts"],
            }
            scores = {
                "faithfulness": _ragas_value(
                    metrics["faithfulness"].score(response=record["answer"], **shared)
                ),
                "answer_relevance": _ragas_value(
                    metrics["answer_relevance"].score(
                        response=record["answer"], **shared
                    )
                ),
                "context_recall": _ragas_value(
                    metrics["context_recall"].score(
                        reference=record["expected_answer"], **shared
                    )
                ),
                "context_precision": _ragas_value(
                    metrics["context_precision"].score(
                        reference=record["expected_answer"], **shared
                    )
                ),
            }
            output.append({**record, "scores": {k: round(v, 4) for k, v in scores.items()}})
        scored[config_name] = output
    return scored


def summarize(scored: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for config_name, records in scored.items():
        metric_scores = {
            metric: mean(record["scores"][metric] for record in records)
            for metric in METRIC_NAMES
        }
        metric_scores["average"] = mean(metric_scores.values())
        routed = [record for record in records if record.get("expected_route") != "policy"]
        metric_scores["route_accuracy"] = (
            mean(float(record.get("actual_route") == record.get("expected_route")) for record in routed)
            if routed else 1.0
        )
        summary[config_name] = {key: round(value, 4) for key, value in metric_scores.items()}
    return summary


def export_results(
    scored: dict[str, list[dict[str, Any]]],
    *,
    judge: str,
    generation: str,
    top_k: int,
) -> dict[str, Any]:
    summary = summarize(scored)
    winner = max(summary, key=lambda name: summary[name]["average"])
    rows = [
        "# RAG Evaluation Results",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat()}",
        f"- Dataset: {len(next(iter(scored.values())))} VinUni golden questions",
        f"- Judge: `{judge}`" + (" (deterministic proxy metrics)" if judge == "local" else " (official RAGAS collections API)"),
        f"- Generation: `{generation}`",
        f"- Retrieval depth: `top_k={top_k}`",
        "",
        "## Overall Scores",
        "",
        "| Config | Faithfulness | Answer Relevance | Context Recall | Context Precision | Average |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in (config.name for config in CONFIGS):
        scores = summary[name]
        rows.append(
            f"| `{name}` | {scores['faithfulness']:.3f} | "
            f"{scores['answer_relevance']:.3f} | {scores['context_recall']:.3f} | "
            f"{scores['context_precision']:.3f} | **{scores['average']:.3f}** |"
        )

    rows.extend(
        [
            "",
            "## A/B Comparison",
            "",
            "- **Config A - `hybrid_rrf`:** semantic retrieval + TF-IDF lexical retrieval, then RRF fusion.",
            "- **Config B - `dense_only`:** semantic cosine retrieval only, without lexical fusion.",
            f"- **Result:** `{winner}` has the higher aggregate score in this run.",
            "",
            "RRF is compared through retrieval quality metrics rather than raw RRF scores because RRF scores encode rank, not calibrated relevance.",
            f"Router robustness accuracy on conversational, out-of-scope, and safety cases: **{summary[winner]['route_accuracy']:.3f}**.",
            "",
            "## Worst Performers",
            "",
            f"Bottom five records from `{winner}`, sorted by mean metric score:",
            "",
            "| # | Question | Faithfulness | Relevance | Recall | Precision | Likely failure stage |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    ranked = sorted(
        scored[winner], key=lambda record: mean(record["scores"].values())
    )[:5]
    for index, record in enumerate(ranked, start=1):
        values = record["scores"]
        lowest = min(values, key=values.get)
        stage = "retrieval" if lowest.startswith("context") else "generation"
        question = record["question"].replace("|", "\\|")
        rows.append(
            f"| {index} | {question} | {values['faithfulness']:.3f} | "
            f"{values['answer_relevance']:.3f} | {values['context_recall']:.3f} | "
            f"{values['context_precision']:.3f} | {stage}: `{lowest}` |"
        )

    rows.extend(
        [
            "",
            "## Recommendations",
            "",
            "1. Improve PDF extraction/OCR for short legal Markdown files, then rebuild Chroma to increase context recall.",
            "2. Tune `top_k` and the dense threshold on this golden set; keep the fallback decision based on raw cosine, never RRF score.",
            "3. Add source-aware deduplication after RRF so near-identical chunks do not reduce context precision.",
            "4. Run `--judge ragas --generation llm` before the final presentation for official LLM-judge scores; use the local mode for fast regression checks.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python -m group_project.evaluation.eval_pipeline",
            "python -m group_project.evaluation.eval_pipeline --judge ragas --generation llm",
            "```",
            "",
            "> Local scores are transparent regression proxies, not a substitute for the official RAGAS LLM judge. The report records the judge mode to prevent mixing the two.",
        ]
    )
    RESULTS_PATH.write_text("\n".join(rows) + "\n", encoding="utf-8")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge": judge,
        "generation": generation,
        "top_k": top_k,
        "summary": summary,
        "records": scored,
    }
    RESULTS_JSON_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", choices=("local", "ragas"), default="local")
    parser.add_argument("--generation", choices=("extractive", "llm"), default="extractive")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Debug subset; final report should use all records")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.top_k <= 10:
        raise ValueError("--top-k must be between 1 and 10")
    golden = load_golden_dataset()
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        golden = golden[: args.limit]
        print("Warning: subset mode does not satisfy the 15-question final requirement")

    print(f"Loaded {len(golden)} golden records")
    runs = collect_runs(golden, top_k=args.top_k, generation=args.generation)
    scored = score_ragas(runs) if args.judge == "ragas" else score_local(runs)
    report = export_results(
        scored,
        judge=args.judge,
        generation=args.generation,
        top_k=args.top_k,
    )
    print("\nSummary")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
