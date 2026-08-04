"""Evaluation runner for the VinUniversity Services RAG demo.

Quick mode is deterministic and rate-limit free. RAGAS mode runs the four
required LLM-based metrics and can be limited to five cases during a live demo.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

GOLDEN_DATASET_PATH = EVALUATION_DIR / "golden_dataset.json"
RESULTS_PATH = EVALUATION_DIR / "results.md"
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def load_golden_dataset() -> list[dict]:
    data = json.loads(GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    required = {"question", "expected_answer", "expected_context", "expected_source"}
    if len(data) < 15:
        raise ValueError("Golden dataset must contain at least 15 cases")
    for index, item in enumerate(data, start=1):
        missing = required - item.keys()
        if missing:
            raise ValueError(f"Case {index} is missing: {sorted(missing)}")
    return data


def _tokens(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.casefold()))


def _source(chunk: dict) -> str:
    metadata = chunk.get("metadata", {}) or {}
    return str(metadata.get("source") or metadata.get("source_path") or "")


def _overlap(left: str, right: str) -> float:
    left_tokens, right_tokens = _tokens(left), _tokens(right)
    if not left_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _quick_case(item: dict, chunks: list[dict]) -> dict:
    expected_source = item["expected_source"]
    source_hits = [chunk for chunk in chunks if expected_source in _source(chunk)]
    contexts = [str(chunk.get("content", "")) for chunk in chunks]
    combined_context = " ".join(contexts)
    context_recall = 1.0 if source_hits else 0.0
    context_precision = len(source_hits) / len(chunks) if chunks else 0.0
    answer_relevance = _overlap(item["expected_answer"], combined_context)
    # Quick mode is retrieval-grounded: faithfulness estimates how much of the
    # expected answer is supported by retrieved text, not an LLM-judge score.
    faithfulness = _overlap(item["expected_answer"], combined_context)
    return {
        "question": item["question"],
        "faithfulness": faithfulness,
        "answer_relevance": answer_relevance,
        "context_recall": context_recall,
        "context_precision": context_precision,
        "expected_source": expected_source,
        "retrieved_sources": [_source(chunk) for chunk in chunks],
    }


def _averages(cases: list[dict]) -> dict[str, float]:
    metrics = ("faithfulness", "answer_relevance", "context_recall", "context_precision")
    return {
        metric: sum(case[metric] for case in cases) / len(cases) if cases else 0.0
        for metric in metrics
    }


def run_quick_config(golden_dataset: list[dict], use_reranking: bool) -> dict:
    from src.task9_retrieval_pipeline import retrieve

    cases = []
    for index, item in enumerate(golden_dataset, start=1):
        print(f"[{index}/{len(golden_dataset)}] {item['question']}")
        chunks = retrieve(
            item["question"],
            top_k=5,
            score_threshold=-1.0,
            use_reranking=use_reranking,
        )
        cases.append(_quick_case(item, chunks))
    return {"scores": _averages(cases), "cases": cases}


def compare_configs(golden_dataset: list[dict]) -> dict:
    """Compare hybrid+rerank (A) with hybrid without final reranking (B)."""
    return {
        "A_hybrid_rerank": run_quick_config(golden_dataset, use_reranking=True),
        "B_hybrid_no_rerank": run_quick_config(golden_dataset, use_reranking=False),
    }


class LocalSentenceEmbeddings:
    """Minimal LangChain-compatible adapter around the Task 4 model."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from src.task4_chunking_indexing import get_embedding_model

        return get_embedding_model().encode(
            texts, normalize_embeddings=True
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def evaluate_with_ragas(golden_dataset: list[dict]) -> dict:
    """Run the four required RAGAS metrics using Gemini as the judge."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY is required for --mode ragas")

    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from src.task10_generation import generate_with_citation

    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for index, item in enumerate(golden_dataset, start=1):
        print(f"[{index}/{len(golden_dataset)}] Generating: {item['question']}")
        result = generate_with_citation(item["question"], top_k=5)
        rows["question"].append(item["question"])
        rows["answer"].append(result["answer"])
        rows["contexts"].append([chunk["content"] for chunk in result["sources"]])
        rows["ground_truth"].append(item["expected_answer"])

    judge = ChatOpenAI(
        api_key=gemini_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0,
    )
    result = evaluate(
        Dataset.from_dict(rows),
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=judge,
        embeddings=LocalSentenceEmbeddings(),
    )
    frame = result.to_pandas()
    mapping = {
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevance",
        "context_recall": "context_recall",
        "context_precision": "context_precision",
    }
    cases = []
    for index, item in frame.iterrows():
        case = {"question": rows["question"][index]}
        for column, output_name in mapping.items():
            case[output_name] = float(item.get(column, 0.0) or 0.0)
        cases.append(case)
    return {"scores": _averages(cases), "cases": cases}


def export_results(comparison: dict, framework: str) -> None:
    config_a = comparison["A_hybrid_rerank"]
    config_b = comparison["B_hybrid_no_rerank"]
    labels = {
        "faithfulness": "Faithfulness",
        "answer_relevance": "Answer relevance",
        "context_recall": "Context recall",
        "context_precision": "Context precision",
    }
    lines = [
        "# RAG Evaluation Results",
        "",
        f"**Framework:** {framework}",
        "",
        "## Overall Scores",
        "",
        "| Metric | Config A: hybrid + rerank | Config B: no final rerank | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key, label in labels.items():
        score_a = config_a["scores"][key]
        score_b = config_b["scores"][key]
        lines.append(f"| {label} | {score_a:.3f} | {score_b:.3f} | {score_a-score_b:+.3f} |")
    average_a = sum(config_a["scores"].values()) / 4
    average_b = sum(config_b["scores"].values()) / 4
    lines.extend(
        [
            f"| **Average** | **{average_a:.3f}** | **{average_b:.3f}** | **{average_a-average_b:+.3f}** |",
            "",
            "## A/B Analysis",
            "",
            "Config A uses semantic + BM25 fusion followed by RRF reranking. Config B uses the same hybrid candidates without the final reranking stage.",
            "",
            "## Worst Performers",
            "",
            "| # | Question | Average | Expected source |",
            "|---:|---|---:|---|",
        ]
    )
    ranked = sorted(
        config_a["cases"],
        key=lambda case: sum(case[key] for key in labels) / 4,
    )[:3]
    for index, case in enumerate(ranked, start=1):
        average = sum(case[key] for key in labels) / 4
        question = case["question"].replace("|", "\\|")
        expected_source = case.get("expected_source", "See golden dataset")
        lines.append(f"| {index} | {question} | {average:.3f} | {expected_source} |")
    lines.extend(
        [
            "",
            "## Recommendations",
            "",
            "1. Add verified source URLs to the five manually saved news documents.",
            "2. Tune the cosine fallback threshold on in-domain and out-of-domain validation queries.",
            "3. Expand thin library/news pages and rerun indexing before the final RAGAS evaluation.",
            "",
            "> Quick mode metrics are deterministic retrieval proxies. Use `--mode ragas` for LLM-judged final scores.",
        ]
    )
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the VinUniversity RAG demo")
    parser.add_argument("--mode", choices=("quick", "ragas"), default="quick")
    parser.add_argument("--limit", type=int, default=0, help="Use first N cases; 0 means all")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = load_golden_dataset()
    if args.limit > 0:
        dataset = dataset[: args.limit]
    if args.mode == "ragas":
        ragas_result = evaluate_with_ragas(dataset)
        comparison = {
            "A_hybrid_rerank": ragas_result,
            "B_hybrid_no_rerank": run_quick_config(dataset, use_reranking=False),
        }
        framework = "RAGAS (Config A) + deterministic proxy baseline (Config B)"
    else:
        comparison = compare_configs(dataset)
        framework = "Deterministic offline proxy (demo mode)"
    export_results(comparison, framework)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
