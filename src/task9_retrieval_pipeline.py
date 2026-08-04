"""Task 9: unified hybrid retrieval with a PageIndex fallback.

Dense cosine similarity and TF-IDF scores are not directly comparable.  The
pipeline fuses their ranks once with RRF, while retaining the original best
dense cosine score exclusively for the fallback decision.
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from numbers import Real
from typing import Any, Callable

try:
    from .query_transform import QueryPlan, transform_query
    from .task4_chunking_indexing import is_usable_text
    from .task5_semantic_search import semantic_search
    from .task6_lexical_search import lexical_search
    from .task7_reranking import mmr_select, rerank_rrf
    from .task8_pageindex_vectorless import pageindex_search
except ImportError:  # Support: python src/task9_retrieval_pipeline.py
    from query_transform import QueryPlan, transform_query  # type: ignore
    from task4_chunking_indexing import is_usable_text  # type: ignore
    from task5_semantic_search import semantic_search  # type: ignore
    from task6_lexical_search import lexical_search  # type: ignore
    from task7_reranking import mmr_select, rerank_rrf  # type: ignore
    from task8_pageindex_vectorless import pageindex_search  # type: ignore


# Calibrated threshold required by the lab.  It is compared only with the raw
# cosine score from semantic_search, never with an RRF score (~0.016 per ranker).
SCORE_THRESHOLD = 0.48
DEFAULT_TOP_K = 5
CANDIDATE_MULTIPLIER = 3
MIN_CANDIDATES_PER_RETRIEVER = 12
MMR_LAMBDA = 0.86
DENSE_WEIGHT_FLOOR = 0.90


def _validate_inputs(query: str, top_k: int, score_threshold: float) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if (
        isinstance(score_threshold, bool)
        or not isinstance(score_threshold, Real)
        or not math.isfinite(float(score_threshold))
        or not 0.0 <= float(score_threshold) <= 1.0
    ):
        raise ValueError("score_threshold must be a finite number in [0, 1]")


def _run_retriever(
    retriever: Callable[..., list[dict[str, Any]]], query: str, top_k: int
) -> tuple[list[dict[str, Any]], Exception | None]:
    try:
        return retriever(query, top_k=top_k), None
    except Exception as exc:  # Keep one retriever useful if the other is down.
        return [], exc


def _candidate_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    metadata = candidate.get("metadata") or {}
    if metadata.get("chunk_id"):
        return ("chunk_id", metadata["chunk_id"])
    if metadata.get("source") and metadata.get("chunk_index") is not None:
        return ("source_chunk", metadata["source"], metadata["chunk_index"])
    return ("content", " ".join(str(candidate.get("content", "")).split()))


def _merge_without_reranking(
    dense_results: list[dict[str, Any]],
    lexical_results: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Stable dense-first union used for ablation/evaluation experiments."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for candidate in [*dense_results, *lexical_results]:
        key = _candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        merged.append(dict(candidate))
        if len(merged) >= top_k:
            break
    return merged


def _quality_prefilter(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pre-fusion filter for empty, binary-like, or duplicate chunks."""
    filtered: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for result in results:
        content = str(result.get("content", "")).strip()
        key = _candidate_key(result)
        if not is_usable_text(content) or key in seen:
            continue
        seen.add(key)
        filtered.append(result)
    return filtered


def _contains_exact_term(content: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", content.casefold()))


def _exact_postfilter(
    candidates: list[dict[str, Any]], exact_terms: tuple[str, ...]
) -> tuple[list[dict[str, Any]], bool]:
    """Prioritize literal identifiers so code 800 cannot silently become 801."""
    if not exact_terms:
        return candidates, False
    exact = [
        item
        for item in candidates
        if all(_contains_exact_term(str(item.get("content", "")), term) for term in exact_terms)
    ]
    if not exact:
        return candidates, False
    exact_keys = {_candidate_key(item) for item in exact}
    return exact + [item for item in candidates if _candidate_key(item) not in exact_keys], True


def _confidence(dense_score: float, exact_required: bool, exact_matched: bool) -> tuple[float, str]:
    calibrated = max(0.0, min(1.0, dense_score))
    if exact_required and not exact_matched:
        calibrated = min(calibrated, 0.35)
    label = "high" if calibrated >= 0.68 else "medium" if calibrated >= 0.48 else "low"
    return round(calibrated, 4), label


def _annotate_results(
    results: list[dict[str, Any]],
    *,
    source: str,
    dense_best_score: float,
    score_threshold: float,
    fallback_attempted: bool,
    dense_count: int,
    lexical_count: int,
    plan: QueryPlan,
    exact_matched: bool,
) -> list[dict[str, Any]]:
    confidence_score, confidence_label = _confidence(
        dense_best_score, bool(plan.exact_terms), exact_matched
    )
    annotated: list[dict[str, Any]] = []
    for result in results:
        item = dict(result)
        metadata = dict(item.get("metadata") or {})
        metadata.update(
            {
                "pipeline": "pageindex_fallback" if source == "pageindex" else "hybrid_weighted_rrf_mmr",
                "dense_best_score": round(dense_best_score, 6),
                "score_threshold": float(score_threshold),
                "fallback_attempted": fallback_attempted,
                "dense_candidate_count": dense_count,
                "lexical_candidate_count": lexical_count,
                "query_route": plan.route,
                "query_topic": plan.topic,
                "dense_weight": plan.dense_weight,
                "lexical_weight": round(1.0 - plan.dense_weight, 4),
                "exact_terms": " | ".join(plan.exact_terms),
                "exact_match": exact_matched,
                "confidence_score": confidence_score,
                "confidence_label": confidence_label,
            }
        )
        item["metadata"] = metadata
        item["source"] = source
        annotated.append(item)
    return annotated


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
    query_plan: QueryPlan | None = None,
) -> list[dict[str, Any]]:
    """Retrieve with semantic + TF-IDF, RRF fusion, and PageIndex fallback.

    The fallback condition is exactly::

        dense_results[0]["score"] < score_threshold

    The fused RRF score is never used for this decision.  If PageIndex is not
    configured or has no completed documents, low-confidence hybrid candidates
    are returned so the caller can still show evidence instead of crashing.
    """
    _validate_inputs(query, top_k, score_threshold)
    if not isinstance(use_reranking, bool):
        raise ValueError("use_reranking must be a boolean")

    query = query.strip()
    plan = query_plan or transform_query(query)
    if plan.route != "policy":
        return []
    plan = replace(plan, dense_weight=max(plan.dense_weight, DENSE_WEIGHT_FLOOR))
    search_query = plan.search_query or query
    candidate_k = max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES_PER_RETRIEVER)

    # Both retrievers are independent. Running them concurrently reduces latency
    # after their process-level model/index caches have been initialized.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval") as executor:
        dense_future = executor.submit(_run_retriever, semantic_search, search_query, candidate_k)
        lexical_future = executor.submit(_run_retriever, lexical_search, search_query, candidate_k)
        dense_results, dense_error = dense_future.result()
        lexical_results, lexical_error = lexical_future.result()

    if dense_error:
        warnings.warn(f"Semantic retriever unavailable: {dense_error}", RuntimeWarning, stacklevel=2)
    if lexical_error:
        warnings.warn(f"Lexical retriever unavailable: {lexical_error}", RuntimeWarning, stacklevel=2)
    if dense_error and lexical_error:
        raise RuntimeError("Both semantic and lexical retrievers failed") from dense_error

    dense_results = _quality_prefilter(dense_results)
    lexical_results = _quality_prefilter(lexical_results)
    dense_best_score = float(dense_results[0].get("score", 0.0)) if dense_results else 0.0

    if use_reranking:
        hybrid_results = rerank_rrf(
            [dense_results, lexical_results],
            top_k=candidate_k,
            weights=[plan.dense_weight, 1.0 - plan.dense_weight],
        )
    else:
        hybrid_results = _merge_without_reranking(
            dense_results, lexical_results, top_k=candidate_k
        )

    hybrid_results, exact_matched = _exact_postfilter(hybrid_results, plan.exact_terms)
    fallback_needed = (
        dense_best_score < float(score_threshold)
        or (bool(plan.exact_terms) and not exact_matched)
    )
    if use_reranking and len(hybrid_results) > top_k:
        hybrid_results = mmr_select(query, hybrid_results, top_k=top_k, lambda_mult=MMR_LAMBDA)
    else:
        hybrid_results = hybrid_results[:top_k]

    if fallback_needed:
        fallback_results = pageindex_search(query, top_k=top_k)
        if fallback_results:
            return _annotate_results(
                fallback_results[:top_k],
                source="pageindex",
                dense_best_score=dense_best_score,
                score_threshold=float(score_threshold),
                fallback_attempted=True,
                dense_count=len(dense_results),
                lexical_count=len(lexical_results),
                plan=plan,
                exact_matched=exact_matched,
            )

    return _annotate_results(
        hybrid_results[:top_k],
        source="hybrid",
        dense_best_score=dense_best_score,
        score_threshold=float(score_threshold),
        fallback_attempted=fallback_needed,
        dense_count=len(dense_results),
        lexical_count=len(lexical_results),
        plan=plan,
        exact_matched=exact_matched,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="tuition fee payment methods")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--threshold", type=float, default=SCORE_THRESHOLD)
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    results = retrieve(
        args.query,
        top_k=args.top_k,
        score_threshold=args.threshold,
        use_reranking=not args.no_rerank,
    )
    for rank, result in enumerate(results, start=1):
        metadata = result.get("metadata", {})
        source_name = metadata.get("source") or metadata.get("document") or "unknown"
        print(
            f"{rank}. [{result['score']:.6f}] [{result['source']}] {source_name}\n"
            f"   dense_best={metadata.get('dense_best_score')} "
            f"fallback={metadata.get('fallback_attempted')}"
        )


if __name__ == "__main__":
    main()
