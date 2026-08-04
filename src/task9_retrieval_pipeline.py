"""Task 9: unified hybrid retrieval with a PageIndex fallback.

Dense cosine similarity and TF-IDF scores are not directly comparable.  The
pipeline fuses their ranks once with RRF, while retaining the original best
dense cosine score exclusively for the fallback decision.
"""

from __future__ import annotations

import argparse
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from numbers import Real
from typing import Any, Callable

try:
    from .task5_semantic_search import semantic_search
    from .task6_lexical_search import lexical_search
    from .task7_reranking import rerank_rrf
    from .task8_pageindex_vectorless import pageindex_search
except ImportError:  # Support: python src/task9_retrieval_pipeline.py
    from task5_semantic_search import semantic_search  # type: ignore
    from task6_lexical_search import lexical_search  # type: ignore
    from task7_reranking import rerank_rrf  # type: ignore
    from task8_pageindex_vectorless import pageindex_search  # type: ignore


# Calibrated threshold required by the lab.  It is compared only with the raw
# cosine score from semantic_search, never with an RRF score (~0.016 per ranker).
SCORE_THRESHOLD = 0.48
DEFAULT_TOP_K = 5
CANDIDATE_MULTIPLIER = 2
MIN_CANDIDATES_PER_RETRIEVER = 10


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


def _annotate_results(
    results: list[dict[str, Any]],
    *,
    source: str,
    dense_best_score: float,
    score_threshold: float,
    fallback_attempted: bool,
    dense_count: int,
    lexical_count: int,
) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    for result in results:
        item = dict(result)
        metadata = dict(item.get("metadata") or {})
        metadata.update(
            {
                "pipeline": "pageindex_fallback" if source == "pageindex" else "hybrid_rrf",
                "dense_best_score": round(dense_best_score, 6),
                "score_threshold": float(score_threshold),
                "fallback_attempted": fallback_attempted,
                "dense_candidate_count": dense_count,
                "lexical_candidate_count": lexical_count,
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
    candidate_k = max(top_k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES_PER_RETRIEVER)

    # Both retrievers are independent. Running them concurrently reduces latency
    # after their process-level model/index caches have been initialized.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval") as executor:
        dense_future = executor.submit(_run_retriever, semantic_search, query, candidate_k)
        lexical_future = executor.submit(_run_retriever, lexical_search, query, candidate_k)
        dense_results, dense_error = dense_future.result()
        lexical_results, lexical_error = lexical_future.result()

    if dense_error:
        warnings.warn(f"Semantic retriever unavailable: {dense_error}", RuntimeWarning, stacklevel=2)
    if lexical_error:
        warnings.warn(f"Lexical retriever unavailable: {lexical_error}", RuntimeWarning, stacklevel=2)
    if dense_error and lexical_error:
        raise RuntimeError("Both semantic and lexical retrievers failed") from dense_error

    dense_best_score = float(dense_results[0].get("score", 0.0)) if dense_results else 0.0
    fallback_needed = dense_best_score < float(score_threshold)

    if use_reranking:
        hybrid_results = rerank_rrf(
            [dense_results, lexical_results], top_k=top_k
        )
    else:
        hybrid_results = _merge_without_reranking(
            dense_results, lexical_results, top_k=top_k
        )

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
            )

    return _annotate_results(
        hybrid_results[:top_k],
        source="hybrid",
        dense_best_score=dense_best_score,
        score_threshold=float(score_threshold),
        fallback_attempted=fallback_needed,
        dense_count=len(dense_results),
        lexical_count=len(lexical_results),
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
