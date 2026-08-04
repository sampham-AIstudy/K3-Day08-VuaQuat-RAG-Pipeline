"""Task 9: hybrid retrieval, RRF fusion, reranking, and PageIndex fallback."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from .task5_semantic_search import semantic_search
from .task6_lexical_search import lexical_search
from .task7_reranking import rerank, rerank_rrf
from .task8_pageindex_vectorless import pageindex_search


# This corpus-specific starting point follows CP4. It is compared only with the
# original semantic cosine score, never with the much smaller RRF fusion score.
SCORE_THRESHOLD = 0.48
DEFAULT_TOP_K = 5
RERANK_METHOD = os.getenv("RERANK_METHOD", "rrf").casefold()


def _run_retrievers(query: str, limit: int) -> tuple[list[dict], list[dict]]:
    """Run dense and sparse retrieval concurrently."""
    with ThreadPoolExecutor(max_workers=2) as executor:
        dense_future = executor.submit(semantic_search, query, limit)
        sparse_future = executor.submit(lexical_search, query, limit)
        return dense_future.result(), sparse_future.result()


def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking: bool = True,
) -> list[dict]:
    """Retrieve with hybrid RRF and fall back based on original cosine score."""
    query = query.strip()
    if not query or top_k <= 0:
        return []
    if not -1.0 <= score_threshold <= 1.0:
        raise ValueError("score_threshold must be between -1 and 1")

    candidate_limit = max(top_k * 2, top_k)
    dense_results, sparse_results = _run_retrievers(query, candidate_limit)
    best_cosine = float(dense_results[0]["score"]) if dense_results else 0.0

    # Fallback decision happens before fusion because RRF scores express rank,
    # not absolute relevance. PageIndex may itself use the offline structural
    # fallback when its optional API is unavailable.
    if best_cosine < score_threshold:
        fallback = pageindex_search(query, top_k=top_k)
        if fallback:
            return fallback[:top_k]

    merged = rerank_rrf(
        [dense_results, sparse_results], top_k=candidate_limit
    )
    for item in merged:
        item["source"] = "hybrid"
        item["metadata"] = {
            **item.get("metadata", {}),
            "best_query_cosine": round(best_cosine, 6),
        }

    if use_reranking and merged:
        final_results = rerank(
            query, merged, top_k=top_k, method=RERANK_METHOD
        )
    else:
        final_results = merged[:top_k]
    for item in final_results:
        item["source"] = "hybrid"
    return final_results[:top_k]


if __name__ == "__main__":
    queries = [
        "What is the tuition fee at VinUniversity?",
        "How do I use library services?",
        "What support is available for international students?",
        "xyzabc123nonsense",
    ]
    for query in queries:
        print(f"\nQuery: {query}\n" + "-" * 60)
        for index, result in enumerate(retrieve(query, top_k=3), start=1):
            print(
                f"{index}. [{result['score']:.3f}] [{result['source']}] "
                f"{result['content'][:80]}..."
            )
