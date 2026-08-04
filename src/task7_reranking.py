"""Task 7: rank fusion with Reciprocal Rank Fusion (RRF).

RRF merges retrieval systems without comparing their incompatible raw scores.
For a document ``d`` it computes::

    RRF(d) = sum(1 / (k + rank_r(d)))

``rank_r`` is one-based and ``k=60`` is the standard smoothing constant.  A
chunk returned near the top by both semantic and TF-IDF retrieval therefore
outranks a chunk supported by only one retriever.

RRF scores represent rank consensus, not cosine relevance.  Task 9 must retain
the original dense score when deciding whether to trigger a fallback.
"""

from __future__ import annotations

import argparse
import hashlib
from numbers import Real
from typing import Any


RERANK_METHOD = "rrf"
RRF_K = 60


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _candidate_key(candidate: dict[str, Any]) -> str:
    """Build a stable identity shared by dense and lexical result lists."""
    metadata = candidate.get("metadata") or {}
    chunk_id = metadata.get("chunk_id")
    if chunk_id not in (None, ""):
        return f"chunk:{chunk_id}"

    source = metadata.get("source")
    chunk_index = metadata.get("chunk_index")
    if source not in (None, "") and chunk_index is not None:
        return f"source:{source}#chunk:{chunk_index}"

    # Fallback supports simple candidates used by the lab tests and API callers.
    normalized = " ".join(str(candidate["content"]).split())
    return "content:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _validate_candidate(candidate: Any, location: str) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        raise TypeError(f"{location} must be a dictionary")
    content = candidate.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"{location} must contain non-empty 'content'")
    metadata = candidate.get("metadata", {})
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError(f"{location}['metadata'] must be a dictionary")
    return candidate


def rerank_rrf(
    ranked_lists: list[list[dict[str, Any]]],
    top_k: int = 5,
    k: int = RRF_K,
) -> list[dict[str, Any]]:
    """Fuse multiple ranked candidate lists using one-based RRF ranks.

    A duplicate inside the same ranked list contributes only once, preventing a
    buggy retriever from inflating a document's score.  Duplicates across lists
    contribute once per retriever, which is the intended consensus signal.

    Returned candidates preserve the original content and metadata and add:

    * ``score`` / ``rrf_score``: fused RRF score;
    * ``original_scores``: raw retrieval scores, retained only for diagnostics;
    * ``rrf_ranks``: one-based ranks that contributed to the fused score;
    * ``matched_rankers``: number of result lists containing the candidate.
    """
    _validate_positive_integer(top_k, "top_k")
    _validate_positive_integer(k, "k")
    if not isinstance(ranked_lists, list):
        raise TypeError("ranked_lists must be a list of ranked lists")
    if not ranked_lists:
        return []

    fused: dict[str, dict[str, Any]] = {}
    first_seen_counter = 0

    for list_index, ranked_list in enumerate(ranked_lists):
        if not isinstance(ranked_list, list):
            raise TypeError(f"ranked_lists[{list_index}] must be a list")

        seen_in_list: set[str] = set()
        for rank, raw_candidate in enumerate(ranked_list, start=1):
            candidate = _validate_candidate(
                raw_candidate, f"ranked_lists[{list_index}][{rank - 1}]"
            )
            key = _candidate_key(candidate)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)

            contribution = 1.0 / (k + rank)
            if key not in fused:
                base_candidate = dict(candidate)
                base_candidate["metadata"] = dict(candidate.get("metadata") or {})
                fused[key] = {
                    "candidate": base_candidate,
                    "rrf_score": 0.0,
                    "rrf_ranks": [],
                    "original_scores": [],
                    "contributions": [],
                    "best_rank": rank,
                    "first_seen": first_seen_counter,
                }
                first_seen_counter += 1

            record = fused[key]
            record["rrf_score"] += contribution
            record["rrf_ranks"].append(rank)
            record["best_rank"] = min(record["best_rank"], rank)
            record["contributions"].append(
                {
                    "ranker_index": list_index,
                    "rank": rank,
                    "contribution": contribution,
                }
            )

            original_score = candidate.get("score")
            if isinstance(original_score, Real) and not isinstance(original_score, bool):
                record["original_scores"].append(float(original_score))

            # Merge non-conflicting metadata from later retrievers.
            merged_metadata = record["candidate"]["metadata"]
            for metadata_key, metadata_value in (candidate.get("metadata") or {}).items():
                merged_metadata.setdefault(metadata_key, metadata_value)

    ordered = sorted(
        fused.values(),
        key=lambda record: (
            -record["rrf_score"],
            record["best_rank"],
            record["first_seen"],
        ),
    )

    results: list[dict[str, Any]] = []
    for record in ordered[:top_k]:
        item = dict(record["candidate"])
        score = round(float(record["rrf_score"]), 12)
        item.update(
            {
                "score": score,
                "rrf_score": score,
                "original_scores": record["original_scores"],
                "rrf_ranks": record["rrf_ranks"],
                "matched_rankers": len(record["rrf_ranks"]),
                "rrf_contributions": record["contributions"],
            }
        )
        results.append(item)
    return results


def _coerce_ranked_lists(candidates: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Accept the lab's flat contract plus multi-list input used by hybrid RAG."""
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list")
    if not candidates:
        return []

    if all(isinstance(candidate, dict) for candidate in candidates):
        return [candidates]
    if all(isinstance(candidate, list) for candidate in candidates):
        return candidates  # type: ignore[return-value]
    raise TypeError("candidates must be either a flat list or a list of ranked lists")


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = 5,
    method: str = RERANK_METHOD,
) -> list[dict[str, Any]]:
    """Re-score and reorder candidates with RRF.

    ``query`` is validated for API consistency but is intentionally not used by
    RRF, which depends only on ranks.  Pass ``[dense_results, lexical_results]``
    for true hybrid fusion.  A flat list is treated as one ranked list, preserving
    its order while converting its scores to the RRF scale.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if method.lower() != RERANK_METHOD:
        raise ValueError(
            f"Unsupported reranking method '{method}'. This project uses RRF."
        )
    ranked_lists = _coerce_ranked_lists(candidates)
    if not ranked_lists:
        return []
    return rerank_rrf(ranked_lists, top_k=top_k, k=RRF_K)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="tuition fee payment methods")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=10,
        help="Candidates requested from each retriever before fusion",
    )
    args = parser.parse_args()
    _validate_positive_integer(args.candidate_k, "candidate_k")

    try:
        from .task5_semantic_search import semantic_search
        from .task6_lexical_search import lexical_search
    except ImportError:
        from task5_semantic_search import semantic_search  # type: ignore
        from task6_lexical_search import lexical_search  # type: ignore

    dense_results = semantic_search(args.query, top_k=args.candidate_k)
    lexical_results = lexical_search(args.query, top_k=args.candidate_k)
    results = rerank(
        args.query,
        [dense_results, lexical_results],  # type: ignore[arg-type]
        top_k=args.top_k,
    )

    print(
        f"RRF fusion: dense={len(dense_results)}, lexical={len(lexical_results)}, "
        f"k={RRF_K}"
    )
    for rank, result in enumerate(results, start=1):
        source = result.get("metadata", {}).get("source", "unknown")
        ranks = result.get("rrf_ranks", [])
        print(f"{rank}. [{result['score']:.6f}] ranks={ranks} {source}")


if __name__ == "__main__":
    main()
