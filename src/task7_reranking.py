"""Task 7: RRF, optional Jina cross-encoder, and MMR reranking."""

from __future__ import annotations

import math
import os
import re

from dotenv import load_dotenv


load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY", "")
RRF_K = 60
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def _tokens(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.casefold()))


def _candidate_key(item: dict) -> str:
    """Prefer stable source/chunk identity and fall back to exact content."""
    metadata = item.get("metadata", {}) or {}
    source = metadata.get("source_path") or metadata.get("source")
    chunk_index = metadata.get("chunk_index")
    if source is not None and chunk_index is not None:
        return f"{source}::{chunk_index}"
    return item.get("content", "")


def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """Rerank through Jina; fall back to local RRF if no API key is configured."""
    if not candidates or top_k <= 0:
        return []
    if not JINA_API_KEY:
        return rerank(query, candidates, top_k=top_k, method="rrf")

    import requests

    response = requests.post(
        "https://api.jina.ai/v1/rerank",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-reranker-v2-base-multilingual",
            "query": query,
            "documents": [item.get("content", "") for item in candidates],
            "top_n": min(top_k, len(candidates)),
        },
        timeout=30,
    )
    response.raise_for_status()
    results = response.json().get("results", [])
    reranked = []
    for result in results:
        index = int(result["index"])
        item = {**candidates[index], "metadata": dict(candidates[index].get("metadata", {}))}
        item["score"] = round(float(result["relevance_score"]), 6)
        item["metadata"]["rerank_method"] = "jina-cross-encoder"
        reranked.append(item)
    return sorted(reranked, key=lambda item: item["score"], reverse=True)[:top_k]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """Select relevant but non-redundant candidates using cosine-based MMR."""
    if not 0.0 <= lambda_param <= 1.0:
        raise ValueError("lambda_param must be between 0 and 1")
    if top_k <= 0:
        return []
    if any("embedding" not in item for item in candidates):
        raise ValueError("MMR candidates must contain an embedding")

    selected: list[int] = []
    remaining = list(range(len(candidates)))
    scores: dict[int, float] = {}
    while remaining and len(selected) < top_k:
        best_index = remaining[0]
        best_score = float("-inf")
        for index in remaining:
            relevance = _cosine(query_embedding, candidates[index]["embedding"])
            redundancy = max(
                (_cosine(candidates[index]["embedding"], candidates[chosen]["embedding"])
                 for chosen in selected),
                default=0.0,
            )
            score = lambda_param * relevance - (1.0 - lambda_param) * redundancy
            if score > best_score:
                best_index, best_score = index, score
        selected.append(best_index)
        remaining.remove(best_index)
        scores[best_index] = best_score

    output = []
    for index in selected:
        item = {**candidates[index], "metadata": dict(candidates[index].get("metadata", {}))}
        item["score"] = round(scores[index], 6)
        item["metadata"]["rerank_method"] = "mmr"
        output.append(item)
    return output


def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int = 5, k: int = RRF_K
) -> list[dict]:
    """Fuse rankings with RRF(d) = sum(1 / (k + rank)), using one-based ranks."""
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be positive")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    best_rank: dict[str, int] = {}
    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, item in enumerate(ranked_list, start=1):
            key = _candidate_key(item)
            if not key or key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            best_rank[key] = min(rank, best_rank.get(key, rank))
            items.setdefault(key, item)

    ordered = sorted(scores, key=lambda key: (-scores[key], best_rank[key], key))
    output = []
    for key in ordered[:top_k]:
        original = items[key]
        item = {**original, "metadata": dict(original.get("metadata", {}))}
        item["score"] = round(scores[key], 6)
        item["metadata"]["rerank_method"] = "rrf"
        item["metadata"]["rrf_k"] = k
        output.append(item)
    return output


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "rrf",
) -> list[dict]:
    """Unified reranker with an offline RRF default."""
    if not candidates or top_k <= 0:
        return []
    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    if method == "mmr":
        from .task4_chunking_indexing import get_embedding_model

        model = get_embedding_model()
        query_embedding = model.encode(query, normalize_embeddings=True).tolist()
        enriched = []
        missing = [item for item in candidates if "embedding" not in item]
        vectors = model.encode(
            [item.get("content", "") for item in missing], normalize_embeddings=True
        ) if missing else []
        vector_iterator = iter(vectors)
        for item in candidates:
            enriched.append(item if "embedding" in item else {**item, "embedding": next(vector_iterator).tolist()})
        return rerank_mmr(query_embedding, enriched, top_k=top_k)
    if method == "rrf":
        query_terms = _tokens(query)
        lexical_order = sorted(
            candidates,
            key=lambda item: (
                len(query_terms & _tokens(item.get("content", ""))),
                float(item.get("score", 0.0)),
            ),
            reverse=True,
        )
        return rerank_rrf([candidates, lexical_order], top_k=top_k, k=RRF_K)
    raise ValueError(f"Unknown rerank method: {method}")


if __name__ == "__main__":
    sample = [
        {"content": "Tuition fee payment schedule", "score": 0.8, "metadata": {}},
        {"content": "Scholarship eligibility requirements", "score": 0.6, "metadata": {}},
        {"content": "Library study room booking guide", "score": 0.5, "metadata": {}},
    ]
    for result in rerank("tuition fee payment", sample, top_k=2):
        print(f"[{result['score']:.6f}] {result['content']}")
