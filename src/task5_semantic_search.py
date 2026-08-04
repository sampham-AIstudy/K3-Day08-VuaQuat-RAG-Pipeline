"""Task 5: dense semantic retrieval over the Task 4 Chroma index."""

from __future__ import annotations

import argparse
from typing import Any

try:
    from .task4_chunking_indexing import (
        COLLECTION_NAME,
        EMBEDDING_DIM,
        EMBEDDING_MODEL,
        encode_texts,
        get_collection,
        is_usable_text,
    )
except ImportError:  # Support: python src/task5_semantic_search.py
    from task4_chunking_indexing import (  # type: ignore
        COLLECTION_NAME,
        EMBEDDING_DIM,
        EMBEDDING_MODEL,
        encode_texts,
        get_collection,
        is_usable_text,
    )


def _validate_index(collection: Any) -> None:
    if collection.count() == 0:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' is empty. Run Task 4 first."
        )

    metadata = collection.metadata or {}
    stored_model = metadata.get("embedding_model")
    stored_dim = metadata.get("embedding_dimension")
    if stored_model and stored_model != EMBEDDING_MODEL:
        raise RuntimeError(
            f"Embedding model mismatch: index={stored_model}, search={EMBEDDING_MODEL}"
        )
    if stored_dim and int(stored_dim) != EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: index={stored_dim}, search={EMBEDDING_DIM}"
        )


def semantic_search(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Return the most semantically similar chunks, sorted by score.

    Args:
        query: Non-empty Vietnamese or English query string.
        top_k: Maximum number of chunks to return; must be positive.

    Returns:
        A list of ``{'content': str, 'score': float, 'metadata': dict}``.
        Scores are cosine similarities converted from Chroma cosine distances
        and clamped to ``[0, 1]`` for a stable downstream relevance threshold.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    collection = get_collection(create_if_missing=False)
    _validate_index(collection)
    # Fetch a wider pool because extraction-quality filtering can remove noisy
    # PDF chunks before they reach the reranker or user interface.
    n_results = min(max(top_k * 3, top_k), collection.count())

    query_embedding = encode_texts([query.strip()], show_progress_bar=False)[0]
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for content, metadata, distance in zip(
        documents, metadatas, distances, strict=True
    ):
        if not is_usable_text(str(content)):
            continue
        # With hnsw:space=cosine, Chroma returns distance = 1 - similarity.
        score = max(0.0, min(1.0, 1.0 - float(distance)))
        results.append(
            {
                "content": str(content),
                "score": round(score, 6),
                "metadata": dict(metadata or {}),
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="Hoc phi VinUni duoc thanh toan nhu the nao?")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    for rank, result in enumerate(semantic_search(args.query, args.top_k), start=1):
        source = result["metadata"].get("source", "unknown")
        preview = result["content"].replace("\n", " ")[:140]
        print(f"{rank}. [{result['score']:.4f}] {source}\n   {preview}")


if __name__ == "__main__":
    main()
