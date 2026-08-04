"""Task 5: dense semantic retrieval and a local HyDE-style query expansion."""

from __future__ import annotations

from .task4_chunking_indexing import get_collection, get_embedding_model


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """Search the persistent Chroma collection using cosine similarity."""
    query = query.strip()
    if not query or top_k <= 0:
        return []

    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []
    vector = get_embedding_model().encode(
        query, normalize_embeddings=True
    ).tolist()
    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    output = []
    for content, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        output.append(
            {
                "content": content,
                "score": round(max(-1.0, min(1.0, 1.0 - float(distance))), 6),
                "metadata": metadata or {},
            }
        )
    return sorted(output, key=lambda item: item["score"], reverse=True)[:top_k]


def hyde_search(query: str, top_k: int = 10) -> list[dict]:
    """Expand a question into a hypothetical policy passage, then retrieve.

    This deterministic local variant avoids an LLM/API dependency while giving
    the embedder a document-like query with University Services terminology.
    """
    query = query.strip()
    if not query:
        return []
    hypothetical_document = (
        "University policy and student service guidance. "
        f"This document explains the rules, eligibility, process, deadlines, "
        f"fees, contacts, and support related to: {query}"
    )
    results = semantic_search(hypothetical_document, top_k=top_k)
    for item in results:
        item["metadata"] = {**item.get("metadata", {}), "search_method": "hyde-local"}
    return results


if __name__ == "__main__":
    for item in semantic_search("what is the tuition fee", top_k=5):
        print(f"[{item['score']:.3f}] {item['content'][:100]}...")
