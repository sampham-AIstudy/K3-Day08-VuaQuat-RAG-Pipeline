"""Task 6: local BM25 and TF-IDF lexical search over Task 4 chunks."""

from __future__ import annotations

import re
from functools import lru_cache

from .task4_chunking_indexing import chunk_documents, load_documents


TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """Tokenize consistently for English and whitespace-delimited Vietnamese."""
    return TOKEN_PATTERN.findall(text.casefold())


def build_bm25_index(corpus: list[dict]):
    """Build BM25Okapi with documented term saturation and length normalization."""
    from rank_bm25 import BM25Okapi

    tokenized = [tokenize(document["content"]) for document in corpus]
    return BM25Okapi(tokenized, k1=BM25_K1, b=BM25_B)


@lru_cache(maxsize=1)
def _corpus() -> tuple[dict, ...]:
    return tuple(chunk_documents(load_documents()))


@lru_cache(maxsize=1)
def _bm25_bundle():
    corpus = list(_corpus())
    return corpus, build_bm25_index(corpus) if corpus else None


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """Return positive BM25 matches sorted by descending score."""
    query_tokens = tokenize(query)
    if not query_tokens or top_k <= 0:
        return []
    corpus, index = _bm25_bundle()
    if not corpus or index is None:
        return []
    scores = index.get_scores(query_tokens)
    ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)
    return [
        {
            "content": corpus[index_value]["content"],
            "score": round(float(score), 6),
            "metadata": corpus[index_value].get("metadata", {}),
        }
        for index_value, score in ranked[:top_k]
        if float(score) > 0
    ]


@lru_cache(maxsize=1)
def _tfidf_bundle():
    from sklearn.feature_extraction.text import TfidfVectorizer

    corpus = list(_corpus())
    if not corpus:
        return corpus, None, None
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(item["content"] for item in corpus)
    return corpus, vectorizer, matrix


def tfidf_search(query: str, top_k: int = 10) -> list[dict]:
    """Return cosine-ranked TF-IDF results for comparison with BM25."""
    if not query.strip() or top_k <= 0:
        return []
    corpus, vectorizer, matrix = _tfidf_bundle()
    if vectorizer is None:
        return []
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    ranked = sorted(enumerate(scores), key=lambda item: float(item[1]), reverse=True)
    return [
        {
            "content": corpus[index]["content"],
            "score": round(float(score), 6),
            "metadata": corpus[index].get("metadata", {}),
        }
        for index, score in ranked[:top_k]
        if float(score) > 0
    ]


if __name__ == "__main__":
    for item in lexical_search("tuition fee payment methods", top_k=5):
        print(f"[{item['score']:.3f}] {item['content'][:100]}...")
