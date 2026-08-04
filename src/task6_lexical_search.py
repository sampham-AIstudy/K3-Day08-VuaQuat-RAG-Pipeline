"""Task 6: lexical sparse retrieval using TF-IDF cosine similarity.

Why TF-IDF instead of the default BM25
----------------------------------------
TF-IDF gives every term a weight composed of:

* sublinear TF: ``1 + log(term_count)`` so repetition has diminishing returns;
* smoothed IDF: ``log((1 + n_docs) / (1 + document_frequency)) + 1`` so rare
  terms such as policy IDs, course codes, and voucher codes matter more;
* L2 normalization: the dot product between query and chunk vectors is cosine
  similarity, reducing bias toward long chunks.

Word unigrams preserve exact keywords and codes.  Bigrams also reward exact
phrases such as "tuition fee" and "financial aid".  This complements Task 5:
semantic search handles paraphrases, while TF-IDF is precise for literal terms.
"""

from __future__ import annotations

import argparse
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from .task4_chunking_indexing import chunk_documents, load_documents
except ImportError:  # Support: python src/task6_lexical_search.py
    from task4_chunking_indexing import chunk_documents, load_documents  # type: ignore


LEXICAL_METHOD = "tfidf"
NGRAM_RANGE = (1, 2)
SCORE_EPSILON = 1e-12

# Public for compatibility with the original lab skeleton.  It is populated on
# the first search so importing the module remains cheap.
CORPUS: list[dict[str, Any]] = []


@dataclass(frozen=True)
class TfidfIndex:
    """The fitted vectorizer, sparse matrix, and aligned source chunks."""

    vectorizer: TfidfVectorizer
    matrix: csr_matrix
    corpus: list[dict[str, Any]]

    @property
    def document_count(self) -> int:
        return self.matrix.shape[0]

    @property
    def vocabulary_size(self) -> int:
        return self.matrix.shape[1]


_INDEX: TfidfIndex | None = None
_INDEX_LOCK = threading.Lock()
_TOKEN_RE = re.compile(r"(?u)\b\w(?:[\w./-]*\w)?\b")


def lexical_tokenize(text: str) -> list[str]:
    """Tokenize Unicode text and expand structured identifiers.

    ``GDL-SAM-004-V2.1`` yields the full identifier, individual components,
    and hyphen prefixes including ``gdl-sam-004``.  Users can therefore search
    a policy code with or without its version suffix.
    """
    output: list[str] = []
    for token in _TOKEN_RE.findall(text.casefold()):
        output.append(token)
        if any(separator in token for separator in "-./"):
            output.extend(
                part for part in re.split(r"[-./]+", token) if part
            )
        if "-" in token:
            parts = [part for part in token.split("-") if part]
            output.extend("-".join(parts[:end]) for end in range(2, len(parts)))
    return output


def load_corpus() -> list[dict[str, Any]]:
    """Load and chunk Markdown with the exact Task 4 chunking configuration."""
    documents = load_documents()
    chunks = chunk_documents(documents)
    return [
        {
            "content": str(chunk["content"]),
            "metadata": dict(chunk.get("metadata") or {}),
        }
        for chunk in chunks
        if str(chunk.get("content", "")).strip()
    ]


def _searchable_text(item: dict[str, Any]) -> str:
    """Include a document title once to improve exact policy-name retrieval."""
    content = str(item.get("content", "")).strip()
    metadata = item.get("metadata") or {}
    title = str(metadata.get("title", "")).strip()
    return f"{title}\n{content}" if title else content


def build_tfidf_index(corpus: list[dict[str, Any]]) -> TfidfIndex:
    """Fit a multilingual word unigram/bigram TF-IDF sparse index.

    The Unicode-aware tokenizer keeps Vietnamese words and expands identifiers
    with internal ``-``, ``.`` or ``/`` characters.  No accent stripping is
    used, preserving exact Vietnamese keyword matching.
    """
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("corpus must be a non-empty list")

    cleaned_corpus: list[dict[str, Any]] = []
    texts: list[str] = []
    for position, item in enumerate(corpus):
        if not isinstance(item, dict):
            raise TypeError(f"corpus[{position}] must be a dictionary")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        cleaned = {
            "content": content.strip(),
            "metadata": dict(item.get("metadata") or {}),
        }
        cleaned_corpus.append(cleaned)
        texts.append(_searchable_text(cleaned))

    if not cleaned_corpus:
        raise ValueError("corpus contains no non-empty text")

    vectorizer = TfidfVectorizer(
        analyzer="word",
        tokenizer=lexical_tokenize,
        token_pattern=None,
        lowercase=False,
        strip_accents=None,
        ngram_range=NGRAM_RANGE,
        sublinear_tf=True,
        use_idf=True,
        smooth_idf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts).tocsr()
    return TfidfIndex(vectorizer=vectorizer, matrix=matrix, corpus=cleaned_corpus)


def build_bm25_index(corpus: list[dict[str, Any]]) -> TfidfIndex:
    """Backward-compatible lab-skeleton alias; this project intentionally uses TF-IDF."""
    return build_tfidf_index(corpus)


def get_tfidf_index() -> TfidfIndex:
    """Build the index once per process and return the cached instance."""
    global _INDEX, CORPUS
    if _INDEX is None:
        with _INDEX_LOCK:
            if _INDEX is None:
                CORPUS = load_corpus()
                _INDEX = build_tfidf_index(CORPUS)
    return _INDEX


def reset_tfidf_index() -> None:
    """Clear the process cache after the standardized corpus changes."""
    global _INDEX, CORPUS
    with _INDEX_LOCK:
        _INDEX = None
        CORPUS = []


def lexical_search(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    """Return the top TF-IDF cosine matches sorted by descending score.

    Args:
        query: Non-empty Vietnamese or English query string.
        top_k: Maximum number of positive-score chunks to return.

    Returns:
        A list of ``{'content': str, 'score': float, 'metadata': dict}``.
        Scores are TF-IDF cosine similarities in ``(0, 1]``.  An out-of-
        vocabulary query returns an empty list rather than arbitrary zero-score
        chunks.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    index = get_tfidf_index()
    query_vector = index.vectorizer.transform([query.strip()])
    if query_vector.nnz == 0:
        return []

    # Both matrices are L2-normalized, so their dot product is cosine similarity.
    scores = (index.matrix @ query_vector.T).toarray().ravel()
    positive = np.flatnonzero(scores > SCORE_EPSILON)
    if positive.size == 0:
        return []

    ranked = positive[np.argsort(-scores[positive], kind="stable")][:top_k]
    results: list[dict[str, Any]] = []
    for row_index in ranked:
        item = index.corpus[int(row_index)]
        results.append(
            {
                "content": item["content"],
                "score": round(float(scores[row_index]), 6),
                "metadata": dict(item["metadata"]),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="tuition fee payment methods")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    index = get_tfidf_index()
    print(
        f"TF-IDF index: {index.document_count} chunks, "
        f"{index.vocabulary_size} unigram/bigram features"
    )
    for rank, result in enumerate(lexical_search(args.query, args.top_k), start=1):
        source = result["metadata"].get("source", "unknown")
        preview = result["content"].replace("\n", " ")[:140]
        print(f"{rank}. [{result['score']:.4f}] {source}\n   {preview}")


if __name__ == "__main__":
    main()
