"""Task 4: chunk every standardized Markdown file and index it in ChromaDB.

The corpus mixes Vietnamese and English policy pages, news, and converted legal
documents.  The configuration below is deliberately shared with Task 5 so that
documents and queries can never be embedded by different models.

Install dependencies with::

    pip install langchain-text-splitters sentence-transformers chromadb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
STANDARDIZED_DIR = PROJECT_ROOT / "data" / "standardized"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
INDEX_MANIFEST_PATH = CHROMA_DIR / "index_manifest.json"

# Markdown headers establish the policy hierarchy first; recursive splitting then
# bounds long sections.  Each chunk repeats its document/section path, while a
# 150-character overlap preserves conditions that cross a boundary.  A 900-char
# budget is enough for one policy clause and remains compact for reranking.
CHUNKING_METHOD = "markdown_header_then_recursive_character"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# paraphrase-multilingual-MiniLM-L12-v2 is a practical multilingual choice for
# this Vietnamese-English corpus and a CPU-only local pipeline.  Its 384-d vectors
# keep indexing/search fast while retaining cross-language semantic similarity.
# Embeddings are L2-normalized before storage; Chroma uses cosine distance.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
EMBEDDING_BATCH_SIZE = 32

VECTOR_STORE = "chromadb"
COLLECTION_NAME = "university_services_docs"
INDEX_BATCH_SIZE = 1000
NON_CONTENT_DIRECTORIES = {"manifests"}


def _require_dependency(module_name: str, install_name: str | None = None):
    """Import an optional runtime dependency with an actionable error."""
    try:
        return __import__(module_name)
    except ImportError as exc:
        package = install_name or module_name
        raise RuntimeError(
            f"Missing dependency '{package}'. Install it with: pip install {package}"
        ) from exc


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _first_markdown_heading(content: str, fallback: str) -> str:
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title[:500]
    return fallback


def is_usable_text(content: str) -> bool:
    """Reject binary-like or badly decoded extraction output before indexing."""
    if not isinstance(content, str) or len(content.strip()) < 40:
        return False
    length = len(content)
    control_count = sum(
        1
        for char in content
        if unicodedata.category(char).startswith("C") and char not in "\n\r\t"
    )
    corruption_count = content.count("\ufffd") + content.count("ï¿½")
    readable_count = sum(
        1 for char in content if char.isalnum() or char.isspace() or unicodedata.category(char).startswith("P")
    )
    return (
        control_count / length <= 0.005
        and corruption_count <= max(3, int(length * 0.003))
        and readable_count / length >= 0.72
    )


def load_documents() -> list[dict[str, Any]]:
    """Load every non-empty ``.md`` file under ``data/standardized``.

    Returns one dictionary per source file.  Paths are stored relative to the
    standardized directory, making metadata portable across machines.
    """
    if not STANDARDIZED_DIR.exists():
        raise FileNotFoundError(
            f"Standardized data directory does not exist: {STANDARDIZED_DIR}"
        )

    documents: list[dict[str, Any]] = []
    for md_file in sorted(STANDARDIZED_DIR.rglob("*.md")):
        relative_path = md_file.relative_to(STANDARDIZED_DIR).as_posix()
        if Path(relative_path).parts[0].casefold() in NON_CONTENT_DIRECTORIES:
            continue
        content = md_file.read_text(encoding="utf-8-sig").strip()
        if not content or not is_usable_text(content):
            continue

        parts = Path(relative_path).parts
        doc_type = parts[0] if len(parts) > 1 else "other"
        content_hash = _sha256(content)
        documents.append(
            {
                "content": content,
                "metadata": {
                    "source": relative_path,
                    "filename": md_file.name,
                    "type": doc_type,
                    "title": _first_markdown_heading(content, md_file.stem),
                    "document_id": _sha256(relative_path)[:24],
                    "content_sha256": content_hash,
                    "document_char_count": len(content),
                },
            }
        )
    return documents


def chunk_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split by Markdown hierarchy, then recursively with contextual overlap."""
    try:
        from langchain_text_splitters import (
            MarkdownHeaderTextSplitter,
            RecursiveCharacterTextSplitter,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'langchain-text-splitters'. Install it with: "
            "pip install langchain-text-splitters"
        ) from exc

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "heading_1"),
            ("##", "heading_2"),
            ("###", "heading_3"),
            ("####", "heading_4"),
        ],
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator=True,
        strip_whitespace=True,
    )

    chunks: list[dict[str, Any]] = []
    for document in documents:
        content = str(document.get("content", "")).strip()
        if not content:
            continue

        metadata = dict(document.get("metadata") or {})
        section_documents = header_splitter.split_text(content)
        contextual_splits: list[tuple[str, str]] = []
        for section_document in section_documents:
            heading_path = " > ".join(
                str(section_document.metadata.get(key, "")).strip()
                for key in ("heading_1", "heading_2", "heading_3", "heading_4")
                if str(section_document.metadata.get(key, "")).strip()
            )
            context_lines = [f"Document: {metadata.get('title', 'Untitled')}"]
            if heading_path:
                context_lines.append(f"Section: {heading_path}")
            contextual_text = "\n".join(context_lines) + "\n\n" + section_document.page_content.strip()
            for split in recursive_splitter.split_text(contextual_text):
                if split.strip() and is_usable_text(split):
                    contextual_splits.append((split.strip(), heading_path))

        for chunk_index, (chunk_text, heading_path) in enumerate(contextual_splits):
            source = str(metadata.get("source", "unknown"))
            chunk_id = _sha256(f"{source}\0{chunk_index}\0{chunk_text}")[:40]
            chunks.append(
                {
                    "id": chunk_id,
                    "content": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_index,
                        "chunk_count": len(contextual_splits),
                        "chunk_char_count": len(chunk_text),
                        "section": heading_path,
                        "quality_checked": True,
                    },
                }
            )
    return chunks


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load and cache the shared multilingual SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'sentence-transformers'. Install it with: "
            "pip install sentence-transformers"
        ) from exc

    # Avoid an unnecessary Hugging Face Hub request (and its authentication
    # warning) when the model is already cached. Fall back to normal download
    # behavior only on the first run of a fresh environment.
    try:
        model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except OSError:
        model = SentenceTransformer(EMBEDDING_MODEL)
    if hasattr(model, "get_embedding_dimension"):
        actual_dim = model.get_embedding_dimension()
    else:  # sentence-transformers < 5.6
        actual_dim = model.get_sentence_embedding_dimension()
    if actual_dim != EMBEDDING_DIM:
        raise ValueError(
            f"Embedding dimension mismatch: configured {EMBEDDING_DIM}, "
            f"but {EMBEDDING_MODEL} returned {actual_dim}"
        )
    return model


def encode_texts(
    texts: list[str], *, show_progress_bar: bool = False
) -> list[list[float]]:
    """Encode text with the configured model and return normalized vectors."""
    if not texts:
        return []
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All texts passed to encode_texts must be non-empty strings")

    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embeddings shaped (n, {EMBEDDING_DIM}), got {embeddings.shape}"
        )
    return embeddings.astype("float32", copy=False).tolist()


def embed_chunks(
    chunks: list[dict[str, Any]], *, show_progress_bar: bool = True
) -> list[dict[str, Any]]:
    """Return chunk dictionaries augmented with their dense embedding."""
    texts = [str(chunk["content"]) for chunk in chunks]
    embeddings = encode_texts(texts, show_progress_bar=show_progress_bar)
    return [
        {**chunk, "embedding": embedding}
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]


def get_chroma_client():
    """Open the local persistent Chroma client."""
    chromadb = _require_dependency("chromadb")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(*, create_if_missing: bool = False):
    """Return the configured Chroma collection.

    Search uses ``create_if_missing=False`` so a missing index is reported rather
    than silently creating an empty collection.
    """
    client = get_chroma_client()
    if create_if_missing:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": EMBEDDING_MODEL,
                "embedding_dimension": EMBEDDING_DIM,
                "chunking_method": CHUNKING_METHOD,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
            },
        )
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' was not found in {CHROMA_DIR}. "
            "Run Task 4 first: python src/task4_chunking_indexing.py"
        ) from exc


def _batches(items: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _validate_collection_configuration(collection) -> None:
    metadata = collection.metadata or {}
    stored_model = metadata.get("embedding_model")
    stored_dim = metadata.get("embedding_dimension")
    if stored_model and stored_model != EMBEDDING_MODEL:
        raise RuntimeError(
            f"Index model mismatch: Chroma uses {stored_model}, code uses {EMBEDDING_MODEL}"
        )
    if stored_dim and int(stored_dim) != EMBEDDING_DIM:
        raise RuntimeError(
            f"Index dimension mismatch: Chroma uses {stored_dim}, code uses {EMBEDDING_DIM}"
        )


def index_to_vectorstore(
    chunks: list[dict[str, Any]], *, rebuild: bool = True
) -> Any:
    """Batch-upsert embedded chunks into a persistent cosine Chroma collection.

    ``rebuild=True`` removes the old collection first, preventing stale chunks
    after documents are changed or deleted.  Embeddings must already be computed,
    so a model/download failure cannot destroy the previous index.
    """
    if not chunks:
        raise ValueError("Cannot index an empty chunk list")
    for chunk in chunks:
        embedding = chunk.get("embedding")
        if not isinstance(embedding, list) or len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Chunk {chunk.get('id', '<unknown>')} has an invalid embedding"
            )

    client = get_chroma_client()
    if rebuild:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = get_collection(create_if_missing=True)
    _validate_collection_configuration(collection)

    for batch in _batches(chunks, INDEX_BATCH_SIZE):
        collection.upsert(
            ids=[str(chunk["id"]) for chunk in batch],
            documents=[str(chunk["content"]) for chunk in batch],
            embeddings=[chunk["embedding"] for chunk in batch],
            metadatas=[dict(chunk["metadata"]) for chunk in batch],
        )

    if collection.count() != len(chunks):
        raise RuntimeError(
            f"Index verification failed: expected {len(chunks)} chunks, "
            f"Chroma contains {collection.count()}"
        )
    return collection


def _write_manifest(document_count: int, chunk_count: int) -> None:
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "collection_name": COLLECTION_NAME,
        "document_count": document_count,
        "chunk_count": chunk_count,
        "chunking_method": CHUNKING_METHOD,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIM,
        "distance_metric": "cosine",
        "standardized_directory": str(STANDARDIZED_DIR),
    }
    INDEX_MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_pipeline(*, rebuild: bool = True) -> dict[str, Any]:
    """Run load -> chunk -> embed -> index and return verified statistics."""
    print("=" * 62)
    print("Task 4: Chunking & Indexing")
    print(f"Chunking : {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"Store    : ChromaDB cosine at {CHROMA_DIR}")
    print("=" * 62)

    documents = load_documents()
    if not documents:
        raise RuntimeError(f"No Markdown documents found under {STANDARDIZED_DIR}")
    print(f"Loaded   : {len(documents)} Markdown documents")

    chunks = chunk_documents(documents)
    if not chunks:
        raise RuntimeError("Chunking produced no chunks")
    print(f"Chunked  : {len(chunks)} chunks")

    embedded_chunks = embed_chunks(chunks, show_progress_bar=True)
    print(f"Embedded : {len(embedded_chunks)} chunks")

    collection = index_to_vectorstore(embedded_chunks, rebuild=rebuild)
    _write_manifest(len(documents), collection.count())
    print(f"Indexed  : {collection.count()} chunks in '{COLLECTION_NAME}'")

    return {
        "documents": len(documents),
        "chunks": collection.count(),
        "collection": COLLECTION_NAME,
        "chroma_dir": str(CHROMA_DIR),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Upsert into the existing collection instead of rebuilding it",
    )
    args = parser.parse_args()
    run_pipeline(rebuild=not args.no_rebuild)


if __name__ == "__main__":
    main()
