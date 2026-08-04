"""Task 4: load, chunk, embed, and persist the University Services corpus."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path


STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
LANDING_DIR = Path(__file__).parent.parent / "data" / "landing"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"

# Recursive splitting preserves paragraphs where possible and still handles long
# PDF-extracted lines. 800 characters gives enough policy context; 120 characters
# of overlap keeps sentences crossing a boundary retrievable without excessive
# duplication.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
CHUNKING_METHOD = "recursive"

# This 384-dimensional SentenceTransformer is substantially smaller than BGE-M3
# and supports both Vietnamese and English, matching this bilingual corpus.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384

VECTOR_STORE = "chromadb"
COLLECTION_NAME = "university_services_docs"
INDEX_BATCH_SIZE = 100


def load_documents() -> list[dict]:
    """Load non-empty Markdown documents with normalized source metadata."""
    documents: list[dict] = []
    if not STANDARDIZED_DIR.exists():
        return documents

    for path in sorted(STANDARDIZED_DIR.rglob("*.md")):
        if path.name.startswith("."):
            continue
        content = path.read_text(encoding="utf-8-sig").strip()
        if not content:
            continue
        relative = path.relative_to(STANDARDIZED_DIR).as_posix()
        doc_type = relative.split("/", 1)[0] if "/" in relative else "unknown"
        pdf_path = LANDING_DIR / doc_type / f"{path.stem}.pdf"
        documents.append(
            {
                "content": content,
                "metadata": {
                    "source": path.name,
                    "source_path": relative,
                    "doc_type": doc_type,
                    "type": doc_type,
                    "pdf_path": (
                        pdf_path.relative_to(LANDING_DIR.parent).as_posix()
                        if pdf_path.is_file()
                        else ""
                    ),
                },
            }
        )
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split documents recursively and retain source metadata per chunk."""
    if not documents:
        return []
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
    )
    chunks: list[dict] = []
    for document in documents:
        parts = splitter.split_text(document["content"])
        for index, content in enumerate(parts):
            clean_content = content.strip()
            if not clean_content:
                continue
            chunks.append(
                {
                    "content": clean_content,
                    "metadata": {
                        **document.get("metadata", {}),
                        "chunk_index": index,
                        "chunk_count": len(parts),
                    },
                }
            )
    return chunks


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the shared embedding model once per process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Return copies of chunks containing normalized embedding vectors."""
    if not chunks:
        return []
    model = get_embedding_model()
    vectors = model.encode(
        [chunk["content"] for chunk in chunks],
        batch_size=32,
        show_progress_bar=len(chunks) > 50,
        normalize_embeddings=True,
    )
    output = []
    for chunk, vector in zip(chunks, vectors):
        enriched = {**chunk, "metadata": dict(chunk.get("metadata", {}))}
        enriched["embedding"] = vector.tolist()
        output.append(enriched)
    return output


def get_client():
    """Create a persistent local Chroma client."""
    import chromadb

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection():
    """Open the cosine collection without downloading an embedding function."""
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def _chunk_id(chunk: dict) -> str:
    metadata = chunk.get("metadata", {})
    identity = (
        f"{metadata.get('source_path', metadata.get('source', 'document'))}:"
        f"{metadata.get('chunk_index', 0)}:{chunk['content']}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def index_to_vectorstore(chunks: list[dict]):
    """Replace the managed collection and upsert chunks in batches of 100."""
    if any("embedding" not in chunk for chunk in chunks):
        raise ValueError("All chunks must contain an embedding before indexing")

    client = get_client()
    existing_names = {
        item if isinstance(item, str) else item.name
        for item in client.list_collections()
    }
    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )
    for start in range(0, len(chunks), INDEX_BATCH_SIZE):
        batch = chunks[start : start + INDEX_BATCH_SIZE]
        collection.upsert(
            ids=[_chunk_id(chunk) for chunk in batch],
            documents=[chunk["content"] for chunk in batch],
            embeddings=[chunk["embedding"] for chunk in batch],
            metadatas=[chunk.get("metadata", {}) for chunk in batch],
        )
    return collection


def run_pipeline():
    """Run the complete Task 4 pipeline and return the indexed collection."""
    print("=" * 60)
    print(f"Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"Embedding: {EMBEDDING_MODEL} ({EMBEDDING_DIM} dimensions)")
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    if not documents:
        raise RuntimeError(f"No Markdown documents found under {STANDARDIZED_DIR}")
    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")
    embedded = embed_chunks(chunks)
    collection = index_to_vectorstore(embedded)
    print(f"Indexed {collection.count()} chunks in {CHROMA_DIR}")
    return collection


if __name__ == "__main__":
    run_pipeline()
