"""Task 8: PageIndex vectorless RAG fallback.

The implementation uses the current PageIndex Python SDK:

* upload a curated set of high-value source PDFs;
* persist document IDs and hashes in a local manifest;
* skip remote duplicates and poll processing status;
* query all ready documents with PageIndex's multi-document Chat API;
* normalize evidence to the retrieval contract used by Task 9.

PageIndex's older ``/retrieval`` endpoint is intentionally not used because the
official documentation now recommends the agentic Chat API for new projects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LANDING_LEGAL_DIR = PROJECT_ROOT / "data" / "landing" / "legal"
PAGEINDEX_DATA_DIR = PROJECT_ROOT / "data" / "pageindex"
PAGEINDEX_MANIFEST_PATH = PAGEINDEX_DATA_DIR / "documents.json"

load_dotenv(PROJECT_ROOT / ".env")
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "").strip()

# A free PageIndex trial supports up to 200 active pages.  This curated default
# covers the core student-service domains without uploading all 147 source PDFs.
DEFAULT_DOCUMENT_FILENAMES = (
    "VU_TS03.VN_Quy-dinh-tai-chinh-va-Bieu-phi_AY26-27_22.7.2026_Student.pdf",
    "VU_HT03.EN_Academic-Regulations-For-Full-Time-Undergraduate-Programs_30102024.pdf",
    "GDL-SAM-004-V2.1_Guidelines-for-maintaining-entry-scholarship-and-financial-aid-support_4.9.2025.pdf",
    "GDL-SAM-008_Residential-Life-Guideline_07.8.2025.pdf",
    "Course-Registration_Handbook.pdf",
    "POL-LLR-001-V4.0_Library-Access-Services-Policy_9.7.2025_Clean.pdf",
)

DEFAULT_POLL_INTERVAL_SECONDS = 10.0
DEFAULT_PROCESSING_TIMEOUT_SECONDS = 900.0
MAX_QUERY_DOCUMENTS = 10
TERMINAL_STATUSES = {"completed", "failed", "error"}


def _api_key() -> str:
    """Read the key at call time so tests and long-lived apps can update env."""
    if os.getenv("PAGEINDEX_DISABLE", "").strip().lower() in {"1", "true", "yes"}:
        return ""
    return os.getenv("PAGEINDEX_API_KEY", PAGEINDEX_API_KEY).strip()


def get_pageindex_client(api_key: str | None = None):
    """Create an authenticated PageIndex SDK client."""
    key = (api_key or _api_key()).strip()
    if not key:
        raise RuntimeError(
            "PAGEINDEX_API_KEY is not configured. Add it to .env; obtain one at "
            "https://dash.pageindex.ai/api-keys"
        )
    try:
        from pageindex import PageIndexClient
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'pageindex'. Install it with: pip install pageindex"
        ) from exc
    return PageIndexClient(api_key=key)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _empty_manifest() -> dict[str, Any]:
    return {"version": 1, "updated_at": None, "documents": []}


def load_pageindex_manifest() -> dict[str, Any]:
    if not PAGEINDEX_MANIFEST_PATH.exists():
        return _empty_manifest()
    try:
        data = json.loads(PAGEINDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Invalid PageIndex manifest: {PAGEINDEX_MANIFEST_PATH}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
        raise RuntimeError(f"Invalid PageIndex manifest schema: {PAGEINDEX_MANIFEST_PATH}")
    return data


def save_pageindex_manifest(manifest: dict[str, Any]) -> None:
    PAGEINDEX_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary_path = PAGEINDEX_MANIFEST_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(PAGEINDEX_MANIFEST_PATH)


def get_default_document_paths() -> list[Path]:
    paths = [LANDING_LEGAL_DIR / name for name in DEFAULT_DOCUMENT_FILENAMES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing curated PageIndex documents: " + ", ".join(missing))
    return paths


def _normalize_document_paths(document_paths: Iterable[str | Path] | None) -> list[Path]:
    paths = get_default_document_paths() if document_paths is None else [Path(p) for p in document_paths]
    normalized: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        if not resolved.is_file():
            raise FileNotFoundError(f"PageIndex source document not found: {resolved}")
        if resolved.suffix.lower() != ".pdf":
            raise ValueError(f"PageIndex cloud document upload requires PDF: {resolved}")
        seen.add(resolved)
        normalized.append(resolved)
    if not normalized:
        raise ValueError("No documents were selected for PageIndex upload")
    return normalized


def list_remote_documents(client: Any) -> list[dict[str, Any]]:
    """Fetch every remote document using the SDK's paginated API."""
    documents: list[dict[str, Any]] = []
    offset = 0
    while True:
        response = client.list_documents(limit=100, offset=offset)
        page = response.get("documents") or []
        if not isinstance(page, list):
            raise RuntimeError("PageIndex list_documents returned an invalid schema")
        documents.extend(item for item in page if isinstance(item, dict))
        total = int(response.get("total", len(documents)))
        if not page or len(documents) >= total:
            break
        offset += len(page)
    return documents


def _remote_id(document: dict[str, Any]) -> str:
    return str(document.get("id") or document.get("doc_id") or "")


def _remote_name(document: dict[str, Any]) -> str:
    return str(document.get("name") or document.get("doc_name") or "")


def _upsert_manifest_entry(manifest: dict[str, Any], entry: dict[str, Any]) -> None:
    documents = manifest["documents"]
    for index, current in enumerate(documents):
        if current.get("doc_id") == entry.get("doc_id") or (
            current.get("source_path") == entry.get("source_path")
            and current.get("sha256") == entry.get("sha256")
        ):
            documents[index] = {**current, **entry}
            return
    documents.append(entry)


def refresh_document_statuses(
    client: Any | None = None, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Synchronize local manifest statuses with PageIndex."""
    client = client or get_pageindex_client()
    manifest = manifest or load_pageindex_manifest()
    remote_by_id = {
        _remote_id(document): document
        for document in list_remote_documents(client)
        if _remote_id(document)
    }
    for entry in manifest["documents"]:
        remote = remote_by_id.get(str(entry.get("doc_id", "")))
        if not remote:
            entry["status"] = "missing_remote"
            continue
        entry["status"] = str(remote.get("status") or entry.get("status") or "unknown")
        entry["page_count"] = remote.get("pageNum", entry.get("page_count"))
        entry["description"] = remote.get("description", entry.get("description"))
        entry["remote_name"] = _remote_name(remote) or entry.get("remote_name")
    save_pageindex_manifest(manifest)
    return manifest


def wait_for_documents(
    doc_ids: Iterable[str],
    *,
    client: Any | None = None,
    timeout: float = DEFAULT_PROCESSING_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> dict[str, str]:
    """Poll remote processing status until all selected documents are terminal."""
    if timeout <= 0 or poll_interval <= 0:
        raise ValueError("timeout and poll_interval must be positive")
    client = client or get_pageindex_client()
    pending = {doc_id for doc_id in doc_ids if doc_id}
    statuses: dict[str, str] = {doc_id: "unknown" for doc_id in pending}
    deadline = time.monotonic() + timeout

    while pending:
        remote = {
            _remote_id(document): document for document in list_remote_documents(client)
        }
        for doc_id in list(pending):
            status = str(remote.get(doc_id, {}).get("status") or "unknown").lower()
            statuses[doc_id] = status
            if status in TERMINAL_STATUSES:
                pending.remove(doc_id)
        if not pending:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"PageIndex processing timed out; pending document IDs: {sorted(pending)}"
            )
        time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
    return statuses


def upload_documents(
    document_paths: Iterable[str | Path] | None = None,
    *,
    wait: bool = False,
    timeout: float = DEFAULT_PROCESSING_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Upload selected PDFs, skip duplicates, and persist their PageIndex IDs.

    With ``document_paths=None`` the curated six-document policy set is used.
    Existing remote files with the same name are adopted into the manifest rather
    than uploaded again.
    """
    client = get_pageindex_client()
    paths = _normalize_document_paths(document_paths)
    manifest = load_pageindex_manifest()
    remote_documents = list_remote_documents(client)
    remote_by_name = {
        _remote_name(document).casefold(): document
        for document in remote_documents
        if _remote_name(document)
    }

    results: list[dict[str, Any]] = []
    for path in paths:
        source_path = path.relative_to(PROJECT_ROOT).as_posix()
        file_hash = _sha256_file(path)
        remote = remote_by_name.get(path.name.casefold())
        uploaded = False

        if remote:
            doc_id = _remote_id(remote)
            status = str(remote.get("status") or "unknown")
        else:
            response = client.submit_document(str(path))
            doc_id = str(response.get("doc_id") or response.get("id") or "")
            if not doc_id:
                raise RuntimeError(f"PageIndex upload returned no doc_id for {path.name}")
            status = str(response.get("status") or "queued")
            uploaded = True
            remote_by_name[path.name.casefold()] = {
                "id": doc_id,
                "name": path.name,
                "status": status,
            }

        entry = {
            "doc_id": doc_id,
            "source_path": source_path,
            "remote_name": path.name,
            "sha256": file_hash,
            "status": status,
            "uploaded_at": datetime.now(timezone.utc).isoformat() if uploaded else None,
        }
        _upsert_manifest_entry(manifest, entry)
        save_pageindex_manifest(manifest)
        results.append({**entry, "uploaded": uploaded})

    if wait:
        statuses = wait_for_documents(
            [result["doc_id"] for result in results], client=client, timeout=timeout
        )
        for result in results:
            result["status"] = statuses.get(result["doc_id"], result["status"])
        refresh_document_statuses(client=client, manifest=manifest)
    return results


def get_ready_documents(client: Any | None = None) -> list[dict[str, Any]]:
    """Return completed PageIndex documents, preferring the local curated set."""
    client = client or get_pageindex_client()
    remote = list_remote_documents(client)
    completed = [
        document
        for document in remote
        if str(document.get("status", "")).lower() == "completed"
    ]
    if not completed:
        return []

    manifest = load_pageindex_manifest()
    preferred_ids = {
        str(entry.get("doc_id"))
        for entry in manifest.get("documents", [])
        if entry.get("doc_id")
    }
    preferred = [doc for doc in completed if _remote_id(doc) in preferred_ids]
    selected = preferred or completed
    return selected[:MAX_QUERY_DOCUMENTS]


def _extract_json_value(text: str) -> Any | None:
    """Extract the first JSON object/array, tolerating Markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
            return value
        except json.JSONDecodeError:
            continue
    return None


def _chat_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("PageIndex Chat API returned no choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("PageIndex Chat API returned empty content")
    return content.strip()


def _normalize_chat_results(
    response: dict[str, Any], query: str, top_k: int
) -> list[dict[str, Any]]:
    content = _chat_content(response)
    parsed = _extract_json_value(content)
    if isinstance(parsed, dict):
        raw_results = parsed.get("results") or parsed.get("evidence") or []
    elif isinstance(parsed, list):
        raw_results = parsed
    else:
        raw_results = []

    results: list[dict[str, Any]] = []
    if isinstance(raw_results, list):
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            evidence = item.get("content") or item.get("relevant_content") or item.get("text")
            if not isinstance(evidence, str) or not evidence.strip():
                continue
            rank = len(results) + 1
            results.append(
                {
                    "content": evidence.strip(),
                    # PageIndex does not expose similarity; this is a rank proxy.
                    "score": round(1.0 / rank, 6),
                    "metadata": {
                        "retrieval_method": "pageindex_chat",
                        "score_type": "reciprocal_rank_proxy",
                        "query": query,
                        "section": item.get("section") or item.get("title"),
                        "document": item.get("document") or item.get("document_name"),
                        "doc_id": item.get("doc_id"),
                        "page": item.get("page") or item.get("page_index"),
                        "citation": item.get("citation"),
                    },
                    "source": "pageindex",
                }
            )
            if len(results) >= top_k:
                break

    # A plain grounded answer is still useful as fallback if the beta API does
    # not follow the requested JSON schema.
    if not results:
        results.append(
            {
                "content": content,
                "score": 1.0,
                "metadata": {
                    "retrieval_method": "pageindex_chat",
                    "score_type": "single_answer_proxy",
                    "query": query,
                },
                "source": "pageindex",
            }
        )
    return results[:top_k]


def pageindex_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Run agentic, structure-aware retrieval across ready PageIndex documents.

    This function is deliberately fail-soft because Task 9 uses it as a fallback:
    missing credentials, no completed documents, or a temporary API failure returns
    ``[]`` rather than masking otherwise valid hybrid retrieval results.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not _api_key():
        return []

    try:
        client = get_pageindex_client()
        ready_documents = get_ready_documents(client)
        if not ready_documents:
            return []
        doc_ids = [_remote_id(document) for document in ready_documents if _remote_id(document)]
        scoped_ids: str | list[str] = doc_ids[0] if len(doc_ids) == 1 else doc_ids

        prompt = f"""You are a retrieval component for a university policy RAG system.
Find up to {top_k} pieces of evidence that directly help answer the query below.
Reason over document structure and section hierarchy. Prefer policy text over a
general answer. Return JSON only, with this schema:
{{"results":[{{"content":"evidence text","section":"section title","document":"file name","doc_id":"document id","page":1,"citation":"citation if available"}}]}}
Do not invent evidence. Return {{"results":[]}} if the documents do not contain it.

Query: {query.strip()}"""
        response = client.chat_completions(
            messages=[{"role": "user", "content": prompt}],
            doc_id=scoped_ids,
            stream=False,
            temperature=0.0,
            enable_citations=True,
        )
        if not isinstance(response, dict):
            raise RuntimeError("PageIndex returned an unexpected streaming response")
        return _normalize_chat_results(response, query.strip(), top_k)
    except Exception as exc:
        warnings.warn(f"PageIndex fallback unavailable: {exc}", RuntimeWarning, stacklevel=2)
        return []


def _print_upload_results(results: list[dict[str, Any]]) -> None:
    for result in results:
        action = "uploaded" if result["uploaded"] else "reused"
        print(
            f"{action:8} {result['remote_name']} -> {result['doc_id']} "
            f"[{result['status']}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    upload_parser = subparsers.add_parser("upload", help="Upload curated source PDFs")
    upload_parser.add_argument("paths", nargs="*", help="Optional PDF paths")
    upload_parser.add_argument("--wait", action="store_true", help="Wait for processing")
    upload_parser.add_argument("--timeout", type=float, default=DEFAULT_PROCESSING_TIMEOUT_SECONDS)

    subparsers.add_parser("status", help="Refresh and print document statuses")

    search_parser = subparsers.add_parser("search", help="Query ready PageIndex documents")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args()
    if args.command == "upload":
        selected_paths = args.paths or None
        _print_upload_results(
            upload_documents(selected_paths, wait=args.wait, timeout=args.timeout)
        )
    elif args.command == "status":
        manifest = refresh_document_statuses()
        for document in manifest["documents"]:
            print(
                f"{document.get('status', 'unknown'):10} "
                f"{document.get('doc_id', '')} {document.get('remote_name', '')}"
            )
    elif args.command == "search":
        results = pageindex_search(args.query, top_k=args.top_k)
        for rank, result in enumerate(results, start=1):
            metadata = result["metadata"]
            location = metadata.get("section") or metadata.get("document") or "PageIndex"
            print(f"{rank}. [{result['score']:.4f}] {location}")
            print(f"   {result['content'][:300]}")


if __name__ == "__main__":
    main()
