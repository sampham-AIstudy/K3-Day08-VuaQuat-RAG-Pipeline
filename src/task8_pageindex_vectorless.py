"""Task 8: PageIndex integration with an offline structural fallback."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
REPO_DIR = Path(__file__).resolve().parents[1]
STANDARDIZED_DIR = REPO_DIR / "data" / "standardized"
LANDING_DIR = REPO_DIR / "data" / "landing"
DOC_IDS_PATH = REPO_DIR / "pageindex_doc_ids.json"
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
HEADING_PATTERN = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")


def _client():
    if not PAGEINDEX_API_KEY:
        raise RuntimeError("PAGEINDEX_API_KEY is not configured in .env")
    try:
        from pageindex.client import PageIndexClient
    except ImportError as error:
        raise RuntimeError("Install PageIndex with: pip install pageindex") from error
    return PageIndexClient(api_key=PAGEINDEX_API_KEY)


def _load_doc_ids() -> dict[str, str]:
    if not DOC_IDS_PATH.is_file():
        return {}
    data = json.loads(DOC_IDS_PATH.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in data.items() if value}


def _save_doc_ids(doc_ids: dict[str, str]) -> None:
    DOC_IDS_PATH.write_text(
        json.dumps(doc_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def upload_documents() -> dict[str, str]:
    """Upload landing PDFs and persist their PageIndex document IDs."""
    client = _client()
    doc_ids = _load_doc_ids()
    pdfs = sorted(LANDING_DIR.rglob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"No PDFs found under {LANDING_DIR}")

    for pdf_path in pdfs:
        relative = pdf_path.relative_to(REPO_DIR).as_posix()
        if relative in doc_ids:
            continue
        response = client.submit_document(str(pdf_path))
        document_id = response.get("doc_id") or response.get("id")
        if not document_id:
            raise RuntimeError(f"PageIndex did not return a document ID for {pdf_path}")
        doc_ids[relative] = str(document_id)
        _save_doc_ids(doc_ids)
        print(f"Uploaded: {relative} -> {document_id}")
    return doc_ids


def _parse_retrieval(response: dict, document_id: str) -> list[dict]:
    parsed = []
    for node in response.get("retrieved_nodes", []) or []:
        for group in node.get("relevant_contents", []) or []:
            if isinstance(group, dict):
                group = [group]
            for item in group:
                content = str(item.get("relevant_content", "")).strip()
                if not content:
                    continue
                parsed.append(
                    {
                        "content": content,
                        "metadata": {
                            "section": item.get("section_title", ""),
                            "doc_id": document_id,
                            "backend": "pageindex-api",
                        },
                        "source": "pageindex",
                    }
                )
    return parsed


def _remote_search(query: str, top_k: int) -> list[dict]:
    client = _client()
    doc_ids = _load_doc_ids() or upload_documents()
    results = []
    for document_id in doc_ids.values():
        submitted = client.submit_query(doc_id=document_id, query=query)
        retrieval_id = submitted.get("retrieval_id") or submitted.get("id")
        if not retrieval_id:
            continue
        retrieval = {}
        for _ in range(30):
            retrieval = client.get_retrieval(retrieval_id)
            status = str(retrieval.get("status", "")).casefold()
            if status in {"completed", "success", "succeeded"}:
                break
            if status in {"failed", "error"}:
                break
            time.sleep(1)
        results.extend(_parse_retrieval(retrieval, document_id))
        if len(results) >= top_k:
            break
    for rank, item in enumerate(results, start=1):
        item["score"] = round(1.0 / rank, 6)
    return results[:top_k]


def _sections(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    matches = list(HEADING_PATTERN.finditer(text))
    if not matches:
        return [(path.stem.replace("-", " ").title(), text)]
    sections = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(2).strip(), text[start:end].strip()))
    return sections


def _local_structural_search(query: str, top_k: int) -> list[dict]:
    """Rank document sections without vectors when PageIndex is unavailable."""
    query_terms = set(TOKEN_PATTERN.findall(query.casefold()))
    if not query_terms:
        return []
    candidates = []
    for path in sorted(STANDARDIZED_DIR.rglob("*.md")):
        for section, content in _sections(path):
            if not content:
                continue
            title_terms = set(TOKEN_PATTERN.findall(section.casefold()))
            body_terms = set(TOKEN_PATTERN.findall(content.casefold()))
            title_overlap = len(query_terms & title_terms)
            body_overlap = len(query_terms & body_terms)
            phrase_bonus = 2 if query.casefold() in content.casefold() else 0
            raw_score = title_overlap * 3 + body_overlap + phrase_bonus
            if raw_score <= 0:
                continue
            candidates.append((raw_score, path, section, content))
    candidates.sort(key=lambda item: (-item[0], item[1].as_posix(), item[2]))
    maximum = candidates[0][0] if candidates else 1
    return [
        {
            "content": content,
            "score": round(score / maximum, 6),
            "metadata": {
                "source": path.name,
                "source_path": path.relative_to(STANDARDIZED_DIR).as_posix(),
                "section": section,
                "backend": "local-structural-fallback",
            },
            "source": "pageindex",
        }
        for score, path, section, content in candidates[:top_k]
    ]


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """Query PageIndex when configured, otherwise use local vectorless search."""
    query = query.strip()
    if not query or top_k <= 0:
        return []
    if PAGEINDEX_API_KEY:
        try:
            remote_results = _remote_search(query, top_k)
            if remote_results:
                return remote_results
        except Exception as error:  # Optional remote service must not break retrieval.
            print(f"PageIndex API unavailable; using local structural fallback: {error}")
    return _local_structural_search(query, top_k)


if __name__ == "__main__":
    backend = "PageIndex API" if PAGEINDEX_API_KEY else "local structural fallback"
    print(f"Backend: {backend}")
    for result in pageindex_search("tuition fee payment methods", top_k=3):
        print(f"[{result['score']:.3f}] {result['content'][:100]}...")
