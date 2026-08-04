"""
Collect a broader VinUniversity landing dataset for RAG.

Outputs:
    data/landing/legal/       Public PDF/DOCX files discovered or configured
    data/landing/web_pages/   One JSON file per crawled public page
    data/landing/manifests/   Crawl manifests and run summary

Run:
    python src/collect_vinuni_rag_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.request import Request, urlopen


PROJECT_DIR = Path(__file__).resolve().parent.parent
LANDING_DIR = PROJECT_DIR / "data" / "landing"
LEGAL_DIR = LANDING_DIR / "legal"
WEB_DIR = LANDING_DIR / "web_pages"
MANIFEST_DIR = LANDING_DIR / "manifests"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

ALLOWED_PREFIXES = (
    "https://registrar.vinuni.edu.vn/",
    "https://policy.vinuni.edu.vn/all-policies/",
    "https://policy.vinuni.edu.vn/student-affairs/",
    "https://policy.vinuni.edu.vn/publication/",
    "https://admissions.vinuni.edu.vn/",
    "https://experience.vinuni.edu.vn/",
    "https://library.vinuni.edu.vn/",
    "https://vinuni.edu.vn/",
)

SKIP_URL_PARTS = (
    "/wp-admin/",
    "/wp-login",
    "/cdn-cgi/",
    "facebook.com",
    "youtube.com",
    "linkedin.com",
    "instagram.com",
    "sharepoint.com",
    "forms.office.com",
    "forms.cloud.microsoft",
    "sis.vinuni.edu.vn",
    "canvas",
    "mailto:",
    "tel:",
)

SEED_URLS = [
    "https://registrar.vinuni.edu.vn/",
    "https://registrar.vinuni.edu.vn/academics/policy-regulations/",
    "https://registrar.vinuni.edu.vn/academics/forms-petitions/",
    "https://registrar.vinuni.edu.vn/faqs/",
    "https://registrar.vinuni.edu.vn/announcements-decisions/",
    "https://registrar.vinuni.edu.vn/academics/class-schedule-course-registration/",
    "https://registrar.vinuni.edu.vn/academics/graduation/",
    "https://registrar.vinuni.edu.vn/academics/transfer-credit/",
    "https://policy.vinuni.edu.vn/all-policies/",
    "https://policy.vinuni.edu.vn/student-affairs/",
    "https://policy.vinuni.edu.vn/publication/academic-catalogs/",
    "https://policy.vinuni.edu.vn/all-policies/academic-regulations-for-full-time-undergraduate-programs/",
    "https://policy.vinuni.edu.vn/all-policies/financial-regulations-and-tariff-for-student-2/",
    "https://policy.vinuni.edu.vn/all-policies/criteria-to-maintain-the-entry-scholarship-and-financial-aid-support/",
    "https://policy.vinuni.edu.vn/all-policies/student-academic-integrity/",
    "https://policy.vinuni.edu.vn/all-policies/guidelines-for-thesis-and-dissertation-submission/",
    "https://policy.vinuni.edu.vn/all-policies/procedure-for-undergraduate-graduation-review-and-degree-conferral/",
    "https://admissions.vinuni.edu.vn/tuition-fee/undergraduate/",
    "https://admissions.vinuni.edu.vn/tuition-fee/payment-method/",
    "https://admissions.vinuni.edu.vn/vinuniversity-scholarship-program-academic-year-2026-2027/",
    "https://admissions.vinuni.edu.vn/undergraduate/key-dates/",
    "https://experience.vinuni.edu.vn/new-students/tuition-rates-and-fees/",
    "https://experience.vinuni.edu.vn/new-students/oasis-program/o-orientation/",
    "https://vinuni.edu.vn/student_life/residential-life/dormitory-room/",
    "https://vinuni.edu.vn/student_life/dormitory-activities/",
    "https://library.vinuni.edu.vn/newss/exciting-announcement-from-vinuni-library/",
    "https://library.vinuni.edu.vn/newss/exciting-announcement-from-vinuni-library-2/",
    "https://library.vinuni.edu.vn/events/join-us-for-vinunis-first-open-e-textbook-launch-jan-24/",
    "https://vinuni.edu.vn/graduate-study-scholarship-info-day-2026-at-vinuni-unlock-your-future-realizing-your-postgraduate-aspirations/",
    "https://vinuni.edu.vn/global-research-internship-and-internship-scholarship-opportunities-at-vinuni/",
]

KNOWN_PDFS = {
    "academic-regulations-vinuni.pdf": "https://policy.vinuni.edu.vn/wp-content/uploads/2023/05/VU_HT03.EN_Academic-Regulations-For-Full-Time-Undergraduate-Programs_30102024.pdf",
    "scholarship-maintenance-vinuni.pdf": "https://policy.vinuni.edu.vn/wp-content/uploads/2025/09/GDL-SAM-004-V2.1_Guidelines-for-maintaining-entry-scholarship-and-financial-aid-support_4.9.2025.pdf",
    "thesis-submission-guidelines-vinuni.pdf": "https://policy.vinuni.edu.vn/wp-content/uploads/2026/06/POL-LLR-002_Guidelines-for-Thesis-and-Dissertation-Submission_22072024.pdf",
    "graduation-procedure-vinuni.pdf": "https://policy.vinuni.edu.vn/wp-content/uploads/2024/11/VUNI.90_Quy-trinh-xet-Tot-nghiep-va-cap-bang-Dai-hoc_VN-EN.pdf",
}


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content_type: str
    content: bytes


class LinkAndTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "a" and attr_map.get("href"):
            self.links.append(attr_map["href"] or "")
        if tag in {"p", "br", "li", "h1", "h2", "h3", "tr"}:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in {"p", "li", "h1", "h2", "h3", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = re.sub(r"\s+", " ", data).strip()
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        self.text_parts.append(text)

    @property
    def title(self) -> str:
        return " ".join(self.title_parts).strip()

    @property
    def text(self) -> str:
        raw = " ".join(self.text_parts)
        lines = [line.strip() for line in re.split(r"\n+", raw) if line.strip()]
        return "\n\n".join(lines)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs() -> None:
    for directory in (LEGAL_DIR, WEB_DIR, MANIFEST_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def normalize_url(url: str, base_url: str | None = None) -> str | None:
    if base_url:
        url = urljoin(base_url, url)
    url, _ = urldefrag(url)
    url = url.strip()
    if not url:
        return None
    lowered = url.lower()
    if any(part in lowered for part in SKIP_URL_PARTS):
        return None
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return None
    normalized = parsed._replace(query="").geturl()
    return normalized


def is_allowed_url(url: str) -> bool:
    return any(url.startswith(prefix) for prefix in ALLOWED_PREFIXES)


def is_document_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith((".pdf", ".docx", ".doc"))


def slugify(value: str, max_length: int = 90) -> str:
    value = value.lower()
    value = re.sub(r"https?://", "", value)
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    if not value:
        value = "page"
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{value[:max_length].strip('-')}-{digest}"


def filename_from_url(url: str) -> str:
    path_name = Path(urlparse(url).path).name
    if not path_name:
        path_name = slugify(url)
    path_name = re.sub(r"[^A-Za-z0-9._-]+", "-", path_name)
    return path_name[:160]


def fetch_url(url: str, referer: str | None = None) -> FetchResult:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml,application/pdf,*/*;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    request = Request(url, headers=headers)
    with urlopen(request, timeout=60) as response:
        return FetchResult(
            url=url,
            final_url=response.geturl(),
            status=getattr(response, "status", 200),
            content_type=response.headers.get("content-type", "unknown"),
            content=response.read(),
        )


def looks_like_challenge(text: str) -> bool:
    lowered = text.lower()
    return "enable javascript and cookies to continue" in lowered or "cf_chl" in lowered


def save_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_policy_api_urls(limit: int) -> list[str]:
    urls: list[str] = []
    api_roots = [
        "https://policy.vinuni.edu.vn/wp-json/wp/v2/pages?per_page=100&page={page}",
        "https://policy.vinuni.edu.vn/wp-json/wp/v2/posts?per_page=100&page={page}",
    ]
    for template in api_roots:
        for page in range(1, 6):
            if len(urls) >= limit:
                return urls
            api_url = template.format(page=page)
            try:
                result = fetch_url(api_url)
            except (HTTPError, URLError, TimeoutError, OSError):
                break
            try:
                payload = json.loads(result.content.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                break
            if not isinstance(payload, list) or not payload:
                break
            for item in payload:
                link = item.get("link") if isinstance(item, dict) else None
                normalized = normalize_url(link) if link else None
                if normalized and is_allowed_url(normalized):
                    urls.append(normalized)
    return urls[:limit]


def extract_pdf_links(html: str, base_url: str) -> list[str]:
    parser = LinkAndTextExtractor()
    parser.feed(html)
    links: list[str] = []
    for href in parser.links:
        normalized = normalize_url(href, base_url)
        if normalized and is_document_url(normalized):
            links.append(normalized)
    pattern_links = re.findall(r"https?://[^\s\"'<>]+?\.(?:pdf|docx|doc)", html, flags=re.I)
    for link in pattern_links:
        normalized = normalize_url(link)
        if normalized:
            links.append(normalized)
    return sorted(set(links))


def save_page(result: FetchResult, category: str) -> tuple[Path, list[str], list[str], str]:
    html = result.content.decode("utf-8", errors="replace")
    parser = LinkAndTextExtractor()
    parser.feed(html)
    page_url = result.final_url or result.url
    title = parser.title or slugify(page_url)
    text = parser.text
    discovered_links = []
    for href in parser.links:
        normalized = normalize_url(href, page_url)
        if normalized and is_allowed_url(normalized):
            discovered_links.append(normalized)
    pdf_links = extract_pdf_links(html, page_url)

    payload = {
        "url": result.url,
        "final_url": page_url,
        "title": title,
        "date_crawled": now_iso(),
        "category": category,
        "content_type": result.content_type,
        "content_markdown": text,
        "outgoing_links": sorted(set(discovered_links)),
        "document_links": pdf_links,
    }
    output_path = WEB_DIR / f"{slugify(page_url)}.json"
    save_json(output_path, payload)
    return output_path, sorted(set(discovered_links)), pdf_links, title


def save_document(url: str, referer: str | None = None, filename: str | None = None) -> Path:
    output_name = filename or filename_from_url(url)
    output_path = LEGAL_DIR / output_name
    if output_path.exists() and output_path.stat().st_size > 1024:
        return output_path

    result = fetch_url(url, referer=referer)
    content = result.content
    content_type = result.content_type.lower()
    if not (content.startswith(b"%PDF") or content.startswith(b"PK") or "pdf" in content_type):
        raise ValueError(f"Unexpected document content-type={result.content_type!r}")
    output_path.write_bytes(content)
    return output_path


def categorize_url(url: str) -> str:
    if "policy.vinuni.edu.vn" in url:
        return "policy"
    if "registrar.vinuni.edu.vn" in url:
        return "registrar"
    if "admissions.vinuni.edu.vn" in url:
        return "admissions"
    if "experience.vinuni.edu.vn" in url:
        return "experience"
    if "library.vinuni.edu.vn" in url:
        return "library"
    return "vinuni"


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return output


def crawl(max_pages: int, max_policy_api_pages: int, delay: float) -> dict:
    ensure_dirs()
    seeds = unique_preserve_order(SEED_URLS + discover_policy_api_urls(max_policy_api_pages))
    queue = deque(seeds)
    seen: set[str] = set()
    page_records: list[dict] = []
    document_records: list[dict] = []
    failures: list[dict] = []
    discovered_documents = dict(KNOWN_PDFS)

    while queue and len(page_records) < max_pages:
        url = queue.popleft()
        normalized = normalize_url(url)
        if not normalized or normalized in seen or not is_allowed_url(normalized):
            continue
        seen.add(normalized)

        if is_document_url(normalized):
            discovered_documents.setdefault(filename_from_url(normalized), normalized)
            continue

        print(f"[page {len(page_records) + 1}/{max_pages}] {normalized}")
        try:
            result = fetch_url(normalized)
            text_preview = result.content[:5000].decode("utf-8", errors="replace")
            if looks_like_challenge(text_preview):
                raise ValueError("Cloudflare/JavaScript challenge page")
            path, links, doc_links, title = save_page(result, categorize_url(normalized))
        except Exception as exc:  # noqa: BLE001 - keep crawling other pages.
            failures.append({"url": normalized, "error": str(exc), "stage": "page"})
            print(f"  failed: {exc}")
            continue

        page_records.append(
            {
                "url": normalized,
                "title": title,
                "path": str(path.relative_to(PROJECT_DIR)),
                "category": categorize_url(normalized),
            }
        )

        for doc_url in doc_links:
            discovered_documents.setdefault(filename_from_url(doc_url), doc_url)
        for link in links:
            if link not in seen and len(page_records) + len(queue) < max_pages * 3:
                queue.append(link)
        if delay:
            time.sleep(delay)

    for filename, url in sorted(discovered_documents.items()):
        print(f"[doc] {filename}")
        try:
            output_path = save_document(url, filename=filename)
        except Exception as exc:  # noqa: BLE001
            failures.append({"url": url, "filename": filename, "error": str(exc), "stage": "document"})
            print(f"  failed: {exc}")
            continue
        document_records.append(
            {
                "url": url,
                "filename": output_path.name,
                "path": str(output_path.relative_to(PROJECT_DIR)),
                "size_bytes": output_path.stat().st_size,
            }
        )

    summary = {
        "date_crawled": now_iso(),
        "max_pages": max_pages,
        "pages_saved": len(page_records),
        "documents_saved": len(document_records),
        "failures": failures,
    }
    save_json(MANIFEST_DIR / "vinuni_web_pages_manifest.json", page_records)
    save_json(MANIFEST_DIR / "vinuni_documents_manifest.json", document_records)
    save_json(MANIFEST_DIR / "vinuni_collection_summary.json", summary)
    return summary


def rebuild_manifests_from_disk() -> dict:
    ensure_dirs()
    page_records: list[dict] = []
    document_records: list[dict] = []

    for path in sorted(WEB_DIR.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        page_records.append(
            {
                "url": payload.get("url"),
                "final_url": payload.get("final_url"),
                "title": payload.get("title"),
                "path": str(path.relative_to(PROJECT_DIR)),
                "category": payload.get("category"),
                "content_chars": len(payload.get("content_markdown", "")),
                "document_links": len(payload.get("document_links", [])),
            }
        )

    for path in sorted(LEGAL_DIR.iterdir()):
        if path.suffix.lower() not in {".pdf", ".docx", ".doc"}:
            continue
        document_records.append(
            {
                "filename": path.name,
                "path": str(path.relative_to(PROJECT_DIR)),
                "size_bytes": path.stat().st_size,
            }
        )

    summary = {
        "date_crawled": now_iso(),
        "pages_saved": len(page_records),
        "documents_saved": len(document_records),
        "mode": "manifest_rebuild_from_disk",
    }
    save_json(MANIFEST_DIR / "vinuni_web_pages_manifest.json", page_records)
    save_json(MANIFEST_DIR / "vinuni_documents_manifest.json", document_records)
    save_json(MANIFEST_DIR / "vinuni_collection_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=180)
    parser.add_argument("--max-policy-api-pages", type=int, default=120)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--rebuild-manifest-only", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.rebuild_manifest_only:
        result_summary = rebuild_manifests_from_disk()
    else:
        result_summary = crawl(args.max_pages, args.max_policy_api_pages, args.delay)
    print(json.dumps(result_summary, ensure_ascii=False, indent=2))
