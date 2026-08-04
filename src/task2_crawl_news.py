"""
Task 2 - Crawl university service articles/announcements.

The crawler uses Crawl4AI when available. If Playwright/browser setup is missing,
it falls back to a urllib-based HTML fetch so the lab output can still be produced.

Run:
    python src/task2_crawl_news.py
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "landing" / "news"


@dataclass(frozen=True)
class ArticleSource:
    slug: str
    url: str
    source_type: str


ARTICLE_URLS = [
    ArticleSource(
        slug="registrar-spring-2026-course-registration",
        url="https://registrar.vinuni.edu.vn/2025/12/15/official-announcement-spring-2026-course-registration/",
        source_type="registrar-announcement",
    ),
    ArticleSource(
        slug="registrar-undergraduate-graduation-review-2026",
        url="https://registrar.vinuni.edu.vn/2026/01/27/announcement-undergraduate-graduation-review-timeline-for-academic-year-2026/",
        source_type="registrar-announcement",
    ),
    ArticleSource(
        slug="undergraduate-scholarship-program-2026-2027",
        url="https://admissions.vinuni.edu.vn/vinuniversity-scholarship-program-academic-year-2026-2027/",
        source_type="admissions-news",
    ),
    ArticleSource(
        slug="library-career-development-digital-handbook",
        url="https://library.vinuni.edu.vn/newss/exciting-announcement-from-vinuni-library/",
        source_type="library-news",
    ),
    ArticleSource(
        slug="graduate-study-scholarship-info-day-2026",
        url=(
            "https://vinuni.edu.vn/graduate-study-scholarship-info-day-2026-at-vinuni-"
            "unlock-your-future-realizing-your-postgraduate-aspirations/"
        ),
        source_type="student-support-event",
    ),
]


class SimpleTextExtractor(HTMLParser):
    """Small HTML-to-text extractor used only as a fallback."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in {"p", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = re.sub(r"\s+", " ", data).strip()
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        self.parts.append(text)

    @property
    def title(self) -> str:
        return " ".join(self.title_parts).strip()

    @property
    def text(self) -> str:
        raw = " ".join(self.parts)
        lines = [line.strip() for line in re.split(r"\n+", raw) if line.strip()]
        return "\n\n".join(lines)


def setup_directory() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def fallback_fetch(source: ArticleSource) -> dict:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    request = Request(source.url, headers=headers)
    with urlopen(request, timeout=60) as response:
        html = response.read().decode("utf-8", errors="replace")

    parser = SimpleTextExtractor()
    parser.feed(html)
    title = parser.title or source.slug.replace("-", " ").title()

    return {
        "url": source.url,
        "title": title,
        "date_crawled": utc_now(),
        "source_type": source.source_type,
        "crawler": "requests-fallback",
        "content_markdown": parser.text,
    }


async def crawl_article(source: ArticleSource) -> dict:
    try:
        from crawl4ai import AsyncWebCrawler

        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=source.url)
            metadata = getattr(result, "metadata", {}) or {}
            return {
                "url": source.url,
                "title": metadata.get("title") or source.slug.replace("-", " ").title(),
                "date_crawled": utc_now(),
                "source_type": source.source_type,
                "crawler": "crawl4ai",
                "content_markdown": getattr(result, "markdown", "") or "",
            }
    except Exception as exc:  # noqa: BLE001 - fallback keeps the landing dataset available.
        print(f"  Crawl4AI unavailable for {source.slug}: {exc}")
        return fallback_fetch(source)


async def crawl_all() -> list[Path]:
    setup_directory()
    saved_files: list[Path] = []

    for index, source in enumerate(ARTICLE_URLS, 1):
        print(f"[{index}/{len(ARTICLE_URLS)}] Crawling: {source.url}")
        article = await crawl_article(source)

        filepath = DATA_DIR / f"{source.slug}.json"
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        saved_files.append(filepath)
        print(f"  Saved: {filepath}")

    return saved_files


if __name__ == "__main__":
    asyncio.run(crawl_all())
