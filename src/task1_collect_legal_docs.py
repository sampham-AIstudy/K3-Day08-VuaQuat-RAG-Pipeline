"""
Task 1 - Collect university policy/regulation source files.

This script downloads public VinUniversity PDF policy documents into:
    data/landing/legal/

Run:
    python src/task1_collect_legal_docs.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "landing" / "legal"


@dataclass(frozen=True)
class LegalDocument:
    filename: str
    url: str
    source_page: str
    description: str


LEGAL_DOCUMENTS = [
    LegalDocument(
        filename="academic-regulations-vinuni.pdf",
        url=(
            "https://policy.vinuni.edu.vn/wp-content/uploads/2023/05/"
            "VU_HT03.EN_Academic-Regulations-For-Full-Time-Undergraduate-Programs_30102024.pdf"
        ),
        source_page=(
            "https://policy.vinuni.edu.vn/all-policies/"
            "academic-regulations-for-full-time-undergraduate-programs/"
        ),
        description="Academic regulations, including credits, course registration, grading, and graduation.",
    ),
    LegalDocument(
        filename="financial-regulations-student-vinuni.pdf",
        url=(
            "https://policy.vinuni.edu.vn/wp-content/uploads/2025/04/"
            "Mat-VU_TS03.EN_Quy-dinh-tai-chinh-va-Bieu-phi_AY25-26_20251008-Websent.pdf"
        ),
        source_page=(
            "https://policy.vinuni.edu.vn/all-policies/"
            "financial-regulations-and-tariff-for-student-2/"
        ),
        description="Tuition fee, payment, refund, retention, scholarship, financial aid, and dormitory fees.",
    ),
    LegalDocument(
        filename="scholarship-maintenance-vinuni.pdf",
        url=(
            "https://policy.vinuni.edu.vn/wp-content/uploads/2025/09/"
            "GDL-SAM-004-V2.1_Guidelines-for-maintaining-entry-scholarship-and-financial-aid-support_4.9.2025.pdf"
        ),
        source_page=(
            "https://policy.vinuni.edu.vn/all-policies/"
            "criteria-to-maintain-the-entry-scholarship-and-financial-aid-support/"
        ),
        description="Criteria for maintaining entry scholarship and financial aid support.",
    ),
    LegalDocument(
        filename="thesis-submission-guidelines-vinuni.pdf",
        url=(
            "https://policy.vinuni.edu.vn/wp-content/uploads/2026/06/"
            "POL-LLR-002_Guidelines-for-Thesis-and-Dissertation-Submission_22072024.pdf"
        ),
        source_page=(
            "https://policy.vinuni.edu.vn/all-policies/"
            "guidelines-for-thesis-and-dissertation-submission/"
        ),
        description="Library thesis/dissertation submission, formatting, and access guidelines.",
    ),
    LegalDocument(
        filename="graduation-procedure-vinuni.pdf",
        url=(
            "https://policy.vinuni.edu.vn/wp-content/uploads/2024/11/"
            "VUNI.90_Quy-trinh-xet-Tot-nghiep-va-cap-bang-Dai-hoc_VN-EN.pdf"
        ),
        source_page=(
            "https://policy.vinuni.edu.vn/all-policies/"
            "procedure-for-undergraduate-graduation-review-and-degree-conferral/"
        ),
        description="Undergraduate graduation review and degree conferral procedure.",
    ),
]


def setup_directory() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def is_expected_file(content: bytes, content_type: str, filename: str) -> bool:
    content_type = content_type.lower()
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return content.startswith(b"%PDF") or "pdf" in content_type
    if suffix == ".docx":
        return content.startswith(b"PK") or "officedocument" in content_type
    return bool(content)


def download_file(document: LegalDocument) -> Path:
    parsed = urlparse(document.source_page)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        ),
        "Accept": "application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,*/*",
        "Referer": document.source_page,
        "Origin": f"{parsed.scheme}://{parsed.netloc}",
    }

    request = Request(document.url, headers=headers)
    with urlopen(request, timeout=60) as response:
        content = response.read()
        content_type = response.headers.get("content-type", "unknown")

    if not is_expected_file(content, content_type, document.filename):
        raise ValueError(
            f"Unexpected response for {document.filename}: content-type={content_type!r}"
        )

    output_path = DATA_DIR / document.filename
    output_path.write_bytes(content)
    return output_path


def collect_documents() -> list[Path]:
    setup_directory()
    saved: list[Path] = []
    failures: list[tuple[LegalDocument, str]] = []

    for document in LEGAL_DOCUMENTS:
        print(f"Downloading {document.filename}")
        try:
            output_path = download_file(document)
        except Exception as exc:  # noqa: BLE001 - keep batch downloading other files.
            failures.append((document, str(exc)))
            print(f"  Failed: {exc}")
            continue

        saved.append(output_path)
        print(f"  Saved: {output_path}")

    if failures:
        print("\nDownload failures:")
        for document, reason in failures:
            print(f"  - {document.filename}: {reason}")
            print(f"    Source page: {document.source_page}")

    if len(saved) < 3:
        raise RuntimeError(f"Only downloaded {len(saved)} legal documents; at least 3 are required.")

    return saved


if __name__ == "__main__":
    collect_documents()
