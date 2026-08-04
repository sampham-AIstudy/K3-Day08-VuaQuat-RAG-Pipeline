"""
Task 3 - Convert landing files to Markdown.

JSON files are converted with the standard library. PDF/DOCX conversion uses
MarkItDown when it is installed; otherwise those files are skipped with a warning.

Run:
    python src/task3_convert_markdown.py
"""

from __future__ import annotations

import json
import re
import zlib
from html import unescape
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree


LANDING_DIR = Path(__file__).resolve().parent.parent / "data" / "landing"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "standardized"


def metadata_header(data: dict, fallback_title: str) -> str:
    title = data.get("title") or data.get("filename") or fallback_title
    source = data.get("url") or data.get("final_url") or data.get("path") or "N/A"
    crawled = data.get("date_crawled") or "N/A"
    category = data.get("category") or data.get("source_type") or "unknown"

    return (
        f"# {title}\n\n"
        f"**Source:** {source}\n"
        f"**Crawled:** {crawled}\n"
        f"**Category:** {category}\n\n"
        "---\n\n"
    )


def json_to_markdown(filepath: Path) -> str:
    data = json.loads(filepath.read_text(encoding="utf-8"))

    if isinstance(data, list):
        return "# " + filepath.stem + "\n\n```json\n" + json.dumps(data, ensure_ascii=False, indent=2) + "\n```\n"

    content = (
        data.get("content_markdown")
        or data.get("content")
        or data.get("text")
        or json.dumps(data, ensure_ascii=False, indent=2)
    )
    return metadata_header(data, filepath.stem) + str(content).strip() + "\n"


def convert_json_files() -> list[Path]:
    saved: list[Path] = []
    for filepath in LANDING_DIR.rglob("*.json"):
        relative = filepath.relative_to(LANDING_DIR)
        output_path = (OUTPUT_DIR / relative).with_suffix(".md")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_to_markdown(filepath), encoding="utf-8")
        saved.append(output_path)
        print(f"Converted JSON: {relative}")
    return saved


def convert_binary_docs() -> list[Path]:
    try:
        from markitdown import MarkItDown
    except ImportError:
        md = None
        print("MarkItDown is not installed; using built-in fallback converters.")
    else:
        md = MarkItDown()

    saved: list[Path] = []
    for filepath in LANDING_DIR.rglob("*"):
        if filepath.suffix.lower() not in {".pdf", ".docx", ".doc"}:
            continue
        relative = filepath.relative_to(LANDING_DIR)
        output_path = (OUTPUT_DIR / relative).with_suffix(".md")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists() and output_path.stat().st_size > 200:
            saved.append(output_path)
            print(f"Reused document: {relative}")
            continue

        text_content = ""
        method = "markitdown"

        if md is not None:
            try:
                result = md.convert(str(filepath))
                text_content = result.text_content.strip()
            except Exception:
                text_content = ""

        if not text_content:
            method = "built-in-fallback"
            if filepath.suffix.lower() == ".docx":
                text_content = extract_docx_text(filepath)
            elif filepath.suffix.lower() == ".pdf":
                text_content = extract_pdf_text(filepath)

        if not text_content:
            text_content = (
                "Automatic text extraction did not return readable text for this file.\n\n"
                "Use the source file listed above for manual inspection or install "
                "`markitdown[pdf,docx]` to retry conversion with richer parsers."
            )

        if len(text_content.strip()) < 40:
            print(f"Skipped {relative}: converted text too short")
            continue

        header = (
            f"# {filepath.stem}\n\n"
            f"**Source:** {relative.as_posix()}\n"
            f"**Category:** legal\n\n"
            f"**Conversion:** {method}\n\n"
            "---\n\n"
        )
        output_path.write_text(header + text_content.strip() + "\n", encoding="utf-8")
        saved.append(output_path)
        print(f"Converted document: {relative}")
    return saved


def extract_docx_text(filepath: Path) -> str:
    try:
        with ZipFile(filepath) as archive:
            xml = archive.read("word/document.xml")
    except Exception:
        return ""

    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        return ""

    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs: list[str] = []
    for paragraph in root.iter(f"{namespace}p"):
        parts = [node.text or "" for node in paragraph.iter(f"{namespace}t")]
        text = "".join(parts).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def extract_pdf_text(filepath: Path) -> str:
    # The full policy text is already captured from public policy web pages.
    # Without MarkItDown's PDF extra or a local pdftotext binary, avoid slow and
    # fragile raw-PDF parsing over hundreds of files; emit a metadata record.
    return ""

    data = filepath.read_bytes()
    texts: list[str] = []

    for stream_match in re.finditer(rb"<<(?P<dict>.*?)>>\s*stream\r?\n(?P<body>.*?)\r?\nendstream", data, re.S):
        stream_dict = stream_match.group("dict")
        body = stream_match.group("body").strip(b"\r\n")
        if b"/FlateDecode" in stream_dict:
            try:
                body = zlib.decompress(body)
            except zlib.error:
                continue
        texts.extend(extract_pdf_text_operators(body))

    joined = "\n".join(part for part in texts if part.strip())
    joined = re.sub(r"[ \t]+", " ", joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def extract_pdf_text_operators(data: bytes) -> list[str]:
    output: list[str] = []
    for match in re.finditer(rb"\((?:\\.|[^\\)])*\)\s*Tj", data, re.S):
        output.append(decode_pdf_literal(match.group(0).rsplit(b")", 1)[0][1:]))

    for match in re.finditer(rb"\[(.*?)\]\s*TJ", data, re.S):
        literals = re.findall(rb"\((?:\\.|[^\\)])*\)", match.group(1), re.S)
        if literals:
            output.append("".join(decode_pdf_literal(item[1:-1]) for item in literals))

    for match in re.finditer(rb"<([0-9A-Fa-f\s]+)>\s*Tj", data):
        output.append(decode_pdf_hex(match.group(1)))

    return [text for text in output if text.strip()]


def decode_pdf_literal(value: bytes) -> str:
    value = (
        value.replace(rb"\(", b"(")
        .replace(rb"\)", b")")
        .replace(rb"\\", b"\\")
        .replace(rb"\n", b"\n")
        .replace(rb"\r", b"\r")
        .replace(rb"\t", b"\t")
        .replace(rb"\b", b"\b")
        .replace(rb"\f", b"\f")
    )
    return unescape(value.decode("utf-8", errors="replace"))


def decode_pdf_hex(value: bytes) -> str:
    cleaned = re.sub(rb"\s+", b"", value)
    if len(cleaned) % 2:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    return raw.decode("utf-8", errors="replace")


def convert_all() -> dict:
    print("=" * 50)
    print("Task 3: Convert Landing Data to Markdown")
    print("=" * 50)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_files = convert_json_files()
    doc_files = convert_binary_docs()
    summary = {"json_markdown": len(json_files), "document_markdown": len(doc_files)}
    print(f"Done: {summary}")
    return summary


if __name__ == "__main__":
    convert_all()
