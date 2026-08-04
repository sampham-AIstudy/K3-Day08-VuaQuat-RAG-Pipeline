"""Task 10: lost-in-the-middle reordering and cited RAG generation."""

from __future__ import annotations

import os
import re

from dotenv import load_dotenv

from .task9_retrieval_pipeline import retrieve


load_dotenv()
TOP_K = 5
TOP_P = 0.9
TEMPERATURE = 0.3
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
REFUSAL = "Tôi không thể xác minh thông tin này từ nguồn hiện có."
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = {
    "ai", "bao", "các", "có", "của", "được", "gì", "hiện", "khi", "là",
    "một", "nào", "những", "tại", "theo", "thì", "trong", "và", "về",
    "what", "when", "where", "which", "with", "the", "this", "that",
}

SYSTEM_PROMPT = """Bạn là trợ lý về dịch vụ và chính sách đại học.
Chỉ sử dụng thông tin trong context. Mỗi khẳng định thực tế phải có trích dẫn
ngay sau khẳng định theo đúng số nguồn [1], [2] trong context. Không bịa đặt,
không dùng kiến thức ngoài. Nếu context không đủ, trả lời chính xác:
'Tôi không thể xác minh thông tin này từ nguồn hiện có.' Trả lời bằng tiếng Việt."""


def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """Place the strongest chunks at the beginning and end of the context."""
    if len(chunks) <= 2:
        return list(chunks)
    return list(chunks[::2]) + list(chunks[1::2][::-1])


def format_context(chunks: list[dict]) -> str:
    """Format evidence with stable, human-readable citation labels."""
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {}) or {}
        source = (
            metadata.get("source")
            or metadata.get("source_path")
            or metadata.get("doc_id")
            or f"Document {index}"
        )
        doc_type = metadata.get("doc_type") or metadata.get("type") or "unknown"
        section = metadata.get("section")
        citation_id = int(metadata.get("citation_id", index))
        label = f"{citation_id} | Source: {source}"
        if section:
            label += f", Section: {section}"
        content = str(chunk.get("content", "")).strip()
        parts.append(f"[{label} | Type: {doc_type}]\n{content}")
    return "\n\n---\n\n".join(parts)


def _llm_config() -> tuple[str, str | None, str]:
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        return openrouter_key, "https://openrouter.ai/api/v1", LLM_MODEL
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        return openai_key, None, os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return (
            gemini_key,
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    return "", None, ""


def _source_name(chunk: dict, index: int) -> str:
    metadata = chunk.get("metadata", {}) or {}
    return str(
        metadata.get("source")
        or metadata.get("source_path")
        or metadata.get("doc_id")
        or f"Document {index}"
    )


def _meaningful_tokens(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_PATTERN.findall(text.casefold())
        if len(token) > 1 and token not in STOPWORDS
    }


def _extractive_fallback(query: str, chunks: list[dict]) -> str:
    """Return cited evidence sentences when the optional LLM is unavailable."""
    current_query = query.rsplit("Câu hỏi hiện tại:", 1)[-1]
    query_tokens = _meaningful_tokens(current_query)
    candidates = []
    for chunk_index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {}) or {}
        citation_id = int(metadata.get("citation_id", chunk_index))
        for sentence_index, sentence in enumerate(
            SENTENCE_PATTERN.split(str(chunk.get("content", "")))
        ):
            sentence = " ".join(sentence.split()).strip()
            if len(sentence) < 35:
                continue
            overlap = len(query_tokens & _meaningful_tokens(sentence))
            if overlap:
                candidates.append(
                    (
                        overlap,
                        float(chunk.get("score", 0.0)),
                        -sentence_index,
                        sentence,
                        citation_id,
                    )
                )
    candidates.sort(reverse=True)
    if not candidates or candidates[0][0] < 2:
        return REFUSAL

    selected = []
    seen = set()
    for _, _, _, sentence, citation_id in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        selected.append(f"{sentence} [{citation_id}]")
        if len(selected) == 3:
            break
    return "Theo tài liệu hiện có:\n\n" + "\n\n".join(selected)


def _generate(context: str, query: str) -> tuple[str, str]:
    api_key, base_url, model = _llm_config()
    if not api_key:
        return REFUSAL, "no-llm-key"
    from openai import OpenAI

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\n---\n\nQuestion: {query}",
            },
        ],
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )
    content = response.choices[0].message.content
    provider = "gemini" if "googleapis.com" in (base_url or "") else "llm"
    return (content or REFUSAL).strip(), provider


def generate_with_citation(query: str, top_k: int = TOP_K) -> dict:
    """Run retrieval, context reordering, and grounded generation."""
    query = query.strip()
    if not query or top_k <= 0:
        return {
            "answer": REFUSAL,
            "sources": [],
            "retrieval_source": "none",
            "generation_backend": "none",
        }
    chunks = retrieve(query, top_k=top_k)
    if not chunks:
        return {
            "answer": REFUSAL,
            "sources": [],
            "retrieval_source": "none",
            "generation_backend": "none",
        }
    for citation_id, chunk in enumerate(chunks, start=1):
        chunk["metadata"] = {
            **(chunk.get("metadata", {}) or {}),
            "citation_id": citation_id,
        }
    context = format_context(reorder_for_llm(chunks))
    try:
        answer, generation_backend = _generate(context, query)
    except Exception as error:
        print(f"LLM generation unavailable ({type(error).__name__}); using evidence fallback")
        answer, generation_backend = REFUSAL, "extractive-fallback"
    if answer == REFUSAL:
        extracted = _extractive_fallback(query, chunks)
        if extracted != REFUSAL:
            answer = extracted
            generation_backend = "extractive-fallback"
    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "hybrid"),
        "generation_backend": generation_backend,
    }


if __name__ == "__main__":
    question = "Học phí và hỗ trợ tài chính tại VinUniversity như thế nào?"
    result = generate_with_citation(question)
    print(f"Q: {question}\n\nA: {result['answer']}")
    print(
        f"\nSources: {len(result['sources'])} | "
        f"retrieval: {result['retrieval_source']}"
    )
