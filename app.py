"""Streamlit demo for the VinUniversity Services RAG pipeline."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="VinUniversity Services Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1080px; padding-top: 1.5rem;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.2); padding: .65rem; border-radius: 6px;}
    .source-label {font-size: .82rem; color: #667085;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_generator():
    from src.task10_generation import generate_with_citation

    return generate_with_citation


def provider_status() -> tuple[str, str]:
    if os.getenv("OPENROUTER_API_KEY"):
        return "OpenRouter", "Online"
    if os.getenv("OPENAI_API_KEY"):
        return "OpenAI", "Online"
    if os.getenv("GEMINI_API_KEY"):
        return "Gemini", "Online"
    return "Grounded refusal", "No LLM key"


def source_name(source: dict, index: int) -> str:
    metadata = source.get("metadata", {}) or {}
    return str(
        metadata.get("source")
        or metadata.get("source_path")
        or metadata.get("doc_id")
        or f"Document {index}"
    )


def source_pdf(metadata: dict) -> Path | None:
    relative = str(metadata.get("pdf_path", "")).strip()
    if relative:
        candidate = PROJECT_ROOT / relative
        if candidate.is_file():
            return candidate
    source = str(metadata.get("source", ""))
    doc_type = metadata.get("doc_type") or metadata.get("type")
    if source and doc_type:
        candidate = PROJECT_ROOT / "data" / "landing" / str(doc_type) / f"{Path(source).stem}.pdf"
        if candidate.is_file():
            return candidate
    return None


def linkify_citations(answer: str, message_index: int) -> str:
    """Turn [n] citations into links to the matching evidence block."""
    return re.sub(
        r"\[(\d+)\]",
        lambda match: f"[[{match.group(1)}]](#source-{message_index}-{match.group(1)})",
        answer,
    )


def render_sources(sources: list[dict], message_index: int) -> None:
    if not sources:
        return
    with st.expander(f"Nguồn tham khảo · {len(sources)} đoạn", expanded=False):
        for index, source in enumerate(sources, start=1):
            metadata = source.get("metadata", {}) or {}
            name = source_name(source, index)
            section = metadata.get("section")
            backend = metadata.get("backend") or source.get("source", "hybrid")
            score = float(source.get("score", 0.0))
            citation_id = int(metadata.get("citation_id", index))
            st.markdown(
                f'<span id="source-{message_index}-{citation_id}"></span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**[{citation_id}] {name}**")
            details = f"{backend} · score {score:.4f}"
            if section:
                details += f" · {section}"
            page = metadata.get("page") or metadata.get("page_number")
            if page:
                details += f" · trang {page}"
            st.markdown(f'<div class="source-label">{details}</div>', unsafe_allow_html=True)
            preview = str(source.get("content", "")).strip()
            st.text(preview[:520] + ("..." if len(preview) > 520 else ""))
            pdf_path = source_pdf(metadata)
            if pdf_path:
                label = f"Tải PDF nguồn{f' · trang {page}' if page else ''}"
                st.download_button(
                    label,
                    data=pdf_path.read_bytes(),
                    file_name=pdf_path.name,
                    mime="application/pdf",
                    key=(
                        f"pdf-{message_index}-{citation_id}-"
                        f"{pdf_path.name}-{index}"
                    ),
                )
            if index < len(sources):
                st.divider()


def conversation_query(query: str) -> str:
    """Attach up to two previous user turns to resolve short follow-up questions."""
    previous = [
        message["content"]
        for message in st.session_state.messages
        if message["role"] == "user"
    ][-2:]
    if not previous:
        return query
    history = " | ".join(previous)
    return f"Ngữ cảnh hội thoại trước: {history}\nCâu hỏi hiện tại: {query}"


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

provider, provider_state = provider_status()
with st.sidebar:
    st.title("VinUni Services")
    st.caption("RAG Assistant")
    top_k = st.slider("Số nguồn", min_value=3, max_value=8, value=5)
    st.divider()
    st.subheader("Câu hỏi mẫu")
    suggestions = [
        "Sinh viên được đặt phòng học nhóm trong bao lâu?",
        "Học phí được thanh toán vào thời điểm nào?",
        "Sinh viên quốc tế được hỗ trợ những gì?",
        "Quy định mượn tài liệu của sinh viên đại học là gì?",
    ]
    for index, suggestion in enumerate(suggestions):
        if st.button(suggestion, key=f"suggestion-{index}", use_container_width=True):
            st.session_state.pending_query = suggestion
    st.divider()
    column_a, column_b = st.columns(2)
    column_a.metric("Tài liệu", "10")
    column_b.metric("Top-k", top_k)
    st.caption(f"LLM: {provider} · {provider_state}")
    st.caption(
        "PageIndex: " + ("Configured" if os.getenv("PAGEINDEX_API_KEY") else "Local fallback")
    )
    if st.button("🗑 Xóa hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("VinUniversity Services Assistant")
st.caption("Chính sách học vụ, học phí, thư viện và hỗ trợ sinh viên")

for message_index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        content = message["content"]
        if message["role"] == "assistant":
            content = linkify_citations(content, message_index)
        st.markdown(content)
        if message["role"] == "assistant":
            render_sources(message.get("sources", []), message_index)

typed_query = st.chat_input("Hỏi về chính sách hoặc dịch vụ VinUniversity")
query = typed_query or st.session_state.pending_query
if query:
    st.session_state.pending_query = None
    retrieval_query = conversation_query(query)
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.status("Đang truy xuất nguồn và tổng hợp...", expanded=False) as status:
            try:
                response = get_generator()(retrieval_query, top_k=top_k)
                answer = response.get("answer") or "Tôi không thể xác minh thông tin này từ nguồn hiện có."
                sources = response.get("sources", [])
                retrieval_source = response.get("retrieval_source", "none")
                generation_backend = response.get("generation_backend", "unknown")
                status.update(
                    label=f"Hoàn tất · {retrieval_source} · {generation_backend}",
                    state="complete",
                )
            except Exception as error:
                answer = "Không thể hoàn tất truy vấn. Vui lòng kiểm tra kết nối và cấu hình dịch vụ."
                sources = []
                status.update(label="Truy vấn thất bại", state="error")
                st.exception(error)
        assistant_index = len(st.session_state.messages)
        st.markdown(linkify_citations(answer, assistant_index))
        render_sources(sources, assistant_index)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
