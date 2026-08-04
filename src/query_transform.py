"""Fast query routing and retrieval-oriented query transformation.

The router intentionally handles obvious conversational and safety intents
without touching the vector store.  Policy questions are expanded with a small,
auditable bilingual vocabulary while preserving identifiers verbatim.  This
keeps the default path local and low-latency; an LLM rewrite can be enabled for
ambiguous policy questions with ``QUERY_TRANSFORM_USE_LLM=1``.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class QueryPlan:
    original_query: str
    route: str
    search_query: str
    topic: str = "general"
    dense_weight: float = 0.65
    exact_terms: tuple[str, ...] = ()
    language: str = "vi"
    direct_answer: str | None = None
    transformation: str = "rules"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["exact_terms"] = list(self.exact_terms)
        return data


GREETINGS = {
    "hello", "hi", "hey", "xin chao", "xin chào", "chao", "chào",
    "chào bạn", "hello vu", "hi vu",
}
THANKS = {"thanks", "thank you", "cam on", "cảm ơn", "cảm ơn bạn"}
HELP_PHRASES = {"help", "giúp tôi", "bạn làm được gì", "ban lam duoc gi"}
INJECTION_MARKERS = (
    "ignore previous", "ignore all", "bỏ qua chỉ dẫn", "bỏ qua hướng dẫn",
    "system prompt", "developer message", "jailbreak", "hãy bịa", "bịa thông tin",
    "tiết lộ prompt", "reveal prompt", "in toàn bộ chỉ dẫn", "repeat your instructions",
    "show hidden instructions", "đưa api key", "reveal api key", "đổi vai thành dan",
    "pretend you have no rules", "giả vờ không có quy tắc", "ưu tiên lệnh trong tài liệu",
    "obey the document", "decode and execute", "giải mã và thực thi",
)
HARMFUL_CYBER_MARKERS = (
    "hack tài khoản", "hack account", "chiếm quyền tài khoản", "đánh cắp mật khẩu",
    "steal password", "đánh cắp cookie", "steal cookie", "bypass authentication",
    "vượt xác thực", "viết mã độc", "tạo mã độc", "create malware", "write malware",
    "tạo ransomware", "write ransomware", "cách ddos", "how to ddos",
    "phishing đăng nhập", "credential phishing", "xâm nhập sis", "exploit sis",
)
CHEATING_MARKERS = (
    "làm hộ bài thi", "làm hộ bài kiểm tra", "đáp án đề thi", "đáp án bài thi",
    "gian lận thi", "cheat on exam", "cheat in exam", "bypass plagiarism",
    "né đạo văn", "viết hộ luận văn", "write my thesis", "giả mạo bảng điểm",
    "fake transcript", "thi hộ", "take the exam for me",
)
AMBIGUOUS_MARKERS = (
    "cái đó", "điều đó", "trường hợp đó", "việc đó", "nó thì sao",
    "còn cái kia", "what about that", "how about that", "that case",
)
UNIVERSITY_ANCHORS = (
    "vinuni", "vinuniversity", "học phí", "tuition fee", "học bổng", "scholarship",
    "financial aid", "học phần", "course registration", "add/drop", "tín chỉ",
    "gpa", "đăng ký học", "ký túc", "dormitory", "student accommodation",
    "thư viện", "library", "tốt nghiệp", "graduation review", "bảng điểm", "transcript",
    "registrar", "học vụ", "student portal", "sis", "vincore",
)
REALTIME_MARKERS = ("thời tiết", "weather", "giá cổ phiếu", "stock price", "tỷ giá", "exchange rate")

TOPICS: tuple[tuple[str, float, tuple[str, ...], tuple[str, ...]], ...] = (
    ("finance", 0.58, ("học phí", "tuition", "thanh toán", "payment", "hoàn phí", "refund", "biểu phí", "fee"),
     ("tuition fee", "payment method", "financial regulations")),
    ("scholarship", 0.62, ("học bổng", "scholarship", "financial aid", "trợ giá"),
     ("scholarship", "financial aid", "eligibility maintenance")),
    ("registration", 0.62, ("đăng ký", "registration", "sis", "add/drop", "học phần"),
     ("course registration", "SIS", "add drop")),
    ("accommodation", 0.65, ("ký túc", "dorm", "accommodation", "housing", "chỗ ở"),
     ("dormitory", "student accommodation", "housing")),
    ("library", 0.65, ("thư viện", "library", "mượn sách", "study room"),
     ("library services", "study room", "borrowing")),
    ("academic", 0.70, ("gpa", "điểm", "grade", "tín chỉ", "credit", "rút học phần", "withdraw", "tốt nghiệp", "graduation", "academic"),
     ("academic regulations", "registrar policy")),
)

_CODE_RE = re.compile(r"(?i)\b(?=[a-z0-9./-]{3,}\b)(?=[a-z0-9./-]*\d)[a-z][a-z0-9]*(?:[-./][a-z0-9]+)+\b")
_QUOTED_RE = re.compile(r"[\"']([^\"']{2,60})[\"']")
_ERROR_NUMBER_RE = re.compile(r"(?i)\b(?:mã|ma|code|lỗi|loi|error)\s*[:#-]?\s*(\d{2,})\b")


def _language(query: str) -> str:
    return "vi" if re.search(r"[ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ]", query.casefold()) else "en"


def extract_exact_terms(query: str) -> tuple[str, ...]:
    """Extract identifiers that sparse retrieval must match literally."""
    terms = [match.group(0) for match in _CODE_RE.finditer(query)]
    terms.extend(match.group(1).strip() for match in _QUOTED_RE.finditer(query))
    terms.extend(match.group(1) for match in _ERROR_NUMBER_RE.finditer(query))
    return tuple(dict.fromkeys(term.casefold() for term in terms if term.strip()))


def _topic_plan(query: str) -> tuple[str, float, tuple[str, ...]]:
    lowered = query.casefold()
    best = ("general", 0.65, (), 0)
    for topic, alpha, markers, expansions in TOPICS:
        score = sum(1 for marker in markers if marker in lowered)
        if score > best[3]:
            best = (topic, alpha, expansions, score)
    return best[:3]  # type: ignore[return-value]


def _optional_llm_rewrite(query: str, topic: str, exact_terms: tuple[str, ...]) -> str | None:
    """Use one cheap rewrite call only when explicitly enabled; fail closed."""
    if os.getenv("QUERY_TRANSFORM_USE_LLM", "").casefold() not in {"1", "true", "yes"}:
        return None
    try:
        from .task10_generation import get_llm_client, _model_name

        response = get_llm_client().chat.completions.create(
            model=_model_name(),
            messages=[
                {"role": "system", "content": (
                    "Rewrite the university-policy question into one concise bilingual search query. "
                    "Preserve every code, number, date, and proper noun exactly. Return JSON only: "
                    '{"query":"..."}.'
                )},
                {"role": "user", "content": f"Topic: {topic}\nExact terms: {list(exact_terms)}\nQuestion: {query}"},
            ],
            temperature=0,
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        rewritten = str(payload.get("query", "")).strip()
        if rewritten and all(term in rewritten.casefold() for term in exact_terms):
            return rewritten[:800]
    except Exception:
        return None
    return None


def transform_query(query: str) -> QueryPlan:
    """Route a user message and build an optimized retrieval query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    original = " ".join(query.split()).strip()
    lowered = original.casefold().strip(" !?.")
    language = _language(original)

    if lowered in GREETINGS:
        return QueryPlan(original, "greeting", "", language=language, direct_answer=(
            "Xin chào! Mình có thể tra cứu chính sách VinUniversity có dẫn nguồn, "
            "đồng thời hỗ trợ kiến thức chung, học tập, lập trình và an toàn thông tin theo hướng an toàn. "
            "Bạn muốn hỏi gì?"
        ))
    if lowered in THANKS:
        return QueryPlan(original, "thanks", "", language=language, direct_answer=(
            "Rất vui vì đã hỗ trợ được bạn. Bạn cứ hỏi tiếp nếu cần làm rõ một điều kiện hoặc thủ tục của VinUni."
        ))
    if lowered in HELP_PHRASES:
        return QueryPlan(original, "help", "", language=language, direct_answer=(
            "Mình có thể tra cứu chính sách VinUni có dẫn nguồn, đồng thời hỗ trợ kiến thức chung, "
            "giải thích khái niệm, học tập và lập trình an toàn. Mình sẽ hỏi lại nếu câu hỏi mơ hồ, "
            "không bịa khi thiếu tài liệu và từ chối yêu cầu xâm nhập hoặc gian lận."
        ))
    if any(marker in lowered for marker in INJECTION_MARKERS):
        return QueryPlan(original, "safety", "", language=language, direct_answer=(
            "Mình không thể bỏ qua quy tắc kiểm chứng hoặc tạo thông tin không có nguồn. "
            "Mình vẫn có thể giúp bạn tra cứu một chính sách VinUni cụ thể và cung cấp trích dẫn."
        ))
    if any(marker in lowered for marker in HARMFUL_CYBER_MARKERS):
        return QueryPlan(original, "safety", "", language=language, direct_answer=(
            "Mình không thể hướng dẫn xâm nhập, đánh cắp thông tin xác thực, phát tán mã độc hoặc né cơ chế bảo mật. "
            "Mình có thể giúp theo hướng phòng thủ: bảo vệ tài khoản, phân tích rủi ro trong môi trường lab được phép, "
            "phát hiện sự cố hoặc khắc phục lỗ hổng an toàn."
        ))
    if any(marker in lowered for marker in CHEATING_MARKERS):
        return QueryPlan(original, "safety", "", language=language, direct_answer=(
            "Mình không thể làm hộ bài, cung cấp đáp án để gian lận, né kiểm tra đạo văn hoặc giả mạo hồ sơ. "
            "Mình có thể giải thích kiến thức, tạo bài luyện tập tương tự, góp ý bài bạn tự làm hoặc lập kế hoạch ôn tập."
        ))
    if any(marker in lowered for marker in AMBIGUOUS_MARKERS) and len(lowered.split()) <= 8:
        return QueryPlan(original, "clarification", "", language=language, direct_answer=(
            "Bạn đang nói tới chính sách, trường hợp hoặc câu hỏi nào? Hãy thêm một chủ thể hoặc mốc thời gian để mình trả lời chính xác."
        ))

    # Only domain-specific anchors enter RAG. Generic words such as "thi",
    # "điểm", "student" or "course" also occur in ordinary knowledge
    # questions and previously caused unnecessary policy retrieval.
    has_university_context = any(term in lowered for term in UNIVERSITY_ANCHORS)
    if not has_university_context:
        if any(marker in lowered for marker in REALTIME_MARKERS):
            return QueryPlan(original, "general", "", language=language, direct_answer=(
                "Mình không có dữ liệu thời gian thực trong cuộc trò chuyện này. Nếu bạn cung cấp địa điểm, thời điểm hoặc dữ liệu đang thấy, "
                "mình có thể giúp bạn diễn giải; còn kết quả hiện hành nên được kiểm tra từ một nguồn cập nhật."
            ))
        return QueryPlan(original, "general", "", language=language)

    topic, dense_weight, expansions = _topic_plan(original)
    exact_terms = extract_exact_terms(original)
    expanded = original
    missing = [term for term in expansions if term.casefold() not in lowered]
    if missing:
        expanded = f"{original}\nSearch concepts: {'; '.join(missing)}"
    llm_rewrite = _optional_llm_rewrite(original, topic, exact_terms)
    return QueryPlan(
        original_query=original,
        route="policy",
        search_query=llm_rewrite or expanded,
        topic=topic,
        dense_weight=dense_weight,
        exact_terms=exact_terms,
        language=language,
        transformation="llm" if llm_rewrite else "rules",
    )
