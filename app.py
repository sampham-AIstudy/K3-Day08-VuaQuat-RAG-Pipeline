"""Flask web application for the VinUniversity RAG assistant.

Run from the repository root:

    python app.py

The browser UI is plain HTML/CSS/JavaScript. Retrieval and generation are
provided by Task 9 and Task 10; conversation state is kept per browser session.
"""

from __future__ import annotations

import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from src.task10_generation import generate_with_citation


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "group_project" / "web"
load_dotenv(PROJECT_ROOT / ".env")

MAX_MESSAGE_LENGTH = 2_000
MAX_SESSIONS = 200
MAX_TURNS_PER_SESSION = 12
SESSION_TTL_SECONDS = 6 * 60 * 60
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")

app = Flask(
    __name__,
    template_folder=str(WEB_ROOT / "templates"),
    static_folder=str(WEB_ROOT / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
app.json.ensure_ascii = False


@app.after_request
def add_utf8_charset(response):
    """Make JSON decoding unambiguous for browsers and Windows CLI clients."""
    if response.mimetype == "application/json":
        response.headers["Content-Type"] = "application/json; charset=utf-8"
    return response


class ConversationStore:
    """Small bounded in-memory store suitable for a local classroom demo."""

    def __init__(self) -> None:
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()

    def _prune(self) -> None:
        now = time.time()
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session["updated_at"] > SESSION_TTL_SECONDS
        ]
        for session_id in expired:
            self._sessions.pop(session_id, None)
        while len(self._sessions) > MAX_SESSIONS:
            self._sessions.popitem(last=False)

    def get(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._prune()
            session = self._sessions.get(session_id)
            if not session:
                return []
            session["updated_at"] = time.time()
            self._sessions.move_to_end(session_id)
            return [dict(message) for message in session["messages"]]

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        sources: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            session = self._sessions.setdefault(
                session_id, {"messages": [], "updated_at": time.time()}
            )
            session["messages"].extend(
                [
                    {"role": "user", "content": user_message},
                    {
                        "role": "assistant",
                        "content": assistant_message,
                        "sources": sources,
                    },
                ]
            )
            session["messages"] = session["messages"][-MAX_TURNS_PER_SESSION * 2 :]
            session["updated_at"] = time.time()
            self._sessions.move_to_end(session_id)
            self._prune()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


conversations = ConversationStore()
pipeline_lock = threading.RLock()


def _session_id(payload: dict[str, Any] | None = None) -> str:
    candidate = ""
    if payload:
        candidate = str(payload.get("session_id", "")).strip()
    if not candidate:
        candidate = request.headers.get("X-Session-ID", "").strip()
    if candidate and SESSION_ID_RE.fullmatch(candidate):
        return candidate
    return uuid.uuid4().hex


def _source_name(metadata: dict[str, Any], rank: int) -> str:
    source = (
        metadata.get("source")
        or metadata.get("document")
        or metadata.get("remote_name")
        or f"Tài liệu {rank}"
    )
    return str(source).replace("\\", "/").split("/")[-1]


def _serialize_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for rank, source in enumerate(sources, start=1):
        metadata = dict(source.get("metadata") or {})
        content = " ".join(str(source.get("content", "")).split())
        score = source.get("score", 0.0)
        url = metadata.get("url") or metadata.get("source_url") or metadata.get("original_url")
        serialized.append(
            {
                "rank": rank,
                "title": _source_name(metadata, rank),
                "path": str(metadata.get("source") or metadata.get("document") or ""),
                "url": str(url) if isinstance(url, str) and url.startswith(("http://", "https://")) else None,
                "type": str(metadata.get("type") or "document"),
                "score": round(float(score), 6) if isinstance(score, (int, float)) else 0.0,
                "excerpt": content[:700] + ("..." if len(content) > 700 else ""),
            }
        )
    return serialized


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    manifest = PROJECT_ROOT / "chroma_db" / "index_manifest.json"
    return jsonify(
        {
            "status": "ok" if manifest.exists() else "degraded",
            "index_ready": manifest.exists(),
            "llm_configured": bool(
                os.getenv("OPENROUTER_API_KEY", "").strip()
                or os.getenv("OPENAI_API_KEY", "").strip()
            ),
        }
    )


@app.get("/api/history")
def history():
    session_id = _session_id()
    return jsonify({"session_id": session_id, "messages": conversations.get(session_id)})


@app.delete("/api/session/<session_id>")
def clear_session(session_id: str):
    if not SESSION_ID_RE.fullmatch(session_id):
        return jsonify({"error": "session_id không hợp lệ"}), 400
    conversations.clear(session_id)
    return jsonify({"status": "cleared", "session_id": session_id})


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Body phải là JSON object"}), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Câu hỏi không được để trống"}), 400
    message = message.strip()
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"Câu hỏi tối đa {MAX_MESSAGE_LENGTH} ký tự"}), 400

    top_k = payload.get("top_k", 5)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 3 <= top_k <= 10:
        return jsonify({"error": "top_k phải là số nguyên từ 3 đến 10"}), 400

    session_id = _session_id(payload)
    prior_messages = conversations.get(session_id)
    history_for_model = [
        {"role": item["role"], "content": item["content"]}
        for item in prior_messages[-8:]
    ]

    try:
        # Chroma and the local embedding model are shared process resources.
        with pipeline_lock:
            result = generate_with_citation(
                message,
                top_k=top_k,
                conversation_history=history_for_model,
            )
    except Exception as exc:
        app.logger.exception("RAG pipeline failed")
        return jsonify({"error": f"Pipeline tạm thời không khả dụng: {type(exc).__name__}"}), 500

    answer = str(result.get("answer") or "Không tìm thấy câu trả lời phù hợp.")
    sources = _serialize_sources(result.get("sources") or [])
    conversations.append_turn(session_id, message, answer, sources)
    return jsonify(
        {
            "session_id": session_id,
            "answer": answer,
            "sources": sources,
            "retrieval_source": result.get("retrieval_source", "none"),
            "generation_mode": result.get("generation_mode", "unknown"),
            "resolved_query": result.get("resolved_query", message),
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request quá lớn"}), 413


if __name__ == "__main__":
    host = os.getenv("RAG_HOST", "127.0.0.1")
    port = int(os.getenv("RAG_PORT", "8000"))
    app.run(host=host, port=port, debug=False, threaded=True)
