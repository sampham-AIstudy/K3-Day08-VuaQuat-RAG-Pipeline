"""Flask web application for the VinUniversity RAG assistant.

Run from the repository root:

    python app.py

The browser UI is plain HTML/CSS/JavaScript. Retrieval and generation are
provided by Task 9 and Task 10; conversation history is persisted in SQLite.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from src.task10_generation import generate_with_citation, get_llm_client


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "group_project" / "web"
load_dotenv(PROJECT_ROOT / ".env")

MAX_MESSAGE_LENGTH = 2_000
MAX_TURNS_PER_SESSION = 100
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
CHAT_HISTORY_DB = os.getenv("CHAT_HISTORY_DB", "data/chat_history.sqlite3").strip()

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


class SQLiteConversationStore:
    """Persistent local conversation history backed by SQLite."""

    backend_name = "sqlite"
    persistent = True
    configured = True
    available = True
    error_type: str | None = None

    def __init__(self, database: str | Path) -> None:
        self._lock = threading.RLock()
        database_text = str(database)
        if database_text != ":memory:":
            database_path = Path(database_text)
            database_path.parent.mkdir(parents=True, exist_ok=True)
            database_text = str(database_path)
        self.database_path = database_text
        self._connection = sqlite3.connect(
            database_text,
            timeout=10.0,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA foreign_keys = ON")
            if database_text != ":memory:":
                self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES conversations(session_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id);
                """
            )
            self._connection.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _title(message: str) -> str:
        normalized = " ".join(message.split()).strip()
        if len(normalized) <= 64:
            return normalized or "Cuộc trò chuyện mới"
        return normalized[:61].rstrip() + "..."

    @staticmethod
    def _load_json(value: str, fallback: Any) -> Any:
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return fallback
        return parsed

    def get(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT role, content, sources_json, metadata_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
            }
            sources = self._load_json(row["sources_json"], [])
            metadata = self._load_json(row["metadata_json"], {})
            if isinstance(sources, list) and sources:
                item["sources"] = sources
            if isinstance(metadata, dict):
                item.update(metadata)
            messages.append(item)
        return messages

    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT c.session_id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.session_id = c.session_id
                GROUP BY c.session_id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        sources: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        now = self._now()
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO conversations(session_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, self._title(user_message), now, now),
            )
            self._connection.executemany(
                """
                INSERT INTO messages(
                    session_id, role, content, sources_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (session_id, "user", user_message, "[]", "{}", now),
                    (
                        session_id,
                        "assistant",
                        assistant_message,
                        json.dumps(sources, ensure_ascii=False),
                        json.dumps(metadata or {}, ensure_ascii=False),
                        now,
                    ),
                ],
            )
            self._connection.execute(
                """
                DELETE FROM messages
                WHERE session_id = ? AND id NOT IN (
                    SELECT id FROM messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                """,
                (session_id, session_id, MAX_TURNS_PER_SESSION * 2),
            )
            self._connection.commit()
        return True

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._connection.execute(
                "DELETE FROM conversations WHERE session_id = ?", (session_id,)
            )
            self._connection.commit()


def _conversation_database() -> str | Path:
    if CHAT_HISTORY_DB == ":memory:":
        return CHAT_HISTORY_DB
    path = Path(CHAT_HISTORY_DB or "data/chat_history.sqlite3")
    return path if path.is_absolute() else PROJECT_ROOT / path


conversations = SQLiteConversationStore(_conversation_database())
pipeline_lock = threading.RLock()


def warmup_rag_pipeline() -> dict[str, Any]:
    """Load local retrieval resources before the HTTP server accepts traffic."""
    from src.task5_semantic_search import semantic_search
    from src.task6_lexical_search import get_tfidf_index

    started_at = time.perf_counter()
    print("[startup] Loading embedding model and Chroma index...", flush=True)
    dense_results = semantic_search("VinUniversity academic policy", top_k=1)
    if not dense_results:
        raise RuntimeError("RAG warm-up found no result in the Chroma index")

    print("[startup] Loading TF-IDF lexical index...", flush=True)
    lexical_index = get_tfidf_index()
    if lexical_index.document_count <= 0:
        raise RuntimeError("RAG warm-up produced an empty TF-IDF index")

    # This validates the key/config and creates the reusable HTTP client only;
    # it does not send a request to Gemini or consume model quota.
    get_llm_client()
    elapsed = round(time.perf_counter() - started_at, 2)
    summary = {
        "dense_ready": True,
        "lexical_documents": lexical_index.document_count,
        "elapsed_seconds": elapsed,
    }
    print(
        f"[startup] RAG ready: {lexical_index.document_count} chunks "
        f"({elapsed:.2f}s).",
        flush=True,
    )
    return summary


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
    storage_ready = bool(conversations.available)
    index_ready = manifest.exists()
    return jsonify(
        {
            "status": "ok" if index_ready and storage_ready else "degraded",
            "index_ready": index_ready,
            "llm_configured": bool(
                os.getenv("GEMINI_API_KEY", "").strip()
            ),
            "storage_backend": conversations.backend_name,
            "storage_configured": conversations.configured,
            "storage_persistent": conversations.persistent,
            "storage_ready": storage_ready,
            "storage_error": conversations.error_type,
        }
    )


@app.get("/api/history")
def history():
    session_id = _session_id()
    return jsonify({"session_id": session_id, "messages": conversations.get(session_id)})


@app.get("/api/sessions")
def list_sessions():
    return jsonify({"sessions": conversations.list_sessions()})


@app.delete("/api/session/<session_id>")
def clear_session(session_id: str):
    if not SESSION_ID_RE.fullmatch(session_id):
        return jsonify({"error": "session_id không hợp lệ"}), 400
    conversations.clear(session_id)
    return jsonify({"status": "cleared", "session_id": session_id})


def _execute_chat(payload: Any) -> tuple[dict[str, Any], int]:
    """Validate and execute one turn for both JSON and streaming endpoints."""
    if not isinstance(payload, dict):
        return {"error": "Body phải là JSON object"}, 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        return {"error": "Câu hỏi không được để trống"}, 400
    message = message.strip()
    if len(message) > MAX_MESSAGE_LENGTH:
        return {"error": f"Câu hỏi tối đa {MAX_MESSAGE_LENGTH} ký tự"}, 400

    top_k = payload.get("top_k", 5)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 3 <= top_k <= 10:
        return {"error": "top_k phải là số nguyên từ 3 đến 10"}, 400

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
        return {"error": f"Pipeline tạm thời không khả dụng: {type(exc).__name__}"}, 500

    answer = str(result.get("answer") or "Không tìm thấy câu trả lời phù hợp.")
    sources = _serialize_sources(result.get("sources") or [])
    confidence = result.get("confidence") or {"score": 0.0, "label": "low"}
    generation_notice = result.get("generation_notice")
    history_persisted = conversations.append_turn(
        session_id,
        message,
        answer,
        sources,
        {
            "confidence": confidence,
            "generation_notice": generation_notice,
            "generation_mode": result.get("generation_mode", "unknown"),
        },
    )
    return {
        "session_id": session_id,
        "answer": answer,
        "sources": sources,
        "retrieval_source": result.get("retrieval_source", "none"),
        "generation_mode": result.get("generation_mode", "unknown"),
        "generation_notice": generation_notice,
        "resolved_query": result.get("resolved_query", message),
        "optimized_query": result.get("optimized_query", message),
        "query_plan": result.get("query_plan") or {},
        "confidence": confidence,
        "history_backend": conversations.backend_name,
        "history_persisted": history_persisted,
    }, 200


@app.post("/api/chat")
def chat():
    payload, status = _execute_chat(request.get_json(silent=True))
    return jsonify(payload), status


@app.post("/api/chat/stream")
def chat_stream():
    """Stream working states and the final answer as newline-delimited JSON."""
    request_payload = request.get_json(silent=True)

    @stream_with_context
    def generate():
        yield json.dumps(
            {"type": "status", "message": "Đang phân tích ý định và tối ưu truy vấn..."},
            ensure_ascii=False,
        ) + "\n"
        payload, status = _execute_chat(request_payload)
        if status != 200:
            yield json.dumps({"type": "error", **payload}, ensure_ascii=False) + "\n"
            return

        route = (payload.get("query_plan") or {}).get("route", "policy")
        next_status = (
            "Đang chuẩn bị câu trả lời..."
            if route != "policy"
            else "Đã hybrid search, lọc nhiễu và sắp xếp nguồn..."
        )
        yield json.dumps({"type": "status", "message": next_status}, ensure_ascii=False) + "\n"
        answer = str(payload.pop("answer", ""))
        for start in range(0, len(answer), 48):
            yield json.dumps(
                {"type": "answer_delta", "text": answer[start : start + 48]},
                ensure_ascii=False,
            ) + "\n"
        yield json.dumps({"type": "done", **payload}, ensure_ascii=False) + "\n"

    return Response(
        generate(),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request quá lớn"}), 413


if __name__ == "__main__":
    host = os.getenv("RAG_HOST", "127.0.0.1")
    port = int(os.getenv("RAG_PORT", "8000"))
    if os.getenv("RAG_WARMUP", "true").strip().casefold() not in {"0", "false", "no"}:
        warmup_rag_pipeline()
    app.run(host=host, port=port, debug=False, threaded=True)
