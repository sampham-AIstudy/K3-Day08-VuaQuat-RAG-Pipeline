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
from datetime import datetime, timezone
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
MAX_TURNS_PER_SESSION = 100
SESSION_TTL_SECONDS = 6 * 60 * 60
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "vinuni_rag").strip() or "vinuni_rag"
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "chat_sessions").strip() or "chat_sessions"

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
    """Bounded RAM cache and fallback conversation store."""

    backend_name = "memory"
    persistent = False
    configured = False
    available = True
    error_type: str | None = None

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
    ) -> bool:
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
            return False

    def replace(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Hydrate one session from persistent storage."""
        with self._lock:
            self._sessions[session_id] = {
                "messages": [dict(message) for message in messages][
                    -MAX_TURNS_PER_SESSION * 2 :
                ],
                "updated_at": time.time(),
            }
            self._sessions.move_to_end(session_id)
            self._prune()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


class MongoConversationStore:
    """MongoDB Atlas persistence with a process-local read-through cache."""

    backend_name = "mongodb_atlas"
    persistent = True
    configured = True

    def __init__(self, uri: str, database: str, collection: str) -> None:
        try:
            from pymongo import ASCENDING, MongoClient
        except ImportError as exc:
            raise RuntimeError(
                "Missing pymongo. Install with: pip install 'pymongo[srv]>=4.8,<5'"
            ) from exc

        self._cache = ConversationStore()
        self._hydrated: set[str] = set()
        self._lock = threading.RLock()
        self.available = False
        self.error_type: str | None = None
        self._client = MongoClient(
            uri,
            appname="VinUniRAGLocal",
            serverSelectionTimeoutMS=5_000,
            connectTimeoutMS=5_000,
            socketTimeoutMS=8_000,
            retryWrites=True,
        )
        self._client.admin.command("ping")
        self._collection = self._client[database][collection]
        self._collection.create_index(
            [("session_id", ASCENDING)], unique=True, name="session_id_unique"
        )
        self._collection.create_index(
            [("updated_at", ASCENDING)], name="updated_at_lookup"
        )
        self.available = True

    def _record_error(self, exc: Exception) -> None:
        self.available = False
        self.error_type = type(exc).__name__
        app.logger.warning("MongoDB Atlas operation failed: %s", self.error_type)

    def get(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if session_id in self._hydrated:
                return self._cache.get(session_id)
            try:
                document = self._collection.find_one(
                    {"session_id": session_id}, {"_id": 0, "messages": 1}
                )
                messages = list((document or {}).get("messages") or [])
                self._cache.replace(session_id, messages)
                self._hydrated.add(session_id)
                self.available = True
                self.error_type = None
                return self._cache.get(session_id)
            except Exception as exc:
                self._record_error(exc)
                # Keep the local experience usable during a brief Atlas outage.
                self._hydrated.add(session_id)
                return self._cache.get(session_id)

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        sources: list[dict[str, Any]],
    ) -> bool:
        with self._lock:
            if session_id not in self._hydrated:
                self.get(session_id)
            self._cache.append_turn(
                session_id, user_message, assistant_message, sources
            )
            turn = [
                {"role": "user", "content": user_message},
                {
                    "role": "assistant",
                    "content": assistant_message,
                    "sources": sources,
                },
            ]
            now = datetime.now(timezone.utc)
            try:
                self._collection.update_one(
                    {"session_id": session_id},
                    {
                        "$set": {"session_id": session_id, "updated_at": now},
                        "$setOnInsert": {"created_at": now},
                        "$push": {
                            "messages": {
                                "$each": turn,
                                "$slice": -(MAX_TURNS_PER_SESSION * 2),
                            }
                        },
                    },
                    upsert=True,
                )
                self.available = True
                self.error_type = None
                return True
            except Exception as exc:
                self._record_error(exc)
                return False

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._cache.clear(session_id)
            self._hydrated.discard(session_id)
            try:
                self._collection.delete_one({"session_id": session_id})
                self.available = True
                self.error_type = None
            except Exception as exc:
                self._record_error(exc)


def _build_conversation_store() -> ConversationStore | MongoConversationStore:
    uri = os.getenv("MONGODB_URI", "").strip()
    disabled = os.getenv("MONGODB_DISABLE", "").strip().casefold() in {
        "1",
        "true",
        "yes",
    }
    if not uri or disabled:
        store = ConversationStore()
        store.configured = bool(uri)
        return store
    try:
        return MongoConversationStore(uri, MONGODB_DATABASE, MONGODB_COLLECTION)
    except Exception as exc:
        # Do not log the URI because it may contain database credentials.
        app.logger.warning("MongoDB Atlas unavailable at startup: %s", type(exc).__name__)
        store = ConversationStore()
        store.configured = True
        store.available = False
        store.error_type = type(exc).__name__
        return store


conversations = _build_conversation_store()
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
    storage_ready = bool(conversations.available)
    index_ready = manifest.exists()
    return jsonify(
        {
            "status": "ok" if index_ready and storage_ready else "degraded",
            "index_ready": index_ready,
            "llm_configured": bool(
                os.getenv("OPENROUTER_API_KEY", "").strip()
                or os.getenv("OPENAI_API_KEY", "").strip()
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
    history_persisted = conversations.append_turn(
        session_id, message, answer, sources
    )
    return jsonify(
        {
            "session_id": session_id,
            "answer": answer,
            "sources": sources,
            "retrieval_source": result.get("retrieval_source", "none"),
            "generation_mode": result.get("generation_mode", "unknown"),
            "resolved_query": result.get("resolved_query", message),
            "history_backend": conversations.backend_name,
            "history_persisted": history_persisted,
        }
    )


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Request quá lớn"}), 413


if __name__ == "__main__":
    host = os.getenv("RAG_HOST", "127.0.0.1")
    port = int(os.getenv("RAG_PORT", "8000"))
    app.run(host=host, port=port, debug=False, threaded=True)
