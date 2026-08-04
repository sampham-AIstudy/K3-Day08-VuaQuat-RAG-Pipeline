"""Fast tests for the HTML application and group evaluation deliverables."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
# Never connect to the user's Atlas database from unit tests. load_dotenv does
# not override this explicit process value when app.py is imported.
os.environ["MONGODB_DISABLE"] = "1"


def _mock_generation(query, top_k=5, conversation_history=None):
    return {
        "answer": "Thông tin kiểm thử [Nguồn: policy.md]",
        "sources": [
            {
                "content": "Evidence used by the test.",
                "score": 0.75,
                "metadata": {
                    "source": "web_pages/policy.md",
                    "type": "web_page",
                    "source_url": "https://example.edu/policy",
                },
            }
        ],
        "retrieval_source": "hybrid",
        "generation_mode": "extractive_fallback",
        "resolved_query": query,
    }


def test_golden_dataset_has_at_least_15_valid_records():
    path = ROOT / "group_project" / "evaluation" / "golden_dataset.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    assert len(records) >= 15
    assert len({record["id"] for record in records}) == len(records)
    for record in records:
        assert record["question"].strip()
        assert record["expected_answer"].strip()
        assert record["expected_context"].strip()


def test_html_home_and_health_endpoints():
    import app as web_app

    client = web_app.app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert "VinUni Policy Assistant" in page.get_data(as_text=True)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["index_ready"] is True
    assert health.get_json()["storage_backend"] == "memory"
    assert health.get_json()["storage_persistent"] is False


def test_chat_api_persists_and_clears_session_memory():
    import app as web_app

    client = web_app.app.test_client()
    session_id = "test-session-123"
    with patch.object(web_app, "generate_with_citation", side_effect=_mock_generation) as mock:
        response = client.post(
            "/api/chat",
            json={"message": "Học phí thế nào?", "session_id": session_id, "top_k": 5},
        )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["session_id"] == session_id
    assert payload["sources"][0]["title"] == "policy.md"
    assert "[Nguồn:" in payload["answer"]
    assert payload["history_persisted"] is False
    assert mock.call_args.kwargs["conversation_history"] == []

    history = client.get("/api/history", headers={"X-Session-ID": session_id}).get_json()
    assert [message["role"] for message in history["messages"]] == ["user", "assistant"]

    cleared = client.delete(f"/api/session/{session_id}")
    assert cleared.status_code == 200
    assert client.get("/api/history", headers={"X-Session-ID": session_id}).get_json()["messages"] == []


def test_chat_api_passes_previous_turn_as_follow_up_memory():
    import app as web_app

    client = web_app.app.test_client()
    session_id = "followup-session-123"
    with patch.object(web_app, "generate_with_citation", side_effect=_mock_generation) as mock:
        client.post(
            "/api/chat",
            json={"message": "Điều kiện học bổng là gì?", "session_id": session_id, "top_k": 3},
        )
        client.post(
            "/api/chat",
            json={"message": "Còn GPA thì sao?", "session_id": session_id, "top_k": 3},
        )
    second_history = mock.call_args.kwargs["conversation_history"]
    assert len(second_history) == 2
    assert second_history[0]["role"] == "user"
    assert second_history[1]["role"] == "assistant"


def test_mongodb_store_writes_bounded_session_document_without_network():
    import app as web_app

    class FakeCollection:
        def __init__(self):
            self.update = None

        def find_one(self, *_args, **_kwargs):
            return None

        def update_one(self, query, update, upsert=False):
            self.update = (query, update, upsert)

        def delete_one(self, *_args, **_kwargs):
            return None

    store = web_app.MongoConversationStore.__new__(web_app.MongoConversationStore)
    store._cache = web_app.ConversationStore()
    store._hydrated = set()
    store._lock = threading.RLock()
    store._collection = FakeCollection()
    store.available = True
    store.error_type = None

    persisted = store.append_turn(
        "atlas-test-session",
        "Câu hỏi",
        "Câu trả lời [Nguồn: policy]",
        [{"title": "policy.md", "score": 0.9}],
    )

    assert persisted is True
    query, update, upsert = store._collection.update
    assert query == {"session_id": "atlas-test-session"}
    assert upsert is True
    assert update["$push"]["messages"]["$slice"] == -(web_app.MAX_TURNS_PER_SESSION * 2)
    assert [item["role"] for item in update["$push"]["messages"]["$each"]] == [
        "user",
        "assistant",
    ]


def test_local_evaluation_scores_both_configs():
    from group_project.evaluation.eval_pipeline import score_local, summarize

    base_record = {
        "id": "sample",
        "category": "test",
        "question": "Phí là bao nhiêu?",
        "expected_answer": "Phí là 50.000 VND.",
        "expected_context": "The fee is 50,000 VND per copy.",
        "expected_sources": ["fees.md"],
        "answer": "- The fee is 50,000 VND per copy. [Nguồn: fees]",
        "generation_mode": "extractive_fallback",
        "contexts": ["The fee is 50,000 VND per copy."],
        "sources": ["web_pages/fees.md"],
    }
    scored = score_local({"hybrid_rrf": [base_record], "dense_only": [base_record]})
    summary = summarize(scored)
    assert set(summary) == {"hybrid_rrf", "dense_only"}
    assert scored["hybrid_rrf"][0]["scores"]["faithfulness"] == 1.0
    assert summary["hybrid_rrf"]["average"] > 0.5
