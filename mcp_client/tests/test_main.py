from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from mcp_client.config import settings
from mcp_client.main import app

client = TestClient(app)


def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_requires_api_key():
    resp = client.post("/chat", json={"message": "hi"})
    assert resp.status_code in (401, 422)


def test_chat_rejects_wrong_api_key():
    resp = client.post("/chat", json={"message": "hi"}, headers={"X-API-Key": "wrong"})
    assert resp.status_code == 401


@patch("mcp_client.main.run_chat_turn", new_callable=AsyncMock)
def test_chat_returns_answer_with_valid_api_key(mock_run_chat_turn):
    mock_run_chat_turn.return_value = {
        "answer": "42",
        "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "42"}],
        "tool_calls": [],
    }
    resp = client.post(
        "/chat",
        json={"message": "What is the answer?"},
        headers={"X-API-Key": settings.client_api_keys[0]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "42"
    assert "session_id" in body
