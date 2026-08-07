import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from mcp_server.auth import BearerAuthMiddleware


def _make_app(token: str | None):
    async def ok(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", ok)])
    app.add_middleware(BearerAuthMiddleware, token=token)
    return app


def test_rejects_missing_auth_header_when_token_configured():
    client = TestClient(_make_app(token="secret"))
    resp = client.get("/")
    assert resp.status_code == 401


def test_rejects_wrong_token():
    client = TestClient(_make_app(token="secret"))
    resp = client.get("/", headers={"Authorization": "Bearer wrong"})
    assert resp.status_code == 401


def test_accepts_correct_token():
    client = TestClient(_make_app(token="secret"))
    resp = client.get("/", headers={"Authorization": "Bearer secret"})
    assert resp.status_code == 200


def test_no_token_configured_allows_all_requests():
    client = TestClient(_make_app(token=None))
    resp = client.get("/")
    assert resp.status_code == 200
