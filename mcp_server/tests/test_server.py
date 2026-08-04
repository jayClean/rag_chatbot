import pytest
from starlette.testclient import TestClient

from mcp_server.config import settings
from mcp_server.server import create_http_app


@pytest.fixture(autouse=True)
def _restore_auth_token():
    original = settings.mcp_server_auth_token
    yield
    settings.mcp_server_auth_token = original


def test_health_route_reachable_without_auth_when_token_configured():
    settings.mcp_server_auth_token = "secret"
    client = TestClient(create_http_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_health_route_reachable_without_auth_when_no_token_configured():
    settings.mcp_server_auth_token = None
    client = TestClient(create_http_app())
    resp = client.get("/health")
    assert resp.status_code == 200


def test_mcp_route_still_requires_auth_when_token_configured():
    settings.mcp_server_auth_token = "secret"
    client = TestClient(create_http_app())
    resp = client.post("/mcp", json={})
    assert resp.status_code == 401
