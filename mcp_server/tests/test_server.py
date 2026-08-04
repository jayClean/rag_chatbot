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


def test_authenticated_mcp_initialize_succeeds():
    """Regression test for the mounted-app lifespan bug: `create_http_app()`
    mounts the MCP app inside an outer Starlette via `Mount`, and Starlette
    does not propagate the inner app's lifespan automatically. Without
    forwarding it explicitly, `StreamableHTTPSessionManager`'s task group
    never starts and every real MCP request fails with
    `RuntimeError: Task group is not initialized. Make sure to use run().`

    Using `with TestClient(...) as client:` here (rather than constructing
    the client without a context manager) is essential — the `with` block is
    what actually runs the ASGI lifespan events.
    """
    settings.mcp_server_auth_token = "secret"
    with TestClient(create_http_app()) as client:
        resp = client.post(
            "/mcp",
            headers={"Authorization": "Bearer secret", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        assert resp.status_code == 200
