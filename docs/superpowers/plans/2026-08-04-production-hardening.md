# Production Hardening Bundle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden the already-working MCP RAG stack (mcp_server + mcp_client + Qdrant + Ollama) without adding new runtime infrastructure: fix a known health-check gap, document real secret rotation, add retry/backoff around the two external network dependencies (Qdrant, Ollama), add a retrieval-quality eval harness, and wire up CI.

**Architecture:** No new services are added to `docker-compose.yml`. Every change either modifies existing request-handling code in `mcp_server`/`mcp_client`, adds a standalone `eval/` script that runs against an in-memory Qdrant + the real local embedding model (no live Docker stack required), or adds GitHub Actions automation around the existing per-package test suites.

**Tech Stack:** `tenacity` (new dependency, both packages) for retry/backoff; `starlette` `Mount` (already a transitive dependency via `mcp`) for combining the health app with the MCP app; GitHub Actions.

## Global Constraints

- Python 3.11+, `src/` layout, `pytest` — matches every existing task in this project.
- New dependencies are pinned to whatever version actually gets installed (`pip install tenacity`, record the real resolved version) — the same convention used throughout this project's `pyproject.toml`/`requirements.txt` pairs, not a guessed version number.
- No new services in `docker-compose.yml`. No new required environment variables beyond what already exists in `.env.example` (retry policy values are hardcoded constants, not configurable via env — this is intentionally simple; making them configurable is out of scope).
- The MCP server's tool names, transport behavior, and the client's `run_chat_turn(history, user_message) -> {"answer", "history", "tool_calls"}` contract are unchanged by this plan — every task here is additive hardening, not a behavior change to the working system.
- Logging conventions from the existing `logging_config.py` modules apply: use `logging.getLogger(__name__)`, structured `extra={...}` fields, never log secret values.
- Qdrant unit tests use `QdrantClient(location=":memory:")` (no Docker/testcontainers), consistent with every existing `test_qdrant_store.py` test.

---

### Task 1: Mount an unauthenticated `/health` route on mcp-server, fix the healthcheck

**Files:**
- Modify: `mcp_server/src/mcp_server/server.py`
- Test: `mcp_server/tests/test_server.py` (new)
- Modify: `docker-compose.yml` (mcp-server's `healthcheck` block)

**Interfaces:**
- Consumes: `mcp_server.health.health_app` (existing, unchanged — a `Starlette` app with `GET /health` returning `{"status": "ok"}`), `mcp_server.auth.BearerAuthMiddleware` (existing, unchanged), `mcp_server.config.settings` (existing).
- Produces: `mcp_server.server.create_http_app() -> Starlette` — a new function that builds the combined ASGI app (MCP app behind auth, plus unauthenticated `/health`). `main()` is refactored to call it.

**Context:** Right now `mcp_server/src/mcp_server/health.py` defines a `/health` route that is never mounted anywhere — `main()` only runs `mcp.streamable_http_app()` directly with `BearerAuthMiddleware` wrapping the *entire* app, so there is no way to reach `/health` without a valid bearer token. The current `docker-compose.yml` healthcheck works around this by hitting `GET /` and tolerating the resulting 401 as "proof the process is alive" — correct but indirect. This task actually mounts `/health` unauthenticated so the healthcheck (and `depends_on: condition: service_healthy`) can check something real.

- [ ] **Step 1: Write the failing test**

Create `mcp_server/tests/test_server.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd mcp_server && python3.11 -m pytest tests/test_server.py -v`
Expected: FAIL with `ImportError: cannot import name 'create_http_app' from 'mcp_server.server'`

- [ ] **Step 3: Modify `mcp_server/src/mcp_server/server.py`**

Replace the full file contents with:

```python
from mcp.server import MCPServer
from starlette.applications import Starlette
from starlette.routing import Mount

from . import tools
from .auth import BearerAuthMiddleware
from .config import settings
from .health import health_app
from .logging_config import configure_logging


def create_server() -> MCPServer:
    mcp = MCPServer("rag-server")
    mcp.tool(name="search_docs")(tools.search_docs_impl)
    mcp.tool(name="ingest_pdf")(tools.ingest_pdf_impl)
    mcp.tool(name="ingest_website")(tools.ingest_website_impl)
    mcp.tool(name="delete_document")(tools.delete_document_impl)
    mcp.tool(name="get_status")(tools.get_status_impl)
    return mcp


def create_http_app() -> Starlette:
    """Build the combined Streamable HTTP ASGI app for this server.

    The MCP app is mounted at "/" and wrapped in BearerAuthMiddleware exactly
    as before. The health app is mounted at "/health" as a sibling route,
    so it never passes through the MCP app's own middleware stack and stays
    reachable without a bearer token for container healthchecks.
    """
    mcp_app = create_server().streamable_http_app(host=settings.mcp_server_host)
    mcp_app.add_middleware(BearerAuthMiddleware, token=settings.mcp_server_auth_token)
    return Starlette(
        routes=[
            Mount("/health", app=health_app),
            Mount("/", app=mcp_app),
        ]
    )


def main() -> None:
    configure_logging()
    if settings.mcp_server_transport == "streamable-http":
        import uvicorn

        uvicorn.run(create_http_app(), host=settings.mcp_server_host, port=settings.mcp_server_port)
    else:
        create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
```

If mounting `mcp_app` at `Mount("/", app=mcp_app)` does not preserve its internal `/mcp` route path (verify with the test in Step 2 — the `POST /mcp` request must reach the mounted app and get a 401 from its auth middleware, not a 404 from the outer `Starlette` router), adjust the mount path while keeping the required behavior: `/health` reachable with no auth, the MCP app's own route(s) still behind `BearerAuthMiddleware`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd mcp_server && python3.11 -m pytest tests/test_server.py -v`
Expected: 3 passed

- [ ] **Step 5: Run the full mcp_server suite to confirm no regressions**

Run: `cd mcp_server && python3.11 -m pytest -v`
Expected: all previously-passing tests (28 before this task) still pass, plus the 3 new ones.

- [ ] **Step 6: Update the `mcp-server` healthcheck in `docker-compose.yml`**

Replace the `mcp-server` service's `healthcheck` block:

```yaml
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 10s
```

(This replaces the previous try/except-wrapped one-liner that tolerated a 401 on `GET /` — now that `/health` is real and unauthenticated, a plain `urlopen` that raises on any non-2xx is correct.)

Validate the compose file still parses: `docker compose config` (requires a `.env` file to exist in the repo root — copy from `.env.example` first if none exists; do not commit `.env`).

- [ ] **Step 7: Commit**

```bash
git add mcp_server/src/mcp_server/server.py mcp_server/tests/test_server.py docker-compose.yml
git commit -m "feat(server): mount unauthenticated /health route, fix healthcheck"
```

---

### Task 2: Secret rotation script + README documentation

**Files:**
- Create: `scripts/generate_secrets.sh`
- Modify: `README.md`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: a standalone shell script, no Python interface.

**Context:** `.env.example` ships with placeholder values (`MCP_SERVER_AUTH_TOKEN=changeme-dev-token`, `CLIENT_API_KEYS=["changeme-dev-key"]`) that are fine for local single-user use but must never be used as-is for anything reachable beyond your own machine. This task adds a small script to generate real random values and documents when/how to use it. This task does not touch the actual running `.env` file (it's gitignored and machine-specific — regenerating your own local `.env`'s secrets is a manual step you run yourself after this task lands, using the new script).

- [ ] **Step 1: Create `scripts/generate_secrets.sh`**

```bash
#!/usr/bin/env bash
# Generates real random values for MCP_SERVER_AUTH_TOKEN and CLIENT_API_KEYS,
# in the exact .env format expected by mcp_server/mcp_client's Settings classes.
#
# Usage:
#   ./scripts/generate_secrets.sh
#   # paste the printed lines into your .env, replacing the changeme-* placeholders
set -euo pipefail

auth_token=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
client_key=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")

echo "MCP_SERVER_AUTH_TOKEN=${auth_token}"
echo "CLIENT_API_KEYS=[\"${client_key}\"]"
```

- [ ] **Step 2: Make it executable and verify it produces different values on each run**

```bash
chmod +x scripts/generate_secrets.sh
./scripts/generate_secrets.sh
./scripts/generate_secrets.sh
```

Expected: two runs print two different `MCP_SERVER_AUTH_TOKEN=...` / `CLIENT_API_KEYS=[...]` pairs (confirms `secrets.token_urlsafe` is actually generating fresh randomness each run, not printing a cached/hardcoded value). Confirm the `CLIENT_API_KEYS` line is valid JSON-array syntax matching what `mcp_client.config.Settings.client_api_keys: list[str]` expects (pydantic-settings parses list-typed env vars as JSON) — verify with:

```bash
python3.11 -c "import json; json.loads('[\"test-value\"]')"
```

Expected: succeeds with no output (proves the bracket/quote escaping in the script's echo is valid JSON).

- [ ] **Step 3: Add a "Generating secrets for real deployment" section to `README.md`**

Read the current `README.md` first to find where the existing "Setup" / `.env` instructions live, and add a new subsection directly after them (do not restructure unrelated sections):

```markdown
### Generating secrets for real deployment

The defaults in `.env.example` (`MCP_SERVER_AUTH_TOKEN=changeme-dev-token`,
`CLIENT_API_KEYS=["changeme-dev-key"]`) are placeholders meant for local,
single-user use only. If this stack is ever reachable by anyone other than
you — a shared machine, a VM with an open port, anything beyond
`localhost` — generate real random values first:

\`\`\`bash
./scripts/generate_secrets.sh
\`\`\`

Paste the two printed lines into your `.env`, replacing the `changeme-*`
placeholders, then restart the affected services:

\`\`\`bash
docker compose up -d --force-recreate mcp-server mcp-client
\`\`\`
```

- [ ] **Step 4: Commit**

```bash
git add scripts/generate_secrets.sh README.md
git commit -m "feat: add secret-rotation script and deployment documentation"
```

---

### Task 3: Retry/backoff on Qdrant calls (mcp_server)

**Files:**
- Modify: `mcp_server/src/mcp_server/qdrant_store.py`
- Modify: `mcp_server/pyproject.toml` (add `tenacity` dependency)
- Modify: `mcp_server/requirements.txt` (add pinned `tenacity` line)
- Test: `mcp_server/tests/test_qdrant_store.py` (extend existing file)

**Interfaces:**
- Consumes: `mcp_server.qdrant_store.QdrantStore` (existing, unchanged public method signatures — `ensure_collection`, `upsert_chunks`, `search`, `delete_document`, `status`).
- Produces: the same five methods, now each wrapped with a retry policy that retries on transient network errors (not on validation/logic errors) up to 3 attempts total with exponential backoff, re-raising the original exception if all attempts fail.

**Context:** `QdrantStore`'s methods currently call `self.client.*` directly with zero retry — a single transient connection blip to the Qdrant container fails the whole MCP tool call. This task wraps the five public methods with `tenacity`.

- [ ] **Step 1: Install tenacity and record the resolved version**

```bash
cd mcp_server && python3.11 -m pip install tenacity && python3.11 -m pip show tenacity | grep Version
```

Note the printed version — use it for the pins in Step 5.

- [ ] **Step 2: Write the failing tests**

Add to the end of `mcp_server/tests/test_qdrant_store.py` (the existing `VECTOR_SIZE`, `_vector`, and `store` fixture at the top of that file are reused as-is — do not duplicate them):

```python
import httpx


class _FlakyClientWrapper:
    """Wraps a real QdrantClient so a chosen method fails with a transient
    httpx error a fixed number of times before delegating to the real
    implementation — used to exercise the retry decorator without a real
    flaky network."""

    def __init__(self, real_client, method_name: str, fail_times: int):
        self._real_client = real_client
        self._method_name = method_name
        self._fail_times = fail_times
        self.calls = 0

    def __getattr__(self, name):
        real_attr = getattr(self._real_client, name)
        if name != self._method_name:
            return real_attr

        def wrapped(*args, **kwargs):
            self.calls += 1
            if self.calls <= self._fail_times:
                raise httpx.ConnectError("simulated transient network failure")
            return real_attr(*args, **kwargs)

        return wrapped


def test_status_retries_on_transient_connection_error_then_succeeds(store):
    flaky = _FlakyClientWrapper(store.client, "get_collection", fail_times=2)
    store.client = flaky

    status = store.status()

    assert status["collection_name"] == "documents"
    assert flaky.calls == 3


def test_status_gives_up_after_max_attempts_and_reraises(store):
    flaky = _FlakyClientWrapper(store.client, "get_collection", fail_times=5)
    store.client = flaky

    with pytest.raises(httpx.ConnectError):
        store.status()

    assert flaky.calls == 3
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd mcp_server && python3.11 -m pytest tests/test_qdrant_store.py -v -k retries_on_transient`
Expected: FAIL — `flaky.calls` will be `1` (no retry happening yet), not `3`, so the assertions fail.

- [ ] **Step 4: Add the retry decorator in `mcp_server/src/mcp_server/qdrant_store.py`**

Add these imports at the top of the file (alongside the existing `qdrant_client` imports):

```python
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
```

Add this module-level constant right after the `NAMESPACE` constant:

```python
_qdrant_retry = retry(
    retry=retry_if_exception_type(httpx.TransportError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
```

Then decorate each of the five public methods with `@_qdrant_retry` (place it directly above each `def`, inside the class):

```python
    @_qdrant_retry
    def ensure_collection(self, vector_size: int) -> None:
        ...

    @_qdrant_retry
    def upsert_chunks(
        self,
        ...
    ) -> int:
        ...

    @_qdrant_retry
    def search(
        self,
        ...
    ) -> list[dict]:
        ...

    @_qdrant_retry
    def delete_document(self, doc_id: str) -> int:
        ...

    @_qdrant_retry
    def status(self) -> dict:
        ...
```

(`...` above means "keep the existing method body exactly as-is" — only add the decorator line, do not change any method's internals.)

- [ ] **Step 5: Pin the dependency**

In `mcp_server/pyproject.toml`, add to the `dependencies` list (keep alphabetical-ish ordering consistent with the existing list, exact position doesn't matter):

```toml
    "tenacity>=8.0.0",
```

In `mcp_server/requirements.txt`, add a line pinned to the exact version recorded in Step 1, e.g. (replace `X.Y.Z` with the real resolved version):

```
tenacity==X.Y.Z
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd mcp_server && python3.11 -m pytest tests/test_qdrant_store.py -v`
Expected: all tests in this file pass, including the 2 new ones (test run will take a couple of extra seconds due to real backoff waits in the "gives up after max attempts" test — that's expected, not a bug).

- [ ] **Step 7: Run the full mcp_server suite**

Run: `cd mcp_server && python3.11 -m pytest -v`
Expected: all tests pass (30 total after Task 1's 3 additions + this task's 2 additions = 33).

- [ ] **Step 8: Commit**

```bash
git add mcp_server/src/mcp_server/qdrant_store.py mcp_server/pyproject.toml mcp_server/requirements.txt mcp_server/tests/test_qdrant_store.py
git commit -m "feat(server): add retry/backoff around Qdrant calls"
```

---

### Task 4: Retry/backoff on the Ollama chat call (mcp_client)

**Files:**
- Modify: `mcp_client/src/mcp_client/chat.py`
- Modify: `mcp_client/pyproject.toml` (add `tenacity` dependency)
- Modify: `mcp_client/requirements.txt` (add pinned `tenacity` line)
- Test: `mcp_client/tests/test_chat.py` (extend existing file)

**Interfaces:**
- Consumes: nothing new from earlier tasks in this plan (independent of Task 3 — different package).
- Produces: `run_chat_turn`'s public contract is unchanged. A new private helper `_call_ollama_chat(**kwargs)` wraps the actual `_client.chat(...)` call with retry.

**Context:** Same problem as Task 3, on the client side: `run_chat_turn` calls `_client.chat(...)` (the Ollama client) with no retry, so a single transient blip to the local Ollama container fails the whole chat turn. MCP `session.call_tool(...)` calls are deliberately NOT wrapped in this task — that traffic stays on an already-established local session/connection and is lower-risk; keeping retry scope to the external LLM call and (Task 3's) external vector-DB calls is a deliberate boundary, not an oversight.

- [ ] **Step 1: Verify the real exception type the installed `ollama` client raises on a connection failure**

```bash
cd mcp_client && python3.11 -c "
import inspect
import ollama
print(inspect.getsource(ollama.AsyncClient.__init__))
"
```

Confirm the client is built on `httpx` (it should show an `httpx.AsyncClient` or similar being constructed internally, consistent with what Task LLM-swap's introspection already found). If so, `httpx.ConnectError`/`httpx.TransportError` is the correct exception family to retry on — same as Task 3's Qdrant retry. If the installed version's connection-failure exception type differs, adapt the retry decorator's `retry_if_exception_type(...)` argument to match what you actually find, and note the adaptation in your report.

- [ ] **Step 2: Install tenacity and record the resolved version**

```bash
python3.11 -m pip install tenacity && python3.11 -m pip show tenacity | grep Version
```

- [ ] **Step 3: Write the failing test**

Add to `mcp_client/tests/test_chat.py` (reuses the existing `_FakeChatResponse`, `_FakeMessage`, `_FakeSessionCtx`, `SimpleNamespace` imports already at the top of that file — do not duplicate them):

```python
import httpx


@pytest.mark.asyncio
async def test_ollama_chat_call_retries_on_transient_error_then_succeeds():
    final_response = _FakeChatResponse(content="ok after retry", tool_calls=None)
    mock_chat = AsyncMock(
        side_effect=[
            httpx.ConnectError("simulated transient failure"),
            httpx.ConnectError("simulated transient failure"),
            final_response,
        ]
    )

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(tools=[])

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        result = await run_chat_turn(history=[], user_message="Hello")

    assert result["answer"] == "ok after retry"
    assert mock_chat.call_count == 3


@pytest.mark.asyncio
async def test_ollama_chat_call_gives_up_after_max_attempts():
    mock_chat = AsyncMock(side_effect=httpx.ConnectError("simulated transient failure"))

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(tools=[])

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        with pytest.raises(httpx.ConnectError):
            await run_chat_turn(history=[], user_message="Hello")

    assert mock_chat.call_count == 3
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `cd mcp_client && python3.11 -m pytest tests/test_chat.py -v -k gives_up_after_max_attempts`
Expected: FAIL — with no retry wired up yet, `run_chat_turn` currently lets the exception propagate from `logger.exception(...); raise` in the existing `except Exception:` block on the very first call, so `mock_chat.call_count` will be `1`, not `3`.

- [ ] **Step 5: Add the retry wrapper in `mcp_client/src/mcp_client/chat.py`**

Add these imports at the top of the file (alongside the existing `logging`/`ollama` imports):

```python
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
```

Add this right after the `_client = AsyncClient(host=settings.ollama_host)` line:

```python
@retry(
    retry=retry_if_exception_type(httpx.TransportError),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _call_ollama_chat(**kwargs):
    return await _client.chat(**kwargs)
```

Then in `run_chat_turn`, change the existing call site from:

```python
                response = await _client.chat(
                    model=settings.ollama_model,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
                    tools=ollama_tools,
                )
```

to:

```python
                response = await _call_ollama_chat(
                    model=settings.ollama_model,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
                    tools=ollama_tools,
                )
```

(This is the only call-site change needed — the surrounding loop, logging, and exception handling in `run_chat_turn` are unchanged. The existing `logger.exception("chat turn failed"); raise` in the outer `try/except` still fires correctly after all 3 retry attempts are exhausted, since `reraise=True` means the final `httpx.TransportError` propagates out of `_call_ollama_chat` like a normal exception.)

- [ ] **Step 6: Pin the dependency**

In `mcp_client/pyproject.toml`, add to `dependencies`:

```toml
    "tenacity>=8.0.0",
```

In `mcp_client/requirements.txt`, add (using the version from Step 2):

```
tenacity==X.Y.Z
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cd mcp_client && python3.11 -m pytest tests/test_chat.py -v`
Expected: all tests pass (the two new ones bring the file to 6 tests; expect the "gives up" test to take a couple of extra seconds due to real backoff waits — expected, not a bug).

- [ ] **Step 8: Run the full mcp_client suite**

Run: `cd mcp_client && python3.11 -m pytest -v`
Expected: all tests pass (13 total after this task's 2 additions).

- [ ] **Step 9: Commit**

```bash
git add mcp_client/src/mcp_client/chat.py mcp_client/pyproject.toml mcp_client/requirements.txt mcp_client/tests/test_chat.py
git commit -m "feat(client): add retry/backoff around the Ollama chat call"
```

---

### Task 5: Retrieval-quality eval harness

**Files:**
- Create: `eval/corpus/climate.txt`
- Create: `eval/corpus/qdrant.txt`
- Create: `eval/corpus/mcp.txt`
- Create: `eval/golden_qa.jsonl`
- Create: `eval/eval_retrieval.py`

**Interfaces:**
- Consumes: `mcp_server.chunking.split_text`, `mcp_server.embedding.get_embedder`, `mcp_server.qdrant_store.QdrantStore` (all existing, unchanged — requires `mcp_server` to be installed, e.g. `pip install -e mcp_server[dev]`, since this script imports it directly).
- Produces: a standalone script (`python3.11 eval/eval_retrieval.py`) that exits 0 on pass, 1 on fail, and prints a JSON report to stdout. No new importable Python package — this is intentionally a script, not a library.

**Context:** This measures retrieval quality only (recall@k: does the correct source document appear in the top-k search results for each golden question) — not full answer-quality via an LLM judge. That's a deliberate scope boundary: it keeps the harness fast, deterministic, and runnable in CI with no live Docker stack and no LLM call (it uses `QdrantClient(location=":memory:")` plus the real local embedding model, the same pattern every existing `test_qdrant_store.py` test already uses). A fuller answer-quality eval (running actual chat turns through Ollama and judging the answers) is real future work, not built here.

- [ ] **Step 1: Create the fixed golden corpus**

Create `eval/corpus/climate.txt`:

```
Climate change refers to long-term shifts in temperatures and weather patterns. Since the 1800s, human activities have been the main driver of climate change, primarily due to the burning of fossil fuels like coal, oil, and gas, which produces heat-trapping greenhouse gases. The main greenhouse gases are carbon dioxide and methane. Rising global temperatures have led to more frequent and severe droughts, storms, and heat waves. Sea levels are rising due to melting ice sheets and thermal expansion of seawater. Scientists agree that reducing greenhouse gas emissions is essential to limit future warming and its impacts on ecosystems and human societies.
```

Create `eval/corpus/qdrant.txt`:

```
Qdrant is an open-source vector database and similarity search engine designed for storing, indexing, and searching high-dimensional vectors alongside structured payload data. It supports approximate nearest neighbor search using the HNSW algorithm, which enables fast retrieval even over millions of vectors. Qdrant supports payload filtering, allowing searches to be restricted by metadata fields such as category or date. It can be deployed as a standalone server, in a distributed cluster, or run locally in-memory for testing. Common use cases include semantic search, recommendation systems, and retrieval-augmented generation pipelines for large language models.
```

Create `eval/corpus/mcp.txt`:

```
The Model Context Protocol, or MCP, is an open standard that defines how applications provide context and tools to large language models. An MCP server exposes capabilities such as tools, resources, and prompts over a standardized transport, while an MCP client connects to one or more servers and makes those capabilities available to an LLM during a conversation. MCP supports multiple transport mechanisms including standard input/output for local processes and Streamable HTTP for remote servers. Because the protocol is standardized, a single MCP server can be reused by many different client applications, including code editors, chat assistants, and custom agents.
```

- [ ] **Step 2: Create the golden question set**

Create `eval/golden_qa.jsonl`:

```
{"question": "What causes climate change?", "expected_source": "climate.txt", "top_k": 5}
{"question": "What greenhouse gases contribute to global warming?", "expected_source": "climate.txt", "top_k": 5}
{"question": "What is causing sea levels to rise?", "expected_source": "climate.txt", "top_k": 5}
{"question": "How does Qdrant search for similar vectors?", "expected_source": "qdrant.txt", "top_k": 5}
{"question": "What algorithm does Qdrant use for nearest neighbor search?", "expected_source": "qdrant.txt", "top_k": 5}
{"question": "What kind of metadata filtering does Qdrant support during search?", "expected_source": "qdrant.txt", "top_k": 5}
{"question": "What transports does MCP support?", "expected_source": "mcp.txt", "top_k": 5}
{"question": "What is an MCP server responsible for exposing?", "expected_source": "mcp.txt", "top_k": 5}
{"question": "Why is MCP considered a standardized protocol beneficial for reuse?", "expected_source": "mcp.txt", "top_k": 5}
```

- [ ] **Step 3: Write `eval/eval_retrieval.py`**

```python
"""Retrieval-quality eval harness.

Ingests a small fixed corpus (eval/corpus/*.txt) into an in-memory Qdrant
collection using the real mcp_server embedding + chunking pipeline, then
measures recall@k against the golden question set in eval/golden_qa.jsonl:
for each question, does the expected source document appear anywhere in the
top-k search results?

This is retrieval-only -- it does not run a chat turn or judge answer
quality, so it needs no live Docker services and no LLM call.

Prerequisite: mcp_server must be installed, e.g.:
    cd mcp_server && pip install -e ".[dev]"

Run:
    python3.11 eval/eval_retrieval.py
"""

import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from mcp_server.chunking import split_text
from mcp_server.embedding import get_embedder
from mcp_server.qdrant_store import QdrantStore

CORPUS_DIR = Path(__file__).parent / "corpus"
GOLDEN_QA_PATH = Path(__file__).parent / "golden_qa.jsonl"
RECALL_THRESHOLD = 0.8


def ingest_corpus(store: QdrantStore) -> None:
    embedder = get_embedder()
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        text = path.read_text()
        chunks = split_text(text)
        if not chunks:
            continue
        embeddings = embedder.embed_batch(chunks)
        store.upsert_chunks(
            doc_id=path.name,
            source=path.name,
            source_type="eval_corpus",
            chunks=chunks,
            embeddings=embeddings,
        )


def load_golden_qa() -> list[dict]:
    with GOLDEN_QA_PATH.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_eval() -> dict:
    client = QdrantClient(location=":memory:")
    store = QdrantStore(client=client)
    embedder = get_embedder()
    store.ensure_collection(embedder.dimension)
    ingest_corpus(store)

    golden = load_golden_qa()
    hits = 0
    results = []
    for item in golden:
        vector = embedder.embed(item["question"])
        top_k = item.get("top_k", 5)
        search_results = store.search(vector, top_k=top_k)
        found_sources = {r["source"] for r in search_results}
        hit = item["expected_source"] in found_sources
        hits += int(hit)
        results.append(
            {"question": item["question"], "expected_source": item["expected_source"], "hit": hit}
        )

    recall_at_k = hits / len(golden) if golden else 0.0
    return {"recall_at_k": recall_at_k, "total": len(golden), "hits": hits, "results": results}


def main() -> None:
    report = run_eval()
    print(json.dumps(report, indent=2))
    if report["recall_at_k"] < RECALL_THRESHOLD:
        print(
            f"FAIL: recall@k {report['recall_at_k']:.2f} below {RECALL_THRESHOLD} threshold",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"PASS: recall@k {report['recall_at_k']:.2f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run it for real and record the actual recall achieved**

```bash
cd mcp_server && pip install -e ".[dev]" && cd ..
python3.11 eval/eval_retrieval.py
```

Expected: exit code 0, `PASS: recall@k ...` printed, with the JSON report showing each of the 9 questions and whether it hit. If the real recall comes back below `RECALL_THRESHOLD = 0.8` (7.2 out of 9 — i.e. 2 or more misses), do not lower the threshold to force a pass — instead inspect which questions missed and why (e.g. a question phrased too generically, or a corpus passage too short to produce a distinguishing chunk) and revise that specific question or corpus passage, then re-run. Report the final real recall number achieved in your report — do not claim a number you didn't actually observe.

- [ ] **Step 5: Commit**

```bash
git add eval/
git commit -m "feat: add retrieval-quality eval harness with golden Q&A set"
```

---

### Task 6: CI/CD via GitHub Actions

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: `mcp_server/pyproject.toml`, `mcp_client/pyproject.toml` (existing install commands), `eval/eval_retrieval.py` (Task 5's output), `mcp_server/Dockerfile`, `mcp_client/Dockerfile` (existing, unchanged).
- Produces: a GitHub Actions workflow with four jobs: `test-mcp-server`, `test-mcp-client`, `eval-retrieval` (depends on `test-mcp-server`), `build-images` (depends on both test jobs).

**Context:** This repo has a GitHub remote already configured (`origin`). Right now nothing runs automatically on push/PR — both test suites, the new eval harness, and the Docker builds only run when someone remembers to run them by hand.

- [ ] **Step 1: Create `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test-mcp-server:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install mcp_server
        working-directory: mcp_server
        run: pip install -e ".[dev]"
      - name: Run tests
        working-directory: mcp_server
        run: python -m pytest -v

  test-mcp-client:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install mcp_client
        working-directory: mcp_client
        run: pip install -e ".[dev]"
      - name: Run tests
        working-directory: mcp_client
        run: python -m pytest -v

  eval-retrieval:
    runs-on: ubuntu-latest
    needs: test-mcp-server
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - name: Install mcp_server
        working-directory: mcp_server
        run: pip install -e ".[dev]"
      - name: Run retrieval eval harness
        run: python eval/eval_retrieval.py

  build-images:
    runs-on: ubuntu-latest
    needs: [test-mcp-server, test-mcp-client]
    steps:
      - uses: actions/checkout@v4
      - name: Build mcp-server image
        run: docker build -t mcp-server:ci ./mcp_server
      - name: Build mcp-client image
        run: docker build -t mcp-client:ci ./mcp_client
```

- [ ] **Step 2: Validate the YAML is well-formed**

```bash
python3.11 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml')); print('valid YAML')"
```

Expected: `valid YAML` printed, no exception. (If `PyYAML` isn't installed in this environment, `pip install pyyaml` first — it's only needed for this one-off validation, not a project dependency.)

- [ ] **Step 3: Cross-check the install/test commands against what actually works locally**

Confirm each `run:` command in the workflow matches a command already verified to work earlier in this plan/project:
- `pip install -e ".[dev]"` inside `mcp_server/` and `mcp_client/` — matches Task 1's original install pattern used throughout this project.
- `python -m pytest -v` — matches every test-running step in every prior task.
- `python eval/eval_retrieval.py` — matches Task 5 Step 4.
- `docker build -t <name> ./mcp_server` / `./mcp_client` — matches the existing, working `Dockerfile`s in each directory (no changes needed to either Dockerfile for this task).

This workflow has not been run on GitHub's infrastructure as part of this task (that requires pushing, which is outside this plan's scope — pushing to the remote is a decision for whoever is driving this session, not an automatic step). Note this clearly in your report: the workflow is locally validated (syntax + command cross-check) but not yet proven green on GitHub Actions.

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "feat: add GitHub Actions CI (tests, retrieval eval, Docker builds)"
```

---

## Verification

- `cd mcp_server && python3.11 -m pytest -v` — all tests pass (33 total: 28 pre-existing + 3 from Task 1 + 2 from Task 3).
- `cd mcp_client && python3.11 -m pytest -v` — all tests pass (13 total: 11 pre-existing + 2 from Task 4).
- `python3.11 eval/eval_retrieval.py` — exits 0, recall@k ≥ 0.8 against the real 9-question golden set.
- `docker compose config` — still parses cleanly after Task 1's healthcheck change.
- `docker compose up --build -d` then `docker compose ps` — all four services healthy, including mcp-server now genuinely healthy via `/health` rather than the previous 401-tolerant workaround.
- The full live smoke test from earlier in this project (`POST /chat` asking to ingest a Wikipedia page and answer a question about it) still returns 200 with a correct answer — confirms none of this hardening broke the working system.
- `python3.11 -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` — valid YAML (does not confirm a green run on GitHub — that requires an explicit push/PR decision, out of scope for this plan).
