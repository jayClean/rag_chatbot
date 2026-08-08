# RAG MCP Chatbot

## Overview

This is a Retrieval-Augmented Generation (RAG) system built around the Model
Context Protocol (MCP). It has two independently deployable pieces:

- **`mcp_server/`** — an MCP server exposing RAG tools (`search_docs`,
  `ingest_pdf`, `ingest_website`, `delete_document`, `get_status`) backed by
  [Qdrant](https://qdrant.tech/) as the vector store. It speaks the standard
  MCP protocol over Streamable HTTP (or stdio), so it can be used by *any*
  MCP-compatible client — this repo's own chat client, Claude Desktop, Claude
  Code, or any other MCP client — not just the bundled one.
- **`mcp_client/`** — a FastAPI app + CLI that connects to the MCP server as
  an MCP client and drives a chat loop, using a local [Ollama](https://ollama.com/)
  model as the LLM. The model decides when to call the MCP tools (e.g. to
  ingest a document or search existing ones) as part of answering a chat
  message — there are no separate `/ingest/*` REST endpoints.

Qdrant, the MCP server, and the chat client run via Docker Compose. Ollama
runs **natively on the host**, not in Docker — Docker Desktop's Linux VM has
no GPU/Metal passthrough on macOS, so a containerized Ollama is stuck on
CPU-only inference and is dramatically slower than running it directly on
the host. The whole setup requires **no paid API key** — everything runs
locally/self-hosted.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [Docker Compose](https://docs.docker.com/compose/) (v2, bundled with recent
  Docker Desktop / Docker Engine — `docker compose ...`)
- [Ollama](https://ollama.com/download), installed and running natively on
  the host (`ollama serve`, or the Ollama.app menu-bar app) — **not** via
  Docker

No LLM API key is required. The chat client talks to this native Ollama
instance over `http://host.docker.internal:11434`, which Docker Desktop
resolves to the host automatically (Mac/Windows, no extra config needed).

## Setup

1. Copy the example environment file:

   ```bash
   cp .env.example .env
   ```

   The defaults in `.env.example` work as-is for local use. Note that
   `MCP_SERVER_AUTH_TOKEN` and `CLIENT_API_KEYS` are dev-placeholder values
   (`changeme-dev-token` / `changeme-dev-key`) — fine for local development,
   but should be changed to real secrets before running this anywhere beyond
   your own machine.

2. Start Ollama natively and pull the model the client expects (`qwen3:8b`
   by default, matching `OLLAMA_MODEL` in `.env.example`):

   ```bash
   ollama serve &          # or launch the Ollama.app menu-bar app instead
   ollama pull qwen3:8b
   ```

   This downloads several gigabytes and only needs to be run once — the
   model is stored in Ollama's own local storage (`~/.ollama`), independent
   of Docker entirely.

3. Build and start the Dockerized services:

   ```bash
   docker compose up --build -d
   ```

   This brings up three services on the `rag_net` Docker network:

   | Service      | Purpose                              | Host port |
   |--------------|---------------------------------------|-----------|
   | `qdrant`     | Vector database                       | `6333`    |
   | `mcp-server` | MCP server (RAG tools)                | internal only |
   | `mcp-client` | FastAPI chat app                      | `8080`    |

   `mcp-server` is intentionally not published to the host — `mcp-client`
   reaches it over the internal Compose network at
   `http://mcp-server:8000/mcp`. If you want to point an external MCP client
   (Claude Desktop, Claude Code, etc.) at the server directly, either publish
   a port for it in `docker-compose.yml` or run it standalone outside Compose.

4. Check that everything is healthy:

   ```bash
   docker compose ps
   ollama ps   # confirm the model is loaded and using GPU (PROCESSOR column)
   ```

   All three Compose services should show as `healthy` once `mcp-client` is
   up (it depends on `mcp-server` being healthy first).

### Generating secrets for real deployment

The defaults in `.env.example` (`MCP_SERVER_AUTH_TOKEN=changeme-dev-token`,
`CLIENT_API_KEYS=["changeme-dev-key"]`) are placeholders meant for local,
single-user use only. If this stack is ever reachable by anyone other than
you — a shared machine, a VM with an open port, anything beyond
`localhost` — generate real random values first:

```bash
./scripts/generate_secrets.sh
```

Paste the two printed lines into your `.env`, replacing the `changeme-*`
placeholders, then restart the affected services:

```bash
docker compose up -d --force-recreate mcp-server mcp-client
```

## Using the chat client

The client exposes a small FastAPI HTTP API on `http://localhost:8080`.

### Health check

```bash
curl http://localhost:8080/health
```

```json
{"status": "ok"}
```

### Chat

```bash
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: changeme-dev-key" \
  -d '{"message": "Ingest https://example.com and summarize it"}'
```

```json
{
  "session_id": "b3f1...",
  "answer": "...",
  "tool_calls": ["ingest_website"]
}
```

`X-API-Key` must be one of the keys listed in `CLIENT_API_KEYS` in `.env`
(default: `changeme-dev-key`). Pass `session_id` from a previous response in
the request body to continue the same conversation with history.

Ingesting documents (PDF or website) and searching them is **not** done via
separate REST endpoints — the underlying Ollama model calls the
`ingest_pdf`, `ingest_website`, `search_docs`, `delete_document`, and
`get_status` MCP tools itself, as needed, while producing its chat response.
Just describe what you want in the `message` field (e.g. "ingest this PDF at
path X" or "what have I ingested so far?") and the model will invoke the
appropriate tool(s).

## Using the MCP server independently

`mcp-server` is a standard MCP server and isn't tied to `mcp-client`. Any
MCP-capable client — Claude Desktop, Claude Code, or a custom integration —
can connect to it (over stdio when run directly with
`python -m mcp_server.server`, or over Streamable HTTP when
`MCP_SERVER_TRANSPORT=streamable-http`, as it runs in Docker Compose) and
call `search_docs`, `ingest_pdf`, `ingest_website`, `delete_document`, and
`get_status` directly, without going through the bundled chat client at all.

## Deploying to production

Everything above assumes local Docker Compose on `localhost`. For an actual
internet-reachable deployment (VPS + TLS + domain, Ollama kept on your Mac
over a private Tailscale connection for GPU acceleration), see
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Stopping the stack

```bash
docker compose down
```

Add `-v` to also remove the named volume (`qdrant_storage`) if you want to
wipe ingested vectors. To stop Ollama, since it runs natively rather than in
Docker: `pkill ollama` (or quit the Ollama.app menu-bar app). Its downloaded
models live in `~/.ollama` and aren't affected by `docker compose down`.

## License

MIT
