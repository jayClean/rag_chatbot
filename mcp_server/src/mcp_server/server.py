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
    as before. The health app's route is spliced in as a sibling top-level
    route (not a `Mount("/health", ...)`), so it never passes through the MCP
    app's own middleware stack and stays reachable without a bearer token for
    container healthchecks.

    Note: `Mount("/health", app=health_app)` was tried first, but Starlette's
    `Mount` only matches sub-paths of the form "/health/..." (its path regex
    requires a trailing "/" before any remainder) — a bare `GET /health` with
    no trailing slash never matches the mount at all and instead falls
    through to the catch-all `Mount("/", app=mcp_app)`. Splicing
    `health_app.routes` (an exact `Route(path="/health", ...)`) directly into
    the outer router avoids that pitfall and matches the bare path exactly.

    Important: Starlette's `Mount` does NOT propagate a mounted sub-app's own
    `lifespan` into the outer app. `mcp_app`'s lifespan is what starts its
    `StreamableHTTPSessionManager` task group; without explicitly forwarding
    it here, that task group never gets initialized and every real MCP
    request (e.g. the `initialize` handshake) fails with
    `RuntimeError: Task group is not initialized. Make sure to use run().`
    So we pass `mcp_app.router.lifespan_context` through as the outer app's
    lifespan to ensure it actually runs.
    """
    mcp_app = create_server().streamable_http_app(host=settings.mcp_server_host)
    mcp_app.add_middleware(BearerAuthMiddleware, token=settings.mcp_server_auth_token)
    return Starlette(
        routes=[
            *health_app.routes,
            Mount("/", app=mcp_app),
        ],
        lifespan=lambda app: mcp_app.router.lifespan_context(mcp_app),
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
