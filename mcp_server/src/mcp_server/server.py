from mcp.server import MCPServer

from . import tools
from .auth import BearerAuthMiddleware
from .config import settings
from .logging_config import configure_logging


def create_server() -> MCPServer:
    mcp = MCPServer("rag-server")
    mcp.tool(name="search_docs")(tools.search_docs_impl)
    mcp.tool(name="ingest_pdf")(tools.ingest_pdf_impl)
    mcp.tool(name="ingest_website")(tools.ingest_website_impl)
    mcp.tool(name="delete_document")(tools.delete_document_impl)
    mcp.tool(name="get_status")(tools.get_status_impl)
    return mcp


def main() -> None:
    configure_logging()
    mcp = create_server()
    if settings.mcp_server_transport == "streamable-http":
        app = mcp.streamable_http_app(host=settings.mcp_server_host)
        app.add_middleware(BearerAuthMiddleware, token=settings.mcp_server_auth_token)
        import uvicorn

        uvicorn.run(app, host=settings.mcp_server_host, port=settings.mcp_server_port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
