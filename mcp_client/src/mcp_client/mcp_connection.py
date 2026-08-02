from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from .config import settings


@asynccontextmanager
async def mcp_session():
    """Async context manager yielding an initialized mcp.ClientSession.

    Connects over Streamable HTTP when settings.mcp_transport == "streamable-http",
    otherwise connects over stdio by spawning the configured server command.

    Note: the installed `mcp` package (v2.0.0) exposes the Streamable HTTP
    client as `streamable_http_client` (not `streamablehttp_client` as in
    older versions), it yields a 2-tuple `(read, write)` rather than a
    3-tuple, and it takes an optional pre-configured `httpx2.AsyncClient`
    via `http_client=` instead of a `headers=` kwarg directly -- so custom
    auth headers are applied via `create_mcp_http_client(headers=...)`.
    """
    if settings.mcp_transport == "streamable-http":
        headers = (
            {"Authorization": f"Bearer {settings.mcp_server_auth_token}"}
            if settings.mcp_server_auth_token
            else None
        )
        async with create_mcp_http_client(headers=headers) as http_client:
            async with streamable_http_client(
                settings.mcp_server_url, http_client=http_client
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
    else:
        params = StdioServerParameters(command=settings.mcp_server_command, args=settings.mcp_server_args)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
