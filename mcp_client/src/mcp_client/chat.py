import logging

import httpx
from ollama import AsyncClient
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .config import settings
from .mcp_connection import mcp_session
from .prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

MAX_TOOL_ITERATIONS = 10

_client = AsyncClient(host=settings.ollama_host)


@retry(
    # The installed `ollama` AsyncClient catches httpx connection failures
    # (e.g. httpx.ConnectError when the Ollama container is down/starting)
    # internally and re-raises them as a builtin ConnectionError rather than
    # an httpx exception, so both types must be retried on. Verified against
    # the real installed `ollama` package: connecting to an unreachable host
    # raises `ConnectionError` (builtin), not `httpx.TransportError`.
    retry=retry_if_exception_type((httpx.TransportError, ConnectionError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _call_ollama_chat(**kwargs):
    return await _client.chat(**kwargs)


def _mcp_tool_to_ollama_tool(tool) -> dict:
    """Convert an MCP Tool (name/description/input_schema) into the tool-definition
    dict shape the Ollama chat API expects: {"type": "function", "function": {...}}.
    """
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        },
    }


def _extract_text(content_blocks) -> str:
    """Join the text of all text content blocks in an MCP CallToolResult.content list."""
    return "".join(block.text for block in content_blocks if getattr(block, "text", None))


async def run_chat_turn(history: list[dict], user_message: str) -> dict:
    logger.info(
        "chat turn started",
        extra={"history_length": len(history), "message_length": len(user_message or "")},
    )
    logger.debug("chat turn user message", extra={"user_message": user_message})

    messages: list[dict] = list(history) + [{"role": "user", "content": user_message}]
    tool_calls_made: list[str] = []
    final_text = ""

    try:
        async with mcp_session() as session:
            tools_result = await session.list_tools()
            ollama_tools = [_mcp_tool_to_ollama_tool(t) for t in tools_result.tools]

            for iteration in range(MAX_TOOL_ITERATIONS):
                response = await _call_ollama_chat(
                    model=settings.ollama_model,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
                    tools=ollama_tools,
                )
                message = response.message
                final_text = message.content or ""

                if not message.tool_calls:
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content or "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": dict(tc.function.arguments),
                                }
                            }
                            for tc in message.tool_calls
                        ],
                    }
                )

                for tc in message.tool_calls:
                    tool_name = tc.function.name
                    tool_args = dict(tc.function.arguments)
                    tool_calls_made.append(tool_name)
                    logger.info(
                        "chat turn tool call requested",
                        extra={"tool": tool_name, "iteration": iteration},
                    )

                    result = await session.call_tool(tool_name, tool_args)
                    # Even on error, surface the text so the model can see and react
                    # to it rather than silently swallowing the failure.
                    text = _extract_text(result.content)
                    messages.append({"role": "tool", "tool_name": tool_name, "content": text})
            else:
                logger.warning(
                    "chat turn hit MAX_TOOL_ITERATIONS cap",
                    extra={"max_tool_iterations": MAX_TOOL_ITERATIONS, "tool_calls_made": len(tool_calls_made)},
                )
    except Exception:
        logger.exception("chat turn failed")
        raise

    messages.append({"role": "assistant", "content": final_text})
    logger.info(
        "chat turn completed",
        extra={"answer_length": len(final_text), "tool_call_count": len(tool_calls_made)},
    )
    return {"answer": final_text, "history": messages, "tool_calls": tool_calls_made}
