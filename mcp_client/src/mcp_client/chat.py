from anthropic import AsyncAnthropic
from anthropic.lib.tools.mcp import async_mcp_tool

from .config import settings
from .mcp_connection import mcp_session
from .prompt import SYSTEM_PROMPT

_client = AsyncAnthropic(api_key=settings.anthropic_api_key)


async def run_chat_turn(history: list[dict], user_message: str) -> dict:
    messages = list(history) + [{"role": "user", "content": user_message}]

    async with mcp_session() as session:
        tools_result = await session.list_tools()
        tools = [async_mcp_tool(t, session) for t in tools_result.tools]

        runner = _client.beta.messages.tool_runner(
            model=settings.anthropic_model,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )

        final_text = ""
        tool_calls_made: list[str] = []
        async for msg in runner:
            for block in msg.content:
                if block.type == "text":
                    final_text = block.text
                elif block.type == "tool_use":
                    tool_calls_made.append(block.name)

    messages.append({"role": "assistant", "content": final_text})
    return {"answer": final_text, "history": messages, "tool_calls": tool_calls_made}
