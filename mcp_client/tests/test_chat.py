from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from mcp_client.chat import run_chat_turn


class _FakeContentBlock:
    def __init__(self, type_, text=None, name=None):
        self.type = type_
        self.text = text
        self.name = name


class _FakeRunner:
    """Mimics client.beta.messages.tool_runner()'s async iteration protocol."""

    def __init__(self, messages):
        self._messages = messages

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for m in self._messages:
            yield m


@pytest.mark.asyncio
async def test_run_chat_turn_returns_final_text_and_updates_history():
    fake_tool_call_msg = SimpleNamespace(content=[_FakeContentBlock("tool_use", name="search_docs")])
    fake_final_msg = SimpleNamespace(content=[_FakeContentBlock("text", text="The answer is 42.")])
    fake_runner = _FakeRunner([fake_tool_call_msg, fake_final_msg])

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(tools=[SimpleNamespace(name="search_docs")])

    class _FakeSessionCtx:
        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, *args):
            return False

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx()), \
         patch("mcp_client.chat.async_mcp_tool", side_effect=lambda t, s: t), \
         patch.object(
             type(__import__("mcp_client.chat", fromlist=["_client"])._client.beta.messages),
             "tool_runner",
             return_value=fake_runner,
         ):
        result = await run_chat_turn(history=[], user_message="What is the answer?")

    assert result["answer"] == "The answer is 42."
    assert result["tool_calls"] == ["search_docs"]
    assert result["history"][-2] == {"role": "user", "content": "What is the answer?"}
    assert result["history"][-1] == {"role": "assistant", "content": "The answer is 42."}
