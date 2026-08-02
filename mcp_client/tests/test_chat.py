from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from mcp_client.chat import run_chat_turn
from mcp_client.config import settings
from mcp_client.prompt import SYSTEM_PROMPT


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
    # Add multiple text blocks to test that we extract the LAST one, not the first
    fake_initial_msg = SimpleNamespace(content=[_FakeContentBlock("text", text="Earlier answer")])
    fake_tool_call_msg = SimpleNamespace(content=[_FakeContentBlock("tool_use", name="search_docs")])
    fake_final_msg = SimpleNamespace(content=[_FakeContentBlock("text", text="The answer is 42.")])
    fake_runner = _FakeRunner([fake_initial_msg, fake_tool_call_msg, fake_final_msg])

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(tools=[SimpleNamespace(name="search_docs")])

    class _FakeSessionCtx:
        async def __aenter__(self):
            return fake_session

        async def __aexit__(self, *args):
            return False

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx()), \
         patch("mcp_client.chat.async_mcp_tool", side_effect=lambda t, s: t) as mock_async_mcp_tool, \
         patch.object(
             type(__import__("mcp_client.chat", fromlist=["_client"])._client.beta.messages),
             "tool_runner",
             return_value=fake_runner,
         ) as mock_tool_runner:
        result = await run_chat_turn(history=[], user_message="What is the answer?")

    # Gap 1: Assert that list_tools was called
    fake_session.list_tools.assert_called_once()

    # Gap 2: Assert that async_mcp_tool was called once per tool
    mock_async_mcp_tool.assert_called_once()

    # Gap 2: Assert that tool_runner was called with correct kwargs
    mock_tool_runner.assert_called_once()
    call_kwargs = mock_tool_runner.call_args[1]
    assert call_kwargs["model"] == settings.anthropic_model
    assert call_kwargs["system"] == SYSTEM_PROMPT
    # The messages list may be mutated after the call, so check the first element
    # which was what was passed to tool_runner originally
    assert call_kwargs["messages"][0] == {"role": "user", "content": "What is the answer?"}

    # Gap 3: Assert that we extract the LAST text block, not the first
    # (The test now has multiple text blocks, so this properly exercises the behavior)
    assert result["answer"] == "The answer is 42."
    assert result["tool_calls"] == ["search_docs"]
    assert result["history"][-2] == {"role": "user", "content": "What is the answer?"}
    assert result["history"][-1] == {"role": "assistant", "content": "The answer is 42."}
