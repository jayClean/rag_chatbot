from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from mcp.types import Tool

from mcp_client.chat import run_chat_turn
from mcp_client.config import settings


class _FakeFunction:
    def __init__(self, name, arguments):
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name, arguments):
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChatResponse:
    def __init__(self, content, tool_calls=None):
        self.message = _FakeMessage(content, tool_calls)


class _FakeSessionCtx:
    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *args):
        return False


class _FakeTextBlock:
    def __init__(self, text):
        self.text = text


@pytest.mark.asyncio
async def test_run_chat_turn_returns_final_text_and_updates_history():
    # Round 1: model requests a tool call. It also happens to include some
    # (should-be-ignored) text -- the final answer must come from the LAST
    # round, not this one, to guard against the "first text wins" bug.
    tool_call_response = _FakeChatResponse(
        content="Let me look that up.",
        tool_calls=[_FakeToolCall("search_docs", {"query": "the answer"})],
    )
    # Round 2: model returns the final answer with no further tool calls.
    final_response = _FakeChatResponse(content="The answer is 42.", tool_calls=None)

    mock_chat = AsyncMock(side_effect=[tool_call_response, final_response])

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(
        tools=[
            Tool(
                name="search_docs",
                description="Search the docs",
                inputSchema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ]
    )
    fake_session.call_tool.return_value = SimpleNamespace(
        content=[_FakeTextBlock("doc result: 42")], is_error=False
    )

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        result = await run_chat_turn(history=[], user_message="What is the answer?")

    # list_tools was actually called to build the tool defs.
    fake_session.list_tools.assert_called_once()

    # call_tool was invoked with the tool name + parsed arguments from the
    # mocked tool-call response, not hardcoded.
    fake_session.call_tool.assert_called_once_with("search_docs", {"query": "the answer"})

    # The Ollama chat endpoint was called twice (tool round + final round).
    assert mock_chat.call_count == 2
    first_call_kwargs = mock_chat.call_args_list[0].kwargs
    assert first_call_kwargs["model"] == settings.ollama_model
    assert first_call_kwargs["tools"][0]["function"]["name"] == "search_docs"

    # Gap: the LAST round's text wins, not the first round's text.
    assert result["answer"] == "The answer is 42."
    assert result["tool_calls"] == ["search_docs"]

    # History ends on the user turn followed by the final assistant turn,
    # with the intermediate tool-call bookkeeping in between.
    assert result["history"][0] == {"role": "user", "content": "What is the answer?"}
    assert result["history"][-1] == {"role": "assistant", "content": "The answer is 42."}


@pytest.mark.asyncio
async def test_run_chat_turn_returns_final_text_with_no_tool_calls():
    final_response = _FakeChatResponse(content="No tools needed.", tool_calls=None)
    mock_chat = AsyncMock(side_effect=[final_response])

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(tools=[])

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        result = await run_chat_turn(history=[], user_message="Hello")

    fake_session.call_tool.assert_not_called()
    assert result["answer"] == "No tools needed."
    assert result["tool_calls"] == []
    assert result["history"][-1] == {"role": "assistant", "content": "No tools needed."}


@pytest.mark.asyncio
async def test_run_chat_turn_caps_tool_call_iterations():
    # The model keeps requesting tool calls forever; we must stop after the
    # cap rather than looping infinitely, and return the last response's text.
    looping_response = _FakeChatResponse(
        content="still working",
        tool_calls=[_FakeToolCall("search_docs", {"query": "x"})],
    )
    mock_chat = AsyncMock(return_value=looping_response)

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(
        tools=[
            Tool(
                name="search_docs",
                description="Search the docs",
                inputSchema={"type": "object", "properties": {}},
            )
        ]
    )
    fake_session.call_tool.return_value = SimpleNamespace(
        content=[_FakeTextBlock("result")], is_error=False
    )

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        result = await run_chat_turn(history=[], user_message="Loop forever please")

    assert mock_chat.call_count == 10
    assert result["answer"] == "still working"
    assert len(result["tool_calls"]) == 10


@pytest.mark.asyncio
async def test_run_chat_turn_includes_error_text_from_failed_tool_call():
    tool_call_response = _FakeChatResponse(
        content="",
        tool_calls=[_FakeToolCall("search_docs", {"query": "bad"})],
    )
    final_response = _FakeChatResponse(content="Handled the error.", tool_calls=None)
    mock_chat = AsyncMock(side_effect=[tool_call_response, final_response])

    fake_session = AsyncMock()
    fake_session.list_tools.return_value = SimpleNamespace(
        tools=[
            Tool(
                name="search_docs",
                description="Search the docs",
                inputSchema={"type": "object", "properties": {}},
            )
        ]
    )
    fake_session.call_tool.return_value = SimpleNamespace(
        content=[_FakeTextBlock("boom: tool failed")], is_error=True
    )

    with patch("mcp_client.chat.mcp_session", return_value=_FakeSessionCtx(fake_session)), \
         patch("mcp_client.chat._client.chat", mock_chat):
        result = await run_chat_turn(history=[], user_message="Trigger an error")

    # The error text must reach the model as a tool result, not be swallowed.
    tool_result_entries = [m for m in result["history"] if m.get("role") == "tool"]
    assert len(tool_result_entries) == 1
    assert "boom: tool failed" in tool_result_entries[0]["content"]
    assert result["answer"] == "Handled the error."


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


@pytest.mark.asyncio
async def test_ollama_chat_call_retries_on_builtin_connection_error_then_succeeds():
    # The real `ollama` client wraps httpx.ConnectError into a builtin
    # ConnectionError before it reaches our code -- this test proves the
    # retry decorator actually catches THAT exception type, not just
    # httpx.ConnectError directly. Reverting the decorator's exception
    # filter to `retry_if_exception_type(httpx.TransportError)` only
    # must make this test fail (call_count == 1, not 3).
    final_response = _FakeChatResponse(content="ok after retry", tool_calls=None)
    mock_chat = AsyncMock(
        side_effect=[
            ConnectionError("simulated builtin connection error"),
            ConnectionError("simulated builtin connection error"),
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
async def test_real_ollama_client_raises_connection_error_on_unreachable_host():
    """Anchors the mocked retry tests above to reality: the installed `ollama`
    AsyncClient catches httpx connection failures internally and re-raises
    them as a builtin ConnectionError, not an httpx exception. This makes a
    real (failing, fast) connection attempt to an unused local port -- no
    network access is needed for it to fail immediately.
    """
    from ollama import AsyncClient as RealAsyncClient

    unreachable_client = RealAsyncClient(host="http://localhost:1")
    with pytest.raises(ConnectionError):
        await unreachable_client.chat(model="x", messages=[{"role": "user", "content": "hi"}])
