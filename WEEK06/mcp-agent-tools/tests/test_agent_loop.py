import json
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent, Tool
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

from src.client.agent_loop import execute_tool_call, mcp_tools_to_openai, run_agent


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=json.dumps(args))
    )


class FakeOpenAI:
    """Returns scripted assistant messages and records every request."""

    def __init__(self, replies: list[ChatCompletionMessage]) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        self.requests.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else self.last
        self.last = reply
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        self.calls.append((name, arguments))
        if name == "boom":
            raise RuntimeError("connection lost")
        return CallToolResult(content=[TextContent(type="text", text=f"{name} ok")])


def test_mcp_tools_to_openai() -> None:
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools = [Tool(name="get_current_weather", description="Weather", inputSchema=schema)]
    assert mcp_tools_to_openai(tools) == [
        {"type": "function", "function": {"name": "get_current_weather", "description": "Weather", "parameters": schema}}
    ]


async def test_tool_results_match_tool_call_ids() -> None:
    client = FakeOpenAI(
        [
            ChatCompletionMessage(
                role="assistant",
                tool_calls=[
                    _tool_call("call_a", "query_database", {"sql_query": "SELECT 1"}),
                    _tool_call("call_b", "get_current_weather", {"city": "Seattle"}),
                ],
            ),
            ChatCompletionMessage(role="assistant", content="All done."),
        ]
    )
    session = FakeSession()

    answer = await run_agent(session, client, "hi", tools=[])  # type: ignore[arg-type]

    assert answer == "All done."
    assert session.calls == [("query_database", {"sql_query": "SELECT 1"}), ("get_current_weather", {"city": "Seattle"})]
    second_request = client.requests[1]
    assert second_request[2]["role"] == "assistant" and len(second_request[2]["tool_calls"]) == 2
    tool_msgs = [m for m in second_request if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
        ("call_a", "query_database ok"),
        ("call_b", "get_current_weather ok"),
    ]


async def test_stops_at_max_turns() -> None:
    looping = ChatCompletionMessage(role="assistant", tool_calls=[_tool_call("c", "calculate_expression", {"expression": "1"})])
    client = FakeOpenAI([looping])
    session = FakeSession()

    answer = await run_agent(session, client, "loop forever", tools=[], max_turns=5)  # type: ignore[arg-type]

    assert "Stopped after 5 turns" in answer
    assert len(client.requests) == 5
    assert len(session.calls) == 5


async def test_execute_tool_call_returns_errors_as_text() -> None:
    session = FakeSession()
    assert (await execute_tool_call(session, "x", "{not json")).startswith("Error: arguments were not valid JSON")  # type: ignore[arg-type]
    assert "connection lost" in await execute_tool_call(session, "boom", "{}")  # type: ignore[arg-type]


async def test_is_error_result_is_prefixed() -> None:
    class ErrSession:
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
            return CallToolResult(content=[TextContent(type="text", text="validation failed")], isError=True)

    assert await execute_tool_call(ErrSession(), "t", "{}") == "Error: validation failed"  # type: ignore[arg-type]
