"""Required tests 4-5: MCP discovery over real stdio + a chained agent loop with a fake OpenAI."""
import json
from types import SimpleNamespace

import pytest
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from src.client.agent_loop import mcp_tools_to_openai, run_agent, server_params

EXPECTED_TOOLS = {"query_database", "get_current_weather", "calculate_expression"}


# Test 4: start the real MCP server and discover its tools
@pytest.mark.asyncio
async def test_discovery_finds_three_tools():
    async with stdio_client(server_params()) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        names = {t.name for t in (await session.list_tools()).tools}
    assert names == EXPECTED_TOOLS


# ---------- fake OpenAI client: returns scripted replies, records what it was sent ----------
class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=True):
        data = {"role": "assistant"}
        if self.content is not None:
            data["content"] = self.content
        if self.tool_calls:
            data["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in self.tool_calls
            ]
        return data


def tool_call(call_id, name, args):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


class FakeOpenAI:
    def __init__(self, replies):
        self._replies = list(replies)
        self.sent = []  # the messages list the model received on each turn
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.sent.append([dict(m) for m in kwargs["messages"]])
        return SimpleNamespace(choices=[SimpleNamespace(message=self._replies.pop(0))])


# Test 5: SQL -> math chain ends with an assistant answer within 3 turns
@pytest.mark.asyncio
async def test_chained_sql_then_math_loop(db_path, monkeypatch):
    monkeypatch.setenv("ENTERPRISE_DB_PATH", str(db_path))  # server uses the test DB copy
    fake = FakeOpenAI([
        FakeMessage(tool_calls=[tool_call("call_sql", "query_database", {"sql_query":
            "SELECT o.quantity, p.unit_price FROM orders o JOIN products p ON p.sku = o.sku "
            "WHERE o.order_id = 4492"})]),
        FakeMessage(tool_calls=[tool_call("call_math", "calculate_expression",
                                          {"expression": "12 * 1850.0 * 0.035"})]),
        FakeMessage(content="The 3.5% premium on order #4492 is $777.00."),
    ])
    trace = []

    async with stdio_client(server_params()) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = mcp_tools_to_openai((await session.list_tools()).tools)
        answer = await run_agent(session, fake, "Premium for order 4492?", tools, trace=trace)

    assert answer == "The 3.5% premium on order #4492 is $777.00."
    assert len(fake.sent) <= 3
    assert [s["tool"] for s in trace] == ["query_database", "calculate_expression"]
    assert "1850" in trace[0]["result"] and trace[1]["result"] == "777.0"
    # the turn-2 request must carry a tool message answering call_sql
    tool_msgs = [m for m in fake.sent[1] if m.get("role") == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "call_sql"