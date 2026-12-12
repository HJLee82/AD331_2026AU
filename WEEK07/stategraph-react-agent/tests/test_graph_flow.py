"""Tests 1–2: autonomous traversal of safe tools and multi-turn memory."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from src.graph import build_graph, initial_state
from tests.helpers import RecallModel, ScriptedChatModel, call, cfg


def test_safe_tool_autonomous_traversal() -> None:
    """Test 1: a safe read-only query runs agent → breaker → executor → agent → END, no interrupt."""
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("query_service_metrics", service_name="auth-service")]),
        AIMessage(content="auth-service error rate is 7.2%."),
    ])
    graph = build_graph(llm, MemorySaver())

    visited: list[str] = []
    for step in graph.stream(initial_state("What's the error rate on auth-service?"), cfg("flow-1"),
                             stream_mode="updates"):
        visited.extend(step.keys())

    assert visited == ["agent_node", "circuit_breaker_node", "tool_executor_node", "agent_node"]
    assert "__interrupt__" not in visited
    assert graph.get_state(cfg("flow-1")).next == ()  # reached END

    messages = graph.get_state(cfg("flow-1")).values["messages"]
    tool_msg = next(m for m in messages if isinstance(m, ToolMessage))
    assert '"error_rate_pct": 7.2' in tool_msg.content
    assert messages[-1].content == "auth-service error rate is 7.2%."


def test_multi_turn_memory_checkpointing() -> None:
    """Test 2: the same thread_id remembers earlier turns; a different thread does not."""
    graph = build_graph(RecallModel(), MemorySaver())

    graph.invoke(initial_state("My name is Alice"), cfg("alice"))
    out = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, cfg("alice"))
    assert out["messages"][-1].content == "Your name is Alice."

    # Session isolation: a new thread has no memory of Alice
    other = graph.invoke(initial_state("What is my name?"), cfg("someone-else"))
    assert other["messages"][-1].content == "I don't know your name."
