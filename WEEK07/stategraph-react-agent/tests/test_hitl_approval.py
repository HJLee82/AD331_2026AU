"""Tests 5–8: interruption before sensitive tools, approval, rejection, and no re-prompt loop."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph import build_graph, initial_state
from tests.helpers import ScriptedChatModel, call, cfg


def test_sensitive_action_interruption() -> None:
    """Test 5: a sensitive tool suspends the graph at human_approval_gate before anything runs."""
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", recipient_id="V-8812", amount_usd=1500.0)]),
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("Transfer $1500 to V-8812"), cfg("hitl-1"))

    assert graph.get_state(cfg("hitl-1")).next == ("human_approval_gate",)
    ticket = out["__interrupt__"][0].value
    assert ticket["sensitive_tools"] == ["execute_wire_transfer"]
    assert ticket["tool_calls"][0]["args"] == {"recipient_id": "V-8812", "amount_usd": 1500.0}
    assert not any(isinstance(m, ToolMessage) for m in out["messages"])  # nothing executed yet


def test_approval_resumption() -> None:
    """Test 6: resuming with APPROVED runs the sensitive tool and reaches END."""
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("scale_kubernetes_cluster", service_name="auth-service", replica_count=10)]),
        AIMessage(content="auth-service scaled from 3 to 10 replicas."),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("Scale auth-service to 10"), cfg("hitl-2"))

    out = graph.invoke(Command(resume="APPROVED"), cfg("hitl-2"))

    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert '"status": "SCALED"' in tool_msg.content and '"replica_count": 10' in tool_msg.content
    assert out["messages"][-1].content == "auth-service scaled from 3 to 10 replicas."
    assert graph.get_state(cfg("hitl-2")).next == ()
    assert out["pending_approval"] is None


def test_rejection_recovery() -> None:
    """Test 7: REJECTED skips the tool, adds the denial to state, and the agent explains it without re-asking."""
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", recipient_id="V-8812", amount_usd=1500.0)]),
        AIMessage(content="The $1,500 transfer to V-8812 was cancelled because it was not approved."),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("Transfer $1500 to V-8812"), cfg("hitl-3"))

    out = graph.invoke(Command(resume={"decision": "REJECTED", "reason": "Not authorized"}), cfg("hitl-3"))

    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert "REJECTED_BY_HUMAN" in tool_msg.content and '"executed": false' in tool_msg.content
    assert "COMPLETED" not in tool_msg.content  # the transfer never ran
    assert out["approval_status"] == "REJECTED"
    assert "cancelled" in out["messages"][-1].content
    assert graph.get_state(cfg("hitl-3")).next == ()  # no second approval request
    assert sum(1 for m in out["messages"] if isinstance(m, AIMessage) and m.tool_calls) == 1


def test_rejected_call_is_not_reproposed() -> None:
    """Finding 3 regression: a stubborn model re-proposing a rejected call trips the breaker."""
    transfer = dict(recipient_id="R-9", amount_usd=500.0)
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", **transfer)]),
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", **transfer)]),  # stubborn retry
        AIMessage(content="Understood, transfer cancelled."),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("Wire $500 to R-9"), cfg("hitl-4"))
    graph.invoke(Command(resume="REJECTED"), cfg("hitl-4"))

    state = graph.get_state(cfg("hitl-4"))
    assert state.next != ("human_approval_gate",)
    assert "REJECTED_CALL_REPROPOSED" in state.values["messages"][-1].content
