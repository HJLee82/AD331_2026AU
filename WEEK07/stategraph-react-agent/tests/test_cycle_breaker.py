"""Tests 3–4: hard iteration bound and SHA-256 repeat detection."""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from src.circuit_breaker import MAX_ITERATIONS, hash_tool_call
from src.graph import build_graph, initial_state
from tests.helpers import ScriptedChatModel, call, cfg


def test_max_iteration_hard_bound() -> None:
    """Test 3: a tool that always fails keeps the agent retrying; the breaker stops it at 6."""
    llm = ScriptedChatModel(responses=[
        # Different args each time, so only the iteration bound (not the repeat detector) can stop it
        AIMessage(content="", tool_calls=[call("query_legacy_billing_api", endpoint=f"/invoices?page={i}")])
        for i in range(20)
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("Pull every invoice from the legacy billing API"), cfg("cycle-1"))

    assert out["iteration_count"] == MAX_ITERATIONS == 6
    assert "ITERATION_LIMIT" in out["messages"][-1].content
    tool_results = [m for m in out["messages"] if isinstance(m, ToolMessage) and "ABORTED" not in m.content]
    assert tool_results and all(m.status == "error" for m in tool_results)  # every real call failed
    assert graph.get_state(cfg("cycle-1")).next == ()  # terminated cleanly


def test_sha256_payload_hash_tripping() -> None:
    """Test 4: identical consecutive calls trip the repeat detector, even with keys in a different order."""
    # Normalization: same call, different key order → same fingerprint
    assert hash_tool_call("scale_kubernetes_cluster", {"service_name": "auth-service", "replica_count": 10}) == \
           hash_tool_call("scale_kubernetes_cluster", {"replica_count": 10, "service_name": "auth-service"})

    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("check_billing_balance", account_id="ACC-1001")]),
        AIMessage(content="", tool_calls=[call("check_billing_balance", account_id="ACC-1001")]),
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("What's the balance on ACC-1001?"), cfg("cycle-2"))

    assert "REPEATED_TOOL_CALL" in out["messages"][-1].content
    assert "ABORTED_BY_CIRCUIT_BREAKER" in out["messages"][-2].content
    assert out["iteration_count"] == 2  # stopped long before the iteration bound
