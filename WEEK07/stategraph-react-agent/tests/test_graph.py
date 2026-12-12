"""End-to-end tests using a scripted fake chat model (no network)."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import Field

from src.graph import build_graph, initial_state

_ids = itertools.count()


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted AIMessages in order; ``bind_tools`` is a no-op."""

    responses: list[AIMessage] = Field(default_factory=list)
    cursor: Iterator[AIMessage] | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **_: Any,
    ) -> ChatResult:
        if self.cursor is None:
            self.cursor = iter(self.responses)
        return ChatResult(generations=[ChatGeneration(message=next(self.cursor))])


def cfg(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def test_safe_tool_flow() -> None:
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("query_service_metrics", service_name="auth-service")]),
        AIMessage(content="auth-service error rate is 7.2%."),
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("How is auth-service?"), cfg("t1"))
    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert '"error_rate_pct": 7.2' in tool_msg.content
    assert out["messages"][-1].content == "auth-service error rate is 7.2%."
    assert out["iteration_count"] == 2 and len(out["executed_tool_hashes"]) == 1


def test_sensitive_tool_approved() -> None:
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("scale_kubernetes_cluster", service_name="auth-service", replica_count=6)]),
        AIMessage(content="Scaled to 6."),
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("Scale auth-service to 6"), cfg("t2"))
    assert "__interrupt__" in out
    payload = out["__interrupt__"][0].value
    assert payload["sensitive_tools"] == ["scale_kubernetes_cluster"]
    assert graph.get_state(cfg("t2")).next == ("human_approval_gate",)

    out = graph.invoke(Command(resume="APPROVED"), cfg("t2"))
    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert '"status": "SCALED"' in tool_msg.content
    assert out["messages"][-1].content == "Scaled to 6."
    assert out["approval_status"] is None and out["pending_approval"] is None


def test_sensitive_tool_rejected() -> None:
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", recipient_id="R-9", amount_usd=50000.0)]),
        AIMessage(content="Understood, transfer cancelled."),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("Wire $50k to R-9"), cfg("t3"))
    out = graph.invoke(Command(resume={"decision": "REJECTED", "reason": "Not authorized"}), cfg("t3"))
    tool_msg = next(m for m in out["messages"] if isinstance(m, ToolMessage))
    assert "REJECTED_BY_HUMAN" in tool_msg.content and "Not authorized" in tool_msg.content
    assert out["approval_status"] == "REJECTED"
    assert out["messages"][-1].content == "Understood, transfer cancelled."


def test_repeated_call_trips_breaker() -> None:
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("check_billing_balance", account_id="ACC-1001")]),
        AIMessage(content="", tool_calls=[call("check_billing_balance", account_id="ACC-1001")]),
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("Balance?"), cfg("t4"))
    assert "REPEATED_TOOL_CALL" in out["messages"][-1].content
    assert "ABORTED_BY_CIRCUIT_BREAKER" in out["messages"][-2].content


def test_iteration_limit_trips_breaker() -> None:
    services = ["auth-service", "payments-service", "search-service"]
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("query_service_metrics", service_name=services[i % 3])])
        for i in range(10)
    ])
    graph = build_graph(llm, MemorySaver())
    out = graph.invoke(initial_state("Loop forever"), cfg("t5"))
    assert out["iteration_count"] == 6
    assert "ITERATION_LIMIT" in out["messages"][-1].content


def test_thread_isolation_and_turn_reset() -> None:
    llm = ScriptedChatModel(responses=[
        AIMessage(content="first answer"),
        AIMessage(content="second answer"),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("hi"), cfg("t6"))
    out = graph.invoke({"messages": [HumanMessage(content="again")]}, cfg("t6"))
    assert [m.content for m in out["messages"]] == ["hi", "first answer", "again", "second answer"]
    assert out["iteration_count"] == 1  # reset on new human turn
    assert graph.get_state(cfg("other-thread")).values == {}


def test_rejected_call_is_not_reproposed() -> None:
    transfer = dict(recipient_id="R-9", amount_usd=500.0)
    llm = ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", **transfer)]),
        AIMessage(content="", tool_calls=[call("execute_wire_transfer", **transfer)]),  # stubborn retry
        AIMessage(content="Understood, transfer cancelled."),
    ])
    graph = build_graph(llm, MemorySaver())
    graph.invoke(initial_state("Wire $500 to R-9"), cfg("t7"))
    graph.invoke(Command(resume="REJECTED"), cfg("t7"))

    
    # The same rejected action must NOT ask the human for approval a second time
    assert graph.get_state(cfg("t7")).next != ("human_approval_gate",)

    # The same rejected action must NOT ask the human for approval a second time
    assert graph.get_state(cfg("t7")).next != ("human_approval_gate",)
    assert "REJECTED_CALL_REPROPOSED" in graph.get_state(cfg("t7")).values["messages"][-1].content

