r"""State-graph-governed ReAct agent with circuit breaking and HITL approval.

Topology::

    START -> agent_node --(tool_calls)--> circuit_breaker_node --(tripped)--------> error_node -> END
                 ^   \--(no tool_calls)--> END        |  \--(sensitive)--> human_approval_gate
                 |                                    |                      |  (APPROVED)
                 |                                    v                      v
                 +------------------------------ tool_executor_node <--------+
                 +-------------- (REJECTED: rejection ToolMessages) ---------+
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Final, Literal
from langchain_core.tools import BaseTool

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from .circuit_breaker import (
    MAX_ITERATIONS,
    append_hashes,
    evaluate,
    hash_tool_calls,
    last_ai_message,
)
from .state import AgentState, ApprovalStatus, PendingApproval
from .tools import ALL_TOOLS, TOOL_REGISTRY, is_sensitive

# Node names
AGENT: Final = "agent_node"
BREAKER: Final = "circuit_breaker_node"
APPROVAL: Final = "human_approval_gate"
EXECUTOR: Final = "tool_executor_node"
ERROR: Final = "error_node"

SYSTEM_PROMPT: Final = (
    "You are an SRE and finance operations agent. Use tools to gather facts before acting. "
    "When the user requests a scaling or wire-transfer action, call the tool directly. "
    "Do NOT ask the user for permission in chat: the system automatically pauses and gets "
    "human approval before any sensitive tool runs. "
    "Never invent IDs or arguments; if a required value is missing, ask the user. "
    "If a tool result says REJECTED_BY_HUMAN, do not call that tool again; explain and offer alternatives."
)


# ----------------------------------------------------------------------------- helpers
def _pending_tool_calls(messages: Sequence[AnyMessage]) -> tuple[AIMessage | None, list[ToolCall]]:
    ai = last_ai_message(messages)
    return ai, list(ai.tool_calls) if ai is not None else []


def _serialize(result: Any) -> str:
    return result if isinstance(result, str) else json.dumps(result, default=str)


def _normalize_decision(resume: Any) -> tuple[ApprovalStatus, str]:
    """Accept ``"APPROVED"`` / ``"REJECTED"`` or ``{"decision": ..., "reason": ...}``.
    Anything unrecognized is treated as a rejection (fail closed)."""
    if isinstance(resume, dict):
        decision, reason = str(resume.get("decision", "")).upper(), str(resume.get("reason", ""))
    else:
        decision, reason = str(resume).upper(), ""
    if decision == "APPROVED":
        return "APPROVED", reason
    return "REJECTED", reason or "Rejected by human reviewer."


# ------------------------------------------------------------------------------- nodes
def make_agent_node(llm: BaseChatModel, tools: Sequence[BaseTool]):
    model = llm.bind_tools(list(tools))

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = state["messages"]
        # A fresh human message starts a new turn: reset the per-turn loop budget.
        new_turn = bool(messages) and isinstance(messages[-1], HumanMessage)
        iteration = 1 if new_turn else state.get("iteration_count", 0) + 1

        response = model.invoke([SystemMessage(content=SYSTEM_PROMPT), *messages])

        update: dict[str, Any] = {"messages": [response], "iteration_count": iteration}
        if new_turn:
            update["executed_tool_hashes"] = []
            update["rejected_tool_hashes"] = []
        return update

    return agent_node


def route_after_agent(state: AgentState) -> Literal["circuit_breaker_node", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "circuit_breaker_node"
    return "__end__"


def circuit_breaker_node(
    state: AgentState,
) -> Command[Literal["error_node", "human_approval_gate", "tool_executor_node"]]:
    ai, tool_calls = _pending_tool_calls(state["messages"])
    verdict = evaluate(
        state.get("iteration_count", 0),
        state.get("executed_tool_hashes", []),
        tool_calls,
        rejected_tool_hashes=state.get("rejected_tool_hashes", []),
    )
    if verdict.tripped:
        return Command(goto=ERROR)

    sensitive = [tc["name"] for tc in tool_calls if is_sensitive(tc["name"])]
    if sensitive:
        pending: PendingApproval = {
            "ai_message_id": ai.id if ai else None,
            "tool_calls": [{"id": tc["id"], "name": tc["name"], "args": tc["args"]} for tc in tool_calls],
            "sensitive_tools": sensitive,
            "reason": "Batch contains sensitive tool(s) requiring human approval.",
        }
        return Command(goto=APPROVAL, update={"pending_approval": pending, "approval_status": None})

    return Command(goto=EXECUTOR)


def human_approval_gate(state: AgentState) -> Command[Literal["tool_executor_node", "agent_node"]]:
    pending = state.get("pending_approval")
    if pending is None:  # defensive: should be unreachable
        status, reason = "REJECTED", "No pending approval payload found."
    else:
        # Execution pauses here; resumed via graph.invoke(Command(resume=...), config).
        status, reason = _normalize_decision(interrupt(pending))

    if status == "APPROVED":
        return Command(goto=EXECUTOR, update={"approval_status": "APPROVED", "pending_approval": None})

    _, tool_calls = _pending_tool_calls(state["messages"])
    rejections = [
        ToolMessage(
            content=_serialize({"status": "REJECTED_BY_HUMAN", "reason": reason, "executed": False}),
            tool_call_id=tc["id"],
            name=tc["name"],
            status="error",
        )
        for tc in tool_calls
    ]
    rejected_hashes = hash_tool_calls([tc for tc in tool_calls if is_sensitive(tc["name"])])   # ← ADD THIS
    return Command(
        goto=AGENT,
        update={"messages": rejections, "approval_status": "REJECTED", "pending_approval": None, "rejected_tool_hashes": append_hashes(state.get("rejected_tool_hashes", []), rejected_hashes) },
    )


def tool_executor_node(state: AgentState) -> dict[str, Any]:
    _, tool_calls = _pending_tool_calls(state["messages"])
    approved = state.get("approval_status") == "APPROVED"

    results: list[ToolMessage] = []
    for tc in tool_calls:
        name, call_id = tc["name"], tc["id"]
        registered = TOOL_REGISTRY.get(name)
        if registered is None:
            content, status = {"error": f"Unknown tool '{name}'."}, "error"
        elif is_sensitive(name) and not approved:  # defense in depth
            content, status = {"error": f"'{name}' requires human approval."}, "error"
        else:
            try:
                content, status = registered.invoke(tc["args"]), "success"
            except Exception as exc:  # noqa: BLE001 — surface tool failures to the LLM
                content, status = {"error": f"{type(exc).__name__}: {exc}"}, "error"
        results.append(ToolMessage(content=_serialize(content), tool_call_id=call_id, name=name, status=status))

    return {
        "messages": results,
        "executed_tool_hashes": append_hashes(state.get("executed_tool_hashes", []), hash_tool_calls(tool_calls)),
        "approval_status": None,
    }


def error_node(state: AgentState) -> dict[str, Any]:
    _, tool_calls = _pending_tool_calls(state["messages"])
    verdict = evaluate(state.get("iteration_count", 0), state.get("executed_tool_hashes", []), tool_calls, rejected_tool_hashes=state.get("rejected_tool_hashes", []))
    reason = verdict.detail or "Circuit breaker tripped."

    # Close every dangling tool call so the thread remains valid for future turns.
    aborted = [
        ToolMessage(
            content=_serialize({"status": "ABORTED_BY_CIRCUIT_BREAKER", "reason": reason}),
            tool_call_id=tc["id"],
            name=tc["name"],
            status="error",
        )
        for tc in tool_calls
    ]
    final = AIMessage(
        content=(
            f"I stopped this run to prevent a runaway loop ({verdict.reason.value if verdict.reason else 'UNKNOWN'}: "
            f"{reason}). No further actions were taken. Please refine the request or provide more detail."
        )
    )
    return {"messages": [*aborted, final], "pending_approval": None, "approval_status": None}


# ------------------------------------------------------------------------------- build
def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    tools: Sequence[BaseTool] | None = None,
) -> CompiledStateGraph:
    """Compile the agent graph. Pass any chat model supporting ``bind_tools`` (or a fake for
    tests). A checkpointer is required for ``interrupt()``; defaults to ``MemorySaver()``.

    Invoke with ``config={"configurable": {"thread_id": "<id>"}}``.
    """
    builder = StateGraph(AgentState)
    builder.add_node(AGENT, make_agent_node(llm, tools if tools is not None else ALL_TOOLS))
    builder.add_node(BREAKER, circuit_breaker_node)
    builder.add_node(APPROVAL, human_approval_gate)
    builder.add_node(EXECUTOR, tool_executor_node)
    builder.add_node(ERROR, error_node)

    builder.add_edge(START, AGENT)
    builder.add_conditional_edges(AGENT, route_after_agent, {BREAKER: BREAKER, END: END})
    # circuit_breaker_node and human_approval_gate route dynamically via Command(goto=...).
    builder.add_edge(EXECUTOR, AGENT)
    builder.add_edge(ERROR, END)

    return builder.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


def initial_state(user_input: str) -> AgentState:
    """Convenience factory for a fresh thread."""
    return {
        "messages": [HumanMessage(content=user_input)],
        "iteration_count": 0,
        "executed_tool_hashes": [],
        "pending_approval": None,
        "approval_status": None,
        "rejected_tool_hashes": [],
    }


__all__ = ["build_graph", "initial_state", "MAX_ITERATIONS"]
