"""Streamlit operator console for the state-graph ReAct agent.

Run:  uv run streamlit run src/app.py
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

# Make `from src...` imports work when Streamlit runs this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.circuit_breaker import MAX_ITERATIONS
from src.graph import APPROVAL, build_graph
from src.tools import ALL_TOOLS, FAILING_DEMO_TOOL

load_dotenv()
st.set_page_config(page_title="State-Graph Ops Agent", page_icon="🛡️", layout="wide")

NODE_LABELS = {
    "agent_node": "AGENT",
    "circuit_breaker_node": "CIRCUIT_BREAKER",
    "human_approval_gate": "HUMAN_GATE",
    "tool_executor_node": "TOOL_EXECUTOR",
    "error_node": "ERROR",
}

RISK = {
    "execute_wire_transfer": ("HIGH", "Financial Transaction"),
    "scale_kubernetes_cluster": ("HIGH", "Infrastructure Mutation"),
}

PARAM_LABELS = {
    "recipient_id": "Recipient",
    "amount_usd": "Amount",
    "service_name": "Service",
    "replica_count": "Replicas",
}


# ----------------------------------------------------------------------------- graph setup
@st.cache_resource
def get_checkpointer() -> MemorySaver:
    """One MemorySaver for the whole app, so threads survive Streamlit reruns."""
    return MemorySaver()


@st.cache_resource
def get_graph(model: str, failing_tool: bool):
    from langchain_openai import ChatOpenAI

    tools = [*ALL_TOOLS, FAILING_DEMO_TOOL] if failing_tool else ALL_TOOLS
    return build_graph(ChatOpenAI(model=model, temperature=0), get_checkpointer(), tools=tools)


def new_thread_id() -> str:
    return f"session-{uuid.uuid4().hex[:8]}"


# ----------------------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("thread_id", new_thread_id())   # unique per browser session, never a global constant
ss.setdefault("trail", [])                     # node path of the latest run


def config() -> dict[str, Any]:
    return {"configurable": {"thread_id": ss.thread_id}}


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Session")
    ss.thread_id = st.text_input("thread_id", ss.thread_id, help="Same thread_id = same memory.")
    if st.button("➕ New session", use_container_width=True):
        ss.thread_id = new_thread_id()
        ss.trail = []
        st.rerun()

    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"])
    failing_tool = st.toggle(
        "🧨 Inject failing tool",
        help="Adds query_legacy_billing_api, which always fails, to prove the circuit breaker.",
    )
    if failing_tool:
        st.caption("Try: *Fetch /invoices from the legacy billing API. If it fails, retry until it works.*")

    st.divider()
    st.caption("Sensitive tools (need approval): `scale_kubernetes_cluster`, `execute_wire_transfer`")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to `.env` and restart.")
    st.stop()

graph = get_graph(model, failing_tool)


# ----------------------------------------------------------------------------- run helpers
def run(graph_input: Any) -> None:
    """Stream the graph and record which nodes ran, for the node trail."""
    ss.trail = []
    with st.spinner("Agent running…"):
        try:
            for step in graph.stream(graph_input, config(), stream_mode="updates"):
                ss.trail.extend(step.keys())
        except Exception as exc:  # show provider/runtime errors instead of crashing the UI
            st.error(f"{type(exc).__name__}: {exc}")
    st.rerun()


def message_to_dict(m: BaseMessage) -> dict[str, Any]:
    d: dict[str, Any] = {"type": type(m).__name__, "content": m.content}
    if isinstance(m, AIMessage) and m.tool_calls:
        d["tool_calls"] = [{"name": c["name"], "args": c["args"], "id": c["id"]} for c in m.tool_calls]
    if isinstance(m, ToolMessage):
        d["tool_call_id"] = m.tool_call_id
        d["status"] = m.status
    return d


def fmt_param(key: str, value: Any) -> str:
    if key == "amount_usd":
        return f"${float(value):,.2f}"
    return str(value)


# ----------------------------------------------------------------------------- read state
snapshot = graph.get_state(config())
values = snapshot.values or {}
messages: list[BaseMessage] = values.get("messages", [])
paused = snapshot.next == (APPROVAL,)
iterations = values.get("iteration_count", 0)

# ----------------------------------------------------------------------------- header
st.title("🛡️ Cloud & Finance Ops Agent")
st.caption("LangGraph state machine · short-term memory · cycle bounds · human-in-the-loop approval")

c1, c2, c3 = st.columns([3, 1, 1])
with c1:
    trail = [f"[{NODE_LABELS.get(n, n.upper())}]" for n in ss.trail if n != "__interrupt__"]
    if paused:
        trail.append("[PAUSED: HUMAN_GATE]")
    st.markdown("**Active node trail**")
    st.code(" → ".join(trail) if trail else "(idle)", language=None)
with c2:
    st.metric("Iterations", f"{iterations} / {MAX_ITERATIONS}")
with c3:
    status = "⏸️ Awaiting approval" if paused else ("✅ Idle" if not snapshot.next else "▶️ Running")
    st.metric("Status", status)
st.progress(min(iterations / MAX_ITERATIONS, 1.0))

# ----------------------------------------------------------------------------- chat history
for m in messages:
    if isinstance(m, HumanMessage):
        st.chat_message("user").write(m.content)
    elif isinstance(m, AIMessage):
        with st.chat_message("assistant"):
            if m.content:
                st.write(m.content)
            for c in m.tool_calls:
                st.caption(f"🔧 requested `{c['name']}` {json.dumps(c['args'])}")
    elif isinstance(m, ToolMessage):
        icon = "❌" if m.status == "error" else "✅"
        with st.chat_message("tool", avatar="🛠️"):
            with st.expander(f"{icon} {m.name} result"):
                st.code(m.content, language="json")

# ----------------------------------------------------------------------------- approval card
if paused:
    pending = values.get("pending_approval") or {}
    with st.container(border=True):
        st.subheader("🚨 Approval required")
        for c in pending.get("tool_calls", []):
            level, category = RISK.get(c["name"], ("LOW", "Read-only query"))
            st.markdown(f"**Requested action:** `{c['name']}`")
            params = ", ".join(f"{PARAM_LABELS.get(k, k)}: {fmt_param(k, v)}" for k, v in c["args"].items())
            st.markdown(f"**Parameters:** {params}")
            badge = "🔴" if level == "HIGH" else "🟢"
            st.markdown(f"**Risk classification:** {badge} {level} ({category})")
            st.divider()
        b1, b2 = st.columns(2)
        if b1.button("✅ Approve Action", type="primary", use_container_width=True):
            run(Command(resume="APPROVED"))
        if b2.button("⛔ Reject Action", use_container_width=True):
            run(Command(resume={"decision": "REJECTED", "reason": "Rejected by operator in the web UI."}))

# ----------------------------------------------------------------------------- input
prompt = st.chat_input("Approve or reject the pending action first…" if paused else "Ask the ops agent…",
                       disabled=paused)
if prompt:
    run({"messages": [HumanMessage(content=prompt)]})

# ----------------------------------------------------------------------------- state inspector
with st.expander("🔍 Live state (from the checkpointer)"):
    st.json({
        "thread_id": ss.thread_id,
        "next": list(snapshot.next),
        "iteration_count": iterations,
        "executed_tool_hashes": values.get("executed_tool_hashes", []),
        "rejected_tool_hashes": values.get("rejected_tool_hashes", []),
        "approval_status": values.get("approval_status"),
        "pending_approval": values.get("pending_approval"),
        "messages": [message_to_dict(m) for m in messages],
    })
