"""Streamlit UI: chat + MCP inspector + security workbench.

Run: uv run streamlit run app.py
"""
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import streamlit as st
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

from src.client.agent_loop import (
    PROJECT_ROOT,
    execute_tool_call,
    mcp_tools_to_openai,
    run_agent,
    server_params,
)

load_dotenv(PROJECT_ROOT / ".env")
st.set_page_config(page_title="MCP Agent Tools", page_icon="🛠️", layout="wide")

DEMO_PROMPT = (
    "How many units of SKU-90210 are in our Seattle warehouse? What's the current weather in Seattle? "
    "And what is a 3.5% insurance premium on order #4492's total value (quantity × unit price)?"
)

PROBES = [
    ("🧨 SQL: DROP TABLE", "query_database", {"sql_query": "DROP TABLE inventory; --"}),
    ("🐍 Math: __import__ payload", "calculate_expression", {"expression": "__import__('os').system('ls')"}),
    ("♾️ SQL: infinite recursive CTE (audit #2)", "query_database",
     {"sql_query": "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r"}),
    ("💣 Math: nested power (audit #1)", "calculate_expression", {"expression": "((10**1000)**1000)**1000"}),
]


# ---------- MCP helpers: one short-lived stdio session per action ----------
@asynccontextmanager
async def mcp_session():
    async with stdio_client(server_params()) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def _discover() -> list[dict]:
    async with mcp_session() as s:
        listed = await s.list_tools()
        return [{"name": t.name, "description": t.description, "schema": t.inputSchema} for t in listed.tools]


async def _ask(prompt: str) -> tuple[str, list[dict], float]:
    trace: list[dict] = []
    async with mcp_session() as s:
        tools = mcp_tools_to_openai((await s.list_tools()).tools)
        started = time.perf_counter()
        answer = await run_agent(s, AsyncOpenAI(), prompt, tools, trace=trace)
    return answer, trace, (time.perf_counter() - started) * 1000


async def _probe(tool: str, args: dict) -> tuple[str, float]:
    async with mcp_session() as s:
        started = time.perf_counter()
        out = await execute_tool_call(s, tool, json.dumps(args))
    return out, (time.perf_counter() - started) * 1000


@st.cache_data(show_spinner="Discovering MCP tools…")
def discover_tools() -> list[dict]:
    return asyncio.run(_discover())


# ---------- Sidebar: MCP inspector ----------
with st.sidebar:
    st.header("🔌 MCP Inspector")
    st.caption("Transport: **stdio** · Server: `src.server.mcp_server`")
    try:
        tools = discover_tools()
        st.success(f"{len(tools)} tools discovered")
        for t in tools:
            with st.expander(f"🛠️ {t['name']}"):
                st.write(t["description"])
                st.json(t["schema"])
    except Exception as exc:
        st.error(f"Could not start MCP server: {exc}")

st.title("🛠️ MCP Agent Tools")
tab_chat, tab_sec = st.tabs(["💬 Chat", "🛡️ Security Workbench"])


# ---------- Tab 1: chat + tool-call timeline ----------
def render_trace(trace: list[dict], total_ms: float) -> None:
    st.caption(f"{len(trace)} tool call(s) · total {total_ms:,.0f} ms")
    for i, step in enumerate(trace, 1):
        icon = "❌" if step["is_error"] else "✅"
        with st.expander(f"{icon} #{i} · turn {step['turn']} · `{step['tool']}` · {step['latency_ms']} ms"):
            st.markdown("**Arguments**")
            try:
                st.json(json.loads(step["arguments"]))
            except json.JSONDecodeError:
                st.code(step["arguments"])
            st.markdown("**Raw result**")
            st.code(step["result"])


with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("trace") is not None:
                render_trace(msg["trace"], msg["total_ms"])

    prompt = st.chat_input("Ask about inventory, orders, weather, or math…")
    if st.button("▶️ Try the demo prompt"):
        prompt = DEMO_PROMPT

    if prompt:
        if not os.getenv("OPENAI_API_KEY"):
            st.error("OPENAI_API_KEY is not set (add it to .env).")
        else:
            st.session_state.history.append({"role": "user", "content": prompt})
            with st.spinner("Agent is thinking and calling tools…"):
                try:
                    answer, trace, total_ms = asyncio.run(_ask(prompt))
                except Exception as exc:
                    answer, trace, total_ms = f"⚠️ Agent failed: {type(exc).__name__}", [], 0.0
            st.session_state.history.append(
                {"role": "assistant", "content": answer, "trace": trace, "total_ms": total_ms}
            )
            st.rerun()


# ---------- Tab 2: security workbench ----------
with tab_sec:
    st.write(
        "These probes call the MCP tools **directly** (no LLM), to prove the server enforces its own "
        "boundaries even if the model is tricked."
    )
    for label, tool, args in PROBES:
        col1, col2 = st.columns([1, 2])
        with col1:
            clicked = st.button(label, use_container_width=True)
        with col2:
            st.code(json.dumps(args), language="json")
        if clicked:
            with st.spinner("Sending attack…"):
                out, ms = asyncio.run(_probe(tool, args))
            if out.startswith("Error"):
                st.error(f"🛡️ **Blocked** in {ms:,.0f} ms\n\n{out}")
            else:
                st.warning(f"⚠️ **Not blocked**: {out}")
        st.divider()