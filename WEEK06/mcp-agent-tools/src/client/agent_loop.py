"""MCP client running an autonomous OpenAI function-calling loop over stdio.

Run: uv run python -m src.client.agent_loop "How many orders are pending?"
     uv run python -m src.client.agent_loop          # interactive REPL
"""
import time
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.types import CallToolResult, TextContent, Tool
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_TURNS = 5
TRACE_LIMIT = 300

SYSTEM_PROMPT = """\
You are an enterprise operations assistant with access to tools:
- query_database: read-only SQL over customers, products, inventory and orders.
- get_current_weather: live weather for a city.
- calculate_expression: exact arithmetic. Always use it for math instead of mental calculation.

Call tools as needed (you may call several in parallel), then answer concisely using the tool results.
If a tool returns an error, read it, fix your input, and retry. Never invent data the tools did not return."""


def mcp_tools_to_openai(tools: list[Tool]) -> list[dict[str, Any]]:
    """Convert MCP tool definitions into OpenAI Chat Completions tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


def result_to_text(result: CallToolResult) -> str:
    """Flatten an MCP tool result into a string for the ``tool`` message."""
    text = "\n".join(c.text for c in result.content if isinstance(c, TextContent)) or "(no text output)"
    if result.isError and not text.startswith("Error"):
        text = f"Error: {text}"
    return text


async def execute_tool_call(session: ClientSession, name: str, raw_arguments: str) -> str:
    """Run one tool call through the MCP session, returning errors as text instead of raising."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return f"Error: arguments were not valid JSON ({exc.msg}). Retry with a JSON object."
    try:
        return result_to_text(await session.call_tool(name, arguments))
    except Exception as exc:
        return f"Error: tool '{name}' failed: {type(exc).__name__}: {exc}"


def _trace(label: str, text: str) -> None:
    """Print a truncated trace line to stderr so the final answer stays clean on stdout."""
    flat = text.replace("\n", " ⏎ ")
    print(f"  {label} {flat[:TRACE_LIMIT]}{'…' if len(flat) > TRACE_LIMIT else ''}", file=sys.stderr)

def server_params() -> StdioServerParameters:
    """Zero trust: the server gets a minimal env and never sees OPENAI_API_KEY."""
    server_env = get_default_environment()
    if "ENTERPRISE_DB_PATH" in os.environ:
        server_env["ENTERPRISE_DB_PATH"] = os.environ["ENTERPRISE_DB_PATH"]
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.server.mcp_server"],
        cwd=PROJECT_ROOT,
        env=server_env,
    )

async def run_agent(
    session: ClientSession,
    client: AsyncOpenAI,
    user_prompt: str,
    tools: list[dict[str, Any]],
    max_turns: int = MAX_TURNS,
    model: str = MODEL,
    trace: list[dict[str, Any]] | None = None,
) -> str:
    """Drive the model/tool loop until the model answers in text or ``max_turns`` is hit.

    Each turn sends the conversation plus tool schemas to the model. If it requests
    tool calls, each is executed via ``session.call_tool`` and its output is appended
    as a ``role="tool"`` message with the matching ``tool_call_id``.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(1, max_turns + 1):
        response = await client.chat.completions.create(model=model, messages=messages, tools=tools)
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or ""

        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            _trace(f"[turn {turn}] → {call.function.name}", call.function.arguments)
            started = time.perf_counter()
            output = await execute_tool_call(session, call.function.name, call.function.arguments)
            latency_ms = (time.perf_counter() - started) * 1000
            _trace(f"[turn {turn}] ← {call.function.name}", output)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            if trace is not None:
                trace.append({
                    "turn": turn,
                    "tool": call.function.name,
                    "arguments": call.function.arguments,
                    "result": output,
                    "latency_ms": round(latency_ms, 1),
                    "is_error": output.startswith("Error"),
                })

    return f"Stopped after {max_turns} turns without a final answer. Try a more specific question."


async def main() -> None:
    """Start the MCP server subprocess, list its tools, and answer prompts."""
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (add it to .env)")

    # Audit fix #3: zero trust. The server gets a minimal env and never sees OPENAI_API_KEY.
    server = server_params()
    
    client = AsyncOpenAI()

    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await session.list_tools()
        tools = mcp_tools_to_openai(listed.tools)
        print(f"Connected. Tools: {', '.join(t.name for t in listed.tools)}", file=sys.stderr)

        if len(sys.argv) > 1:
            print(await run_agent(session, client, " ".join(sys.argv[1:]), tools))
            return

        while True:
            try:
                prompt = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if prompt.lower() in {"", "exit", "quit"}:
                break
            print(f"\nAgent> {await run_agent(session, client, prompt, tools)}")


if __name__ == "__main__":
    asyncio.run(main())
