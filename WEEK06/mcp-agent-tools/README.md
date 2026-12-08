# MCP Agent Tools

A FastMCP server exposing three tools, and a client that drives them through an autonomous
OpenAI (`gpt-4o-mini`) function-calling loop over stdio.

| Tool | What it does | Safety |
|---|---|---|
| `query_database(sql_query)` | SELECT over `data/enterprise_ops.db` (customers, products, inventory, orders) | sqlglot AST check (single SELECT/UNION only, no DML/DDL/ATTACH/PRAGMA nodes) + keyword backstop + SQLite `mode=ro` connection with `query_only` |
| `get_current_weather(city)` | Open-Meteo geocoding + current forecast via `httpx.AsyncClient` | 10 s timeout, unknown cities return an error |
| `calculate_expression(expression)` | Exact arithmetic with `+ - * / // % **`, `pi`, `e`, `sqrt`, `log`, `sin`, `round`, `min`, `max`, … | `ast.parse` + node whitelist, no `eval`/`exec`; length and exponent caps |

Tool failures never crash the server. They come back to the model as `Error: <Type>: <message>`
so it can correct its input and retry.

## Layout

```
src/server/mcp_server.py      FastMCP server + tool registration
src/server/tools/             database.py, weather.py, calculator.py (pure, testable logic)
src/client/agent_loop.py      stdio ClientSession + OpenAI tool-calling loop (max_turns=5)
scripts/seed_db.py            (re)creates data/enterprise_ops.db
tests/                        pytest suite (no network or API key needed)
```

## Setup

```bash
uv sync
cp .env.example .env               # then set OPENAI_API_KEY
uv run python scripts/seed_db.py   # only if data/enterprise_ops.db is missing
```

## Run

```bash
# One-shot question (tool-call trace goes to stderr, answer to stdout)
uv run python -m src.client.agent_loop "How many PENDING orders ship to Seattle, what's the weather there, and what is the total value of those orders with 8.5% tax?"

# Interactive REPL
uv run python -m src.client.agent_loop

# Inspect the server alone in the MCP Inspector
uv run mcp dev src/server/mcp_server.py
```

Example trace:

```
[turn 1] → query_database {"sql_query": "SELECT COUNT(*) ..., SUM(unit_price * quantity) ... WHERE status = 'PENDING' AND destination_city = 'Seattle'"}
[turn 1] ← query_database pending_count | total_value ⏎ 2 | 29300.0
[turn 1] → get_current_weather {"city": "Seattle"}
[turn 1] ← get_current_weather Seattle, Washington, United States: 9.3 °C, Overcast, precipitation 0.0 mm, wind 21.8 km/h
[turn 2] → calculate_expression {"expression": "29300 * 1.085"}
[turn 2] ← calculate_expression 31790.5
There are 2 PENDING orders shipping to Seattle ... total including 8.5% tax is $31,790.50.
```

## How the loop works

1. `session.list_tools()` → each MCP `Tool` becomes `{"type": "function", "function": {name, description, parameters: inputSchema}}`.
2. Send system prompt + user prompt + tools to the model.
3. If the reply has `tool_calls`, run each through `session.call_tool()` and append a `role="tool"` message with the matching `tool_call_id`, then go back to step 2.
4. Stop on a plain-text reply, or after 5 turns.

Environment overrides: `OPENAI_MODEL` (default `gpt-4o-mini`), `ENTERPRISE_DB_PATH`.

## Tests

```bash
uv run pytest -q
```
