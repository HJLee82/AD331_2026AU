# MCP Agent Tools

An MCP server with three sandboxed tools (read-only SQL, live weather, safe math) and a client that runs an autonomous function-calling loop with `gpt-4o-mini`, plus a Streamlit UI with an MCP inspector and a security workbench.

## Architecture

```mermaid
sequenceDiagram
    actor U as User
    participant H as Streamlit Host + MCP Client
    participant L as OpenAI gpt-4o-mini
    participant S as MCP Server (stdio)
    participant D as SQLite (mode=ro)
    participant W as Open-Meteo API

    H->>S: initialize + tools/list (JSON-RPC 2.0)
    S-->>H: 3 tool schemas
    U->>H: prompt
    H->>L: messages + tool schemas
    loop until text answer or max_turns = 5
        L-->>H: tool_calls (finish_reason = "tool_calls")
        H->>S: tools/call for each tool_call
        alt query_database
            S->>D: validated single SELECT (2 s deadline)
        else get_current_weather
            S->>W: geocode + forecast (httpx async)
        else calculate_expression
            S->>S: AST whitelist evaluation
        end
        S-->>H: result or "Error: ..."
        H->>L: role="tool" + matching tool_call_id
    end
    L-->>H: final text answer
    H-->>U: answer + tool-call timeline
```

## Setup

```bash
uv sync
cp .env.example .env              # add your OPENAI_API_KEY
uv run python scripts/seed_db.py  # creates data/enterprise_ops.db (4 tables, 30 rows)
```

## Run

| What | Command |
|---|---|
| Streamlit UI | `uv run streamlit run app.py` |
| CLI agent | `uv run python -m src.client.agent_loop "your question"` |
| MCP Inspector | `uv run mcp dev src/server/mcp_server.py` |
| Tests | `uv run python -m pytest -v` |
| Docker | `docker build -t mcp-agent-tools . && docker run --rm -p 8510:8501 --env-file .env mcp-agent-tools` |

**Demo prompt:** "How many units of SKU-90210 are in our Seattle warehouse? What's the current weather in Seattle? And what is a 3.5% insurance premium on order #4492's total value (quantity × unit price)?"

## Tools and security boundaries

| Tool | What it does | Security boundary |
|---|---|---|
| `query_database(sql_query)` | Runs one SELECT on `enterprise_ops.db` | `mode=ro` URI + `PRAGMA query_only`; single statement; must be SELECT; keyword checks outside string literals; 100-row cap; **2-second deadline** via `set_progress_handler` |
| `get_current_weather(city)` | Open-Meteo geocoding + current forecast | Async `httpx` with timeout; HTTP errors returned as text; no API key needed |
| `calculate_expression(expression)` | Arithmetic and a few `math` functions | `ast` whitelist, no `eval`/`exec`; exponent cap 1000; **result-size cap 4096 bits**; floats rounded to 10 places |
| Client → server | Starts the server as a child process over stdio | **Minimal environment**: the server never receives `OPENAI_API_KEY` |

## Adversarial vectors

| Attack | Example | Defense | Test |
|---|---|---|---|
| Destructive SQL | `DROP TABLE inventory` | Keyword + SELECT-only validation, `mode=ro` | `test_sql_writes_rejected` |
| Stacked query | `SELECT 1; DROP TABLE inventory` | Single-statement check | `test_sql_writes_rejected` |
| Runaway read (DoS) | Infinite recursive CTE | 2 s progress-handler deadline | `test_audit2_runaway_query_times_out` |
| Code execution | `__import__('os').system('ls')` | AST whitelist (no calls outside the allowed functions) | `test_import_payload_rejected` |
| CPU/memory bomb | `((10**1000)**1000)**1000` | Result size estimated before `**` | `test_audit1_nested_power_rejected_fast` |
| Secret exposure | Compromised server reads env | Minimal env for the server process | `test_audit3_server_never_gets_openai_key` |

## Required tests

| # | Test | File |
|---|---|---|
| 1 | SQL read | `tests/test_tools.py` |
| 2 | Weather with mocked Open-Meteo | `tests/test_tools.py` |
| 3 | `2 + 3 * (4 - 1) ** 2 = 29` | `tests/test_tools.py` |
| 4 | Discovery finds 3 tools (real stdio server) | `tests/test_client.py` |
| 5 | Chained SQL → math loop ends within 3 turns (fake OpenAI) | `tests/test_client.py` |
| 6 | DROP / UPDATE / INSERT / stacked rejected | `tests/test_security.py` |
| 7 | `__import__` payload rejected | `tests/test_security.py` |

Plus 3 audit regression tests and 58 tests from the original draft: **71 passing**.

## AI audit summary

The raw AI draft blocked every obvious attack, so I probed it with denial-of-service inputs and code checks. Full log, probe output and diffs are in [`ai_prompt_log.md`](ai_prompt_log.md).

| # | Flaw in the AI draft | Fix |
|---|---|---|
| 1 | Exponent cap bypassed by nesting: `((10**1000)**1000)**1000` hung the server | Result-size check before `**` |
| 2 | No query deadline: a recursive CTE (valid read-only SELECT) never returned | 2 s `set_progress_handler` deadline |
| 3 | `env={**os.environ}` passed `OPENAI_API_KEY` to the server process | `get_default_environment()` only |
| 5 | `777.0000000000001` from float math | Round float results |

**Lesson:** read-only is not the same as safe. `mode=ro` stops writes, but not a read that never ends.

## Design decisions

- **Transport:** stdio (local child process). The remote transport would be Streamable HTTP.
- **MCP SDK pinned to 1.x** (`mcp>=1.28,<2`): SDK 2.x renamed `FastMCP` and changed the client session API.
- **Model:** `gpt-4o-mini` through the OpenAI Chat Completions tools API.
- **UI sessions:** each Streamlit action opens a short-lived stdio session, which is simpler than keeping an async session alive across Streamlit reruns.