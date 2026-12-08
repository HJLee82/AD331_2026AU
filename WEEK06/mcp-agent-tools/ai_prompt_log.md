# AI Prompt & Audit Log


## 1. Prompt used
- **Tool:** Claude Code
- **Model:** (check with /model)
- **Date:** 2026-12-07

(paste the prompt here)

## 2. Raw AI output (unedited)
<details>
<summary>Click to expand</summary>

(paste raw_draft.md here)

</details>

## 3. Audit findings
| # | Area | Flaw in the AI draft | Why it matters | Fix |
|---|---|---|---|---|
| 1 | Math tool | Exponent cap checks each exponent, not the result size. `((10**1000)**1000)**1000` passes and hangs the server (probe: >5 s). | One request freezes the stdio server for every user (DoS). | Estimate result size before `**` (`base.bit_length() * exponent`) and reject above a limit. |
| 2 | SQL tool | No query time limit. A recursive CTE is a valid read-only SELECT, passes the keyword filter, and never returns. | `mode=ro` blocks writes, not runaway reads (DoS). | `conn.set_progress_handler()` deadline that aborts the query after ~2 s. |
| 3 | Client | `env={**os.environ}` passes the full environment, including `OPENAI_API_KEY`, to the MCP server process. | Breaks zero trust: the server never needs the key, so a compromised tool or a logged env leaks it. | Use `get_default_environment()` and pass only the DB path variable. |
| 4 | Server | `format_error` returns raw `{type}: {exc}` to the model and UI. | Can expose internal paths, schema details or URLs. | Return generic messages; log details to stderr only. |

**What the AI got right:** `mode=ro` URI, AST whitelist with no `eval`, stderr-only logging, `json.loads` errors returned to the model, `max_turns` loop with matching `tool_call_id`.