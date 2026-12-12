# State-Graph ReAct Agent with Memory, Cycle Bounds & Human-in-the-Loop
 
An internal **Cloud & Financial Operations agent** built as an explicit LangGraph state machine.
Safe read-only tools run on their own; sensitive actions (scaling a Kubernetes cluster, sending a
wire transfer) **pause the graph** until a human clicks Approve or Reject. The agent keeps
short-term memory per session and stops runaway loops with a hard iteration bound and a SHA-256
repeat detector.
 
**Stack:** Python 3.11 · LangGraph · LangChain OpenAI (`gpt-4o-mini`) · Pydantic · Streamlit · pytest · Docker
 
---
 
## 1. System Architecture & State Graph
 
```mermaid
stateDiagram-v2
    [*] --> agent_node: user message
    agent_node --> circuit_breaker_node: has tool_calls
    agent_node --> [*]: final answer (no tool_calls)
 
    circuit_breaker_node --> error_node: tripped
    circuit_breaker_node --> tool_executor_node: safe tools only
    circuit_breaker_node --> human_approval_gate: sensitive tool in batch
 
    state human_approval_gate {
        [*] --> PAUSED: interrupt() and checkpoint saved
        PAUSED --> [*]: Command(resume) from the UI
    }
 
    human_approval_gate --> tool_executor_node: APPROVED
    human_approval_gate --> agent_node: REJECTED (rejection ToolMessage + hash recorded)
 
    tool_executor_node --> agent_node: ToolMessages
    error_node --> [*]: graceful stop message
```
 
| Node | What it does |
|---|---|
| `agent_node` | Calls the LLM with the tools bound; increments `iteration_count` (reset on each new human message) |
| `circuit_breaker_node` | Trips if `iteration_count >= 6`, if a call repeats the previous call's SHA-256 hash, or if a human-rejected call is proposed again. Otherwise routes safe batches to the executor and sensitive batches to the gate |
| `human_approval_gate` | Calls LangGraph `interrupt()` with an approval ticket, so the graph pauses and the checkpoint is saved |
| `tool_executor_node` | Runs the tools and appends `ToolMessage`s; refuses a sensitive tool unless it was approved (defense in depth) |
| `error_node` | Closes every open tool call and ends the run with a clear reason |
 
Routing out of `agent_node` is a conditional edge; the breaker and the gate route with `Command(goto=...)`.
The graph is compiled with a **`MemorySaver` checkpointer**, keyed by `thread_id`.
 
### Project layout
 
```
stategraph-react-agent/
├── pyproject.toml / uv.lock
├── Dockerfile / docker-compose.yml / .dockerignore
├── .env.example
├── README.md
├── ai_prompt_log.md          # prompt, raw draft, audit findings with diffs
├── src/
│   ├── state.py              # AgentState TypedDict
│   ├── tools.py              # safe vs. sensitive tools (+ failing demo tool)
│   ├── circuit_breaker.py    # SHA-256 fingerprints, iteration bound, verdicts
│   ├── graph.py              # nodes, edges, build_graph(), checkpointer
│   └── app.py                # Streamlit operator console
└── tests/
    ├── helpers.py            # scripted fake chat models (no API calls)
    ├── test_graph_flow.py
    ├── test_cycle_breaker.py
    └── test_hitl_approval.py
```
 
---
 
## 2. Installation & Setup
 
Requires **Python 3.11+** and [uv](https://docs.astral.sh/uv/).
 
```bash
git clone https://github.com/HJLee82/AD331_2026AU.git
cd AD331_2026AU/WEEK07/stategraph-react-agent
uv sync                       # creates .venv from pyproject.toml / uv.lock
cp .env.example .env          # then put your real key in .env
```
 
`.env`:
```
OPENAI_API_KEY=your_openai_key_here
```
 
`.env` is listed in `.gitignore` and `.dockerignore`, so the key is never committed or baked into the image.
 
---
 
## 3. State Schema & Tool Specification
 
### `AgentState` (`src/state.py`)
 
| Field | Type | Purpose |
|---|---|---|
| `messages` | `Annotated[list[AnyMessage], add_messages]` | Conversation history; nodes return new messages, `add_messages` merges them |
| `iteration_count` | `int` | LLM turns since the last human message; the breaker stops at 6 |
| `executed_tool_hashes` | `list[str]` | SHA-256 fingerprints of executed calls (consecutive-repeat detection) |
| `rejected_tool_hashes` | `list[str]` | Fingerprints of calls a human rejected; re-proposing one trips the breaker |
| `pending_approval` | `Optional[PendingApproval]` | The tool-call batch waiting for a human decision |
| `approval_status` | `Optional[Literal["APPROVED", "REJECTED"]]` | The human's decision |
 
### Tools (`src/tools.py`)
 
All tools return fixed fake data, so demos and tests are repeatable.
 
| Tool | Class | Effect |
|---|---|---|
| `query_service_metrics(service_name)` | 🟢 Safe (read-only) | Error rate, p99 latency, RPS, replicas (auth-service = 7.2% errors) |
| `check_billing_balance(account_id)` | 🟢 Safe (read-only) | Account balance in USD |
| `scale_kubernetes_cluster(service_name, replica_count)` | 🔴 Sensitive (infrastructure mutation) | Requires human approval |
| `execute_wire_transfer(recipient_id, amount_usd)` | 🔴 Sensitive (financial action) | Requires human approval |
| `query_legacy_billing_api(endpoint)` | Demo only | Always fails; enabled by the UI toggle to demonstrate the circuit breaker |
 
Sensitive tools carry `metadata={"is_sensitive": True}`. Unknown tool names are treated as sensitive (fail closed).
 
### Circuit breaker policies
 
- **Max iterations = 6** (`iteration_count >= 6` trips the breaker)
- **SHA-256 normalized hash:** `sha256(json.dumps([name, args], sort_keys=True))`, so the same call with keys in a different order gets the same fingerprint
- **Rejected-call lock:** a call the human rejected cannot be proposed again in the same turn
 
---
 
## 4. Interruption & Resumption Protocol
 
1. The UI gives each browser session its own `thread_id` (`session-<uuid>`) and invokes the graph with `{"configurable": {"thread_id": ...}}`.
2. When the LLM proposes a sensitive tool, `circuit_breaker_node` writes the batch to `pending_approval` and routes to `human_approval_gate`.
3. The gate calls `interrupt(pending_approval)`. LangGraph stops the run and the `MemorySaver` checkpointer stores the full state for that thread. `graph.get_state(config).next` is now `("human_approval_gate",)`.
4. The UI reads `pending_approval` from the checkpoint and renders the **approval card** (action, parameters, risk level).
5. The operator clicks:
   - **Approve** → `graph.invoke(Command(resume="APPROVED"), config)`. The gate re-runs from the checkpoint, receives `"APPROVED"`, and routes to `tool_executor_node`, which runs the tools.
   - **Reject** → `graph.invoke(Command(resume={"decision": "REJECTED", "reason": ...}), config)`. The gate adds a `REJECTED_BY_HUMAN` `ToolMessage` for every call, records the sensitive calls' hashes in `rejected_tool_hashes`, and returns to `agent_node`, which explains the cancellation.
6. Nothing with side effects runs before `interrupt()` inside the gate, so re-running the node on resume is safe.
 
---
 
## 5. Execution Commands
 
**Local (uv):**
```bash
uv run streamlit run src/app.py        # UI at http://localhost:8501
uv run pytest -v                       # 8 tests, no API key needed
```
 
**Docker:**
```bash
docker compose up --build              # UI at http://localhost:8501
docker compose run --rm agent pytest -v
docker compose down
```
 
The tests use scripted fake chat models (`tests/helpers.py`), so they are free, fast, and deterministic.
 
| File | Tests |
|---|---|
| `test_graph_flow.py` | Safe tool runs agent → breaker → executor → agent → END with no interrupt · multi-turn memory on one `thread_id` (and isolation across threads) |
| `test_cycle_breaker.py` | Always-failing tool stops at exactly 6 iterations · identical consecutive calls trip the SHA-256 detector (key order normalized) |
| `test_hitl_approval.py` | Sensitive call suspends at `human_approval_gate` · Approve runs the tool and reaches END · Reject skips it and explains without re-prompting · a re-proposed rejected call trips the breaker |
 
---
 
## 6. AI Audit Log Summary
 
The first draft was generated with **Claude Code** from the assignment's sample prompt (adapted).
The full prompt, the raw draft commit, and before/after diffs are in [`ai_prompt_log.md`](ai_prompt_log.md).
 
**Passed:** no in-place state mutation (every node returns updates) · argument hashing already used `sort_keys=True` · no hardcoded `thread_id`.
 
| # | Flaw in the AI draft | Fix |
|---|---|---|
| 1 | **HITL gate bypassed by the system prompt.** The prompt said sensitive actions "require human approval", so the model asked for approval in chat and never called the tool; the graph ended with `PAUSED AT: ()` | Prompt now tells the model to call the tool and lets the graph handle approval; also "never invent IDs" (the model had made up `account_id='account-id'`) |
| 2 | **Iteration bound off by one.** `iteration_count > 6` let the model run 7 times, and the draft's own test asserted 7 | `>=`, test asserts 6 |
| 3 | **Infinite loop on rejection.** Rejected calls left no trace, so a stubborn model could re-propose the same transfer and re-trigger approval | Gate records rejected hashes; breaker trips with `REJECTED_CALL_REPROPOSED`; regression test added |
 
**Known limitation:** rejecting a mixed batch (a safe query + a sensitive action in one LLM turn) also cancels the safe query; the agent can re-query on its next turn.
 