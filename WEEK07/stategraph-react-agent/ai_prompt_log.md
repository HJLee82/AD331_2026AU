# AI Prompt Log & Audit: State-Graph ReAct Agent
 
**Student:** Hyejin
**AI assistant used:** Claude Code
**Model under test (runtime):** OpenAI `gpt-4o-mini` via `langchain-openai`
**Graph engine:** LangGraph (`StateGraph` + `MemorySaver` checkpointer)
 
---
 
## 1. Initial Prompt
 
Adapted from the assignment's sample prompt. Changes from the original:
- Node names were unified to the prompt's set (`agent_node`, `circuit_breaker_node`, `human_approval_gate`, `tool_executor_node`, `error_node`), because the assignment's Objective section used different names.
- Rejection routes back to `agent_node` with a rejection ToolMessage (the assignment's Context section said `abort_recovery`; the prompt and Test 7 say `agent_node`).
- Deterministic fake tool data was requested so demos and tests are repeatable.
- `build_graph(llm, checkpointer)` was requested so tests can inject a fake LLM.
 
```text
You are a Principal AI Agent Architect specializing in deterministic state machines and LangGraph.
 
Build a production-grade, state-graph-governed ReAct agent in Python 3.11+ with memory
persistence, cycle breaking, and human-in-the-loop (HITL) approval gates.
Write the code into the existing files: src/state.py, src/tools.py, src/circuit_breaker.py, src/graph.py.
 
Agent State (src/state.py):
- AgentState(TypedDict) with:
  - messages: Annotated[list[AnyMessage], add_messages]
  - iteration_count: int
  - executed_tool_hashes: list[str]   (SHA-256 of recent tool invocations)
  - pending_approval: Optional[dict]
  - approval_status: Optional[Literal["APPROVED", "REJECTED"]]
 
Tools (src/tools.py) — return deterministic fake data:
- Safe: query_service_metrics(service_name: str) -> auth-service error rate 7.2%;
        check_billing_balance(account_id: str)
- Sensitive: scale_kubernetes_cluster(service_name: str, replica_count: int),
             execute_wire_transfer(recipient_id: str, amount_usd: float)
  Tag sensitive tools with metadata is_sensitive=True.
 
Graph (src/graph.py):
- Nodes: agent_node (calls LLM with tool bindings, increments iteration_count),
  circuit_breaker_node (iteration_count <= 6 and SHA-256 hash of (tool_name, args) not repeated
  consecutively; if tripped -> error_node), human_approval_gate (LangGraph dynamic interrupt()
  for sensitive tools), tool_executor_node (runs approved tools, appends ToolMessages),
  error_node (graceful termination message).
- Edges: agent_node -> circuit_breaker_node if tool_calls else END;
  circuit_breaker_node -> human_approval_gate if sensitive else tool_executor_node;
  human_approval_gate -> tool_executor_node if APPROVED, else agent_node with a rejection ToolMessage;
  tool_executor_node -> agent_node.
- Expose build_graph(llm, checkpointer) so the LLM can be swapped for a fake model in tests.
- Compile with MemorySaver() and support thread_id configs.
 
Provide clean, modular, strongly typed code.
```
 
---
 
## 2. Raw AI Output
 
The unedited AI draft is preserved in git commit **"Raw AI draft (full code; first commit captured empty files)"** (`<new-hash>`)
(`git show <new-hash> -- src/`).
 
> Note: the first "Raw AI draft" commit (`41c3d4e`) was made before the AI finished writing files,
> so it captured empty source files. The full unedited draft was re-committed as `<new-hash>`;
> the only edit since generation (SYSTEM_PROMPT) was reverted for that commit, and the test file
> was placed back in `src/`, where the AI originally wrote it.
 
Files generated:
 
| File | Contents |
|---|---|
| `src/state.py` | `AgentState` TypedDict, `PendingApproval` payload, `ApprovalStatus` literal |
| `src/tools.py` | 2 safe + 2 sensitive `@tool` functions with fixed fake data; `is_sensitive()` reads `metadata["is_sensitive"]`; unknown tools fail closed |
| `src/circuit_breaker.py` | `hash_tool_call()` (SHA-256 of sorted JSON), `evaluate()` (iteration limit + consecutive-repeat check), bounded hash window |
| `src/graph.py` | 5 nodes, `Command(goto=...)` routing from breaker and gate, `interrupt()` in `human_approval_gate`, `build_graph(llm, checkpointer)` |
| `src/test_graph.py` | 6 tests using a scripted fake chat model. **Written to `src/` instead of `tests/`** (moved to `tests/` in Fix 1) |
 
---
 
## 3. Audit Checklist (required checks from the assignment)
 
| Check | Result | Notes |
|---|---|---|
| State mutation vs. pure returns | ✅ Pass | Every node returns a dict or `Command`; no `state[...].append()` anywhere. |
| Infinite loop on human rejection | ⚠️ Partial | Rejection ToolMessages are injected and the prompt says not to retry, but rejected calls are not recorded by the breaker (see upcoming finding). |
| Payload hashing normalization | ✅ Pass | `json.dumps([name, dict(args)], sort_keys=True, separators=(",", ":"))` before SHA-256 (`circuit_breaker.py:32`). |
| Thread ID & session isolation | ✅ Pass (so far) | No hardcoded `thread_id` in the graph code. To re-check when building `app.py`. |
 
---
 
## 4. Findings
 
### Finding 1: HITL approval gate bypassed by the system prompt
 
**Severity:** High. Sensitive actions were never routed to the human approval gate.
 
**Where:** `src/graph.py`, `SYSTEM_PROMPT` (lines 51–55)
 
**Before (AI draft):**
```python
SYSTEM_PROMPT: Final = (
    "You are an SRE and finance operations agent. Use tools to gather facts before acting. "
    "Sensitive actions (scaling clusters, wire transfers) require human approval; if an action "
    "is rejected, do not retry it — explain the situation and propose alternatives."
)
```
 
**Evidence (smoke test, thread `smoke-3`, gpt-4o-mini):**
Prompt: *"Check the error rate on auth-service. If over 5%, scale it to 10 replicas and transfer $1500 to V-8812."*
```text
The health metrics for the **auth-service** indicate that the error rate is currently at **7.2%**,
which is above the 5% threshold. Therefore, I will need human approval to scale the deployment to
**10 replicas**.
 
Additionally, I encountered an issue when trying to check the billing balance. The account ID
appears to be not found. I will also need human approval to perform any wire transfer, including
the $1500 to recipient **V-8812**.
 
### Next Steps:
1. **Scaling the auth-service to 10 replicas** - Requires human approval.
2. **Wire transfer of $1500 to V-8812** - Requires human approval and I need to confirm the billing account.
 
Please advise on how to proceed with the scaling and the wire transfer.
PAUSED AT: ()
```
Message history (thread `smoke-2`) showed the model also called
`check_billing_balance({'account_id': 'account-id'})`, a made-up placeholder ID the user never gave.
 
**Why it's a bug:**
- The approval gate only runs when the model makes a **tool call**. Because the prompt said sensitive actions "require human approval", the model asked for permission **in chat** and never called `scale_kubernetes_cluster` or `execute_wire_transfer`.
- So the graph ended with `PAUSED AT: ()`: no interrupt, no approval card. The HITL control depended on the model's wording instead of the graph.
- Second issue: the model invented an `account_id` instead of asking for it.
 
**After (fix):**
```python
SYSTEM_PROMPT: Final = (
    "You are an SRE and finance operations agent. Use tools to gather facts before acting. "
    "When the user requests a scaling or wire-transfer action, call the tool directly. "
    "Do NOT ask the user for permission in chat: the system automatically pauses and gets "
    "human approval before any sensitive tool runs. "
    "Never invent IDs or arguments; if a required value is missing, ask the user. "
    "If a tool result says REJECTED_BY_HUMAN, do not call that tool again; explain and offer alternatives."
)
```
 
**Result after fix (thread `smoke-4`):**
```text
['agent_node'] → ['circuit_breaker_node'] → ['tool_executor_node'] → ['agent_node'] → ['circuit_breaker_node'] → ['__interrupt__']
PAUSED AT: ('human_approval_gate',)
PENDING: ['scale_kubernetes_cluster', 'execute_wire_transfer']
```
 
**Commit:** "Fix 1: HITL bypass via system prompt; move tests into tests/"
(`git diff HEAD~1 -- src/graph.py` at that commit shows only the SYSTEM_PROMPT lines changing.)
 
---
 
### Finding 2: Iteration limit allows 7 LLM calls instead of 6
 
**Severity:** Medium. Violates the spec ("termination within 6 iterations"; Test 3 expects `iteration_count == 6`).
 
**Where:** `src/circuit_breaker.py` (`evaluate()`, line 55) and the draft's own test
 
**Before (AI draft):**
```python
if iteration_count > max_iterations:          # MAX_ITERATIONS = 6 → trips only at 7
    return BreakerVerdict(
        True,
        TripReason.ITERATION_LIMIT,
        f"iteration_count={iteration_count} exceeds limit of {max_iterations}",
    )
```
```python
# test_iteration_limit_trips_breaker
assert out["iteration_count"] == 7            # the draft's test encoded the bug
```
Evidence: `pytest tests/test_graph.py -v -k iteration` **passed** with `iteration_count == 7`.
 
**Why it's a bug:**
- `agent_node` increments `iteration_count` on every LLM call. With `>`, the breaker only fires once the count reaches 7, so the model runs one extra time beyond the required bound of 6.
- The AI also wrote a test asserting the wrong value, so the test suite "proved" the bug was correct. Passing tests are not proof of correct behavior; the expected values must be checked against the spec.
 
**After (fix):**
```python
if iteration_count >= max_iterations:         # trips at 6
    return BreakerVerdict(
        True,
        TripReason.ITERATION_LIMIT,
        f"iteration_count={iteration_count} reached limit of {max_iterations}",
    )
```
```python
assert out["iteration_count"] == 6
```
 
**Result after fix:**
```text
tests/test_graph.py::test_safe_tool_flow PASSED
tests/test_graph.py::test_sensitive_tool_approved PASSED
tests/test_graph.py::test_sensitive_tool_rejected PASSED
tests/test_graph.py::test_repeated_call_trips_breaker PASSED
tests/test_graph.py::test_iteration_limit_trips_breaker PASSED
tests/test_graph.py::test_thread_isolation_and_turn_reset PASSED
6 passed in 0.30s
```
 
**Commit:** "Fix 2: iteration limit trips at 6, not 7" (`9e001c5`)
 
---
 
### Finding 3: A rejected sensitive action can be re-proposed, re-triggering approval
 
**Severity:** High. The assignment's "Infinite Loop on Human Rejection" audit item. Only the system prompt prevented an endless approve/reject cycle.
 
**Where:** `src/graph.py` (`human_approval_gate`, `circuit_breaker_node`), `src/circuit_breaker.py` (`evaluate()`), `src/state.py`
 
**Before (AI draft):** on rejection, the gate injected `REJECTED_BY_HUMAN` ToolMessages but recorded nothing the breaker could check. Hashes were only appended in `tool_executor_node`, which a rejected call never reaches.
```python
return Command(
    goto=AGENT,
    update={"messages": rejections, "approval_status": "REJECTED", "pending_approval": None},
)
```
 
**Evidence:** a scripted "stubborn" model proposes the same `execute_wire_transfer(R-9, $500)` again right after the human rejects it:
```python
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
    assert graph.get_state(cfg("t7")).next != ("human_approval_gate",)
```
```text
FAILED tests/test_graph.py::test_rejected_call_is_not_reproposed
E   assert ('human_approval_gate',) != ('human_approval_gate',)
    state: 'executed_tool_hashes': [], 'pending_approval': {... 'call_1' execute_wire_transfer R-9 500.0 ...}
```
The same transfer was waiting for human approval a **second** time, and nothing in the state remembered the rejection.
 
**Why it's a bug:**
- The rejection was only communicated to the LLM in natural language. If the model ignores it, the operator is asked to approve the same transfer again and again, up to the iteration limit. The assignment specifically warns about this "endless approval cycle".
- Safety must not depend on the model obeying the prompt; the graph should enforce it.
 
**After (fix):** remember the hash of every rejected sensitive call and trip the circuit breaker if the model proposes one again.
```python
# state.py
rejected_tool_hashes: list[str]
 
# circuit_breaker.py: new trip reason, checked right after the iteration limit
REJECTED_CALL_REPROPOSED = "REJECTED_CALL_REPROPOSED"
...
rejected = set(rejected_tool_hashes)
for call, digest in zip(tool_calls, hash_tool_calls(tool_calls), strict=True):
    if digest in rejected:
        return BreakerVerdict(True, TripReason.REJECTED_CALL_REPROPOSED,
                              f"'{call['name']}' was already rejected by the human reviewer")
 
# graph.py: human_approval_gate (rejection path) records the rejected sensitive calls
rejected_hashes = hash_tool_calls([tc for tc in tool_calls if is_sensitive(tc["name"])])
... "rejected_tool_hashes": append_hashes(state.get("rejected_tool_hashes", []), rejected_hashes)
 
# graph.py: circuit_breaker_node and error_node pass them to evaluate()
verdict = evaluate(..., rejected_tool_hashes=state.get("rejected_tool_hashes", []))
 
# graph.py: agent_node clears the list on a new human message, so the user can ask again on purpose
update["rejected_tool_hashes"] = []
```
The test also asserts the reason:
```python
assert "REJECTED_CALL_REPROPOSED" in graph.get_state(cfg("t7")).values["messages"][-1].content
```
 
**Mistake I made while fixing (worth noting):** my first attempt put
`rejected_tool_hashes=state.get(...),` on its own line **above** the `evaluate(...)` call in
`circuit_breaker_node`. Python treated it as an unused local variable (a tuple, because of the trailing
comma), so `evaluate()` silently used its empty default and the test still failed. No error was raised,
so the bug was only caught because the test asserted the behavior.
 
**Result after fix:** `7 passed`
 
**Commit:** "Fix 3: block re-proposal of human-rejected sensitive calls"
 
---
 
## 5. Remaining audit notes (not fixed)
 
- **Rejecting a mixed batch also cancels the safe calls in it** (`human_approval_gate`): if the model
  returns `query_service_metrics` + `execute_wire_transfer` together, Reject marks both as rejected, so the
  read-only query never runs. Low impact (the agent can re-query on its next turn); left as a known limitation.
- **Test file location:** the AI wrote its tests to `src/test_graph.py` instead of `tests/` (moved in Fix 1).
 