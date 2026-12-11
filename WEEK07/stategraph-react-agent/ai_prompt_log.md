# AI Prompt Log — State-Graph ReAct Agent with Short-Term Memory, Cycle Bounds & Human-in-the-Loop (HITL)

## 1. Initial Prompt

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

---
 
## 2. Raw AI Output (unedited)
 
> Pasted exactly as Claude returned it, before any fixes.

---
 
## 3. Audit Findings

## Finding 1: HITL approval gate bypassed by the system prompt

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
Message history showed the model also called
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
['agent_node'] → ['circuit_breaker_node'] → ['tool_executor_node'] → ['agent_node'] → ['circuit_breaker_node'] → ['__interrupt__']
PAUSED AT: ('human_approval_gate',)
PENDING: ['scale_kubernetes_cluster', 'execute_wire_transfer']

---
 
## 4. Summary