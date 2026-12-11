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