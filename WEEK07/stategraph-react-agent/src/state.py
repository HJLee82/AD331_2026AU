"""Typed state schema shared by every node in the agent graph."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

ApprovalStatus = Literal["APPROVED", "REJECTED"]


class PendingApproval(TypedDict):
    """Payload surfaced to the human reviewer via ``interrupt()``."""

    ai_message_id: Optional[str]
    tool_calls: list[dict[str, Any]]
    sensitive_tools: list[str]
    reason: str


class AgentState(TypedDict):
    """Graph state.

    - ``messages``: conversation log, merged by ``add_messages`` (append / replace-by-id).
    - ``iteration_count``: LLM turns taken since the most recent human message.
    - ``executed_tool_hashes``: SHA-256 fingerprints of recently executed tool calls
      (bounded window, newest last) used for consecutive-repeat detection.
    - ``pending_approval``: sensitive tool batch awaiting a human decision.
    - ``approval_status``: the human's decision on ``pending_approval``.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    iteration_count: int
    executed_tool_hashes: list[str]
    pending_approval: Optional[PendingApproval]
    approval_status: Optional[ApprovalStatus]
    rejected_tool_hashes: list[str]
