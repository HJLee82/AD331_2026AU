"""Deterministic cycle-breaking logic (pure functions, no graph dependencies)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from langchain_core.messages import AIMessage, AnyMessage, ToolCall

MAX_ITERATIONS: Final = 6
HASH_WINDOW: Final = 20  # number of recent executed-call hashes retained in state


class TripReason(str, Enum):
    ITERATION_LIMIT = "ITERATION_LIMIT"
    REPEATED_TOOL_CALL = "REPEATED_TOOL_CALL"
    REJECTED_CALL_REPROPOSED = "REJECTED_CALL_REPROPOSED"


@dataclass(frozen=True, slots=True)
class BreakerVerdict:
    tripped: bool
    reason: TripReason | None = None
    detail: str = ""


def hash_tool_call(name: str, args: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON encoding of ``(tool_name, args)``."""
    canonical = json.dumps([name, dict(args)], sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_tool_calls(tool_calls: Sequence[ToolCall]) -> list[str]:
    return [hash_tool_call(tc["name"], tc["args"]) for tc in tool_calls]


def last_ai_message(messages: Sequence[AnyMessage]) -> AIMessage | None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def evaluate(
    iteration_count: int,
    executed_tool_hashes: Sequence[str],
    tool_calls: Sequence[ToolCall],
    max_iterations: int = MAX_ITERATIONS,
    rejected_tool_hashes: Sequence[str] = (), 
) -> BreakerVerdict:
    """Trip if the iteration budget is exceeded, or if any proposed call is identical to the
    call immediately preceding it (the last executed call, or its neighbor in the same batch)."""
    if iteration_count >= max_iterations:
        return BreakerVerdict(
            True,
            TripReason.ITERATION_LIMIT,
            f"iteration_count={iteration_count} reached limit of {max_iterations}",
        )
    
    rejected = set(rejected_tool_hashes)
    for call, digest in zip(tool_calls, hash_tool_calls(tool_calls), strict=True):
        if digest in rejected:
            return BreakerVerdict(
                True,
                TripReason.REJECTED_CALL_REPROPOSED,
                f"'{call['name']}' was already rejected by the human reviewer",
            )

    previous: str | None = executed_tool_hashes[-1] if executed_tool_hashes else None
    for call, digest in zip(tool_calls, hash_tool_calls(tool_calls), strict=True):
        if digest == previous:
            return BreakerVerdict(
                True,
                TripReason.REPEATED_TOOL_CALL,
                f"'{call['name']}' called consecutively with identical args (sha256={digest[:12]}…)",
            )
        previous = digest

    return BreakerVerdict(False)


def append_hashes(existing: Sequence[str], new: Sequence[str], window: int = HASH_WINDOW) -> list[str]:
    """Append new hashes and keep only the most recent ``window`` entries."""
    return [*existing, *new][-window:]
