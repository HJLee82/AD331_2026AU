"""Shared fake chat models and helpers for the test suite (no network, no API key)."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

_ids = itertools.count()


def call(name: str, **args: Any) -> dict[str, Any]:
    """Build a tool call the way an LLM would emit it."""
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def cfg(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted AIMessages in order; ``bind_tools`` is a no-op."""

    responses: list[AIMessage] = Field(default_factory=list)
    cursor: Iterator[AIMessage] | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> "ScriptedChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **_: Any,
    ) -> ChatResult:
        if self.cursor is None:
            self.cursor = iter(self.responses)
        return ChatResult(generations=[ChatGeneration(message=next(self.cursor))])


class RecallModel(BaseChatModel):
    """Answers 'What is my name?' ONLY from the messages it receives.

    If the checkpointer did not pass the earlier turn back in, it cannot know the name.
    """

    @property
    def _llm_type(self) -> str:
        return "recall"

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> "RecallModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **_: Any,
    ) -> ChatResult:
        last = str(messages[-1].content).lower()
        if "what is my name" in last:
            found = [m.group(1) for msg in messages
                     if (m := re.search(r"my name is (\w+)", str(msg.content), re.IGNORECASE))]
            reply = f"Your name is {found[0]}." if found else "I don't know your name."
        else:
            reply = "Nice to meet you!"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])
