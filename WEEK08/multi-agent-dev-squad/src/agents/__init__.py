"""Agent package: shared LLM plumbing + the three specialized agents."""

from __future__ import annotations

import copy
import logging
import os
import re
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"
T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n?\s*```\s*$", re.DOTALL)


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (add it to .env).")
    return OpenAI(api_key=api_key)


def strip_code_fences(code: str) -> str:
    """Remove a single wrapping ```python ... ``` fence if the model added one."""
    match = _FENCE_RE.match(code)
    return match.group(1) if match else code


def _strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a flat Pydantic model into an OpenAI strict JSON schema."""
    schema = copy.deepcopy(model.model_json_schema())
    for prop in schema.get("properties", {}).values():
        for key in ("title", "default", "minimum", "maximum"):
            prop.pop(key, None)
    schema.pop("title", None)
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}).keys())
    return schema


class BaseAgent:
    """Stateless LLM agent: one structured request in, one Pydantic object out.

    No conversation history is retained between calls — each call receives
    only the compact structured artifacts it needs.
    """

    name: str = "base"
    system_prompt: str = ""
    temperature: float = 0.2

    def __init__(self, client: OpenAI | None = None, model: str = DEFAULT_MODEL) -> None:
        self.client = client or get_client()
        self.model = model

    def _complete(self, user_prompt: str, output_model: type[T]) -> T:
        logger.debug("[%s] prompt chars=%d", self.name, len(user_prompt))
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": output_model.__name__,
                    "schema": _strict_schema(output_model),
                    "strict": True,
                },
            },
        )
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise RuntimeError(f"[{self.name}] model refused: {message.refusal}")
        if not message.content:
            raise RuntimeError(f"[{self.name}] empty model response")
        return output_model.model_validate_json(message.content)


from .coder_agent import CoderAgent  # noqa: E402
from .reviewer_agent import ReviewerAgent  # noqa: E402
from .spec_agent import SpecAgent  # noqa: E402

__all__ = ["BaseAgent", "CoderAgent", "ReviewerAgent", "SpecAgent", "strip_code_fences"]
