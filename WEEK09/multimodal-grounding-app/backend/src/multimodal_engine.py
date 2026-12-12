"""Vision-language grounding engine.

Providers stream raw text tokens; the engine runs them through the incremental
box parser and yields typed events (TextDelta | BoxEvent).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

import anthropic
import openai
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from .box_parser import ParserEvent, StreamingBoxParser
from .errors import ProviderError
from .media_processor import ProcessedImage

GROUNDING_INSTRUCTION = (
    "Detect objects matching the query. Output markdown text explanations, and for each key entity, "
    "emit a strict JSON tag: <box label='...' ymin='...' xmin='...' ymax='...' xmax='...' "
    "severity='LOW|MED|HIGH' /> with coordinates normalized from 0 to 1000."
)

SYSTEM_PROMPT = f"""You are a precise visual-grounding analyst. You receive one image and a user query.

{GROUNDING_INSTRUCTION}

Tag rules — tags are machine-parsed, follow them exactly:
- Coordinates are integers in [0, 1000] relative to the FULL image. x runs left→right across the width,
  y runs top→bottom across the height; (0, 0) is the top-left corner.
- ymin < ymax and xmin < xmax. Boxes must tightly enclose the entity.
- Put each tag on its own line directly after the sentence that discusses that entity. One tag per entity.
- Write tags literally: never inside code fences, backticks, or markdown tables.
- `label` is a short noun phrase (max 40 chars) with no quotes or angle brackets.
- `severity` = relevance to the query: HIGH critical/urgent, MED notable, LOW informational.
- If nothing matches the query, say so plainly and emit no tags."""


def build_user_prompt(query: str) -> str:
    return f"Query: {query.strip()}"


class VisionProvider(Protocol):
    def stream(self, image: ProcessedImage, query: str) -> AsyncIterator[str]: ...


class OpenAIVisionProvider:
    def __init__(self, client: AsyncOpenAI, model: str = "gpt-4o", max_tokens: int = 2048) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def stream(self, image: ProcessedImage, query: str) -> AsyncIterator[str]:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                stream=True,
                max_completion_tokens=self._max_tokens,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": build_user_prompt(query)},
                            {"type": "image_url", "image_url": {"url": image.data_url, "detail": "high"}},
                        ],
                    },
                ],
            )
            async for chunk in response:
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    yield delta
        except openai.RateLimitError as exc:
            raise ProviderError("Model rate limit reached; try again shortly.", retryable=True) from exc
        except openai.APIError as exc:
            raise ProviderError("Vision model request failed.") from exc


class AnthropicVisionProvider:
    def __init__(self, client: AsyncAnthropic, model: str, max_tokens: int = 2048) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def stream(self, image: ProcessedImage, query: str) -> AsyncIterator[str]:
        try:
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": image.media_type,
                                    "data": image.base64_data,
                                },
                            },
                            {"type": "text", "text": build_user_prompt(query)},
                        ],
                    }
                ],
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except anthropic.RateLimitError as exc:
            raise ProviderError("Model rate limit reached; try again shortly.", retryable=True) from exc
        except anthropic.APIError as exc:
            raise ProviderError("Vision model request failed.") from exc


class MultimodalEngine:
    def __init__(self, provider: VisionProvider) -> None:
        self._provider = provider

    async def analyze(self, image: ProcessedImage, query: str) -> AsyncIterator[ParserEvent]:
        parser = StreamingBoxParser()
        async for delta in self._provider.stream(image, query):
            for event in parser.feed(delta):
                yield event
        for event in parser.flush():
            yield event
