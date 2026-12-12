"""Speech-to-text via the OpenAI Whisper API."""

from __future__ import annotations

import openai
from openai import AsyncOpenAI

from .errors import ProviderError
from .media_processor import audio_mime_for


class WhisperTranscriber:
    def __init__(self, client: AsyncOpenAI, model: str = "whisper-1") -> None:
        self._client = client
        self._model = model

    async def transcribe(self, data: bytes, ext: str) -> str:
        try:
            result = await self._client.audio.transcriptions.create(
                model=self._model,
                # Whisper infers the codec from the filename extension.
                file=(f"query.{ext}", data, audio_mime_for(ext)),
            )
        except openai.RateLimitError as exc:
            raise ProviderError("Transcription rate limit reached; try again shortly.", retryable=True) from exc
        except openai.APIError as exc:
            raise ProviderError("Audio transcription failed.") from exc
        return result.text.strip()
