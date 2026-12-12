"""FastAPI entrypoint: multipart ingest -> (Whisper) -> VLM -> SSE.

Run:  uvicorn src.main:app --reload --port 8000

SSE contract (every `data:` payload is JSON so newlines in tokens survive framing):
  event: status      {"stage": "transcribing" | "analyzing"}
  event: transcript  {"text": str}
  event: text        {"delta": str}                    raw explanation token delta
  event: box         {"id","label","ymin","xmin","ymax","xmax","severity"}  (0-1000)
  event: error       {"message": str, "retryable": bool}
  event: done        {"boxes": int}
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from anthropic import AsyncAnthropic
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from sse_starlette.sse import EventSourceResponse, ServerSentEvent

from .box_parser import BoxEvent, TextDelta
from .config import Settings, get_settings
from .errors import ProviderError
from .media_processor import MediaValidationError, ProcessedImage, process_image, sniff_audio_format
from .multimodal_engine import (
    AnthropicVisionProvider,
    MultimodalEngine,
    OpenAIVisionProvider,
    VisionProvider,
)
from .transcriber import WhisperTranscriber

logger = logging.getLogger("grounding")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    openai_client = AsyncOpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None
    anthropic_client: AsyncAnthropic | None = None

    provider: VisionProvider | None = None
    if settings.vlm_provider == "openai" and openai_client:
        provider = OpenAIVisionProvider(openai_client, settings.openai_vlm_model, settings.max_output_tokens)
    elif settings.vlm_provider == "anthropic" and settings.anthropic_api_key:
        anthropic_client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        provider = AnthropicVisionProvider(anthropic_client, settings.anthropic_vlm_model, settings.max_output_tokens)

    app.state.engine = MultimodalEngine(provider) if provider else None
    app.state.transcriber = WhisperTranscriber(openai_client, settings.whisper_model) if openai_client else None
    if app.state.engine is None:
        logger.warning("No API key for VLM provider %r; /api/v1/analyze will return 503.", settings.vlm_provider)
    try:
        yield
    finally:
        if openai_client:
            await openai_client.close()
        if anthropic_client:
            await anthropic_client.close()


app = FastAPI(title="Multimodal Grounding API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ dependencies

def get_engine(request: Request) -> MultimodalEngine:
    engine: MultimodalEngine | None = request.app.state.engine
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Vision model is not configured.")
    return engine


def get_transcriber(request: Request) -> WhisperTranscriber | None:
    return request.app.state.transcriber


async def _read_limited(upload: UploadFile, limit: int, field: str) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"{field} exceeds {limit // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{field} is empty.")
    return data


def _merge_query(typed: str | None, spoken: str | None) -> str:
    parts = [p for p in (typed, spoken) if p]
    if len(parts) == 2:
        return f"{typed}\n\nSpoken request: {spoken}"
    return parts[0] if parts else ""


# ------------------------------------------------------------------------ routes

@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "vlm_ready": request.app.state.engine is not None,
        "transcription_ready": request.app.state.transcriber is not None,
    }


@app.post("/api/v1/analyze")
async def analyze(
    request: Request,
    image: Annotated[UploadFile, File(description="PNG or JPEG image")],
    settings: Annotated[Settings, Depends(get_settings)],
    engine: Annotated[MultimodalEngine, Depends(get_engine)],
    transcriber: Annotated[WhisperTranscriber | None, Depends(get_transcriber)],
    audio: Annotated[UploadFile | None, File(description="WAV / MP3 / WEBM voice query")] = None,
    query: Annotated[str | None, Form(max_length=2000)] = None,
) -> EventSourceResponse:
    # ---- Validate everything up front so failures are proper HTTP errors, not mid-stream events.
    query = (query or "").strip() or None

    audio_bytes: bytes | None = None
    audio_ext: str | None = None
    if audio is not None and audio.filename:
        if transcriber is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Audio transcription is not configured.")
        audio_bytes = await _read_limited(audio, settings.max_audio_bytes, "Audio")
        try:
            audio_ext = sniff_audio_format(audio_bytes)
        except MediaValidationError as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc

    if query is None and audio_bytes is None:
        raise HTTPException(422, "Provide a text query or an audio recording.")

    image_bytes = await _read_limited(image, settings.max_image_bytes, "Image")
    try:
        processed: ProcessedImage = await asyncio.to_thread(process_image, image_bytes, settings.max_image_side)
    except MediaValidationError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    del image_bytes

    logger.info(
        "analyze: image %dx%d -> %dx%d, audio=%s, query_chars=%d",
        processed.original_width, processed.original_height, processed.width, processed.height,
        audio_ext, len(query or ""),
    )

    async def event_stream() -> AsyncIterator[ServerSentEvent]:
        seq = itertools.count(1)

        def sse(event: str, payload: dict[str, Any]) -> ServerSentEvent:
            return ServerSentEvent(event=event, data=json.dumps(payload, ensure_ascii=False), id=str(next(seq)))

        box_count = 0
        t_start = time.perf_counter()              
        transcription_ms: float | None = None            
        ttft_ms: float | None = None 
        try:
            transcript: str | None = None
            if audio_bytes is not None and audio_ext is not None and transcriber is not None:
                yield sse("status", {"stage": "transcribing"})
                t_tx = time.perf_counter()
                transcript = await transcriber.transcribe(audio_bytes, audio_ext)
                transcription_ms = (time.perf_counter() - t_tx) * 1000
                yield sse("transcript", {"text": transcript})

            effective_query = _merge_query(query, transcript)
            if not effective_query:
                yield sse("error", {"message": "No speech was detected in the recording.", "retryable": False})
                return

            yield sse("status", {"stage": "analyzing"})
            t_vlm = time.perf_counter()
            async for event in engine.analyze(processed, effective_query):
                if await request.is_disconnected():
                    logger.info("client disconnected; stopping generation")
                    return
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_vlm) * 1000 
                if isinstance(event, TextDelta):
                    yield sse("text", {"delta": event.text})
                elif isinstance(event, BoxEvent):
                    box_count += 1
                    yield sse("box", event.box.model_dump(mode="json"))

            yield sse("latency", {
                "transcription_ms": round(transcription_ms) if transcription_ms is not None else None,
                "ttft_ms": round(ttft_ms) if ttft_ms is not None else None,
                "total_ms": round((time.perf_counter() - t_start) * 1000),
            })
            yield sse("done", {"boxes": box_count})
        except asyncio.CancelledError:
            logger.info("stream cancelled by client")
            raise
        except ProviderError as exc:
            logger.warning("provider error: %s", exc.__cause__ or exc)
            yield sse("error", {"message": exc.public_message, "retryable": exc.retryable})
        except Exception:  # noqa: BLE001 - last-resort guard; never leak internals to clients
            logger.exception("unexpected failure during analysis stream")
            yield sse("error", {"message": "Unexpected server error.", "retryable": True})

    return EventSourceResponse(
        event_stream(),
        ping=settings.sse_ping_seconds,
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # disable nginx buffering
    )
