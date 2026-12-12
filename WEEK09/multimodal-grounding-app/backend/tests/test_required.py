"""The 5 required assignment tests (Tests 1-4 backend; Test 5 lives in frontend)."""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from src.box_parser import BoxEvent, StreamingBoxParser
from src.main import app, get_engine, get_transcriber
from src.media_processor import process_image, sniff_audio_format
from src.multimodal_engine import MultimodalEngine
from src.transcriber import WhisperTranscriber
from tests.test_api import FakeProvider, FakeTranscriber, parse_sse, png


# Test 1: image pipeline
def test_1_large_image_resized_rgb_orientation_kept() -> None:
    img = Image.new("RGB", (4000, 3000), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # EXIF says "rotate 90 CW" -> portrait on screen
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    out = process_image(buf.getvalue(), max_side=2048)

    assert (out.width, out.height) == (1536, 2048)  # long edge = 2048, portrait kept
    decoded = Image.open(io.BytesIO(base64.b64decode(out.base64_data)))
    assert decoded.mode == "RGB"


# Test 2: WebM audio payload
@pytest.mark.asyncio
async def test_2_webm_bytes_sent_as_valid_webm_file() -> None:
    captured: dict = {}

    class FakeTranscriptions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(text=" hello ")

    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=FakeTranscriptions()))
    webm = b"\x1a\x45\xdf\xa3" + b"\x00" * 32  # EBML magic bytes = WebM container

    ext = sniff_audio_format(webm)
    text = await WhisperTranscriber(fake_client).transcribe(webm, ext)

    name, data, mime = captured["file"]
    assert ext == "webm" and name.endswith(".webm") and mime == "audio/webm"
    assert data == webm and text == "hello"


# Test 3: SSE protocol (box tag split across two chunks)
@pytest.mark.asyncio
async def test_3_sse_stream_has_text_and_box_events() -> None:
    provider = FakeProvider(["Cable on floor ", "<box label='cable' ymin='1", "00' xmin='200' ymax='500' xmax='600' severity='HIGH'/>"])
    app.dependency_overrides[get_engine] = lambda: MultimodalEngine(provider)
    app.dependency_overrides[get_transcriber] = lambda: FakeTranscriber()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            res = await client.post(
                "/api/v1/analyze",
                files={"image": ("a.png", png(), "image/png")},
                data={"query": "hazards"},
            )
    finally:
        app.dependency_overrides.clear()

    assert res.headers["content-type"].startswith("text/event-stream")
    assert "event: text" in res.text and "event: box" in res.text
    boxes = [d for n, d in parse_sse(res.text) if n == "box"]
    assert boxes[0]["label"] == "cable" and boxes[0]["ymin"] == 100  # split tag reassembled


# Test 4: every coordinate within 0-1000
def test_4_all_coordinates_within_0_1000() -> None:
    parser = StreamingBoxParser()
    tags = (
        "<box label='a' ymin='100' xmin='200' ymax='500' xmax='600' severity='LOW'/>"
        "<box label='b' ymin='0.1' xmin='0.2' ymax='0.5' xmax='0.6' severity='MED'/>"
        "<box label='c' ymin='-20' xmin='50' ymax='1200' xmax='900' severity='HIGH'/>"
    )
    events = [*parser.feed(tags), *parser.flush()]
    boxes = [e.box for e in events if isinstance(e, BoxEvent)]

    assert boxes, "expected at least one box"
    for b in boxes:
        for v in (b.ymin, b.xmin, b.ymax, b.xmax):
            assert 0 <= v <= 1000
