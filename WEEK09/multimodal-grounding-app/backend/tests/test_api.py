from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.errors import ProviderError
from src.main import app, get_engine, get_transcriber
from src.media_processor import ProcessedImage
from src.multimodal_engine import MultimodalEngine


class FakeProvider:
    def __init__(self, chunks: list[str], fail: bool = False) -> None:
        self.chunks, self.fail = chunks, fail
        self.seen_query: str | None = None

    async def stream(self, image: ProcessedImage, query: str) -> AsyncIterator[str]:
        self.seen_query = query
        for c in self.chunks:
            yield c
        if self.fail:
            raise ProviderError("Model rate limit reached; try again shortly.", retryable=True)


class FakeTranscriber:
    async def transcribe(self, data: bytes, ext: str) -> str:
        return f"find the dents ({ext})"


def png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "white").save(buf, format="PNG")
    return buf.getvalue()


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def use(provider: FakeProvider) -> None:
    app.dependency_overrides[get_engine] = lambda: MultimodalEngine(provider)
    app.dependency_overrides[get_transcriber] = lambda: FakeTranscriber()


def test_text_query_streams_text_and_box_events(client: TestClient) -> None:
    use(FakeProvider(["Line one\nhas a ", "<box label='dent' ymin='1", "0' xmin='20' ymax='30' xmax='40' severity='HIGH'/>", "\nend"]))
    res = client.post("/api/v1/analyze", files={"image": ("a.png", png(), "image/png")}, data={"query": "dents"})
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(res.text)
    names = [n for n, _ in events]
    assert names[0] == "status" and names[-1] == "done"
    text = "".join(d["delta"] for n, d in events if n == "text")
    assert text == "Line one\nhas a \nend"  # newlines survive SSE framing
    boxes = [d for n, d in events if n == "box"]
    assert boxes == [{"id": 1, "label": "dent", "ymin": 10, "xmin": 20, "ymax": 30, "xmax": 40, "severity": "HIGH"}]
    assert events[-1][1] == {"boxes": 1}


def test_audio_is_transcribed_and_merged(client: TestClient) -> None:
    provider = FakeProvider(["ok"])
    use(provider)
    wav = b"RIFF\x00\x00\x00\x00WAVEfmt " + b"\x00" * 64
    res = client.post(
        "/api/v1/analyze",
        files={"image": ("a.png", png(), "image/png"), "audio": ("r.wav", wav, "audio/wav")},
        data={"query": "focus on the door"},
    )
    events = parse_sse(res.text)
    assert ("transcript", {"text": "find the dents (wav)"}) in events
    assert provider.seen_query == "focus on the door\n\nSpoken request: find the dents (wav)"


def test_provider_error_becomes_error_event(client: TestClient) -> None:
    use(FakeProvider(["partial "], fail=True))
    res = client.post("/api/v1/analyze", files={"image": ("a.png", png(), "image/png")}, data={"query": "x"})
    events = parse_sse(res.text)
    assert events[-1] == ("error", {"message": "Model rate limit reached; try again shortly.", "retryable": True})


@pytest.mark.parametrize(
    ("files", "data", "code"),
    [
        ({"image": ("a.png", png(), "image/png")}, {}, 422),
        ({"image": ("a.gif", b"GIF89a....", "image/gif")}, {"query": "x"}, 415),
        ({"image": ("a.png", png(), "image/png"), "audio": ("a.txt", b"plain text here!!", "audio/wav")}, {}, 415),
    ],
)
def test_validation_errors_are_http_errors(client: TestClient, files, data, code) -> None:
    use(FakeProvider([]))
    assert client.post("/api/v1/analyze", files=files, data=data).status_code == code
