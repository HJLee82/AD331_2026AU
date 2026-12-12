from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from src.media_processor import MediaValidationError, process_image, sniff_audio_format


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_large_rgba_png_is_downscaled_aspect_preserved_and_rgb() -> None:
    raw = _encode(Image.new("RGBA", (4000, 1000), (255, 0, 0, 0)), "PNG")
    out = process_image(raw, max_side=2048)
    assert (out.width, out.height) == (2048, 512)
    assert (out.original_width, out.original_height) == (4000, 1000)
    decoded = Image.open(io.BytesIO(base64.b64decode(out.base64_data)))
    assert decoded.mode == "RGB" and decoded.format == "JPEG"
    # transparent pixels composite onto white, not black
    assert decoded.getpixel((10, 10))[0] > 240


def test_small_image_not_upscaled() -> None:
    out = process_image(_encode(Image.new("RGB", (640, 480)), "JPEG"))
    assert (out.width, out.height) == (640, 480) and not out.was_resized


def test_exif_orientation_applied() -> None:
    img = Image.new("RGB", (300, 100))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = process_image(buf.getvalue())
    assert (out.width, out.height) == (100, 300)


@pytest.mark.parametrize("payload", [b"", b"not an image", _encode(Image.new("RGB", (8, 8)), "GIF")])
def test_rejects_invalid(payload: bytes) -> None:
    with pytest.raises(MediaValidationError):
        process_image(payload)


@pytest.mark.parametrize(
    ("head", "ext"),
    [
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", "wav"),
        (b"ID3\x04\x00", "mp3"),
        (b"\xff\xfb\x90\x00", "mp3"),
        (b"\x1a\x45\xdf\xa3\x01", "webm"),
        (b"\x00\x00\x00\x20ftypM4A ", "m4a"),
        (b"OggS\x00\x02", "ogg"),
    ],
)
def test_sniff_audio(head: bytes, ext: str) -> None:
    assert sniff_audio_format(head + b"\x00" * 16) == ext


def test_sniff_audio_rejects_unknown() -> None:
    with pytest.raises(MediaValidationError):
        sniff_audio_format(b"hello world, not audio")
