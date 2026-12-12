"""Image normalization for VLM ingestion + lightweight audio sniffing.

All functions here are synchronous and CPU-bound; call them via
`asyncio.to_thread` / `run_in_threadpool` from async code.
"""

from __future__ import annotations

import base64
import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG"})
_JPEG_QUALITY = 90


class MediaValidationError(ValueError):
    """Raised when an upload is not an acceptable image/audio payload."""


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    base64_data: str
    media_type: str
    width: int
    height: int
    original_width: int
    original_height: int

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.base64_data}"

    @property
    def was_resized(self) -> bool:
        return (self.width, self.height) != (self.original_width, self.original_height)


def _to_rgb(img: Image.Image) -> Image.Image:
    """Convert any mode to RGB, compositing transparency onto white (not black)."""
    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return img if img.mode == "RGB" else img.convert("RGB")


def process_image(raw: bytes, max_side: int = 2048) -> ProcessedImage:
    """Validate, orient, downscale (aspect-preserving) and base64-encode an image.

    * Only PNG/JPEG are accepted (checked on decoded content, not the client MIME type).
    * EXIF orientation is applied so pixels match what browsers render — otherwise
      normalized box coordinates would be rotated relative to the <img> on screen.
    * Images larger than `max_side` on either axis are shrunk to fit inside
      max_side x max_side; smaller images are never upscaled.
    * Normalized [0, 1000] coordinates are invariant to uniform scaling, so boxes
      computed on the resized image map 1:1 onto the original.
    """
    if not raw:
        raise MediaValidationError("Image file is empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as probe:
                probe.verify()  # structural check; invalidates `probe`
            img = Image.open(io.BytesIO(raw))
            fmt = img.format
            img.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise MediaValidationError("Image dimensions are too large.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise MediaValidationError("File is not a valid image.") from exc

    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise MediaValidationError(f"Unsupported image format {fmt!r}; use PNG or JPEG.")

    img = ImageOps.exif_transpose(img) or img
    original_w, original_h = img.size
    img = _to_rgb(img)

    if img.width > max_side or img.height > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=_JPEG_QUALITY, optimize=True)

    return ProcessedImage(
        base64_data=base64.b64encode(buf.getvalue()).decode("ascii"),
        media_type="image/jpeg",
        width=img.width,
        height=img.height,
        original_width=original_w,
        original_height=original_h,
    )


# --------------------------------------------------------------------------- audio

_AUDIO_MIME_BY_EXT: dict[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "webm": "audio/webm",
    "m4a": "audio/mp4",  # Safari's MediaRecorder output
    "ogg": "audio/ogg",  # Firefox's MediaRecorder output
}


def sniff_audio_format(data: bytes) -> str:
    """Return a Whisper-compatible file extension based on magic bytes.

    We trust the container signature rather than the client-declared MIME type
    (MediaRecorder MIME strings vary by browser, e.g. 'audio/webm;codecs=opus').
    """
    head = data[:16]
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "mp3"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if head[4:8] == b"ftyp":
        return "m4a"
    if head[:4] == b"OggS":
        return "ogg"
    raise MediaValidationError("Unsupported audio format; use WAV, MP3 or WEBM.")


def audio_mime_for(ext: str) -> str:
    return _AUDIO_MIME_BY_EXT[ext]
