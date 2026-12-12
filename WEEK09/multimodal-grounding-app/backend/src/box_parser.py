"""Incremental parser that splits a token stream into text deltas and <box .../> tags.

LLM tokens do not respect tag boundaries — a tag can arrive as
`"<b"`, `"ox label='car' ymin"`, `"='12' ... />"`. The parser buffers only from a
`<` that could still become `<box` / `</box`, and releases everything else
immediately so text latency stays at one token.
"""

from __future__ import annotations

import html
import logging
import math
import re
from dataclasses import dataclass
from enum import Enum, auto

from .schemas import BoundingBox, Severity

logger = logging.getLogger(__name__)

_OPENERS: tuple[str, ...] = ("<box", "</box")
_HEAD_LEN = max(len(o) for o in _OPENERS) + 1
_COORD_KEYS: tuple[str, ...] = ("ymin", "xmin", "ymax", "xmax")

_ATTR_RE = re.compile(
    r"""(?P<key>[A-Za-z_][\w-]*)\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\s"'/>]+))"""
)

_SEVERITY_ALIASES: dict[str, Severity] = {
    "LOW": Severity.LOW,
    "MED": Severity.MED,
    "MEDIUM": Severity.MED,
    "MODERATE": Severity.MED,
    "HIGH": Severity.HIGH,
    "CRITICAL": Severity.HIGH,
}


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class BoxEvent:
    box: BoundingBox


ParserEvent = TextDelta | BoxEvent


class _Head(Enum):
    TEXT = auto()  # definitely not a box tag -> release '<' as text
    PENDING = auto()  # could still become a box tag -> wait for more input
    TAG = auto()  # a box tag has started -> wait for '>'


def _classify(buf: str) -> _Head:
    head = buf[:_HEAD_LEN].lower()
    for opener in _OPENERS:
        if head.startswith(opener):
            if len(head) == len(opener):
                return _Head.PENDING  # need one more char to rule out e.g. "<boxer"
            nxt = head[len(opener)]
            if nxt.isspace() or nxt in "/>":
                return _Head.TAG
        elif opener.startswith(head):
            return _Head.PENDING
    return _Head.TEXT


class StreamingBoxParser:
    def __init__(self, max_tag_len: int = 1024) -> None:
        self._buf = ""
        self._next_id = 1
        self._max_tag_len = max_tag_len

    def feed(self, chunk: str) -> list[ParserEvent]:
        if not chunk:
            return []
        self._buf += chunk
        events: list[ParserEvent] = []
        text: list[str] = []

        def flush_text() -> None:
            if text:
                events.append(TextDelta("".join(text)))
                text.clear()

        while self._buf:
            lt = self._buf.find("<")
            if lt == -1:
                text.append(self._buf)
                self._buf = ""
                break
            if lt > 0:
                text.append(self._buf[:lt])
                self._buf = self._buf[lt:]

            head = _classify(self._buf)
            if head is _Head.PENDING:
                break
            if head is _Head.TEXT:
                text.append("<")
                self._buf = self._buf[1:]
                continue

            gt = self._buf.find(">")
            if gt == -1:
                if len(self._buf) > self._max_tag_len:  # runaway / malformed tag
                    text.append("<")
                    self._buf = self._buf[1:]
                    continue
                break

            tag, self._buf = self._buf[: gt + 1], self._buf[gt + 1 :]
            if tag.startswith("</"):
                continue  # tolerate `<box ...></box>` by swallowing the closer
            box = self._parse_tag(tag)
            if box is None:
                logger.warning("Dropping malformed box tag: %.200s", tag)
                continue
            flush_text()
            events.append(BoxEvent(box))

        flush_text()
        return events

    def flush(self) -> list[ParserEvent]:
        """Call once at end of stream to release any buffered remainder."""
        rest, self._buf = self._buf, ""
        if not rest:
            return []
        if any(rest.lower().startswith(o) for o in _OPENERS):
            logger.warning("Dropping truncated box tag at end of stream: %.200s", rest)
            return []
        return [TextDelta(rest)]

    def _parse_tag(self, tag: str) -> BoundingBox | None:
        attrs: dict[str, str] = {}
        for m in _ATTR_RE.finditer(tag):
            value = next(v for v in (m.group("dq"), m.group("sq"), m.group("bare")) if v is not None)
            attrs[m.group("key").lower()] = html.unescape(value).strip()

        try:
            raw = [float(attrs[k]) for k in _COORD_KEYS]
        except (KeyError, ValueError):
            return None
        if not all(math.isfinite(v) for v in raw):
            return None

        # Some models ignore the 0-1000 instruction and emit 0-1 fractions.
        if all(0.0 <= v <= 1.0 for v in raw) and any(v != int(v) for v in raw):
            raw = [v * 1000 for v in raw]

        ymin, xmin, ymax, xmax = (int(round(min(max(v, 0.0), 1000.0))) for v in raw)
        ymin, ymax = sorted((ymin, ymax))
        xmin, xmax = sorted((xmin, xmax))
        if ymax == ymin or xmax == xmin:
            return None

        label = attrs.get("label", "")[:80] or "object"
        severity = _SEVERITY_ALIASES.get(attrs.get("severity", "").upper(), Severity.MED)

        box = BoundingBox(
            id=self._next_id, label=label, ymin=ymin, xmin=xmin, ymax=ymax, xmax=xmax, severity=severity
        )
        self._next_id += 1
        return box
