from __future__ import annotations

import pytest

from src.box_parser import BoxEvent, StreamingBoxParser, TextDelta
from src.schemas import Severity

SAMPLE = (
    "## Findings\nA **cracked** tile is visible (a < b).\n"
    "<box label='cracked tile' ymin='120' xmin='80' ymax='340' xmax='410' severity='HIGH' />\n"
    "Also a <br> tag and a <boxer> word.\n"
    '<box label="loose wire" ymin="500" xmin="600" ymax="700" xmax="900" severity="medium"></box>\n'
    "Done."
)
EXPECTED_TEXT = (
    "## Findings\nA **cracked** tile is visible (a < b).\n\n"
    "Also a <br> tag and a <boxer> word.\n\nDone."
)


def run(chunks: list[str]) -> tuple[str, list]:
    parser = StreamingBoxParser()
    events = [e for c in chunks for e in parser.feed(c)] + parser.flush()
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    boxes = [e.box for e in events if isinstance(e, BoxEvent)]
    return text, boxes


def test_single_chunk() -> None:
    text, boxes = run([SAMPLE])
    assert text == EXPECTED_TEXT
    assert [(b.id, b.label, b.severity) for b in boxes] == [
        (1, "cracked tile", Severity.HIGH),
        (2, "loose wire", Severity.MED),
    ]
    assert (boxes[0].ymin, boxes[0].xmin, boxes[0].ymax, boxes[0].xmax) == (120, 80, 340, 410)


def test_every_two_way_split_is_equivalent() -> None:
    expected = run([SAMPLE])
    for i in range(len(SAMPLE) + 1):
        assert run([SAMPLE[:i], SAMPLE[i:]]) == expected, f"split at {i}"


def test_char_by_char() -> None:
    assert run(list(SAMPLE)) == run([SAMPLE])


def test_box_emitted_after_preceding_text() -> None:
    parser = StreamingBoxParser()
    events = parser.feed("Intro <box label='a' ymin='1' xmin='1' ymax='9' xmax='9' severity='LOW'/> tail")
    assert isinstance(events[0], TextDelta) and events[0].text == "Intro "
    assert isinstance(events[1], BoxEvent)
    assert isinstance(events[2], TextDelta) and events[2].text == " tail"


def test_fractional_coords_are_rescaled_and_swapped_and_clamped() -> None:
    _, boxes = run(["<box label='x' ymin='0.5' xmin='0.9' ymax='0.1' xmax='0.2' severity='LOW' />"])
    b = boxes[0]
    assert (b.ymin, b.xmin, b.ymax, b.xmax) == (100, 200, 500, 900)
    _, boxes = run(["<box label='y' ymin='-20' xmin='10' ymax='1200' xmax='50' />"])
    assert (boxes[0].ymin, boxes[0].ymax, boxes[0].severity) == (0, 1000, Severity.MED)


@pytest.mark.parametrize(
    "tag",
    [
        "<box label='no coords' severity='LOW' />",
        "<box label='nan' ymin='nan' xmin='1' ymax='2' xmax='3' />",
        "<box label='zero' ymin='10' xmin='10' ymax='10' xmax='90' />",
    ],
)
def test_invalid_tags_are_dropped(tag: str) -> None:
    text, boxes = run(["a", tag, "b"])
    assert boxes == [] and text == "ab"


def test_truncated_tag_at_eos_dropped_but_bare_lt_kept() -> None:
    assert run(["end <box label='x' ymin='1"]) == ("end ", [])
    assert run(["x <"]) == ("x <", [])
    assert run(["x <bo"]) == ("x <bo", [])


def test_runaway_tag_released_as_text() -> None:
    parser = StreamingBoxParser(max_tag_len=20)
    events = parser.feed("<box " + "a" * 50)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)).startswith("<box aaaa")
