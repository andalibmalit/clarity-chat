"""The demo video's cards: a title card for each chapter, the card shots in shots.json, and
the cut cards the assembler asks for, drawn in the page's own IBM Plex fonts.

    uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/cards.py [CHAPTER ...]

writes tools/demo-video/out/cards/CHAPTER/SHOT.png at the recorder's viewport size. A card's
first line is its title; a line in backticks is code, in the mono font; a blank line starts a
paragraph. Pillow is imported only to draw, so the tests read the layout without it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"

WIDTH, HEIGHT, MARGIN = 1280, 900, 96  # the recorder's viewport, so cards and frames match
GAP = 24  # between paragraphs
FONT_DIR = REPO / "src" / "clarity_chat" / "web_static" / "fonts"
SIZES = {"title": (48, 64), "text": (30, 44), "code": (26, 38)}  # font size, line height
FONTS = {
    "title": (FONT_DIR / "ibm-plex-sans" / "IBMPlexSans-SemiBold.woff2", SIZES["title"][0]),
    "text": (FONT_DIR / "ibm-plex-sans" / "IBMPlexSans-Regular.woff2", SIZES["text"][0]),
    "code": (FONT_DIR / "ibm-plex-mono" / "IBMPlexMono-Regular.woff2", SIZES["code"][0]),
}
# The page's light theme (clarity-ds.css's --paper, --ink and --muted), in sRGB.
COLOURS = {"paper": "#f8f3e6", "ink": "#0e1218", "muted": "#4f565e"}
INK = {"title": "ink", "text": "muted", "code": "ink"}

Measure = Callable[[str, str], float]  # (text, font kind) -> width in pixels


@dataclass(frozen=True)
class Placed:
    text: str
    font: str
    x: int
    y: int
    colour: str


def parse(text: str) -> list[tuple[str, str]]:
    return []


def wrap(text: str, font: str, width: int, measure: Measure) -> list[str]:
    return []


def layout(
    text: str, measure: Measure, width: int = WIDTH, height: int = HEIGHT, margin: int = MARGIN
) -> list[Placed]:
    return []


def title_text(title: str, commit: str, dirty: bool) -> str:
    return ""


def cut_text(label: str, seconds: float) -> str:
    return ""


def load_fonts(image_font: Any) -> dict[str, Any]:
    return dict.fromkeys(FONTS)


def commit() -> tuple[str, bool]:
    return "", False


def render(text: str, path: Path) -> None:
    pass


def main(argv: list[str]) -> int:
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
