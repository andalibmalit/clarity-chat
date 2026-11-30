"""The demo video's assembly: each chapter's take, cards and voice as one mp4 with its SRT,
then the full video with a chapter mark for each.

    uv run --no-project --python 3.12 --with pillow==11.3.0 \\
        tools/demo-video/assemble.py [CHAPTER ...]

reads the takes in /Users/Shared/clarity-demo/takes/CHAPTER/ (frames.jsonl, events.jsonl and
the frames), out/cards/ and out/voice/, and writes out/video/. ffmpeg keeps no metadata
(`-map_metadata -1`, bitexact), and ffprobe checks each file before it counts.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"
TAKES = Path("/Users/Shared/clarity-demo/takes")
FFMPEG, FFPROBE = Path.home() / "homebrew/bin/ffmpeg", Path.home() / "homebrew/bin/ffprobe"

TITLE_SECONDS, CUT_SECONDS, CARD_SECONDS = 3.0, 2.5, 3.0
LEAD, GAP, TAIL = 0.5, 0.4, 0.5  # silence before a shot's first line, between lines, after
TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}

Caption = tuple[float, float, str]


@dataclass(frozen=True)
class Still:
    path: Path
    seconds: float


@dataclass
class Plan:
    stills: list[Still] = field(default_factory=list)
    voice: list[tuple[Path, float]] = field(default_factory=list)
    captions: list[Caption] = field(default_factory=list)
    cut_cards: list[tuple[str, Path]] = field(default_factory=list)
    seconds: float = 0.0


def page_stills(
    frames: list[tuple[float, Path]],
    start: float,
    end: float,
    cuts: list[tuple[float, float, Path]],
) -> list[Still]:
    return []


def chapter_plan(
    chapter: dict[str, Any],
    frames: list[tuple[float, Path]],
    events: list[dict[str, Any]],
    durations: dict[str, float],
    cards: Path,
    voice: Path,
) -> Plan:
    return Plan()


def ffconcat(stills: list[Still]) -> str:
    return ""


def encode(listing: Path, voice: list[tuple[Path, float]], out: Path) -> list[str]:
    return [""]


def srt(captions: list[Caption]) -> str:
    return ""


def probe_problems(probe: dict[str, Any], seconds: float) -> list[str]:
    return ["stub"]


def ffmetadata(chapters: list[tuple[str, float]]) -> str:
    return ""


def shifted(captions: list[Caption], by: float) -> list[Caption]:
    return []


def run(command: list[str]) -> str:
    return ""


def main(argv: list[str]) -> int:
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
