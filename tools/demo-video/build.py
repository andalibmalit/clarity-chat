"""The demo video's shot list: its chapters, the models each uses, the step lines the recorder
runs, the narration with a source for each teaching sentence, and the coverage table.

    uv run --no-project --python 3.12 tools/demo-video/build.py

writes tools/demo-video/out/shots.json, which scripts/demo_record.py reads. Standard library
only, and Python 3.12, like the other tools here (notes/plans/demo-video.md, "Pipeline").
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tools" / "demo-video" / "out"


@dataclass(frozen=True)
class Line:
    """One narration sentence. `source` is where a teaching sentence's claim is checked."""

    text: str
    source: str


@dataclass(frozen=True)
class Shot:
    name: str
    steps: tuple[str, ...]
    narration: tuple[Line, ...] = ()
    cuts: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class Chapter:
    name: str
    title: str
    models: tuple[str, ...]
    profiles: tuple[str, ...]
    needs: str
    shots: tuple[Shot, ...]


MODELS: tuple[str, ...] = ()
CHAPTERS: tuple[Chapter, ...] = ()
COVERAGE: dict[str, str] = {}


def profile_file(name: str) -> Path:
    return Path()


def slug(heading: str) -> str:
    return heading


def doc_keys(repo: Path = REPO) -> list[str]:
    return []


def unsourced(chapters: tuple[Chapter, ...], settings: set[str], repo: Path = REPO) -> list[str]:
    return []


def unmapped(repo: Path = REPO) -> list[str]:
    return []


def stale(repo: Path = REPO) -> list[str]:
    return []


def bad_targets() -> list[str]:
    return []


def shots_json(chapters: tuple[Chapter, ...] = CHAPTERS) -> dict[str, Any]:
    return {}


def main() -> int:
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
