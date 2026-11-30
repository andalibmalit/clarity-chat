"""The demo video's voice: each narration line in shots.json as a wav file, in Kokoro's
`am_michael` voice at speed 1.0, with the line's duration for the assembler.

    uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 \\
        tools/demo-video/tts.py [CHAPTER ...]

writes tools/demo-video/out/voice/CHAPTER/SHOT-N.wav and durations.json. Kokoro's files come
from one pinned snapshot in the Hugging Face cache, and nothing here downloads: fetching them
and spaCy's `en_core_web_sm` are owner steps. The captions keep the written text; only the
voice reads the spoken form.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"

REPO_ID = "hexgrad/Kokoro-82M"
REVISION = ""  # the snapshot the owner fetched; set at the pilot
VOICE, SPEED, RATE = "am_michael", 1.0, 24_000
FILES = ("config.json", "kokoro-v1_0.pth", f"voices/{VOICE}.pt")


def spoken(text: str) -> str:
    return ""


def ready(revision: str, cache: Path, find_spec: Callable[[str], Any]) -> dict[str, Path]:
    return {}


def files() -> dict[str, Path]:
    return {}


def jobs(chapter: dict[str, Any]) -> list[tuple[str, str]]:
    return []


def speak(texts: list[str], files: dict[str, Path]) -> list[Any]:
    return []


def write_wav(path: Path, audio: Any) -> None:
    pass


def main(argv: list[str]) -> int:
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
