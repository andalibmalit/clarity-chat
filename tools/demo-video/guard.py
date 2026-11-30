"""The demo video's text guard: the words that must never reach the video, and a check of
the files the stages write.

    uv run --no-project --python 3.12 tools/demo-video/guard.py

checks every text file in tools/demo-video/out/ (shots.json with its cards and narration,
the SRT, walkthrough.md) and exits 1 on a hit. scripts/demo_record.py runs the same check
over the page each second and after each action. The denylist is built at run time and
never written down: the user name, the home path, the hostname, git's user.name (and each
word of it) and user.email, the folder names under ~/git, plus local/demo-denylist.txt, the
owner's own terms, one a line (gitignored). Also any link key and any home path but
/Users/Shared. A hit names its kind only, never the word.
"""

from __future__ import annotations

import getpass  # noqa: F401 (stub)
import re
import socket  # noqa: F401 (stub)
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tools" / "demo-video" / "out"
LOCAL = REPO / "local" / "demo-denylist.txt"
SHORTEST = 4  # a shorter term matches ordinary words
KEY = re.compile(r"#key=[A-Za-z0-9_-]+")  # the link's secret, as qa_browser.KEY_TEXT
A_HOME = re.compile(r"/Users/(?!Shared(/|\b))[^/\s]+")
TEXT = (".json", ".srt", ".md", ".txt")


def git(key: str) -> str:
    done = subprocess.run(
        ["/usr/bin/git", "config", "--get", key], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def terms(home: Path | None = None, local: Path = LOCAL) -> dict[str, str]:
    """{term: its kind}, for the terms of at least SHORTEST characters."""
    return {}  # stub


def hits(text: str, denied: dict[str, str]) -> list[str]:
    """The kinds of what `text` holds: each term in any case, as a whole word."""
    return []  # stub


def check(folder: Path, denied: dict[str, str]) -> list[str]:
    """`FILE: kind` for each hit in the text files below `folder`."""
    return []  # stub


def main() -> int:
    found = check(OUT, terms())
    for line in found:
        print(f"guard: {line}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
