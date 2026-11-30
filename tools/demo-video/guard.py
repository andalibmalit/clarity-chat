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

import getpass
import re
import socket
import subprocess
import sys
from dataclasses import dataclass, field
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


@dataclass
class Denied:
    """The denylist by how each group matches, in any case: `words` as whole words,
    `anywhere` inside any word, `parts` only right after a `/`. `aside` counts the names
    each rule left out, as {(kind, why): count}."""

    words: dict[str, str] = field(default_factory=dict)
    anywhere: dict[str, str] = field(default_factory=dict)
    parts: dict[str, str] = field(default_factory=dict)
    aside: dict[tuple[str, str], int] = field(default_factory=dict)


def set_aside(denied: Denied) -> list[str]:
    """What the rules left out, by kind and count, never by name."""
    return []  # stub


def terms(home: Path | None = None, local: Path = LOCAL, checkout: Path = REPO) -> Denied:
    """The denylist, from the terms of at least SHORTEST characters."""
    home = home or Path.home()
    host, name = socket.gethostname(), git("user.name")
    found = {getpass.getuser(): "the user name", str(home): "the home path"}
    found |= {host: "the hostname", host.removesuffix(".local"): "the hostname"}
    found |= dict.fromkeys([name, *name.split()], "git's user.name")
    found[git("user.email")] = "git's user.email"
    if (repos := home / "git").is_dir():
        for folder in repos.iterdir():
            if folder.name != REPO.name:
                found.setdefault(folder.name, "a folder name under ~/git")
    if local.is_file():
        for line in local.read_text(encoding="utf-8").splitlines():
            found.setdefault(line.strip(), "a term in local/demo-denylist.txt")
    return Denied(words={term: kind for term, kind in found.items() if len(term) >= SHORTEST})


def hits(text: str, denied: Denied) -> list[str]:
    """The kinds of what `text` holds: each term in any case, as a whole word."""
    kinds = {term.lower(): kind for term, kind in denied.words.items()}
    found = set()
    if kinds:
        words = "|".join(re.escape(t) for t in sorted(kinds, key=len, reverse=True))
        for match in re.finditer(rf"(?<!\w)(?:{words})(?!\w)", text, re.IGNORECASE):
            found.add(kinds[match.group(0).lower()])
    if KEY.search(text):
        found.add("a link key")
    if A_HOME.search(text):
        found.add("a home path")
    return sorted(found)


def check(folder: Path, denied: Denied) -> list[str]:
    """`FILE: kind` for each hit in the text files below `folder`."""
    return [
        f"{path.relative_to(folder)}: {kind}"
        for path in sorted(folder.rglob("*"))
        if path.suffix in TEXT and path.is_file()
        for kind in hits(path.read_text(encoding="utf-8"), denied)
    ]


def main() -> int:
    found = check(OUT, terms())
    for line in found:
        print(f"guard: {line}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
