"""The demo video's text guard: the words that must never reach the video, and a check of
the files the stages write.

    uv run --no-project --python 3.12 tools/demo-video/guard.py

checks every text file in tools/demo-video/out/ (shots.json with its cards and narration,
the SRT, walkthrough.md) and exits 1 on a hit. scripts/demo_record.py runs the same check
over the page each second and after each action. The denylist is built at run time and
never written down. The user name, the home path, the hostname, the Mac's ComputerName and
LocalHostName, and git's user.name (and each word of it) and user.email match inside any
word, and the guard refuses to run when one comes back empty. The folder names under
~/git match only as a path part, leaving out those the checkout's top level also has. The
owner's own terms, in local/demo-denylist.txt one a line (gitignored), match inside any
word. Any link key and any home path but /Users/Shared are hits too. A hit names its kind
only, never the word, and the count each rule set aside is printed by kind.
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
TEXT = (".json", ".jsonl", ".srt", ".md", ".txt", ".yml")


class Refused(Exception):
    """A source of the denylist came back empty, so the guard won't run without it."""


def scutil(key: str) -> str:
    """macOS's ComputerName or LocalHostName."""
    done = subprocess.run(
        ["/usr/sbin/scutil", "--get", key], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def git(key: str) -> str:
    done = subprocess.run(
        ["/usr/bin/git", "config", "--get", key], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


@dataclass
class Denied:
    """The denylist by how each group matches, in any case: `anywhere` inside any word,
    `parts` only right after a `/`. `aside` counts the names each rule left out, as
    {(kind, why): count}."""

    anywhere: dict[str, str] = field(default_factory=dict)
    parts: dict[str, str] = field(default_factory=dict)
    aside: dict[tuple[str, str], int] = field(default_factory=dict)


def set_aside(denied: Denied) -> list[str]:
    """What the rules left out, by kind and count, never by name."""
    return [f"set aside {n} of {kind}: {why}" for (kind, why), n in sorted(denied.aside.items())]


def terms(home: Path | None = None, local: Path = LOCAL, checkout: Path = REPO) -> Denied:
    """The denylist. A folder name under ~/git counts only as a path part, and one the
    checkout's top level also has (logs, scripts) is set aside: it would match the demo's
    own paths. The owner's single private words, in local/demo-denylist.txt, match anywhere.
    Each rule's count is kept for set_aside()."""
    home = home or Path.home()
    denied = Denied()

    def add(group: dict[str, str], term: str, kind: str) -> None:
        if not term:
            return
        if len(term) < SHORTEST:
            why = f"shorter than {SHORTEST} characters"
            denied.aside[kind, why] = denied.aside.get((kind, why), 0) + 1
            return
        group.setdefault(term, kind)

    sources = {
        "the user name": [getpass.getuser()],
        "the home path": [str(home)],
        "the hostname": [socket.gethostname(), scutil("ComputerName"), scutil("LocalHostName")],
        "git's user.name": [git("user.name")],
        "git's user.email": [git("user.email")],
    }
    for kind, found in sources.items():
        if not all(term.strip() for term in found):
            raise Refused(f"{kind} came back empty, and the guard won't run without it")
    sources["the hostname"] += [host.removesuffix(".local") for host in sources["the hostname"]]
    sources["git's user.name"] += sources["git's user.name"][0].split()
    for kind, found in sources.items():
        for term in dict.fromkeys(found):
            add(denied.anywhere, term, kind)
    if (repos := home / "git").is_dir():
        kind = "a folder name under ~/git"
        own = {path.name.lower() for path in checkout.iterdir()}
        for folder in sorted(repos.iterdir()):
            why = None
            if folder.name == checkout.name:
                why = "the checkout's own name"
            elif folder.name.lower() in own:
                why = "the checkout's top level has them too"
            if why is None:
                add(denied.parts, folder.name, kind)
            else:
                denied.aside[kind, why] = denied.aside.get((kind, why), 0) + 1
    if local.is_file():
        for line in local.read_text(encoding="utf-8").splitlines():
            add(denied.anywhere, line.strip(), "a term in local/demo-denylist.txt")
    return denied


def hits(text: str, denied: Denied) -> list[str]:
    """The kinds of what `text` holds, each term in any case: `anywhere` inside any word,
    `parts` right after a `/`."""
    found = set()
    for group, before in ((denied.anywhere, ""), (denied.parts, "(?<=/)")):
        kinds = {term.lower(): kind for term, kind in group.items()}
        if not kinds:
            continue
        either = "|".join(re.escape(t) for t in sorted(kinds, key=len, reverse=True))
        for match in re.finditer(rf"{before}(?:{either})", text, re.IGNORECASE):
            found.add(kinds.get(match.group(0).lower(), "a denied term"))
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
    try:
        denied = terms()
    except Refused as e:
        print(f"guard: {e}", file=sys.stderr)
        return 2
    for line in set_aside(denied):
        print(f"guard: {line}", file=sys.stderr)
    found = check(OUT, denied)
    for line in found:
        print(f"guard: {line}", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
