"""The demo video's shot list: its chapters, the models each uses, the step lines the recorder
runs, the narration with a source for each sentence, and the coverage table.

    uv run --no-project --python 3.12 tools/demo-video/build.py

writes tools/demo-video/out/shots.json, which scripts/demo_record.py reads. Standard library
only, and Python 3.12, like the other tools here.

A shot is page steps (the QA driver's grammar: scripts/qa_browser.py) or a card (cards.py
draws its text). A page shot with no steps isn't written yet, and the recorder refuses its
chapter: steps are written against the shipped page at the release's close.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
NOT_SHOWN = "not shown: "  # a coverage row's value, then why
PENDING = "pending: "  # a row a docs change added before its shot: the recorder refuses it


@dataclass(frozen=True)
class Line:
    """One narration sentence. `source` is where its claim is checked: `settings:NAME` (a
    row of the settings table), `docs/FILE.md#ANCHOR` (a heading there), or `screen` for a
    sentence that only says what is on screen and teaches nothing."""

    text: str
    source: str


@dataclass(frozen=True)
class Shot:
    name: str
    steps: tuple[str, ...] = ()
    narration: tuple[Line, ...] = ()
    cuts: tuple[tuple[int, str], ...] = ()  # (step index, what its wait is): marked, not hidden
    card: str | None = None  # a card shot's text, title first ("" until written); no steps


@dataclass(frozen=True)
class Chapter:
    name: str
    title: str
    models: tuple[str, ...]
    profiles: tuple[str, ...]
    needs: str  # its prerequisites, said at its start: each chapter is its own clip
    shots: tuple[Shot, ...]


# The models the demo's root holds; scripts/demo_record.py fixes the same list in its code.
MODELS = ("gemma-4-e4b", "smollm2-135m-instruct", "bge-m3")
GEMMA = ("gemma-4-e4b",)
SMOL = ("smollm2-135m-instruct",)
REPLY_DONE = 'wait .tb [data-action="details"]'  # the last reply's toolbar shows when it's done


def install_command(repo: Path = REPO) -> str:
    """Getting started's install line, quoted on the install card, never run here."""
    text = (repo / "docs" / "getting-started.md").read_text(encoding="utf-8")
    return next(line for line in text.splitlines() if "install.sh | sh" in line)


def page(name: str, *steps: str, cuts: tuple[tuple[int, str], ...] = ()) -> Shot:
    return Shot(name=name, steps=steps, cuts=cuts)


def pending(release: str) -> str:
    """The coverage row a docs change adds with its heading or command, until the release's
    close writes its shot or why it isn't shown."""
    return PENDING + release


def card(name: str, text: str = "") -> Shot:
    return Shot(name=name, card=text)


CHAPTERS = (
    Chapter(
        "quick-start",
        "Quick start",
        GEMMA,
        ("gemma-4-e4b",),
        "Clarity set up with the one-command install, which fetches gemma-4-e4b.",
        (
            card("install", f"Install\n`{install_command()}`\nFrom the docs, not run here."),
            card("start", "Start Clarity\n`uv run clarity ui`"),
            page(
                "first-reply",
                "click #picker-button",
                'click [data-profile="gemma-4-e4b"]',
                'wait #send:not([aria-disabled="true"])',
                "click #message",
                "type In one sentence, what does a chat template do?",
                "press Enter",
                REPLY_DONE,
                cuts=((2, "model start"),),
            ),
            page("details", 'click .tb [data-action="details"]', "wait #panel-title", "sleep 3"),
            page("replay", "click #replay", "wait text=replayed 1×"),
        ),
    ),
    Chapter(
        "exactness",
        "What the model got",
        GEMMA + SMOL,
        ("gemma-4-e4b", "smol-chat", "smol-text"),
        "gemma-4-e4b and SmolLM2 fetched.",
        (
            page("template"),
            page("token-ids"),
            page("checks"),
            page("template-system"),
            page("recommended"),
            page("text-mode"),
            page("replay-differs"),
        ),
    ),
    Chapter(
        "settings",
        "Settings for this chat",
        GEMMA,
        ("gemma-4-e4b",),
        "gemma-4-e4b fetched.",
        (
            page("change"),
            page("refusal"),
            page("changed-count"),
            page("resume"),
            page("context-size"),
            page("does-not-fit"),
            page("call-flags"),
        ),
    ),
    Chapter(
        "thread",
        "The thread",
        GEMMA,
        ("gemma-4-e4b",),
        "gemma-4-e4b fetched; label sets in local/labels.toml.",
        (
            page("edit"),
            page("branches"),
            page("stop"),
            page("chats-drawer"),
            page("title-menu"),
            page("marks-notes"),
            page("label-sets"),
        ),
    ),
    Chapter(
        "replies",
        "Several replies",
        GEMMA + SMOL,
        ("gemma-4-e4b", "smol-chat-hf"),
        "gemma-4-e4b fetched; SmolLM2's official weights for the Transformers profile.",
        (page("regenerate"), page("switch"), page("compare"), page("probabilities")),
    ),
    Chapter(
        "documents",
        "Documents",
        GEMMA + ("bge-m3",),
        ("gemma-4-e4b",),
        "gemma-4-e4b and bge-m3 fetched; two public-domain texts in the root.",
        (page("attach"), page("library"), page("search"), page("placements")),
    ),
    Chapter(
        "steering",
        "Steering vectors",
        SMOL,
        ("smol-chat-hf", "smol-chat"),
        "SmolLM2's official weights; local/pairs/brief.toml.",
        (
            page("pairs-page"),
            page("make"),
            page("strength"),
            page("off"),
            page("negative"),
            page("steered-facts"),
        ),
    ),
    Chapter(
        "brief",
        "Three ways to make a reply brief",
        SMOL,
        ("brief-system", "brief-limit"),
        "The vector from the steering chapter.",
        (page("system"), page("limit"), page("vector"), page("label")),
    ),
    Chapter(
        "blind-test",
        "A blind test, a notebook and Inspect",
        SMOL,
        ("brief-system", "brief-limit"),
        "The brief chapter's profiles.",
        (card("run"), card("rate"), page("notebook"), card("inspect")),
    ),
    Chapter(
        "around",
        "Around the page",
        SMOL,
        ("smol-chat",),
        "SmolLM2 fetched.",
        (
            page("appearance"),
            page("about"),
            page("keyboard"),
            page("quit"),
            card("launcher"),
            card("cli"),
        ),
    ),
)

# Every key doc_keys finds maps to "CHAPTER/SHOT" or to NOT_SHOWN and why. A chat command
# maps to the shot whose control sends it; one with no control shows on the CLI card.
COVERAGE: dict[str, str] = {
    "guides: Choose a model": "quick-start/first-reply",
    "guides: Write a profile": "brief/system",
    "guides: Use another repo's chat template": NOT_SHOWN + "a profile key; the docs show it",
    "guides: Compare two setups": "brief/limit",
    "guides: Use a model's recommended settings": "exactness/recommended",
    "guides: Chat with a thinking model": pending("v0.5.0"),
    "guides: Add a model": NOT_SHOWN + "a download; the docs show it",
    "guides: Fetch a gated model": NOT_SHOWN + "needs a Hugging Face account and token",
    "guides: Run and rate a blind test": "blind-test/run",
    "guides: Browse a run in Inspect's viewer": "blind-test/inspect",
    "guides: Attach a document": "documents/attach",
    "guides: Search your documents": "documents/search",
    "guides: Change a document": "documents/library",
    "guides: Compare meaning and words": "documents/search",
    "guides: Compare placements": "documents/placements",
    "guides: Follow branches": "thread/branches",
    "guides: Sample several replies": "replies/regenerate",
    "guides: Compare replies": "replies/compare",
    "guides: See a reply's token probabilities": "replies/probabilities",
    "guides: Take a conversation to a notebook": "blind-test/notebook",
    "guides: Resume a conversation": "settings/resume",
    "guides: Label replies after the fact": "blind-test/rate",
    "guides: Label replies with your own labels": "thread/label-sets",
    "guides: Replay a call": "quick-start/replay",
    "guides: Script a chat": "around/cli",
    "guides: Use the Transformers backend": "replies/probabilities",
    "guides: Steer a model in one click": pending("v0.4.9"),
    "guides: Write pairs on the page": pending("v0.4.9"),
    "guides: Make a steering vector": "steering/make",
    "guides: Steer a chat with a vector": "steering/strength",
    "guides: Change the context size or a server flag": "settings/context-size",
    "guides: When the model doesn't fit": "settings/does-not-fit",
    "guides: Read your logs": "around/cli",
    "guides: Read activations from a logged call": NOT_SHOWN + "PyTorch code in a notebook",
    "guides: Troubleshooting": NOT_SHOWN + "entries for things that go wrong",
    "command: clarity chat": "around/cli",
    "command: clarity ui": "quick-start/start",
    "command: clarity chats": "around/cli",
    "command: clarity run": "blind-test/run",
    "command: clarity replay": "around/cli",
    "command: clarity mark": "blind-test/rate",
    "command: clarity note": "blind-test/rate",
    "command: clarity export": "blind-test/notebook",
    "command: clarity fetch": NOT_SHOWN + "a download; the install fetches gemma-4-e4b",
    "command: clarity setup": "quick-start/install",
    "command: clarity verify": "around/cli",
    "command: clarity document add": "documents/library",
    "command: clarity document list": "documents/library",
    "command: clarity document try": "around/cli",
    "command: clarity vector make": "steering/make",
    "chat: /help": "around/cli",
    "chat: /say": "around/cli",
    "chat: /prompt": "quick-start/details",
    "chat: /probs": "replies/probabilities",
    "chat: /settings": "settings/change",
    "chat: /set": "settings/change",
    "chat: /regen": "replies/regenerate",
    "chat: /sweep": pending("v0.5.2"),
    "chat: /keep": pending("v0.5.2"),
    "chat: /edit": "thread/edit",
    "chat: /attach": "documents/attach",
    "chat: /detach": "documents/attach",
    "chat: /search": "documents/search",
    "chat: /documents": "documents/library",
    "chat: /try": "around/cli",
    "chat: /undo": "around/cli",
    "chat: /history": "around/cli",
    "chat: /branches": "thread/branches",
    "chat: /compare": "replies/compare",
    "chat: /switch": "replies/switch",
    "chat: /mark": "thread/marks-notes",
    "chat: /unmark": "thread/marks-notes",
    "chat: /note": "thread/marks-notes",
    "chat: /replay": "quick-start/replay",
    "chat: /export": "blind-test/notebook",
    "chat: /resume": "settings/resume",
    "chat: /title": "thread/title-menu",
    "chat: /chats": "thread/chats-drawer",
    "chat: /profiles": "quick-start/first-reply",
    "chat: /pairs": pending("v0.4.9"),
    "chat: /vector": pending("v0.4.9"),
    "chat: /steer": pending("v0.4.9"),
    "chat: /new": "thread/chats-drawer",
    "chat: /profile": "quick-start/first-reply",
    "chat: /state": "around/cli",
    "chat: /cancel": "thread/stop",
    "chat: /quit": "around/quit",
    "chat: //text": "around/cli",
    "page: thread": "quick-start/first-reply",
    "page: The facts line": "brief/limit",
    "page: picker": "quick-start/first-reply",
    "page: about": "around/about",
    "page: replies": "replies/switch",
    "page: settings": "settings/change",
    "page: details": "quick-start/details",
    "page: branches": "thread/branches",
    "page: chats": "thread/chats-drawer",
    "page: After a resume": "settings/resume",
    "page: The title menu": "thread/title-menu",
    "page: export": "blind-test/notebook",
    "page: attach": "documents/attach",
    "page: pending": "documents/attach",
    "page: Start the model again": NOT_SHOWN + "shows only after the model stops on its own",
    "page: compare": "replies/compare",
    "page: pairs": pending("v0.4.9"),
    "page: Appearance": "around/appearance",
    "page: The keyboard": "around/keyboard",
    "page: The message box": "around/keyboard",
    "page: Quit Clarity": "around/quit",
}


def profile_file(name: str) -> Path:
    """A profile the demo's root holds: the demo's own (tools/demo-video/root), else shipped."""
    own = HERE / "root" / "profiles" / f"{name}.toml"
    return own if own.is_file() else REPO / "profiles" / f"{name}.toml"


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to -."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def prose(lines: list[str]) -> list[str]:
    """`lines` without fenced code blocks."""
    kept, fenced = [], False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced:
            kept.append(line)
    return kept


def section(lines: list[str], heading: str) -> list[str]:
    """The lines under `## heading`, up to the next `## `."""
    start = lines.index(f"## {heading}") + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def headings(path: Path) -> list[str]:
    lines = prose(path.read_text(encoding="utf-8").splitlines())
    return [m.group(2) for line in lines if (m := re.match(r"(##|###) (.+)", line))]


def first_code(row: str) -> str:
    return row.split("`")[1]


def part_name(text: str) -> str:
    """A page part's key: its code name, a quoted name whole, else its first three words up to
    any punctuation, with a trailing small word dropped."""
    if text.startswith("`"):
        return re.split(r"[?\[`]", text[1:])[0]
    if text.startswith('"'):
        return text[1:].split('"')[0]
    words = re.split(r"[:,(]", text)[0].split()[:3]
    while words and words[-1] in {"a", "in", "of", "the", "to", "under"}:
        words.pop()
    return " ".join(words)


def doc_keys(repo: Path = REPO) -> list[str]:
    """Every key the coverage table must map, in the docs' order and without repeats: each
    heading of the guides, each command, each chat command and each page part."""
    keys = [f"guides: {h}" for h in headings(repo / "docs" / "guides.md")]
    reference = prose((repo / "docs" / "reference.md").read_text(encoding="utf-8").splitlines())
    for row in section(reference, "Commands"):
        if row.startswith("| `clarity "):
            words = first_code(row).split()[1:]
            command = []
            for word in words:
                if not re.fullmatch(r"[a-z]+", word):
                    break
                command.append(word)
            keys.append("command: clarity " + " ".join(command))
    for row in section(reference, "Chat commands"):
        if row.startswith("| `/"):
            keys.append("chat: " + first_code(row).split()[0])
    web = section(reference, "The web interface")
    first = next(i for i, line in enumerate(web) if line.startswith("- "))
    for line in web[first:]:
        if line.startswith("- "):
            keys.append("page: " + part_name(line[2:]))
        elif line.strip() and not line.startswith("|"):
            keys.append("page: " + part_name(line))
    return list(dict.fromkeys(keys))


def unsourced(chapters: tuple[Chapter, ...], settings: set[str], repo: Path = REPO) -> list[str]:
    """Each narration line whose source is missing or names nothing: `settings` is the
    settings table's rows, which the test reads from Clarity."""
    found = []
    anchors: dict[str, set[str]] = {}
    for c in chapters:
        for s in c.shots:
            for line in s.narration:
                where, source = f"{c.name}/{s.name}: {line.text!r}", line.source
                if not source:
                    found.append(f"{where} has no source")
                elif source.startswith("settings:"):
                    if source.removeprefix("settings:") not in settings:
                        found.append(f"{where} names {source}, not a row of the settings table")
                elif source != "screen":
                    file, _, anchor = source.partition("#")
                    path = repo / file
                    if file not in anchors:
                        ok = file.startswith("docs/") and file.endswith(".md") and path.is_file()
                        anchors[file] = {slug(h) for h in headings(path)} if ok else set()
                    if anchor not in anchors[file]:
                        found.append(f"{where} names {source}, not a heading there")
    return found


def targets() -> set[str]:
    return {f"{c.name}/{s.name}" for c in CHAPTERS for s in c.shots}


def unmapped(repo: Path = REPO) -> list[str]:
    return [key for key in doc_keys(repo) if key not in COVERAGE]


def stale(repo: Path = REPO) -> list[str]:
    keys = set(doc_keys(repo))
    return [key for key in COVERAGE if key not in keys]


def marked(value: str, marker: str) -> str:
    """What follows a NOT_SHOWN or PENDING marker, or "" for another value."""
    return value[len(marker) :].strip() if value.startswith(marker) else ""


def bad_targets() -> list[str]:
    """Rows that map to neither a shot, a reason nor a release that will write one."""
    shots = targets()
    return [
        f"{key} -> {value}"
        for key, value in COVERAGE.items()
        if value not in shots and not marked(value, NOT_SHOWN) and not marked(value, PENDING)
    ]


def pending_rows() -> dict[str, str]:
    """Each pending docs key and the release whose close writes its shot."""
    return {key: marked(v, PENDING) for key, v in COVERAGE.items() if marked(v, PENDING)}


def shots_json(chapters: tuple[Chapter, ...] = CHAPTERS) -> dict[str, Any]:
    """What the recorder and the other tools read: plain lists and strings."""
    out = []
    for c in chapters:
        shots = [
            {
                "name": s.name,
                "steps": list(s.steps),
                "cuts": {str(n): label for n, label in s.cuts},
                "narration": [asdict(line) for line in s.narration],
                **({"card": s.card} if s.card is not None else {}),
            }
            for s in c.shots
        ]
        out.append({**asdict(c), "models": list(c.models), "profiles": list(c.profiles)})
        out[-1]["shots"] = shots
    return {"chapters": out, "pending": pending_rows()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shots.json").write_text(json.dumps(shots_json(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
