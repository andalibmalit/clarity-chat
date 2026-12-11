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
import tomllib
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
REPLY_DONE = 'wait .reply.last .tb [data-action="details"]'  # its toolbar shows when it's done
SEND_READY = 'wait #send:not([disabled]):not([aria-disabled="true"])'
Step = str | tuple[str, str]  # a step line, or one and the label of the cut its wait is


def install_command(repo: Path = REPO) -> str:
    """Getting started's install line, quoted on the install card, never run here."""
    text = (repo / "docs" / "getting-started.md").read_text(encoding="utf-8")
    return next(line for line in text.splitlines() if "install.sh | sh" in line)


def profile_file(name: str) -> Path:
    """A profile the demo's root holds: the demo's own (tools/demo-video/root), else shipped."""
    own = HERE / "root" / "profiles" / f"{name}.toml"
    return own if own.is_file() else REPO / "profiles" / f"{name}.toml"


def page(name: str, *steps: Step) -> Shot:
    """A page shot. A step given with a label, `(line, "model start")`, is a marked cut."""
    lines = tuple(s if isinstance(s, str) else s[0] for s in steps)
    cuts = tuple((n, s[1]) for n, s in enumerate(steps) if not isinstance(s, str))
    return Shot(name=name, steps=lines, cuts=cuts)


def family(profile: str) -> str:
    """The picker's key for a profile's model: its family in shortlist.toml, else the model."""
    model = tomllib.loads(profile_file(profile).read_text(encoding="utf-8"))["model"]
    shortlist = tomllib.loads((REPO / "shortlist.toml").read_text(encoding="utf-8"))
    for entry in shortlist["models"]:
        if any(e["model"] == model for e in entry.get("entries", [])):
            return entry.get("family") or model
    return model


def pick(
    name: str, among: tuple[str, ...], cut: bool = True, first: bool = False
) -> tuple[Step, ...]:
    """Start a chat on profile `name` from the picker, `among` being the profiles the root
    holds then. A model with one profile starts it from its row; with more, the row opens
    its profiles. The intro shows once the model has started: that wait is the cut. On a
    chapter's `first` screen the page has opened the picker itself, and a click on its
    button would close it."""
    key = family(name)
    steps: list[Step] = [] if first else ["click #picker-button"]
    steps.append(f'click .pk-model[data-model="{key}"]')
    if sum(family(p) == key for p in among) > 1:
        steps.append(f'click .pk-p[data-profile="{name}"]')
    ready = f'wait .intro .pname:text-is("{name}")'
    steps.append((ready, "model start") if cut else ready)
    return tuple(steps)


def say(text: str) -> tuple[str, ...]:
    """Send `text` and wait for its reply. Send waits while a model starts; Stop shows from
    the press until the reply is drawn."""
    # The new reply, not an earlier one, only because app.js's write() shows Stop before its
    # first await: if it ever awaits first, `gone #stop` passes at once on the last reply.
    return ("click #message", f"type {text}", SEND_READY, "press Enter", "gone #stop", REPLY_DONE)


def pending(release: str) -> str:
    """The coverage row a docs change adds with its heading or command, until the release's
    close writes its shot or why it isn't shown."""
    return PENDING + release


def card(name: str, text: str = "") -> Shot:
    return Shot(name=name, card=text)


DETAILS = 'click .reply.last .tb [data-action="details"]'
SETTINGS = 'click .setbtn[data-action="settings"]'
CLOSE = 'click #panel [data-action="panel-close"]'  # Details, Settings or Branches

# Each chapter's profiles: the root holds these alone, so pick() reads them.
QUICK = ("gemma-4-e4b",)
EXACT = ("smol-chat", "smol-blank", "smol-text", "gemma-4-e4b", "gemma-4-e4b-think")
SETS = ("smol-chat",)
THREAD = ("gemma-4-e4b",)
VERSION = '.turn.user .msgbar .n > span[aria-hidden="true"]'  # "2 / 2": your message's versions
REPLIES = ("smol-chat", "smol-chat-hf")
REPLIES_OPEN = 'click .reply.last .tb [data-action="replies"]'  # the replies pop-out
STEER = ("smol-chat-hf", "writer-gemma")  # the first by name is the Steer view's target
USE_15 = '#compare [data-action="use-strength"][data-args="steering_scale 1.5"]'
BRIEF = ("brief-system", "brief-limit", "smol-chat-hf", "brief-vector")
SKY = "Why is the sky blue?"  # a message the pairs don't hold
# local/pairs/brief.toml, typed on the pairs page. brief-vector.toml holds the hash of the
# vector smol-chat-hf makes from it, so a change here needs that hash made again.
BRIEF_PAIRS = (
    'description = "Short, plain replies against long, ornate ones."',
    'author = "the demo"',
    'messages = ["How do I boil an egg?", "What should I pack for a day hike?"]',
    'openings = ["", "Well,"]',
    "[[systems]]",
    'positive = "You are an assistant. You reply in as few plain words as you can."',
    'negative = "You are an assistant. You reply at length, in rich and decorated language."',
    "[[systems]]",
    'positive = "You are a librarian. You keep every answer short and plain."',
    'negative = "You are a librarian. You make every answer long and elaborate."',
)
BLIND = ("brief-system", "brief-limit")
AROUND = ("smol-chat",)
DOCS = ("gemma-4-e4b",)
KITCHEN = "documents/kitchen-notes.md"  # each made up for the demo; README.md names them
BIRDS = "documents/wendle-river-birds.md"
WORDS = '.srow[data-setting="search_method"] [data-set="search_method words"]'
BRANCH_GO = '#panel ul[data-list="ends"] .go[data-switch]'  # Branches' "Show this reply"

CHAPTERS = (
    Chapter(
        "quick-start",
        "Quick start",
        GEMMA,
        QUICK,
        "Clarity set up with the one-command install, which fetches gemma-4-e4b.",
        (
            card("install", f"Install\n`{install_command()}`\nFrom the docs, not run here."),
            card("start", "Start Clarity\n`uv run clarity ui`"),
            page(
                "first-reply",
                *pick("gemma-4-e4b", QUICK, first=True),
                *say("In one sentence, what does a chat template do?"),
            ),
            page("details", DETAILS, "wait #panel-title", "sleep 3"),
            page("replay", "click #replay", "wait text=replayed 1×"),
        ),
    ),
    Chapter(
        "exactness",
        "What the model got",
        GEMMA + SMOL,
        EXACT,
        "gemma-4-e4b and SmolLM2 fetched.",
        (
            page(
                "template",
                *pick("smol-chat", EXACT, first=True),
                *say("Name three colours of the sea."),
                DETAILS,
                "wait #panel-title",
                "sleep 4",
            ),
            page(
                "token-ids",
                'click #panel button[data-pane="whitespace"]',
                "sleep 3",
                'click #panel button[data-pane="ids"]',
                "sleep 4",
            ),
            page("checks", "click #panel details.checks > summary", "sleep 4", CLOSE),
            page(
                "template-system",
                *pick("smol-blank", EXACT),
                *say("Name three colours of the sea."),
                DETAILS,
                "wait #panel-title",
                "sleep 4",
                CLOSE,
            ),
            page(
                "recommended",
                *pick("gemma-4-e4b", EXACT),
                SETTINGS,
                'wait .srow[data-setting="temperature"] .tag:text-is("model")',
                "sleep 4",
                CLOSE,
            ),
            page(
                "thinking",
                *pick("gemma-4-e4b-think", EXACT),
                *say("What is 17 times 23?"),
                "click .reply.last details.reasoning > summary",
                "sleep 4",
            ),
            page(
                "text-mode",
                *pick("smol-text", EXACT),
                *say("Name three colours of the sea."),
                DETAILS,
                "wait #panel-title",
                "sleep 4",
                CLOSE,
            ),
        ),
    ),
    Chapter(
        "settings",
        "Settings for this chat",
        SMOL,
        SETS,
        "SmolLM2 fetched.",
        (
            page(
                "change",
                *pick("smol-chat", SETS, first=True),
                *say("Write one line about rain."),
                SETTINGS,
                "wait #panel-title",
                "fill #set-temperature :: 1.2",
                "press Enter",
                'wait .srow[data-setting="temperature"].changed',
                "sleep 3",
            ),
            page(
                "refusal",
                "fill #set-top_p :: 1.5",
                "press Enter",
                'wait .srow[data-setting="top_p"] .refused:not([hidden])',
                "sleep 4",
            ),
            page(
                "changed-count",
                CLOSE,
                'wait .setbtn .ch:has-text("1 changed")',
                "sleep 2",
                *say("Write one line about snow."),
                "sleep 2",
            ),
            page(
                "resume",
                "click #clarity-button",
                "click #new-chat",
                'wait .intro .pname:text-is("smol-chat")',
                "click #chats-handle",
                "click #drawer .crow[data-resume]:not([aria-current])",
                "wait .resume .line",
                "sleep 4",
            ),
            page(
                "context-size",
                SETTINGS,
                "wait #panel-title",
                'click [data-set="ctx_size 4096"]',
                ('wait [data-set="ctx_size 4096"][aria-pressed="true"]', "model start"),
                "sleep 3",
            ),
            page(
                "does-not-fit",
                'click [data-set="ctx_size 16384"]',
                'wait .srow[data-setting="ctx_size"] .refused:not([hidden])',
                "sleep 4",
            ),
            page(
                "call-flags",
                "fill #set-max_tokens :: 8",
                "press Enter",
                'wait .srow[data-setting="max_tokens"].changed',
                CLOSE,
                *say("Tell me about the moon."),
                'wait .reply.last .facts [data-action="settings"]',
                "sleep 4",
            ),
        ),
    ),
    Chapter(
        "thread",
        "The thread",
        GEMMA,
        THREAD,
        "gemma-4-e4b fetched.",
        (
            page(
                "edit",
                *pick("gemma-4-e4b", THREAD, first=True),
                *say("Suggest a name for a grey cat."),
                'click .turn.user [data-action="edit"]',
                "fill #edit-text :: Suggest a name for a black cat.",
                'click .editbox button[type="submit"]',
                "gone #stop",
                REPLY_DONE,
                f'wait {VERSION}:text-is("2 / 2")',
                "sleep 3",
            ),
            page(
                "branches",
                "click #branches-button",
                f"wait {BRANCH_GO}",
                "sleep 3",
                f"click {BRANCH_GO}",
                f'wait {VERSION}:text-is("1 / 2")',
                "sleep 3",
                CLOSE,
            ),
            page(
                "marks-notes",
                'click .reply.last .bm[data-action="marks"]',
                'click .reply.last .pop [data-action="mark"]',
                "wait .reply.last .bm.marked",
                'click .reply.last .pop [data-action="note-edit"]',
                "fill .reply.last .pop [data-note] textarea :: First choice.",
                'click .reply.last .pop [data-note] button[type="submit"]',
                "wait .reply.last .bm.noted",
                "sleep 3",
                'click .reply.last .pop [data-action="pop-close"]',
            ),
            page(
                "title-menu",
                "click #title",
                'click #title-menu [data-action="rename"]',
                "fill #rename-text :: Cat names",
                "click #rename-save",
                'wait #title:has-text("Cat names")',
                "sleep 2",
            ),
            page(
                "chats-drawer",
                "click #chats-handle",
                "wait #drawer .crow",
                "sleep 3",
                'click #drawer [data-action="new"]',
                'wait .intro .pname:text-is("gemma-4-e4b")',
                "sleep 2",
            ),
        ),
    ),
    Chapter(
        "replies",
        "Several replies",
        SMOL,
        REPLIES,
        "SmolLM2 fetched, with its official weights for the Transformers profile.",
        (
            page(
                "regenerate",
                *pick("smol-chat", REPLIES, first=True),
                *say("Name a colour for a front door."),
                REPLIES_OPEN,
                "click #more-make",
                "gone #stop",
                REPLY_DONE,
                REPLIES_OPEN,
                'wait .listpop .lrow.cur .n:text-is("reply 4 of 4")',
                "sleep 4",
            ),
            page(
                "switch",
                "click .listpop .go[data-switch]",  # the first row not shown: reply 1
                "gone .listpop",  # the redraw comes after the click: reply 4's pop-out goes
                REPLIES_OPEN,  # then reply 1's
                'wait .listpop .lrow.cur .n:text-is("reply 1 of 4")',
                "sleep 3",
            ),
            page(
                "compare",
                'click .listpop [data-action="compare"]',
                "wait #compare-back",
                "sleep 6",
                "click #compare-back",
            ),
            page(
                "probabilities",
                *pick("smol-chat-hf", REPLIES),
                SETTINGS,
                "wait #panel-title",
                "fill #set-logprobs :: 5",
                "press Enter",
                'wait .srow[data-setting="logprobs"].changed',
                CLOSE,
                *say("Name a colour for a front door."),
                DETAILS,
                "wait #panel-title",
                'click #panel details.sec > summary:has-text("Probabilities")',
                "wait #thread .msg.shaded .tok",
                "sleep 5",
                CLOSE,
            ),
        ),
    ),
    Chapter(
        "documents",
        "Documents",
        GEMMA + ("bge-m3",),
        DOCS,
        "gemma-4-e4b and bge-m3 fetched; two made-up documents in the root.",
        (
            page(
                "attach",
                *pick("gemma-4-e4b", DOCS, first=True),
                f"upload #attach-file :: {KITCHEN}",
                "wait #attach-whole",
                'click #attach-body [data-action="attach-preview"]',
                "wait #attach-preview",
                "sleep 4",
                "click #attach-whole",
                'click #attach-body [data-action="attach-add"]',
                "gone #attach-title",
                "wait #chips .chip",
                "sleep 2",
                *say("In one sentence, why do these notes say to rest dough?"),
                "sleep 4",
            ),
            page(
                "search",
                f"upload #attach-file :: {BIRDS}",
                "wait #attach-search",
                "click #attach-search",
                "sleep 3",
                'click #attach-body [data-action="attach-add"]',
                "gone #attach-title",
                "wait #search-button",
                *say("Which bird digs its nest into the riverbank?"),
                'click .reply.last .found [data-action="found"]',
                "wait .reply.last .found .parts .part",
                "sleep 5",
            ),
            page(
                "words",
                SETTINGS,
                "wait #panel-title",
                f"click {WORDS}",
                f'wait {WORDS}[aria-pressed="true"]',
                CLOSE,
                *say("Which bird digs its nest into the riverbank?"),
                'click .reply.last .found [data-action="found"]',
                "wait .reply.last .found .parts .part",
                "sleep 5",
            ),
            page(
                "library",
                f"upload #attach-file :: {KITCHEN}",
                "wait #attach-search",
                "click #attach-search",
                'click #attach-body [data-action="attach-add"]',
                "gone #attach-title",
                "click #search-button",
                'wait #search-menu [data-action="search-toggle"][aria-checked="true"]',
                "sleep 5",
                "press Escape",
            ),
            card("placements"),
        ),
    ),
    Chapter(
        "steering",
        "Steering vectors",
        GEMMA + SMOL,
        STEER,
        "gemma-4-e4b and SmolLM2 fetched, with SmolLM2's official weights for the Transformers"
        " backend, which makes the vector on the CPU.",
        (
            page(
                "steer",
                "click #clarity-button",
                'click #clarity-menu [data-action="steer"]',
                "fill #steer-text :: Short, plain replies: a sentence or two, no lists.",
                'click [data-action="steer-drafter"][data-pick="writer-gemma"]',
                "click #steer-change > summary",
                "fill #steer-name :: plain",
                'wait #steer-go[aria-disabled="false"]',
                "sleep 3",
                "click #steer-go",
                (  # true from the make's start on, so a wait between checks can't miss it
                    'wait #steer-steps [data-step="make"]:not([data-state="waiting"])',
                    "model start, draft",
                ),
                ('wait .intro .pname:text-is("plain-smol-chat-hf")', "vector make, model start"),
                "sleep 3",
            ),
            page(
                "steered-facts",
                *say("Why do leaves change colour in autumn?"),
                'wait .reply.last .facts:has-text("steered ×1.0")',
                "sleep 4",
            ),
            page(
                "strength",
                SETTINGS,
                "wait #panel-title",
                'click .srow[data-setting="steering_scale"] [data-action="try-strengths"]',
                f"wait {USE_15}",  # its column's reply is written
                "gone #stop",  # and the sweep is back at the chat's strength
                "sleep 6",
                f"click {USE_15}",
                'wait #compare [data-action="save-strength"]',
                'click #compare [data-action="save-strength"]',
                "wait #keep-save",
                "sleep 3",
                "click #keep-save",
                'wait #compare:has-text("Saved to")',
                "sleep 3",
                "click #compare-back",
            ),
            page(
                "negative",
                SETTINGS,
                "wait #panel-title",
                "fill #set-steering_scale :: -1.0",
                "press Enter",
                'wait .srow[data-setting="steering_scale"].changed',
                CLOSE,
                *say("What makes a good name for a boat?"),
                'wait .reply.last .facts:has-text("steered ×-1.0")',
                "sleep 4",
            ),
        ),
    ),
    Chapter(
        "brief",
        "Three ways to make a reply brief",
        SMOL,
        BRIEF,
        "SmolLM2 fetched, with its official weights for the Transformers backend, which makes"
        " the vector on the CPU.",
        (
            page("system", *pick("brief-system", BRIEF, first=True), *say(SKY), "sleep 3"),
            page(
                "limit",
                *pick("brief-limit", BRIEF),
                *say(SKY),
                'wait .reply.last .facts:has-text("stopped at the token limit")',
                "sleep 4",
            ),
            page(
                "label",
                'click .reply.last .bm[data-action="marks"]',
                'click .reply.last .pop .ltog[data-label="cut_off"]',
                'wait .reply.last .pop .ltog[data-label="cut_off"][aria-pressed="true"]',
                "sleep 3",
                'click .reply.last .pop [data-action="pop-close"]',
            ),
            page(
                "pairs",
                "click #clarity-button",
                'click #clarity-menu [data-action="steer"]',
                "click #pairs-own > summary",
                "fill #pairs-name :: brief",
                "click #pairs-text",
                *(step for line in BRIEF_PAIRS for step in (f"type {line}", "press Enter")),
                'wait #pairs-save[aria-disabled="false"]',
                "click #pairs-save",
                'wait #pairs-said:has-text("local/pairs/brief.toml")',
                "wait #pairs-reads",
                "sleep 4",
            ),
            page(
                "vector",
                'click [data-action="pairs-profile"][data-reads="smol-chat-hf"]',
                'wait #pairs-make-button[aria-disabled="false"]',
                "click #pairs-make-button",
                ("wait #pairs-made", "vector make"),
                "sleep 5",
                "click #pairs-back",
            ),
            page("steered", *pick("brief-vector", BRIEF), *say(SKY), "sleep 3"),
        ),
    ),
    Chapter(
        "blind-test",
        "A blind test, a notebook and Inspect",
        SMOL,
        BLIND,
        "The brief chapter's profiles.",
        (
            card("run"),
            card("rate"),
            page(
                "notebook",
                *pick("brief-system", BLIND, first=True),
                *say(SKY),
                "click #title",
                'click #title-menu [data-action="export"]',
                'wait #export-title:has-text("Exported for a Python notebook")',
                "sleep 6",
                'click #export-sheet [data-action="export-close"]',
            ),
            card("inspect"),
        ),
    ),
    Chapter(
        "around",
        "Around the page",
        SMOL,
        AROUND,
        "SmolLM2 fetched.",
        (
            page(
                "keyboard",
                *pick("smol-chat", AROUND, first=True),
                "click #message",
                "type Name two birds:",
                "press Shift+Enter",
                "type one that sings, one that swims.",
                "sleep 2",
                SEND_READY,
                "press Enter",
                "gone #stop",
                REPLY_DONE,
                "sleep 3",
            ),
            page(
                "appearance",
                "click #clarity-button",
                'click #clarity-menu [data-action="appearance"]',
                "wait #appearance-title",
                'click #appearance input[value="sky"]',
                "sleep 3",
                'click #appearance input[value="space"]',
                "sleep 3",
                'click #appearance input[value="notebook"]',
                "sleep 2",
                'click #appearance [data-action="appearance-close"]',
            ),
            page(
                "about",
                "click #clarity-button",
                'click #clarity-menu [data-action="about"]',
                "wait #about-title",
                "sleep 5",
                "click #about-close",
            ),
            page(
                "quit",  # last: Clarity stops, and the recorder's own stop finds it stopped
                "click #clarity-button",
                'click #clarity-menu [data-action="quit"]',
                "wait #stopped-plain",  # "Clarity has stopped."
                "sleep 3",
            ),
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
    "guides: Chat with a thinking model": "exactness/thinking",
    "guides: Add a model": NOT_SHOWN + "a download; the docs show it",
    "guides: Fetch a gated model": NOT_SHOWN + "needs a Hugging Face account and token",
    "guides: Run and rate a blind test": "blind-test/run",
    "guides: Browse a run in Inspect's viewer": "blind-test/inspect",
    "guides: Score a run in Inspect": "blind-test/inspect",
    "guides: Attach a document": "documents/attach",
    "guides: Search your documents": "documents/search",
    "guides: Change a document": "documents/library",
    "guides: Compare meaning and words": "documents/words",
    "guides: Compare placements": "documents/placements",
    "guides: Follow branches": "thread/branches",
    "guides: Sample several replies": "replies/regenerate",
    "guides: Compare replies": "replies/compare",
    "guides: See a reply's token probabilities": "replies/probabilities",
    "guides: Take a conversation to a notebook": "blind-test/notebook",
    "guides: Resume a conversation": "settings/resume",
    "guides: Label replies after the fact": "blind-test/rate",
    "guides: Label replies with your own labels": "brief/label",
    "guides: Replay a call": "quick-start/replay",
    "guides: Script a chat": "around/cli",
    "guides: Use the Transformers backend": "replies/probabilities",
    "guides: Steer a model in one click": "steering/steer",
    "guides: Write pairs on the page": "brief/pairs",
    "guides: Make a steering vector": "brief/vector",
    "guides: Steer a chat with a vector": "steering/strength",
    "guides: Find a strength": "steering/strength",
    "guides: Keep a strength": "steering/strength",
    "guides: Change the context size or a server flag": "settings/context-size",
    "guides: Fix a chat that doesn't fit": "settings/does-not-fit",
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
    "command: clarity vector make": "brief/vector",
    "chat: /help": "around/cli",
    "chat: /say": "around/cli",
    "chat: /prompt": "quick-start/details",
    "chat: /probs": "replies/probabilities",
    "chat: /settings": "settings/change",
    "chat: /set": "settings/change",
    "chat: /regen": "replies/regenerate",
    "chat: /sweep": "steering/strength",
    "chat: /keep": "steering/strength",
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
    "chat: /pairs": "brief/pairs",
    "chat: /vector": "brief/vector",
    "chat: /steer": "steering/steer",
    "chat: /new": "thread/chats-drawer",
    "chat: /profile": "quick-start/first-reply",
    "chat: /state": "around/cli",
    "chat: /cancel": NOT_SHOWN
    + "a stopped reply's length depends on timing, and the recording compares token IDs",
    "chat: /quit": "around/quit",
    "chat: //text": "around/cli",
    "page: The page's routes": NOT_SHOWN + "the server's routes, not a part of the page",
    "page: Security and status codes": NOT_SHOWN + "the server's checks, not a part of the page",
    "page: The thread": "quick-start/first-reply",
    "page: The facts line": "brief/limit",
    "page: After a resume": "settings/resume",
    "page: Start the model again": NOT_SHOWN + "shows only after the model stops on its own",
    "page: The replies pop-out": "replies/switch",
    "page: The Compare view": "replies/compare",
    "page: The Details panel": "quick-start/details",
    "page: The Settings panel": "settings/change",
    "page: The Branches panel": "thread/branches",
    "page: The message box": "around/keyboard",
    "page: The picker": "quick-start/first-reply",
    "page: Attachments waiting for your next message": "documents/attach",
    "page: The attach sheet": "documents/attach",
    "page: The Chats drawer": "thread/chats-drawer",
    "page: The title menu": "thread/title-menu",
    "page: The export sheet": "blind-test/notebook",
    "page: Steer a model": "steering/steer",
    "page: The Clarity menu": "around/about",
    "page: Appearance": "around/appearance",
    "page: The keyboard": "around/keyboard",
    "page: Quit Clarity": "around/quit",
}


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


def doc_keys(repo: Path = REPO) -> list[str]:
    """Every key the coverage table must map, in the docs' order and without repeats: each
    heading of the guides, each command, each chat command and each page part (a `###`
    heading under The web interface)."""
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
    for line in section(reference, "The web interface"):
        if line.startswith("### "):
            keys.append("page: " + line[4:])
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
