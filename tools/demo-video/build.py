"""The demo video's shot list: its chapters, the models each uses, the step lines the recorder
runs, the narration with a source for each sentence, and the coverage table.

    uv run --no-project --python 3.12 tools/demo-video/build.py

writes tools/demo-video/out/shots.json, which scripts/demo_record.py reads. Standard library
only, and Python 3.12, like the other tools here. shots.json records the sha256 of this file
and of each file the steps were made from, and the recorder refuses it once one has changed.

A shot is page steps (the QA driver's grammar: scripts/qa_browser.py) or a card (cards.py
draws its text). A page shot with no steps isn't written yet, and the recorder refuses its
chapter: steps are written against the shipped page at the release's close. A chapter's
setup lines run before its pages, in `demo_record.py setup`; a setup card quotes what its
command printed there.
"""

from __future__ import annotations

import hashlib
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
# What the steps were made from: each file's path in the checkout and its sha256, or None for
# one looked for and not found. Filled as the chapters are built, at import.
INPUTS: dict[str, str | None] = {}


def read_input(path: Path) -> str:
    """The text of `path`, a file of the checkout, recorded in INPUTS."""
    data = path.read_bytes()
    INPUTS[path.relative_to(REPO).as_posix()] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8")


@dataclass(frozen=True)
class Line:
    """One narration sentence. `source` is where its claim is checked: `settings:NAME` (a
    row of the settings table), `docs/FILE.md#ANCHOR` (a heading there), or `screen` for a
    sentence that only says what is on screen and teaches nothing. `cue` names the step it
    plays from, a Cue among its shot's steps; None plays it from the shot's start."""

    text: str
    source: str
    cue: str | None = None


@dataclass(frozen=True)
class Shot:
    name: str
    steps: tuple[str, ...] = ()
    narration: tuple[Line, ...] = ()
    cuts: tuple[tuple[int, str], ...] = ()  # (step index, what its wait is): marked, not hidden
    card: str | None = None  # a card shot's text, title first ("" until written); no steps
    cues: tuple[tuple[str, int], ...] = ()  # (name, index of the step it names)
    setup: str | None = None  # a card's: the setup command whose output cards.py quotes


@dataclass(frozen=True)
class Cue:
    """Among a page shot's steps, a name for the step after it, which a narration line can
    play from. The assembler holds the page 0.3 s after that step starts (or as it is when
    the next step or a cut comes, if sooner) until the lines before it end, so a line plays
    over the screen it describes: for a line about a result, cue the pause after the wait
    for it. A cue no line names holds the frame before its step: on a step that closes a
    panel, it keeps the panel up until the lines about it end. Not a step: the recorder
    never sees it."""

    name: str


@dataclass(frozen=True)
class Chapter:
    name: str
    title: str
    models: tuple[str, ...]
    profiles: tuple[str, ...]
    needs: str  # its prerequisites, said at its start: each chapter is its own clip
    shots: tuple[Shot, ...]
    # Chat commands the recorder runs before the page, for files that take longer to make
    # than a take allows: /vector make NAME PROFILE and /track NAME PROFILE only.
    setup: tuple[str, ...] = ()


# The models the demo's root holds; scripts/demo_record.py fixes the same list in its code.
MODELS = ("gemma-4-e4b", "smollm2-135m-instruct", "bge-m3")
GEMMA = ("gemma-4-e4b",)
# Read in place from the Hugging Face cache, not copied to the root: a chapter that needs
# the Transformers backend on Gemma names these. scripts/demo_record.py fixes the same list.
OFFICIAL = ("gemma-4-e4b-official",)
# A profile a chapter's setup writes, which has no file here to read: its model.
WRITTEN = {"brief-gemma-4-e4b-official-tracked": "gemma-4-e4b-official"}
SMOL = ("smollm2-135m-instruct",)
REPLY_DONE = 'wait .reply.last .tb [data-action="details"]'  # its toolbar shows when it's done
SEND_READY = 'wait #send:not([disabled]):not([aria-disabled="true"])'
Step = str | tuple[str, str]  # a step line, or one and the label of the cut its wait is


def install_command(repo: Path = REPO) -> str:
    """Getting started's install line, quoted on the install card, never run here."""
    text = read_input(repo / "docs" / "getting-started.md")
    return next(line for line in text.splitlines() if "install.sh | sh" in line)


def profile_file(name: str) -> Path:
    """A profile the demo's root holds: the demo's own (tools/demo-video/root), else shipped."""
    own = HERE / "root" / "profiles" / f"{name}.toml"
    if own.is_file():
        return own
    INPUTS.setdefault(own.relative_to(REPO).as_posix(), None)  # one added later shadows it
    return REPO / "profiles" / f"{name}.toml"


def page(name: str, *steps: Step | Cue, narration: tuple[Line, ...] = ()) -> Shot:
    """A page shot. A step given with a label, `(line, "model start")`, is a marked cut; a
    Cue names the step after it."""
    lines: list[str] = []
    cuts: list[tuple[int, str]] = []
    cues: dict[str, int] = {}
    for s in steps:
        if isinstance(s, Cue):
            if s.name in cues:
                raise ValueError(f"{name}: cue {s.name!r} is named twice")
            cues[s.name] = len(lines)
        elif isinstance(s, str):
            lines.append(s)
        else:
            cuts.append((len(lines), s[1]))
            lines.append(s[0])
    if after := [c for c, n in cues.items() if n == len(lines)]:
        raise ValueError(f"{name}: cue {after[0]!r} has no step after it")
    return Shot(
        name=name, steps=tuple(lines), narration=narration, cuts=tuple(cuts),
        cues=tuple(cues.items()),
    )  # fmt: skip


def family(profile: str) -> str:
    """The picker's key for a profile's model: its family in shortlist.toml, else the model."""
    if profile in WRITTEN:
        model = WRITTEN[profile]
    else:
        model = tomllib.loads(read_input(profile_file(profile)))["model"]
    shortlist = tomllib.loads(read_input(REPO / "shortlist.toml"))
    for entry in shortlist["models"]:
        if any(e["model"] == model for e in entry.get("entries", [])):
            return entry.get("family") or model
    return model


def pick(
    name: str,
    among: tuple[str, ...],
    cut: bool = True,
    first: bool = False,
    cue: str | None = None,
) -> tuple[Step | Cue, ...]:
    """Start a chat on profile `name` from the picker, `among` being the profiles the root
    holds then. A model with one profile starts it from its row; with more, the row opens
    its profiles. The intro shows once the model has started: that wait is the cut. On a
    chapter's `first` screen the page has opened the picker itself, and a click on its
    button would close it. A `cue` names that wait."""
    key = family(name)
    steps: list[Step | Cue] = [] if first else ["click #picker-button"]
    steps.append(f'click .pk-model[data-model="{key}"]')
    if sum(family(p) == key for p in among) > 1:
        steps.append(f'click .pk-p[data-profile="{name}"]')
    ready = f'wait .intro .pname:text-is("{name}")'
    if cue:
        steps.append(Cue(cue))
    steps.append((ready, "model start") if cut else ready)
    return tuple(steps)


def say(text: str, cue: str | None = None) -> tuple[Step | Cue, ...]:
    """Send `text` and wait for its reply. Send waits while a model starts; Stop shows from
    the press until the reply is drawn. A `cue` names the press of Enter."""
    # The new reply, not an earlier one, only because app.js's write() shows Stop before its
    # first await: if it ever awaits first, `gone #stop` passes at once on the last reply.
    send = (Cue(cue),) if cue else ()
    return ("click #message", f"type {text}", SEND_READY, *send, "press Enter", "gone #stop",
            REPLY_DONE)  # fmt: skip


def pending(release: str) -> str:
    """The coverage row a docs change adds with its heading or command, until the release's
    close writes its shot or why it isn't shown."""
    return PENDING + release


def card(name: str, text: str = "", narration: tuple[Line, ...] = ()) -> Shot:
    return Shot(name=name, narration=narration, card=text)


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
BLIND = ("brief-system", "brief-vector")  # one max_tokens, as clarity run requires
TRACK_PROFILES = ("gemma-4-e4b-official",)
TRACKED = "brief-gemma-4-e4b-official-tracked"  # the track chapter's setup writes it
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
            card(
                "install",
                f"Install\n`{install_command()}`\nFrom the docs, not run here.",
                narration=(
                    Line(
                        "On a Mac with Apple silicon, Getting started gives one command that "
                        "installs Clarity, sets it up and opens it in your browser.",
                        "docs/getting-started.md#install-with-one-command",
                    ),
                    Line("This video quotes it, and doesn't run it.", "screen"),
                ),
            ),
            card(
                "start",
                "Start Clarity\n`uv run clarity ui`",
                narration=(
                    Line(
                        "After that, clarity ui starts Clarity and opens the page in your browser.",
                        "docs/getting-started.md#chat-in-the-browser",
                    ),
                ),
            ),
            page(
                "first-reply",
                *pick("gemma-4-e4b", QUICK, first=True, cue="started"),
                *say("In one sentence, what does a chat template do?", cue="send"),
                narration=(
                    Line("Pick a model, and the chat opens once the model has started.", "screen"),
                    Line(
                        "The video cuts that wait, and marks the cut on screen.",
                        "screen",
                        cue="started",
                    ),
                    Line(
                        "Here, Gemma 4 E4B answers a question about chat templates.",
                        "screen",
                        cue="send",
                    ),
                ),
            ),
            page(
                "details",
                DETAILS,
                "wait #panel-title",
                Cue("open"),
                "sleep 3",
                narration=(
                    Line(
                        "Details, under each reply, shows what the model got, with the text the "
                        "chat template wrote highlighted.",
                        "docs/reference.md#the-details-panel",
                    ),
                    Line(
                        "This prompt is 20 tokens, and it starts with the start token, BOS.",
                        "screen",
                        cue="open",
                    ),
                    Line(
                        "After each call, Clarity checks that the server read the tokens and "
                        "settings it was sent; here, all checks passed.",
                        "docs/reference.md#call-flags",
                        cue="open",
                    ),
                ),
            ),
            page(
                "replay",
                "click #replay",
                "wait text=replayed 1×",
                Cue("replayed"),
                "sleep 2",
                narration=(
                    Line(
                        "Replay sends the logged call again, with the same token IDs and settings.",
                        "docs/guides.md#replay-a-call",
                    ),
                    Line(
                        "Identical means the same output token IDs and the same stop type.",
                        "docs/guides.md#replay-a-call",
                        cue="replayed",
                    ),
                    Line(
                        "On the same machine and build, the same call gives the same reply: "
                        "Clarity sends every call's seed, even a random one, and logs it.",
                        "docs/design.md#determinism-and-replay",
                        cue="replayed",
                    ),
                ),
            ),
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
                Cue("open"),
                "sleep 4",
                narration=(
                    Line(
                        "This chapter mostly uses SmolLM2, the test model: tiny and fast, and its "
                        "replies are rough.",
                        "screen",
                    ),
                    Line(
                        "Details shows the prompt as text first, with what the chat template or "
                        "the profile wrote highlighted.",
                        "docs/reference.md#the-details-panel",
                        cue="open",
                    ),
                    Line(
                        "This reply stopped at the token limit, 128 tokens, and the line under it "
                        "says so.",
                        "docs/reference.md#the-facts-line",
                        cue="open",
                    ),
                ),
            ),
            page(
                "token-ids",
                'click #panel button[data-pane="whitespace"]',
                "sleep 3",
                'click #panel button[data-pane="ids"]',
                Cue("ids"),
                "sleep 4",
                narration=(
                    Line("Whitespace shows each line end.", "docs/reference.md#the-details-panel"),
                    Line(
                        "Token IDs shows the numbers the model got.",
                        "docs/reference.md#the-details-panel",
                        cue="ids",
                    ),
                    Line(
                        "Clarity makes them itself, with the model's own tokenizer, so no server "
                        "applies a template or tokenizes.",
                        "docs/design.md#the-prompt",
                        cue="ids",
                    ),
                ),
            ),
            page(
                "checks",
                "click #panel details.checks > summary",
                Cue("checks"),
                "sleep 4",
                # A click on the row does nothing but scroll it into view: it's below the fold.
                'click #panel ul.checks li:has-text("prompt_echo")',
                Cue("echo"),
                "sleep 2",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "The checks run after each finished call.",
                        "docs/reference.md#call-flags",
                        cue="checks",
                    ),
                    Line(
                        "Among them: the server's decoding of the IDs equals the prompt text, "
                        "every setting it sent that the server reports came back as sent, and no "
                        "prompt tokens came from a cache.",
                        "docs/reference.md#call-flags",
                        cue="echo",
                    ),
                ),
            ),
            page(
                "template-system",
                *pick("smol-blank", EXACT),
                *say("Name three colours of the sea."),
                DETAILS,
                "wait #panel-title",
                'click #panel button[data-pane="text"]',  # the shot before left Token IDs
                'wait #panel pre[data-pane="text"]:has-text("You are a helpful AI assistant '
                'named SmolLM")',
                Cue("text"),
                "sleep 5",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "This profile was made for the demo: a copy of smol-chat with its system "
                        "message left out, so the chat template writes its own.",
                        "docs/guides.md#write-a-profile",
                    ),
                    Line(
                        'Text shows it, highlighted: "You are a helpful AI assistant named '
                        'SmolLM, trained by Hugging Face".',
                        "screen",
                        cue="text",
                    ),
                    Line(
                        "So the same message makes a prompt of 37 tokens, not 27.",
                        "screen",
                        cue="text",
                    ),
                ),
            ),
            page(
                "recommended",
                *pick("gemma-4-e4b", EXACT),
                SETTINGS,
                'wait .srow[data-setting="temperature"] .tag:text-is("model")',
                Cue("rows"),
                "sleep 4",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "Gemma's profile takes the model's own recommended sampling settings for "
                        "the ones it leaves out.",
                        "docs/guides.md#use-a-models-recommended-settings",
                    ),
                    Line(
                        "Settings marks where each value came from: temperature and top_p from "
                        "the model, max tokens from Clarity's default, and the seed from the "
                        "profile.",
                        "screen",
                        cue="rows",
                    ),
                    Line(
                        "The sliders mark the neutral value, where a setting changes nothing, and "
                        "the model's.",
                        "docs/reference.md#the-settings-panel",
                        cue="rows",
                    ),
                ),
            ),
            page(
                "thinking",
                *pick("gemma-4-e4b-think", EXACT),
                *say("What is 17 times 23?", cue="send"),
                "click .reply.last details.reasoning > summary",
                Cue("opened"),
                "sleep 4",
                narration=(
                    Line(
                        "This profile turns Gemma's thinking on.",
                        "docs/guides.md#chat-with-a-thinking-model",
                    ),
                    Line(
                        "The reasoning streams first, then the answer, and Reasoning opens it "
                        "again.",
                        "docs/guides.md#chat-with-a-thinking-model",
                        cue="send",
                    ),
                    Line(
                        "Clarity splits the reply into reasoning and answer by its token IDs.",
                        "docs/design.md#thinking-models",
                        cue="opened",
                    ),
                ),
            ),
            page(
                "text-mode",
                *pick("smol-text", EXACT),
                *say("Name three colours of the sea."),
                DETAILS,
                "wait #panel-title",
                Cue("open"),
                "sleep 4",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "In text mode, the model continues a plain document, with no chat "
                        "template.",
                        "docs/guides.md#write-a-profile",
                    ),
                    Line(
                        "The prompt is the profile's header, then User and Assistant lines, and "
                        "it ends with Assistant and a colon.",
                        "docs/reference.md#a-text-mode-prompt",
                        cue="open",
                    ),
                    Line(
                        "Whether it starts with BOS follows the tokenizer's own setting; here it "
                        "doesn't, and Details says so.",
                        "docs/design.md#the-prompt",
                        cue="open",
                    ),
                ),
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
                Cue("panel"),
                "sleep 2",  # the panel at 0.6: the fill comes 20 ms after it's drawn
                Cue("fill"),
                "fill #set-temperature :: 1.2",
                "press Enter",
                'wait .srow[data-setting="temperature"].changed',
                Cue("changed"),
                "sleep 3",
                narration=(
                    Line(
                        "Settings shows each value the next reply uses, and where it came from.",
                        "docs/reference.md#the-settings-panel",
                        cue="panel",
                    ),
                    Line("Here, temperature goes from 0.6 to 1.2.", "screen", cue="fill"),
                    Line(
                        "Lower is steadier, and higher more varied.",
                        "settings:temperature",
                        cue="changed",
                    ),
                    Line(
                        "A change applies from the next reply, and is logged with it.",
                        "screen",
                        cue="changed",
                    ),
                ),
            ),
            page(
                "refusal",
                "fill #set-top_p :: 1.5",
                "press Enter",
                'wait .srow[data-setting="top_p"] .refused:not([hidden])',
                Cue("refused"),
                "sleep 4",
                narration=(
                    Line("A top_p of 1.5 is refused, and the row says why.", "screen"),
                    Line(
                        "Clarity doesn't quietly use another value: the next reply still uses "
                        "0.95.",
                        "docs/design.md#principles",
                        cue="refused",
                    ),
                ),
            ),
            page(
                "changed-count",
                CLOSE,
                'wait .setbtn .ch:has-text("1 changed")',
                "sleep 2",
                *say("Write one line about snow."),
                "sleep 2",
                narration=(
                    Line(
                        "The Settings button now counts one change, and the next reply uses it.",
                        "screen",
                    ),
                ),
            ),
            page(
                "resume",
                "click #clarity-button",
                "click #new-chat",
                'wait .intro .pname:text-is("smol-chat")',
                Cue("chats"),
                "click #chats-handle",
                "click #drawer .crow[data-resume]:not([aria-current])",
                "wait .resume .line",
                Cue("resumed"),
                "sleep 4",
                narration=(
                    Line(
                        "A new chat starts from the profile again.",
                        "docs/guides.md#resume-a-conversation",
                    ),
                    Line(
                        "Picking the earlier chat in Chats resumes it, with its settings as they "
                        "were logged, temperature 1.2 included.",
                        "docs/guides.md#resume-a-conversation",
                        cue="chats",
                    ),
                    Line(
                        "Clarity checks what differs since the chat was written; here, nothing "
                        "it checks differs.",
                        "docs/reference.md#after-a-resume",
                        cue="resumed",
                    ),
                ),
            ),
            page(
                "context-size",
                SETTINGS,
                "wait #panel-title",
                'click [data-set="ctx_size 4096"]',
                ('wait [data-set="ctx_size 4096"][aria-pressed="true"]', "model start"),
                Cue("sized"),
                "sleep 3",
                narration=(
                    Line(
                        "A context size chosen here starts the model again at that size, and the "
                        "chat keeps its turns.",
                        "docs/guides.md#change-the-context-size-or-a-server-flag",
                    ),
                    Line(
                        "The row says how much GPU memory the model takes at that size.",
                        "screen",
                        cue="sized",
                    ),
                ),
            ),
            page(
                "does-not-fit",
                'click [data-set="ctx_size 16384"]',
                'wait .srow[data-setting="ctx_size"] .refused:not([hidden])',
                Cue("refused"),
                "sleep 4",
                narration=(
                    Line(
                        "A size larger than the model was trained on is refused.",
                        "docs/guides.md#fix-a-chat-that-doesnt-fit",
                    ),
                    Line(
                        "llama-server would quietly use 8,192 tokens, so Clarity stops and says "
                        "so, and the old size keeps running.",
                        "docs/guides.md#fix-a-chat-that-doesnt-fit",
                        cue="refused",
                    ),
                ),
            ),
            page(
                "call-flags",
                "fill #set-max_tokens :: 8",
                "press Enter",
                'wait .srow[data-setting="max_tokens"].changed',
                CLOSE,
                *say("Tell me about the moon."),
                'wait .reply.last .facts [data-action="settings"]',
                Cue("facts"),
                "sleep 4",
                narration=(
                    Line("With max tokens at 8, the reply stops at the limit.", "screen"),
                    Line(
                        "The line under it says so, and links to Settings.",
                        "docs/reference.md#the-facts-line",
                        cue="facts",
                    ),
                ),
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
                *say("Suggest a name for a grey cat.", cue="send"),
                'click .turn.user [data-action="edit"]',
                "fill #edit-text :: Suggest a name for a black cat.",
                Cue("edit"),
                "sleep 2",  # the edit box: the steps from Edit to the send take 0.1 s
                'click .editbox button[type="submit"]',
                Cue("resent"),
                "gone #stop",
                REPLY_DONE,
                f'wait {VERSION}:text-is("2 / 2")',
                f"click {VERSION}",  # a click on the count does nothing but scroll it into view
                Cue("version"),
                "sleep 3",
                narration=(
                    Line("Gemma suggests names for a grey cat.", "screen", cue="send"),
                    Line(
                        "Edit changes your message and sends it again.",
                        "docs/guides.md#follow-branches",
                        cue="edit",
                    ),
                    Line(
                        "The new version gets its own reply, and nothing is overwritten.",
                        "docs/guides.md#follow-branches",
                        cue="resent",
                    ),
                    Line(
                        "Under the message, 2 of 2 says which version you're on.",
                        "screen",
                        cue="version",
                    ),
                ),
            ),
            page(
                "branches",
                "click #branches-button",
                f"wait {BRANCH_GO}",
                "sleep 3",
                Cue("show"),
                f"click {BRANCH_GO}",
                f'wait {VERSION}:text-is("1 / 2")',
                "sleep 3",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "Branches lists every branch end, newest first.",
                        "docs/reference.md#the-branches-panel",
                    ),
                    Line(
                        "Show this reply goes back to the grey cat; nothing is deleted.",
                        "screen",
                        cue="show",
                    ),
                ),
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
                Cue("noted"),
                "sleep 3",
                Cue("close"),
                'click .reply.last .pop [data-action="pop-close"]',
                narration=(
                    Line(
                        "A mark labels a reply, here as interesting, and a note says why.",
                        "screen",
                        cue="noted",
                    ),
                    Line(
                        "Both are written to the chat's log.",
                        "docs/reference.md#the-mark-unmark-and-note-records",
                        cue="noted",
                    ),
                ),
            ),
            page(
                "title-menu",
                "click #title",
                'click #title-menu [data-action="rename"]',
                "fill #rename-text :: Cat names",
                "click #rename-save",
                'wait #title:has-text("Cat names")',
                "sleep 2",
                narration=(Line("The title menu renames the chat.", "screen"),),
            ),
            page(
                "chats-drawer",
                "click #chats-handle",
                "wait #drawer .crow",
                "sleep 3",
                'click #drawer [data-action="new"]',
                'wait .intro .pname:text-is("gemma-4-e4b")',
                "click .intro .lead",
                "sleep 2",
                narration=(
                    Line(
                        "The Chats drawer lists every chat, newest first, and New chat starts "
                        "another.",
                        "docs/reference.md#the-chats-drawer",
                    ),
                ),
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
                Cue("more"),
                REPLIES_OPEN,
                "click #more-make",
                "gone #stop",
                REPLY_DONE,
                REPLIES_OPEN,
                'wait .listpop .lrow.cur .n:text-is("reply 4 of 4")',
                Cue("four"),
                "sleep 4",
                narration=(
                    Line(
                        "More replies makes three more replies to the same message.",
                        "screen",
                        cue="more",
                    ),
                    Line(
                        "Each is a new branch with its own logged seed, the first reply's plus "
                        "one, two and three, so each can be replayed.",
                        "docs/guides.md#sample-several-replies",
                        cue="four",
                    ),
                ),
            ),
            page(
                "switch",
                "click .listpop .go[data-switch]",  # the first row not shown: reply 1
                "gone .listpop",  # the redraw comes after the click: reply 4's pop-out goes
                REPLIES_OPEN,  # then reply 1's
                'wait .listpop .lrow.cur .n:text-is("reply 1 of 4")',
                "sleep 3",
                narration=(
                    Line(
                        "Show this reply goes to any of them, and sends nothing.",
                        "docs/guides.md#follow-branches",
                    ),
                ),
            ),
            page(
                "compare",
                'click .listpop [data-action="compare"]',
                "wait #compare-back",
                Cue("shown"),
                "sleep 6",
                Cue("back"),
                "click #compare-back",
                narration=(
                    Line(
                        "Compare shows them side by side, with what is the same in all of them.",
                        "screen",
                        cue="shown",
                    ),
                    Line(
                        "These differ only by seed, so where they part says nothing about a "
                        "setting.",
                        "screen",
                        cue="shown",
                    ),
                    Line(
                        "To see what one setting does, change only that setting and keep the "
                        "seeds.",
                        "docs/guides.md#compare-replies",
                        cue="shown",
                    ),
                ),
            ),
            page(
                "probabilities",
                *pick("smol-chat-hf", REPLIES),
                SETTINGS,
                "wait #panel-title",
                "fill #set-logprobs :: 5",
                "press Enter",
                'wait .srow[data-setting="logprobs"].changed',
                Cue("logprobs"),
                "sleep 2",
                CLOSE,
                *say("Name a colour for a front door."),
                Cue("reply"),
                "sleep 2",
                DETAILS,
                "wait #panel-title",
                'click #panel details.sec > summary:has-text("Probabilities")',
                "wait #thread .msg.shaded .tok",
                Cue("shaded"),
                "sleep 5",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "Token probabilities need a Transformers profile; llama.cpp profiles "
                        "refuse the setting for now.",
                        "docs/guides.md#see-a-replys-token-probabilities",
                    ),
                    Line(
                        "At 5, Clarity records each token's log-probability and the five "
                        "likeliest tokens with theirs.",
                        "settings:logprobs",
                        cue="logprobs",
                    ),
                    Line(
                        "This reply is flagged, because Transformers applies its samplers in a "
                        "fixed order, not the profile's.",
                        "docs/reference.md#settings-on-the-transformers-backend",
                        cue="reply",
                    ),
                    Line(
                        "A setting the Transformers backend can't apply is flagged on the reply, "
                        "not hidden.",
                        "docs/design.md#principles",
                        cue="reply",
                    ),
                    Line(
                        "Probabilities, in Details, shades the reply token by token.",
                        "docs/guides.md#see-a-replys-token-probabilities",
                        cue="shaded",
                    ),
                ),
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
                Cue("upload"),
                f"upload #attach-file :: {KITCHEN}",
                "wait #attach-whole",
                'click #attach-body [data-action="attach-preview"]',
                "wait #attach-preview",
                "sleep 4",
                Cue("whole"),
                "click #attach-whole",
                'click #attach-body [data-action="attach-add"]',
                "gone #attach-title",
                "wait #chips .chip",
                "sleep 2",
                *say("In one sentence, why do these notes say to rest dough?", cue="send"),
                "sleep 4",
                narration=(
                    Line(
                        "The paperclip reads a file and says how many tokens it takes.",
                        "screen",
                        cue="upload",
                    ),
                    Line(
                        "Attach whole puts its text at the start of your next message, after a "
                        "line that says it's reference material.",
                        "docs/guides.md#attach-a-document",
                        cue="whole",
                    ),
                    Line(
                        "It stays in the chat like a long paste, so later replies see it too.",
                        "docs/guides.md#attach-a-document",
                        cue="send",
                    ),
                ),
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
                *say("Which bird digs its nest into the riverbank?", cue="send"),
                'click .reply.last .found [data-action="found"]',
                "wait .reply.last .found .parts .part",
                Cue("parts"),
                "sleep 5",
                narration=(
                    Line(
                        "Search it adds a document to your library instead.",
                        "docs/reference.md#the-attach-sheet",
                    ),
                    Line(
                        "For each message you send, Clarity adds the parts closest in meaning, "
                        "up to a limit and above a minimum similarity, found with a second local "
                        "model, bge-m3.",
                        "docs/guides.md#search-your-documents",
                        cue="send",
                    ),
                    Line(
                        "The parts it found are listed under the reply, each with how similar it "
                        "is.",
                        "screen",
                        cue="parts",
                    ),
                    Line(
                        "These notes were written for the demo, and the river in them is invented.",
                        "screen",
                        cue="parts",
                    ),
                    Line(
                        "They stay with their message, and a regenerate reuses them without "
                        "searching again.",
                        "docs/design.md#document-search",
                        cue="parts",
                    ),
                ),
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
                "click .reply.last .found .words",  # does nothing but scroll it into view
                Cue("parts"),
                "sleep 5",
                narration=(
                    Line(
                        "By words, search picks the parts that share a word with your message.",
                        "settings:search_method",
                    ),
                    Line(
                        "This time it found one new part, and lists the words it searched and the "
                        "ones it ignored.",
                        "screen",
                        cue="parts",
                    ),
                ),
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
                Cue("menu"),
                "sleep 5",
                Cue("close"),
                "press Escape",
                narration=(
                    Line(
                        "Searching shows the documents this chat searches, here two, and how.",
                        "screen",
                        cue="menu",
                    ),
                    Line(
                        "There's no page for managing documents: the library is a means to an "
                        "experiment.",
                        "docs/design.md#document-search",
                        cue="menu",
                    ),
                ),
            ),
            card(
                "placements",
                "Compare placements\n"
                '`placement = "start"`\n'
                "The parts go before your message. The default.\n"
                '`placement = "end"`\n'
                "They go after it.\n"
                "`uv run clarity run --openings questions.txt --profiles parts-first "
                "parts-last`\n"
                "`Run 20261211-114547-3c51d0: 4 calls.`\n"
                # clarity run redraws its count on one line with \r, so a terminal ends on
                # 4/4 alone (test_batch.py: test_progress_redraws_one_line)
                "`4/4`\n"
                "`Done. Share …/runs/20261211-114547-3c51d0/blind.md.`\n"
                "`Keep …/runs/20261211-114547-3c51d0/key.json closed until rating is done.`",
                narration=(
                    Line(
                        "Where the parts go is set in the profile: at the start, the default, "
                        "they come before your message, and at the end, after it.",
                        "docs/guides.md#compare-placements",
                    ),
                    Line(
                        "To see which a model answers better from, make two profiles that differ "
                        "only in placement, and run a blind test.",
                        "docs/guides.md#compare-placements",
                    ),
                    Line(
                        "Each opening is searched once for each profile, and the run says when "
                        "two profiles got different parts.",
                        "docs/guides.md#compare-placements",
                    ),
                ),
            ),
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
                Cue("go"),
                "click #steer-go",
                Cue("cuts"),
                (  # true from the make's start on, so a wait between checks can't miss it
                    'wait #steer-steps [data-step="make"]:not([data-state="waiting"])',
                    "model start, draft",
                ),
                ('wait .intro .pname:text-is("plain-smol-chat-hf")', "vector make, model start"),
                Cue("chat"),
                "sleep 3",
                narration=(
                    Line(
                        "Steer a model starts from a description of how replies should change.",
                        "docs/reference.md#steer-a-model",
                    ),
                    Line(
                        "A local model, here Gemma, drafts example pairs, and Clarity checks "
                        "them, makes a vector from them and opens a chat steered with it.",
                        "docs/guides.md#steer-a-model-in-one-click",
                        cue="go",
                    ),
                    Line(
                        "The video cuts the drafting and the make, and marks both.",
                        "screen",
                        cue="cuts",
                    ),
                    Line(
                        "Before you trust a vector, read its pairs: it carries whatever their two "
                        "sides differ in, pair after pair, so check that they differ only in what "
                        "you meant.",
                        "docs/guides.md#make-a-steering-vector",
                        cue="chat",
                    ),
                ),
            ),
            page(
                "steered-facts",
                *say("Why do leaves change colour in autumn?"),
                'wait .reply.last .facts:has-text("steered ×1.0")',
                Cue("facts"),
                "sleep 4",
                narration=(
                    Line(
                        "The line under the reply says it was steered, at strength 1.0.",
                        "docs/reference.md#the-facts-line",
                        cue="facts",
                    ),
                    Line(
                        "SmolLM2 is tiny, so the reply is rough either way.", "screen", cue="facts"
                    ),
                ),
            ),
            page(
                "strength",
                SETTINGS,
                "wait #panel-title",
                'click .srow[data-setting="steering_scale"] [data-action="try-strengths"]',
                f"wait {USE_15}",  # its column's reply is written
                "gone #stop",  # and the sweep is back at the chat's strength
                Cue("columns"),
                "sleep 6",
                f"click {USE_15}",
                'wait #compare [data-action="save-strength"]',
                'click #compare [data-action="save-strength"]',
                "wait #keep-save",
                Cue("ask"),
                "sleep 3",
                "click #keep-save",
                'wait #compare:has-text("Saved to")',
                Cue("saved"),
                "sleep 3",
                Cue("back"),
                "click #compare-back",
                narration=(
                    Line(
                        "Try strengths answers the last message again at other strengths with the "
                        "same seed, then opens Compare.",
                        "docs/guides.md#find-a-strength",
                    ),
                    Line(
                        "Each column differs only in strength, and here the replies get shorter "
                        "as it rises, down to 46 tokens at 1.5.",
                        "screen",
                        cue="columns",
                    ),
                    # The real reason, which none of the replies gives: Iowa State University
                    # Extension, https://yardandgarden.extension.iastate.edu/how-to/science-behind-fall-color
                    Line(
                        "None of the replies gives the real reason leaves change colour, so "
                        "compare only their length.",
                        "screen",
                        cue="columns",
                    ),
                    Line(
                        "Save to the profile shows the one line it changes, and asks first.",
                        "docs/guides.md#keep-a-strength",
                        cue="ask",
                    ),
                    Line(
                        "New chats on the profile start at 1.5; this chat keeps the profile it "
                        "started with.",
                        "docs/guides.md#keep-a-strength",
                        cue="saved",
                    ),
                ),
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
                Cue("facts"),
                "sleep 4",
                narration=(
                    Line(
                        "The vector is multiplied by the strength before it's added, so a "
                        "negative strength pushes the other way.",
                        "settings:steering_scale",
                    ),
                    Line("At minus 1, the reply runs to the token limit.", "screen", cue="facts"),
                    Line(
                        "A vector is one way to change replies, and often not the best one: treat "
                        "it as something to test.",
                        "docs/guides.md#make-a-steering-vector",
                        cue="facts",
                    ),
                ),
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
            page(
                "system",
                *pick("brief-system", BRIEF, first=True),
                *say(SKY),
                Cue("reply"),
                "sleep 3",
                narration=(
                    Line(
                        "Three ways to make a reply brief, each a profile: a system message, a "
                        "token limit and a steering vector.",
                        "screen",
                    ),
                    Line(
                        "Each changes one thing from the same setup, so the profiles differ in "
                        "only that.",
                        "docs/guides.md#compare-two-setups",
                    ),
                    Line(
                        "First, the system message asks for brief replies. SmolLM2 still "
                        "answers in five sentences.",
                        "screen",
                        cue="reply",
                    ),
                ),
            ),
            page(
                "limit",
                *pick("brief-limit", BRIEF),
                *say(SKY),
                'wait .reply.last .facts:has-text("stopped at the token limit")',
                Cue("facts"),
                "sleep 4",
                narration=(
                    Line(
                        "Next, max tokens at 40: the most tokens a reply can have.",
                        "settings:max_tokens",
                    ),
                    Line(
                        "This reply stops mid-sentence, and the facts line says it stopped at "
                        "the token limit.",
                        "screen",
                        cue="facts",
                    ),
                ),
            ),
            page(
                "label",
                'click .reply.last .bm[data-action="marks"]',
                'click .reply.last .pop .ltog[data-label="cut_off"]',
                'wait .reply.last .pop .ltog[data-label="cut_off"][aria-pressed="true"]',
                Cue("label"),
                "sleep 3",
                Cue("close"),
                'click .reply.last .pop [data-action="pop-close"]',
                narration=(
                    Line(
                        "These profiles share a label set, length, which gives each label a "
                        "one-line definition, so a mark means what you decided before you "
                        "started.",
                        "docs/guides.md#label-replies-with-your-own-labels",
                        cue="label",
                    ),
                    Line(
                        'This reply gets cut_off: "Stopped at the token limit."',
                        "screen",
                        cue="label",
                    ),
                ),
            ),
            page(
                "pairs",
                "click #clarity-button",
                'click #clarity-menu [data-action="steer"]',
                "click #pairs-own > summary",
                "fill #pairs-name :: brief",
                "click #pairs-text",
                *(step for line in BRIEF_PAIRS[:4] for step in (f"type {line}", "press Enter")),
                Cue("systems"),  # the first [[systems]]
                *(step for line in BRIEF_PAIRS[4:] for step in (f"type {line}", "press Enter")),
                'wait #pairs-save[aria-disabled="false"]',
                "click #pairs-save",
                'wait #pairs-said:has-text("local/pairs/brief.toml")',
                "wait #pairs-reads",
                # The page scrolls to what the model reads; a click on the saved line waits for
                # that to stop and does nothing but scroll the line back into view.
                "click #pairs-said",
                Cue("saved"),
                "sleep 4",
                narration=(
                    Line(
                        "The third way, a steering vector, starts from pairs written on the "
                        "page, under Steer a model.",
                        "docs/guides.md#write-pairs-on-the-page",
                    ),
                    Line(
                        "In each pair, the two sides differ in the behaviour you want: here, a "
                        "system message asking for short, plain replies against one asking for "
                        "long, ornate ones.",
                        "docs/guides.md#make-a-steering-vector",
                        cue="systems",
                    ),
                    Line(
                        "Save writes local/pairs/brief.toml exactly as typed.",
                        "docs/guides.md#write-pairs-on-the-page",
                        cue="saved",
                    ),
                ),
            ),
            page(
                "vector",
                'click [data-action="pairs-profile"][data-reads="smol-chat-hf"]',
                'wait #pairs-make-button[aria-disabled="false"]',
                "click #pairs-make-button",
                Cue("make"),
                ("wait #pairs-made", "vector make"),
                Cue("readout"),
                "sleep 5",
                Cue("back"),
                "click #pairs-back",
                narration=(
                    Line(
                        "What the model reads shows each pair exactly as the chosen profile "
                        "sends it, and Make reads them on the Transformers backend.",
                        "docs/guides.md#write-pairs-on-the-page",
                    ),
                    Line("The video cuts the make, and marks it.", "screen", cue="make"),
                    Line(
                        "The readout gives each block's activation size, gap and agreement. "
                        "Agreement is a hint, not a guarantee.",
                        "docs/guides.md#make-a-steering-vector",
                        cue="readout",
                    ),
                ),
            ),
            page(
                "steered",
                *pick("brief-vector", BRIEF),
                *say(SKY),
                Cue("reply"),
                "sleep 3",
                narration=(
                    Line(
                        "brief-vector adds that vector at strength 1. Its reply runs three "
                        "sentences, against five for the system message.",
                        "screen",
                        cue="reply",
                    ),
                    Line(
                        "Parts of it are garbled: words repeat.",
                        "screen",
                        cue="reply",
                    ),
                    Line(
                        "One reply each shows little: a fixed seed makes a reply replayable, "
                        "not representative.",
                        "docs/guides.md#compare-two-setups",
                        cue="reply",
                    ),
                    Line(
                        "A blind test over several openings and seeds says more, and it's the "
                        "next chapter.",
                        "docs/guides.md#compare-two-setups",
                        cue="reply",
                    ),
                ),
            ),
        ),
    ),
    Chapter(
        "blind-test",
        "A blind test, a notebook and Inspect",
        SMOL,
        BLIND,
        "The brief chapter's profiles.",
        (
            card(
                "run",
                "A blind test\n"
                "`uv run clarity run --openings openings.txt --profiles brief-system "
                "brief-vector`\n"
                "`Run 20261211-122914-cfbbae: 6 calls.`\n"
                "`6/6`\n"  # the count redraws on one line, as the placements card's does
                "`Done. Share …/runs/20261211-122914-cfbbae/blind.md.`\n"
                "`Keep …/runs/20261211-122914-cfbbae/key.json closed until rating is done.`\n"
                "Every profile answers every opening. Raters read blind.md; key.json says "
                "which profile wrote each reply.",
                narration=(
                    Line(
                        "A blind test runs every profile on every opening: here, the system "
                        "message against the brief vector.",
                        "docs/guides.md#run-and-rate-a-blind-test",
                    ),
                    Line(
                        "Before any model loads, Clarity checks the profiles, and stops if their "
                        "max tokens differ, since reply length would give a setup away.",
                        "docs/guides.md#run-and-rate-a-blind-test",
                    ),
                    Line(
                        "Raters get blind.md, with empty rating and note lines under each reply.",
                        "docs/guides.md#run-and-rate-a-blind-test",
                    ),
                    Line(
                        "Then key.json says which profile and seed each label came from.",
                        "docs/guides.md#run-and-rate-a-blind-test",
                    ),
                ),
            ),
            card(
                "rate",
                "Label replies after the fact\n"
                "`uv run clarity mark runs/20261211-122914-cfbbae/calls.jsonl "
                "call-5408b3ff2803 brief`\n"
                "`Marked call-5408b3ff2803 brief (turn-07087a55b483) in "
                "runs/20261211-122914-cfbbae/calls.jsonl.`\n"
                "`uv run clarity note runs/20261211-122914-cfbbae/calls.jsonl call-5408b3ff2803 "
                '"Short, but the why is muddled."`\n'
                "`Noted call-5408b3ff2803 (turn-07087a55b483) in "
                "runs/20261211-122914-cfbbae/calls.jsonl.`\n"
                "The call ID comes from key.json.",
                narration=(
                    Line(
                        "key.json gives each label's call ID.",
                        "docs/guides.md#run-and-rate-a-blind-test",
                    ),
                    Line(
                        "With it, clarity mark and clarity note label a reply in the run's log, "
                        "and start no server.",
                        "docs/guides.md#label-replies-after-the-fact",
                    ),
                    Line(
                        "Nothing is deleted: the log keeps every mark and note.",
                        "docs/guides.md#label-replies-after-the-fact",
                    ),
                ),
            ),
            page(
                "notebook",
                *pick("brief-system", BLIND, first=True),
                *say(SKY),
                Cue("export"),
                "click #title",
                'click #title-menu [data-action="export"]',
                'wait #export-title:has-text("Exported for a Python notebook")',
                Cue("exported"),
                "sleep 6",
                Cue("close"),
                'click #export-sheet [data-action="export-close"]',
                narration=(
                    Line(
                        "Export for a Python notebook, in the title menu, writes one file with "
                        "every reply in this chat.",
                        "docs/guides.md#take-a-conversation-to-a-notebook",
                        cue="export",
                    ),
                    Line(
                        "It holds the exact token IDs, where each message sits in them, the "
                        "settings, and your marks and notes.",
                        "docs/guides.md#take-a-conversation-to-a-notebook",
                        cue="exported",
                    ),
                    Line(
                        "Recomputing a reply on other hardware or software can change its "
                        "numbers, so run Clarity's recompute check first.",
                        "screen",
                        cue="exported",
                    ),
                ),
            ),
            card(
                "inspect",
                "Inspect's viewer\n"
                "Once: uv sync --extra inspect\n"
                "`uv run clarity export runs/20261211-122914-cfbbae --format inspect`\n"
                "`Wrote 2 Inspect logs to …/runs/20261211-122914-cfbbae/inspect/: "
                "1-brief-system.eval (3 calls), 2-brief-vector.eval (3 calls).`\n"
                "`Inspect didn't make these calls: running them again in Inspect won't send "
                "the same prompts. Each sample's metadata holds what the model got.`\n"
                "`uv run inspect view --log-dir runs/20261211-122914-cfbbae/inspect`\n"
                "Every profile's reply to one opening, side by side.",
                narration=(
                    Line(
                        "Exported for Inspect, a run opens in Inspect's viewer, with every "
                        "profile's reply to one opening side by side.",
                        "docs/guides.md#browse-a-run-in-inspects-viewer",
                    ),
                    Line(
                        "Clarity writes the logs, and Inspect only reads them.",
                        "docs/guides.md#browse-a-run-in-inspects-viewer",
                    ),
                    Line(
                        "inspect score can add a score beside your marks, and keeps the marks.",
                        "docs/guides.md#score-a-run-in-inspect",
                    ),
                ),
            ),
        ),
    ),
    Chapter(
        "track",
        "Track a vector",
        OFFICIAL,
        TRACK_PROFILES,
        "Gemma 4 E4B's official weights fetched, the hf extra, and about 16 GB free: the"
        " Transformers backend loads about 16 GB on MPS. The brief chapter's pairs, which the"
        " setup makes a vector from on these weights, then tries.",
        (
            Shot(
                "setup",
                card="Track a vector\n"
                "`/track brief gemma-4-e4b-official`\n"
                "Its vector was made first, from the brief chapter's pairs.",
                setup="track",
                narration=(
                    Line(
                        "Tracking reads how far the model's state points along a steering "
                        "vector, before each reply and at each of its tokens, and logs the "
                        "reading with the call.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                    ),
                    Line(
                        "It runs on the Transformers backend only, so this chapter runs "
                        "Gemma's official weights.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                    ),
                    Line(
                        "track takes the pairs' name, then a Transformers chat profile, and "
                        "tries the vector on 16 new messages.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                    ),
                    Line(
                        "Then it writes a copy of the profile with a track table at the block "
                        "the try picked, and opens a chat on it.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                    ),
                ),
            ),
            page(
                "chat",
                *pick(TRACKED, TRACK_PROFILES + (TRACKED,), first=True),
                f'wait .intro:has-text("tracking {TRACKED.removesuffix("-tracked")}")',
                Cue("intro"),
                "click #message",
                f"type {SKY}",
                SEND_READY,
                "press Enter",
                ("gone #stop", "reply"),  # Gemma on MPS writes it at a few words a second
                REPLY_DONE,
                Cue("reply"),
                "sleep 2",
                narration=(
                    Line(
                        "Tracking doesn't steer, so a reading never changes a reply.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                        cue="intro",
                    ),
                ),
            ),
            page(
                "reading",
                DETAILS,
                "wait #panel-title",
                'wait #panel details.sec[data-key="track"]',
                # A click on the try's line does nothing but scroll the section into view.
                "click #panel details.sec p.tline",  # not by data-key: no click names a key
                Cue("section"),
                "sleep 4",
                Cue("pass"),
                "sleep 4",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "A reading is the block's output at the last token, dotted with the "
                        "vector scaled to length 1.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="section",
                    ),
                    Line(
                        "The main reading is the one at the prompt's last token, before the reply.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="section",
                    ),
                    Line(
                        "When the vector passed on new messages, the reading is placed between "
                        "the sides, where 0 is the negative side's mean and 1 the positive "
                        "side's.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="section",
                    ),
                    Line(
                        "The reply's mean is shown, but not placed between the sides: the try "
                        "reads only where a reply starts.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="pass",
                    ),
                    Line(
                        "A pass shows that the vector tells the pairs' two system messages "
                        "apart on new messages, not that the reading follows the behaviour "
                        "within one setup.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="pass",
                    ),
                ),
            ),
            page(
                "verdict",
                SETTINGS,
                "wait #panel-title",
                # A click on the group does nothing but scroll it into view.
                'click #panel h3.sh:text-is("Track") + dl.kv',
                Cue("group"),
                "sleep 5",
                Cue("close"),
                CLOSE,
                narration=(
                    Line(
                        "Settings' Track group says how the vector did on new messages.",
                        "docs/guides.md#track-a-vector-while-you-chat",
                        cue="group",
                    ),
                    Line(
                        "A reading doesn't say how well the vector steers: a direction can "
                        "track a behaviour and not drive it.",
                        "docs/guides.md#what-a-reading-shows",
                        cue="group",
                    ),
                ),
            ),
        ),
        setup=(
            "/vector make brief gemma-4-e4b-official",
            "/track brief gemma-4-e4b-official",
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
                Cue("type"),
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
                narration=(
                    Line(
                        "Enter sends, and Shift+Enter starts a new line.",
                        "docs/reference.md#the-keyboard",
                        cue="type",
                    ),
                ),
            ),
            page(
                "appearance",
                "click #clarity-button",
                'click #clarity-menu [data-action="appearance"]',
                "wait #appearance-title",
                'click #appearance input[value="sky"]',
                Cue("sky"),
                "sleep 3",
                'click #appearance input[value="space"]',
                Cue("space"),
                "sleep 3",
                'click #appearance input[value="notebook"]',
                "sleep 2",
                Cue("close"),
                'click #appearance [data-action="appearance-close"]',
                narration=(
                    Line(
                        "Appearance sets the page's look: Notebook, the default, Sky and Space "
                        "among them.",
                        "docs/reference.md#appearance",
                        cue="sky",
                    ),
                    Line(
                        "It's kept in the browser, so Clarity writes no file for it, and it isn't "
                        "logged.",
                        "docs/reference.md#appearance",
                        cue="sky",
                    ),
                    Line(
                        "Only the scenery around the page moves, and it starts off when the "
                        "system asks for reduced motion.",
                        "docs/reference.md#appearance",
                        cue="space",
                    ),
                ),
            ),
            page(
                "about",
                "click #clarity-button",
                'click #clarity-menu [data-action="about"]',
                "wait #about-title",
                "sleep 5",
                Cue("close"),
                "click #about-close",
                narration=(
                    Line(
                        "About shows the version, the commit and the llama.cpp commit.",
                        "docs/reference.md#the-clarity-menu",
                    ),
                ),
            ),
            page(
                "quit",  # last: Clarity stops, and the recorder's own stop finds it stopped
                "click #clarity-button",
                'click #clarity-menu [data-action="quit"]',
                "wait #stopped-plain",  # "Clarity has stopped."
                Cue("stopped"),
                "sleep 3",
                narration=(
                    Line("Quit Clarity stops it.", "docs/reference.md#quit-clarity", cue="stopped"),
                    Line("Every reply that finished is saved.", "screen", cue="stopped"),
                ),
            ),
            card(
                "launcher",
                "The launcher\n"
                "Setup writes Clarity.command on your Desktop, and says so:\n"
                "`Made Clarity.command on your Desktop: double-click it to start Clarity.`\n"
                "Run setup again, and it checks the launcher too:\n"
                "`Clarity.command on your Desktop: already done.`",
                narration=(
                    Line(
                        "Setup also writes a launcher, Clarity.command, on your Desktop.",
                        "docs/reference.md#clarity-setup",
                    ),
                    Line(
                        "Next time, double-click it to start Clarity.",
                        "docs/getting-started.md#install-with-one-command",
                    ),
                    Line(
                        "Run setup again, and it skips each step that's already done.",
                        "docs/reference.md#clarity-setup",
                    ),
                ),
            ),
            card(
                "cli",
                "From a terminal\n"
                "`uv run clarity chat --profile smol-chat`\n"
                "`Starting profile smol-chat …`\n"
                "`Ready: smollm2-135m-instruct (chat mode), conversation 20261211-114604-7388a7. "
                "/help for commands.`\n"
                "`> Name three colours of the sea.`\n"
                "`There are several colors of the sea, but some of the most common are:`\n"
                "`1. Red: The blood-red color of a sea turtle, …`\n"
                "`…`\n"
                "`! stopped at the token limit (max_tokens 128)`\n"
                "`[stop limit · 128 tokens · 0.7 s · seed 42 · context 155 of 8,192 · "
                "call-c71a302544bb]`\n"
                "`uv run clarity chat --json --profile smol-chat`\n"
                "A script sends commands and reads events, one JSON line each.",
                narration=(
                    Line(
                        "clarity chat chats in the terminal, and help lists its commands.",
                        "docs/reference.md#clarity-chat",
                    ),
                    Line("SmolLM2 is tiny, and its answer shows it.", "screen"),
                    Line(
                        "With json, a script or another program sends commands as JSON lines, and "
                        "reads events as JSON lines.",
                        "docs/reference.md#commands",
                    ),
                ),
            ),
            card(
                "cli-replay",
                "Chats, replay and verify\n"
                "`uv run clarity chats`\n"
                "`20261211-114608-e166d6  smol-chat: Tiny model (SmolLM2 135M) in chat. Fast, but "
                "replies are rough and capped at 128 tokens.  Name three colours of the sea.`\n"
                "`…`\n"
                "`uv run clarity replay logs/20261211-114608-e166d6.jsonl call-4d14e2601b96`\n"
                "`Identical: same output token IDs and stop type. (replay-f8331be0a270)`\n"
                "`Nothing recorded differs: build, flags, /props, environment, machine, model "
                "file, client.`\n"
                "`! stopped at the token limit (max_tokens 128)`\n"
                "`uv run clarity verify`\n"
                "`ok    gemma-4-e4b: sha256 matches (a555b900214b477d…)`\n"
                "`ok    smollm2-135m-instruct: sha256 matches (0f049d7126689b64…)`",
                narration=(
                    Line(
                        "clarity chats lists your conversations, newest first.",
                        "docs/reference.md#clarity-chats",
                    ),
                    Line(
                        "clarity replay sends a logged call again, and compares the output.",
                        "docs/reference.md#clarity-replay",
                    ),
                    Line(
                        "clarity verify hashes the fetched models again, against their lock "
                        "entries.",
                        "docs/reference.md#clarity-verify",
                    ),
                ),
            ),
            # Silent: held for a card's shortest time. A courtesy, since Kokoro-82M's licence,
            # Apache-2.0, asks no credit for the audio it makes.
            card("credits", "Credits\nVoice: Kokoro-82M (Apache-2.0)"),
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
    "guides: Prefill a reply": NOT_SHOWN + "no chapter shows it yet",
    "guides: Continue a text with a base model": NOT_SHOWN + "no chapter shows it yet",
    "guides: Edit a reply and let the model go on": NOT_SHOWN + "no chapter shows it yet",
    "guides: Where a plain prefill lands": NOT_SHOWN + "no chapter shows it yet",
    "guides: When the first character joins the prompt": NOT_SHOWN + "no chapter shows it yet",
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
    "guides: Track a vector while you chat": "track/setup",
    "guides: What a reading shows": "track/reading",
    "guides: Change the context size or a server flag": "settings/context-size",
    "guides: Fix a chat that doesn't fit": "settings/does-not-fit",
    "guides: Read your logs": "around/cli-replay",
    "guides: Read a block's output from a logged call": NOT_SHOWN + "PyTorch code in a notebook",
    "guides: Troubleshooting": NOT_SHOWN + "entries for things that go wrong",
    "command: clarity chat": "around/cli",
    "command: clarity ui": "quick-start/start",
    "command: clarity chats": "around/cli-replay",
    "command: clarity run": "blind-test/run",
    "command: clarity replay": "around/cli-replay",
    "command: clarity mark": "blind-test/rate",
    "command: clarity note": "blind-test/rate",
    "command: clarity export": "blind-test/notebook",
    "command: clarity fetch": NOT_SHOWN + "a download; the install fetches gemma-4-e4b",
    "command: clarity setup": "quick-start/install",
    "command: clarity verify": "around/cli-replay",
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
    "chat: /continue": NOT_SHOWN + "no chapter shows it yet",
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
    "chat: /track": "track/setup",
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


def settled(shot: Shot, step: int, first: bool) -> bool:
    """Whether the page a line holds at this step (-1: the shot's start) is sure to show
    what came before it: a pause, or a chapter's first screen, which is the picker the
    page opened. Held on an action, it's the page before the action acted, and the frame
    of a wait's result can land after the next step starts."""
    if step == -1:
        return first
    return shot.steps[step].split()[0] == "sleep"


def cue_problems(chapters: tuple[Chapter, ...] = CHAPTERS) -> list[str]:
    """Each narration line whose cue its shot doesn't have, or comes before an earlier
    line's: the assembler plays a shot's lines in order, so their steps must be too. And
    each line that shares a step with the line before when that line would hold the page
    there before the step's result: the assembler holds a line's page until the next line
    starts, so lines that share a step share one frame."""
    problems = []
    for c in chapters:
        for k, s in enumerate(c.shots):
            cues, latest = dict(s.cues), (-1, 0)  # (step index, line): the shot's start
            for n, line in enumerate(s.narration, 1):
                where = f"{c.name}/{s.name} line {n}"
                if line.cue is None:
                    step = -1
                elif line.cue not in cues:
                    problems.append(f"{where}: no cue {line.cue!r}")
                    continue
                else:
                    step = cues[line.cue]
                if step < latest[0]:
                    problems.append(f"{where}: cue {line.cue!r} comes before line {latest[1]}'s")
                    continue
                if n > 1 and step == latest[0] and s.card is None:
                    if not settled(s, step, first=k == 0):
                        acts = max(step, 0)
                        what = "the shot's start" if step == -1 else f"cue {line.cue!r}"
                        problems.append(
                            f"{where}: plays from {what}, as line {n - 1} does, so line {n - 1} "
                            f"holds the page before the result of step {acts} "
                            f"({s.steps[acts]}); cue a pause instead"
                        )
                latest = (step, n)
    return problems


def shots_json(chapters: tuple[Chapter, ...] = CHAPTERS) -> dict[str, Any]:
    """What the recorder and the other tools read: plain lists and strings."""
    out = []
    for c in chapters:
        shots = [
            {
                "name": s.name,
                "steps": list(s.steps),
                "cuts": {str(n): label for n, label in s.cuts},
                "cues": dict(s.cues),
                "narration": [asdict(line) for line in s.narration],
                **({"card": s.card} if s.card is not None else {}),
                **({"setup": s.setup} if s.setup is not None else {}),
            }
            for s in c.shots
        ]
        chapter = {**asdict(c), "models": list(c.models), "profiles": list(c.profiles)}
        if c.setup:
            chapter["setup"] = list(c.setup)
        else:
            del chapter["setup"]
        out.append(chapter)
        out[-1]["shots"] = shots
    this = Path(__file__).resolve()
    built = {this.relative_to(REPO).as_posix(): hashlib.sha256(this.read_bytes()).hexdigest()}
    return {
        "chapters": out,
        "pending": pending_rows(),
        "inputs": built | dict(sorted(INPUTS.items())),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shots.json").write_text(json.dumps(shots_json(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
