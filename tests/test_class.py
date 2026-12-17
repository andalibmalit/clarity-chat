"""The class tests: each guards a class of defect rather than one case, and each new feature
adds its rows.

- Missing fields: a machine-readable table (SHAPES) of each record's fields. A log missing any
  field in it is refused by resume and export with `logs.unreadable`'s sentence, and every
  read and view of a chat holding such a turn answers rather than stopping the session.
- No terminal command in a page sentence: every sentence the page can show is scanned
  for a slash command, `clarity …` or a `--flag`.
- Accepted and logged means resumable, exportable, replayable: for each command that
  writes a record, a scripted chat resumes with an identical render, exports, and replays
  each completed call Identical.
- A refusal holds on every way into a chat: each refusal in REFUSALS gives its one sentence on
  every way in (ENTRY_PATHS: a new chat and resume from the shell and as `--json`'s start;
  /new, /profile, /resume and /replay in the terminal, in `--json` and on the page;
  clarity replay; and a batch run), unless the table exempts the pair and says why. An
  exempt pair runs too, and mustn't say the sentence.

Made-up text only.
"""

from __future__ import annotations

import ast
import contextlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.backends import BackendError
from clarity_chat.commands import Commands
from clarity_chat.documents import SENTENCES, library_add, problem_words, reading
from clarity_chat.export import export_log
from clarity_chat.export_inspect import export_chat
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.conftest import fake_fetch
from tests.fakes import FakeBackend, FakeEmbedder
from tests.test_embedder import Untouchable
from tests.test_session_attach import doc
from tests.test_web import GET, ORIGIN, PORT, SECRET, command

SRC = Path(__file__).parent.parent / "src" / "clarity_chat"


def quiet(event: dict) -> None:
    pass


# --- missing fields, from the Shapes table

# Each record's fields, as data: for each record kind, where each field sits. A path is
# the keys and list indexes from the record to the field. The attachment fields are
# the first rows; the `found` and `search` records join them. A
# call's `message_spans` `added` part entries have no row: resume doesn't read spans, and
# export refuses a log missing one.
SHAPES: dict[str, list[tuple[Any, ...]]] = {
    "turn": [  # `attachments` itself is optional: a turn without it had none (old logs)
        ("framing",),
        ("framing_origin",),
        ("placement",),
        *(
            ("attachments", 0, field)
            for field in (
                "name",
                "kind",
                "bytes",
                "sha256",
                "extractor",
                "unit",
                "total",
                "how",
                "range",
                "marker",
                "text",
                "extracted_sha256",
                "empty_units",
                "control_tokens",
                "has_closing_tag",
                "tokens",
            )  # fmt: skip
        ),
    ],
    "search": [("documents",)],
    "settings": [("label_set",)],  # a `/set label_set` record's snapshot
}
FOUND_KEYS: dict[str, set[str]] = {  # the keys of a turn's `found`
    "found": {
        "method", "searched_for", "words", "ignored", "documents", "engine",
        "considered", "budget", "budget_origin", "parts", "left_out", "matched", "tokens",
    },
    "documents": {"name", "build_id", "original_sha256"},
    "engine": {
        "name", "sqlite", "tokenizer", "weights", "word_rule", "common_words", "query",
    },
    "parts": {
        "id", "document", "ordinal", "title", "page", "text", "sha256", "rank", "score",
        "title_words", "words", "tokens",
    },
    "left_out": {"id", "rank", "score", "why"},
}  # fmt: skip
FOUND_ROWS = [  # the turn's `found`, from FOUND_SHAPE below
    ("turn", path)
    for path in [
        *(("found", key) for key in sorted(FOUND_KEYS["found"])),
        *(("found", "parts", 0, key) for key in sorted(FOUND_KEYS["parts"])),
        *(("found", "left_out", 0, key) for key in sorted(FOUND_KEYS["left_out"])),
        *(("found", "documents", 0, key) for key in sorted(FOUND_KEYS["documents"])),
        *(("found", "engine", key) for key in sorted(FOUND_KEYS["engine"])),
    ]
]
ROWS = [(kind, path) for kind, paths in SHAPES.items() for path in paths] + FOUND_ROWS
TURN_ROWS = [("turn", path) for path in SHAPES["turn"]]


def holds(record: dict, path: tuple[Any, ...]) -> bool:
    """Whether the record has the field's parent: a turn without attachments has none."""
    node: Any = record
    for key in path[:-1]:
        try:
            node = node[key]
        except (KeyError, IndexError, TypeError):
            return False
    return isinstance(node, dict) and path[-1] in node


def drop(record: dict, path: tuple[Any, ...]) -> None:
    node: Any = record
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]


def scripted_chat(session: Session, tmp_path: Path) -> None:
    """One chat that writes every record kind the Shapes table names, on two branches."""
    reading._last = None
    library_add(session.root, b"## Wren\nA made-up bird.\n", "birds.md")
    (session.root / "local").mkdir(exist_ok=True)
    (session.root / "local" / "labels.toml").write_text(
        '[weather]\nsunny = "Made up."\n', encoding="utf-8"
    )
    session.new_conversation("chat")
    session.set_setting("label_set", "weather")
    session.set_search(["birds"])
    session.say("Tell me about the wren")  # found: a part added
    session.say("The wren again")  # found: that part left out, already in the chat
    session.attach(doc())
    session.say("What's in it?")
    session.regen()
    session.undo()
    session.attach(doc("Made-up other.\n", "other.md"), "lines", 1, 1)
    session.say("And this one?")


@pytest.fixture
def chat_mode_session(fetched_root, chat_tokenizer):
    backend = FakeBackend([f" R{i}." for i in range(20)], tokenizer=chat_tokenizer)
    return Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)


@pytest.mark.parametrize(("kind", "path"), ROWS, ids=lambda v: str(v))
def test_a_log_missing_a_field_is_refused_by_resume_and_export(
    chat_mode_session, tmp_path, kind, path
):
    session = chat_mode_session
    scripted_chat(session, tmp_path)
    assert session.conversation is not None
    log = session.conversation.log.path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    dropped = 0
    for row in rows:
        if row.get("type") == kind and holds(row, path):
            drop(row, path)
            dropped += 1
    assert dropped, f"the scripted chat writes no {kind} with {path}"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    session.new_conversation("chat")
    for read in (lambda: session.resume(log), lambda: export_log(session, log)):
        with pytest.raises(ConfigError) as refused:
            read()
        assert str(refused.value).startswith("Can't read the records of"), refused.value


VIEWS = ["thread", "branches", "settings", "pending", "chats"]
READS = ["history", "branches", "settings", "state"]
READS_OF_A_CALL = ["compare", "prompt", "probs"]


@pytest.fixture
def page_chat(fetched_root, chat_tokenizer):
    backend = FakeBackend([f" R{i}." for i in range(20)], tokenizer=chat_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    app = web.make_app(session, SECRET.encode(), port=PORT)
    # A view that raises answers 500, as it would in a browser, rather than raising here.
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
        command(client, "profile", "chat")
        yield client, session


@pytest.mark.parametrize(("kind", "path"), TURN_ROWS, ids=lambda v: str(v))
def test_every_read_and_view_answers_when_a_field_is_missing(page_chat, kind, path):
    """Taken out in memory, as a log resume would refuse: each read answers with a result or
    a refusal, and each view with a page or a refusal; none stops the session."""
    client, session = page_chat
    session.attach(doc())
    call = command(client, "say", "What's in it?").json()["result"]["call"]
    command(client, "regen")
    assert session.conversation is not None and kind == "turn"
    turns = [t for t in session.conversation.turns.values() if holds(t.attached_fields(), path)]
    assert turns
    for turn in turns:  # a Turn's field can't be missing: a top-level one is set to None
        if len(path) > 1:
            drop({"attachments": turn.attachments}, path)
        else:
            setattr(turn, path[0], None)
    stopped = []
    asked = [(name, "") for name in READS] + [(n, call["call_id"]) for n in READS_OF_A_CALL]
    for name, args in asked:
        answer = command(client, name, args).json()
        if answer.get("stopped") or not ("result" in answer or answer.get("type")):
            stopped.append((name, answer))
    views = [f"/view/{name}" for name in VIEWS]
    views += [f"/view/{name}?call={call['call_id']}" for name in ("details", "compare")]
    for view in views:
        response = client.get(view, headers=GET)
        if response.status_code not in (200, 503):
            stopped.append((view, response.status_code, response.text[:200]))
    assert command(client, "state").json().get("result"), "the session stopped"
    assert stopped == []


@pytest.mark.parametrize(("kind", "path"), FOUND_ROWS, ids=lambda v: str(v))
def test_every_read_and_view_answers_when_a_found_field_is_missing(page_chat, kind, path):
    """The same sweep over a searched turn's `found`: with a field taken out in memory, each read
    and view answers or refuses."""
    client, session = page_chat
    reading._last = None
    library_add(session.root, b"## Wren\nA made-up bird.\n", "birds.md")
    session.set_search(["birds"])
    set_budget = command(client, "set", "budget 800").json()  # the chat's budget
    assert set_budget.get("result", {}).get("setting") == {"value": 800, "origin": "chat"}, (
        set_budget
    )
    command(client, "say", "Tell me about the wren")
    call = command(client, "say", "The wren again").json()["result"]["call"]  # left out
    assert session.conversation is not None and kind == "turn"
    turns = [t for t in session.conversation.turns.values() if holds({"found": t.found}, path)]
    assert turns
    for turn in turns:
        drop({"found": turn.found}, path)
    stopped = []
    asked = [(name, "") for name in READS] + [(n, call["call_id"]) for n in READS_OF_A_CALL]
    for name, args in asked:
        answer = command(client, name, args).json()
        if answer.get("stopped") or not ("result" in answer or answer.get("type")):
            stopped.append((name, answer))
    views = [f"/view/{name}" for name in VIEWS]
    views += [f"/view/{name}?call={call['call_id']}" for name in ("details", "compare")]
    for view in views:
        response = client.get(view, headers=GET)
        if response.status_code not in (200, 503):
            stopped.append((view, response.status_code, response.text[:200]))
    assert stopped == []
    # /state answers with a result, or a refusal with a sentence; never an
    # empty answer, and never the session stopping.
    answer = command(client, "state").json()
    assert not answer.get("stopped"), answer
    assert answer.get("result") or str(answer.get("error") or "").strip(), answer


# A tracked call's fields: its [[track]] tables, its readings and their check. Each is taken
# out, or holds something Clarity doesn't write, in memory.
TRACK_ROWS: list[tuple[Any, ...]] = [
    ("request", "track"),
    ("request", "track", 0, "file"),
    ("request", "track", 0, "layers"),
    ("request", "track", 0, "held_out"),
    ("track",),
    ("track", 0, "values"),
    ("checks", "track"),
]
NOT_WRITTEN = [None, "made up", [None], {"unavailable": 5}]


@pytest.fixture
def tracked_page_chat(root, chat_tokenizer):
    from tests.test_steering import steer_root
    from tests.test_track_profile import CALM, tracked

    steer_root(root)
    tracked(root, [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]'])
    backend = FakeBackend([f" R{i}." for i in range(20)], tokenizer=chat_tokenizer)
    backend.name = "transformers"
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
        command(client, "profile", "tracked")
        yield client, session


@pytest.mark.parametrize("path", TRACK_ROWS, ids=lambda v: str(v))
@pytest.mark.parametrize("change", ["missing", *range(len(NOT_WRITTEN))])
def test_every_read_and_view_answers_when_a_track_field_is_missing_or_wrong(
    tracked_page_chat, path, change
):
    """A tracked call's field taken out, or holding a value Clarity doesn't write, in memory:
    each read answers with a result or a refusal, and each view with a page or a refusal."""
    client, session = tracked_page_chat
    call = command(client, "say", "A made-up message.").json()["result"]["call"]
    assert session.conversation is not None
    record = session.conversation.calls[call["call_id"]]
    assert holds(record, path), f"the call has no {path}"
    if change == "missing":
        drop(record, path)
    else:
        node: Any = record
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = NOT_WRITTEN[change]
    stopped = []
    asked = [(name, "") for name in READS] + [(n, call["call_id"]) for n in READS_OF_A_CALL]
    for name, args in asked:
        answer = command(client, name, args).json()
        if answer.get("stopped") or not ("result" in answer or answer.get("type")):
            stopped.append((name, answer))
    views = [f"/view/{name}" for name in VIEWS]
    views += [f"/view/{name}?call={call['call_id']}" for name in ("details", "compare")]
    for view in views:
        response = client.get(view, headers=GET)
        if response.status_code not in (200, 503):
            stopped.append((view, response.status_code, response.text[:200]))
    assert command(client, "state").json().get("result"), "the session stopped"
    assert stopped == []


# The same for a meaning found (the Shapes table): each top-level field, each part's,
# each document's and the query's, taken out; `engine` checked as one value (a leaf changed
# breaks its setup hash); and a field of the other method's found, put in.
MEANING_FOUND_KEYS: dict[str, set[str]] = {
    "found": {
        "method", "searched_for", "documents", "engine", "query", "min_similarity",
        "min_similarity_origin", "considered", "budget", "budget_origin", "parts",
        "left_out", "matched", "tokens",
    },
    "documents": {"name", "build_id", "original_sha256", "vectors_sha256"},
    "query": {"tokens", "sha256"},
    "parts": {
        "id", "document", "ordinal", "title", "page", "text", "sha256", "rank", "score",
        "tokens",
    },
}  # fmt: skip
MEANING_ROWS: list[tuple[Any, ...]] = [
    *(("found", key) for key in sorted(MEANING_FOUND_KEYS["found"])),
    *(("found", "parts", 0, key) for key in sorted(MEANING_FOUND_KEYS["parts"])),
    *(("found", "documents", 0, key) for key in sorted(MEANING_FOUND_KEYS["documents"])),
    *(("found", "query", key) for key in sorted(MEANING_FOUND_KEYS["query"])),
]


def meaning_log(session: Session) -> Path:
    from tests.test_meaning import GLOSSARY, MEANING, profile

    reading._last = None
    profile(session.root, "meaning", MEANING)
    library_add(session.root, GLOSSARY.encode(), "notes.md")
    session.new_conversation("meaning")
    session.say("How do leaves turn light into sugar?")
    session.say("Why does rock wear away?")
    assert session.conversation is not None
    return session.conversation.log.path


def refused_by_resume_and_export(session: Session, log: Path, change) -> None:
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    changed = sum(
        bool(row.get("type") == "turn" and "found" in row and change(row)) for row in rows
    )
    assert changed, "the chat wrote no searched turn this change applies to"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    session.new_conversation("chat")
    for read in (lambda: session.resume(log), lambda: export_log(session, log)):
        with pytest.raises(ConfigError) as refused:
            read()
        assert str(refused.value).startswith("Can't read the records of"), refused.value


@pytest.fixture
def meaning_session(fetched_root, chat_tokenizer):
    backend = FakeBackend([f" R{i}." for i in range(20)], tokenizer=chat_tokenizer)
    return Session(
        fetched_root,
        backend=backend,
        tokenizer_loader=lambda r, v: chat_tokenizer,
        embedder=FakeEmbedder(),  # ty: ignore[invalid-argument-type]
    )


@pytest.mark.parametrize("path", MEANING_ROWS, ids=lambda v: str(v))
def test_a_meaning_log_missing_a_field_is_refused_by_resume_and_export(meaning_session, path):
    log = meaning_log(meaning_session)
    refused_by_resume_and_export(
        meaning_session, log, lambda row: holds(row, path) and drop(row, path) is None
    )


def changed_leaf(row: dict) -> bool:
    if not holds(row, ("found", "engine", "device")):
        return False
    row["found"]["engine"]["device"] = "CPU"  # setup no longer the hash of the rest
    return True


def missing_leaf(row: dict) -> bool:
    if not holds(row, ("found", "engine", "flags", "pooling")):
        return False
    del row["found"]["engine"]["flags"]["pooling"]
    return True


def holding_words(row: dict) -> bool:
    if row["found"].get("method") != "meaning":
        return False
    row["found"]["words"] = ["leaves"]
    return True


@pytest.mark.parametrize("change", [changed_leaf, missing_leaf, holding_words])
def test_a_meaning_found_s_engine_is_one_value_and_holds_no_words(meaning_session, change):
    log = meaning_log(meaning_session)
    refused_by_resume_and_export(meaning_session, log, change)


def test_a_words_found_holding_a_query_is_refused(chat_mode_session, tmp_path):
    session = chat_mode_session
    scripted_chat(session, tmp_path)
    assert session.conversation is not None
    log = session.conversation.log.path

    def holding_a_query(row: dict) -> bool:
        row["found"]["query"] = {"tokens": 3, "sha256": "0" * 64}
        return True

    refused_by_resume_and_export(session, log, holding_a_query)


# --- no terminal command in a page sentence

COMMAND = re.compile(r"(?:^|[\s(\"'“‘`])(/[a-z][a-z_]*\b|clarity [a-z]+\b|--[a-z][a-z-]*)")


class Text(HTMLParser):
    """A template's text nodes and the attributes a person reads or hears."""

    SPOKEN = ("aria-label", "title", "placeholder", "alt")

    def __init__(self) -> None:
        super().__init__()
        self.found: list[str] = []

    def handle_data(self, data: str) -> None:
        self.found.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value and (name in self.SPOKEN or (name.startswith("data-") and " " in value)):
                self.found.append(value)


def template_text(source: str) -> list[str]:
    source = re.sub(r"\{#.*?#\}", "", source, flags=re.S)
    source = re.sub(r"\{%.*?%\}|\{\{.*?\}\}", " ", source, flags=re.S)
    parser = Text()
    parser.feed(source)
    return parser.found


def js_strings(source: str) -> list[str]:
    """app.js's string literals, comments and regular expressions skipped; a template
    literal's `${…}` dropped."""
    found, i, n = [], 0, len(source)
    while i < n:
        c = source[i]
        if source.startswith("//", i):
            i = source.find("\n", i)
            i = n if i < 0 else i
        elif source.startswith("/*", i):
            i = source.index("*/", i) + 2
        elif c == "/" and source[:i].rstrip()[-1:] in tuple("(,=:[!&|?{};"):
            i += 1  # a regular expression: skip to its closing slash, past any [class]
            in_class = False
            while i < n and (source[i] != "/" or in_class):
                if source[i] == "\\":
                    i += 1
                elif source[i] in "[]":
                    in_class = source[i] == "["
                i += 1
            i += 1
        elif c in "\"'`":
            j, text, depth = i + 1, [], 0
            while j < n:
                if source[j] == "\\":
                    text.append(source[j : j + 2])
                    j += 2
                elif c == "`" and source.startswith("${", j):
                    depth, j = 1, j + 2
                    while j < n and depth:
                        depth += {"{": 1, "}": -1}.get(source[j], 0)
                        j += 1
                    text.append("\0")  # not text: a string that's all paths stays one
                elif source[j] == c:
                    break
                else:
                    text.append(source[j])
                    j += 1
            found.append("".join(text))
            i = j + 1
        else:
            i += 1
    return found


ERRORS = {"ConfigError", "ContextError", "DocumentRefused", "DoesntFit", "Refused", "BackendError"}

# Refusals that name a terminal command but can't reach the page: the page never sends the
# command, or never sends it in that form. Each is said here, with why.
TERMINAL_ONLY = {
    "clarity document try searches by words only; /try in a chat searches by meaning.": (
        "only `clarity document try` raises it; the page has no such command"
    ),
    "llama-server's /props failed after startup: ": "a llama-server endpoint, not a command",
    "Usage: /regen [N], where N is a whole number of replies, 1 or more; or /regen same.": (
        "the page sends a number it checked, or none"
    ),
    "Usage: /branches [all]": "the page sends none, or all",
    **dict.fromkeys(
        (
            "/sweep doesn't take seed: /regen N makes replies at new seeds.",
            "/sweep doesn't take ctx_size: /regen same doesn't compare it, so no reply would "
            "be made.",
            "/sweep doesn't take : a regenerated reply sends your message as it stands, so  "
            "wouldn't change it.",
            "/sweep: unknown setting . Known: .",
            "Only steering_scale has values to try by default: give the values after the "
            "name, as in /sweep temperature 0.2 1.2.",
            "Only steering_scale has values to try by default: give the values after the "
            "name, as in /sweep samplers top_k,temperature min_p,temperature.",
            '/sweep: a quote in the values isn\'t closed. Close it, as in /sweep prefill "Well," '
            '"So,".',
            "/sweep:  has text right after its closing quote. Put a space between values, as "
            'in /sweep prefill "Well," "So,".',
        ),
        "the page sends /sweep with no setting but steering_scale",
    ),
    "The strength is 0 in this chat and its profile, so there's none to try values around. "
    "Give the values to try, as in /sweep steering_scale 2 4.": (
        "Try strengths waits, and says why, when the strength is 0 in the chat and the profile"
    ),
    "Usage: /edit [--drop N]... [--] TEXT": "the page's Edit sends no empty text",
    "Usage: /continue TEXT": "the page's Continue sends no empty text",
    "--drop : this message has no attachments.": "the page's × is drawn only on attachments",
    "--drop : this message has . Use a number from 1 to .attachment": (
        "the page's × sends the place of an attachment it drew"
    ),
    "Usage: /try TEXT": "the try box runs no empty message",
    "Usage: /set NAME [VALUE]": "the page's rows always name their setting",
    "/set: label_set takes one name, so  is left over. Usage: /set label_set [NAME]": (
        "Settings' Labels section sends one set's name, which has no space"
    ),
    "Usage: /title TEXT": "the page's Rename sends no empty title",
    "Usage: /switch TURN_ID": "the page sends a branch's turn ID",
    "Usage: /resume ID": "the page sends a log ID",
    "Usage: /profile NAME": "the picker sends a profile's name",
    "Usage: /note [CALL_ID] TEXT": "the page's note box sends no empty note",
    ": /documents add PATH NAME.": "the page sends an upload, named in its box",
    "Usage: /compare [CALL_ID]": "the page sends one call ID",
    "/resume takes a conversation ID from /chats, not a path.": "the page sends a log ID",
    "Usage: /prompt [CALL_ID]": "the page sends one call ID",
    "Usage: /probs [CALL_ID]": "the page sends one call ID",
    "/export takes no path. /export inspect writes the conversation for Inspect, to "
    "logs/exports/ID.eval.": "the page sends none",
    "Usage: /replay [CALL_ID]": "the page sends one call ID",
    "/profile takes a profile name from profiles/ or local/profiles/, not a path.": (
        "the page sends a name from /profiles"
    ),
    "/profiles check takes a profile name from profiles/ or local/profiles/, not a path.": (
        "the page sends a name from /profiles"
    ),
    "/pairs takes a profile name from profiles/ or local/profiles/, not a path.": (
        "the view sends a profile name it checked, never a path"
    ),
    "Usage: /pairs [NAME [PROFILE]]": "the page sends /pairs, or one name the view checked",
    "Usage: /pairs save NAME, then the text on the next lines": (
        "the page's Save sends one checked name, then the text"
    ),
    "Usage: /vector make NAME PROFILE": (
        "no page sends /vector yet; the Steering pairs page's Make (Part 2) sends listed names"
    ),
    "/vector make takes a profile name from profiles/ or local/profiles/, not a path.": (
        "no page sends /vector yet; the Steering pairs page's Make (Part 2) sends listed names"
    ),
    "Usage: /steer NAME DRAFTER TARGET, then the description on the next lines; or /steer NAME "
    "TARGET": "no page sends /steer yet; the Steer a model page (Part 2) sends listed names",
    "/steer takes profile names from profiles/ or local/profiles/, not paths.": (
        "no page sends /steer yet; the Steer a model page (Part 2) sends listed names"
    ),
    **dict.fromkeys(
        (
            "Usage: /track NAME TARGET",
            "/track takes a profile name from profiles/ or local/profiles/, not a path.",
            " is in  mode; /track tries a vector on a chat-mode profile.",
            "No vector named  was made on . Make one with /steer, then run this again.",
        ),
        "/track runs in a terminal chat; the page has no form that starts one",
    ),
    "Unknown command /. /help lists them.": "the page sends only commands in the table",
    "--attach names  twice. Name each file once.": "clarity chat --attach only",
    "Usage: /cancel": "the page sends none, or an upload ID",
    " isn't a log name Clarity writes, so it can't name the export. Pass --out PATH.": (
        "the page exports the open chat, a log Clarity wrote"
    ),
    "/set: unknown setting . Known: .": "the page sends names from /settings",
    "No conversation or log file . `clarity chats` lists conversations; name a run by "
    "its folder, runs/RUN_ID.": ("the page exports the open chat, and opens chats it listed"),
    "This conversation has no turn . /branches lists them.": (
        "the page switches to turns it drew from /branches; a stale one needs another tab, "
        "which the page refuses"
    ),
    "Usage: /documents [add PATH [NAME]]": ("the page sends /documents, or add with an upload ID"),
    " isn't set in this chat. Usage: /set NAME VALUE": "the page resets only a changed row",
    "Setup needs the cmake in its own environment. Run it as: uv run --group setup clarity "
    "setup": "only `clarity setup` raises it, and setup has no page (v0.4.2)",
    " Run clarity setup without --steering to set up the chat.": (
        "only `clarity setup --steering` raises it, and setup has no page"
    ),
    "models.lock doesn't list 's files, so setup can't size it. Run clarity fetch , then run "
    "setup again.": "only `clarity setup` raises it, and setup has no page",
    "Export for Inspect needs the inspect extra: run uv sync --extra inspect (add --extra hf "
    "if you use the Transformers backend), then try again.": (
        "a setup step outside Clarity, as the torch sentence is; the page has no Inspect "
        "control and reaches it only through a scripted POST /command"
    ),
    "Export for Inspect is pinned to inspect_ai , and  is installed. Run uv sync --extra "
    "inspect to install the pinned version.": ("a setup step outside Clarity, as above (v0.4.3)"),
}


def refusals() -> list[tuple[str, int, str]]:
    """Each refusal's constant text, by file and line: the strings in `raise ERROR(…)`."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name in ("cli.py", "batch.py") and path.parent == SRC:
            continue  # the terminal's own output
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            # A command's usage line, raised by needs():
            # a view that sends an empty argument would show it.
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", "") == "needs"
                and len(node.args) == 2
                and isinstance(node.args[1], ast.Constant)
            ):
                found.append((path.name, node.lineno, f"Usage: {node.args[1].value}"))
            if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)):
                continue
            called = node.exc.func
            name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", "")
            if name in ERRORS:
                parts = [
                    n.value
                    for n in ast.walk(node.exc)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                ]
                found.append((path.name, node.lineno, "".join(parts)))
    return found


def page_sentences() -> list[tuple[str, str]]:
    sentences = []
    for path in [
        *sorted((SRC / "web_templates").glob("*.html")),
        SRC / "web_static" / "index.html",
    ]:
        sentences += [(path.name, t) for t in template_text(path.read_text(encoding="utf-8"))]
    js = (SRC / "web_static" / "app.js").read_text(encoding="utf-8")
    sentences += [("app.js", s) for s in js_strings(js) if " " in s]
    sentences += [(f"SENTENCES[{k!r}]", v) for k, v in SENTENCES.items()]
    sentences += [
        (f"{name}:{line}", text) for name, line, text in refusals() if text not in TERMINAL_ONLY
    ]
    # Meaning search's refusals in the page's words: problem_words returns them,
    # so no raise holds them. The terminal's fetch sentence is the terminal's only.
    sentences += [
        (f"problem_words[{p['state']}]", problem_words(p, terminal=False, where="chat", at_send=a))
        for p in MEANING_PROBLEMS
        for a in (False, True)
    ]
    return sentences


MEANING_PROBLEMS = [
    {"state": "no_embedder"},
    {"state": "embedder", "why": "The embedder didn't start: made up."},
    {"state": "too_long", "tokens": 9104},
    {"state": "too_long", "tokens": 9104, "document": "notes", "ordinal": 2, "title": "Made up",
     "page": None},
]  # fmt: skip


def test_the_scan_sees_meaning_search_s_page_words():
    seen = [text for where, text in page_sentences() if where.startswith("problem_words[")]
    assert any(text.startswith("Meaning search needs bge-m3") for text in seen)
    assert any(text.startswith("Your message is too long for meaning search") for text in seen)


def test_the_scan_sees_the_page_s_sentences():
    """The scanner reads each source: an empty one would pass every check below."""
    seen = {where.split(":")[0].split("[")[0] for where, _ in page_sentences()}
    assert {"index.html", "thread.html", "attach.html", "app.js", "SENTENCES"} <= seen
    assert any(text == "Choose another file" for _, text in page_sentences())
    assert any("No attachment" in text for _, text in page_sentences())


def test_no_page_sentence_names_a_terminal_command():
    named = [
        (where, COMMAND.findall(text), text.strip()[:100])
        for where, text in page_sentences()
        if COMMAND.search(text)
    ]
    assert named == []


def test_each_terminal_only_refusal_is_still_raised():
    """An entry whose sentence has changed would hide nothing and should go."""
    raised = {text for _, _, text in refusals()}
    assert sorted(set(TERMINAL_ONLY) - raised) == []


# --- accepted and logged means resumable, exportable, replayable


def write_chat(name: str, c: Commands, backend: FakeBackend, tmp_path: Path) -> None:
    """A chat that uses `name`, the command that writes the record."""
    path = tmp_path / "notes.md"
    path.write_text("Made-up line one.\nMade-up line two.\n", encoding="utf-8")
    run = lambda line: c.run(*line.partition(" ")[::2], quiet)  # noqa: E731
    run("profile chat")
    if name in ("thinking", "think tags"):  # replies with reasoning, Gemma 4's or in tags
        run("set max_tokens 200")
    first = run("say Hello there")["call"]["call_id"]
    if name in ("thinking", "think tags"):
        run("regen")
        run("say And then?")
    elif name == "regen":
        run("regen")
    elif name == "edit":
        run("edit Hello again")
    elif name == "set":
        run("set temperature 0.3")
        run("say And now?")
    elif name == "title":
        run("title A made-up title")
    elif name == "mark":
        run(f"mark {first} landed")
    elif name == "note":
        run(f"note {first} A made-up note.")
    elif name == "attach":
        run(f"attach {path}")
        run("say What's in it?")
        run(f"attach {path} lines 2-2")
        run("say And the second line?")
    elif name == "search":
        run(f"documents add {path} notes")
        run("search notes")
        sent = run("say Tell me about line one")["call"]  # a part goes in
        assert '<part document="notes">' in sent["prompt_text"]
        run("search none")
        run("say Without it?")
    elif name == "meaning":  # a chat searching by meaning, FakeEmbedder's
        from tests.test_meaning import GLOSSARY, MEANING, profile

        profile(c.session.root, "meaning", MEANING)
        library_add(c.session.root, GLOSSARY.encode(), "notes.md")
        run("profile meaning")
        assert c.session.conversation is not None
        assert c.session.conversation.search_method == "meaning"
        sent = run("say How do leaves turn light into sugar?")["call"]
        assert '<part document="notes"' in sent["prompt_text"]
    elif name == "set search":  # the chat keys, then a message by each method
        from tests.test_meaning import GLOSSARY, MEANING, profile, raised

        profile(c.session.root, "meaning", MEANING)
        library_add(c.session.root, GLOSSARY.encode(), "notes.md")
        run("profile meaning")
        for line in ("budget 800", "min_similarity 0.6", "search_method words"):
            refused = raised(lambda line=line: run(f"set {line}"))
            assert refused is None, f"set {line}: {refused}"
        run("say How do leaves turn light into sugar?")
        run("set search_method meaning")
        run("say Why does rock wear away?")
    elif name == "set ctx_size":  # calls at two sizes, the size set back
        run("set ctx_size 4096")
        run("say At the smaller size?")
        run("set ctx_size")
        run("say And back?")
        assert backend.ctx_sizes == [8192, 4096, 8192], backend.ctx_sizes
    elif name == "set label_set":  # a set, a reply, the reset, a reply
        (c.session.root / "local").mkdir(exist_ok=True)
        labels = '[weather]\nsunny = "Made up."\ncloudy = ""\n'
        (c.session.root / "local" / "labels.toml").write_text(labels, encoding="utf-8")
        from tests.test_meaning import raised

        refused = raised(lambda: run("set label_set weather"))
        assert refused is None, f"set label_set weather: {refused}"
        run("say Which label?")
        run("set label_set")
        run("say And now?")
    elif name == "failed call":
        backend.fail_with = "made-up failure"
        with pytest.raises(BackendError):
            run("say Are you there?")
        backend.fail_with = None
        run("say Again?")


WRITERS = [
    "say", "regen", "edit", "set", "title", "mark", "note", "attach", "failed call", "search",
    "meaning", "set search", "set ctx_size", "set label_set", "thinking", "think tags",
]  # fmt: skip


@pytest.mark.parametrize("name", WRITERS)
def test_a_chat_that_uses_it_resumes_exports_and_replays(
    fetched_root, chat_tokenizer, gemma_tokenizer, think_tokenizer, tmp_path, name
):
    replies = [f" R{i}." for i in range(20)]
    if name == "thinking":
        replies = [f"<|channel>thought\nMade-up {i}.<channel|>R{i}." for i in range(20)]
        chat_tokenizer = gemma_tokenizer
    if name == "think tags":
        replies = [f"<think>\nMade-up {i}.\n</think>\n\nR{i}." for i in range(20)]
        chat_tokenizer = think_tokenizer
    backend = FakeBackend(replies, tokenizer=chat_tokenizer)
    session = Session(
        fetched_root,
        backend=backend,
        tokenizer_loader=lambda r, v: chat_tokenizer,
        embedder=FakeEmbedder(),  # ty: ignore[invalid-argument-type]
    )
    write_chat(name, Commands(session), backend, tmp_path)
    assert session.conversation is not None
    log = session.conversation.log.path
    session.new_conversation("chat")
    record = session.resume(log)
    assert record["render"] is None or record["render"]["identical"], record["render"]
    exported = export_log(session, log)["path"]
    assert exported
    assert export_chat(session, log)["path"]
    if name == "meaning":  # each row's found names its method
        rows = [
            json.loads(line) for line in Path(exported).read_text(encoding="utf-8").splitlines()
        ]
        assert {f["method"] for row in rows for f in row.get("found") or []} == {"meaning"}
    calls = [r for r in read_records(log) if r["type"] == "call" and r.get("turn_id")]
    assert calls
    if name == "thinking":  # each reply kept its reasoning through the resume
        reasoning = [t.get("reasoning") for t in session.history() if t["role"] == "assistant"]
        assert reasoning == ["Made-up 1.", "Made-up 2."], reasoning
    if name == "think tags":  # the newline before `</think>` stays in the reasoning
        reasoning = [t.get("reasoning") for t in session.history() if t["role"] == "assistant"]
        assert reasoning == ["Made-up 1.\n", "Made-up 2.\n"], reasoning
    if name == "set ctx_size":  # set back, so resumed at the logged size
        assert session.conversation is not None
        assert session.conversation.ctx_size.to_json() == {"value": 8192, "origin": "log"}
        assert [call["n_ctx"] for call in calls] == [8192, 4096, 8192]
    for call in calls:  # Details
        assert Commands(session).run("prompt", call["call_id"], quiet)
    for call in calls:  # with no chat open, as `clarity replay` does
        again = FakeBackend([call["output_text"]], tokenizer=chat_tokenizer)
        fresh = Session(  # replay never searches: an embedder used fails the test
            fetched_root,
            backend=again,
            tokenizer_loader=lambda r, v: chat_tokenizer,
            embedder=Untouchable(),  # ty: ignore[invalid-argument-type]
        )
        assert fresh.replay(log, call["call_id"])["identical"], (name, call["call_id"])


# --- a turn's `found`: what a search adds to a turn

FOUND_SHAPE = FOUND_KEYS


def test_found_has_the_shapes_table_s_keys():
    import sqlite3

    from clarity_chat.documents import fill, search_documents
    from tests.conftest import FRAMING
    from tests.test_documents_found import counting_room
    from tests.test_documents_search import loaded

    text = "\n\n".join(f"## Wren {i}\nA made-up wren, number {i}." for i in range(12))
    docs = [loaded("birds", text)]
    room, _ = counting_room()
    found = fill(room, "wren", [], FRAMING, search_documents(docs, "wren"), 10**6, "default")
    assert set(found) == FOUND_SHAPE["found"]
    assert set(found["documents"][0]) == FOUND_SHAPE["documents"]
    assert set(found["engine"]) == FOUND_SHAPE["engine"]
    assert set(found["parts"][0]) == FOUND_SHAPE["parts"]
    assert set(found["left_out"][0]) == FOUND_SHAPE["left_out"]
    assert (found["engine"]["name"], found["engine"]["sqlite"]) == (
        "sqlite-fts5",
        sqlite3.sqlite_version,
    )


# --- a refusal holds on every way into a chat

# A refusal that holds on one way into a chat and not on another is a class of its own: a
# fix lands on the path it was found on, and the others keep the old behaviour. Each way in
# (ENTRY_PATHS) is driven as a person would: the command line through cli.main, a chat's
# commands through the terminal's loop, `--json` and the page. Each refusal (REFUSALS)
# makes its fault in a project with one logged chat, on the `chat` profile, and gives the
# one sentence every way in must say.

MADE_UP_FAILURE = "a made-up failure at start"


class FailingBackend(FakeBackend):
    """The fake, as the backend the logged chat used, whose start can fail as a model's can."""

    def __init__(self, world: World, name: str) -> None:
        super().__init__([f" R{i}." for i in range(20)], tokenizer=world.tokenizer)
        self.world, self.name = world, name

    def start(self, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        from clarity_chat.profiles import NotFetched

        model, weights = args[0], args[1]
        if self.name == "llama.cpp" and not weights.is_file():  # LlamaCppBackend.start's stat
            raise NotFetched(model.name, weights)
        if self.world.start_fails:
            raise RuntimeError(MADE_UP_FAILURE)
        return super().start(*args, **kwargs)


class World:
    """A project with one logged chat on the `chat` profile, its log and its call."""

    def __init__(self, root: Path, tokenizer, dated, monkeypatch, capsys) -> None:
        self.root, self.tokenizer, self.dated = root, tokenizer, dated
        self.monkeypatch, self.capsys = monkeypatch, capsys
        self.backend_name = "llama.cpp"
        self.start_fails = False
        self.log = Path()
        self.call_id = ""
        self.openings = root / "openings.txt"
        self.openings.write_text("A made-up opening.\n", encoding="utf-8")
        self.pairs = root / "local" / "pairs" / "brief.toml"  # read by `make`, by path or name
        self.pairs.parent.mkdir(parents=True)
        self.pairs.write_text(PAIRS, encoding="utf-8")
        self.held = contextlib.ExitStack()  # another Clarity's lock, when a refusal takes it

    def load(self, repo: str, revision: str):
        return self.dated if repo == DATED_REPO else self.tokenizer

    def session(self, root: Path | None = None, logs_dir: Path | None = None, **_: Any) -> Session:
        backend = FailingBackend(self, self.backend_name)
        return Session(self.root, backend=backend, logs_dir=logs_dir, tokenizer_loader=self.load)

    def write_chat(self) -> None:
        session = self.session()
        session.new_conversation("chat")
        self.call_id = session.say("Hello there").record["call_id"]
        assert session.conversation is not None
        self.log = session.conversation.log.path
        session.close()

    def profile(self, change) -> None:
        path = self.root / "profiles" / "chat.toml"
        path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

    def lock(self, change) -> None:
        path = self.root / "local" / "models.lock"
        lock = json.loads(path.read_text(encoding="utf-8"))
        change(lock["models"]["tiny"])
        path.write_text(json.dumps(lock, indent=2), encoding="utf-8")


DATED_REPO = "test/dated"
PAIRS = (
    'description = "Plain replies against ornate ones."\nauthor = "me"\n'
    'messages = ["Boil an egg?", "Pack for a hike?"]\n'
    '[[systems]]\npositive = "Reply plainly."\nnegative = "Reply ornately."\n'
)


# --- the ways in: each makes the fault where a person would meet it (after the steps that
# come first), then returns what it said. In each command, {stem}, {log} and {call} name the
# logged chat, and {openings} a file of openings.


def named(world: World, text: str) -> str:
    return text.format(
        stem=world.log.stem,
        log=world.log,
        call=world.call_id,
        openings=world.openings,
        pairs=world.pairs,
    )


def shell(*args: str):
    """A `clarity` command, from cli.main: a refused one fails, and says why on stderr."""

    def run(world: World, plant, refused: bool) -> str:
        from clarity_chat import cli

        plant()
        world.monkeypatch.setattr(cli, "Session", world.session)
        world.monkeypatch.setattr(cli, "prompt_reader", lambda: lambda default: "/quit")
        status = cli.main(["--root", str(world.root), *(named(world, a) for a in args)])
        said = world.capsys.readouterr()
        if not refused:
            return said.out + said.err
        assert status == 1, said
        return said.err

    return run


def terminal(resume: str | None, line: str):
    """A chat in the terminal on the `text` profile, or resuming the logged chat; then `line`."""

    def run(world: World, plant, refused: bool) -> str:
        from clarity_chat.cli import ChatLoop

        written: list[str] = []
        chat = ChatLoop(
            world.session(), "text", lambda _: "", written.append, resume and named(world, resume)
        )
        chat.start()
        written.clear()
        plant()
        chat.handle(named(world, line))
        return "".join(written)

    return run


def as_json(*commands: str):
    """A `--json` chat: the first command opens it, the last one meets the fault.

    The first command is the start (`clarity chat --json --profile` or `--resume`), which
    JsonChat knows by identity, so `starts` holds the very dict that `execute` gets. The rest
    are typed. A refused start ends the session as failed; an exempt one doesn't.
    """

    def run(world: World, plant, refused: bool) -> str:
        import io

        from clarity_chat.json_chat import JsonChat

        out = io.StringIO()
        chat = JsonChat(world.session(), io.BytesIO(), out)
        sent = []
        for c in commands:
            name, _, args = named(world, c).partition(" ")  # `new` has no args
            sent.append({"command": name, "args": args})
        chat.starts = [sent[0]]
        for c in sent[:-1]:
            chat.execute(c)
        plant()
        chat.execute(sent[-1])
        if len(sent) == 1:
            assert chat.failed == refused, "a start that fails ends the session; only that"
        events = [json.loads(line) for line in out.getvalue().splitlines()]
        return "\n".join(e["message"] for e in events if e["event"] == "error")

    return run


def page(*commands: str):
    """The page's commands, in order; the last one meets the fault, and the session runs on."""

    def run(world: World, plant, refused: bool) -> str:
        app = web.make_app(world.session(), SECRET.encode(), port=PORT)
        with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
            for c in commands[:-1]:
                assert "result" in command(client, *named(world, c).split(" ", 1)).json()
            plant()
            answer = command(client, *named(world, commands[-1]).split(" ", 1)).json()
            assert command(client, "state").json().get("result"), "the session stopped"
        return str(answer.get("error"))

    return run


ENTRY_PATHS = {
    "new chat": shell("chat", "--profile", "chat"),
    "new chat, --json": as_json("profile chat"),
    "/new": terminal("{stem}", "/new"),
    "/new, --json": as_json("resume {stem}", "new"),
    "/new, page": page("resume {stem}", "new"),
    "/profile": terminal(None, "/profile chat"),
    "/profile, --json": as_json("profile text", "profile chat"),
    "/profile, page": page("profile text", "profile chat"),
    "resume": shell("chat", "--resume", "{stem}"),
    "resume, --json": as_json("resume {stem}"),
    "/resume": terminal(None, "/resume {stem}"),
    "/resume, --json": as_json("profile text", "resume {stem}"),
    "/resume, page": page("resume {stem}"),
    "/replay": terminal("{stem}", "/replay {call}"),
    "/replay, --json": as_json("resume {stem}", "replay {call}"),
    "/replay, page": page("resume {stem}", "replay {call}"),
    "clarity replay": shell("replay", "{log}", "{call}"),
    "batch run": shell("run", "--openings", "{openings}", "--profiles", "chat"),
    # The docs' other ways in.
    "new chat, --attach": shell("chat", "--profile", "chat", "--attach", "{openings}"),
    "/resume the open chat": terminal("{stem}", "/resume {stem}"),
    "Start the model again, page": page("resume {stem}", "resume {stem}"),
    "/set ctx_size": terminal("{stem}", "/set ctx_size 4096"),
    "/set ctx_size, --json": as_json("resume {stem}", "set ctx_size 4096"),
    "/set ctx_size, page": page("resume {stem}", "set ctx_size 4096"),
    "clarity vector make": shell("vector", "make", "{pairs}", "--profile", "chat"),
    "/vector make": terminal(None, "/vector make brief chat"),
    "/vector make, --json": as_json("profile text", "vector make brief chat"),
    "/vector make, page": page("profile text", "vector make brief chat"),
}


# --- the refusals: each sets the chat up (before it's logged), then makes its fault and
# returns the sentence every way in must give


def on_transformers(world: World) -> None:
    """The `chat` profile on the Transformers backend, its official weights fetched."""
    world.backend_name = "transformers"
    world.profile(lambda t: t.replace('backend = "llama.cpp"', 'backend = "transformers"'))
    source = world.root / "models" / "tiny" / "source"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"made-up weights")
    world.lock(lambda entry: entry.update(source_dir="models/tiny/source"))


def gguf_gone(world: World) -> str:
    from clarity_chat.profiles import NotFetched

    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    gguf.unlink()
    return str(NotFetched("tiny", gguf))


def official_weights_gone(world: World) -> str:
    from clarity_chat.profiles import NotFetched

    config = world.root / "models" / "tiny" / "source" / "config.json"
    config.unlink()
    return str(NotFetched("tiny", config))


def start_fails(world: World) -> str:
    world.start_fails = True
    return f"tiny didn't start (RuntimeError: {MADE_UP_FAILURE})."


READY_GGUF = f"""
[ready]
route = "gguf"
repo = "test/ready-gguf"
revision = "{"1" * 40}"
file = "ready.gguf"
sha256 = "{"0" * 64}"
tokenizer_repo = "test/ready"
tokenizer_revision = "{"2" * 40}"
"""


def a_ready_made_gguf(world: World) -> None:
    """A ready-made GGUF in models.toml, which a running session reads only at its start."""
    with (world.root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(READY_GGUF)


def ready_made_gguf(world: World) -> str:
    from clarity_chat.models import no_bf16

    world.profile(
        lambda t: t.replace('model = "tiny"', 'model = "ready"').replace(
            'backend = "llama.cpp"', 'backend = "transformers"'
        )
    )
    return f"Profile chat: {no_bf16('ready', 'gguf', None)}"


def not_utf8(world: World) -> str:
    path = world.root / "profiles" / "chat.toml"
    path.write_bytes(b'mode = "chat"\n# \xff\n')
    return f"{path} can't be read (not UTF-8 text)."


def no_recommended(world: World) -> str:
    from clarity_chat.models import model_files
    from clarity_chat.profiles import fetch_hint

    world.lock(lambda entry: entry.pop("recommended"))
    lock = model_files(world.root, "tiny")[1]
    return f"{lock} has no recommended settings for tiny. {fetch_hint('tiny')}"


def undated_template(world: World) -> str:
    from clarity_chat.render import undated

    pin = f'template_repo = "{DATED_REPO}"\ntemplate_revision = "{"2" * 40}"\n'
    world.profile(lambda t: t.replace('mode = "chat"\n', f'mode = "chat"\n{pin}'))
    return undated("chat")


def too_large(world: World) -> str:
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf

    world.monkeypatch.setattr(steer, "torch_installed", lambda: True)
    world.monkeypatch.setattr(transformers_hf, "metal_limit", lambda: 1)
    refusal = transformers_hf.memory_refusal("tiny", len(b"made-up weights"))
    assert refusal
    return refusal


def torch_wont_import(world: World) -> str:
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf

    def broken() -> int:
        raise OSError("a made-up library torch loads is missing")

    world.monkeypatch.setattr(steer, "torch_installed", lambda: True)
    world.monkeypatch.setattr(transformers_hf, "metal_limit", broken)
    then = "quit Clarity and run this in Clarity's folder, then start Clarity again"
    return steer.torch_wont_import(OSError("a made-up library torch loads is missing"), then)


def gguf_resized(world: World) -> str:
    """Every way in says the sizes, and the fetch hint after them: only a fetch mends it."""
    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    size = gguf.stat().st_size
    with gguf.open("ab") as f:
        f.write(b" and more")
    return (
        f"{gguf} changed since it was fetched: it has {size + 9:,} bytes, and "
        f"local/models.lock says {size:,}. "
    )


def gguf_rewritten(world: World) -> str:
    """Other bytes of the same size, written later: a start that sees the time hashes them."""
    import os

    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    gguf.write_bytes(b"GGUF other weights"[: gguf.stat().st_size])
    stat = gguf.stat()
    os.utime(gguf, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    return f"{gguf} changed since it was fetched"


def hashed_in_lock(world: World) -> None:
    """The lock holds the GGUF's real sha256 (the fake fetch writes zeros)."""
    from clarity_chat.models import sha256_file

    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    world.lock(lambda entry: entry["gguf"].update(sha256=sha256_file(gguf)))


def gguf_touched(world: World) -> str:
    """Its time changed, its bytes the same (a copy or `touch`)."""
    import os

    from clarity_chat.profiles import run_hint

    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    stat = gguf.stat()
    os.utime(gguf, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    return (
        f"{gguf} changed since it was fetched (its modified time differs from "
        f"local/models.lock). {run_hint('verify tiny')}"
    )


def pin_moved(world: World) -> str:
    from clarity_chat.profiles import fetch_hint

    world.lock(lambda entry: entry.update(revision="1" * 40))
    return (
        f"local/models.lock has 'tiny' with revision = \"{'1' * 40}\", but models.toml says "
        f'revision = "0123456789abcdef0123456789abcdef01234567". {fetch_hint("tiny")}'
    )


def unknown_key(world: World) -> str:
    world.profile(lambda t: 'colour = "blue"\n' + t)
    return "unknown key colour"


def unknown_label_set(world: World) -> str:
    (world.root / "local" / "labels.toml").write_text(
        '[weather]\nsunny = "Made up."\n', encoding="utf-8"
    )
    world.profile(lambda t: t.replace('mode = "chat"\n', 'mode = "chat"\nlabel_set = "moods"\n'))
    return "label_set moods isn't a set in local/labels.toml. Its sets: weather."


def missing_document(world: World) -> str:
    world.profile(
        lambda t: t.replace(
            'search_method = "words"', 'search_method = "words"\nsearch = ["birds"]'
        )
    )
    return "Profile chat searches birds, which isn't in your documents."


def lock_held(world: World) -> str:
    import os

    from clarity_chat import instance

    world.held.enter_context(instance.hold(world.root, "ui"))
    return f"Clarity is already running in this project (pid {os.getpid()}, `clarity ui`"


def weights_listed(world: World) -> None:
    """on_transformers, with the official weights listed in the lock by size, as a fetch
    since Clarity recorded them lists them."""
    on_transformers(world)
    size = len(b"made-up weights")
    world.lock(
        lambda entry: entry.update(weight_files=[{"file": "model.safetensors", "size": size}])
    )


def weights_resized(world: World) -> str:
    weights = world.root / "models" / "tiny" / "source" / "model.safetensors"
    with weights.open("ab") as f:
        f.write(b" and more")
    return f"{weights} changed since it was fetched: it has"


def use_recommended(world: World) -> None:
    world.profile(lambda t: t.replace('mode = "chat"\n', 'mode = "chat"\nuse_recommended = true\n'))


RESUMES = (
    "resume", "resume, --json", "/resume", "/resume, --json", "/resume, page",
    "/resume the open chat", "Start the model again, page",
)  # fmt: skip
REPLAYS = ("/replay", "/replay, --json", "/replay, page", "clarity replay")
SIZES = ("/set ctx_size", "/set ctx_size, --json", "/set ctx_size, page")
MAKES = ("clarity vector make", "/vector make", "/vector make, --json", "/vector make, page")
NEW_CHATS = (
    "new chat", "new chat, --json", "new chat, --attach", "/new", "/new, --json", "/new, page",
    "/profile", "/profile, --json", "/profile, page",
)  # fmt: skip
SHELL = (
    "new chat", "new chat, --attach", "resume", "clarity replay", "batch run",
    "clarity vector make",
)  # fmt: skip
ON_LLAMA_CPP = dict.fromkeys(
    MAKES, "make reads the model on Transformers, and refuses a llama.cpp profile first"
)
SIZE_READS_NO_PROFILE = dict.fromkeys(
    SIZES, "a new size starts the chat's model; it reads no profile"
)
ON_TRANSFORMERS_SIZE = dict.fromkeys(SIZES, "on Transformers a new size starts nothing")
LOGGED_PROFILE = {
    **dict.fromkeys(RESUMES, "a resume uses the profile as logged, not its file"),
    **dict.fromkeys(REPLAYS, "a replay sends the call as logged and reads no profile"),
}
# A replay goes by the call, not by a profile, so these two are the Transformers backend's
# own start's checks there. The fake stands in for that start here, so the test named in
# each reason covers it.
MEMORY_CHECKED = dict.fromkeys(
    REPLAYS,
    "the Transformers backend's start checks it on a replay: tests/test_transformers.py, "
    "test_an_mps_start_too_large_for_the_gpu_is_refused_before_anything_loads",
)
TORCH_CHECKED = dict.fromkeys(
    REPLAYS,
    "the Transformers backend's start checks it on a replay: tests/test_replay_pins.py, "
    "test_a_transformers_replay_with_a_torch_that_won_t_import_says_how_to_reinstall_it",
)

# Each refusal: what sets the chat up before it's logged, what makes the fault, and the ways
# in that can't meet it, each with why.
REFUSALS: dict[str, tuple[Any, Any, dict[str, str]]] = {
    "the model file is gone": (None, gguf_gone, ON_LLAMA_CPP),
    "the official weights are gone": (on_transformers, official_weights_gone, ON_TRANSFORMERS_SIZE),
    "the model fails to start": (None, start_fails, ON_LLAMA_CPP),
    "Transformers on a ready-made GGUF": (
        a_ready_made_gguf,
        ready_made_gguf,
        {**LOGGED_PROFILE, **SIZE_READS_NO_PROFILE},
    ),
    "a profile file that isn't UTF-8": (
        None,
        not_utf8,
        {**LOGGED_PROFILE, **SIZE_READS_NO_PROFILE},
    ),
    "use_recommended with none recorded": (
        use_recommended,
        no_recommended,
        {
            **dict.fromkeys(
                REPLAYS, "a replay sends the call's logged values, never the profile's"
            ),
            # The docs: "A resumed conversation keeps the logged ones."
            **dict.fromkeys(RESUMES, "a resume keeps the recommended values its chat logged"),
            **SIZE_READS_NO_PROFILE,
            **ON_LLAMA_CPP,
        },
    ),
    "a template that writes the date, undated": (
        None,
        undated_template,
        {
            **dict.fromkeys(RESUMES, "a resume keeps the date its chat logged, or none"),
            **dict.fromkeys(REPLAYS, "a replay sends the call's logged prompt IDs"),
            **dict.fromkeys(SIZES, "a new size renders nothing"),
            **ON_LLAMA_CPP,
        },
    ),
    "weights larger than Metal allows": (
        on_transformers,
        too_large,
        {**MEMORY_CHECKED, **ON_TRANSFORMERS_SIZE},
    ),  # fmt: skip
    "torch that won't import": (
        on_transformers,
        torch_wont_import,
        {**TORCH_CHECKED, **ON_TRANSFORMERS_SIZE},
    ),  # fmt: skip
    # The refusals the docs promise that the table lacked, with the docs' exemptions.
    "the model file has another size": (None, gguf_resized, ON_LLAMA_CPP),
    "the model file's bytes changed": (None, gguf_rewritten, ON_LLAMA_CPP),
    "the model file's time changed, its bytes the same": (
        hashed_in_lock,
        gguf_touched,
        {
            **dict.fromkeys(
                NEW_CHATS + RESUMES, "a new chat and a resume hash it and record the new time"
            ),
            **dict.fromkeys(SIZES, "a restart in a chat hashes it and records the new time"),
            **ON_LLAMA_CPP,
        },
    ),
    "the lock was fetched from other pins": (None, pin_moved, ON_LLAMA_CPP),
    "the official weights have another size": (
        weights_listed,
        weights_resized,
        ON_TRANSFORMERS_SIZE,
    ),
    "an unknown key in the profile": (
        None,
        unknown_key,
        {**LOGGED_PROFILE, **SIZE_READS_NO_PROFILE},
    ),
    "a label set the file doesn't have": (
        None,
        unknown_label_set,
        {
            **dict.fromkeys(RESUMES, "a resume keeps the label set its chat logged"),
            **dict.fromkeys(REPLAYS, "a replay reads no profile"),
            **SIZE_READS_NO_PROFILE,
            **ON_LLAMA_CPP,
        },
    ),
    "a searched document not in the library": (
        None,
        missing_document,
        {
            **dict.fromkeys(RESUMES, "a resume searches nothing until a message"),
            **dict.fromkeys(REPLAYS, "a replay sends the call's logged prompt IDs"),
            **SIZE_READS_NO_PROFILE,
            **ON_LLAMA_CPP,
        },
    ),
    "another Clarity holds the project": (
        None,
        lock_held,
        dict.fromkeys(
            [path for path in ENTRY_PATHS if path not in SHELL],
            "a chat's commands run in the process that holds the lock, and the --json "
            "starts here are driven without cli.main",
        ),
    ),
}
CASES = [
    pytest.param(refusal, path, id=f"{refusal} | {path}")
    for refusal in REFUSALS
    for path in ENTRY_PATHS
]


@pytest.mark.parametrize(("refusal", "path"), CASES)
def test_a_refusal_holds_on_every_way_into_a_chat(
    root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys, refusal, path
):
    from clarity_chat import profiles

    fake_fetch(root)
    monkeypatch.setattr(profiles, "HINT_FOLDER", root)  # each way in, as `clarity` runs it
    world = World(root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys)
    before, make_fault, exempt = REFUSALS[refusal]
    if before is not None:
        before(world)
    world.write_chat()
    sentence: list[str] = []
    refused = path not in exempt
    with world.held:
        said = ENTRY_PATHS[path](world, lambda: sentence.append(make_fault(world)), refused)
    assert sentence, "the way in never made the fault"
    if refused:
        assert sentence[0] in said, f"{path} said: {said}"
    else:  # the pair can't meet the fault, so the sentence there would be a new refusal
        assert sentence[0] not in said, f"{path} is exempt ({exempt[path]}) but said: {said}"


def test_each_exemption_names_a_way_in():
    """An exemption for a way in that's gone, or misspelt, would exempt nothing."""
    named = {path for _, _, exempt in REFUSALS.values() for path in exempt}
    assert sorted(named - set(ENTRY_PATHS)) == []


# --- a refusal holds when the chat's model starts again

# A new context size and a new strength on llama.cpp start the chat's model again, from
# inside the chat. These run on the real llama.cpp backend and the fake llama-server, as
# tests/test_steering_chat.py does, so the backend's own start checks are the real ones. The
# chat is on the `steered` profile: llama.cpp, a made-up model file of width 8 and 4 blocks,
# and calm.gguf at ×4.


class RestartWorld(World):
    """The logged chat on the real llama.cpp backend and the fake llama-server, steered."""

    def session(self, root: Path | None = None, logs_dir: Path | None = None, **_: Any) -> Session:
        from tests.test_steering_chat import backend_on

        return Session(
            self.root, backend=backend_on(self.root), logs_dir=logs_dir, tokenizer_loader=self.load
        )

    def write_chat(self) -> None:
        session = self.session()
        session.new_conversation("steered")
        self.call_id = session.say("Hello there").record["call_id"]
        assert session.conversation is not None
        self.log = session.conversation.log.path
        session.close()


def vector_changed(world: World) -> str:
    from tests.test_steering import directions, sha, write

    calm = world.root / "local" / "vectors" / "calm.gguf"
    pinned = sha(calm.read_bytes())
    write(calm, directions(1, 2, width=8, seed=7))
    return f"{calm} has sha256 {sha(calm.read_bytes())}, not the pinned {pinned}."


def model_rewritten(world: World) -> str:
    """Other bytes of the same size, written later."""
    import os

    gguf = world.root / "models" / "tiny" / "tiny-bf16.gguf"
    data = gguf.read_bytes()
    gguf.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    stat = gguf.stat()
    os.utime(gguf, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    return f"{gguf} changed since it was fetched"


RESTARTS = {
    "/new": terminal("{stem}", "/new"),
    "/resume": terminal(None, "/resume {stem}"),
    "/replay": terminal("{stem}", "/replay {call}"),
    "/set ctx_size": terminal("{stem}", "/set ctx_size 4096"),
    "/set ctx_size, --json": as_json("resume {stem}", "set ctx_size 4096"),
    "/set ctx_size, page": page("resume {stem}", "set ctx_size 4096"),
    "/set steering_scale": terminal("{stem}", "/set steering_scale 2"),
    "/set steering_scale, --json": as_json("resume {stem}", "set steering_scale 2"),
    "/set steering_scale, page": page("resume {stem}", "set steering_scale 2"),
    "/sweep steering_scale": terminal("{stem}", "/sweep steering_scale 2"),
}
NEW_STARTS = [path for path in RESTARTS if path != "/replay"]
RESTART_REFUSALS: dict[str, tuple[Any, dict[str, str]]] = {
    "the model file is gone": (gguf_gone, {}),
    "the model file has another size": (gguf_resized, {}),
    "the model file's bytes changed": (model_rewritten, {}),
    "the lock was fetched from other pins": (pin_moved, {}),
    "the vector changed since the profile pinned it": (vector_changed, {}),
}
WRITTEN_IN_PLACE = {"the model file has another size", "the model file's bytes changed"}
RESTART_CASES = [
    pytest.param(refusal, path, id=f"{refusal} | {path}")
    for refusal in RESTART_REFUSALS
    for path in RESTARTS
]


@pytest.mark.parametrize(("refusal", "path"), RESTART_CASES)
def test_a_refusal_holds_when_the_chat_s_model_starts_again(
    root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys, refusal, path
):
    from clarity_chat import profiles
    from tests.fake_llama import fake_llama, startup
    from tests.test_steering import steer_root, steered
    from tests.test_steering_llama_cpp import model_like

    steer_root(root)  # fetches tiny, and writes calm.gguf
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, chat_tokenizer)
    steered(root, backend="llama.cpp")
    monkeypatch.setattr(profiles, "HINT_FOLDER", root)
    world = RestartWorld(root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys)
    world.write_chat()
    make_fault, exempt = RESTART_REFUSALS[refusal]
    sentence: list[str] = []
    refused = path not in exempt
    said = RESTARTS[path](world, lambda: sentence.append(make_fault(world)), refused)
    assert sentence, "the way in never made the fault"
    if refused and path == "/replay" and refusal in WRITTEN_IN_PLACE:
        # The replay would run on the chat's own server, which reads the file as it is now:
        # the call's check stops the model before the replay's own check of the file.
        gguf = root / "models" / "tiny" / "tiny-bf16.gguf"
        assert f"{gguf} changed while the model ran" in said, f"{path} said: {said}"
    elif refused:
        assert sentence[0] in said, f"{path} said: {said}"
    else:
        assert sentence[0] not in said, f"{path} is exempt ({exempt[path]}) but said: {said}"


def test_a_restart_records_a_touched_model_file_s_time_and_says_so(
    root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys
):
    """A new size starts the model again: a model file whose time alone changed is hashed,
    as at a new chat, its new time recorded, and the next reply says so, once."""
    from clarity_chat.models import read_lock
    from tests.fake_llama import fake_llama, startup
    from tests.test_steering import steer_root, steered
    from tests.test_steering_llama_cpp import model_like

    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, chat_tokenizer)
    steered(root, backend="llama.cpp")
    world = RestartWorld(root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys)
    hashed_in_lock(world)
    session = world.session()
    session.new_conversation("steered")
    gguf_touched(world)
    session.set_setting("ctx_size", "4096")
    warnings = session.say("Hello there").record["warnings"]
    gguf = root / "models" / "tiny" / "tiny-bf16.gguf"
    assert read_lock(root)["models"]["tiny"]["gguf"]["mtime_ns"] == gguf.stat().st_mtime_ns
    assert warnings == [
        "The model file's modified time changed since it was fetched; its bytes still match, "
        "so the new time is recorded in local/models.lock."
    ]
    assert session.say("And again").record["warnings"] == []  # said once
    session.close()


def test_a_restart_on_a_touched_model_file_says_it_starts_before_it_hashes(
    root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys
):
    """Hashing a multi-GB file takes tens of seconds, so the starting state shows first:
    otherwise /set ctx_size waits that long in silence."""
    from clarity_chat import models
    from tests.fake_llama import fake_llama, startup
    from tests.test_steering import steer_root, steered
    from tests.test_steering_llama_cpp import model_like

    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, chat_tokenizer)
    steered(root, backend="llama.cpp")
    world = RestartWorld(root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys)
    hashed_in_lock(world)
    session = world.session()
    session.new_conversation("steered")
    gguf_touched(world)
    events: list[str] = []
    verify_gguf = models.verify_gguf

    def hashed(*args, **kwargs):
        events.append("hashed")
        return verify_gguf(*args, **kwargs)

    monkeypatch.setattr(models, "verify_gguf", hashed)
    session.set_setting("ctx_size", "4096", lambda: events.append("starting"))
    assert events == ["starting", "hashed"]
    session.close()


def test_a_restart_s_line_about_a_touched_file_waits_out_a_failed_call(
    root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys
):
    """The line goes with the next reply. A call that fails shows only its error, so the
    line waits for the reply after it, rather than being said only in the failed record."""
    from tests.fake_llama import fake_llama, startup
    from tests.test_steering import steer_root, steered
    from tests.test_steering_llama_cpp import model_like

    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, chat_tokenizer)
    steered(root, backend="llama.cpp")
    world = RestartWorld(root, chat_tokenizer, harmony_dated_tokenizer, monkeypatch, capsys)
    hashed_in_lock(world)
    session = world.session()
    session.new_conversation("steered")
    gguf_touched(world)
    session.set_setting("ctx_size", "4096")
    complete = session.backend.complete

    def fails(*args, **kwargs):
        monkeypatch.setattr(session.backend, "complete", complete)
        raise BackendError("A made-up failure.")

    monkeypatch.setattr(session.backend, "complete", fails)
    with pytest.raises(BackendError):
        session.say("Hello there")
    assert session.say("Hello again").record["warnings"] == [
        "The model file's modified time changed since it was fetched; its bytes still match, "
        "so the new time is recorded in local/models.lock."
    ]
    session.close()
