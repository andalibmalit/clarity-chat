"""The page's message box. Text whose first word is "/" and a name in the command table isn't
sent: the answer is a refusal whose sentence says where that control is on the page. "//"
sends the text with one slash removed. Anything else, the terminal's /exit and /q included, is
sent as typed. `clarity chat --json`'s `say` is unchanged: it names its commands, so nothing
there can be misread."""

from __future__ import annotations

import io
import json

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.commands import COMMANDS
from clarity_chat.json_chat import JsonChat
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_web import ORIGIN, PORT, SECRET, command

# The words the box answers with, written out: a change to them fails here.
LEAD = "The message box sends messages, and this one starts with a command's name."
TAIL = "To send it as a message, add one more / in front."
MARKS = "Marks and notes are on the bookmark beside each reply."
SETTINGS = "Settings are under the Settings button below the message box."
TRACK = "/track runs in a terminal chat; a tracked chat's readings show in Details."
PLACES = {"mark": MARKS, "unmark": MARKS, "note": MARKS} | {
    "set": SETTINGS, "settings": SETTINGS, "sweep": SETTINGS  # Try strengths is in Settings
}  # fmt: skip
PLACES["track"] = TRACK  # the page has no control that starts a tracked chat

# Sent as typed: no command's name as the first word, or not first.
AS_TYPED = [
    "/usr/bin is a folder",
    "/",
    "/ mark sunny",
    "/Mark sunny",
    "/marks",
    "/exit",
    "/exit now",
    "/q",
    "/q please",
    "tell me /mark sunny",
    " /mark sunny",
    "\n/mark sunny",
]


def sentence(name: str) -> str:
    return " ".join([LEAD, *([PLACES[name]] if name in PLACES else []), TAIL])


@pytest.fixture
def page(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!"] * 40, tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", "text").json()
        yield client, session, backend


def said(session: Session, backend: FakeBackend) -> tuple[str, str]:
    """The last user turn's text, as logged, and the last call's prompt."""
    assert session.conversation is not None
    records = [json.loads(line) for line in session.conversation.log.path.read_text().splitlines()]
    turn = [r for r in records if r["type"] == "turn" and r["role"] == "user"][-1]
    call = [r for r in records if r["type"] == "call"][-1]
    return turn["text"], call["prompt_text"]


@pytest.mark.parametrize("after", ["", " sunny day", "\nsunny day", "\tsunny"])
def test_a_command_s_name_first_in_the_box_is_refused_and_nothing_is_sent(page, after):
    client, session, backend = page
    log = session.conversation.log.path
    before, calls = log.read_bytes(), len(backend.calls)
    wrong = {}
    for name in sorted(COMMANDS):
        answer = command(client, "say", f"/{name}{after}").json()
        if answer != {"id": 1, "error": sentence(name), "type": "ConfigError"}:
            wrong[name] = answer
    assert wrong == {}
    assert log.read_bytes() == before  # no turn, no call, no record
    assert len(backend.calls) == calls
    assert command(client, "state").json()["result"]["running"] is None  # nothing queued


def test_each_place_is_said_for_its_commands_only():
    """The bookmark is for marks and notes, Settings for set, settings and sweep; no
    other command gets a place, and the sentence never quotes the command."""
    assert sentence("mark") == f"{LEAD} {MARKS} {TAIL}"
    assert sentence("settings") == f"{LEAD} {SETTINGS} {TAIL}"
    assert sentence("regen") == f"{LEAD} {TAIL}"
    assert set(PLACES) <= set(COMMANDS)


@pytest.mark.parametrize(
    ("typed", "sent"), [("//mark sunny", "/mark sunny"), ("///x", "//x"), ("//", "/")]
)
def test_two_slashes_send_the_message_with_one_removed(page, typed, sent):
    client, session, backend = page
    answer = command(client, "say", typed).json()
    assert "result" in answer, answer
    text, prompt = said(session, backend)
    assert text == sent
    assert f"User: {sent}\n" in prompt and f"/{sent}" not in prompt


@pytest.mark.parametrize("typed", AS_TYPED)
def test_text_that_doesn_t_start_with_a_command_s_name_is_sent_as_typed(page, typed):
    client, session, backend = page
    answer = command(client, "say", typed).json()
    assert "result" in answer, answer
    assert said(session, backend)[0] == typed


@pytest.mark.parametrize("typed", ["/mark sunny", "/settings", "/quit", "//mark sunny", *AS_TYPED])
def test_json_s_say_sends_every_text_as_typed(fetched_root, tiny_tokenizer, typed):
    """The rule is the page's route, not the command table's."""
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    stdout = io.StringIO()
    chat = JsonChat(session, io.BytesIO(), stdout)
    assert chat.execute({"command": "profile", "args": "text"}, at_once=False)
    assert chat.execute({"command": "say", "args": typed}, at_once=False)
    answer = json.loads(stdout.getvalue().splitlines()[-1])
    assert "result" in answer, answer
    assert said(session, backend)[0] == typed
