"""Continuation mode on the page, offline: the thread is one running document, your parts
shaded and the model's not, with the spacing kept; the model's text streams at its end;
each model part keeps a reply's actions; and Details marks a part that came back as other
tokens than the model wrote. The words are made up.
"""

from __future__ import annotations

import html
import re
import threading
from html.parser import HTMLParser

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_continuation import ControlMidReply, write
from tests.test_web import ORIGIN, PORT, SECRET, command, wait_until, writing
from tests.test_web_details import details
from tests.test_web_settings import result
from tests.test_web_shell import get_view

PRIMING = "A tale.\n"
RETOKENIZED = "Tokenized differently from the tokens the model wrote."


@pytest.fixture
def served(fetched_root, tiny_tokenizer):
    """A continuation chat whose profile has priming, served in process: (client, session)."""
    write(fetched_root, extra=f"priming = {PRIMING!r}\n".replace("'", '"'))
    backend = FakeBackend([], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        result(client, "profile", "cont")
        yield client, session


class Parts(HTMLParser):
    """The document's parts in order, from the thread's markup: each with its item's classes,
    its text, and whether it's shaded as yours. Also any text that sits right in the list or
    an item, outside a part: on the page it would show as a space in the document."""

    VOID = {"input", "br", "img", "hr", "meta", "link"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[dict] = []
        self.stray: list[str] = []
        self.stack: list[tuple[str, list[str]]] = []
        self.item: list[str] = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        found = dict(attrs)
        classes: list[str] = str(found.get("class") or "").split()
        if tag == "ol" and "doc" in classes:
            self.inside = True
        if not self.inside or tag in self.VOID:
            return
        if tag == "li":
            self.item = classes
        if "msg" in classes:
            self.parts.append({"item": self.item, "text": "", "yours": False})
        if "you-wrote" in classes and self.parts:
            self.parts[-1]["yours"] = True
            self.parts[-1]["title"] = found.get("title")
        if "priming" in classes and tag == "span" and self.parts:
            self.parts[-1]["title"] = found.get("title")
        self.stack.append((tag, classes))

    def handle_endtag(self, tag):
        if not self.inside:
            return
        while self.stack:
            if self.stack.pop()[0] == tag:
                break
        if tag == "ol" and not any(t == "ol" for t, _ in self.stack):
            self.inside = False

    def handle_data(self, data):
        if not self.inside:
            return
        if any("msg" in classes for _, classes in self.stack):
            self.parts[-1]["text"] += data
        elif not self.stack or self.stack[-1][0] in ("ol", "li"):
            self.stray.append(data)


def parts_of(fragment: str) -> Parts:
    parser = Parts()
    parser.feed(fragment)
    return parser


def test_the_thread_is_one_document_with_your_parts_shaded(served):
    client, session = served
    session.backend.replies = [" there was", " more"]
    result(client, "say", "Once  upon\n")  # two spaces and a line break, kept
    result(client, "say", "")  # an empty part: the model goes on
    fragment = get_view(client, "thread")
    found = parts_of(fragment)
    assert [p["text"] for p in found.parts] == [PRIMING, "Once  upon\n", " there was", "", " more"]
    assert [p["yours"] for p in found.parts] == [False, True, False, True, False]
    assert found.parts[1]["title"] == "You wrote this part"
    assert "priming" in found.parts[0]["item"] and found.parts[0]["title"] == "From the profile"
    assert found.stray == []  # nothing between the parts: they join as the model got them
    assert '<ol class="thread">' not in fragment  # one document, not a list of messages


def test_the_document_is_what_the_model_got_and_wrote(served):
    client, session = served
    session.backend.replies = [" ab\n\n", " cd"]
    result(client, "say", "Once ")
    call = result(client, "say", " then  ")["call"]
    found = parts_of(get_view(client, "thread"))
    assert "".join(p["text"] for p in found.parts) == call["prompt_text"] + call["output_text"]


def test_a_text_mode_thread_is_a_list_of_messages(fetched_root, tiny_tokenizer):
    # The document is continuation mode's alone, and so is the priming in /state.
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        result(client, "profile", "text")
        result(client, "say", "Hi")
        fragment = get_view(client, "thread")
        state = result(client, "state")
    assert '<ol class="thread">' in fragment and 'class="thread doc"' not in fragment
    assert state.get("priming") == ""


def test_state_gives_the_profile_s_priming(served):
    client, _ = served
    assert result(client, "state").get("priming") == PRIMING


def test_each_model_part_keeps_a_reply_s_actions(served):
    client, session = served
    session.backend.replies = [" there was", " more"]
    result(client, "say", "Once")
    result(client, "say", " upon")
    fragment = html.unescape(get_view(client, "thread"))
    early, last = re.findall(
        r'<li class="turn assistant reply (?:early|last)".*?</li>', fragment, re.S
    )
    for action in ("details", "marks"):
        assert f'data-action="{action}"' in early, action
    assert 'tabindex="-1"' in early.split(">", 1)[0]  # a tap or click shows its actions
    for action in ("regen", "replies", "details", "reply-edit", "marks"):
        assert f'data-action="{action}"' in last, action
    assert "data-continue" in last
    # A textarea drops the line break at its start, so the part's own first one stays.
    assert '<textarea id="continue-text" rows="4">\n more</textarea>' in last
    yours = re.findall(r'<li class="turn user".*?</li>', fragment, re.S)
    assert 'data-action="edit"' in yours[-1] and "data-edit" in yours[-1]
    assert 'data-action="edit"' not in yours[0]


def test_a_reply_being_written_is_at_the_end_of_the_document(served):
    client, session = served
    session.backend.replies = [" there was"]
    result(client, "say", "Once")
    session.backend.replies, session.backend.piece_delay = [" and then"], 1.0
    worker = threading.Thread(target=lambda: command(client, "say", " upon"))
    worker.start()
    wait_until(lambda: writing(client))
    try:
        fragment = get_view(client, "thread")
    finally:
        worker.join(10)
    found = parts_of(fragment)
    assert [p["text"] for p in found.parts] == [PRIMING, "Once", " there was", " upon", ""]
    assert re.search(
        r'<li class="turn assistant writing"><span class="msg" id="doc-writing">', fragment
    )


def test_regenerate_writes_in_place_of_the_model_s_last_part(served):
    client, session = served
    session.backend.replies = [" there was"]
    result(client, "say", "Once")
    session.backend.replies, session.backend.piece_delay = [" and then"], 1.0
    worker = threading.Thread(target=lambda: command(client, "regen"))
    worker.start()
    wait_until(lambda: writing(client))
    try:
        fragment = get_view(client, "thread")
    finally:
        worker.join(10)
    found = parts_of(fragment)
    assert [p["text"] for p in found.parts] == [PRIMING, "Once", ""]  # the old part's gone
    assert 'id="doc-writing"' in fragment


def test_details_marks_a_part_that_came_back_as_other_tokens(fetched_root, tiny_tokenizer):
    write(fetched_root)
    backend = ControlMidReply([" ab cd", " ef"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        result(client, "profile", "cont")
        result(client, "say", "Once")
        result(client, "say", " upon")
        call = result(client, "say", " then")["call"]
        fragment = details(client, call["call_id"])
    written = [s.get("as_written") for s in call["message_spans"] if s.get("role") == "assistant"]
    assert written == ["retokenized", "end token"]
    assert re.findall(r'<mark class="retokenized">(.*?)</mark>', fragment) == [" ab cd"] * 2
    assert f'<span class="sw retokenized" aria-hidden="true"></span>{RETOKENIZED}</p>' in fragment


def test_details_marks_nothing_when_every_part_came_back_as_written(served):
    client, session = served
    session.backend.replies = [" ab", " cd"]
    result(client, "say", "Once")
    call = result(client, "say", " upon")["call"]
    fragment = details(client, call["call_id"])
    written = [s.get("as_written") for s in call["message_spans"] if s.get("role") == "assistant"]
    assert written == ["end token"]
    assert "retokenized" not in fragment and RETOKENIZED not in fragment
