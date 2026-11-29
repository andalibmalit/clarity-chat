"""The bookmark's popover with a label set (v0.4.8 P1; decision 10, states 21 to 26), offline:
one toggle per label with its definition always in the HTML, "Another label…" and its box,
in the thread and on a Compare card. The set's rows are drawn once per view, in a template
each popover copies when it opens (whole-branch should 1): their pressed state and ids are
the browser's, in test_browser_popover.py. Every set, label and definition here is made up.
"""

from __future__ import annotations

import html
import re

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.conftest import TEXT_PROFILE
from tests.fakes import FakeBackend
from tests.test_label_set import labels, profile
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command

TOGGLE = re.compile(
    r'<button type="button" class="btn sm choice ltog" aria-pressed="(true|false)"'
    r'(?: aria-describedby="([^"]+)")? data-action="label" data-label="([^"]+)">'
)
BOX = (
    '<label for="{p}other-{c}">Another label</label><div class="row"><input id="{p}other-{c}" '
    'type="text" autocapitalize="none" autocorrect="off" spellcheck="false" autocomplete="off">'
    '<button type="button" class="btn ghost" data-action="other-cancel">Cancel</button>'
    '<button type="submit" class="btn pri">Mark</button></div></form>'
)


def served(session: Session):
    return TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN)


@pytest.fixture
def chat(fetched_root, tiny_tokenizer):
    """A chat on the text profile with one reply, and the made-up sets in the file:
    (client, session, the reply's call ID)."""
    labels(fetched_root)
    backend = FakeBackend([" One.", " Two."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with served(session) as client:
        command(client, "profile", "text")
        yield client, session, result(client, "say", "Hi")["call"]["call_id"]


def result(client, name, args=""):
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def drawn(client, view: str = "thread", call: str = "") -> str:
    query = f"?call={call}" if view == "compare" else ""
    return client.get(f"/view/{view}{query}", headers={**AUTH, **SAME}).text


def pop(client, call: str, prefix: str = "", view: str = "thread", raw: bool = False) -> str:
    """The reply's popover, as the view draws it."""
    text = drawn(client, view, call)
    found = re.search(rf'<div class="pop" id="{prefix}pop-{call}".*?</form>\n</div>', text, re.S)
    assert found, f"no popover for {call} in {view}"
    return found.group(0) if raw else html.unescape(found.group(0))


def rows(client, prefix: str = "", view: str = "thread", call: str = "", raw: bool = False):
    """The set's rows, as the view's one template holds them (whole-branch should 1)."""
    found = re.findall(
        rf'<template id="{prefix}label-rows">(.*?)</template>', drawn(client, view, call), re.S
    )
    assert len(found) == 1, f"{len(found)} {prefix}label-rows templates in {view}"
    return found[0] if raw else html.unescape(found[0])


def group(prefix: str, call: str) -> str:
    """A popover's group of toggles, empty until the popover opens and copies the rows in."""
    return (
        f'<div class="labels" role="group" aria-labelledby="{prefix}set-{call}" '
        f'data-rows="{prefix}label-rows"></div>'
    )


def test_with_no_set_the_popover_adds_another_label_and_its_box(chat):
    """State 21 (O5): today's popover, with "Another label…" between "Add note" and "Mark as
    interesting" in the one row, and its box; no labels."""
    client, _, call = chat
    shown = pop(client, call)
    row = re.search(r'<div class="row" data-view data-other-view>(.*?)</div>', shown)
    assert row, shown
    words = re.findall(r">([^<>]+)</button>", row.group(1))
    assert words == ["Add note", "Another label…", "Mark as interesting"]
    assert "<form data-other hidden>" + BOX.format(p="", c=call) in shown
    assert 'class="labels"' not in shown and "ltog" not in shown
    assert "label-rows" not in drawn(client)


def test_a_set_draws_a_toggle_and_its_definition_per_label(chat):
    """State 22: the group "Labels from weather", the file's order, each definition as text
    beside its toggle; an empty one draws nothing; no title, no "Mark as interesting". The
    rows are in the view's template, unpressed and with no ids: a popover takes its own."""
    client, _, call = chat
    result(client, "set", "label_set weather")
    shown = pop(client, call)
    head = f'<p class="lhead" id="set-{call}">Labels from <span class="pname">weather</span></p>'
    assert head + group("", call) in shown
    assert "ltog" not in shown
    copied = rows(client)
    assert TOGGLE.findall(copied) == [
        ("false", "", "sunny"),
        ("false", "", "cloudy"),
        ("false", "", "windy"),
    ]
    assert copied.count('<span class="ldef">') == 2 and " id=" not in copied
    assert '<span class="ldef">No cloud in the made-up sky.</span>' in copied
    assert '<span class="ldef">Air moving fast.</span>' in copied
    assert "title=" not in shown + copied
    assert "Not marked" in shown and "Mark as interesting" not in shown
    other = shown.index(">Another label…</button>")
    assert shown.index(group("", call)) < other < shown.index(">Add note</button>")
    assert "<form data-other hidden>" + BOX.format(p="", c=call) in shown


def test_the_set_s_rows_are_drawn_once_per_view_whatever_the_replies(chat):
    """Whole-branch should 1: four replies in the thread, three cards in Compare, and each
    view draws the set's rows once, so the page doesn't grow with replies times labels."""
    client, _, first = chat
    result(client, "set", "label_set weather")
    for text in ("More", "Again", "Last"):
        last = result(client, "say", text)["call"]["call_id"]
    thread = drawn(client)
    calls = re.findall(r'<div class="pop" id="pop-(call-[0-9a-f]{12})"', thread)
    assert len(calls) == 4
    assert thread.count('data-label="sunny"') == 1
    assert all(group("", call) in thread for call in calls)
    result(client, "regen", "2")
    cards = drawn(client, "compare", last)
    calls = re.findall(r'<div class="pop" id="cpop-(call-[0-9a-f]{12})"', cards)
    assert len(calls) == 3
    assert cards.count('data-label="sunny"') == 1
    assert all(group("c", call) in cards for call in calls)


def test_marks_are_chips_and_one_outside_the_set_has_no_toggle(chat):
    """States 23 and 24: two marks with one label make one chip each, and "odd" is a chip
    with its remove button. Which toggles they press is the browser's (the rows are copied
    when the popover opens)."""
    client, _, call = chat
    result(client, "set", "label_set weather")
    for label in ("sunny", "sunny", "odd"):
        result(client, "mark", f"{call} {label}")
    shown = pop(client, call)
    assert shown.count('data-unmark="sunny"') == 2
    assert 'aria-label="Remove the mark odd" data-unmark="odd"' in shown
    assert "ltog" not in shown and 'data-label="odd"' not in rows(client)


def test_a_definition_is_escaped_and_its_controls_show(chat, fetched_root):
    """Checkpoint 1's should 7: markup is text, and U+202E, ESC and NUL are drawn as
    ⟨U+202E⟩, ⟨U+001B⟩ and ⟨U+0000⟩, so none can reorder or hide what's on screen."""
    client, _, call = chat
    labels(fetched_root, '[odd]\nsunny = "<b>x</b> a\\u202Eb c\\u001Bd e\\u0000f"\n')
    result(client, "set", "label_set odd")
    escaped = "&lt;b&gt;x&lt;/b&gt; a⟨U+202E⟩b c⟨U+001B⟩d e⟨U+0000⟩f"
    assert f'<span class="ldef">{escaped}</span>' in rows(client, raw=True)
    assert not {"\u202e", "\x1b", "\x00"} & set(drawn(client))


def test_a_resumed_chat_draws_the_logged_set_with_the_file_gone(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    backend = FakeBackend([" One."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with served(session) as client:
        command(client, "profile", "labelled")
        call = result(client, "say", "Hi")["call"]["call_id"]
    assert session.conversation is not None
    path = session.conversation.log.path
    (fetched_root / "local" / "labels.toml").unlink()
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    fresh.resume(path)
    with served(fresh) as client:
        shown, copied = pop(client, call), rows(client)
    assert group("", call) in shown
    assert [label for _, _, label in TOGGLE.findall(copied)] == ["sunny", "cloudy", "windy"]
    assert "No cloud in the made-up sky." in copied


@pytest.mark.parametrize("with_set", [True, False])
def test_a_compare_card_draws_the_same_with_its_own_ids(chat, with_set):
    """State 26: a card's ids carry the prefix `c`, apart from the thread's popover."""
    client, _, first = chat
    if with_set:
        result(client, "set", "label_set weather")
    result(client, "regen")
    second = result(client, "compare")["replies"][1]["call_id"]
    shown = pop(client, first, "c", "compare")
    assert "<form data-other hidden>" + BOX.format(p="c", c=first) in shown
    assert f'for="cnote-{first}"' in shown
    if with_set:
        assert group("c", first) in shown and "Mark as interesting" not in shown
        copied = rows(client, "c", "compare", first)
        assert TOGGLE.findall(copied)[0] == ("false", "", "sunny")
    else:
        assert "ltog" not in shown and "Mark as interesting" in shown
        assert "label-rows" not in drawn(client, "compare", first)
    assert second != first and f'id="cpop-{second}"' in pop(client, second, "c", "compare")
