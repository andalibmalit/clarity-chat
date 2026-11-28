"""The bookmark's popover with a label set (v0.4.8 P1; decision 10, states 21 to 26), offline:
one toggle per label with its definition always in the HTML, "Another label…" and its box,
in the thread and on a Compare card. Every set, label and definition here is made up.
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


def pop(client, call: str, prefix: str = "", view: str = "thread", raw: bool = False) -> str:
    """The reply's popover, as the view draws it."""
    query = f"?call={call}" if view == "compare" else ""
    text = client.get(f"/view/{view}{query}", headers={**AUTH, **SAME}).text
    found = re.search(rf'<div class="pop" id="{prefix}pop-{call}".*?</form>\n</div>', text, re.S)
    assert found, f"no popover for {call} in {view}"
    return found.group(0) if raw else html.unescape(found.group(0))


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


def test_a_set_draws_a_toggle_and_its_definition_per_label(chat):
    """State 22: the group "Labels from weather", the file's order, each definition as text
    tied to its toggle; an empty one draws nothing; no title, no "Mark as interesting"."""
    client, _, call = chat
    result(client, "set", "label_set weather")
    shown = pop(client, call)
    head = f'<p class="lhead" id="set-{call}">Labels from <span class="pname">weather</span></p>'
    assert head + f'<div class="labels" role="group" aria-labelledby="set-{call}">' in shown
    assert TOGGLE.findall(shown) == [
        ("false", f"def-{call}-1", "sunny"),
        ("false", "", "cloudy"),
        ("false", f"def-{call}-3", "windy"),
    ]
    assert f'<span class="ldef" id="def-{call}-1">No cloud in the made-up sky.</span>' in shown
    assert f'<span class="ldef" id="def-{call}-3">Air moving fast.</span>' in shown
    assert f"def-{call}-2" not in shown and "title=" not in shown
    assert "Not marked" in shown and "Mark as interesting" not in shown
    other = shown.index(">Another label…</button>")
    assert shown.index("windy") < other < shown.index(">Add note</button>")
    assert "<form data-other hidden>" + BOX.format(p="", c=call) in shown


def test_marks_press_their_toggles_and_one_outside_the_set_is_only_a_chip(chat):
    """States 23 and 24: two marks with one label press one toggle; "odd" is a chip with its
    remove button and no toggle."""
    client, _, call = chat
    result(client, "set", "label_set weather")
    for label in ("sunny", "sunny", "odd"):
        result(client, "mark", f"{call} {label}")
    shown = pop(client, call)
    pressed = [(state, label) for state, _, label in TOGGLE.findall(shown)]
    assert pressed == [("true", "sunny"), ("false", "cloudy"), ("false", "windy")]
    assert 'aria-label="Remove the mark odd" data-unmark="odd"' in shown
    assert 'data-label="odd"' not in shown


def test_a_definition_is_escaped_and_its_controls_show(chat, fetched_root):
    """Checkpoint 1's should 7: markup is text, and U+202E, ESC and NUL are drawn as
    ⟨U+202E⟩, ⟨U+001B⟩ and ⟨U+0000⟩, so none can reorder or hide what's on screen."""
    client, _, call = chat
    labels(fetched_root, '[odd]\nsunny = "<b>x</b> a\\u202Eb c\\u001Bd e\\u0000f"\n')
    result(client, "set", "label_set odd")
    shown = pop(client, call, raw=True)
    drawn = "&lt;b&gt;x&lt;/b&gt; a⟨U+202E⟩b c⟨U+001B⟩d e⟨U+0000⟩f"
    assert f'<span class="ldef" id="def-{call}-1">{drawn}</span>' in shown
    assert not {"‮", "\x1b", "\x00"} & set(shown)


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
        shown = pop(client, call)
    assert [label for _, _, label in TOGGLE.findall(shown)] == ["sunny", "cloudy", "windy"]
    assert "No cloud in the made-up sky." in shown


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
        assert f'aria-labelledby="cset-{first}"' in shown
        assert TOGGLE.findall(shown)[0] == ("false", f"cdef-{first}-1", "sunny")
        assert f'id="cdef-{first}-1"' in shown and "Mark as interesting" not in shown
    else:
        assert "ltog" not in shown and "Mark as interesting" in shown
    assert second != first and f'id="cpop-{second}"' in pop(client, second, "c", "compare")
