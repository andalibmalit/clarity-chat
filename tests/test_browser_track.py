"""Tracking in a real browser. Details' Track section: each label's section, a line for each
further table, the steering's line, none on an untracked reply, and a bar with its text, at
the driver's width and at 390 px, with a mark for each earlier reply. Before any reply:
Settings' Track group and the new chat's line.

On the fake Transformers backend, whose readings are made up, with made-up try records
(tests/test_track_try.py); the sentences are pinned offline in tests/test_web_track.py.
Made-up text only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import pytest

from clarity_chat import profiles
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_browser import chat_on, say, served, settled
from tests.test_steering import steer_root, steered
from tests.test_track_profile import CALM, digest, other_vector, tracked
from tests.test_track_reading import CALM_AT_2
from tests.test_track_try import CONFIRM_FAILED, PASSED, write_tried

pytestmark = pytest.mark.browser

SECTION = "#panel details[data-key=track]"


@pytest.fixture
def tracked_chat(root, chat_tokenizer):
    """Clarity served on the fake Transformers backend, with the tests' chat template, since a
    tracked profile is a chat profile: (the redirect file, the session)."""
    steer_root(root)
    backend = FakeBackend([" A made-up reply."] * 10, tokenizer=chat_tokenizer)
    backend.name = "transformers"
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    profiles.set_hint_folder(root)
    try:
        for _, redirect in served(root, session):
            yield redirect, session
    finally:
        profiles.set_hint_folder(None)


def details(page, redirect, profile: str) -> None:
    """Start `profile`, send a message and open the reply's Details."""
    chat_on(page, redirect, profile)
    say(page, "A made-up message.")
    page.wait_for_selector(".reply.last [data-action=details]")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")


def section_lines(page) -> list[str]:
    return [line.strip() for line in page.locator(f"{SECTION} p.tline").all_text_contents()]


@pytest.mark.parametrize(
    ("blocks", "verdict", "line"),
    [
        (PASSED, {"block": 2, "picked": True, "passed": True}, "Passed on new messages."),
        (
            CONFIRM_FAILED,
            {"block": 2, "picked": True, "passed": False},
            "Didn't pass on new messages, so this reading isn't placed between the sides.",
        ),
        (None, None, "Not tried on new messages: no record of a try"),
    ],
    ids=["passed", "didn't pass", "not tried"],
)
def test_each_label_has_its_section(tracked_chat, page, blocks, verdict, line):
    redirect, session = tracked_chat
    if blocks is not None:
        write_tried(session, blocks, verdict)
    details(page, redirect, tracked(session.root, [CALM_AT_2]))
    assert page.is_visible(SECTION)
    assert (page.text_content(f"{SECTION} summary .n") or "").startswith("calm: ")
    assert section_lines(page)[-1].startswith(line)
    assert page.locator(f"{SECTION} svg.bar").count() == (1 if line.startswith("Passed") else 0)


def test_two_tables_give_two_lines(tracked_chat, page):
    redirect, session = tracked_chat
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    plain = other_vector(session.root)
    second = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1]'
    details(page, redirect, tracked(session.root, [CALM_AT_2, second]))
    assert section_lines(page)[-1].startswith("plain: ")
    assert section_lines(page)[-2].startswith("Passed on new messages.")


def test_a_steered_reading_says_so(tracked_chat, page):
    redirect, session = tracked_chat
    steering = f'file = "{CALM}"\nsha256 = "{digest(session.root)}"\nlayers = [1]'
    details(page, redirect, tracked(session.root, [CALM_AT_2], steering=steering))
    assert section_lines(page)[-1].startswith("This call is steered at block 1")


def test_an_untracked_reply_has_no_section(tracked_chat, page):
    redirect, session = tracked_chat
    steered(session.root, scale="0")
    details(page, redirect, "steered")
    assert page.locator(SECTION).count() == 0


@pytest.mark.parametrize("width", [None, 390])
def test_the_bar_has_its_text(tracked_chat, page, width):
    redirect, session = tracked_chat
    if width:
        page.set_viewport_size({"width": width, "height": 800})
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    details(page, redirect, tracked(session.root, [CALM_AT_2]))
    bar = page.locator(f"{SECTION} svg.bar")
    assert bar.locator("text").all_text_contents() == ["negative", "positive"]
    assert page.is_visible(f"{SECTION} p.key")
    box, panel = bar.bounding_box(), page.locator("#panel").bounding_box()
    assert box and panel and 0 < box["width"] <= panel["width"]


def test_before_any_reply_settings_and_the_new_chat_say_what_it_tracks(tracked_chat, page):
    redirect, session = tracked_chat
    write_tried(session, CONFIRM_FAILED, {"block": 2, "picked": True, "passed": False})
    chat_on(page, redirect, tracked(session.root, [CALM_AT_2]))
    assert (page.text_content("#thread .intro .d2") or "").endswith(" · tracking calm")
    page.click("#composer-row [data-action=settings]")
    group = page.locator("#panel:not([hidden]) h3.sh", has_text="Track")
    group.wait_for()
    names = page.locator("#panel h3.sh + dl.kv dt", has_text="calm")
    assert names.count() == 1
    entry = names.locator("xpath=following-sibling::dd[1]").text_content() or ""
    assert entry.startswith("block 2, didn't pass on new messages · sha256 ")


def test_after_a_second_reply_the_bar_marks_the_first(tracked_chat, page):
    redirect, session = tracked_chat
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    chat_on(page, redirect, tracked(session.root, [CALM_AT_2]))
    for n in (1, 2):
        say(page, f"Made-up message {n}.")
        page.wait_for_selector(f"#thread .reply >> nth={n - 1}")
        settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) details[data-key=track]")
    assert page.locator(f"{SECTION} svg.bar line.mark").count() == 1
    so_far = page.text_content(f"{SECTION} p.so-far") or ""
    assert so_far.startswith("Faint: the replies before this one, oldest first: ")
    assert " · " not in so_far, "one earlier reply, one number"
