"""The page's message box (v0.4.8 M1; decisions 12 and 13, states 30 to 35), in a browser:
a command's name isn't sent and the text stays, `//` sends one slash, the terminal's /exit
goes as a message (cut entry 1), and a resumed chat gives back an unanswered "/" message with
one more slash. The rule itself is tested offline in test_message_box.py.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    browser_type_launch_args,
    chat_on,
    clarity,
    new_chat,
    open_drawer,
    say,
    until,
)
from tests.test_message_box import LEAD, MARKS, SETTINGS, TAIL

pytestmark = pytest.mark.browser


@pytest.mark.parametrize(("typed", "place"), [("/mark sunny", MARKS), ("/settings", SETTINGS)])
def test_a_command_s_name_stays_in_the_box(clarity, page, typed, place):  # noqa: F811
    """State 30: not sent, the text kept, the sentence in the notice line above the box."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, typed)
    page.wait_for_selector("#notice [role=alert]")
    assert page.text_content("#notice [role=alert]") == f"! {LEAD} {place} {TAIL}"
    assert page.input_value("#message") == typed
    assert page.locator("#thread .turn.user").count() == 0
    assert backend.calls == []


def test_two_slashes_send_one_and_the_thread_shows_it(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "//x")
    page.wait_for_selector(".reply.last .tb")
    assert page.text_content(".turn.user .msg") == "/x"
    assert page.input_value("#message") == ""


def test_exit_typed_on_the_page_is_a_message(clarity, page):  # noqa: F811
    """Cut entry 1: the terminal's aliases aren't in the command table."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "/exit")
    page.wait_for_selector(".reply.last .tb")
    assert page.text_content(".turn.user .msg") == "/exit"
    assert page.locator("#notice [role=alert]").count() == 0


def test_a_resumed_chat_gives_back_a_slash_message_with_one_more(clarity, page):  # noqa: F811
    """Decision 13: sending the draft sends the same message, never a command."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.fail_with = "A made-up failure."
    say(page, "/usr/bin is a folder")  # sent: "usr/bin" isn't a command's name
    page.wait_for_selector("#thread [data-failed]")
    backend.fail_with = None
    first = new_chat(page)
    page.fill("#message", "")
    page.reload()  # a new page: the box is filled once per page
    page.wait_for_selector("body[data-page=ready]")
    open_drawer(page)
    page.click(f"#drawer [data-resume='{first}']")
    page.wait_for_selector("#drawer", state="hidden")
    until(
        page,
        lambda: page.input_value("#message") == "//usr/bin is a folder",
        what="the message back in the box with one more slash",
    )
