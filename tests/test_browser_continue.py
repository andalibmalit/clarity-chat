"""Continue and the prefill in a real browser: Edit on the last reply opens a box with its
answer, Cancel sends nothing, Continue writes a reply whose shaded start is your text; the
line above the message box shows a prefill and Clear removes it; Settings' row sets it and
goes back; kept reasoning is shaded; Details draws the prefill; and it all fits at 390 px.

Run with `uv run pytest -m browser`. The words are made up.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    chat_on,
    clarity,
    say,
    settled,
    until,
)
from tests.test_browser_reasoning import REPLY, start, thinking  # noqa: F401

pytestmark = pytest.mark.browser

YOU_WROTE = ".reply.last .msg .you-wrote"


def calls(page) -> int:
    turns = page.evaluate("clarity.command('state')")["result"]["turns"]
    return sum(1 for turn in turns if turn["role"] == "assistant")


def prefill(page) -> dict:
    return page.evaluate("clarity.command('state')")["result"]["prefill"]


def replied(page, redirect, backend, text: str = " Hello there.") -> None:
    chat_on(page, redirect)
    backend.replies = [text]
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=reply-edit]")
    settled(page)


def open_settings(page) -> None:
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel .srow[data-setting=prefill] textarea")


def set_prefill(page, text: str) -> None:
    box = "#panel .srow[data-setting=prefill] textarea"
    page.fill(box, text)
    page.press(box, "Tab")  # leaving the box sends it
    until(page, lambda: prefill(page)["value"] == text, what="the prefill is set")
    settled(page)


def test_edit_opens_the_box_and_cancel_sends_nothing(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    page.click(".reply.last [data-action=reply-edit]")
    box = ".reply.last [data-continue] textarea"
    assert page.is_visible(box) and page.input_value(box) == " Hello there."
    assert page.evaluate("document.activeElement.id") == "continue-text"
    assert not page.is_visible(".reply.last > .msg") and not page.is_visible(".reply.last .tb")
    before = calls(page)
    page.click(".reply.last [data-action=reply-edit-cancel]")
    assert not page.is_visible(".reply.last [data-continue]")
    assert page.is_visible(".reply.last > .msg")
    assert page.evaluate("document.activeElement.dataset.action") == "reply-edit"
    settled(page)
    assert calls(page) == before


def test_continue_writes_a_reply_that_starts_with_your_text(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    page.click(".reply.last [data-action=reply-edit]")
    page.fill(".reply.last [data-continue] textarea", " Hello, friend")
    backend.replies = [" of mine."]
    page.click(".reply.last [data-continue] button[type=submit]")
    page.wait_for_selector(YOU_WROTE)
    settled(page)
    assert page.text_content(YOU_WROTE) == " Hello, friend"
    assert page.text_content(".reply.last > .msg") == " Hello, friend of mine."
    assert page.get_attribute(YOU_WROTE, "title") == "You wrote this part"
    # The new reply is a branch: Replies counts two.
    assert page.text_content(".reply.last [data-action=replies] .n") == "2"


def test_a_refused_continue_opens_the_box_again_with_your_text(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    page.click(".reply.last [data-action=reply-edit]")
    # The text profile stops at "\nUser:": text ending with its start is refused.
    page.fill(".reply.last [data-continue] textarea", " Hi\nUs")
    page.click(".reply.last [data-continue] button[type=submit]")
    page.wait_for_selector("#notice p")
    settled(page)
    assert page.is_visible(".reply.last [data-continue]")
    assert page.input_value(".reply.last [data-continue] textarea") == " Hi\nUs"
    assert page.input_value("#message") == ""  # not put in the message box


def test_edit_is_on_the_last_reply_only_and_not_while_one_is_written(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    backend.replies, backend.piece_delay = [" One two three four five six."], 0.3
    say(page, "Again")
    page.wait_for_selector("#writing:has-text('One')")
    assert page.query_selector("[data-action=reply-edit]") is None
    page.wait_for_selector(".reply.last [data-action=reply-edit]")
    settled(page)
    assert len(page.query_selector_all("[data-action=reply-edit]")) == 1


def test_the_line_above_the_box_shows_the_prefill_and_clear_removes_it(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    assert not page.is_visible("#starts")
    open_settings(page)
    set_prefill(page, " Dear friend,\nI write")
    assert page.is_visible("#starts")
    assert page.text_content("#starts-text") == " Dear friend,↵I write"
    # One line, cut if it's long.
    assert page.eval_on_selector("#starts-text", "e => getComputedStyle(e).whiteSpace") == "pre"
    page.click("#starts [data-action=prefill-clear]")
    until(page, lambda: not page.is_visible("#starts"), what="the line hides")
    assert prefill(page) == {"value": "", "origin": "default"}  # the setting is gone, not set to ""


def test_the_settings_row_sets_the_prefill_shows_its_origin_and_goes_back(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    set_prefill(page, " Once")
    row = "#panel .srow[data-setting=prefill]"
    page.wait_for_selector(f"{row}.changed")
    assert page.text_content(f"{row} .tag") == "chat"
    page.click(f"{row} button[data-set=prefill]")
    page.wait_for_selector(f"{row}:not(.changed)")
    settled(page)
    assert page.text_content(f"{row} .tag") == "default"
    assert not page.is_visible("#starts")


def test_a_prefill_s_notice_shows_on_the_page(clarity, page):  # noqa: F811
    """In text mode, a prefill with no leading space joins the last word of the prompt."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    set_prefill(page, "Dear")
    page.wait_for_selector("#notice p:has-text('leading space')")


def test_details_draws_the_prefill_as_its_own_piece(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    chat_on(page, redirect)
    open_settings(page)
    set_prefill(page, " He said")
    backend.replies = [" hello."]
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=details]")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    assert page.text_content("#panel [data-pane=text] mark.prefill") == " He said"
    assert page.is_visible("#panel .key .sw.prefill")


def test_the_reasoning_continue_kept_is_shaded(thinking, page):  # noqa: F811
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies = [REPLY]
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=reply-edit]")
    settled(page)
    page.click(".reply.last [data-action=reply-edit]")
    page.fill(".reply.last [data-continue] textarea", "Alpha beta")
    backend.replies = [" omega."]
    page.click(".reply.last [data-continue] button[type=submit]")
    page.wait_for_selector(YOU_WROTE)
    settled(page)
    page.click(".reply.last details.reasoning summary")
    kept = ".reply.last .rsn .you-wrote"
    assert page.get_attribute(kept, "title") == "Kept from the reply you edited"
    assert page.text_content(".reply.last .rsn") == page.text_content(kept)  # all of it


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_the_box_and_the_line_fit_at_390_px(clarity, page, scheme):  # noqa: F811
    _, redirect, backend = clarity
    page.emulate_media(color_scheme=scheme)
    page.set_viewport_size({"width": 390, "height": 800})
    replied(page, redirect, backend, " " + "Unbroken" * 40)
    open_settings(page)
    set_prefill(page, " A long prefill " * 10)
    page.click("#panel [data-action=panel-close]")
    page.click(".reply.last [data-action=reply-edit]")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    line = page.eval_on_selector("#starts", "e => e.getBoundingClientRect().height")
    clear = page.eval_on_selector(
        "#starts [data-action=prefill-clear]", "e => e.getBoundingClientRect().height"
    )
    assert line < 2 * clear + 8  # one line, Clear on it
