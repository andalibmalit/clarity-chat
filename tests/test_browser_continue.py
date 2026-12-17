"""Continue and the prefill in a real browser: Edit on the last reply opens a box with its
answer, Cancel sends nothing, Continue writes a reply whose shaded start is your text; the
line above the message box shows a prefill and Clear removes it; Settings' row sets it and
goes back; kept reasoning is shaded; Details draws the prefill; and it all fits at 390 px.

Run with `uv run pytest -m browser`. The words are made up.
"""

from __future__ import annotations

import pytest

from clarity_chat import commands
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
# Submits the form and reads it at once: is its box read-only, and how many buttons are on.
WAITS_AT_SUBMIT = """form => {
  form.requestSubmit();
  const on = [...form.querySelectorAll("button")].filter((b) => !b.disabled).length;
  return { readOnly: form.querySelector("textarea").readOnly, buttonsOn: on };
}"""
# Sends a message and lists, at once, the thread's controls that would start another call.
SEND_AND_READ = """text => {
  document.getElementById("message").value = text;
  document.getElementById("composer").requestSubmit();
  const starts = "[data-action=reply-edit], [data-action=regen], [data-action=edit], [data-switch]";
  return [...document.getElementById("thread").querySelectorAll(starts)].map((b) => b.outerHTML);
}"""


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
    """Settings, with More settings open: the prefill's row is in it."""
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) details.more")
    if not page.eval_on_selector("#panel details.more", "e => e.open"):
        page.click("#panel details.more summary")
    page.wait_for_selector("#panel .srow[data-setting=prefill] textarea")


def more_open(page) -> bool:
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) details.more")
    settled(page)
    return page.eval_on_selector("#panel details.more", "e => e.open")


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
    assert page.is_editable(".reply.last [data-continue] textarea")
    assert page.is_enabled(".reply.last [data-continue] button[type=submit]")
    assert page.input_value("#message") == ""  # not put in the message box


def test_continue_s_box_waits_while_its_reply_is_written(clarity, page):  # noqa: F811
    """Once the call starts, the box can't be edited or sent again until the reply is in."""
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    page.click(".reply.last [data-action=reply-edit]")
    page.fill(".reply.last [data-continue] textarea", " Hello")
    backend.replies, backend.piece_delay = [" one two three four five six."], 0.3
    # Read in the same task as the submit: before any redraw, the box is already waiting.
    form = ".reply.last [data-continue]"
    assert page.eval_on_selector(form, WAITS_AT_SUBMIT) == {"readOnly": True, "buttonsOn": 0}
    page.wait_for_selector("#writing:has-text('two')")
    # The redraw at the reply's start drops the box, as it drops every control: either way,
    # nothing in it can be pressed or typed in while the reply is written.
    assert page.query_selector(f"{form} button:not([disabled])") is None
    assert page.query_selector(f"{form} textarea:not([readonly])") is None
    assert page.evaluate("clarity.command('state')")["result"]["running"] is not None
    page.wait_for_selector(YOU_WROTE)
    settled(page)
    assert calls(page) == 2


def test_the_edit_box_grows_to_its_text_up_to_half_the_window(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    page.set_viewport_size({"width": 1280, "height": 800})
    lines = "\n".join(f"Line {n} of a made-up reply." for n in range(1, 9))
    replied(page, redirect, backend, " " + lines)
    page.click(".reply.last [data-action=reply-edit]")
    box = ".reply.last [data-continue] textarea"
    assert page.eval_on_selector(box, "e => e.scrollHeight <= e.clientHeight")  # all 8 lines
    page.fill(box, "\n".join(["More"] * 60))
    height = page.eval_on_selector(box, "e => e.getBoundingClientRect().height")
    assert 350 < height <= 400.5  # half the window, then it scrolls


def test_edit_is_on_the_last_reply_only_and_not_while_one_is_written(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    backend.replies, backend.piece_delay = [" One two three four five six."], 0.3
    # Read in the same task as Send: the controls that start a call go when it starts, as
    # Send does, not when the thread is drawn again.
    assert page.evaluate(SEND_AND_READ, "Again") == []
    page.wait_for_selector("#writing:has-text('One')")
    assert page.query_selector("[data-action=reply-edit]") is None
    assert page.evaluate("clarity.command('state')")["result"]["running"] is not None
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


def test_the_prefill_row_s_tag_doesn_t_say_default_while_it_sets(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    row = "#panel .srow[data-setting=prefill]"
    assert page.text_content(f"{row} .tag") == "default"
    # Sent on leaving the box; the tag is read in the same task, before any answer.
    tag = page.eval_on_selector(
        f"{row} textarea",
        """box => {
            box.value = " Once";
            box.dispatchEvent(new Event("change", { bubbles: true }));
            return box.closest(".srow").querySelector(".tag").textContent;
        }""",
    )
    assert tag == "setting…"
    until(page, lambda: prefill(page)["value"] == " Once", what="the prefill is set")
    page.wait_for_selector(f"{row}.changed")
    assert page.text_content(f"{row} .tag") == "chat"


def test_more_settings_stays_as_you_left_it(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend)
    open_settings(page)  # opens More settings
    page.click("#panel [data-action=panel-close]")
    page.click(".reply.last [data-action=details]")  # another panel between
    page.wait_for_selector("#panel:not([hidden]) [data-key=prompt]")
    page.click("#panel [data-action=panel-close]")
    assert more_open(page)
    page.click("#panel details.more summary")
    page.click("#panel [data-action=panel-close]")
    assert not more_open(page)


def test_a_prefill_s_notice_shows_on_the_page(clarity, page):  # noqa: F811
    """In text mode, a prefill with no leading space joins the last word of the prompt."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    set_prefill(page, "Dear")
    page.wait_for_selector("#notice p:has-text('start with a space')")
    assert page.text_content("#notice p") == commands.NO_LEADING_SPACE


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


@pytest.mark.parametrize("pane", ["text", "whitespace"])
def test_details_scrolls_a_long_prompt_to_the_prefill(clarity, page, pane):  # noqa: F811
    _, redirect, backend = clarity
    chat_on(page, redirect)
    open_settings(page)
    set_prefill(page, " He said")
    page.click("#panel [data-action=panel-close]")
    backend.replies = [" hello."]
    say(page, "\n".join(f"Line {n} of a long made-up message." for n in range(30)))
    page.wait_for_selector(".reply.last [data-action=details]")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-pane=text] mark.prefill")
    if pane != "text":
        page.click(f"#panel [data-key=prompt] .seg [data-pane={pane}]")
    mark = f"#panel [data-key=prompt] pre[data-pane={pane}] mark.prefill"
    assert page.eval_on_selector(mark, "m => m.closest('pre').scrollHeight > 400")  # it scrolls
    shown = page.eval_on_selector(
        mark,
        """m => {
            const box = m.closest("pre").getBoundingClientRect(), at = m.getBoundingClientRect();
            return at.top >= box.top && at.bottom <= box.bottom;
        }""",
    )
    assert shown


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


# --- a text that starts with a line break
# The HTML parser drops one line break right after <textarea>, so an Edit box whose text
# starts with one must keep it in its value, as the browser reads it.


def test_the_reply_s_edit_box_keeps_its_leading_line_break(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    replied(page, redirect, backend, "\nHello there.")
    page.click(".reply.last [data-action=reply-edit]")
    assert page.input_value(".reply.last [data-continue] textarea") == "\nHello there."


def test_your_message_s_edit_box_keeps_its_leading_line_break(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.replies = [" Fine."]
    say(page, "\nHello")
    page.wait_for_selector(".reply.last [data-action=reply-edit]")
    settled(page)
    page.hover(".turn.user .msg")
    page.click(".turn.user [data-action=edit]")
    assert page.input_value("#edit-text") == "\nHello"
