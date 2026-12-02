"""The tidy-up (v0.4.9 T; decision 16, states 52 to 54), in a real browser: the thread
follows a reply you sent, a chat opened from Chats shows its end, the Replies pop-out
opens in view and the page never scrolls, and a replay's flag reads in words. The before
state is the v0.4.7 walk's W1 to W3.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    chat_on,
    clarity,
    new_chat,
    open_drawer,
    open_replies,
    say,
    settled,
    until,
)

pytestmark = pytest.mark.browser

WIDE = {"width": 1440, "height": 800}  # the walk's width
TALL = "\n\n".join(f"Line {i} of a tall reply." for i in range(1, 31))  # past the thread's height

SHOWN = """s => {
  // The last element matching s starts inside the thread's visible part, a line of it seen.
  const e = [...document.querySelectorAll(s)].pop();
  const a = document.getElementById('threadarea').getBoundingClientRect();
  const r = e.getBoundingClientRect();
  return r.top >= a.top - 1 && r.top + 20 <= a.bottom;
}"""

PAGE = """() => ({
  scrolled: document.scrollingElement.scrollTop,
  overflow: document.scrollingElement.scrollHeight - innerHeight,
  top: document.getElementById('clarity-button').getBoundingClientRect().top,
})"""


def shown(page, selector: str) -> bool:
    return page.evaluate(SHOWN, selector)


def at_end(page) -> bool:
    return page.evaluate(
        "() => { const a = document.getElementById('threadarea');"
        " return a.scrollTop + a.clientHeight >= a.scrollHeight - 2; }"
    )


def a_tall_chat(page, redirect, backend) -> None:
    page.set_viewport_size(WIDE)
    chat_on(page, redirect, "long")
    backend.replies = [TALL]
    say(page, "First")
    page.wait_for_selector(".reply.last .tb")
    settled(page)


def test_after_send_your_message_and_the_reply_s_start_stay_in_view(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    a_tall_chat(page, redirect, backend)
    backend.replies, backend.piece_delay = [TALL], 0.05
    say(page, "Second")
    page.wait_for_selector("#writing:has-text('Line 2 ')")
    assert shown(page, "#thread .turn.user"), "your message isn't in view while it's answered"
    assert shown(page, "#writing"), "the reply's start isn't in view while it's written"
    page.wait_for_selector("#stop", state="hidden", timeout=30_000)
    assert shown(page, "#thread .turn.user"), "your message isn't in view after the reply"
    assert shown(page, ".reply.last .msg"), "the reply's start isn't in view after it ends"


def test_a_chat_opened_from_chats_shows_its_end(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    a_tall_chat(page, redirect, backend)
    first = new_chat(page)
    open_drawer(page)
    page.click(f"#drawer [data-resume='{first}']")
    page.wait_for_selector("#drawer", state="hidden")
    page.wait_for_selector(".reply.last .tb")
    until(page, lambda: at_end(page), what="the thread scrolled to its end")


def test_the_replies_pop_out_opens_in_view_and_the_page_never_scrolls(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    a_tall_chat(page, redirect, backend)  # a reply's 8 lines fit the thread: say more
    for text in ("Second", "Third"):
        backend.replies = [TALL]
        say(page, text)
        settled(page)
    backend.replies = [TALL]
    page.evaluate("clarity.command('regen', '1')")
    settled(page)
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 2')")
    # The thread scrolled up, as when you read back: a wheel over the message box moved the
    # whole page, hiding the top bar (the walk's shot 19).
    page.evaluate("document.getElementById('threadarea').scrollTop = 0")
    composer = page.locator("#message").bounding_box()
    assert composer
    page.mouse.move(composer["x"] + 40, composer["y"] + 10)
    page.mouse.wheel(0, 300)
    page.wait_for_timeout(300)  # a wheel scroll has no event to wait on that a fix keeps
    assert page.evaluate(PAGE)["scrolled"] == 0, "a wheel over the message box scrolled the page"
    assert page.evaluate(PAGE)["overflow"] <= 0, "the page itself overflows, beside the thread"
    for which in ("first", "again"):
        open_replies(page)
        box = page.evaluate(
            "() => { const a = document.getElementById('threadarea').getBoundingClientRect();"
            " const r = document.querySelector('.listpop').getBoundingClientRect();"
            " return {above: a.top - r.top, below: r.bottom - a.bottom}; }"
        )
        assert box["above"] <= 1 and box["below"] <= 1, f"opened {which}, it's cut off: {box}"
        state = page.evaluate(PAGE)
        assert state["scrolled"] == 0 and state["top"] >= 0, f"opened {which}: {state}"
        page.keyboard.press("Escape")
        page.wait_for_selector(".listpop", state="detached")


def test_a_replay_stopped_at_the_limit_says_so_in_words(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    chat_on(page, redirect)  # max_tokens 16
    backend.replies = [TALL, TALL]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    page.click("#panel [data-action=replay]")
    page.wait_for_selector("#panel .result", timeout=20_000)
    section = page.text_content("#panel [data-key=replay]") or ""
    assert "stopped at the token limit (max_tokens 16)" in section
    assert "! length" not in section
