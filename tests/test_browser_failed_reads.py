"""A read that fails is said on the page: a load, a redraw on the first load, the wait for a
reply's end, and the picker's list. Made-up refusals only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import pytest

from tests.test_browser import chat_on, clarity, go_to, until  # noqa: F401
from tests.test_browser_picker import held_in_a_chat

pytestmark = pytest.mark.browser


def test_a_first_load_that_fails_says_so_on_its_own_page(clarity, page):  # noqa: F811
    """The stream says hello, then /state fails alone: no screen was chosen yet."""
    _, redirect, _ = clarity
    page.route("**/command", lambda route: route.abort())
    go_to(page, redirect)
    page.wait_for_selector("body[data-page=failed]")
    assert page.text_content("[data-for=failed] h1") == "The page didn't finish loading."
    assert page.text_content("#failed-error")


def test_a_reconnect_whose_load_fails_says_so_on_the_page(clarity, page):  # noqa: F811
    """The stream comes back, but /state fails: the page stays as the drop left it, and says why."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.route("**/command", lambda route: route.abort())
    page.evaluate("clarity.dropStream()")
    page.wait_for_selector('#notice [role=alert]:has-text("The page didn\'t finish loading")')
    assert page.get_attribute("body", "data-page") == "ready"


def test_a_redraw_that_fails_on_the_first_load_says_so(clarity, page):  # noqa: F811
    """Before the page is ready, as after: the notice shows once it is."""
    _, redirect, _ = clarity
    page.route("**/view/thread", lambda route: route.fulfill(status=503, body="A made-up refusal."))
    go_to(page, redirect)
    page.wait_for_selector("body[data-page=ready]")
    page.wait_for_selector("#notice [role=alert]:has-text('A made-up refusal.')")


def test_the_wait_for_a_reply_s_end_tries_again_then_says_it_stopped(clarity, page):  # noqa: F811
    """After a reload mid-reply, /state is read each second: one that fails is tried again, and
    after three the page says the reply shown may be out of date."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.replies, backend.piece_delay = [" Slowly," * 30], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing:has-text('Slowly, Slowly,')", state="attached")
    page.reload()
    page.wait_for_selector("#stop", state="visible")
    failed: list[str] = []

    def refuse(route):
        failed.append(route.request.url)
        route.abort()

    page.route("**/command", refuse)
    page.wait_for_selector("#notice [role=alert]:has-text('stopped checking')", timeout=10_000)
    assert len(failed) >= 3, failed  # tried again, not given up at the first


def test_a_picker_whose_read_fails_says_so_and_shows_the_list_read_last(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.route("**/view/picker", lambda route: route.fulfill(status=500, body="A made-up refusal."))
    page.click("#picker-button")
    page.wait_for_selector("#picker-menu:not([hidden])")
    said = page.text_content("#picker-menu .pk-reading")
    assert (
        said
        == "The profiles couldn't be read again, so this is the list read last: A made-up refusal."
    )
    assert page.locator("#picker-menu [data-model=tiny]").count()


def test_a_slow_picker_read_that_fails_leaves_its_list_undimmed_and_usable(clarity, page):  # noqa: F811
    """A read that passes 300 ms shows the picker busy and dimmed. When it then fails, the
    list read last is the one to use: no longer busy, not dimmed, and a row takes a click."""
    held = held_in_a_chat(clarity, page)
    page.click("#picker-button")
    until(page, lambda: len(held) == 1 and page.is_visible("#picker-menu"))
    assert page.locator(".pk-screen[aria-busy]").count()  # the slow case, not a quick failure
    held[0].fulfill(status=500, body="A made-up refusal.")
    page.wait_for_selector("#picker-menu .pk-reading:has-text('read last')")
    assert page.locator(".pk-screen[aria-busy]").count() == 0
    opacity = page.eval_on_selector("#pk-models", "(el) => getComputedStyle(el).opacity")
    assert opacity == "1", "the list read last is dimmed as if it were still being read"
    page.click("#picker-menu [data-model=tiny]", timeout=5_000)
    page.wait_for_selector("#picker-menu [data-profile=text]", state="visible")
