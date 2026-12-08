"""Try strengths in a real browser, on llama.cpp: Settings' Strength row answers your last
message again at each default strength, the thread stays put with one line saying where it
is, and Compare opens with a column per strength. Compare's Use V in this chat sets a
strength, at 1280 px and at 390 px, and Add a seed adds a row. Stop, a failed start and a
reload mid-way end as the page says.

The real llama.cpp backend on the fake llama-server, as tests/test_browser_steering.py runs
it: the profile `steered` at ×4.0, so the strengths are 0.0, 2.0, 4.0 and 6.0, and each new
one starts the model again. The test counts the starts by the scale each one passed. The
words the page draws from data are tests/test_web_strengths.py's. Made-up text only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import re
import threading

import pytest

from clarity_chat.backends import llama_cpp
from tests.test_browser import chat_on, settled
from tests.test_browser_steering import ROW, open_settings, reply, steered_chat  # noqa: F401 (a fixture)
from tests.test_steering_chat import scales

pytestmark = pytest.mark.browser

LINE = "#thread .sweeping"
TRY = f"{ROW} [data-action=try-strengths]"
ALL = [4.0, 0.0, 2.0, 6.0, 4.0]  # the chat's start, one per new strength, and back


def hold_from(monkeypatch, n: int) -> threading.Event:
    """Let the next n - 1 replies through and hold each one after, before its first token,
    until the returned gate is set."""
    gate, count = threading.Event(), [0]
    stream = llama_cpp.httpx.stream

    def held(*args, **kwargs):
        count[0] += 1
        if count[0] >= n:
            gate.wait(30)
        return stream(*args, **kwargs)

    monkeypatch.setattr(llama_cpp.httpx, "stream", held)
    return gate


def try_strengths(page) -> None:
    open_settings(page)
    page.click(TRY)


def heads(page) -> list[str]:
    """Compare's column labels, left to right."""
    texts = page.locator("#compare .colh").all_text_contents()
    return [m.group(0) for t in texts if (m := re.match(r"Strength [\d.]+", t))]


def test_try_strengths_keeps_the_thread_put_then_opens_compare(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    assert reply(page) == "steered ×4.0"
    start = page.get_attribute(".reply.last", "data-turn")
    open_settings(page)
    assert page.text_content("#try-line") == (
        "Answers your last message again at strength 0.0, 2.0 and 6.0 with the same seed, "
        "then opens Compare. On llama.cpp the model starts again for each new strength and "
        "once to come back: 4 starts."
    )
    gate = hold_from(monkeypatch, 2)  # the reply at 0.0 is made; the one at 2.0 waits
    try:
        page.click(TRY)
        page.wait_for_selector("#panel", state="hidden")
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        assert page.text_content(LINE) == (
            "Trying strength 2.0 (2 of 3)… Compare opens when it's done."
        )
        assert page.locator(".reply").count() == 1, "a reply the sweep made joined the thread"
        assert page.get_attribute(".reply.last", "data-turn") == start
        assert page.is_visible("#stop") and page.text_content("#stop-label") == "Stop the rest"
        assert page.is_hidden("#writing-box")
        assert "1 changed" in (page.text_content("#composer-row .ch") or "")
    finally:
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert heads(page) == ["Strength 0.0", "Strength 2.0", "Strength 4.0", "Strength 6.0"]
    assert scales(seen) == ALL
    assert page.locator(LINE).count() == 0
    assert page.locator("#composer-row .ch").count() == 0, "the chat's strength didn't go back"
    page.click("#compare-back")
    assert page.locator(".reply").count() == 1
    open_settings(page)
    assert page.text_content("#try-line") == (
        "This message already has a reply at strength 0.0, 2.0, 4.0 and 6.0. Try strengths "
        "opens Compare. To try others, change the strength first."
    )
    page.click(TRY)
    page.wait_for_selector("#compare:not([hidden])")
    settled(page)
    assert scales(seen) == ALL, "with every strength made, Try strengths started the model"


def test_at_390_px_use_v_sets_the_strength_from_the_cards(steered_chat, page):  # noqa: F811
    redirect, seen = steered_chat
    page.set_viewport_size({"width": 390, "height": 800})
    chat_on(page, redirect, "steered")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    use = "#compare .cellh [data-action=use-strength]"
    assert page.locator(use).all_text_contents() == [
        "Use 0.0 in this chat",
        "Use 2.0 in this chat",
        "Use 6.0 in this chat",
    ]
    assert page.is_visible(f"{use}:has-text('Use 2.0')")
    page.click(f"{use}:has-text('Use 2.0')")
    page.wait_for_selector("#compare .cellh:has-text('This chat uses strength 2.0')")
    settled(page)
    assert scales(seen) == [*ALL, 2.0]
    assert page.is_visible("#compare .cellh:has-text('This chat uses strength 2.0')")
    page.click("#compare-back")
    assert reply(page, "Again") == "steered ×2.0"


def test_stop_after_a_strength_ends_with_compare_and_says_where(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    gate = hold_from(monkeypatch, 2)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        page.click("#stop")
    finally:
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert page.text_content("#compare .status") == (
        "You stopped Try strengths at strength 2.0 (2 of 3)."
    )
    assert scales(seen)[-1] == 4.0, "the chat's strength didn't come back"


def test_stop_before_any_reply_says_so_in_the_thread(steered_chat, page, monkeypatch):  # noqa: F811
    """Nothing was made, so Compare would show one reply: the thread says it instead."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    gate = hold_from(monkeypatch, 1)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(1 of 3)')")
        page.click("#stop")
    finally:
        gate.set()
    page.wait_for_selector("#notice .status", timeout=20_000)
    settled(page)
    assert page.text_content("#notice .status") == (
        "You stopped Try strengths at strength 0.0 (1 of 3)."
    )
    assert page.is_hidden("#compare")
    assert scales(seen) == [4.0, 0.0, 4.0]


def test_a_start_that_fails_ends_with_compare_and_the_failure(steered_chat, page):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    seen["cvec"] = "fails"  # the start at 2.0 shows no vector ...
    seen["during_start"] = lambda: seen.update(cvec="loads", during_start=None)  # ... once
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert (page.text_content("#compare .problem") or "").startswith(
        "! Failed: at strength 2.0 (2 of 3), llama-server started without the vector"
    )
    assert heads(page) == ["Strength 0.0", "Strength 4.0"]
    assert scales(seen)[-1] == 4.0


def test_a_reload_mid_way_shows_the_place_and_settings_waits(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    start = page.get_attribute(".reply.last", "data-turn")
    gate = hold_from(monkeypatch, 2)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        page.reload()
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        assert page.is_visible("#stop") and page.is_hidden("#writing-box")
        assert page.get_attribute(".reply.last", "data-turn") == start
        open_settings(page)
        assert page.text_content("#panel .waits") == "Changes wait until Try strengths is done."
        assert page.text_content("#try-line") == (
            "Try strengths is at strength 2.0 (2 of 3). The strength goes back when it's done."
        )
        assert page.get_attribute(TRY, "aria-disabled") == "true"
        page.keyboard.press("Escape")
    finally:
        gate.set()
    page.wait_for_selector(LINE, state="detached", timeout=20_000)
    settled(page)
    assert scales(seen) == ALL
    assert page.locator(".reply").count() == 1
    assert page.is_hidden("#compare"), "a tab that didn't start the sweep opened Compare"


def test_add_a_seed_adds_a_row_at_the_same_strengths(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert page.text_content("#cmp-seeds .sl") == "1 seed: one sample at each strength."
    gate = hold_from(monkeypatch, 2)  # the new seed's reply at 4.0; then 0.0 waits
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        page.wait_for_selector("#cmp-seeds .sl:has-text('Adding a seed: strength 0.0 (1 of 3)…')")
        uses = page.locator("#compare [data-action=use-strength]")
        assert uses.count() and all(
            uses.nth(i).get_attribute("aria-disabled") == "true" for i in range(uses.count())
        )
    finally:
        gate.set()
    page.wait_for_selector("#compare .seed >> nth=1", timeout=20_000)
    settled(page)
    assert page.locator("#compare .seed").count() == 2
    assert page.text_content("#cmp-seeds .sl") == "2 seeds: 2 samples at each strength."
    assert heads(page) == ["Strength 0.0", "Strength 2.0", "Strength 4.0", "Strength 6.0"]
    assert scales(seen) == [*ALL, 0.0, 2.0, 6.0, 4.0]
