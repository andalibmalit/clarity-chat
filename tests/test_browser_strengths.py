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

import dataclasses
import re
import threading

import pytest

from clarity_chat import commands
from clarity_chat.backends import llama_cpp
from clarity_chat.profiles import ConfigError
from tests import fake_llama
from tests.test_browser import (
    cancels,
    chat_on,
    open_replies,
    settled,
    until,
    waiting_its_turn,
)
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


def chat_at(value: str, where: str = "colh") -> str:
    """The head (or, under 700 px, the first row's card) of the column at strength `value`,
    when the chat uses it from the next reply."""
    inchat = ".inchat:text-is('In this chat, from the next reply')"
    return f"#compare .{where}:has-text('Strength {value}'):has({inchat})"


MAKES = "Add a seed makes 4 more replies, one at each strength; on llama.cpp, 4 model starts."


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
        "Answers your last message again at strength 0.0, 2.0 and 6.0 with the same seed "
        "(3 replies), then opens Compare. On llama.cpp the model starts again for each new "
        "strength and once to come back: 4 starts."
    )
    gate = hold_from(monkeypatch, 2)  # the reply at 0.0 is made; the one at 2.0 waits
    try:
        page.click(TRY)
        page.wait_for_selector("#panel", state="hidden")
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        assert page.text_content(LINE) == "Trying strength 2.0 (2 of 3)…"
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
    page.wait_for_selector(chat_at("2.0", "cellh"))
    settled(page)
    assert scales(seen) == [*ALL, 2.0]
    assert page.is_visible(chat_at("2.0", "cellh"))
    page.click("#compare-back")
    assert reply(page, "Again") == "steered ×2.0"


def test_stop_after_a_strength_ends_with_compare_and_says_where(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    said = cancels(monkeypatch)
    gate = hold_from(monkeypatch, 2)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "sweep"}]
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
    said = cancels(monkeypatch)
    gate = hold_from(monkeypatch, 1)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(1 of 3)')")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "sweep"}]
    finally:
        gate.set()
    page.wait_for_selector("#notice .status", timeout=20_000)
    settled(page)
    assert page.text_content("#notice .status") == (
        "You stopped Try strengths at strength 0.0 (1 of 3)."
    )
    assert page.is_hidden("#compare")
    assert page.locator(LINE).count() == 0, "the sweep's line stayed"
    assert page.is_hidden("#stop")
    assert scales(seen) == [4.0, 0.0, 4.0]


def test_a_stop_while_the_sweep_waits_its_turn_tries_no_strength(steered_chat, page, monkeypatch):  # noqa: F811
    """Stop shows as Try strengths is pressed, before the server starts the sweep: the
    sweep waits its turn behind any command running. A Stop pressed then is kept: the sweep
    starts stopped, so no strength is tried and the model doesn't start again."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    said = cancels(monkeypatch)
    gate, waits = waiting_its_turn(monkeypatch, "sweep")
    try:
        try_strengths(page)
        until(page, waits.is_set, what="the sweep waiting its turn")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "sweep"}]
    finally:
        gate.set()
    page.wait_for_selector("#notice .status", timeout=20_000)
    settled(page)
    assert page.text_content("#notice .status") == (
        "You stopped Try strengths at strength 0.0 (1 of 3)."
    )
    assert page.is_hidden("#compare")
    assert page.locator(LINE).count() == 0, "the sweep's line stayed"
    assert page.is_hidden("#stop")
    assert scales(seen) == [4.0]


def test_a_stop_mid_reply_says_the_reply_is_cut_short(steered_chat, page, monkeypatch):  # noqa: F811
    """Stop while the reply at 0.0 is written: the reply stays, cut, in its row, and the
    notice says so beside where the sweep stopped."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    said = cancels(monkeypatch)
    gate, reached = hold_after_first_token(monkeypatch)  # the reply at 0.0
    try:
        try_strengths(page)
        until(page, reached.is_set, what="the first token at 0.0")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
    finally:
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert page.text_content("#compare .status") == (
        "You stopped Try strengths at strength 0.0 (1 of 3). The reply at strength 0.0 is cut "
        "short and stays in its row."
    )
    assert heads(page) == ["Strength 0.0", "Strength 4.0"]


def test_stop_hides_while_the_sweep_goes_back(steered_chat, page):  # noqa: F811
    """The start back at the chat's strength can't be stopped: the line says what runs, and
    Stop isn't offered."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    gate, back = threading.Event(), threading.Event()

    def during_start():
        if len(seen["argv"]) == 5:  # the chat's, then 0.0, 2.0 and 6.0: this one goes back
            back.set()
            gate.wait(30)

    seen["during_start"] = during_start
    try:
        try_strengths(page)
        until(page, back.is_set, what="the start back at 4.0")
        page.wait_for_selector(f"{LINE}:has-text('Going back')")
        assert page.text_content(LINE) == "Going back to this chat's strength…"
        until(page, lambda: page.is_hidden("#stop"), what="Stop hidden while going back")
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert scales(seen) == ALL


def test_while_a_strength_starts_try_strengths_waits_and_says_no_plan(steered_chat, page):  # noqa: F811
    """A strength typed in the row starts the model: until it has, Try strengths waits with
    the rest of the panel, and its line, a plan for the old strength, is gone."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    open_settings(page)
    assert page.text_content("#try-line")
    gate, starting = threading.Event(), threading.Event()

    def during_start():
        starting.set()
        gate.wait(30)

    seen["during_start"] = during_start
    try:
        page.fill(f"{ROW} #set-steering_scale", "2.0")
        page.press(f"{ROW} #set-steering_scale", "Enter")
        until(page, starting.is_set, what="the start at 2.0")
        page.wait_for_selector("#settings-waits")
        assert page.get_attribute(TRY, "aria-disabled") == "true"
        assert page.text_content("#try-line") == ""
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 2.0]


def nine_columns(steered_chat, page) -> None:  # noqa: F811
    """Compare open in a 1280 px window with nine strengths, one reply each: each Try
    strengths from a new strength adds columns."""
    redirect, _ = steered_chat
    page.set_viewport_size({"width": 1280, "height": 900})
    chat_on(page, redirect, "steered")
    reply(page)
    swept = page.evaluate(
        "clarity.command('sweep', 'steering_scale 0.0 1.0 2.0 3.0 5.0 6.0 7.0 8.0')"
    )
    assert "result" in swept, swept
    page.evaluate("clarity.refresh()")
    settled(page)
    try_strengths(page)  # every default strength has its reply: it opens Compare
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert len(heads(page)) == 9


def test_nine_columns_keep_their_width_and_scroll_sideways(steered_chat, page):  # noqa: F811
    """At nine columns each keeps 180 px, Compare scrolls sideways with its heads, each
    card's Show this reply stays inside it, and the seed labels (each row's first cell, its
    seed) stay where they were, with nothing showing to their left."""
    nine_columns(steered_chat, page)
    cards = page.locator("#compare .cmp-row:not(.cmp-heads) .card")
    tops = page.locator("#compare .cmp-heads .colh")
    assert cards.count() == 9
    for i in range(9):
        card, top = cards.nth(i).bounding_box(), tops.nth(i).bounding_box()
        assert card and top
        assert card["width"] >= 180, f"column {i + 1} is {card['width']:.0f} px"
        assert abs(card["x"] - top["x"]) < 1, f"column {i + 1}'s head isn't over its card"
        go = cards.nth(i).locator(".go, .here").bounding_box()
        assert go and go["x"] + go["width"] <= card["x"] + card["width"] + 0.5, (
            f"column {i + 1}'s Show this reply runs out of its card"
        )
    compare = page.locator("#compare")
    assert compare.evaluate("c => c.scrollWidth > c.clientWidth"), "Compare doesn't scroll"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
        "the page, not Compare, scrolls sideways"
    )
    seed = page.locator("#compare .cmp-row:not(.cmp-heads) .seed").first
    before = seed.bounding_box()
    first = cards.first.bounding_box()
    assert before and first and before["x"] + before["width"] <= first["x"], (
        f"the seed label {before} runs over the first card {first}"
    )
    compare.evaluate("c => { c.scrollLeft = c.scrollWidth; }")
    page.wait_for_function("document.querySelector('#compare').scrollLeft > 0")
    after = seed.bounding_box()
    assert before and after and abs(after["x"] - before["x"]) < 1, (
        f"the seed label moved from {before} to {after} as Compare scrolled"
    )
    # Scrolled right, the columns pass under the seed labels and the gutter to their left
    # (Compare's left padding); neither a card nor a head shows there.
    shown = page.evaluate(
        """() => {
          const compare = document.querySelector('#compare');
          const view = compare.getBoundingClientRect();
          const shown = [];
          for (const row of compare.querySelectorAll('.cmp-row')) {
            const box = row.getBoundingClientRect();
            const y = box.top + Math.min(box.height / 2, 20);
            if (y < view.top || y > view.bottom) continue;
            const edge = row.firstElementChild.getBoundingClientRect().right;
            for (let x = view.left + 1; x < edge - 1; x += 4) {
              const hit = document.elementFromPoint(x, y)?.closest('.card, .colh');
              if (hit) shown.push(`${hit.className} at ${Math.round(x - view.left)} px`);
            }
          }
          return shown;
        }"""
    )
    assert not shown, f"left of the seed labels' right edge, Compare shows {shown[:3]}"


def test_tabbing_into_scrolled_columns_stops_clear_of_the_seed_labels(steered_chat, page):  # noqa: F811
    """Scrolled right until the first column's Use sits under the seed labels, Tab from Add
    a seed goes to that Use, and Compare scrolls it out to the right of the labels. The
    browser counts a control under them as in view, as it's inside Compare's box, so on its
    own it scrolls nothing and the focus can't be seen."""
    nine_columns(steered_chat, page)
    page.focus("#compare [data-action=add-seed]")
    compare = page.locator("#compare")
    # The heads' first column 60 px from Compare's left edge: under the gutter's cover and
    # the seed column, which end 142 px in.
    under = compare.evaluate(
        """c => {
          c.scrollLeft = 0;
          const head = c.querySelector('.cmp-heads .colh').getBoundingClientRect();
          c.scrollLeft = head.left - c.getBoundingClientRect().left - 60;
          return c.scrollLeft;
        }"""
    )
    assert under > 0, "Compare didn't scroll"
    page.keyboard.press("Tab")
    first = page.locator("#compare .cmp-heads .colh").first
    assert first.evaluate("head => head.contains(document.activeElement)"), (
        "Tab from Add a seed went elsewhere than the first column's head"
    )
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => done()))")
    seed = page.locator("#compare .cmp-row:not(.cmp-heads) .seed").first.bounding_box()
    focused = page.evaluate(
        "() => { const box = document.activeElement.getBoundingClientRect(); return box.left; }"
    )
    card = page.locator("#compare .cmp-row:not(.cmp-heads) .card").first.bounding_box()
    assert seed and card
    edge = seed["x"] + seed["width"]
    assert focused >= edge and card["x"] >= edge, (
        f"the focused Use starts at {focused:.0f} px and its card at {card['x']:.0f} px, "
        f"under the seed labels, which end at {edge:.0f} px"
    )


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
        assert page.text_content("#panel .waits") == "Changes wait until the strengths are tried."
        assert page.text_content("#try-line") == (
            "Trying strength 2.0 (2 of 3)… The strength goes back when it's done."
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


def test_settings_keeps_what_it_drew_when_its_redraw_would_wait(steered_chat, page, monkeypatch):  # noqa: F811
    """While a command runs, a redraw asks Settings with `redraw=1` and is answered 204 when
    its read would wait. The panel then stays as drawn: no blank, no error. Settings opened
    by a click asks without it, so it waits and opens. The 204 comes from a race the page
    can't time (a start between the view's reads), so the test answers it."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    asked: list[str] = []
    page.on(
        "request",
        lambda request: asked.append(request.url) if "/view/settings" in request.url else None,
    )
    redraw = """async () => {
      await clarity.refresh();
      try { await clarity.panelDrawn; return null; } catch (error) { return String(error); }
    }"""
    answered: list[str] = []

    def wait(route) -> None:
        answered.append(route.request.url)
        route.fulfill(status=204)

    gate = hold_from(monkeypatch, 2)
    try:
        try_strengths(page)  # opens Settings, then Try strengths closes it
        page.wait_for_selector(f"{LINE}:has-text('(2 of 3)')")
        clicked = len(asked)
        open_settings(page)  # during the sweep's reply: it opens at once
        assert "redraw" not in asked[clicked], f"the click asked {asked[clicked]}"
        assert page.evaluate(redraw) is None
        page.route(lambda url: "/view/settings?" in url and "redraw=1" in url, wait)
        drawn = page.inner_html("#panel")
        assert page.evaluate(redraw) is None
        assert answered, "no redraw asked Settings"
        assert page.inner_html("#panel") == drawn, "a 204 changed the panel"
        assert page.is_visible("#panel [data-setting=steering_scale]")
        assert page.query_selector("#notice [role=alert]") is None
        page.keyboard.press("Escape")
    finally:
        page.unroute_all()
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert scales(seen) == ALL


def test_add_a_seed_adds_a_row_at_the_same_strengths(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert page.text_content("#cmp-seeds .sl") == f"1 seed: one sample at each strength. {MAKES}"
    here = page.get_attribute("#compare .card:has(.here)", "data-call")
    gate = hold_from(monkeypatch, 2)  # the new seed's reply at 4.0; then 0.0 waits
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        page.wait_for_selector("#cmp-seeds .sl:has-text('Adding a seed: strength 0.0 (2 of 4)…')")
        uses = page.locator("#compare [data-action=use-strength]")
        assert uses.count() and all(
            uses.nth(i).get_attribute("aria-disabled") == "true" for i in range(uses.count())
        )
    finally:
        gate.set()
    page.wait_for_selector("#compare .seed >> nth=1", timeout=20_000)
    settled(page)
    assert page.locator("#compare .seed").count() == 2
    assert page.text_content("#cmp-seeds .sl") == f"2 seeds at each strength. {MAKES}"
    assert heads(page) == ["Strength 0.0", "Strength 2.0", "Strength 4.0", "Strength 6.0"]
    assert scales(seen) == [*ALL, 0.0, 2.0, 6.0, 4.0]
    # The thread is back on the reply it showed: Add a seed's /regen moved it to the new one.
    assert page.get_attribute("#compare .card:has(.here)", "data-call") == here
    page.click("#compare-back")
    assert page.get_attribute(".reply.last", "data-call") == here


def compare_open(page, redirect) -> None:
    """A chat on `steered` with one reply, Try strengths done and Compare open."""
    chat_on(page, redirect, "steered")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)


SEED_STOP = "#cmp-seeds [data-action=stop-seed]"
CUT_FIRST = "You stopped Add a seed at its first reply, which is cut short and stays in its row."


def test_a_stop_whose_start_back_fails_says_both_in_the_thread(steered_chat, page, monkeypatch):  # noqa: F811
    """Nothing was made, and the model didn't start again at the profile's 4.0: the thread
    says both, and the way back is the Strength row's own button."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    said = cancels(monkeypatch)
    gate = hold_from(monkeypatch, 1)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(1 of 3)')")
        seen["cvec"] = "fails"  # the start back at 4.0 shows no vector ...
        seen["during_start"] = lambda: seen.update(cvec="loads", during_start=None)  # ... once
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "sweep"}]
    finally:
        gate.set()
    page.wait_for_selector("#notice [role]", timeout=20_000)
    settled(page)
    said = page.text_content("#notice [role]") or ""
    assert said.startswith(
        "! You stopped Try strengths at strength 0.0 (1 of 3). The model didn't start again "
        "at strength 4.0 (llama-server started without the vector"
    ), said
    assert said.endswith(
        "This chat is at strength 0.0 now. To go back, press Back to 4.0 (profile) in "
        "Settings' Strength row."
    ), said
    assert page.is_hidden("#compare")
    assert scales(seen) == [4.0, 0.0, 4.0, 0.0]
    open_settings(page)
    assert page.text_content(f"{ROW} [data-set='steering_scale']") == "Back to 4.0 (profile)"


def hold_after_first_token(monkeypatch, at_end=None) -> tuple[threading.Event, threading.Event]:
    """Hold the next reply after its first chunk (its text and tokens) until the returned
    gate is set; the other event is set once that chunk is out. A cancel then ends the
    reply as `cancelled`, with its tokens, as a Stop in the middle of a reply does.
    `at_end`, if given, runs in the reply's thread as its stream closes: after the reply's
    last look for a cancel, before the reply is written."""
    gate, reached = threading.Event(), threading.Event()
    iter_bytes = fake_llama.Stream.iter_bytes

    def held(self):
        lines = iter_bytes(self)
        yield next(lines)
        if reached.is_set():
            yield from lines
            return
        reached.set()
        gate.wait(30)
        try:
            yield from lines
        finally:  # the backend leaves the stream at its last chunk, or at a cancel
            if at_end:
                at_end()

    monkeypatch.setattr(fake_llama.Stream, "iter_bytes", held)
    return gate, reached


def test_add_a_seed_stops_from_its_line_and_tries_no_strength(steered_chat, page, monkeypatch):  # noqa: F811
    """Stop during Add a seed's first reply ends the click there, as a stopped reply in
    Draft again does: no sweep, so no start. The cancel lands mid-reply, so the reply is
    cut short."""
    redirect, seen = steered_chat
    compare_open(page, redirect)
    gate, reached, landed = stop_lands(monkeypatch, "mid-reply")  # the new seed's at 4.0
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        until(page, reached.is_set, what="the new seed's first token")
        assert page.text_content("#cmp-seeds .sl") == "Adding a seed: strength 4.0 (1 of 4)…"
        assert page.locator(SEED_STOP).count() == 1, "no Stop in the seed line"
        assert page.text_content(SEED_STOP) == "Stop"
        page.click(SEED_STOP)
        until(page, landed.is_set, what="the Stop's cancel")
    finally:
        gate.set()
    until(page, lambda: page.locator("#compare .status").count(), what="the stop's line")
    settled(page)
    assert page.text_content("#compare .status") == CUT_FIRST
    assert scales(seen) == ALL, "the sweep went on after the Stop"
    assert page.locator(SEED_STOP).count() == 0
    assert page.locator("#compare .card:has(.here) .cfoot").inner_text().startswith("reply 1 of"), (
        "the thread moved to the stopped reply"
    )
    assert page.get_attribute("#cmp-seeds [data-action=add-seed]", "aria-disabled") is None


def stop_lands(monkeypatch, at: str) -> tuple[threading.Event, threading.Event, threading.Event]:
    """hold_after_first_token's hold, released by the Stop's cancel itself, so where the
    cancel lands is fixed (`at`): before the reply reads its next chunk ("mid-reply"); after
    its last chunk, before it is written ("at-its-last-token"); or once the reply has ended
    whole ("after-it-ended"), when the cancel stops nothing. Returns the hold's gate, the
    event set at its first chunk, and one set once the cancel has run."""
    ended, landed = threading.Event(), threading.Event()

    def at_end():
        ended.set()
        if at == "at-its-last-token":
            landed.wait(10)

    gate, reached = hold_after_first_token(monkeypatch, at_end)
    real = commands.COMMANDS["cancel"]

    def landing(c, args, emit):
        if landed.is_set():  # only the Stop's
            return real.run(c, args, emit)
        if at != "mid-reply":
            gate.set()
            ended.wait(10)
        for _ in range(400 if at == "after-it-ended" else 0):
            if c.running is None:
                break
            threading.Event().wait(0.05)
        said = real.run(c, args, emit)
        landed.set()
        gate.set()
        return said

    monkeypatch.setitem(commands.COMMANDS, "cancel", dataclasses.replace(real, run=landing))
    return gate, reached, landed


@pytest.mark.parametrize("at", ["mid-reply", "at-its-last-token", "after-it-ended"])
def test_the_thread_s_stop_in_add_a_seed_opens_compare(steered_chat, page, monkeypatch, at):  # noqa: F811
    """Back to the chat while Add a seed's first reply is written, then the thread's Stop:
    the click ends as the seed line's Stop does, and Compare opens to say so, as the
    thread's line promised. No sweep, so no start. A cancel that lands once the reply has
    ended whole stops nothing on the server, but the click still ends there, and nothing
    says the Stop found nothing running."""
    redirect, seen = steered_chat
    compare_open(page, redirect)
    gate, reached, landed = stop_lands(monkeypatch, at)  # the new seed's reply at 4.0
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        until(page, reached.is_set, what="the new seed's first token")
        page.click("#compare-back")
        assert page.is_hidden("#compare")
        page.wait_for_selector("#stop", state="visible")
        page.click("#stop")
        until(page, landed.is_set, what="the Stop's cancel")
    finally:
        gate.set()
    until(
        page,
        lambda: page.is_visible("#compare") and page.locator("#compare .status").count(),
        timeout=20,
        what="Compare open with the stop's line",
    )
    settled(page)
    # Only a cancel that lands mid-reply cuts it; later, the reply ended whole.
    first = CUT_FIRST if at == "mid-reply" else "You stopped Add a seed at its first reply."
    assert page.text_content("#compare .status") == first
    assert page.locator("#compare .status").count() == 1, page.inner_text("#compare")
    assert page.inner_text("#notice") == ""
    assert scales(seen) == ALL, "the sweep went on after the Stop"


def test_add_a_seed_stopped_in_its_sweep_says_add_a_seed(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    compare_open(page, redirect)
    here = page.get_attribute("#compare .card:has(.here)", "data-call")
    said = cancels(monkeypatch)
    gate = hold_from(monkeypatch, 3)  # the new seed at 4.0 and 0.0; 2.0 waits
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        page.wait_for_selector("#cmp-seeds .sl:has-text('strength 2.0 (3 of 4)')")
        assert page.locator(SEED_STOP).count() == 1, "no Stop in the seed line"
        page.click(SEED_STOP)
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "sweep"}]
    finally:
        gate.set()
    until(  # after the start back at 4.0, as Try strengths' ending is waited for
        page,
        lambda: page.locator("#compare .status").count(),
        timeout=20,
        what="the stop's line",
    )
    settled(page)
    assert page.text_content("#compare .status") == (
        "You stopped Add a seed at strength 2.0 (3 of 4)."
    )
    assert scales(seen)[-1] == 4.0
    assert page.get_attribute("#compare .card:has(.here)", "data-call") == here


def test_on_llama_cpp_use_says_the_model_is_starting_and_waits(steered_chat, page):  # noqa: F811
    redirect, seen = steered_chat
    compare_open(page, redirect)
    gate = threading.Event()
    seen["during_start"] = lambda: gate.wait(30)  # the start at 2.0 waits
    try:
        page.click("#compare .colh [data-action=use-strength]:has-text('Use 2.0')")
        until(
            page,
            lambda: page.text_content("#cmp-seeds .sl") == "Starting the model at strength 2.0…",
            what="the start in the seed line",
        )
        buttons = page.locator(
            "#compare [data-action=use-strength], #compare [data-action=add-seed]"
        )
        assert all(
            buttons.nth(i).get_attribute("aria-disabled") == "true" for i in range(buttons.count())
        ), "a button stayed live while the model starts"
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector(chat_at("2.0"))
    settled(page)
    assert scales(seen) == [*ALL, 2.0]
    assert page.text_content("#cmp-seeds .sl") == f"1 seed: one sample at each strength. {MAKES}"


def test_use_that_ends_the_chat_opens_the_profiles(steered_chat, page):  # noqa: F811
    """Use 6.0: the start at 6.0 fails and so does 4.0 again, so no chat runs. As in
    Settings, Compare closes, the sentence shows above the box and the profiles open."""
    redirect, seen = steered_chat
    compare_open(page, redirect)
    seen["cvec"] = "fails"  # every start from here shows no vector
    page.click("#compare .colh [data-action=use-strength]:has-text('Use 6.0')")
    until(page, lambda: page.is_hidden("#compare"), what="Compare closes")
    page.wait_for_selector("#notice [role=alert]:has-text('failed too')")
    said = page.text_content("#notice [role=alert]") or ""
    assert said.startswith("! Failed: ") and "/set:" not in said, said
    page.wait_for_selector("#picker-menu:not([hidden])")
    assert scales(seen) == [*ALL, 6.0, 4.0]


def test_a_sweep_that_ends_the_chat_opens_the_profiles(steered_chat, page):  # noqa: F811
    """2.0 is made; 6.0 can't start, nor can 2.0 again."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) >= 3 else "loads")
    try_strengths(page)
    page.wait_for_selector("#notice [role=alert]:has-text('failed too')", timeout=20_000)
    said = page.text_content("#notice [role=alert]") or ""
    assert said.startswith("! Failed: ") and "/sweep:" not in said, said
    until(page, lambda: page.is_visible("#picker-menu"), what="the profiles open")
    assert page.is_hidden("#compare")
    assert scales(seen) == [4.0, 0.0, 2.0, 6.0, 2.0]


def test_add_a_seed_after_use_tries_compare_s_strengths(steered_chat, page):  # noqa: F811
    """After Use 2.0 a bare sweep would try 0, 1.0 and 3.0: Add a seed sends the columns'."""
    redirect, seen = steered_chat
    compare_open(page, redirect)
    page.click("#compare .colh [data-action=use-strength]:has-text('Use 2.0')")
    page.wait_for_selector(chat_at("2.0"))
    settled(page)
    page.click("#cmp-seeds [data-action=add-seed]")
    page.wait_for_selector("#compare .seed >> nth=1", timeout=20_000)
    settled(page)
    assert heads(page) == ["Strength 0.0", "Strength 2.0", "Strength 4.0", "Strength 6.0"]
    assert page.text_content("#cmp-seeds .sl") == f"2 seeds at each strength. {MAKES}"
    assert scales(seen) == [*ALL, 2.0, 0.0, 4.0, 6.0, 2.0]


def test_at_the_last_strength_stop_is_just_stop(steered_chat, page, monkeypatch):  # noqa: F811
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    gate = hold_from(monkeypatch, 3)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(3 of 3)')")
        assert page.text_content("#stop-label") == "Stop"
    finally:
        gate.set()
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)


def answered_late(monkeypatch) -> tuple[threading.Event, threading.Event]:
    """The sweep's answer waits, once all its events are sent, until the returned gate is
    set: (the event set when it is ready, the gate). The page's redraws from events then
    land while the sweep still runs, so only a redraw on its answer can draw its end."""
    ready, gate = threading.Event(), threading.Event()
    real = commands.COMMANDS["sweep"]

    def late(c, args, emit):
        try:
            return real.run(c, args, emit)
        finally:
            ready.set()
            gate.wait(30)

    monkeypatch.setitem(commands.COMMANDS, "sweep", dataclasses.replace(real, run=late))
    return ready, gate


def test_the_sweep_s_end_is_drawn_from_its_answer(steered_chat, page, monkeypatch):  # noqa: F811
    """No event follows a sweep's last: its start back says the model is ready while the
    sweep still runs. Stopped before any reply, it opens no Compare, so the page's redraw
    on the answer is what takes the thread's line away and brings Send back."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    said = cancels(monkeypatch)
    ready, answer = answered_late(monkeypatch)
    gate = hold_from(monkeypatch, 1)
    try:
        try_strengths(page)
        page.wait_for_selector(f"{LINE}:has-text('(1 of 3)')")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        gate.set()
        until(page, ready.is_set, what="the sweep's last event")
        page.evaluate("async () => { await clarity.refresh(); }")  # newest: drawn mid-sweep
        assert page.text_content(LINE) == "Going back to this chat's strength…"
        assert page.is_hidden("#send")
    finally:
        gate.set()
        answer.set()
    page.wait_for_selector("#notice .status", timeout=20_000)
    assert page.text_content("#notice .status") == (
        "You stopped Try strengths at strength 0.0 (1 of 3)."
    )
    assert page.locator(LINE).count() == 0, "the sweep's line stayed after its answer"
    assert page.is_visible("#send") and page.is_hidden("#stop")
    assert scales(seen) == [4.0, 0.0, 4.0]


WATCH_WRITING = """() => {
  window.writingShown = false;
  const box = document.getElementById("writing-box");
  new MutationObserver((changes) => {
    // A change from no hidden attribute: the box showed, however briefly.
    const shown = changes.some((change) => change.oldValue === null);
    if (shown || !box.hidden) window.writingShown = true;
  }).observe(box, { attributes: true, attributeFilter: ["hidden"], attributeOldValue: true });
}"""


def test_no_writing_box_shows_while_strengths_are_tried(steered_chat, page):  # noqa: F811
    """Each strength's reply starts with a reply_start event, as Again's do; the sweep's
    are written nowhere, so "Writing…" never shows, not even until the next redraw."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    page.evaluate(WATCH_WRITING)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    assert scales(seen) == ALL
    assert page.evaluate("window.writingShown") is False, "the writing box showed in the sweep"


def held_states(monkeypatch) -> threading.Event:
    """Each /state waits until the returned gate is set: the page then redraws nothing, so
    what it shows comes from the events alone."""
    gate = threading.Event()
    real = commands.COMMANDS["state"]

    def held(c, args, emit):
        gate.wait(30)
        return real.run(c, args, emit)

    monkeypatch.setitem(commands.COMMANDS, "state", dataclasses.replace(real, run=held))
    return gate


def test_replies_after_try_strengths_say_which_is_being_written(steered_chat, page, monkeypatch):  # noqa: F811
    """The sweep's place is forgotten once it ends: three replies made after it say which
    is being written as each starts, from its reply_start event, as they do in a chat that
    never tried strengths. The redraws wait meanwhile, so the words can't come from one."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    page.click("#compare-back")
    open_replies(page)
    page.fill("#more-n", "3")
    gate = hold_from(monkeypatch, 2)  # the first is made; the second waits, started
    states = held_states(monkeypatch)
    try:
        page.click(".listpop button[type=submit]")
        until(
            page,
            lambda: page.text_content("#writing-status") == "Writing reply 2 of 3",
            what="Writing reply 2 of 3, with no redraw",
        )
        # Shown, but empty until the held reply (the one hold_from pauses) writes its first
        # token, so not "visible" to Playwright.
        assert page.get_attribute("#writing-box", "hidden") is None
        assert page.text_content("#stop-label") == "Stop the rest"
    finally:
        states.set()
        gate.set()
    settled(page)
    assert scales(seen) == ALL, "replies at the chat's own strength started the model"


def test_add_a_seed_s_stop_hides_while_its_sweep_goes_back(steered_chat, page):  # noqa: F811
    """As the thread's Stop does: the start back at the chat's strength can't be stopped,
    so the seed line's Stop isn't offered while it runs."""
    redirect, seen = steered_chat
    compare_open(page, redirect)
    gate, back = threading.Event(), threading.Event()

    def during_start():
        # The chat's, Try strengths' four, then Add a seed's 0.0, 2.0 and 6.0: this one goes back.
        if len(seen["argv"]) == 9:
            back.set()
            gate.wait(30)

    seen["during_start"] = during_start
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        until(page, back.is_set, timeout=20, what="Add a seed's start back at 4.0")
        until(page, lambda: page.is_hidden(SEED_STOP), what="the seed line's Stop hidden")
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector("#compare .seed >> nth=1", timeout=20_000)
    settled(page)
    assert scales(seen) == [*ALL, 0.0, 2.0, 6.0, 4.0]


def test_a_refused_switch_back_keeps_add_a_seed_s_ending(steered_chat, page, monkeypatch):  # noqa: F811
    """Add a seed stopped in its sweep, and the switch back to the reply the thread showed
    is refused: Compare says both, the refusal and where Add a seed stopped."""
    redirect, _ = steered_chat
    compare_open(page, redirect)
    real = commands.COMMANDS["switch"]

    def refused(c, args, emit):
        raise ConfigError("A made-up refusal.")

    monkeypatch.setitem(commands.COMMANDS, "switch", dataclasses.replace(real, run=refused))
    said = cancels(monkeypatch)
    gate = hold_from(monkeypatch, 3)  # the new seed at 4.0 and 0.0; 2.0 waits
    try:
        page.click("#cmp-seeds [data-action=add-seed]")
        page.wait_for_selector("#cmp-seeds .sl:has-text('strength 2.0 (3 of 4)')")
        page.click(SEED_STOP)
        until(page, lambda: said, what="the Stop's cancel")
    finally:
        gate.set()
    until(page, lambda: page.locator("#compare .problem").count(), timeout=20, what="the refusal")
    settled(page)
    problems = page.locator("#compare .problem").all_inner_texts()
    assert len(problems) == 1 and problems[0].endswith("A made-up refusal."), problems
    assert page.locator("#compare .status").all_inner_texts() == [
        "You stopped Add a seed at strength 2.0 (3 of 4)."
    ]


CUT = """() => {
  // The open popover's bottom, against the grid's when the grid clips what overflows it.
  const pop = document.querySelector("#compare .card .pop:not([hidden])").getBoundingClientRect();
  const grid = document.querySelector("#compare .cmp-grid");
  if (getComputedStyle(grid).overflowY === "visible") return "";
  const bottom = grid.getBoundingClientRect().bottom;
  const below = Math.round(pop.bottom - bottom);
  if (below > 0) return `the popover runs ${below} px below the grid, which clips it`;
  if (grid.scrollHeight > grid.clientHeight) return "the grid scrolls up and down to show it";
  return "";
}"""


def test_a_last_row_card_s_bookmark_popover_isn_t_cut_by_the_grid(steered_chat, page):  # noqa: F811
    """After Try strengths with one seed every card is on the grid's last row, so its
    bookmark's popover hangs below the grid: the grid mustn't cut it off."""
    redirect, _ = steered_chat
    compare_open(page, redirect)
    page.click("#compare .cmp-row:not(.cmp-heads) .card [data-action=marks] >> nth=-1")
    page.wait_for_selector("#compare .card .pop:not([hidden])")
    assert page.evaluate(CUT) == ""
