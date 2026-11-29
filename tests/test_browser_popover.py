"""The popover with a label set (v0.4.8 P1; decision 10, states 21 to 26 and 28), in a browser:
a toggle marks and unmarks with focus kept on it, each definition is in view with nothing
hovered or focused, "Another label…" marks a one-off label, Tab past the popover closes it, and
a popover's copy of the view's rows is pressed by its own reply's marks, with its own ids. The
markup is tested offline in test_web_popover.py. Every label here is made up.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    browser_type_launch_args,
    chat_on,
    clarity,
    open_replies,
    say,
    settled,
)
from tests.test_label_set import labels

pytestmark = pytest.mark.browser

OPEN = ".pop:not([hidden])"
LONG = "Air moving fast enough to bend the made-up trees and lift the made-up leaves high."
SETS = f'[weather]\nsunny = "No cloud in the made-up sky."\ncloudy = ""\nwindy = "{LONG}"\n'
LAYOUT = """[...document.querySelectorAll('.pop:not([hidden]) *')].map((e) => {
  const r = e.getBoundingClientRect(), s = getComputedStyle(e);
  return [e.tagName, e.textContent, s.display, s.visibility, r.x, r.y, r.width, r.height];
})"""


def marks(page) -> list[str]:
    turn = page.evaluate("clarity.command('state')")["result"]["turns"][-1]
    return [m["label"] for m in turn["marks"]]


def focused(page) -> str:
    return page.evaluate(
        "document.activeElement.dataset.label || document.activeElement.dataset.action"
    )


def a_reply_with_the_set(page, redirect, root) -> None:
    labels(root, SETS)
    chat_on(page, redirect)
    page.evaluate("clarity.command('set', 'label_set weather')")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)


def test_a_toggle_marks_and_unmarks_and_keeps_the_focus(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    a_reply_with_the_set(page, redirect, fetched_root)
    page.click(".reply.last .bm")
    assert focused(page) == "sunny"  # the first label (should 5)
    page.click(f"{OPEN} .ltog[data-label=windy]")
    page.wait_for_selector(f"{OPEN} .ltog[data-label=windy][aria-pressed=true]")
    assert focused(page) == "windy" and marks(page) == ["windy"]  # M3
    assert page.is_visible(".reply.last .bm.marked") and page.is_visible(f"{OPEN} .lab")
    page.click(f"{OPEN} .ltog[data-label=windy]")
    page.wait_for_selector(f"{OPEN} .ltog[data-label=windy][aria-pressed=false]")
    assert marks(page) == [] and focused(page) == "windy"
    # One click at a time (should 10): the second marks nothing, or unmarks once it's drawn.
    page.dblclick(f"{OPEN} .ltog[data-label=sunny]")
    settled(page)
    assert marks(page) in (["sunny"], [])


@pytest.mark.parametrize("width", [None, 390])
def test_each_definition_is_in_view_and_hover_or_focus_changes_nothing(
    clarity,  # noqa: F811
    page,
    fetched_root,
    width,
):
    """States 22 and 28, at the driver's width and at a phone's."""
    _, redirect, _ = clarity
    if width:
        page.set_viewport_size({"width": width, "height": 800})
    a_reply_with_the_set(page, redirect, fetched_root)
    page.click(".reply.last .bm")
    page.focus(f"{OPEN} [data-action=pop-close]")
    page.mouse.move(1, 1)
    box, view = page.locator(OPEN).bounding_box(), page.viewport_size
    assert box and view and box["x"] >= 0 and box["x"] + box["width"] <= view["width"]
    for i, text in enumerate(["No cloud in the made-up sky.", LONG]):
        definition = page.locator(f"{OPEN} .ldef").nth(i)
        assert definition.is_visible() and definition.text_content() == text
        inside = definition.bounding_box()
        assert (
            inside
            and box["x"] <= inside["x"]
            and inside["x"] + inside["width"] <= box["x"] + box["width"]
        )
    assert (
        page.locator(f"{OPEN} .ldef").nth(1).evaluate("e => e.getClientRects().length") > 1
    )  # wraps
    before = page.evaluate(LAYOUT)
    page.hover(f"{OPEN} .ltog[data-label=windy]")
    assert page.evaluate(LAYOUT) == before
    page.focus(f"{OPEN} .ltog[data-label=windy]")
    assert page.evaluate(LAYOUT) == before


@pytest.mark.parametrize("where", ["thread", "card"])
def test_another_label_marks_a_one_off_and_its_chip_removes_it(
    clarity,  # noqa: F811
    page,
    fetched_root,
    where,
):
    """States 24 to 26: the box, Esc closing it first, an empty box sending nothing."""
    _, redirect, backend = clarity
    a_reply_with_the_set(page, redirect, fetched_root)
    if where == "card":
        backend.replies = [" Second one.", " Third one."]
        page.evaluate("clarity.command('regen', '2')")
        page.evaluate("clarity.refresh()")
        page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 3')")
        open_replies(page)
        page.click(".listpop [data-action=compare]")
        page.wait_for_selector("#compare .cmp-cards")
    bookmark = ".reply.last .bm" if where == "thread" else "#compare .card .bm >> nth=-1"
    page.click(bookmark)
    page.click(f"{OPEN} [data-action=other-open]")
    assert page.evaluate("document.activeElement.id").startswith(("other-", "cother-"))
    page.keyboard.press("Escape")
    assert page.is_visible(OPEN) and focused(page) == "other-open"  # could 5
    page.click(f"{OPEN} [data-action=other-open]")
    page.click(f"{OPEN} [data-other] button[type=submit]")  # empty: nothing is sent
    assert page.is_visible(f"{OPEN} [data-other]") and marks(page) == []
    page.fill(f"{OPEN} [data-other] input", "odd")
    page.keyboard.press("Enter")
    page.wait_for_selector(f"{OPEN} .lab:has-text('odd')")
    assert page.locator(f"{OPEN} .ltog[data-label=odd]").count() == 0
    assert focused(page) == "other-open"
    page.click(f"{OPEN} [aria-label='Remove the mark odd']")
    page.wait_for_selector(f"{OPEN} .ph:has-text('Not marked')")


def test_tab_past_the_popover_closes_it(clarity, page, fetched_root):  # noqa: F811
    """WCAG 2.2's 2.4.11 (should 6): an open popover can't hide what has focus."""
    _, redirect, _ = clarity
    a_reply_with_the_set(page, redirect, fetched_root)
    page.click(".reply.last .bm")
    page.focus(f"{OPEN} [data-action=note-edit]")
    page.keyboard.press("Tab")
    page.wait_for_selector(".reply.last .pop", state="hidden")


@pytest.mark.parametrize("where", ["thread", "card"])
def test_a_popover_s_rows_are_pressed_by_its_reply_s_marks_with_its_own_ids(
    clarity,  # noqa: F811
    page,
    fetched_root,
    where,
):
    """Whole-branch should 1: the view draws the set's rows once, and app.js's fillLabels copies
    them into the popover it opens. Only this reply's marks press a toggle; a mark outside the
    set presses none; each definition's id is the popover's own."""
    _, redirect, backend = clarity
    a_reply_with_the_set(page, redirect, fetched_root)
    first = page.evaluate("clarity.command('state')")["result"]["turns"][-1]["call_id"]
    page.evaluate(f"clarity.command('mark', '{first} sunny')")
    page.evaluate(f"clarity.command('mark', '{first} odd')")
    page.evaluate("clarity.refresh()")  # a command sent this way doesn't redraw the page
    if where == "thread":
        backend.replies = [" Second one."]
        say(page, "Again")
        # The second reply's own toolbar: the first's was already there (CI run 46223130383).
        page.wait_for_selector(".reply.last:has-text('Second one.') .tb")
        settled(page)
        other = ".reply.last .bm"
    else:  # the first reply and two more, side by side
        backend.replies = [" Second one.", " Third one."]
        page.evaluate("clarity.command('regen', '2')")
        page.evaluate("clarity.refresh()")
        page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 3')")
        open_replies(page)
        page.click(".listpop [data-action=compare]")
        page.wait_for_selector("#compare .cmp-cards")
        other = "#compare .card .bm >> nth=-1"
    page.click(other)  # another reply's popover first: nothing pressed
    assert page.eval_on_selector(OPEN, "p => p.closest('[data-call]').dataset.call") != first
    assert page.locator(f"{OPEN} .ltog").count() == 3
    assert page.locator(f"{OPEN} .ltog[aria-pressed=true]").count() == 0
    page.click(f"{OPEN} [data-action=pop-close]")
    prefix = "" if where == "thread" else "c"
    bookmark = f'[aria-controls="{prefix}pop-{first}"]'
    page.click(bookmark)
    page.wait_for_selector(f"#{prefix}pop-{first}:not([hidden])")
    pressed = page.eval_on_selector_all(
        f"{OPEN} .ltog", "ts => ts.map((t) => [t.dataset.label, t.getAttribute('aria-pressed')])"
    )
    assert pressed == [["sunny", "true"], ["cloudy", "false"], ["windy", "false"]]
    described = page.eval_on_selector_all(
        f"{OPEN} .ltog", "ts => ts.map((t) => t.getAttribute('aria-describedby'))"
    )
    ids = [f"{prefix}def-{first}-1", None, f"{prefix}def-{first}-3"]
    assert described == ids
    assert page.locator(f"#{ids[0]}").text_content() == "No cloud in the made-up sky."
    assert page.locator(f"#{ids[2]}").text_content() == LONG
    assert page.locator(f"{OPEN} .lab:has-text('odd')").count() == 1  # a chip, no toggle
