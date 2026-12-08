"""Compare's cards on a thinking model in a real browser: each card's Reasoning opens and
closes as the thread's does, stays open when you mark its reply, works by keyboard, and fits
at 390 px.

Run with `uv run pytest -m browser`. The fake backend writes made-up replies in gpt-oss's
shape on a made-up tokenizer that holds its markers (tests/conftest.py).
"""

from __future__ import annotations

import pytest

from tests.test_browser import open_replies, say, settled
from tests.test_browser_reasoning import is_open, start, thinking  # noqa: F401 (a fixture)

pytestmark = pytest.mark.browser

HARMONY = "<|channel|>analysis<|message|>{}<|end|><|start|>assistant<|channel|>final<|message|>{}"
# One long word, wider than a card at 390 px, in 240 of the made-up tokenizer's tokens: under
# max_tokens 400, so the reply reaches its answer.
WIDE = "Unbroken" * 30
FIRST, SECOND = HARMONY.format("One way.", "Yes."), HARMONY.format(WIDE, "No.")


def comparing(page, redirect, backend) -> list[str]:
    """Two replies with one seed at two temperatures, in Compare: the cards' selectors."""
    start(page, redirect)
    backend.replies = [FIRST, SECOND]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.evaluate("clarity.command('set', 'temperature 0.9')")
    page.evaluate("clarity.command('regen', 'same')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 2')")
    settled(page)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden]) .cmp-grid")
    replies = page.evaluate("clarity.command('compare')")["result"]["replies"]
    return [f'#compare .card[data-call="{r["call_id"]}"]' for r in replies]


@pytest.mark.parametrize("width", [1280, 390])
def test_a_card_s_reasoning_opens_and_stays_open_when_its_reply_is_marked(thinking, page, width):  # noqa: F811
    _, redirect, backend = thinking
    page.set_viewport_size({"width": width, "height": 800})
    first, second = comparing(page, redirect, backend)
    for card in (first, second):
        assert not is_open(page, f"{card} details.reasoning")  # closed by default
        assert page.text_content(f"{card} .msg") in ("Yes.", "No.")
    page.click(f"{second} details.reasoning summary")
    assert is_open(page, f"{second} details.reasoning")
    assert page.text_content(f"{second} .rsn") == WIDE
    box = page.eval_on_selector(f"{second} .rsn", "(e) => [e.scrollWidth, e.clientWidth]")
    assert box[0] <= box[1], box  # the long word wraps inside its card
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click(f"{second} [data-action=marks]")
    page.wait_for_selector(f"{second} .pop:not([hidden])")
    page.click(f"{second} .pop [data-action=mark]")
    page.wait_for_selector(f"{second} .pop:not([hidden]) :text('Marked:')")  # drawn again
    assert is_open(page, f"{second} details.reasoning")  # as you left it
    assert not is_open(page, f"{first} details.reasoning")


def test_a_card_s_reasoning_works_by_keyboard(thinking, page):  # noqa: F811
    _, redirect, backend = thinking
    # The columns go by temperature, lowest first: the reply at 0.9, made second, is shown
    # before the one at the default 1.0. A keyboard meets the first card shown.
    _, first = comparing(page, redirect, backend)
    shown = page.evaluate("document.querySelector('#compare .card').dataset.call")
    assert first == f'#compare .card[data-call="{shown}"]'
    page.focus("#compare-back")
    page.keyboard.press("Tab")  # the first card's Reasoning is the next stop
    assert page.evaluate(f"document.activeElement.matches('{first} summary')")
    page.keyboard.press("Enter")
    assert is_open(page, f"{first} details.reasoning")
    assert page.is_visible(f"{first} .rsn")
    page.keyboard.press("Enter")
    assert not is_open(page, f"{first} details.reasoning")
