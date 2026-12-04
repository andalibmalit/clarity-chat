"""A reply's reasoning in a real browser: it streams into an open Reasoning disclosure, which
closes once when the answer starts; a reload joins it; the disclosure works by keyboard; Copy
gives the answer; and it fits at 390 px.

Run with `uv run pytest -m browser`. The fake backend writes made-up replies in gpt-oss's
shape on a made-up tokenizer that holds its markers (tests/conftest.py).
"""

from __future__ import annotations

import pytest

from clarity_chat import profiles
from clarity_chat.cli import visible_controls
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_browser import chat_on, say, served, settled, until

pytestmark = pytest.mark.browser

REASONING = "One two three four five six seven eight nine ten\x07."
ANSWER = "Alpha beta gamma delta epsilon zeta eta theta."
REPLY = (
    f"<|channel|>analysis<|message|>{REASONING}<|end|>"
    f"<|start|>assistant<|channel|>final<|message|>{ANSWER}"
)
# An answer with controls: shown as ⟨U+202E⟩, copied as written.
MARKED = "Alpha\x1b beta\u202e gamma delta epsilon zeta eta theta."
MARKED_REPLY = REPLY.replace(ANSWER, MARKED)
WIDE = "Unbroken" * 60  # one long word: it wraps, the page doesn't scroll sideways


@pytest.fixture
def thinking(fetched_root, harmony_tokenizer):
    """Clarity on the chat profile with gpt-oss's markers: (page opener args, backend)."""
    backend = FakeBackend([], tokenizer=harmony_tokenizer)
    backend.end = "<|return|>"
    session = Session(
        fetched_root, backend=backend, tokenizer_loader=lambda r, v: harmony_tokenizer
    )
    profiles.set_hint_folder(fetched_root)
    try:
        for origin, redirect in served(fetched_root, session):
            yield origin, redirect, backend
    finally:
        profiles.set_hint_folder(None)


def start(page, redirect) -> None:
    chat_on(page, redirect, "chat")
    page.evaluate("clarity.command('set', 'max_tokens 400')")


def is_open(page, selector: str) -> bool:
    return page.eval_on_selector(selector, "(d) => d.open")


def test_a_reply_streams_its_reasoning_then_its_answer(thinking, page):
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies, backend.piece_delay = [REPLY], 0.15
    say(page, "Hi")
    page.wait_for_selector("#writing-rsn:has-text('three')")
    assert is_open(page, "#writing-reasoning")
    assert page.text_content("#writing-reasoning summary") == "Reasoning…"
    assert page.text_content("#writing") == ""  # the answer hasn't started
    page.wait_for_selector("#writing:has-text('Alpha')")
    assert not is_open(page, "#writing-reasoning")  # it closes once, when the answer starts
    assert page.text_content("#writing-reasoning summary") == "Reasoning"
    assert page.text_content("#writing-rsn") == visible_controls(REASONING)
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    turn = page.evaluate("clarity.command('state')")["result"]["turns"][-1]
    label = f"Reasoning · {turn['reasoning_tokens']} tokens"
    assert page.text_content(".reply.last details.reasoning summary") == label
    assert not is_open(page, ".reply.last details.reasoning")
    # The thread shows what the stream showed: the same text, its controls as ⟨U+0007⟩.
    assert page.text_content(".reply.last .rsn") == visible_controls(REASONING)
    assert page.text_content(".reply.last .msg") == ANSWER


def test_the_disclosure_works_by_keyboard(thinking, page):
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies = [REPLY]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.focus(".reply.last details.reasoning summary")
    page.keyboard.press("Enter")
    until(page, lambda: is_open(page, ".reply.last details.reasoning"), what="Enter opens it")
    page.keyboard.press("Space")
    until(page, lambda: not is_open(page, ".reply.last details.reasoning"), what="Space closes")
    page.keyboard.press("Enter")
    # Opened, it stays open through a redraw (a mark changes the reply's markup).
    page.evaluate("async () => { await clarity.command('mark', 'good'); await clarity.refresh(); }")
    page.wait_for_selector(".reply.last [aria-label^='Marked: good']")
    assert is_open(page, ".reply.last details.reasoning")


def test_the_streamed_answer_shows_its_controls(thinking, page):
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies, backend.piece_delay = [MARKED_REPLY], 0.15
    say(page, "Hi")
    page.wait_for_selector("#writing:has-text('gamma')")
    assert page.text_content("#writing").startswith(visible_controls("Alpha\x1b beta\u202e gamma"))


def test_copy_gives_the_answer_as_written(thinking, page, context, browser_name):
    """The answer shows its controls as ⟨U+202E⟩; Copy gives them as the model wrote them."""
    _, redirect, backend = thinking
    if browser_name == "chromium":
        context.grant_permissions(["clipboard-read", "clipboard-write"])  # none elsewhere
    start(page, redirect)
    backend.replies = [MARKED_REPLY]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last [data-action=copy]")
    page.wait_for_selector(".reply.last .copied:has-text('Copied')")
    shown = page.text_content(".reply.last .msg")
    # WebKit refuses the test's clipboard read (test_browser.py): there it ends at the screen.
    copied = MARKED if browser_name == "webkit" else page.evaluate("navigator.clipboard.readText()")
    assert (shown, copied) == (visible_controls(MARKED), MARKED)


def test_a_reload_joins_the_reasoning_open_and_the_answer_closed(thinking, page):
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies, backend.piece_delay = [REPLY], 0.25
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing-rsn:has-text('two')", state="attached")
    page.reload()  # while it reasons: drawn open, the reasoning so far, then the rest
    page.wait_for_selector("#writing-rsn:has-text('five')", state="attached")
    assert is_open(page, "#writing-reasoning")
    assert page.text_content("#writing-reasoning summary") == "Reasoning…"
    page.wait_for_selector("#writing:has-text('Alpha')")
    page.reload()  # once the answer has started: drawn closed
    page.wait_for_selector("#writing:has-text('gamma')")
    assert not is_open(page, "#writing-reasoning")
    assert page.text_content("#writing-rsn") == visible_controls(REASONING)
    assert page.text_content("#writing-reasoning summary") == "Reasoning"
    page.wait_for_selector(".reply.last .tb", timeout=20_000)
    assert page.text_content(".reply.last .msg") == ANSWER


@pytest.mark.parametrize("width", [1280, 390])
def test_the_reasoning_fits_the_page(thinking, page, width):
    _, redirect, backend = thinking
    page.set_viewport_size({"width": width, "height": 800})
    start(page, redirect)
    backend.replies = [REPLY.replace(REASONING, WIDE)]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last details.reasoning summary")
    assert is_open(page, ".reply.last details.reasoning")
    box = page.eval_on_selector(".reply.last .rsn", "(e) => [e.scrollWidth, e.clientWidth]")
    assert box[0] <= box[1], box  # the long word wraps inside the disclosure
    sideways = "document.documentElement.scrollWidth <= window.innerWidth"
    assert page.evaluate(sideways)
