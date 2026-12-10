"""Details' "What the model wrote" in a real browser:
- its two switches, Text / Whitespace / Token IDs and Labelled / One plain block, by mouse and by
  keyboard, apart and together, at the driver's width and at 390 px;
- the prompt's own switch, which moves only the prompt;
- each switch staying as you left it when Details redraws.

Run with `uv run pytest -m browser`. The fake backend writes a made-up reply in gpt-oss's shape on a
made-up tokenizer that holds its markers (tests/conftest.py).
"""

from __future__ import annotations

import sys

import pytest

from tests.test_browser import say, settled
from tests.test_browser_reasoning import start, thinking  # noqa: F401 (a fixture)

pytestmark = pytest.mark.browser

# Two lines of reasoning, the first long enough to wrap at 390 px.
REASONING = "Made-up reasoning " * 8 + "on the first line,\nand a second line."
REPLY = (
    f"<|channel|>analysis<|message|>{REASONING}<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Made-up answer."
)
WROTE = "#panel details[data-key=wrote]"
PROMPT = "#panel details[data-key=prompt]"


def opened(page, thinking) -> dict:  # noqa: F811
    """Details of a reply in gpt-oss's shape; its call."""
    _, redirect, backend = thinking
    start(page, redirect)
    backend.replies = [REPLY]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    assert page.is_visible(WROTE), "Details has no What the model wrote"
    return page.evaluate("clarity.command('prompt')")["result"]["call"]


def pressed(page, section: str, label: str) -> str | None:
    return page.get_attribute(f"{section} .seg button:text-is('{label}')", "aria-pressed")


def shown(page, section: str) -> str:
    """The pane a section shows."""
    return page.eval_on_selector(
        section,
        "(d) => [...d.querySelectorAll('pre[data-pane]')].find(p => !p.hidden).dataset.pane",
    )


def labels(page, pane: str) -> list[str]:
    """What CSS draws before each part of the reply in `pane`: its label, or none."""
    return page.eval_on_selector_all(
        f"{WROTE} pre[data-pane={pane}] [data-k]",
        "(spans) => spans.map(s => getComputedStyle(s, '::before').content)",
    )


def highlights(page, pane: str) -> set[str]:
    return set(
        page.eval_on_selector_all(
            f"{WROTE} pre[data-pane={pane}] mark",
            "(marks) => marks.map(m => getComputedStyle(m).backgroundColor)",
        )
    )


NONE = "rgba(0, 0, 0, 0)"  # no background


def drawn_plain(page, pane: str) -> None:
    assert labels(page, pane) and set(labels(page, pane)) == {"none"}, labels(page, pane)
    assert highlights(page, pane) == {NONE}, highlights(page, pane)
    assert page.is_hidden(f"{WROTE} .key")


def drawn_labelled(page, pane: str) -> None:
    assert '"reasoning"' in labels(page, pane) and '"answer"' in labels(page, pane)
    assert NONE not in highlights(page, pane), highlights(page, pane)
    assert page.is_visible(f"{WROTE} .key")


@pytest.mark.parametrize("width", [1280, 390])
def test_the_reply_s_two_switches_by_mouse(thinking, page, width):  # noqa: F811
    page.set_viewport_size({"width": width, "height": 800})
    call = opened(page, thinking)
    written = "".join(span["text"] for span in call["output_spans"])
    assert shown(page, WROTE) == "text" and pressed(page, WROTE, "Text") == "true"
    assert pressed(page, WROTE, "Labelled") == "true"
    drawn_labelled(page, "text")
    box = page.eval_on_selector(
        f"{WROTE} pre[data-pane=text]", "(e) => [e.scrollWidth, e.clientWidth]"
    )
    assert box[0] <= box[1], box  # the long line wraps in the panel

    page.click(f"{WROTE} button:text-is('One plain block')")
    assert pressed(page, WROTE, "One plain block") == "true"
    assert pressed(page, WROTE, "Labelled") == "false"
    drawn_plain(page, "text")
    # One plain block: the reply's own characters, with no label between them.
    assert page.inner_text(f"{WROTE} pre[data-pane=text]") == written

    page.click(f"{WROTE} button:text-is('Whitespace')")  # both switches together
    assert shown(page, WROTE) == "whitespace" and pressed(page, WROTE, "Whitespace") == "true"
    assert pressed(page, WROTE, "Text") == "false"
    drawn_plain(page, "whitespace")
    marked = page.inner_text(f"{WROTE} pre[data-pane=whitespace]")
    # A line end shows its mark; a line the panel wraps shows none.
    assert marked == written.replace("\n", "↵\n"), marked

    page.click(f"{WROTE} button:text-is('Labelled')")
    assert pressed(page, WROTE, "Labelled") == "true"
    drawn_labelled(page, "whitespace")

    page.click(f"{WROTE} button:text-is('Token IDs')")
    assert shown(page, WROTE) == "ids" and pressed(page, WROTE, "Token IDs") == "true"
    ids = page.inner_text(f"{WROTE} pre[data-pane=ids]")
    assert ids == " ".join(map(str, call["output_ids"]))
    assert page.is_hidden(f"{WROTE} .key")  # nothing is highlighted in the IDs
    # The reply's switch left the prompt as it was.
    assert shown(page, PROMPT) == "text" and pressed(page, PROMPT, "Text") == "true"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_the_prompt_s_switch_moves_only_the_prompt(thinking, page):  # noqa: F811
    opened(page, thinking)
    page.click(f"{PROMPT} button:text-is('Whitespace')")
    assert shown(page, PROMPT) == "whitespace" and pressed(page, PROMPT, "Whitespace") == "true"
    assert shown(page, WROTE) == "text" and pressed(page, WROTE, "Text") == "true"
    assert pressed(page, WROTE, "Whitespace") == "false"


def test_the_reply_s_two_switches_by_keyboard(thinking, page, browser_name):  # noqa: F811
    # WebKit on macOS, as Safari, skips buttons on Tab unless "Press Tab to highlight each
    # item" is on; Option+Tab reaches them.
    tab = "Alt+Tab" if browser_name == "webkit" and sys.platform == "darwin" else "Tab"
    opened(page, thinking)
    page.focus(f"{WROTE} button:text-is('Token IDs')")
    page.keyboard.press(tab)  # the second switch comes next
    assert page.evaluate("document.activeElement.textContent") == "Labelled"
    page.keyboard.press(tab)
    assert page.evaluate("document.activeElement.textContent") == "One plain block"
    page.keyboard.press("Enter")
    assert pressed(page, WROTE, "One plain block") == "true"
    drawn_plain(page, "text")
    page.focus(f"{WROTE} button:text-is('Whitespace')")
    page.keyboard.press("Space")
    assert shown(page, WROTE) == "whitespace" and pressed(page, WROTE, "Whitespace") == "true"
    drawn_plain(page, "whitespace")
    page.focus(f"{WROTE} button:text-is('Labelled')")
    page.keyboard.press("Space")
    assert pressed(page, WROTE, "Labelled") == "true"
    drawn_labelled(page, "whitespace")


def test_one_plain_block_clears_the_token_ids_labels(thinking, page):  # noqa: F811
    """The reply's Token IDs are drawn part by part, labelled and highlighted like its text;
    One plain block takes the labels and highlights away there too, and the IDs read as the
    model wrote them."""
    call = opened(page, thinking)
    page.click(f"{WROTE} button:text-is('Token IDs')")
    assert shown(page, WROTE) == "ids"
    assert '"reasoning"' in labels(page, "ids") and '"answer"' in labels(page, "ids")
    assert NONE not in highlights(page, "ids"), highlights(page, "ids")
    page.click(f"{WROTE} button:text-is('One plain block')")
    assert pressed(page, WROTE, "One plain block") == "true"
    drawn_plain(page, "ids")
    ids = page.inner_text(f"{WROTE} pre[data-pane=ids]")
    assert ids == " ".join(map(str, call["output_ids"]))


def test_the_switches_stay_as_you_left_them_when_details_redraws(thinking, page):  # noqa: F811
    """A Regenerate redraws the open Details of the earlier reply. The reply stays on Token
    IDs as one plain block, and the prompt stays on Whitespace."""
    _, _, backend = thinking
    opened(page, thinking)
    page.click(f"{WROTE} button:text-is('Token IDs')")
    page.click(f"{WROTE} button:text-is('One plain block')")
    page.click(f"{PROMPT} button:text-is('Whitespace')")
    backend.replies = [REPLY]
    page.click(".reply.last [data-action=regen]")
    page.wait_for_selector("#branches-button:not([hidden])")
    settled(page)
    assert page.text_content("#panel-title").startswith("Details · reply 1 of 2")  # redrawn
    assert shown(page, WROTE) == "ids" and pressed(page, WROTE, "Token IDs") == "true"
    assert pressed(page, WROTE, "One plain block") == "true"
    drawn_plain(page, "ids")
    assert shown(page, PROMPT) == "whitespace" and pressed(page, PROMPT, "Whitespace") == "true"
