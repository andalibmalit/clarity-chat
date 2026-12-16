"""Save V to the profile in a real browser, on llama.cpp. After Try strengths and Use 2.0, Compare's
2.0 column offers Save.
- It asks first, with the file's path, the line before and after, and what the save changes.
- Cancel, Escape and a Use in another column close it and write nothing.
- Save writes that one line and says where and what at Compare's top.
- A refusal shows there too, and nothing is written.

The real llama.cpp backend on the fake llama-server, as tests/test_browser_strengths.py runs
it, on local/profiles/mine.toml: a copy of the profile `steered`, at ×4.0. The words drawn
from data are tests/test_web_keep.py's; the write is tests/test_keep.py's. Made-up text
only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest

from tests.test_browser import chat_on, focused, open_replies, settled, tab_key, until
from tests.test_browser_steering import ROW, open_settings, reply, steered_chat  # noqa: F401 (a fixture)
from tests.test_browser_strengths import chat_at, try_strengths

pytestmark = pytest.mark.browser

SAVE = "#compare .colh [data-action=save-strength]"
CONFIRM = "#keep-confirm"


def mine(root: Path) -> Path:
    """local/profiles/mine.toml, a copy of `steered`."""
    path = root / "local" / "profiles" / "mine.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(root / "profiles" / "steered.toml", path)
    return path


def line_number(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").split("\n")
    return next(i for i, line in enumerate(lines, 1) if line.startswith("steering_scale"))


def compare_after_use(page, redirect, where: str = "colh", value: str = "2.0") -> None:
    """A chat on mine, Try strengths, then Use `value` from Compare."""
    chat_on(page, redirect, "mine")
    reply(page)
    try_strengths(page)
    page.wait_for_selector("#compare:not([hidden])", timeout=20_000)
    settled(page)
    page.click(f"#compare .{where} [data-action=use-strength]:has-text('Use {value}')")
    page.wait_for_selector(chat_at(value, where))
    settled(page)


def asks(page, save: str = SAVE) -> None:
    """Press Save and wait for its confirm."""
    page.click(save)
    until(page, lambda: page.is_visible(CONFIRM), what="Save's confirm opens")


def test_save_asks_first_and_cancel_writes_nothing(steered_chat, root, page):  # noqa: F811
    redirect, _ = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    assert page.text_content(SAVE) == "Save 2.0 to the profile…"
    asks(page)
    assert page.text_content(f"{CONFIRM} .kt") == "Save strength 2.0 to the profile?"
    # The file's line before and after, with the words between, as the terminal draft has them.
    assert page.locator(f"{CONFIRM} > :not(.kb)").all_inner_texts() == [
        "Save strength 2.0 to the profile?",
        f"local/profiles/mine.toml, line {line_number(path)} changes from",
        "steering_scale = 4.0",
        "to",
        "steering_scale = 2.0",
        "Nothing else in the file changes. New chats on mine start at 2.0. This chat and "
        "other logged chats keep the profile they started with.",
    ]
    assert focused(page) == "keep-cancel"  # the choice that changes nothing
    page.click("#keep-cancel")
    assert page.is_hidden(CONFIRM)
    assert path.read_bytes() == before
    assert page.evaluate("document.activeElement.dataset.action") == "save-strength"


def test_save_writes_the_line_and_says_where_at_compare_s_top(steered_chat, root, page):  # noqa: F811
    redirect, _ = steered_chat
    path = mine(root)
    before = path.read_text(encoding="utf-8")
    compare_after_use(page, redirect)
    asks(page)
    page.click("#keep-save")
    until(page, lambda: page.locator("#compare .status").count(), what="the saved line")
    settled(page)
    assert page.text_content("#compare .status") == (
        "Saved to local/profiles/mine.toml: steering_scale = 2.0."
    )
    assert path.read_text(encoding="utf-8") == before.replace(
        "steering_scale = 4.0", "steering_scale = 2.0"
    )
    assert page.locator("#compare [data-action=save-strength]").count() == 0  # it says 2.0 now
    assert page.is_visible(chat_at("2.0"))


def test_a_refusal_shows_at_compare_s_top_and_writes_nothing(steered_chat, root, page):  # noqa: F811
    redirect, _ = steered_chat
    path = mine(root)
    compare_after_use(page, redirect)
    with path.open("a", encoding="utf-8") as file:
        file.write("# changed by hand\n")
    before = path.read_bytes()
    page.click(SAVE)
    until(page, lambda: page.locator("#compare .problem").count(), what="the refusal")
    assert page.text_content("#compare .problem") == (
        "! local/profiles/mine.toml has changed since this chat started, so Clarity wrote "
        "nothing. Start a new chat on it, and keep the strength there."
    )
    assert page.is_hidden(CONFIRM)
    assert path.read_bytes() == before


def test_escape_in_the_confirm_closes_it_and_compare_stays(steered_chat, root, page):  # noqa: F811
    redirect, _ = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    asks(page)
    page.keyboard.press("Escape")
    assert page.is_hidden(CONFIRM)
    assert page.is_visible("#compare")
    assert path.read_bytes() == before


def test_at_390_px_save_is_in_the_card_and_asks_first(steered_chat, root, page):  # noqa: F811
    redirect, _ = steered_chat
    path = mine(root)
    page.set_viewport_size({"width": 390, "height": 800})
    compare_after_use(page, redirect, where="cellh")
    save = "#compare .cellh [data-action=save-strength]"
    assert page.is_visible(save)
    asks(page, save)
    assert page.is_visible("#keep-save") and page.is_visible("#keep-cancel")
    page.click("#keep-save")
    page.wait_for_selector(
        "#compare .status:has-text('Saved to local/profiles/mine.toml: steering_scale = 2.0.')"
    )
    assert "steering_scale = 2.0" in path.read_text(encoding="utf-8")


def at_390_px_scrolled_to_save(steered_chat, root, page) -> str:  # noqa: F811
    """At 390 by 440 px, the cards stacked, Compare scrolled down until the first row's Save
    is at its top. Gives Save's selector."""
    redirect, _ = steered_chat
    mine(root)
    page.set_viewport_size({"width": 390, "height": 440})
    compare_after_use(page, redirect, where="cellh")
    save = "#compare .cellh [data-action=save-strength]"
    page.locator(save).evaluate("(element) => element.scrollIntoView({ block: 'start' })")
    frame(page)
    assert not page.locator("#compare-back").evaluate(WHOLE), (
        "Compare isn't scrolled past its top: this test tests nothing"
    )
    return save


def test_at_390_px_save_far_down_shows_its_confirm_whole(steered_chat, root, page):  # noqa: F811
    """At 390 px, Save pressed far down Compare: its confirm, at Compare's top, shows whole,
    its question included, not only its two buttons. The window is short enough that Chrome's
    own focus scroll, which centres Cancel, would leave the question above the view."""
    save = at_390_px_scrolled_to_save(steered_chat, root, page)
    press(page, save)
    until(page, lambda: page.is_visible(CONFIRM), what="Save's confirm opens")
    frame(page)
    assert page.evaluate(
        """() => {
          const compare = document.querySelector('#compare');
          const top = compare.getBoundingClientRect().top - compare.scrollTop;
          const at = (id) => document.querySelector(id).getBoundingClientRect().top - top;
          const cancel = document.querySelector('#keep-cancel').getBoundingClientRect();
          const centred = at('#keep-cancel') + cancel.height / 2 - compare.clientHeight / 2;
          return centred > at('#keep-confirm');
        }"""
    ), "centring Cancel would show the confirm whole: this tests nothing"
    assert page.locator(CONFIRM).evaluate(WHOLE), "Save's confirm opens cut off"


def test_at_390_px_a_refusal_far_down_shows_whole(steered_chat, root, page):  # noqa: F811
    """At 390 px, Save pressed far down Compare and refused: the refusal at Compare's top
    shows whole."""
    save = at_390_px_scrolled_to_save(steered_chat, root, page)
    with (root / "local" / "profiles" / "mine.toml").open("a", encoding="utf-8") as file:
        file.write("# changed by hand\n")
    press(page, save)
    until(page, lambda: page.locator("#compare .problem").count(), what="the refusal")
    frame(page)
    assert page.locator("#compare .problem").evaluate(WHOLE), "the refusal shows cut off"


def test_save_waits_while_use_starts_the_model(steered_chat, root, page):  # noqa: F811
    """On llama.cpp, Use 6.0 starts the model again first; Save, for 2.0, waits with the
    other buttons until the redraw, so its confirm can't open for a strength being left."""
    redirect, seen = steered_chat
    mine(root)
    compare_after_use(page, redirect)
    gate = threading.Event()
    seen["during_start"] = lambda: gate.wait(30)  # the start at 6.0 waits
    try:
        page.click("#compare .colh [data-action=use-strength]:has-text('Use 6.0')")
        until(
            page,
            lambda: page.text_content("#cmp-seeds .sl") == "Starting the model at strength 6.0…",
            what="the start in the seed line",
        )
        assert page.get_attribute(SAVE, "aria-disabled") == "true", "Save stayed live"
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector(chat_at("6.0"))
    settled(page)


def test_use_in_another_column_closes_the_confirm(steered_chat, root, page):  # noqa: F811
    """The confirm shows 2.0; Use 6.0 moves the chat while the model starts again, so the
    confirm's Save would write 6.0. Any Compare command closes it, and nothing is written."""
    redirect, seen = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    asks(page)
    gate = threading.Event()
    seen["during_start"] = lambda: gate.wait(30)  # the start at 6.0 waits
    try:
        page.click("#compare .colh [data-action=use-strength]:has-text('Use 6.0')")
        until(
            page,
            lambda: page.text_content("#cmp-seeds .sl") == "Starting the model at strength 6.0…",
            what="the start in the seed line",
        )
        assert page.is_hidden(CONFIRM), "the confirm stayed open while Use ran"
    finally:
        seen["during_start"] = None
        gate.set()
    page.wait_for_selector(chat_at("6.0"))
    settled(page)
    assert page.is_hidden(CONFIRM)
    assert path.read_bytes() == before


def test_a_strength_set_in_settings_closes_the_confirm(steered_chat, root, page):  # noqa: F811
    """Settings, open beside Compare, sets 6.0 while the confirm shows 2.0: its Save would
    write 6.0, so the confirm closes, and nothing is written. Compare is drawn again: its
    6.0 column says the chat is there now."""
    redirect, seen = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    page.click("#compare-back")
    settled(page)
    open_settings(page)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden]) .cmp-grid")
    assert page.is_visible(ROW), "Settings closed when Compare opened"
    asks(page)
    gate = threading.Event()
    seen["during_start"] = lambda: gate.wait(30)  # the start at 6.0 waits
    try:
        page.fill(f"{ROW} #set-steering_scale", "6.0")
        page.press(f"{ROW} #set-steering_scale", "Enter")
        until(page, lambda: page.is_hidden(CONFIRM), what="the confirm closes")
    finally:
        seen["during_start"] = None
        gate.set()
    until(
        page,
        lambda: page.locator(chat_at("6.0")).count() == 1,
        timeout=20,
        what="Compare's 6.0 column says the chat is there from the next reply",
    )
    settled(page)
    assert page.is_hidden(CONFIRM)
    assert path.read_bytes() == before


def test_reset_all_in_settings_closes_the_confirm(steered_chat, root, page):  # noqa: F811
    """Settings, open beside Compare, resets every setting while the confirm shows 2.0: the
    chat is back at the profile's 4.0, so the confirm closes, and nothing is written. Compare
    is drawn again: its 4.0 column says the chat is there."""
    redirect, _ = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    page.click("#compare-back")
    settled(page)
    open_settings(page)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden]) .cmp-grid")
    asks(page)
    page.click("#panel [data-action=reset-all]")
    page.wait_for_selector("#panel [data-action=reset-all]", state="detached", timeout=20_000)
    settled(page)
    assert page.is_hidden(CONFIRM), "the confirm stayed open after Reset all"
    assert path.read_bytes() == before
    here = page.locator("#compare .colh .inchat").all_inner_texts()
    assert here == ["In this chat"], f"after Reset all, Compare's heads say {here}"
    assert page.locator("#compare .colh:has-text('Strength 4.0') .inchat").count() == 1


# Whether an element shows whole in Compare's visible box, sideways and down.
WHOLE = """(element) => {
  const compare = document.querySelector('#compare');
  const view = compare.getBoundingClientRect();
  const box = element.getBoundingClientRect();
  return box.left >= view.left - 0.5 && box.right <= view.left + compare.clientWidth + 0.5
    && box.top >= view.top - 0.5 && box.bottom <= view.top + compare.clientHeight + 0.5;
}"""


def beside_settings(steered_chat, root, page, width: int = 1280) -> None:  # noqa: F811
    """At `width` px, a chat on mine at 6.0 (Try strengths, then Use 6.0), with Settings open
    and Compare beside it: four columns, the last partly out of view, Save 6.0 in its head."""
    redirect, _ = steered_chat
    mine(root)
    page.set_viewport_size({"width": width, "height": 900})
    compare_after_use(page, redirect, value="6.0")
    page.click("#compare-back")
    settled(page)
    open_settings(page)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden]) .cmp-grid")
    assert page.is_visible("#panel"), "Settings closed when Compare opened"


def press(page, selector: str) -> None:
    """Press the control's centre with the pointer. `page.mouse` scrolls nothing first, as a
    hand wouldn't; Playwright's `click` would."""
    box = page.locator(selector).bounding_box()
    assert box
    page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)


def frame(page) -> None:
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => done()))")


def tab_to_save(page) -> None:
    """Compare at its start, then Tab from Add a seed until the focus is on Save."""
    page.evaluate("document.querySelector('#compare').scrollLeft = 0")
    page.focus("#compare [data-action=add-seed]")
    for _ in range(12):
        page.keyboard.press(tab_key(page))
        if page.evaluate("document.activeElement.dataset.action") == "save-strength":
            break
    else:
        raise AssertionError("Tab from Add a seed didn't reach Save")
    frame(page)


def test_beside_settings_compare_scrolls_its_columns_and_shows_save_whole(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """At 1280 px with Settings open beside it, Compare ends at the panel's left edge and
    scrolls sideways far enough to show its last column whole. Save is in that column,
    partly out of view: Tab to it shows it whole, and so does Cancel, which puts the focus
    back on it."""
    beside_settings(steered_chat, root, page)
    compare, panel = page.locator("#compare").bounding_box(), page.locator("#panel").bounding_box()
    assert compare and panel
    assert compare["x"] + compare["width"] <= panel["x"] + 0.5, (
        f"Compare ends at {compare['x'] + compare['width']:.0f} px, under the panel at "
        f"{panel['x']:.0f} px"
    )
    end = page.evaluate(
        """() => {
          const compare = document.querySelector('#compare');
          compare.scrollLeft = compare.scrollWidth;
          const rows = [...compare.querySelectorAll('.cmp-row')];
          return {
            scrolled: compare.scrollLeft,
            shown: compare.getBoundingClientRect().left + compare.clientWidth,
            last: Math.max(...rows.map((r) => r.lastElementChild.getBoundingClientRect().right)),
          };
        }"""
    )
    assert end["scrolled"] > 0, "beside Settings the four columns fit: this test tests nothing"
    assert end["last"] <= end["shown"] + 0.5, (
        f"scrolled to its end, Compare cuts the last column: {end}"
    )
    page.evaluate("document.querySelector('#compare').scrollLeft = 0")
    assert not page.locator(SAVE).evaluate(WHOLE), "at Compare's start, Save already shows whole"
    tab_to_save(page)
    assert page.locator(SAVE).evaluate(WHOLE), "Tab to Save leaves it cut off"
    page.keyboard.press("Enter")
    until(page, lambda: page.is_visible(CONFIRM), what="Save's confirm opens")
    page.click("#keep-cancel")
    assert page.evaluate("document.activeElement.dataset.action") == "save-strength"
    frame(page)
    assert page.locator(SAVE).evaluate(WHOLE), "the focus is back on Save, but Save is cut off"


def to_compare_s_end(page) -> None:
    page.evaluate("(c => { c.scrollLeft = c.scrollWidth; })(document.querySelector('#compare'))")
    assert not page.locator("#compare-back").evaluate(WHOLE), (
        "at its end, Compare still shows its start whole: this test tests nothing"
    )


def test_beside_settings_at_1200_px_save_s_confirm_shows_whole(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """At 1200 px, Compare scrolled to its end to reach Save: the confirm Save opens sits at
    Compare's start, and Compare goes back there to show it whole, its title's first words
    included."""
    beside_settings(steered_chat, root, page, width=1200)
    to_compare_s_end(page)
    press(page, SAVE)
    until(page, lambda: page.is_visible(CONFIRM), what="Save's confirm opens")
    frame(page)
    assert page.locator(CONFIRM).evaluate(WHOLE), "Save's confirm opens cut off"


def test_beside_settings_at_1200_px_a_refusal_shows_whole(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """At 1200 px, Compare scrolled to its end, Save refused: the refusal at Compare's top
    shows whole."""
    beside_settings(steered_chat, root, page, width=1200)
    with (root / "local" / "profiles" / "mine.toml").open("a", encoding="utf-8") as file:
        file.write("# changed by hand\n")
    to_compare_s_end(page)
    press(page, SAVE)
    until(page, lambda: page.locator("#compare .problem").count(), what="the refusal")
    frame(page)
    assert page.locator("#compare .problem").evaluate(WHOLE), "the refusal shows cut off"


def test_beside_settings_a_press_on_a_partly_shown_save_keeps_its_click(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """At Compare's start, Save is partly out of view. A press just inside its shown part's
    edge opens the confirm: the focus scrolls Save into view by its hidden part only, so the
    pointer stays on it. Cancel pressed with the pointer puts the focus back on Save, which
    then shows whole."""
    beside_settings(steered_chat, root, page)
    page.evaluate("document.querySelector('#compare').scrollLeft = 0")
    assert not page.locator(SAVE).evaluate(WHOLE), "Save already shows whole: this tests nothing"
    shown = page.locator(SAVE).evaluate(
        """(element) => {
          const compare = document.querySelector('#compare');
          const right = compare.getBoundingClientRect().left + compare.clientWidth;
          const box = element.getBoundingClientRect();
          return { x: Math.min(box.right, right) - 3, y: box.top + box.height / 2 };
        }"""
    )
    page.mouse.click(shown["x"], shown["y"])
    until(page, lambda: page.is_visible(CONFIRM), what="Save's confirm opens")
    press(page, "#keep-cancel")
    until(page, lambda: page.is_hidden(CONFIRM), what="Cancel closes the confirm")
    assert page.evaluate("document.activeElement.dataset.action") == "save-strength"
    frame(page)
    assert page.locator(SAVE).evaluate(WHOLE), "after a pressed Cancel, Save is cut off"


def test_beside_settings_a_redraw_keeps_the_focused_save_whole(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """Scrolled to show Save, Compare is drawn again when a setting changes in Settings,
    where the focus goes: Save still shows whole."""
    beside_settings(steered_chat, root, page)
    tab_to_save(page)
    assert page.locator(SAVE).evaluate(WHOLE), "Tab to Save leaves it cut off"
    page.evaluate("document.querySelector('#compare .cmp-grid').dataset.old = 'yes'")
    page.fill("#set-temperature", "0.7")
    page.press("#set-temperature", "Enter")
    until(
        page,
        lambda: page.locator("#compare .cmp-grid[data-old]").count() == 0,
        what="Compare is drawn again",
    )
    settled(page)
    frame(page)
    assert page.locator(SAVE).evaluate(WHOLE), "after the redraw, Save is cut off"


def test_beside_settings_a_partly_shown_card_s_popover_shows_whole(
    steered_chat,  # noqa: F811
    root,
    page,
):
    """The last column's card is partly out of view; its bookmark opens its popover, and
    Compare scrolls to show the popover whole."""
    beside_settings(steered_chat, root, page)
    page.evaluate("document.querySelector('#compare').scrollLeft = 0")
    card = page.locator("#compare .cmp-row:not(.cmp-heads)").first.locator(".card").last
    assert not card.evaluate(WHOLE), "the last card already shows whole: this tests nothing"
    card.locator(".bm").dispatch_event("click")  # as a press would, with no scroll first
    pop = card.locator(".pop")
    until(page, lambda: pop.is_visible(), what="the card's popover opens")
    frame(page)
    assert pop.evaluate(WHOLE), "the popover is cut off at Compare's edge"


def test_save_when_the_file_already_says_the_chat_s_strength_says_so(steered_chat, root, page):  # noqa: F811
    """The confirm shows 2.0, and the chat goes back to the profile's 4.0 by a command that
    doesn't close it, as another tab's would: Save writes nothing, and says why."""
    redirect, _ = steered_chat
    path = mine(root)
    before = path.read_bytes()
    compare_after_use(page, redirect)
    asks(page)
    answer = page.evaluate("clarity.command('set', 'steering_scale')")
    assert "result" in answer, answer
    page.click("#keep-save")
    until(page, lambda: page.locator("#compare .status").count(), what="Save's line")
    settled(page)
    assert page.text_content("#compare .status") == (
        "local/profiles/mine.toml already says steering_scale = 4.0."
    )
    assert path.read_bytes() == before
