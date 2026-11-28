"""Settings' Labels section (v0.4.8 P2; decision 11), in a browser: a set's button gives the
popover its labels, "Back to no set" takes them away, pressing the set in force again takes
an edit to the file, and at a phone's width the row's buttons wrap inside the panel. The
markup is tested offline in test_web_labels_row.py. Every set and label here is made up.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    browser_type_launch_args,
    chat_on,
    clarity,
    say,
    settled,
)
from tests.test_label_set import labels

pytestmark = pytest.mark.browser

ROW = "#panel [data-setting=label_set]"
OPEN = ".pop:not([hidden])"
SETS = '[weather]\nsunny = "No cloud in the made-up sky."\n\n[rating]\ngood = ""\n'
LONG = "a-made-up-set-name-longer-than-a-phone-is-wide-with-no-spaces-at"  # 64, the most


def open_settings(page) -> None:
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) [data-setting=label_set]")


def popover_labels(page) -> list[str]:
    """The toggles the last reply's popover offers, Settings closed first if it's open, then
    the popover closed again."""
    if page.is_visible("#panel"):
        page.click("#panel [data-action=panel-close]")
        page.wait_for_selector("#panel", state="hidden")
    page.click(".reply.last .bm")
    page.wait_for_selector(OPEN)
    found = page.eval_on_selector_all(f"{OPEN} .ltog", "ts => ts.map(t => t.dataset.label)")
    page.keyboard.press("Escape")
    page.wait_for_selector(".reply.last .pop", state="hidden")
    return found


def a_reply(page, redirect, root, sets: str = SETS) -> None:
    labels(root, sets)
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)


def test_a_set_s_button_and_back_to_no_set_change_the_popover(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    a_reply(page, redirect, fetched_root)
    assert popover_labels(page) == []
    open_settings(page)
    page.click(f"{ROW} [data-set='label_set weather']")
    page.wait_for_selector(f"{ROW} [data-set='label_set weather'][aria-pressed=true]")
    assert page.text_content(f"{ROW} .tag") == "chat"
    assert page.is_visible("#panel dl.kv dt:has-text('sunny')")
    assert popover_labels(page) == ["sunny"]
    open_settings(page)
    page.click(f"{ROW} .btn:not(.choice):has-text('Back to no set')")
    page.wait_for_selector(f"{ROW} .tag:has-text('default')")
    assert page.locator(f"{ROW} .choice[aria-pressed=true]").count() == 0
    assert popover_labels(page) == []


def test_pressing_the_set_in_force_again_takes_the_file_s_edit(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    a_reply(page, redirect, fetched_root)
    open_settings(page)
    page.click(f"{ROW} [data-set='label_set weather']")
    page.wait_for_selector(f"{ROW} [data-set='label_set weather'][aria-pressed=true]")
    labels(fetched_root, SETS.replace("[rating]", 'windy = "Air moving fast."\n\n[rating]'))
    assert popover_labels(page) == ["sunny"]  # the chat keeps the set as it was chosen
    open_settings(page)
    page.click(f"{ROW} [data-set='label_set weather']")
    page.wait_for_selector("#panel dl.kv dt:has-text('windy')")
    assert popover_labels(page) == ["sunny", "windy"]


def test_at_a_phone_s_width_the_row_s_buttons_wrap_inside_the_panel(clarity, page, fetched_root):  # noqa: F811
    """The design advisor's should 11: a long set name, or many sets, stays in the panel."""
    _, redirect, _ = clarity
    page.set_viewport_size({"width": 390, "height": 800})
    a_reply(page, redirect, fetched_root, SETS + f'\n[{LONG}]\nok = ""\n')
    open_settings(page)
    panel = page.locator("#panel").bounding_box()
    assert panel
    for button in page.locator(f"{ROW} .choice").all():
        box = button.bounding_box()
        assert (
            box
            and panel["x"] <= box["x"]
            and box["x"] + box["width"] <= panel["x"] + panel["width"]
        )
    tops = {
        round(b["y"]) for b in (x.bounding_box() for x in page.locator(f"{ROW} .choice").all()) if b
    }
    assert len(tops) > 1  # the row wrapped
