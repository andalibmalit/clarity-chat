"""The picker's two screens in a real browser: moving between them, the keys, where focus
lands, the filter box, a narrow window, and a press on a model that isn't fetched.

The fixture's models, as /profiles lists them: `other` (a model of your own, not fetched,
with one profile, `far`), then the test model `tiny` (fetched: `chat`, `text` and `long`).
"""

from __future__ import annotations

import pytest

from tests.conftest import TEXT_PROFILE
from tests.test_browser import clarity, open_clarity  # noqa: F401  (the fixture)

pytestmark = pytest.mark.browser


def focused(page) -> str | None:
    """The focused element: its ID, else the profile it starts, else its model."""
    return page.evaluate(
        "(() => { const e = document.activeElement;"
        " return e.id || e.dataset.profile || e.dataset.model || null; })()"
    )


def shown_screen(page) -> str:
    return page.evaluate("document.querySelector('#picker-menu .pk-screen:not([hidden])').id")


def models(page) -> list[str]:
    """Screen 1's models, by key."""
    return page.eval_on_selector_all("[data-model]", "rows => rows.map(r => r.dataset.model)")


def tiny_screen(page) -> str:
    return page.get_attribute("[data-model=tiny]", "data-screen")


def shown_rows(page, screen: str) -> list[str]:
    """The profiles a screen shows, in order."""
    return page.eval_on_selector_all(
        f"#{screen} .pk-p:not([hidden])", "rows => rows.map(r => r.dataset.profile)"
    )


# tiny with two checkpoints: `other`'s profile `far` under Instruct, tiny's under Base.
TWO_CHECKPOINTS = (
    '[[models]]\nfamily = "tiny"\nname = "tiny"\ntest = true\n\n'
    '[[models.entries]]\nmodel = "other"\ncheckpoint = "Instruct"\n\n'
    '[[models.entries]]\nmodel = "tiny"\ncheckpoint = "Base"\n'
)


def test_the_picker_opens_on_the_models_and_moves_between_screens(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    assert page.text_content("#picker-menu .mhead") == "Choose a model to start"
    assert page.get_attribute("#picker-menu", "aria-label") == "Choose a model to start"
    assert shown_screen(page) == "pk-models" and focused(page) == "far"
    page.keyboard.press("ArrowDown")
    assert focused(page) == "tiny"
    page.keyboard.press("Enter")  # a model opens its profiles, focus on the first fetched
    screen = tiny_screen(page)
    assert shown_screen(page) == screen and focused(page) == "chat"
    assert page.get_attribute("#picker-menu", "aria-label") == "tiny"  # the model's name
    page.keyboard.press("ArrowLeft")  # back, to the model it came from
    assert shown_screen(page) == "pk-models" and focused(page) == "tiny"
    page.keyboard.press("ArrowRight")
    assert shown_screen(page) == screen
    page.click(f"#{screen} .pk-back")
    assert shown_screen(page) == "pk-models" and focused(page) == "tiny"


def test_the_keys_move_among_rows_and_escape_steps_back(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.keyboard.press("ArrowUp")  # wraps to the last
    assert focused(page) == "tiny"
    page.keyboard.press("Home")
    assert focused(page) == "far"
    page.keyboard.press("End")
    page.keyboard.press("Enter")
    page.keyboard.press("End")
    assert focused(page) == "text"
    page.keyboard.press("ArrowDown")
    assert focused(page) == "chat"
    page.keyboard.press("Escape")  # screen 2 goes back
    assert shown_screen(page) == "pk-models" and focused(page) == "tiny"
    page.keyboard.press("Escape")  # screen 1 closes
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.click("#picker-button")  # it opens on the models again
    page.wait_for_selector("#picker-menu:not([hidden])")
    assert shown_screen(page) == "pk-models"


def test_in_a_chat_focus_goes_to_the_chats_model_then_its_profile(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.click("[data-model=tiny]")
    page.click("[data-profile=text]")
    page.wait_for_selector("#thread .intro")
    page.click("#picker-button")
    page.wait_for_selector("#picker-menu:not([hidden])")
    assert page.text_content("#picker-menu .mhead") == "Start a new chat with"
    assert focused(page) == "tiny"
    page.keyboard.press("Enter")
    assert focused(page) == "text"
    assert page.get_attribute("[data-profile=text]", "aria-current") == "true"


def test_a_model_opens_on_its_first_fetched_profile(clarity, page, fetched_root):  # noqa: F811
    """A model whose first profiles aren't fetched (Gemma, where a default install fetched
    only its Q4_0 weights) opens on the first one that is. Rows go by checkpoint, then
    backend, then name, so `other` gets the first checkpoint to put `far` first."""
    (fetched_root / "shortlist.toml").write_text(TWO_CHECKPOINTS, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["tiny"] and focused(page) == "tiny"  # one model now
    page.keyboard.press("Enter")
    screen = tiny_screen(page)
    rows = page.eval_on_selector_all(
        f"#{screen} .pk-p", "rows => rows.map(r => [r.dataset.profile, r.classList.contains('nf')])"
    )
    assert rows[0] == ["far", True]
    assert focused(page) == "chat"


def test_the_filter_narrows_the_profiles(clarity, page, fetched_root):  # noqa: F811
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.click("[data-model=tiny]")
    screen = tiny_screen(page)
    box = f"#{screen}-filter"
    assert page.text_content(f"#{screen} .pk-filter label") == "Filter profiles"
    page.click(box)
    page.keyboard.type("Text plain")  # every word, each part of a word, in any case
    shown = shown_rows(page, screen)
    assert sorted(shown) == ["long", *(f"plain{n}" for n in range(7)), "text"]  # not chat
    assert page.text_content(f"#{screen} .pk-shown") == "Showing 9 of 10"
    page.keyboard.press("ArrowDown")
    assert focused(page) == shown[0]
    page.fill(box, "plain long")  # a row needs every word, not one of them
    assert shown_rows(page, screen) == ["long"]
    page.fill(box, "llama.cpp")  # a value every profile shares, said once above the list
    assert len(shown_rows(page, screen)) == 10
    page.click(box)
    page.fill(box, "pirate")
    # The status line says it, so a screen reader hears an empty result.
    assert page.get_attribute(f"#{screen} .pk-shown", "role") == "status"
    assert page.text_content(f"#{screen} .pk-shown") == "No profiles match “pirate”."
    assert page.is_visible(f"#{screen} .pk-none [data-clear]")
    page.click(f"#{screen} [data-clear]")
    assert page.input_value(box) == "" and focused(page) == f"{screen}-filter"
    assert page.is_hidden(f"#{screen} .pk-none")
    page.fill(box, "chat")
    page.keyboard.press("Escape")  # empties the box first
    assert page.input_value(box) == "" and shown_screen(page) == screen
    page.keyboard.press("Escape")
    assert shown_screen(page) == "pk-models"


def test_the_filter_hides_a_checkpoint_heading_with_none_of_its_rows_left(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    (fetched_root / "shortlist.toml").write_text(TWO_CHECKPOINTS, encoding="utf-8")
    for n in range(7):  # eleven profiles on tiny, so it has the filter box
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    screen = tiny_screen(page)
    page.fill(f"#{screen}-filter", "far")
    groups = page.eval_on_selector_all(
        f"#{screen} .pk-list .pk-grp", "gs => gs.map(g => [g.getAttribute('aria-label'), g.hidden])"
    )
    assert groups == [["Instruct", False], ["Base", True]]
    assert shown_rows(page, screen) == ["far"]


def test_the_picker_is_wide_on_a_desktop_and_wraps_in_a_narrow_window(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    page.set_viewport_size({"width": 1280, "height": 900})
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    assert page.eval_on_selector("#picker-menu", "m => m.getBoundingClientRect().width") == 520
    page.set_viewport_size({"width": 390, "height": 844})
    page.click("[data-model=tiny]")
    box = page.eval_on_selector("#picker-menu", "m => m.getBoundingClientRect().toJSON()")
    assert box["left"] >= 0 and box["right"] <= 390
    row = page.eval_on_selector(
        "[data-profile=chat]",
        "r => ({name: r.querySelector('.pname').getBoundingClientRect().top,"
        " tags: r.querySelector('.pk-tags').getBoundingClientRect().top,"
        " size: r.querySelector('.pk-sz')?.getBoundingClientRect().right ?? null,"
        " right: r.getBoundingClientRect().right})",
    )
    assert row["tags"] > row["name"]  # the tags wrap under the name
    if row["size"] is not None:
        assert row["size"] <= row["right"]


def test_the_keys_work_after_a_click_on_the_pickers_text(clarity, page):  # noqa: F811
    """A click on text, not a row (to select it, say), leaves the keys working."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    page.click(f"#{tiny_screen(page)} .pk-mem")
    page.keyboard.press("ArrowDown")
    assert focused(page) == "chat"  # the first row
    page.click(f"#{tiny_screen(page)} .pk-title")
    page.keyboard.press("Escape")  # goes back
    assert shown_screen(page) == "pk-models"
    page.click("#pk-models .pk-mem")
    page.keyboard.press("Escape")  # closes
    assert page.is_hidden("#picker-menu")


def test_tab_out_of_the_picker_closes_it(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.click("[data-model=tiny]")
    page.focus("#clarity-button")
    assert page.is_hidden("#picker-menu")


def test_a_model_that_isnt_fetched_says_so_and_a_press_says_how_to_fetch_it(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    assert page.text_content("[data-model=other] .cnt") == (
        "Starts far llama.cppofficial weights, converted to bf16plain text"
        " · not on this computer yet"
    )
    page.click("[data-model=other]")
    page.wait_for_selector("#notice [role=alert]")
    assert "uv run clarity fetch other" in page.text_content("#notice [role=alert]")
    assert page.text_content("#picker-button .nm") == "Choose a model"
