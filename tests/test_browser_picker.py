"""The picker's two screens in a real browser: moving between them, the keys, where focus
lands, the filter box, a narrow window, and a press on a model that isn't fetched.

The fixture's models, as /profiles lists them: `other` (a model of your own, not fetched,
with one profile, `far`), then the test model `tiny` (fetched: `chat`, `text` and `long`).
"""

from __future__ import annotations

import datetime

import pytest

from tests.conftest import TEXT_PROFILE
from tests.test_browser import (  # noqa: F401  (the fixture)
    chat_on,
    clarity,
    open_clarity,
    picker_read,
    settled,
)
from tests.test_web_shell import OTHER_MODEL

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
    """The model list's models, by key."""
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
    page.keyboard.press("Escape")  # a model's screen goes back
    assert shown_screen(page) == "pk-models" and focused(page) == "tiny"
    page.keyboard.press("Escape")  # the model list closes
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.click("#picker-button")  # it opens on the models again
    picker_read(page)
    assert shown_screen(page) == "pk-models"


def test_in_a_chat_focus_goes_to_the_chats_model_then_its_profile(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.click("[data-model=tiny]")
    page.click("[data-profile=text]")
    page.wait_for_selector("#thread .intro")
    page.click("#picker-button")
    picker_read(page)
    assert page.text_content("#picker-menu .mhead") == "Start a new chat with"
    assert focused(page) == "tiny"
    page.keyboard.press("Enter")
    assert focused(page) == "text"
    assert page.get_attribute("[data-profile=text]", "aria-current") == "true"


def test_a_model_opens_on_its_first_fetched_profile(clarity, page, fetched_root):  # noqa: F811
    """A model whose first profiles aren't fetched (Gemma, where a default install fetches only its
    Q4_0 weights) opens on the first one that is. Rows go by checkpoint, then backend, then name, so
    `other` gets the first checkpoint to put `far` first."""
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
    page.keyboard.type("Script TRAN")  # every word, each part of a word, in any case
    shown = shown_rows(page, screen)
    assert sorted(shown) == ["long", *(f"plain{n}" for n in range(7)), "text"]  # not chat
    assert page.text_content(f"#{screen} .pk-shown") == "Showing 9 of 10"
    page.keyboard.press("ArrowDown")
    assert focused(page) == shown[0]
    page.fill(box, "transcript long")  # a row needs every word, not one of them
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


def test_the_filter_box_stays_put_while_it_narrows_the_list(clarity, page, fetched_root):  # noqa: F811
    """The picker opens up from the message box, so a screen that shrank with its list moved
    the box you type in. The screen keeps the height it opened with."""
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    box = f"#{tiny_screen(page)}-filter"
    top = "e => Math.round(e.getBoundingClientRect().top)"
    opened = page.eval_on_selector(box, top)
    page.fill(box, "plain1")  # one row and the status line
    assert page.eval_on_selector(box, top) == opened
    page.fill(box, "pirate")  # no row: the status line and Clear the filter
    assert page.eval_on_selector(box, top) == opened


def test_a_filtered_screen_left_and_opened_again_keeps_its_first_height(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    """Going back keeps the filter's words, so the screen opens again on fewer rows. It keeps
    the height it first held for the whole open, so emptying the box gives every row room
    again instead of a short list that scrolls."""
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    screen = f"#{tiny_screen(page)}"
    height = "e => e.offsetHeight"
    opened = page.eval_on_selector(screen, height)
    page.fill(f"{screen}-filter", "plain1")
    page.click(f"{screen} .pk-back")
    page.click("[data-model=tiny]")
    page.fill(f"{screen}-filter", "plain")  # a keystroke on the narrowed screen
    page.fill(f"{screen}-filter", "")
    assert page.eval_on_selector(screen, height) == opened


def test_arrow_up_from_the_first_row_reaches_the_filter_box(clarity, page, fetched_root):  # noqa: F811
    """The mirror of ArrowDown from the box, so the arrows alone reach it. Where there's no
    box, ArrowUp from the first row still wraps to the last."""
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    screen = tiny_screen(page)
    page.keyboard.press("Home")
    first = focused(page)
    page.keyboard.press("ArrowUp")
    assert focused(page) == f"{screen}-filter"
    page.keyboard.press("ArrowDown")
    assert focused(page) == first
    page.keyboard.press("ArrowLeft")  # the model list has no box
    page.keyboard.press("Home")
    page.keyboard.press("ArrowUp")
    assert focused(page) == "tiny"


def test_a_profile_that_doesnt_load_is_text_and_its_screen_focuses_the_way_back(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    """Its row says the error; a press could only say it again, so the row isn't a button,
    and the focus goes to "All models", not to nowhere."""
    (fetched_root / "profiles" / "old-draft.toml").write_text('model = "gone"\n', "utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.keyboard.press("End")
    page.keyboard.press("Enter")
    assert shown_screen(page) == "pk-broken"
    back = "document.activeElement.matches('#pk-broken .pk-back')"
    assert page.evaluate(back)
    assert page.text_content("#pk-broken .pk-bad .pname") == "old-draft"
    page.click("#pk-broken .pk-bad")
    assert page.is_visible("#picker-menu") and shown_screen(page) == "pk-broken"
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


TOP = "e => Math.round(e.getBoundingClientRect().top)"
# Whether an element is inside the window, top and bottom, and where it is.
INSIDE = (
    "e => { const r = e.getBoundingClientRect();"
    " return [r.top >= 0 && r.bottom <= innerHeight, Math.round(r.top), Math.round(r.bottom)]; }"
)


def test_a_window_made_shorter_with_the_picker_open_keeps_its_head_inside(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    """The picker opens up from the message box, so a window made shorter while it's open
    moves the box up under it. The picker fits the room above the box again, so its back
    button and filter box stay inside the window."""
    for n in range(7):  # ten profiles on tiny, so its screen has a filter box
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    page.set_viewport_size({"width": 1280, "height": 773})
    chat_on(page, redirect)
    page.click("#picker-button")
    picker_read(page)
    page.click("[data-model=tiny]")
    screen = f"#{tiny_screen(page)}"
    tall = page.eval_on_selector("#picker-menu", "m => m.offsetHeight")
    assert tall > 364, f"the picker is {tall} px tall, so the short window holds it anyway"
    page.set_viewport_size({"width": 1280, "height": 364})
    parts = (f"{screen} .pk-back", f"{screen}-filter")
    until(page, lambda: all(page.eval_on_selector(p, INSIDE)[0] for p in parts))
    seen = {p: page.eval_on_selector(p, INSIDE) for p in parts}  # [inside, top, bottom]
    assert all(inside for inside, _, _ in seen.values()), seen


def test_a_picker_opened_in_a_very_short_window_starts_inside_it(clarity, page, fetched_root):  # noqa: F811
    """Too short a window for the list's 160 px: the picker is cut to the room above the
    message box, and its screen scrolls, instead of running above the window."""
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.set_viewport_size({"width": 1280, "height": 257})
    page.click("#picker-button")
    picker_read(page)
    assert page.eval_on_selector("#picker-menu", TOP) >= 0  # the models
    page.click("[data-model=tiny]")
    assert page.eval_on_selector("#picker-menu", TOP) >= 0  # tiny's ten profiles


# Whether an element shows whole: inside the window and every box around it that clips.
SHOWN = """e => {
  const r = e.getBoundingClientRect();
  let top = 0, bottom = innerHeight;
  for (let box = e.parentElement; box; box = box.parentElement) {
    if (getComputedStyle(box).overflowY === "visible") continue;
    const b = box.getBoundingClientRect();
    top = Math.max(top, b.top);
    bottom = Math.min(bottom, b.bottom);
  }
  const whole = r.top >= top - 1 && r.bottom <= bottom + 1;
  return [whole, ...[r.top, r.bottom, top, bottom].map(Math.round)];
}"""


def test_in_a_short_narrow_window_the_pickers_note_scrolls_with_its_rows(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    """At 390 x 364 the memory note at the picker's foot would take most of its room and cut
    the rows to a sliver. There it follows the last row instead, and the screen scrolls as
    one: the first row shows whole, and the last does when the keys reach it. End scrolls
    to the screen's end, so the note shows whole too, and Home to its top, so a model's
    screen shows its back button whole. A model's screen opens at its top, by click or by
    Enter."""
    for n in range(7):  # ten profiles on tiny, so its screen is short too
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    for n in range(5):  # seven models, more rows than the list's least height holds
        spare = OTHER_MODEL.replace("[other]", f"[spare{n}]").replace(
            "test/other", f"test/spare{n}"
        )
        with (fetched_root / "models.toml").open("a", encoding="utf-8") as f:
            f.write(spare)
        profile = TEXT_PROFILE.replace('model = "tiny"', f'model = "spare{n}"')
        (fetched_root / "profiles" / f"spare{n}.toml").write_text(profile, encoding="utf-8")
    _, redirect, _ = clarity
    page.set_viewport_size({"width": 390, "height": 364})
    open_clarity(page, redirect)
    picker_read(page)
    rows = "#pk-models .pk-model"
    assert page.locator(rows).count() == 7, models(page)
    first, last = f"{rows} >> nth=0", f"{rows} >> nth=-1"
    shown = page.eval_on_selector(first, SHOWN)  # [whole, top, bottom, clip top, clip bottom]
    assert shown[0], shown
    last_bottom = page.eval_on_selector(last, "e => Math.round(e.getBoundingClientRect().bottom)")
    note_top = page.eval_on_selector("#pk-models .pk-mem", TOP)
    assert note_top >= last_bottom, (
        f"the note at {note_top} px, the last row's foot at {last_bottom}"
    )
    page.focus(first)
    page.keyboard.press("End")
    assert page.eval_on_selector(last, "e => e === document.activeElement"), focused(page)
    shown = page.eval_on_selector(last, SHOWN)
    assert shown[0], shown
    note = page.eval_on_selector("#pk-models .pk-mem", SHOWN)
    assert note[0], f"after End the note isn't whole: {note}"
    page.click("[data-model=tiny]")
    screen = f"#{tiny_screen(page)}"
    assert "short" in (page.get_attribute("#picker-menu", "class") or "").split()
    back = page.eval_on_selector(f"{screen} .pk-back", SHOWN)
    assert back[0], f"opened by a click, tiny's back button isn't whole: {back}"
    first, last = f"{screen} .pk-p >> nth=0", f"{screen} .pk-p >> nth=-1"
    page.focus(first)
    page.keyboard.press("End")
    assert page.eval_on_selector(last, "e => e === document.activeElement"), focused(page)
    note = page.eval_on_selector(f"{screen} .pk-mem", SHOWN)
    assert note[0], f"after End tiny's note isn't whole: {note}"
    page.keyboard.press("Home")
    assert page.eval_on_selector(first, "e => e === document.activeElement"), focused(page)
    back = page.eval_on_selector(f"{screen} .pk-back", SHOWN)
    assert back[0], f"after Home the back button isn't whole: {back}"
    page.keyboard.press("Escape")  # back to the models
    assert shown_screen(page) == "pk-models"
    page.focus("[data-model=tiny]")
    page.keyboard.press("Enter")
    assert shown_screen(page) == screen[1:]
    back = page.eval_on_selector(f"{screen} .pk-back", SHOWN)
    assert back[0], f"opened by Enter, tiny's back button isn't whole: {back}"


def test_in_a_short_picker_the_chats_profile_further_down_opens_in_view(
    clarity,  # noqa: F811
    page,
    fetched_root,
):
    """A short screen opens at its top, but the row it focuses, the chat's own profile, is
    scrolled into view when none of it would show there."""
    for n in range(7):  # ten profiles on tiny
        (fetched_root / "profiles" / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    last = shown_rows(page, tiny_screen(page))[-1]
    page.click(f"#{tiny_screen(page)} [data-profile={last}]")
    page.wait_for_selector("#thread .intro")
    page.set_viewport_size({"width": 390, "height": 364})
    page.click("#picker-button")
    picker_read(page)
    page.click("[data-model=tiny]")
    screen = f"#{tiny_screen(page)}"
    assert "short" in (page.get_attribute("#picker-menu", "class") or "").split()
    assert focused(page) == last
    shown = page.eval_on_selector(f"{screen} [data-profile={last}]", SHOWN)
    assert shown[0], f"the chat's profile, {last}, isn't whole: {shown}"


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
    assert page.text_content("[data-model=other] .cnt") == "Starts far · not on this computer yet"
    assert page.text_content("[data-model=other] .pk-tags") == (
        "llama.cppofficial weights, converted to bf16transcript"
    )
    page.click("[data-model=other]")
    page.wait_for_selector("#notice [role=status]")
    said = page.text_content("#notice [role=status]")
    assert said.startswith("other isn't on this computer yet. ")
    assert "uv run clarity fetch other" in said
    assert page.text_content("#picker-button .nm") == "Choose a model"


RING = """r => {
    const list = r.closest('.pk-list'), style = getComputedStyle(r);
    const out = parseFloat(style.outlineOffset) + parseFloat(style.outlineWidth);
    const row = r.getBoundingClientRect(), box = list.getBoundingClientRect();
    const left = box.left + list.clientLeft, top = box.top + list.clientTop;
    return {
        ring: r.matches(':focus-visible') && style.outlineStyle !== 'none',
        inside: row.left - out >= left - 0.5 && row.right + out <= left + list.clientWidth + 0.5
            && row.top - out >= top - 0.5 && row.bottom + out <= top + list.clientHeight + 0.5,
    };
}"""


def test_a_focused_rows_ring_shows_on_every_edge(clarity, page):  # noqa: F811
    """The list scrolls, so it clips what's drawn outside it: a ring drawn outside the row
    showed only on one edge. Each row here is the first or last in its list."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.keyboard.press("ArrowDown")
    page.keyboard.press("ArrowUp")  # by key, so the ring shows
    assert page.eval_on_selector("[data-model=other]", RING) == {"ring": True, "inside": True}
    page.keyboard.press("End")
    assert page.eval_on_selector("[data-model=tiny]", RING) == {"ring": True, "inside": True}
    page.keyboard.press("Enter")
    page.keyboard.press("End")
    assert focused(page) == "text"
    assert page.eval_on_selector("[data-profile=text]", RING) == {"ring": True, "inside": True}


def test_a_row_focus_left_by_key_loses_the_hover_fill(clarity, page):  # noqa: F811
    """With the mouse resting on one row and focus moved to another by key, only the
    focused row looks chosen. tiny's rows are chat, long and text; hovering moves no focus."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    page.hover("[data-profile=chat]")
    page.keyboard.press("Home")
    page.keyboard.press("ArrowDown")
    assert focused(page) == "long"
    fill = "r => getComputedStyle(r).backgroundColor"
    plain = page.eval_on_selector("[data-profile=text]", fill)
    assert page.eval_on_selector("[data-profile=chat]", fill) == plain


def test_the_yours_heading_counts_the_rows_the_filter_shows(clarity, page, fetched_root):  # noqa: F811
    local = fetched_root / "local" / "profiles"
    local.mkdir(parents=True, exist_ok=True)
    for n in range(7):  # ten profiles on tiny, seven of them yours
        (local / f"plain{n}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    screen = tiny_screen(page)
    yours = f"#{screen} .pk-grp[aria-label^=Yours]"

    def heading() -> list[str]:
        return [page.get_attribute(yours, "aria-label"), page.text_content(f"{yours} .ckn")]

    assert heading() == ["Yours · 7", "Yours · 7"]
    page.fill(f"#{screen}-filter", "plain1")
    assert shown_rows(page, screen) == ["plain1"]
    assert heading() == ["Yours · 1", "Yours · 1"]
    page.fill(f"#{screen}-filter", "")
    assert heading() == ["Yours · 7", "Yours · 7"]


def test_the_picker_buttons_chevron_turns_when_it_opens(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]  # it opens on the model list
    turn = "e => getComputedStyle(e).transform"
    assert page.eval_on_selector("#picker-button svg", turn).startswith("matrix(-1, ")
    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu")
    assert page.eval_on_selector("#picker-button svg", turn) == "none"


def test_a_model_rows_arrow_draws_at_its_size(clarity, page):  # noqa: F811
    """The arrow on a row that opens a list tells it from a row that starts a model. A link
    style's padding left it 3 px to draw in, so it showed as a dot."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    drawn = """e => { const s = getComputedStyle(e), width = e.getBoundingClientRect().width;
        return width - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight); }"""
    assert page.eval_on_selector("[data-model=tiny] svg", drawn) == 15


def until(page, condition) -> bool:
    """Whether `condition()` holds within about a second."""
    for _ in range(20):
        if condition():
            return True
        page.wait_for_timeout(50)
    return condition()


def held_in_a_chat(served, page) -> list:
    """A chat on `text` (`served` is the clarity fixture), with each read of the picker's row
    held until the test answers it. The chat's last redraw lands first, so a read it makes
    isn't held in a test's place."""
    _, redirect, _ = served
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    page.click("[data-profile=text]")
    page.wait_for_selector("#thread .intro")
    page.wait_for_function(
        "document.querySelector('#picker-button .nm').textContent.startsWith('text')"
    )
    settled(page)
    held: list = []
    page.route("**/view/picker*", lambda route: held.append(route))
    return held


def pause_clock(page) -> None:
    """Pause the page's clock: its timers, the picker's 300 ms wait among them, run only when
    the test runs the clock."""
    start = datetime.datetime(2030, 1, 1, 9, 0, 0)
    page.clock.install(time=start)
    page.clock.pause_at(start + datetime.timedelta(seconds=5))


def paused_open(clarity, page, keyboard: bool = False) -> list:  # noqa: F811
    """A chat whose picker was opened, by a click or by Enter on its button, with its read
    held and the page's clock paused, so the 300 ms wait doesn't end until the test runs the
    clock."""
    held = held_in_a_chat(clarity, page)
    pause_clock(page)
    if keyboard:
        page.focus("#picker-button")
        page.keyboard.press("Enter")
    else:
        page.click("#picker-button")
    assert until(page, lambda: len(held) == 1)
    return held


# What the picker's live regions say: its status line while it reads, and nothing else.
SAID = """() => [...document.querySelectorAll(
  '#picker-menu [role=status], #picker-menu [aria-live]'
)].map((el) => el.textContent.trim()).filter(Boolean)"""


def busy(page) -> bool:
    """Whether the picker, or a screen of it, is marked busy."""
    return page.evaluate(
        "!!document.querySelector('#picker-menu[aria-busy], #picker-menu [aria-busy]')"
    )


def open_slow(page, held: list) -> None:
    """Open the picker with its read held: it shows once the read passes 300 ms."""
    reads = len(held)
    page.click("#picker-button")
    assert until(page, lambda: len(held) == reads + 1 and page.is_visible("#picker-menu"))


# Each element focus moves to, and whether the picker was ever marked busy.
WATCH = """() => {
  window.moves = [];
  window.everBusy = false;
  document.addEventListener("focusin", (e) => {
    const t = e.target;
    window.moves.push(t.id || t.dataset.profile || t.dataset.model || t.tagName);
  });
  new MutationObserver(() => {
    const busy = "#picker-menu[aria-busy], #picker-menu [aria-busy]";
    if (document.querySelector(busy)) window.everBusy = true;
  }).observe(document.body, { subtree: true, attributes: true, attributeFilter: ["aria-busy"] });
}"""


def test_in_a_chat_a_fast_read_opens_the_picker_filled_with_one_focus_move(clarity, page):  # noqa: F811
    """The open reads the profiles again. A read back within 300 ms (the usual) opens the
    picker filled: focus moves once, from the button to the chat's model, and the picker is
    never busy."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.click("[data-model=tiny]")
    page.click("[data-profile=text]")
    page.wait_for_selector("#thread .intro")
    pause_clock(page)  # so the read always returns before the wait ends, however slow the machine
    page.evaluate(WATCH)
    page.click("#picker-button")
    assert until(page, lambda: page.is_visible("#picker-menu"))
    assert until(page, lambda: focused(page) == "tiny")
    moves = [m for m in page.evaluate("window.moves") if m != "picker-button"]
    assert moves == ["tiny"]
    assert page.evaluate("window.everBusy") is False and page.evaluate(SAID) == []


def test_in_a_chat_a_slow_read_opens_the_picker_busy_and_fills_it(clarity, page):  # noqa: F811
    """A read that passes 300 ms opens the picker busy, with focus on the dialog, and fills
    it when the read returns. Closed while it reads, it stays closed."""
    held = held_in_a_chat(clarity, page)

    page.click("#picker-button")
    assert until(page, lambda: len(held) == 1)
    assert until(page, lambda: page.is_visible("#picker-menu"))
    assert busy(page) and focused(page) == "picker-menu"
    # The screens are busy, not the dialog, whose status line must still be read out.
    assert page.get_attribute("#picker-menu", "aria-busy") is None
    assert page.get_attribute("#pk-models", "aria-busy") == "true"
    held[0].continue_()
    assert until(page, lambda: not busy(page))
    assert page.is_visible("#picker-menu") and focused(page) == "tiny"  # the chat's model

    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu")
    open_slow(page, held)
    page.keyboard.press("Escape")  # while it reads
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    held[1].continue_()
    page.wait_for_timeout(1000)  # shows nothing happens: the late read doesn't reopen it
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"


def test_a_slow_read_that_finds_the_picker_waiting_shuts_it_with_focus_on_its_button(
    clarity,  # noqa: F811
    page,
):
    """If the picker can't be used by the time a slow read returns, it shuts and says why. A start
    or a reply may have begun meanwhile, in another tab, say. Focus goes to its button rather than
    being lost with the dialog the new list replaced."""
    held = held_in_a_chat(clarity, page)
    open_slow(page, held)
    assert focused(page) == "picker-menu"
    answer = held[0].fetch()
    button = 'id="picker-button"'
    waits = answer.text().replace(
        button, f'{button} aria-disabled="true" aria-describedby="picker-waits"', 1
    )
    waits = waits.replace("</button>", '</button><span class="vh" id="picker-waits">Why.</span>', 1)
    assert waits != answer.text()
    held[0].fulfill(response=answer, body=waits)
    assert until(page, lambda: page.get_attribute("#picker-button", "aria-disabled") == "true")
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    assert page.get_attribute("#picker-waits", "class") == ""


def test_a_fast_read_that_finds_the_picker_waiting_says_why_and_keeps_the_focus(
    clarity,  # noqa: F811
    page,
):
    """If the picker can't be used by the time a fast read returns, it doesn't open. It says why, as
    a press on a button that waits does. The focus stays on the new button rather than being lost
    with the one the new list replaced."""
    held = paused_open(clarity, page, keyboard=True)  # paused: the read returns before 300 ms
    answer = held[0].fetch()
    button = 'id="picker-button"'
    waits = answer.text().replace(
        button, f'{button} aria-disabled="true" aria-describedby="picker-waits"', 1
    )
    waits = waits.replace("</button>", '</button><span class="vh" id="picker-waits">Why.</span>', 1)
    held[0].fulfill(response=answer, body=waits)
    assert until(page, lambda: page.get_attribute("#picker-button", "aria-disabled") == "true")
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    assert page.get_attribute("#picker-waits", "class") == ""


def test_a_redraw_while_the_picker_waits_leaves_it_bound_to_the_button_on_the_page(
    clarity,  # noqa: F811
    page,
):
    """A redraw replaces the picker's button and dialog. One that lands while an open waits
    for its slow read leaves the open on the new pair: at 300 ms the picker shows busy, its
    button says it's expanded, and Escape gives the focus back to that button."""
    held = paused_open(clarity, page)
    page.evaluate("document.getElementById('picker-button').dataset.old = 'yes'")
    page.evaluate("() => { clarity.refresh(); }")  # not awaited: its read is held too
    assert until(page, lambda: len(held) == 2)
    held[1].continue_()
    assert until(page, lambda: page.get_attribute("#picker-button", "data-old") is None)
    page.clock.run_for(350)
    assert page.get_attribute("#picker-button", "aria-expanded") == "true"
    assert page.is_visible("#picker-menu") and busy(page) and focused(page) == "picker-menu"
    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.clock.resume()
    held[0].continue_()
    page.wait_for_timeout(500)  # shows nothing happens: the late read doesn't reopen it
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"


def test_a_press_outside_while_the_picker_waits_cancels_the_open(clarity, page):  # noqa: F811
    """A press elsewhere while the picker waits for its read cancels the open, as it closes an
    open picker: the picker doesn't show at 300 ms, nor when the read returns, and the focus
    stays where the press put it."""
    held = paused_open(clarity, page)
    page.click("#message")
    page.clock.run_for(350)
    assert page.is_hidden("#picker-menu") and focused(page) == "message"
    page.clock.resume()
    held[0].continue_()
    page.wait_for_timeout(500)  # shows nothing happens: the read's return doesn't open it
    assert page.is_hidden("#picker-menu") and focused(page) == "message"


def test_escape_while_the_picker_waits_cancels_the_open(clarity, page):  # noqa: F811
    """Escape while the picker waits for its read cancels the open, as it closes an open
    picker, and leaves the focus on the button."""
    held = paused_open(clarity, page, keyboard=True)
    page.keyboard.press("Escape")
    page.clock.run_for(350)
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.clock.resume()
    held[0].continue_()
    page.wait_for_timeout(500)  # shows nothing happens: the read's return doesn't open it
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.click("#picker-button")  # and the next press opens it as usual
    assert until(page, lambda: len(held) == 2)
    held[1].continue_()
    picker_read(page)
    assert focused(page) == "tiny"  # the chat's model, the picker's usual row


def test_a_cancelled_second_open_leaves_a_busy_picker_usable(clarity, page):  # noqa: F811
    """With no chat, a slow open shows busy; focus moving to its button keeps it open, and
    ArrowDown there starts a second open, which Escape cancels. The picker that shows is
    no longer busy: it offers the list drawn last, as when a read fails, and stays so when
    the first read returns."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert models(page) == ["other", "tiny"]
    page.keyboard.press("Escape")  # the first screen's picker closes
    assert page.is_hidden("#picker-menu")
    settled(page)  # no redraw's read is held in the open's place
    held: list = []
    page.route("**/view/picker*", lambda route: held.append(route))
    pause_clock(page)
    page.click("#picker-button")
    assert until(page, lambda: len(held) == 1)
    page.clock.run_for(350)
    assert busy(page) and focused(page) == "picker-menu"
    # Shift+Tab reaches the button in Chrome and Firefox; WebKit's Tab skips buttons by
    # default. Focusing it runs the same focusin, which keeps the picker open.
    page.focus("#picker-button")
    assert focused(page) == "picker-button" and page.is_visible("#picker-menu")
    page.keyboard.press("ArrowDown")  # a second open, waiting for its own read
    assert until(page, lambda: len(held) == 2)
    page.keyboard.press("Escape")  # cancels the second open
    assert page.is_visible("#picker-menu") and not busy(page)
    page.clock.resume()
    for route in held:
        route.continue_()
    page.wait_for_timeout(500)  # both reads' returns land, and are dropped
    assert page.is_visible("#picker-menu") and not busy(page)


def test_an_earlier_read_s_return_leaves_a_later_open_waiting(clarity, page):  # noqa: F811
    """A slow open shows, is closed, and the picker is opened again. When the first open's read
    returns, the second open still waits for its own: a press on the button then starts no
    third read."""
    held = paused_open(clarity, page, keyboard=True)
    page.clock.run_for(350)
    assert page.is_visible("#picker-menu") and busy(page)
    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"
    page.keyboard.press("Enter")
    assert until(page, lambda: len(held) == 2)
    held[0].continue_()
    page.wait_for_timeout(500)  # the first read's return lands
    page.keyboard.press("Enter")
    page.wait_for_timeout(500)  # shows nothing happens: no third read
    assert len(held) == 2


def test_a_modifier_key_pressed_while_the_picker_reads_isn_t_a_press(clarity, page):  # noqa: F811
    """Shift, Control, Alt or Meta alone, pressed while a slow read fills the picker, is no
    press: when the list arrives, the focus goes to its usual row, as with no key pressed."""
    held = paused_open(clarity, page)
    page.clock.run_for(350)
    assert busy(page) and focused(page) == "picker-menu"
    for key in ("Shift", "Control", "Alt", "Meta"):
        page.keyboard.press(key)
    page.clock.resume()
    held[0].continue_()
    picker_read(page)
    assert focused(page) == "tiny"  # the chat's model, the picker's usual row


def test_the_picker_waits_300_ms_for_its_read_before_it_opens_busy(clarity, page):  # noqa: F811
    """On the page's own clock: 250 ms into a held read the picker is still shut and says
    nothing; at 350 ms it is open, busy, saying "Reading the profiles…"."""
    held = paused_open(clarity, page)
    page.clock.run_for(250)
    assert page.is_hidden("#picker-menu") and page.evaluate(SAID) == []
    page.clock.run_for(100)
    assert page.is_visible("#picker-menu") and busy(page)
    assert page.evaluate(SAID) == ["Reading the profiles…"]
    page.clock.resume()
    held[0].continue_()
    assert until(page, lambda: not busy(page))
    assert focused(page) == "tiny"


def test_a_second_press_while_the_picker_waits_starts_no_second_read(clarity, page):  # noqa: F811
    """A press on the button while the picker waits for its read is the same open: one read,
    and the picker opens once, filled, with focus on the chat's model. The page's clock is
    paused, so the 300 ms wait can't pass while the read is held."""
    held = paused_open(clarity, page)
    page.click("#picker-button")  # again, while it waits
    page.keyboard.press("ArrowDown")  # the button's own key opens it too
    page.wait_for_timeout(500)  # shows nothing happens: no second read
    assert len(held) == 1 and page.is_hidden("#picker-menu")
    held[0].continue_()
    assert until(page, lambda: page.is_visible("#picker-menu"))
    assert not busy(page) and page.evaluate(SAID) == [] and focused(page) == "tiny"
    page.clock.resume()
    page.wait_for_timeout(500)  # the 300 ms wait, had it been left running, would show now
    assert len(held) == 1 and page.is_visible("#picker-menu") and focused(page) == "tiny"


def test_a_slow_read_is_said_once_and_keys_pressed_meanwhile_count(clarity, page):  # noqa: F811
    """A read past 300 ms says "Reading the profiles…" in the status line, once; the filled
    list says nothing more. Focus goes to the chat's model when the list arrives, unless a key
    was pressed while it read: then it isn't moved from under the person. An arrow pressed
    meanwhile is answered once the rows can take it, as from the dialog: ArrowDown reaches the
    first row. Any other key leaves the focus on the dialog. Until then a row can't be pressed."""
    held = held_in_a_chat(clarity, page)
    open_slow(page, held)
    assert page.evaluate(SAID) == ["Reading the profiles…"]
    held[0].continue_()
    assert until(page, lambda: not busy(page))
    assert page.evaluate(SAID) == [] and focused(page) == "tiny"

    page.keyboard.press("Escape")
    open_slow(page, held)
    page.keyboard.press("ArrowDown")  # while it reads: the rows can't take it yet
    assert focused(page) == "picker-menu"
    said = page.text_content("#notice")
    row = page.locator("[data-model=other]").bounding_box()
    assert row is not None
    page.mouse.click(row["x"] + row["width"] / 2, row["y"] + row["height"] / 2)
    # The row can't be pressed yet: pressed, it would start `far`, which isn't fetched.
    assert page.is_visible("#picker-menu") and shown_screen(page) == "pk-models"
    assert page.text_content("#notice") == said
    held[1].continue_()
    assert until(page, lambda: not busy(page))
    # The first row, model `other`. Its one profile's key is on the row too, and focused()
    # reads that first, so the row is named by its model here.
    assert page.is_visible("#picker-menu")
    assert page.evaluate("document.activeElement.dataset.model") == "other"
    assert page.evaluate(SAID) == []

    page.keyboard.press("Escape")
    open_slow(page, held)
    page.keyboard.press("x")  # a key the picker doesn't answer
    held[2].continue_()
    assert until(page, lambda: not busy(page))
    assert page.is_visible("#picker-menu") and focused(page) == "picker-menu"
