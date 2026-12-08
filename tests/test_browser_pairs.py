"""Steer a model's pairs editor, in a real browser: the view opens from the Clarity menu in the
thread's place, with a chat open or none; Save writes the file and the Open list holds it after
a reload; Discard; a name that's taken; Back and Escape return with the focus where it was and
the unsaved text kept; and nothing overflows at 390 wide. Also the file's check under the box;
What the model reads for a chosen profile, its rows opening to the two prompts side by side,
stacked at 390; the line over them while the box is edited; and the prompts after Save.
"""

from __future__ import annotations

import threading
import time

import pytest

from clarity_chat import maker, profiles
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.conftest import CHAT_PROFILE
from tests.fakes import FakeBackend
from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    chat_on,
    clarity,
    lands_once_ended,
    open_clarity,
    open_drawer,
    say,
    served,
    settled,
    until,
)
from tests.test_maker_render import PAIRS, hf_root, profile
from tests.test_web_pairs import ENDS, MADE_FACTS, MAKES, PICKER, READING, StubMake

pytestmark = pytest.mark.browser

TEXT = "description = 'Brief replies.'\nauthor = 'me'\n"


def focused(page) -> str:
    return page.evaluate("document.activeElement.id")


def steer(page) -> None:
    """The Clarity menu's "Steer a model" and its view drawn."""
    page.click("#clarity-button")
    page.click("#clarity-menu [data-action=steer]")
    page.wait_for_selector("#pairs:not([hidden]) #pairs-back")


def said(page, selector: str) -> bool:
    """Whether a line kept for screen readers (`.vh`) is shown. is_visible can't tell: a
    `.vh` element is a 1-pixel box, which Playwright counts as visible."""
    return "vh" not in page.get_attribute(selector, "class").split()


def unfold(page) -> None:
    if not page.evaluate("document.getElementById('pairs-own').open"):
        page.click("#pairs-own > summary")


def saved_file(root, name: str, text: str) -> None:
    folder = root / "local" / "pairs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.toml").write_text(text, encoding="utf-8", newline="")


def test_with_no_chat_it_opens_from_the_menu_and_back_or_escape_returns(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    order = page.eval_on_selector_all(
        "#clarity-menu [role=menuitem]", "a => a.map(e => e.textContent)"
    )
    assert order[:3] == ["New chat", "Chats", "Steer a model"]  # after Chats
    steer(page)
    assert page.text_content("#pairs h2") == "Steer a model"
    assert page.is_hidden("#threadarea") and page.is_hidden("#cpwrap")
    assert page.text_content("#pairs-back").strip() == "Back"  # no chat
    assert focused(page) == "pairs-back"
    page.click("#pairs-back")
    assert page.is_hidden("#pairs") and page.is_visible("#cpwrap")
    assert focused(page) == "clarity-button"  # where it was
    steer(page)
    page.keyboard.press("Escape")
    assert page.is_hidden("#pairs") and focused(page) == "clarity-button"


def test_with_a_chat_open_back_to_the_chat_returns_to_the_thread(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    steer(page)
    assert page.text_content("#pairs-back").strip() == "Back to the chat"
    page.click("#pairs-back")
    assert page.is_visible("#threadarea") and page.is_visible("#thread .intro")
    assert focused(page) == "clarity-button"


def test_save_writes_the_file_and_a_reload_lists_it(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    # Save waits while the box is empty
    assert page.get_attribute("#pairs-save", "aria-disabled") == "true"
    page.fill("#pairs-name", "brief")
    page.fill("#pairs-text", TEXT)
    assert page.get_attribute("#pairs-save", "aria-disabled") != "true"
    page.click("#pairs-save")
    page.wait_for_selector("#pairs-said:has-text('Saved as local/pairs/brief.toml.')")
    path = fetched_root / "local" / "pairs" / "brief.toml"
    assert path.read_bytes() == TEXT.encode()
    assert page.is_hidden("#pairs-dirty")  # saved: nothing unsaved
    assert page.get_attribute("[data-action=pairs-open][data-name=brief]", "aria-pressed") == "true"
    page.fill("#pairs-text", TEXT + "# again\n")
    page.click("#pairs-save")
    page.wait_for_selector("#pairs-said:has-text('Replaced local/pairs/brief.toml.')")
    page.reload()
    page.wait_for_selector("body[data-page=ready]")
    steer(page)
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")  # opens and fills
    until(page, lambda: page.input_value("#pairs-text") == TEXT + "# again\n", what="the file")
    assert page.input_value("#pairs-name") == "brief"


def test_a_change_shows_not_saved_and_discard_restores(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    saved_file(fetched_root, "brief", TEXT)
    saved_file(fetched_root, "other", "x = 1\n")
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == TEXT, what="brief's text")
    assert page.is_hidden("#pairs-dirty") and page.is_hidden("#pairs-discard")
    assert page.text_content("#pairs-back").strip() == "Back"  # still no chat, once redrawn
    page.fill("#pairs-text", TEXT + "# changed\n")
    assert page.is_visible("#pairs-dirty") and page.text_content("#pairs-dirty") == "Not saved"
    assert page.is_visible("#pairs-discard")  # Discard shows once the text changes
    other = "[data-action=pairs-open][data-name=other]"
    assert page.get_attribute(other, "aria-disabled") == "true"
    click_waiting(page, other)  # it waits, and says why
    assert said(page, "#pairs-open-waits"), "Open's waits line stayed hidden"
    assert page.text_content("#pairs-open-waits") == "Waits until you save or discard your changes."
    assert page.input_value("#pairs-text") == TEXT + "# changed\n"
    page.click("#pairs-discard")
    until(page, lambda: page.input_value("#pairs-text") == TEXT, what="the text restored")
    assert page.is_hidden("#pairs-dirty") and page.get_attribute(other, "aria-disabled") != "true"
    assert (fetched_root / "local" / "pairs" / "brief.toml").read_text() == TEXT


def test_a_name_thats_taken_says_save_replaces_it(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    saved_file(fetched_root, "brief", TEXT)
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    page.fill("#pairs-name", "brief")
    taken = "local/pairs/brief.toml exists. Save replaces it."  # before Save
    assert page.is_visible("#pairs-taken") and page.text_content("#pairs-taken") == taken
    page.fill("#pairs-name", "brief-2")
    assert page.is_hidden("#pairs-taken")
    page.fill("#pairs-name", "a b")  # the name rule, said at Save, nothing sent
    page.fill("#pairs-text", TEXT)
    page.click("#pairs-save")
    rule = "Name the pairs file with letters, digits, - and _ only: its name becomes the vector's."
    page.wait_for_selector(f'#pairs-said:has-text("{rule}")')
    assert sorted(p.name for p in (fetched_root / "local" / "pairs").iterdir()) == ["brief.toml"]


def test_unsaved_text_stays_when_you_leave_and_come_back(clarity, page):  # noqa: F811
    _, redirect, _ = clarity
    chat_on(page, redirect)
    steer(page)
    unfold(page)
    page.fill("#pairs-name", "draft")
    page.fill("#pairs-text", TEXT)
    page.keyboard.press("Escape")  # from the text box
    assert page.is_hidden("#pairs") and page.is_visible("#threadarea")
    steer(page)
    assert page.input_value("#pairs-name") == "draft" and page.input_value("#pairs-text") == TEXT
    assert page.is_visible("#pairs-dirty")


def test_nothing_overflows_at_390_wide(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    for name in ("brief", "a-long-pairs-name-for-warm-replies", "other"):
        saved_file(fetched_root, name, TEXT)
    page.set_viewport_size({"width": 390, "height": 800})
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == TEXT, what="brief's text")
    page.fill("#pairs-text", TEXT + "x")  # Not saved and Discard showing too
    wide = page.evaluate(
        "() => [...document.querySelectorAll('#pairs *')].filter(e => {"
        " const r = e.getBoundingClientRect();"
        " return r.width && (r.left < 0 || r.right > innerWidth + 0.5);"
        " }).map(e => e.id || e.className || e.tagName)"
    )
    assert wide == []
    assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")


# --- what the model reads ---------------------------------------------------------------


@pytest.fixture
def hf_clarity(root, chat_tokenizer):
    """Clarity served on a root with a Transformers chat profile, hf-chat, whose tokenizer
    has a chat template: (origin, the redirect file)."""
    hf_root(root)
    profile(root, extra="ctx_size = 256")
    saved_file(root, "brief", PAIRS)
    backend = FakeBackend([], tokenizer=chat_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    profiles.set_hint_folder(root)
    try:
        yield from served(root, session)
    finally:
        profiles.set_hint_folder(None)


def open_brief(page, redirect) -> None:
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")


def choose(page, name: str) -> None:
    chip = f"[data-action=pairs-profile][data-reads={name}]"
    page.click(chip)
    until(page, lambda: page.get_attribute(chip, "aria-pressed") == "true", what=f"{name} chosen")


def sides(page, row: int) -> list[dict]:
    return page.eval_on_selector_all(
        f".pairs-row:nth-of-type({row}) .pairs-side",
        "a => a.map(e => { const r = e.getBoundingClientRect();"
        " return { top: r.top, bottom: r.bottom, left: r.left }; })",
    )


def test_choose_a_profile_and_read_each_pair(hf_clarity, page):  # noqa: F811
    _, redirect = hf_clarity
    page.set_viewport_size({"width": 1440, "height": 900})
    open_brief(page, redirect)
    check = "Pairs: 2 system pairs × 2 messages × 2 openings."  # the file's check under the box
    assert page.is_visible(f'#pairs-check :text-is("{check}")')
    choose(page, "hf-chat")
    assert page.evaluate("document.activeElement.dataset.reads") == "hf-chat"
    each = "Each pair, as hf-chat would send it (each prompt is read at its last token):"
    assert page.is_visible(f':text-is("{each}")')
    assert page.locator(".pairs-row").count() == 8
    opened = page.eval_on_selector_all(".pairs-row", "a => a.map(e => e.open)")
    assert opened == [True] + [False] * 7  # the first open
    page.click(".pairs-row:nth-of-type(2) > summary")
    assert page.evaluate("document.querySelectorAll('.pairs-row')[1].open")
    positive, negative = sides(page, 2)
    assert (
        positive["top"] == negative["top"] and negative["left"] > positive["left"]
    )  # side by side, 1440 px wide
    page.set_viewport_size({"width": 390, "height": 800})
    positive, negative = sides(page, 2)
    assert negative["top"] >= positive["bottom"]  # stacked at 390
    wide = page.evaluate(
        "() => [...document.querySelectorAll('#pairs *')].filter(e => {"
        " const r = e.getBoundingClientRect();"
        " return r.width && (r.left < 0 || r.right > innerWidth + 0.5);"
        " }).map(e => e.id || e.className || e.tagName)"
    )
    assert wide == []


def test_a_chosen_profile_pressed_again_is_unchosen(hf_clarity, page):  # noqa: F811
    """The profile chips are toggles (aria-pressed): pressing the chosen one again chooses
    none, so What the model reads shows no pairs, and the focus stays on the chip."""
    _, redirect = hf_clarity
    open_brief(page, redirect)
    choose(page, "hf-chat")
    assert page.locator(".pairs-row").count() == 8
    chip = "[data-action=pairs-profile][data-reads=hf-chat]"
    page.click(chip)
    until(page, lambda: page.get_attribute(chip, "aria-pressed") == "false", what="unchosen")
    assert page.locator(".pairs-row").count() == 0
    assert page.evaluate("document.activeElement.dataset.reads") == "hf-chat"


def test_the_pairs_at_1440_wide_dont_scroll_in_a_box_of_their_own(hf_clarity, page):  # noqa: F811
    _, redirect = hf_clarity
    page.set_viewport_size({"width": 1440, "height": 900})
    open_brief(page, redirect)
    choose(page, "hf-chat")
    page.eval_on_selector_all(".pairs-row", "a => a.forEach(e => { e.open = true; })")
    inner, shown = page.evaluate(
        "(() => { const e = document.querySelector('.pairs-rows');"
        " return [e.scrollHeight, e.clientHeight]; })()"
    )
    # A Mac hides a box's scrollbar until you scroll it, so its last lines looked cut off.
    assert inner <= shown, f"the pairs scroll inside a box: {inner} px tall, {shown} px shown"


def test_an_edit_says_the_prompts_show_the_saved_file_and_save_changes_them(hf_clarity, page):  # noqa: F811
    _, redirect = hf_clarity
    open_brief(page, redirect)
    choose(page, "hf-chat")
    first = ".pairs-row:nth-of-type(1) .pairs-prompt"
    assert page.locator(first).count() == 2  # its two sides
    assert "Reply plainly." in page.text_content(first)
    saved_line = "What the model reads shows the saved file. Save to see your changes."
    assert page.is_hidden("#pairs-reads-saved")
    page.fill("#pairs-text", PAIRS.replace("Reply plainly.", "Reply simply."))
    assert page.is_visible("#pairs-reads-saved")  # over the prompts while the box is edited
    assert page.text_content("#pairs-reads-saved") == saved_line
    assert "Reply plainly." in page.text_content(first)  # still the saved file
    page.click("#pairs-save")
    page.wait_for_selector('#pairs-said:has-text("Replaced local/pairs/brief.toml.")')
    assert "Reply simply." in page.text_content(first)  # the rows change
    assert page.is_hidden("#pairs-reads-saved")
    chip = "[data-action=pairs-profile][data-reads=hf-chat]"
    assert page.get_attribute(chip, "aria-pressed") == "true"  # still chosen


def test_save_under_a_new_name_writes_that_file_and_the_reads_wait_for_it(hf_clarity, page, root):  # noqa: F811
    """What the model reads shows the saved file, under its saved name, until Save; Save
    writes the box's name and lists it."""
    _, redirect = hf_clarity
    open_brief(page, redirect)
    page.fill("#pairs-name", "simple")
    page.fill("#pairs-text", PAIRS.replace("Reply plainly.", "Reply simply."))
    choose(page, "hf-chat")  # a redraw, with the name changed
    first = ".pairs-row:nth-of-type(1) .pairs-prompt"
    until(page, lambda: page.locator(first).count() == 2, what="brief's prompts")
    assert "Reply plainly." in page.text_content(first), "the reads left the saved file"
    assert page.is_visible("#pairs-reads-saved")
    page.click("#pairs-save")
    page.wait_for_selector('#pairs-said:has-text("Saved as local/pairs/simple.toml.")')
    written = root / "local" / "pairs" / "simple.toml"
    assert written.read_text("utf-8") == PAIRS.replace("Reply plainly.", "Reply simply.")
    assert (root / "local" / "pairs" / "brief.toml").read_text("utf-8") == PAIRS
    assert page.locator("[data-action=pairs-open][data-name=simple]").count() == 1


def test_a_file_that_isnt_toml_shows_its_problem_under_the_box(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    saved_file(fetched_root, "notes", "this isn't TOML\n")
    open_clarity(page, redirect)
    steer(page)
    unfold(page)
    no_make = (
        "Making a vector reads a model on the Transformers backend, and no chat profile here "
        "uses it."
    )
    assert page.is_visible(f'#pairs-own :text("{no_make}")')
    how = page.get_attribute('#pairs-own a:text-is("How to add one")', "href")
    assert how is not None and how.endswith("guides.md#use-the-transformers-backend")
    page.click("[data-action=pairs-open][data-name=notes]")
    until(page, lambda: page.input_value("#pairs-text") == "this isn't TOML\n", what="the text")
    assert page.is_visible("#pairs-check[role=alert]")  # the file's problem, as an alert
    problem = page.text_content("#pairs-check")
    assert problem.startswith("! local/pairs/notes.toml isn't a TOML file: ")
    assert page.locator("[data-action=pairs-profile]").count() == 0


# --- Make. The make's read is stubbed (StubMake):
# CI's browser jobs have no torch. Its reads, ends and files are tested offline.


@pytest.fixture
def make_clarity(root, chat_tokenizer):
    """hf_clarity with a reply to give: (the redirect file, the root, the backend)."""
    hf_root(root)
    profile(root, extra="ctx_size = 256")
    saved_file(root, "brief", PAIRS)
    backend = FakeBackend([" A pear."], tokenizer=chat_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    profiles.set_hint_folder(root)
    try:
        for _, redirect in served(root, session):
            yield redirect, root, backend
    finally:
        profiles.set_hint_folder(None)


def ready_to_make(page) -> None:
    """Steer a model, brief open, hf-chat chosen: Make can run."""
    steer(page)
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")
    choose(page, "hf-chat")


def chatted(page, redirect) -> None:
    chat_on(page, redirect)
    say(page, "Name a fruit.")
    settled(page)


ENDED = "Your chat “Name a fruit.” was ended to load tiny. It's in Chats."


def test_make_with_a_chat_open_ends_it_and_draws_the_readout(
    make_clarity, page, browser_name, monkeypatch
):  # noqa: E501
    redirect, root, _ = make_clarity
    stub = StubMake(root)
    monkeypatch.setattr(maker, "make_vector", stub)
    if browser_name == "chromium":
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    chatted(page, redirect)
    ready_to_make(page)
    # Make's line: what it makes and how it ends
    assert f"{MAKES} {ENDS}" in page.text_content("#pairs-make")
    assert page.text_content("#pairs-make-line") == f"{MAKES} {ENDS}"
    page.click("#pairs-make-button")
    page.wait_for_selector("#pairs-made")  # the readout of what was made
    made = page.text_content("#pairs-made")
    assert "Made local/vectors/brief-hf-chat.gguf from 8 pairs in 1 s" in made
    assert ENDED in made and maker.LEGEND in made and MADE_FACTS in made and PICKER in made
    assert page.locator("#pairs-made tbody tr").count() == 3
    assert page.is_visible("#pairs") and page.is_hidden("#pairs-making")
    assert page.text_content("#pairs-back").strip() == "Back"  # no chat now
    page.click("#pairs-made [data-copy]")
    page.wait_for_selector("#pairs-made .copied:has-text('Copied')")
    if browser_name != "webkit":  # WebKit won't let the test read it back (see test_browser)
        assert page.evaluate("navigator.clipboard.readText()") == stub.snippet
    page.click("#pairs-back")
    assert page.is_visible("#threadarea") and page.locator("#thread .turn").count() == 0
    assert page.is_disabled("#message")  # the first screen: no chat open
    open_drawer(page)
    assert page.is_visible("#drawer .crow:has-text('Name a fruit.')")  # in Chats


@pytest.mark.parametrize("where", ["start", "read"])
def test_stop_during_a_make_writes_nothing(make_clarity, page, monkeypatch, where):
    redirect, root, _ = make_clarity
    stub = StubMake(root, hold=where)
    monkeypatch.setattr(maker, "make_vector", stub)
    open_clarity(page, redirect)
    ready_to_make(page)
    page.click("#pairs-make-button")
    until(page, stub.waiting.is_set, what="the make held")
    assert page.is_visible("#pairs-making") and READING in page.text_content("#pairs-making")
    if where == "read":  # the count moves
        until(page, lambda: page.text_content("#pairs-making-count") == "2 of 16", what="2 of 16")
    page.click("[data-action=pairs-profile][data-reads=hf-chat]", force=True)  # it waits
    assert said(page, "#pairs-making-waits"), "the choice's waits line stayed hidden"
    assert page.text_content("#pairs-making-waits") == "Waits until the vector is made."
    assert page.evaluate("document.getElementById('pairs-text').readOnly")
    page.click("#pairs-stop")
    if where == "start":  # it can't act while the model loads
        assert said(page, "#pairs-stop-note"), "Stop said nothing while the model loads"
        assert page.text_content("#pairs-stop-note") == "Stops once the model has started."
        stub.go.set()
    page.wait_for_selector("#pairs-make-said:has-text('Stopped: no vector was written.')")
    assert page.is_visible("#pairs-make-button") and page.is_hidden("#pairs-making")
    assert not (root / "local" / "vectors" / "brief-hf-chat.gguf").exists()


def test_a_stop_that_lands_after_the_make_says_nothing_was_running(make_clarity, page, monkeypatch):
    """Stop pressed as the make ends: its cancel stops nothing, the vector is made, and the
    make's part says the Stop found nothing running."""
    redirect, root, _ = make_clarity
    stub = StubMake(root, hold="read")
    monkeypatch.setattr(maker, "make_vector", stub)
    said = lands_once_ended(monkeypatch, before=stub.go.set)
    open_clarity(page, redirect)
    ready_to_make(page)
    page.click("#pairs-make-button")
    until(page, stub.waiting.is_set, what="the make held")
    page.click("#pairs-stop")
    until(page, lambda: said, timeout=20, what="the Stop's cancel")
    assert said == [{"cancelled": False, "reason": "Nothing is running."}]
    page.wait_for_selector("#pairs-made")
    page.wait_for_selector("#pairs-make .stop-said", timeout=5_000)
    assert page.text_content("#pairs-make .stop-said") == "Nothing is running."


def test_a_stop_that_lands_after_a_make_the_page_didn_t_send_says_so(
    make_clarity, page, monkeypatch
):
    """Reloaded during a make, so the page didn't send it: its Stop, pressed as the make
    ends, stops nothing, and the make's part says so."""
    redirect, root, _ = make_clarity
    stub = StubMake(root, hold="read")
    monkeypatch.setattr(maker, "make_vector", stub)
    open_clarity(page, redirect)
    ready_to_make(page)
    page.click("#pairs-make-button")
    until(page, stub.waiting.is_set, what="the make held")
    page.reload()
    page.wait_for_selector("#pairs:not([hidden]) #pairs-making:not([hidden])")
    said = lands_once_ended(monkeypatch, before=stub.go.set)
    page.click("#pairs-stop")
    until(page, lambda: said, timeout=20, what="the Stop's cancel")
    assert said == [{"cancelled": False, "reason": "Nothing is running."}]
    page.wait_for_selector("#pairs-made", timeout=20_000)
    page.wait_for_selector("#pairs-make .stop-said", timeout=5_000)
    assert page.text_content("#pairs-make .stop-said") == "Nothing is running."


def test_a_reload_during_a_make_opens_on_it(make_clarity, page, monkeypatch):
    redirect, root, _ = make_clarity
    stub = StubMake(root, hold="read")
    stub.pace = 0.3
    monkeypatch.setattr(maker, "make_vector", stub)
    chatted(page, redirect)
    ready_to_make(page)
    page.click("#pairs-make-button")
    until(page, stub.waiting.is_set, what="the make held")
    page.reload()
    page.wait_for_selector("body[data-page=ready]")
    # the making view, at the read's step
    page.wait_for_selector("#pairs:not([hidden]) #pairs-making:not([hidden])")
    assert READING in page.text_content("#pairs-making")
    assert page.text_content("#pairs-making-count") == ""  # the count from the next step
    assert page.is_visible("#pairs-ended")
    assert page.text_content("#pairs-ended") == ENDED
    assert page.is_hidden("#picker-menu")  # not the first screen's picker over it
    stub.go.set()
    until(
        page,
        lambda: (
            page.text_content("#pairs-making-count").endswith(" of 16")
            or page.is_visible("#pairs-made")
        ),
        what="the next step",
    )
    page.wait_for_selector("#pairs-made")  # drawn once the make ends


def click_waiting(page, selector: str) -> None:
    """Click a control while it waits. Playwright won't click a control that waits without
    force, and a forced click that lands on something else reports nothing, so first check
    the control is what a click at its centre reaches."""
    page.locator(selector).scroll_into_view_if_needed()
    assert page.evaluate(
        """(selector) => {
          const control = document.querySelector(selector);
          const r = control.getBoundingClientRect();
          const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
          return Boolean(hit && control.contains(hit));
        }""",
        selector,
    ), f"{selector} is covered or off screen"
    page.click(selector, force=True)


def test_make_waits_with_unsaved_text_and_while_a_reply_is_written(make_clarity, page, monkeypatch):  # noqa: E501
    redirect, root, backend = make_clarity
    stub = StubMake(root)
    monkeypatch.setattr(maker, "make_vector", stub)
    chat_on(page, redirect)
    ready_to_make(page)
    page.fill("#pairs-text", PAIRS + "# One more line.\n")
    assert page.get_attribute("#pairs-make-button", "aria-disabled") == "true"
    click_waiting(page, "#pairs-make-button")
    assert said(page, "#pairs-make-waits"), "Make's waits line stayed hidden"
    assert page.text_content("#pairs-make-waits") == "Waits until you save or discard your changes."
    assert page.is_hidden("#pairs-making")
    page.click("#pairs-back")
    backend.replies = [" One two three four five six seven eight nine ten eleven twelve."]
    backend.piece_delay = 0.3
    say(page, "Count.")
    page.wait_for_selector("#writing:has-text('two')")
    steer(page)  # the unsaved text, as it was left
    page.fill("#pairs-text", PAIRS)  # saved again
    assert page.get_attribute("#pairs-make-button", "aria-disabled") == "true"
    click_waiting(page, "#pairs-make-button")
    assert page.text_content("#pairs-make-waits") == "Waits until the reply is done."
    assert page.is_hidden("#pairs-making") and not stub.waiting.is_set()


# --- one click -------------------------------------------------------------------------


class StubClick:
    """`steer.click` without torch, which the browser job doesn't install: the real chain's
    shape on the fake backend (tests/test_steer_command.py runs the real one). It drafts as the real
    one does, a new chat on the drafter with the description sent; says each step as it
    begins; saves PAIRS at save; holds at `hold` (a step, or "load" or "maker" while a model
    loads) until `go` or a Stop; ends with `fail`'s sentence at its step; and opens the target
    as the steered chat."""

    def __init__(self, root, hold: str | None = None, fail: tuple[str, str] | None = None):
        self.root, self.hold, self.fail = root, hold, fail
        self.go, self.waiting = threading.Event(), threading.Event()
        self.args: list[str] = []

    def held(self, c, at: str) -> None:
        if self.hold == at:
            self.waiting.set()
            for _ in range(400):
                if self.go.is_set() or c.cancel_event.is_set():
                    break
                time.sleep(0.05)

    def __call__(self, c, args, emit):
        from clarity_chat.commands import _start, named_profile

        self.args.append(args)
        first, _, description = args.strip().partition("\n")
        name, *_, target = words = first.split()
        kept = f"The pairs are saved as local/pairs/{name}.toml."
        stopped = {
            "load": "Stopped while drafting: nothing was saved. The draft chat is in Chats.",
            "make": f"{maker.STOPPED} {kept}",
        }

        def step(at: str, **extra) -> None:
            with c.progress:
                c.step = at
            emit({"event": "steer", "step": at, **extra})

        if len(words) == 3:
            with c.progress:
                c.step = "draft"
            emit({"event": "notice", "text": f"Drafting with {words[1]} in a new chat."})
            self.held(c, "load")  # the drafter loading
            if c.cancel_event.is_set():
                raise ConfigError(stopped["load"])
            started = _start(c, named_profile(c, words[1]), emit)
            step("draft", conversation_id=started["conversation_id"])
            c.call(emit, lambda **kw: c.session.say(description, **kw))
        for at in ("check", "save", "make", "profile", "open"):
            step(at)
            if at == "save":
                saved_file(self.root, name, PAIRS)
            if at == "make":
                self.held(c, "maker")  # the maker loading: no count until it has started
                if not c.cancel_event.is_set():
                    emit({"event": "making", "done": 2, "total": 16})
            self.held(c, at)
            if c.cancel_event.is_set():
                raise ConfigError(stopped.get(at, maker.STOPPED))
            if self.fail and self.fail[0] == at:
                raise ConfigError(self.fail[1])
        opened = _start(c, named_profile(c, target), emit)
        return {
            "name": name,
            "draft": None,
            "pairs": {"path": f"local/pairs/{name}.toml", "count": 8},
            "vector": f"local/vectors/{name}-hf-chat.gguf",
            "record": f"local/vectors/{name}-hf-chat.json",
            "profile": target,
            "conversation_id": opened["conversation_id"],
            "ended": None,
            "readout": [],
            "warnings": [],
            "weights_note": None,
        }


@pytest.fixture
def steer_clarity(make_clarity, monkeypatch):
    """make_clarity with torch said to be there: (the redirect file, the root, the backend,
    a function that puts a StubClick in place of the chain)."""
    from clarity_chat import steer

    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    redirect, root, backend = make_clarity

    def stub(**kw) -> StubClick:
        click = StubClick(root, **kw)
        monkeypatch.setattr(steer, "click", click)
        return click

    yield redirect, root, backend, stub


DESCRIBED = "Plain replies, with no ornament at all."
NAMED = "plain-replies-with-no-ornament"  # its first words, up to 32 characters
NOTICE = "A chat on chat, steered by a vector made from 8 pairs a model wrote for your description."


def described(page) -> None:
    page.fill("#steer-text", DESCRIBED)
    until(page, lambda: page.get_attribute("#steer-go", "aria-disabled") == "false", what="Steer")


def step_states(page) -> list[str]:
    return page.eval_on_selector_all("#steer-steps li", "a => a.map(e => e.dataset.state)")


def test_one_click_runs_its_steps_and_opens_the_steered_chat(steer_clarity, page):  # noqa: F811
    redirect, root, _, stub = steer_clarity
    click = stub(hold="make")
    chatted(page, redirect)
    steer(page)
    # Steer waits until a description is typed
    assert page.get_attribute("#steer-go", "aria-disabled") == "true"
    page.click("#steer-go", force=True)
    assert page.text_content("#steer-waits") == "Describe the behaviour first."
    described(page)
    assert page.text_content("#steer-as") == f"Steers chat as {NAMED}."  # Name, filled
    line = page.text_content("#steer-line")  # what Steer makes, and that it ends the open chat
    assert line.startswith(f"Makes local/pairs/{NAMED}.toml, a vector on hf-chat, and the ")
    assert line.endswith(" It ends your open chat (it stays in Chats).")
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the make held")
    until(page, lambda: step_states(page)[3] == "running", what="the make step")
    assert step_states(page) == ["done"] * 3 + ["running", "waiting", "waiting"]
    assert "2 of 16" in page.text_content("#steer-steps li[data-step=make]")
    ended = "Your chat “Name a fruit.” was ended to load chat. It's in Chats."
    assert page.is_visible("#steer-ended") and page.text_content("#steer-ended") == ended
    assert page.evaluate("document.getElementById('steer-text').readOnly")
    click.go.set()
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")  # the steered chat's notice
    assert page.is_hidden("#pairs") and page.is_visible("#threadarea")
    assert click.args == [f"{NAMED} chat chat\n{DESCRIBED}"]
    page.click("#notice [data-action=steer-read]")  # Read the pairs
    page.wait_for_selector("#pairs:not([hidden]) #pairs-own[open]")
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="the pairs read")
    assert page.input_value("#steer-text") == ""  # fresh
    page.click("#pairs-back")
    open_drawer(page)
    assert page.is_visible("#drawer .crow:has-text('Name a fruit.')")  # the ended chats


def test_name_fills_with_a_name_not_taken(steer_clarity, page):  # noqa: F811
    redirect, _, _, _ = steer_clarity  # make_clarity saved brief
    open_clarity(page, redirect)
    steer(page)
    page.fill("#steer-text", "Brief.")  # names brief, which is taken
    until(page, lambda: page.input_value("#steer-name") == "brief-2", what="Name, past brief")
    assert page.text_content("#steer-as") == "Steers chat as brief-2."


def test_the_choices_stay_when_a_file_is_opened(steer_clarity, page):  # noqa: F811
    redirect, _, _, _ = steer_clarity
    open_clarity(page, redirect)
    steer(page)
    described(page)
    drafter = "[data-action=steer-drafter][data-pick=hf-chat]"
    page.click(drafter)
    until(page, lambda: page.get_attribute(drafter, "aria-pressed") == "true", what="hf-chat")
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")  # the view drawn again
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")
    assert page.get_attribute(drafter, "aria-pressed") == "true", "the drafter chosen was lost"
    assert page.input_value("#steer-text") == DESCRIBED


def test_the_draft_streams_into_its_box(steer_clarity, page):  # noqa: F811
    redirect, _, backend, stub = steer_clarity
    click = stub(hold="check")
    # Within the profile's max_tokens = 16 (the fake's tokens are characters), so the draft is
    # the whole reply, a word at a time.
    backend.replies, backend.piece_delay = ["One two three."], 0.5
    open_clarity(page, redirect)
    steer(page)
    described(page)
    assert page.is_hidden("#steer-draft")
    page.click("#steer-go")
    streaming = """() => document.querySelector("#steer-steps [data-step=draft]").dataset.state
        === "running" && document.getElementById("steer-draft").textContent.startsWith("One")"""
    until(page, lambda: page.evaluate(streaming), what="part of the draft, while it runs")
    until(page, click.waiting.is_set, what="the check held")
    assert page.text_content("#steer-draft") == "One two three."
    click.go.set()
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")


# A drafter that thinks first: gpt-oss's shape, on a made-up tokenizer that holds its markers
# (tests/conftest.py), with room for the whole reply.
HARMONY = "<|channel|>analysis<|message|>{}<|end|><|start|>assistant<|channel|>final<|message|>{}"
THINKER = CHAT_PROFILE.replace("max_tokens = 16", "max_tokens = 64")


@pytest.fixture
def thinking_steer(root, harmony_tokenizer, monkeypatch):
    """steer_clarity on a made-up tokenizer with gpt-oss's markers, and a `thinker` profile to
    draft with: (the redirect file, the root, the backend)."""
    from clarity_chat import steer as steering

    monkeypatch.setattr(steering, "torch_installed", lambda: True)
    hf_root(root)
    profile(root, extra="ctx_size = 256")
    profile(root, "thinker", text=THINKER)
    backend = FakeBackend([], tokenizer=harmony_tokenizer)
    backend.end = "<|return|>"
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: harmony_tokenizer)
    profiles.set_hint_folder(root)
    try:
        for _, redirect in served(root, session):
            yield redirect, root, backend
    finally:
        profiles.set_hint_folder(None)


def test_a_thinking_drafter_s_box_shows_its_draft_not_its_reasoning(
    thinking_steer, page, monkeypatch
):
    """The draft is the reply's answer: the pairs are read from it, so its reasoning, while
    it streams or after, isn't the draft."""
    from clarity_chat import steer as steering

    redirect, root, backend = thinking_steer
    click = StubClick(root, hold="check")
    monkeypatch.setattr(steering, "click", click)
    backend.replies, backend.piece_delay = [HARMONY.format("Hm, plain.", "One two.")], 0.05
    open_clarity(page, redirect)
    steer(page)
    described(page)
    drafter = "[data-action=steer-drafter][data-pick=thinker]"
    page.click(drafter)
    until(page, lambda: page.get_attribute(drafter, "aria-pressed") == "true", what="thinker")
    # Every text the box shows, as it streams.
    page.evaluate("""() => {
        const box = document.getElementById("steer-draft");
        window.drafts = [];
        new MutationObserver(() => drafts.push(box.textContent))
            .observe(box, { childList: true, characterData: true, subtree: true });
    }""")
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the check held")
    shown = page.evaluate("drafts")
    reasoning = [text for text in shown if "Hm" in text]
    assert (page.text_content("#steer-draft"), reasoning) == ("One two.", [])
    click.go.set()
    page.wait_for_selector("#notice .status")


# A draft holding an escape and a text-direction control, each shown as ⟨U+...⟩ so neither
# can change or reorder what the box draws.
CONTROLLED, SHOWN = "One\x1b two\u202e.", "One⟨U+001B⟩ two⟨U+202E⟩."


def held_draft(page, redirect, click, drafter: str | None = None) -> str:
    """What the draft box shows once Steer holds at its check."""
    open_clarity(page, redirect)
    steer(page)
    described(page)
    if drafter:
        picked = f"[data-action=steer-drafter][data-pick={drafter}]"
        page.click(picked)
        until(page, lambda: page.get_attribute(picked, "aria-pressed") == "true", what=drafter)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the check held")
    shown = page.text_content("#steer-draft")
    click.go.set()
    page.wait_for_selector("#notice .status")
    return shown


def test_the_draft_box_shows_control_characters(steer_clarity, page):  # noqa: F811
    redirect, _, backend, stub = steer_clarity
    click = stub(hold="check")
    backend.replies = [CONTROLLED]
    assert held_draft(page, redirect, click) == SHOWN


def test_a_thinking_drafter_s_box_shows_its_answer_s_control_characters(
    thinking_steer, page, monkeypatch
):
    from clarity_chat import steer as steering

    redirect, root, backend = thinking_steer
    click = StubClick(root, hold="check")
    monkeypatch.setattr(steering, "click", click)
    backend.replies = [HARMONY.format("Hm, plain.", CONTROLLED)]
    assert held_draft(page, redirect, click, "thinker") == SHOWN


def test_a_draft_that_fails_the_check_is_drafted_again(steer_clarity, page):  # noqa: F811
    redirect, _, backend, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    click = stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')  # double quotes, for "didn't"
    assert focused(page) == "steer-said"
    assert page.input_value("#steer-text") == DESCRIBED
    calls = len(backend.calls)
    click.fail = None
    page.click("[data-action=steer-again]")  # Draft again
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")
    assert len(backend.calls) == calls + 1  # the regenerated draft
    assert click.args[1] == f"{NAMED} chat"  # the second form, from the reply


def test_a_typed_name_stays_after_a_failure_and_any_change_clears_it(steer_clarity, page):  # noqa: F811, E501
    redirect, _, _, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-change > summary")
    page.fill("#steer-name", "mine")
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    assert page.input_value("#steer-name") == "mine", "Name lost what you typed"
    # Any change clears the failure, whose buttons are for the old click: the description,
    page.fill("#steer-text", DESCRIBED + " Shorter.")
    assert page.locator("#steer-end > *").count() == 0, "a new description left the failure"
    failed_again(page, sentence)
    page.click("#steer-change > summary")  # Name, ...
    page.fill("#steer-name", "mine-too")
    assert page.locator("#steer-end > *").count() == 0, "a new name left the failure"
    failed_again(page, sentence)
    page.click("[data-action=steer-drafter][data-pick=hf-chat]")  # ... or a choice
    until(page, lambda: page.locator("#steer-end > *").count() == 0, what="a choice cleared it")


def test_an_emptied_name_stays_empty_until_you_leave_it(steer_clarity, page):  # noqa: F811
    """Emptying Name to type another doesn't bring the description's name back under your
    typing; it comes back once you leave the field empty. Steer waits while it's empty."""
    redirect, _, _, _ = steer_clarity
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-change > summary")
    page.click("#steer-name")
    page.keyboard.press("ControlOrMeta+a")
    page.keyboard.press("Delete")
    assert page.input_value("#steer-name") == "", "the description's name came back at once"
    assert page.get_attribute("#steer-go", "aria-disabled") == "true", "Steer, with no name"
    page.keyboard.type("x")
    assert page.input_value("#steer-name") == "x", "the typing went after the description's name"
    page.keyboard.press("Backspace")
    page.locator("#steer-name").blur()
    until(page, lambda: page.input_value("#steer-name") == NAMED, what="Name, filled on leaving")


def test_a_typed_name_stays_after_a_reload_while_the_failure_shows(steer_clarity, page):  # noqa: F811, E501
    redirect, _, _, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-change > summary")
    page.fill("#steer-name", "mine")
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    page.reload()
    page.wait_for_selector("body[data-page=ready]")
    steer(page)
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    assert page.input_value("#steer-name") == "mine", "a reload put the description's name back"
    assert page.text_content("#steer-as") == "Steers chat as mine."


def test_an_automatic_name_stays_beside_its_failure_then_follows_a_change(steer_clarity, page):  # noqa: F811, E501
    """A make that fails leaves local/pairs/NAME.toml, which takes NAME; Make the vector and
    open the chat makes NAME, so Name shows NAME until a change clears the failure."""
    redirect, _, _, stub = steer_clarity
    sentence = "Made up: the make failed."
    stub(fail=("make", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    assert page.locator("[data-action=steer-remake]").count() == 1
    assert page.input_value("#steer-name") == NAMED, "Name moved past the name the button makes"
    page.fill("#steer-text", DESCRIBED + " Again.")  # the same first words, now taken
    until(page, lambda: page.input_value("#steer-name") == f"{NAMED}-2", what="Name, past it")


def test_a_change_after_a_failure_survives_the_next_redraw(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    page.fill("#steer-text", "Short replies.")
    until(page, lambda: page.input_value("#steer-name") == "short-replies", what="Name follows")
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")  # the view drawn again
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")
    assert page.input_value("#steer-text") == "Short replies.", "the redraw undid the change"
    assert page.input_value("#steer-name") == "short-replies"
    assert page.locator("#steer-end > *").count() == 0, "the old click's failure came back"


def failed_again(page, sentence: str) -> None:
    until(page, lambda: page.get_attribute("#steer-go", "aria-disabled") == "false", what="Steer")
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')


def test_a_name_that_breaks_the_rule_opens_change(steer_clarity, page):  # noqa: F811
    redirect, _, _, _ = steer_clarity
    open_clarity(page, redirect)
    steer(page)
    page.fill("#steer-text", "¿¡!")  # no letters or digits: Name fills with nothing
    page.click("#steer-go", force=True)
    assert page.text_content("#steer-waits") == maker.NAME_RULE
    assert page.evaluate("document.getElementById('steer-change').open"), "Name is folded away"
    assert page.is_visible("#steer-name")


def test_stop_in_the_make_then_make_the_vector_and_open_the_chat(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    click = stub(hold="make")
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the make held")
    page.click("#steer-stop")
    page.wait_for_selector(
        "#steer-said:has-text('Stopped: no vector was written.')"
    )  # a Stop during the make writes no vector
    click.hold = None
    page.click("[data-action=steer-remake]")
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")
    assert click.args[1] == f"{NAMED} chat"


def test_a_stop_that_lands_after_the_click_says_nothing_was_running(
    steer_clarity, page, monkeypatch
):  # noqa: F811
    """Stop pressed as the click ends: its cancel stops nothing, the steered chat opens,
    and its notice says the Stop found nothing running."""
    redirect, _, _, stub = steer_clarity
    click = stub(hold="make")
    said = lands_once_ended(monkeypatch, before=click.go.set)
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the make held")
    page.click("#steer-stop")
    until(page, lambda: said, timeout=20, what="the Stop's cancel")
    assert said == [{"cancelled": False, "reason": "Nothing is running."}]
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")
    until(page, lambda: "Nothing is running." in page.inner_text("#notice"), what="the Stop's line")


def test_stop_while_the_drafter_loads_says_when_it_acts(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    click = stub(hold="load")
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the drafter loading")
    page.click("#steer-stop")
    assert said(page, "#steer-stop-note"), "Stop said nothing while the drafter loads"
    assert page.text_content("#steer-stop-note") == "Stops once the model has started."
    page.wait_for_selector("#steer-said:has-text('Stopped while drafting')")


def test_stop_while_the_maker_loads_says_when_it_acts(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    click = stub(hold="maker")
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the maker loading")
    until(page, lambda: step_states(page)[3] == "running", what="the make step")
    page.click("#steer-stop")
    assert said(page, "#steer-stop-note"), "Stop said nothing while the maker loads"
    assert page.text_content("#steer-stop-note") == "Stops once the model has started."
    page.wait_for_selector("#steer-said:has-text('Stopped: no vector was written.')")


def test_stop_during_draft_again_says_it_stopped_drafting(steer_clarity, page):  # noqa: F811
    redirect, _, backend, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    click = stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    backend.replies, backend.piece_delay = ["One two three."], 0.5  # within max_tokens
    page.click("[data-action=steer-again]")
    written = 'document.getElementById("steer-draft").textContent.startsWith("One")'
    until(page, lambda: page.evaluate(written), what="the draft, written again")
    page.click("#steer-stop")
    assert not said(page, "#steer-stop-note"), "Stop waits for a model that has started"
    stopped = "Stopped while drafting: nothing was saved. The draft chat is in Chats."
    until(
        page,
        lambda: page.is_visible("#steer-end") and stopped in page.text_content("#steer-end"),
        what="the stopped sentence, not a check of the stopped draft",
    )
    assert len(click.args) == 1, "a /steer was sent after the Stop"


def test_draft_again_cancelled_from_elsewhere_ends_as_a_stop(steer_clarity, page):  # noqa: F811
    """A cancel the page didn't send (another tab, or the terminal) ends Draft again's reply
    as Stop would: the chain isn't run on a draft that was cut short."""
    redirect, _, backend, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    click = stub(fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    backend.replies, backend.piece_delay = ["One two three."], 0.5  # within max_tokens
    page.click("[data-action=steer-again]")
    written = 'document.getElementById("steer-draft").textContent.startsWith("One")'
    until(page, lambda: page.evaluate(written), what="the draft, written again")
    page.evaluate("clarity.command('cancel').then(() => null)")  # not the page's Stop
    stopped = "Stopped while drafting: nothing was saved. The draft chat is in Chats."
    until(
        page,
        lambda: page.is_visible("#steer-end") and stopped in page.text_content("#steer-end"),
        what="the stopped sentence, not a check of the cut-short draft",
    )
    assert len(click.args) == 1, "a /steer was sent after the cancel"


def test_escape_during_a_chain_says_how_it_ended(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    click = stub(hold="make")
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the make held")
    page.keyboard.press("Escape")  # from Stop: the view closes, the chain runs on
    assert page.is_hidden("#pairs") and page.is_visible("#threadarea")
    click.go.set()
    # the same notice as with the view open
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")
    failed = "Made up: the profile step failed."
    click.fail, click.hold = ("profile", failed), "check"
    click.go.clear()
    click.waiting.clear()
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the check held")
    page.keyboard.press("Escape")
    click.go.set()
    until(
        page,
        lambda: failed in (page.text_content("#notice") or ""),
        what="the failure said, with the view closed",
    )
    assert page.locator("#notice [role=alert]").count() == 1


def test_a_failed_draft_with_the_view_closed_says_where_the_draft_is(steer_clarity, page):  # noqa: F811, E501
    """The notice says the draft is in the open chat, and nothing of the view's buttons,
    which aren't on screen."""
    redirect, _, _, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    click = stub(hold="check", fail=("check", sentence))
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the check held")
    page.keyboard.press("Escape")
    assert page.is_hidden("#pairs")
    click.go.set()
    page.wait_for_selector("#notice [role=alert]")
    assert page.text_content("#notice [role=alert]") == (
        f"! {sentence} The draft is the last reply in your open chat."
    )


def test_a_reload_mid_chain_opens_on_its_steps(steer_clarity, page):  # noqa: F811
    redirect, _, _, stub = steer_clarity
    click = stub(hold="make")
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-go")
    until(page, click.waiting.is_set, what="the make held")
    page.reload()
    page.wait_for_selector("body[data-page=ready]")
    page.wait_for_selector("#pairs:not([hidden]) #steer-run:not([hidden])")
    assert step_states(page) == ["done"] * 3 + ["running", "waiting", "waiting"]
    assert page.input_value("#steer-text") == DESCRIBED
    click.go.set()
    page.wait_for_selector(f"#notice .status:has-text('{NOTICE}')")


def test_everything_missing_wraps_at_390_and_steer_waits(steer_clarity, page, monkeypatch):  # noqa: F811
    from clarity_chat import steer as steering

    redirect, _, _, _ = steer_clarity
    monkeypatch.setattr(steering, "torch_installed", lambda: False)
    page.set_viewport_size({"width": 390, "height": 800})
    open_clarity(page, redirect)
    steer(page)
    page.wait_for_selector("#steer-missing .steer-cmd")  # the missing setup's commands
    page.fill("#steer-text", DESCRIBED)
    page.click("#steer-go", force=True)
    assert page.text_content("#steer-waits") == "Waits until what’s listed is set up."
    page.click("#steer-change > summary")
    wide = page.evaluate(
        "() => [...document.querySelectorAll('#steer *')].filter(e => {"
        " const r = e.getBoundingClientRect();"
        " return r.width && (r.left < 0 || r.right > innerWidth + 0.5);"
        " }).map(e => e.id || e.className || e.tagName)"
    )
    assert wide == []
    assert page.evaluate("document.scrollingElement.scrollWidth <= innerWidth")


def test_a_waits_line_describes_its_control_only_while_it_waits(steer_clarity, page):  # noqa: F811
    redirect, _, _, _ = steer_clarity
    open_clarity(page, redirect)
    steer(page)
    assert page.get_attribute("#steer-go", "aria-describedby") == "steer-waits"
    described(page)
    assert page.get_attribute("#steer-go", "aria-describedby") is None, (
        "Steer runs, but a reason was read"
    )
    assert page.text_content("#steer-waits") == ""
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")
    choose(page, "hf-chat")
    for control, line in (
        ("#pairs-save", "#pairs-save-waits"),
        ("#pairs-make-button", "#pairs-make-waits"),
    ):
        assert page.get_attribute(control, "aria-describedby") is None, (
            f"{control} runs, but a reason was read"
        )
        assert page.text_content(line) == "", f"{line} holds a reason that doesn't apply"
    opener = "[data-action=pairs-open][data-name=brief]"
    assert page.get_attribute(opener, "aria-describedby") is None
    assert page.text_content("#pairs-open-waits") == "", (
        "Open's reason is in the tree while it runs"
    )
    page.fill("#pairs-text", PAIRS + "# One more line.\n")
    assert page.get_attribute(opener, "aria-describedby") == "pairs-open-waits"
    assert page.text_content("#pairs-open-waits") == "Waits until you save or discard your changes."
    assert page.get_attribute("#pairs-make-button", "aria-describedby") == "pairs-make-waits"
    page.fill("#pairs-name", "")
    assert page.get_attribute("#pairs-save", "aria-describedby") == "pairs-save-waits"
    assert page.text_content("#pairs-save-waits") == "Waits until the pairs have a name and a text."


def test_steer_a_model_opens_during_a_reply_and_its_buttons_wait(steer_clarity, page):  # noqa: F811
    redirect, _, backend, _ = steer_clarity
    chatted(page, redirect)
    backend.replies = ["a b c d e f g h"]
    backend.gate = threading.Event()  # the reply holds after "a " until the checks are done
    try:
        during_a_reply(page)
    finally:
        backend.gate.set()


def during_a_reply(page) -> None:
    say(page, "Count.")
    page.wait_for_selector("#writing:has-text('a')")
    page.click("#clarity-button")
    page.click("#clarity-menu [data-action=steer]")
    opened = "document.getElementById('pairs')?.hidden === false"
    until(page, lambda: page.evaluate(opened), timeout=3, what="the view, before the reply ends")
    page.fill("#steer-text", DESCRIBED)
    assert page.get_attribute("#steer-go", "aria-disabled") == "true"
    page.click("#steer-go", force=True)
    assert page.text_content("#steer-waits") == "Waits until the reply is done."
    unfold(page)
    page.click("[data-action=pairs-open][data-name=brief]")
    until(page, lambda: page.input_value("#pairs-text") == PAIRS, what="brief's text")
    choose(page, "hf-chat")
    for control, line in (
        ("#pairs-save", "#pairs-save-waits"),
        ("#pairs-make-button", "#pairs-make-waits"),
    ):
        assert page.get_attribute(control, "aria-disabled") == "true", (
            f"{control} runs during a reply"
        )
        page.click(control, force=True)
        assert page.text_content(line) == "Waits until the reply is done."
    # The view hides the thread, #writing with it, so the page's state says the reply runs.
    running = page.evaluate("clarity.state?.running?.command")
    assert running == "say", f"the reply ended before the checks did (running: {running})"


def test_steer_waits_when_name_names_a_saved_pairs_file(steer_clarity, page):  # noqa: F811
    redirect, _, _, _ = steer_clarity  # make_clarity saved brief
    open_clarity(page, redirect)
    steer(page)
    described(page)
    page.click("#steer-change > summary")
    page.fill("#steer-name", "brief")
    assert page.get_attribute("#steer-go", "aria-disabled") == "true", (
        "Steer runs on a saved file's name"
    )
    page.click("#steer-go", force=True)
    taken = "local/pairs/brief.toml exists. Choose another name: one click never replaces a file."
    assert page.text_content("#steer-waits") == taken


WHERE = (
    "The draft is the last reply in your open chat: Back to the chat shows it. To fix it "
    "yourself, copy it into “Write or edit pairs yourself” below, then save it, and use Make "
    "under it."
)


def test_a_failed_draft_says_where_it_is_and_back_shows_it(steer_clarity, page):  # noqa: F811
    redirect, _, backend, stub = steer_clarity
    sentence = "The draft didn't pass the check, so nothing was made: made up."
    stub(fail=("check", sentence))
    backend.replies = [" A draft."]
    page.set_viewport_size({"width": 1440, "height": 900})
    open_clarity(page, redirect)
    steer(page)
    page.fill("#steer-text", " ".join([DESCRIBED] * 80))  # its message is taller than the thread
    until(page, lambda: page.get_attribute("#steer-go", "aria-disabled") == "false", what="Steer")
    page.click("#steer-go")
    page.wait_for_selector(f'#steer-said:has-text("{sentence}")')
    where = page.evaluate("document.getElementById('steer-where')?.textContent")
    assert where == WHERE, "the failure doesn't say where the draft is"
    page.click("#pairs-back")
    seen = page.evaluate(
        "(() => { const r = document.querySelector('#thread .reply.last').getBoundingClientRect();"
        " const a = document.getElementById('threadarea').getBoundingClientRect();"
        " return r.top >= a.top && r.top < a.bottom; })()"
    )
    assert seen, "Back to the chat left the draft below the fold"
