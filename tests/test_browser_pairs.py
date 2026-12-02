"""Steer a model's pairs editor (v0.4.9 P1; decisions 14 and 22, states 33 to 38, 48 and
49), in a real browser: the view opens from the Clarity menu in the thread's place, with a
chat open or none; Save writes the file and the Open list holds it after a reload; Discard;
a name that's taken; Back and Escape return with the focus where it was and the unsaved
text kept; and nothing overflows at 390 wide. P2 (decision 2, states 37 and 39 to 41): the
file's check under the box; What the model reads for a chosen profile, its rows opening to
the two prompts side by side, stacked at 390; the line over them while the box is edited;
and the prompts after Save.
"""

from __future__ import annotations

import pytest

from clarity_chat import maker, profiles
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    chat_on,
    clarity,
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
    """The Clarity menu's "Steer a model" (state 34), and its view drawn."""
    page.click("#clarity-button")
    page.click("#clarity-menu [data-action=steer]")
    page.wait_for_selector("#pairs:not([hidden]) #pairs-back")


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
    assert order[:3] == ["New chat", "Chats", "Steer a model"]  # state 34: after Chats
    steer(page)
    assert page.text_content("#pairs h2") == "Steer a model"
    assert page.is_hidden("#threadarea") and page.is_hidden("#cpwrap")
    assert page.text_content("#pairs-back").strip() == "Back"  # no chat (state 48)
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
    assert page.get_attribute("#pairs-save", "aria-disabled") == "true"  # state 35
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
    page.click("[data-action=pairs-open][data-name=brief]")  # state 36: opens and fills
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
    assert page.is_visible("#pairs-discard")  # state 37
    other = "[data-action=pairs-open][data-name=other]"
    assert page.get_attribute(other, "aria-disabled") == "true"
    page.click(other, force=True)  # waits, and says why; Playwright waits on aria-disabled
    assert page.is_visible("#pairs-open-waits")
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
    taken = "local/pairs/brief.toml exists. Save replaces it."  # state 38, before Save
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


# --- P2: what the model reads -----------------------------------------------------------------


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
    check = "Pairs: 2 system pairs × 2 messages × 2 openings."  # state 39
    assert page.is_visible(f'#pairs-check :text-is("{check}")')
    choose(page, "hf-chat")
    assert page.evaluate("document.activeElement.dataset.reads") == "hf-chat"
    each = "Each pair, as hf-chat would send it (each prompt is read at its last token):"
    assert page.is_visible(f':text-is("{each}")')  # state 41
    assert page.locator(".pairs-row").count() == 8
    opened = page.eval_on_selector_all(".pairs-row", "a => a.map(e => e.open)")
    assert opened == [True] + [False] * 7  # the first open
    page.click(".pairs-row:nth-of-type(2) > summary")
    assert page.evaluate("document.querySelectorAll('.pairs-row')[1].open")
    positive, negative = sides(page, 2)
    assert positive["top"] == negative["top"] and negative["left"] > positive["left"]  # 1440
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
    assert page.is_visible("#pairs-reads-saved")  # state 37, over the prompts
    assert page.text_content("#pairs-reads-saved") == saved_line
    assert "Reply plainly." in page.text_content(first)  # still the saved file
    page.click("#pairs-save")
    page.wait_for_selector('#pairs-said:has-text("Replaced local/pairs/brief.toml.")')
    assert "Reply simply." in page.text_content(first)  # the rows change
    assert page.is_hidden("#pairs-reads-saved")
    chip = "[data-action=pairs-profile][data-reads=hf-chat]"
    assert page.get_attribute(chip, "aria-pressed") == "true"  # still chosen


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
    assert page.is_visible(f'#pairs-own :text("{no_make}")')  # state 40, under the lead
    how = page.get_attribute('#pairs-own a:text-is("How to add one")', "href")
    assert how is not None and how.endswith("guides.md#use-the-transformers-backend")
    page.click("[data-action=pairs-open][data-name=notes]")
    until(page, lambda: page.input_value("#pairs-text") == "this isn't TOML\n", what="the text")
    assert page.is_visible("#pairs-check[role=alert]")  # state 39's problem
    problem = page.text_content("#pairs-check")
    assert problem.startswith("! local/pairs/notes.toml isn't a TOML file: ")
    assert page.locator("[data-action=pairs-profile]").count() == 0


# --- P3: Make (decisions 8 to 10, states 42 to 47). The make's read is stubbed (StubMake):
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
    """Steer a model, brief open, hf-chat chosen: Make can run (state 42)."""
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
    assert f"{MAKES} {ENDS}" in page.text_content("#pairs-make")  # state 42
    assert page.text_content("#pairs-make-line") == f"{MAKES} {ENDS}"
    page.click("#pairs-make-button")
    page.wait_for_selector("#pairs-made")  # state 45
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
    assert page.is_visible("#pairs-making-waits")
    assert page.text_content("#pairs-making-waits") == "Waits until the vector is made."
    assert page.evaluate("document.getElementById('pairs-text').readOnly")
    page.click("#pairs-stop")
    if where == "start":  # decision 10: it can't act while the model loads
        assert page.is_visible("#pairs-stop-note")
        assert page.text_content("#pairs-stop-note") == "Stops once the model has started."
        stub.go.set()
    page.wait_for_selector("#pairs-make-said:has-text('Stopped: no vector was written.')")
    assert page.is_visible("#pairs-make-button") and page.is_hidden("#pairs-making")
    assert not (root / "local" / "vectors" / "brief-hf-chat.gguf").exists()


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
    page.wait_for_selector("#pairs:not([hidden]) #pairs-making:not([hidden])")  # state 47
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


def test_make_waits_with_unsaved_text_and_while_a_reply_is_written(make_clarity, page, monkeypatch):  # noqa: E501
    redirect, root, backend = make_clarity
    stub = StubMake(root)
    monkeypatch.setattr(maker, "make_vector", stub)
    chat_on(page, redirect)
    ready_to_make(page)
    page.fill("#pairs-text", PAIRS + "# One more line.\n")
    assert page.get_attribute("#pairs-make-button", "aria-disabled") == "true"
    page.click("#pairs-make-button", force=True)
    assert page.is_visible("#pairs-make-waits")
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
    page.click("#pairs-make-button", force=True)
    assert page.text_content("#pairs-make-waits") == "Waits until the reply is done."
    assert page.is_hidden("#pairs-making") and not stub.waiting.is_set()
