"""The Settings panel's Strength row on llama.cpp, in a real browser. A new
strength starts the model again and the next reply's facts line says so, "Off (0)" runs it
unsteered, a start that fails puts its refusal under the row with the old strength running,
Reset all with Strength and a sampler changed starts the model once, and during a reply the
row waits, so a change applies only after the reply.

The real llama.cpp backend on the fake llama-server (tests/fake_llama.py), as
tests/test_steering_chat.py runs it offline: CI's browser job has no model, so SmolLM2's
restart is `-m live`'s (tests/test_live.py). Each test counts the starts by the scale each
one passed to llama-server. Made-up text only.

Run with `uv run pytest -m browser`.
"""

from __future__ import annotations

import threading

import pytest

from clarity_chat import profiles
from clarity_chat.backends import llama_cpp
from clarity_chat.session import Session
from tests.fake_llama import fake_llama, startup
from tests.test_browser import chat_on, say, served, settled, until
from tests.test_browser_attach import browser_type_launch_args  # noqa: F401
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import backend_on, scales
from tests.test_steering_llama_cpp import model_like

pytestmark = pytest.mark.browser

ROW = "#panel [data-setting=steering_scale]"
FACTS = ".reply.last .facts"


@pytest.fixture
def steered_chat(monkeypatch, root, tiny_tokenizer):
    """Clarity served on the real llama.cpp backend and the fake server, whose tiny model
    is a made-up llama file of width 8 and 4 blocks: (the redirect file, what the fake
    saw). The profile `steered` steers with calm.gguf at ×4.0."""
    steer_root(root)
    model_like(root)
    seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    steered(root, backend="llama.cpp")
    session = Session(root, backend=backend_on(root), tokenizer_loader=lambda r, v: tiny_tokenizer)
    profiles.set_hint_folder(root)
    try:
        for _, redirect in served(root, session):
            yield redirect, seen
    finally:
        profiles.set_hint_folder(None)


def open_settings(page) -> None:
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) [data-setting=steering_scale]")


def steering_fact(page) -> str:
    """The last reply's facts line says its steering first, then any other fact (the fake's
    replies stop at the token limit, which the line says too)."""
    return (page.text_content(f"{FACTS} p") or "").split(" · ")[0]


def reply(page, text: str = "Hi") -> str:
    """Send `text` and return what the new reply's facts line says of its steering."""
    count = page.locator(".reply").count()
    say(page, text)
    until(page, lambda: page.locator(".reply").count() > count, what="the new reply")
    page.wait_for_selector(FACTS)
    settled(page)
    return steering_fact(page)


def strength(page, value: str) -> None:
    """Type a strength into the row's box and press Enter, as a person would."""
    page.fill(f"{ROW} #set-steering_scale", value)
    page.press(f"{ROW} #set-steering_scale", "Enter")


def test_a_new_strength_starts_the_model_again_and_the_reply_says_it(steered_chat, page):
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    assert reply(page) == "steered ×4.0"
    open_settings(page)
    strength(page, "2.0")
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 2.0]
    assert page.text_content(f"{ROW} [data-set=steering_scale]") == "Back to 4.0 (profile)"
    page.keyboard.press("Escape")
    assert reply(page, "Again") == "steered ×2.0"
    assert scales(seen) == [4.0, 2.0]  # the reply started nothing


def test_off_starts_the_model_with_no_vector_and_the_reply_says_not_steered(steered_chat, page):
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    page.click(f"{ROW} [data-set='steering_scale 0']")
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 0.0]
    assert page.locator(f"{ROW} [data-set='steering_scale 0']").count() == 0  # it's off
    page.keyboard.press("Escape")
    assert reply(page) == "not steered"


def test_a_strength_that_cant_start_is_refused_under_the_row(steered_chat, page):
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    seen["cvec"] = "fails"  # the new start's log shows no vector ...
    seen["during_start"] = lambda: seen.update(cvec="loads", during_start=None)  # ... once
    strength(page, "2.0")
    page.wait_for_selector(f"{ROW} .refused:not([hidden])")
    settled(page)
    assert page.is_visible(f"{ROW} .refused")  # still there after the redraws
    assert (page.text_content(f"{ROW} .refused") or "").startswith(
        "llama-server started without the vector: its start log doesn't show"
    )
    assert page.text_content(f"{ROW} .note") == (
        "Not applied: the next reply still uses 4.0 (profile)."
    )
    assert page.text_content(f"{ROW} .tag") == "profile"
    assert page.input_value(f"{ROW} #set-steering_scale") == "4.0", "the box kept the refused value"
    assert scales(seen) == [4.0, 2.0, 4.0], "the old strength wasn't started again"
    page.keyboard.press("Escape")
    assert reply(page) == "steered ×4.0"


def test_reset_all_with_strength_and_a_sampler_changed_starts_the_model_once(steered_chat, page):
    """Reset all is one /set per changed setting, Strength kept, so on
    llama.cpp the model starts again once, for the strength."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    page.fill("#set-temperature", "0.3")
    page.press("#set-temperature", "Enter")
    page.wait_for_selector("#panel [data-setting=temperature] .tag:has-text('chat')")
    strength(page, "2.0")
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 2.0]
    page.click("#panel [data-action=reset-all]")
    page.wait_for_selector(f"{ROW} .tag:has-text('profile')")
    page.wait_for_selector("#panel [data-setting=temperature] .tag:has-text('profile')")
    settled(page)
    assert page.input_value("#set-temperature") == "0.6"
    assert page.input_value("#set-steering_scale") == "4.0"
    assert scales(seen) == [4.0, 2.0, 4.0], "Reset all didn't start the model exactly once"
    page.keyboard.press("Escape")
    assert reply(page) == "steered ×4.0"


def test_a_redraw_while_you_type_a_strength_keeps_what_you_typed(steered_chat, page):
    """A panel redraw (a status event's, say a reply's end) that lands while you type in a
    box keeps the box as you left it: what you typed and where the caret is, so the rest of
    what you type goes where you meant it, and Enter sends that."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    box = f"{ROW} #set-steering_scale"
    page.click(box)
    page.evaluate("document.getElementById('set-steering_scale').select()")
    page.keyboard.type("2")
    page.evaluate("document.querySelector('#panel .body').dataset.before = ''")
    page.evaluate("clarity.refresh()")
    drawn = "document.querySelector('#panel .body')?.dataset.before === undefined"
    until(page, lambda: page.evaluate(drawn), what="the panel drawn again")
    settled(page)  # a /set the redraw sent would have started the model by now
    assert scales(seen) == [4.0], "the redraw sent what you'd typed so far"
    page.keyboard.type(".0")
    typed = page.input_value(box)
    assert typed == "2.0", f"the redraw rewrote what you typed: the box holds {typed}"
    page.keyboard.press("Enter")
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 2.0]


def type_over_the_strength(page, text: str) -> None:
    """Select the strength box's value and type `text` over it, as a person would."""
    page.click(f"{ROW} #set-steering_scale")
    page.evaluate("document.getElementById('set-steering_scale').select()")
    page.keyboard.type(text)


def redraw_the_panel(page) -> None:
    """Redraw the open panel, as a status event does, and wait until the new view lands."""
    page.evaluate("document.querySelector('#panel .body').dataset.before = ''")
    page.evaluate("clarity.refresh()")
    drawn = "document.querySelector('#panel .body')?.dataset.before === undefined"
    until(page, lambda: page.evaluate(drawn), what="the panel drawn again")


def test_enter_after_a_redraw_sends_the_whole_value_you_typed(steered_chat, page):
    """You type the whole new strength, a redraw lands, and you press Enter: the strength
    you typed is sent, as it would be with no redraw between."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    type_over_the_strength(page, "2")
    redraw_the_panel(page)
    settled(page)
    assert scales(seen) == [4.0], "the redraw sent what you'd typed"
    assert page.input_value(f"{ROW} #set-steering_scale") == "2"
    page.keyboard.press("Enter")
    until(page, lambda: len(scales(seen)) > 1, what="a /set from Enter after the redraw")
    settled(page)
    assert scales(seen) == [4.0, 2.0]


def test_a_reply_that_starts_while_you_type_makes_the_box_wait(steered_chat, page, monkeypatch):
    """A reply started meanwhile (from another tab, say) redraws the panel while you type:
    the box keeps what you typed but waits as every row does, and Enter sends nothing."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    gate = threading.Event()
    stream = llama_cpp.httpx.stream

    def held(*args, **kwargs):  # the reply waits here until the test lets it go
        gate.wait(30)
        return stream(*args, **kwargs)

    monkeypatch.setattr(llama_cpp.httpx, "stream", held)
    try:
        type_over_the_strength(page, "2")
        page.evaluate("() => { clarity.command('say', 'Hi'); }")
        page.wait_for_selector("#panel .waits")
        box = f"{ROW} #set-steering_scale"
        assert page.get_attribute(box, "aria-disabled") == "true", "the kept box doesn't wait"
        assert not page.is_editable(box)
        assert page.evaluate("document.activeElement.id") == "set-steering_scale"
        page.keyboard.press("Enter")
        assert scales(seen) == [4.0], "Enter started the model again during the reply"
    finally:
        gate.set()
    page.wait_for_selector("#panel .waits", state="detached", timeout=20_000)
    page.wait_for_selector(FACTS)
    settled(page)
    assert steering_fact(page) == "steered ×4.0"
    assert scales(seen) == [4.0], "a strength typed while the row waited was sent after it"


def test_a_new_value_in_use_while_you_type_replaces_the_box(steered_chat, page):
    """The value in use changes while you type (Reset all or another tab, say): the box
    shows the new value, not your text, and the redraw sends nothing of what you'd typed."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    type_over_the_strength(page, "2")
    page.evaluate("() => { clarity.command('set', 'steering_scale 3.0'); }")
    until(page, lambda: scales(seen) == [4.0, 3.0], what="the model started at 3.0")
    box = f"{ROW} #set-steering_scale"
    settled(page)
    assert page.input_value(box) == "3.0", "the box kept your text over the new value in use"
    assert scales(seen) == [4.0, 3.0]


def test_during_a_reply_strength_waits_and_a_change_applies_after_it(
    steered_chat, page, monkeypatch
):
    """The row waits while a reply is written, as every row does, so the reply runs at the
    strength it started with; the change made after it starts the model again."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    gate = threading.Event()
    stream = llama_cpp.httpx.stream

    def held(*args, **kwargs):  # the reply waits here until the test lets it go
        gate.wait(30)
        return stream(*args, **kwargs)

    monkeypatch.setattr(llama_cpp.httpx, "stream", held)
    try:
        page.evaluate("() => { clarity.command('say', 'Hi'); }")
        page.wait_for_selector("#panel .waits")
        assert page.text_content("#panel .waits") == "Changes wait until this reply is done."
        assert page.get_attribute("#set-steering_scale", "aria-disabled") == "true"
        assert not page.is_editable("#set-steering_scale")
        # Playwright won't click an aria-disabled button, so the click is forced, as a
        # person's would land; the page sends nothing for a control that waits.
        page.click(f"{ROW} [data-set='steering_scale 0']", force=True)
        assert scales(seen) == [4.0], "the model started again during the reply"
    finally:
        gate.set()
    page.wait_for_selector("#panel .waits", state="detached", timeout=20_000)
    page.wait_for_selector(FACTS)
    settled(page)
    assert steering_fact(page) == "steered ×4.0"
    assert scales(seen) == [4.0]
    strength(page, "2.0")
    page.wait_for_selector(f"{ROW} .tag:has-text('chat')")
    settled(page)
    assert scales(seen) == [4.0, 2.0]
    page.keyboard.press("Escape")
    assert reply(page, "Again") == "steered ×2.0"


# --- a box across a redraw: what's selected, Escape, and the typed mark ---


def held_reply(monkeypatch) -> threading.Event:
    """Hold the next reply before its first token until the returned gate is set."""
    gate = threading.Event()
    stream = llama_cpp.httpx.stream

    def held(*args, **kwargs):  # the reply waits here until the test lets it go
        gate.wait(30)
        return stream(*args, **kwargs)

    monkeypatch.setattr(llama_cpp.httpx, "stream", held)
    return gate


def select_the_strength(page) -> None:
    page.click(f"{ROW} #set-steering_scale")
    page.evaluate("document.getElementById('set-steering_scale').select()")


def enter_sends(page, seen) -> None:
    page.keyboard.press("Enter")
    until(page, lambda: len(scales(seen)) > 1, what="a /set from Enter")
    settled(page)


def test_a_selection_made_before_a_redraw_is_typed_over_after_it(steered_chat, page):
    """You select the strength, a redraw lands before you type, and you type 2: it replaces
    what you selected, as with no redraw between, so 2.0 is sent, not 24.0."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    select_the_strength(page)
    redraw_the_panel(page)
    page.keyboard.type("2")
    assert page.input_value(f"{ROW} #set-steering_scale") == "2", "the redraw lost the selection"
    enter_sends(page, seen)
    assert scales(seen) == [4.0, 2.0]


def test_a_selection_made_before_a_reply_is_typed_over_after_it(steered_chat, page, monkeypatch):
    """The same with a reply between: its start and its end redraw the panel, and the box
    you'd selected in still holds the selection when the reply is done."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    gate = held_reply(monkeypatch)
    try:
        select_the_strength(page)
        page.evaluate("() => { clarity.command('say', 'Hi'); }")
        page.wait_for_selector("#panel .waits")
    finally:
        gate.set()
    page.wait_for_selector("#panel .waits", state="detached", timeout=20_000)
    page.wait_for_selector(FACTS)
    settled(page)
    assert page.evaluate("document.activeElement.id") == "set-steering_scale"
    page.keyboard.type("2")
    assert page.input_value(f"{ROW} #set-steering_scale") == "2", "the redraw lost the selection"
    enter_sends(page, seen)
    assert scales(seen) == [4.0, 2.0]


def test_escape_on_a_kept_box_that_waits_raises_no_page_error(steered_chat, page, monkeypatch):
    """You type a strength, a reply starts and the box waits, and Escape closes Settings:
    nothing is sent, and the page raises no error."""
    redirect, seen = steered_chat
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    chat_on(page, redirect, "steered")
    open_settings(page)
    gate = held_reply(monkeypatch)
    try:
        type_over_the_strength(page, "2")
        page.evaluate("() => { clarity.command('say', 'Hi'); }")
        page.wait_for_selector("#panel .waits")
        page.keyboard.press("Escape")
        page.wait_for_selector("#panel", state="hidden")
    finally:
        gate.set()
    page.wait_for_selector(FACTS)
    settled(page)
    assert errors == []
    assert scales(seen) == [4.0]


def test_a_character_typed_and_deleted_after_a_redraw_still_sends_on_enter(steered_chat, page):
    """You type 2, a redraw lands, you type 5 and delete it, and press Enter: 2.0 is sent,
    once. (Firefox and WebKit send no change event for a value that came back.)"""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    type_over_the_strength(page, "2")
    redraw_the_panel(page)
    page.keyboard.type("5")
    page.keyboard.press("Backspace")
    enter_sends(page, seen)
    assert scales(seen) == [4.0, 2.0]


def test_a_click_on_the_message_box_after_a_redraw_sends_what_you_typed(steered_chat, page):
    """Leaving a kept box sends what you'd typed, as Enter does."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    type_over_the_strength(page, "2")
    redraw_the_panel(page)
    page.click("#message")
    until(page, lambda: len(scales(seen)) > 1, what="a /set from leaving the box")
    settled(page)
    assert scales(seen) == [4.0, 2.0]


def test_typing_more_after_a_redraw_then_leaving_starts_the_model_once(steered_chat, page):
    """You type 2, a redraw lands, you type .5 and click away: 2.5 is sent once, though the
    browser's change event and the page's own send could each have sent it."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    type_over_the_strength(page, "2")
    redraw_the_panel(page)
    page.keyboard.type(".5")
    page.click("#panel-title")
    until(page, lambda: len(scales(seen)) > 1, what="a /set from leaving the box")
    settled(page)
    assert scales(seen) == [4.0, 2.5]


# What a failure needs to say about the strength box: whether it's the element selected
# during the reply, still waiting (readonly), or one of two with its ID.
THE_BOX = """() => {
  const box = document.activeElement;
  return {
    focused: box.id,
    kept: box.selectedDuringTheReply === true,
    readOnly: box.readOnly,
    value: box.value,
    attributes: [...box.attributes].map((a) => `${a.name}=${a.value}`),
    withItsId: document.querySelectorAll(`[id="${box.id}"]`).length,
    events: window.boxEvents,
  };
}"""

# Logs, from now on, each key and input event on the focused box (with the value then and
# whether the page cancelled it) and each change the page makes to the panel's nodes.
WATCH_THE_BOX = """() => {
  const log = (window.boxEvents = []);
  const box = document.activeElement;
  for (const type of ["keydown", "beforeinput", "input", "keyup"]) {
    box.addEventListener(type, (event) => {
      log.push(`${type} ${event.key || event.inputType || ""} -> ${box.value}`);
    });
    window.addEventListener(type, (event) => {
      if (event.defaultPrevented) log.push(`${type} cancelled`);
    });
  }
  new MutationObserver((changes) => {
    for (const c of changes) {
      const on = c.target.id || c.target.className;
      log.push(`panel ${c.type} ${c.attributeName || ""} on ${on}`);
    }
  }).observe(document.getElementById("panel"), {
    childList: true, subtree: true, attributes: true
  });
}"""


def typed_after_refocus(page) -> str:
    """Take the focus off the strength box and put it back, then type 2: what the box holds."""
    page.evaluate("() => { const b = document.activeElement; b.blur(); b.focus(); }")
    page.keyboard.type("2")
    return page.input_value(f"{ROW} #set-steering_scale")


def test_a_strength_selected_during_a_reply_is_typed_over_after_it(steered_chat, page, monkeypatch):
    """As a person does it: send a message; while the reply is written, click the strength
    box, which waits, and select its value with the keyboard; the reply ends with a failed
    check on its facts line; type 2 and press Enter. 2.0 is sent, not 24.0."""
    redirect, seen = steered_chat
    chat_on(page, redirect, "steered")
    open_settings(page)
    seen["final"] = lambda final: final.pop("generation_settings")  # a check fails
    box = f"{ROW} #set-steering_scale"
    gate = held_reply(monkeypatch)
    try:
        say(page, "Hi")
        page.wait_for_selector("#panel .waits")
        page.click(box, force=True)  # a person can click a box that waits
        page.keyboard.press("ControlOrMeta+a")
        # A number box doesn't let a script read its selection, so the outcome below is the test.
        assert page.evaluate("document.activeElement.id") == "set-steering_scale"
        page.evaluate("document.activeElement.selectedDuringTheReply = true")
    finally:
        gate.set()
    page.wait_for_selector("#panel .waits", state="detached", timeout=20_000)
    page.wait_for_selector(f"{FACTS} .warn")
    settled(page)
    assert page.evaluate("document.activeElement.id") == "set-steering_scale"
    page.evaluate(WATCH_THE_BOX)
    page.keyboard.type("2")
    typed = page.evaluate("document.activeElement.value")
    settled(page)
    assert page.input_value(box) == "2", (
        f"the reply's end lost the selection; right after the key: {typed};"
        f" {page.evaluate(THE_BOX)}; after blur and focus, typing 2 gives"
        f" {typed_after_refocus(page)}"
    )
    enter_sends(page, seen)
    assert scales(seen) == [4.0, 2.0]
