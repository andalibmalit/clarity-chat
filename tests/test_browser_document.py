"""Continuation mode's document in a real browser: one running text, your parts shaded and
the model's not, with the spacing kept; an empty Send continues; the model's text streams at
its end; each model part's actions by keyboard and by pointer; Edit on your last part and on
the model's; Details' mark for a part that came back as other tokens; Settings' Stop row;
the picker's tag; and an earlier part's actions fit at 390 px.

Run with `uv run pytest -m browser`. The words are made up.
"""

from __future__ import annotations

import pytest

from tests.test_browser import (  # noqa: F401 - fixtures, used by name
    chat_on,
    clarity,
    say,
    settled,
    until,
)
from tests.test_continuation import write

pytestmark = pytest.mark.browser

PLACEHOLDER = "Add to the document, or send nothing to continue"
RETOKENIZED = "Tokenized differently from the tokens the model wrote."


def turns(page) -> list[dict]:
    return page.evaluate("clarity.command('state')")["result"]["turns"]


def started(page, redirect, root) -> None:
    """A continuation chat, its profile written into the test's folder."""
    write(root, max_tokens=200)
    chat_on(page, redirect, "cont")


def sent(page, text: str, replies: int) -> None:
    """Send `text` and wait for the model's part: `replies` of them in the document."""
    say(page, text)
    until(page, lambda: page.locator("#thread .doc .reply").count() == replies, what="the reply")
    page.wait_for_selector(".doc .reply.last .tb")
    settled(page)


def texts(page) -> list[str]:
    return page.eval_on_selector_all("#thread .doc .msg", "all => all.map(m => m.textContent)")


def opacity(page, selector: str) -> str:
    return page.eval_on_selector(selector, "e => getComputedStyle(e).opacity")


def test_the_thread_is_one_document_with_your_parts_shaded(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    assert page.get_attribute("#message", "placeholder") == PLACEHOLDER
    backend.replies = [" there was"]
    sent(page, "Once  upon\n", 1)
    assert texts(page) == ["Once  upon\n", " there was"]
    assert page.locator(".doc .turn.user .you-wrote").count() == 1
    assert page.locator(".doc .reply .you-wrote").count() == 0
    displays = page.eval_on_selector_all(
        "#thread .doc > li", "all => all.map(li => getComputedStyle(li).display)"
    )
    assert set(displays) == {"inline"}  # one running text, not a list of messages
    shade = page.eval_on_selector(".doc .you-wrote", "e => getComputedStyle(e).backgroundColor")
    plain = page.eval_on_selector(".doc .reply .msg", "e => getComputedStyle(e).backgroundColor")
    assert shade != "rgba(0, 0, 0, 0)" and plain == "rgba(0, 0, 0, 0)"
    # The line break is drawn: the model's part starts on the line after yours.
    yours = page.eval_on_selector(".doc .you-wrote", "e => e.getClientRects()[0].top")
    theirs = page.eval_on_selector(".doc .reply .msg", "e => e.getClientRects()[0].top")
    assert theirs > yours
    assert page.is_hidden("#writing-box")


def test_send_with_an_empty_box_continues(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    backend.replies = [" there was", " more"]
    sent(page, "Once", 1)
    page.fill("#message", "")
    page.click("#send")
    until(page, lambda: page.locator("#thread .doc .reply").count() == 2, what="the second part")
    settled(page)
    assert [turn["text"] for turn in turns(page)] == ["Once", " there was", "", " more"]
    assert texts(page) == ["Once", " there was", "", " more"]


def test_in_a_transcript_the_empty_box_still_doesn_t_send(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    chat_on(page, redirect)  # text mode, which sends a message as chat mode does
    assert page.get_attribute("#message", "placeholder") == "Message"
    backend.replies = [" Hello."]
    page.fill("#message", "")
    page.click("#send")
    page.wait_for_selector("#send-waits:has-text('Type a message to send.')")
    assert turns(page) == []


def test_the_model_s_text_streams_at_the_end_of_the_document(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    backend.replies = [" one two three four five six"]
    backend.piece_delay = 0.3
    say(page, "Once")
    page.wait_for_selector("#doc-writing:has-text('two')")
    last = page.eval_on_selector(
        "#thread .doc > li:last-child", "li => li.querySelector('#doc-writing') !== null"
    )
    assert last and page.is_hidden("#writing-box")
    assert texts(page)[0] == "Once"
    page.wait_for_selector(".doc .reply.last .tb")
    settled(page)
    assert texts(page) == ["Once", " one two three four five six"]
    assert page.locator("#doc-writing").count() == 0


def test_an_earlier_part_s_actions_by_pointer_and_by_keyboard(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    backend.replies = [" there was", " more"]
    sent(page, "Once", 1)
    sent(page, " upon", 2)
    bar = ".doc .reply.early > .tb"
    assert opacity(page, bar) == "0"
    page.hover(".doc .reply.early .msg")  # the pointer shows them
    until(page, lambda: opacity(page, bar) == "1", what="the actions show on hover")
    page.click(f"{bar} [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-pane=text]")
    page.click("#panel [data-action=panel-close]")
    # Focus goes back to Details, so they stay shown until it leaves.
    assert page.evaluate(f"document.activeElement.closest('{bar}') !== null")
    page.mouse.move(0, 0)
    page.focus("#message")
    until(page, lambda: opacity(page, bar) == "0", what="they hide again")
    # By keyboard: Tab reaches the earlier part's actions, and they show while focused.
    page.focus("#message")
    for _ in range(60):
        page.keyboard.press("Shift+Tab")
        inside = page.evaluate(f"document.activeElement.closest('{bar}') !== null")
        if inside:
            break
    assert inside, "Tab never reached the earlier part's actions"
    assert opacity(page, bar) == "1"


def test_both_edit_boxes_keep_a_leading_line_break(clarity, page, fetched_root):  # noqa: F811
    """The HTML parser drops one line break right after <textarea>: each box must keep its
    part's own in its value, as the browser reads it."""
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    backend.replies = ["\nthere was"]
    sent(page, "\nOnce", 1)
    page.hover(".doc .turn.user .msg")
    page.click(".doc .turn.user [data-action=edit]")
    assert page.input_value("#edit-text") == "\nOnce"
    page.click(".doc [data-edit] [data-action=edit-cancel]")
    page.click(".doc .reply.last [data-action=reply-edit]")
    assert page.input_value("#continue-text") == "\nthere was"


def test_edit_on_your_last_part_and_on_the_model_s(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    started(page, redirect, fetched_root)
    backend.replies = [" there was", " again", " and then"]
    sent(page, "Once", 1)
    page.hover(".doc .turn.user .msg")
    page.click(".doc .turn.user [data-action=edit]")
    assert page.input_value("#edit-text") == "Once"
    page.fill("#edit-text", "Twice  ")
    page.click(".doc [data-edit] button[type=submit]")
    until(page, lambda: [t["text"] for t in turns(page)] == ["Twice  ", " again"], what="the edit")
    settled(page)
    # The model's last part: Edit opens it, and Continue makes it part of yours.
    page.click(".doc .reply.last [data-action=reply-edit]")
    assert page.input_value("#continue-text") == " again"
    page.fill("#continue-text", " again, so")
    page.click(".doc [data-continue] button[type=submit]")
    until(page, lambda: [t["text"] for t in turns(page)][-2:] == ["Twice   again, so", " and then"],
          what="the continue")  # fmt: skip
    settled(page)
    # Your last part can be emptied: the model goes on from the part before it.
    backend.replies = [" at last"]
    page.hover(".doc .turn.user .msg")
    page.click(".doc .turn.user [data-action=edit]")
    page.fill("#edit-text", "")
    page.click(".doc [data-edit] button[type=submit]")
    until(
        page,
        lambda: [t["text"] for t in turns(page)][-2:] == ["", " at last"],
        what="an empty edit",
    )


def test_details_marks_a_part_that_came_back_as_other_tokens(
    clarity,  # noqa: F811
    page,
    fetched_root,
    tiny_tokenizer,
    monkeypatch,
):
    _, redirect, backend = clarity
    encode = backend._encode

    def control_mid_reply(text):  # a control token mid-reply, which its text doesn't hold
        if text != " ab cd":
            return encode(text)
        return [*encode(" ab"), tiny_tokenizer.tok.bos_token_id, *encode(" cd")]

    monkeypatch.setattr(backend, "_encode", control_mid_reply)
    started(page, redirect, fetched_root)
    backend.replies = [" ab cd", " ef", " gh"]
    sent(page, "Once", 1)
    sent(page, " upon", 2)
    sent(page, " then", 3)
    page.click(".doc .reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-pane=text] mark.retokenized")
    marks = page.eval_on_selector_all(
        "#panel [data-pane=text] mark.retokenized", "all => all.map(m => m.textContent)"
    )
    assert marks == [" ab cd"]  # " ef" ended on its end token: not marked
    assert page.text_content("#panel .key:has(.sw.retokenized)") == RETOKENIZED
    assert "chat template" not in page.text_content("#panel [data-caption]")


def test_settings_shows_the_stop_row(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    started(page, redirect, fetched_root)
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) .srow[data-setting=stop]", state="attached")
    assert page.text_content("#panel .srow[data-setting=stop] .line") == "Stop strings: none"


def test_the_picker_tags_a_continuation_profile(clarity, page, fetched_root):  # noqa: F811
    _, redirect, _ = clarity
    started(page, redirect, fetched_root)
    page.click("#picker-button")
    page.click("#picker-menu [data-model=tiny]")
    tags = "#picker-menu .pk-screen:not([hidden]) [data-profile=cont] .pk-tags"
    page.wait_for_selector(tags)
    assert "continuation" in page.text_content(tags)


def test_an_earlier_part_s_actions_fit_at_390_px(clarity, page, fetched_root):  # noqa: F811
    _, redirect, backend = clarity
    page.set_viewport_size({"width": 390, "height": 800})
    started(page, redirect, fetched_root)
    backend.replies = [" there was a long way to go before the road ran out", " more"]
    sent(page, "Once upon a time in a far away land", 1)
    sent(page, " and", 2)
    page.focus(".doc .reply.early [data-action=details]")
    box = page.eval_on_selector(
        ".doc .reply.early > .tb", "e => e.getBoundingClientRect().toJSON()"
    )
    area = page.eval_on_selector("#thread", "e => e.getBoundingClientRect().toJSON()")
    assert area["left"] <= box["left"] and box["right"] <= area["right"]
    width = page.eval_on_selector("#threadarea", "e => [e.scrollWidth, e.clientWidth]")
    assert width[0] <= width[1]  # no sideways scroll
