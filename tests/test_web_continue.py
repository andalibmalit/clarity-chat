"""Continue and the prefill on the page, offline: Edit on the last reply, the part you wrote
shaded, the line above the message box, and Details' prefill piece. The words are made up.
"""

from __future__ import annotations

import html
import re
import threading
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command, wait_until, writing
from tests.test_web_details import details, fake_logprobs
from tests.test_web_reasoning import HARMONY, chat_with, reply_li, served
from tests.test_web_shell import get_view

STATIC = Path(web.__file__).parent / "web_static"
YOU_WROTE = '<span class="you-wrote" title="You wrote this part">'
KEPT = '<span class="you-wrote" title="Kept from the reply you edited">'


@pytest.fixture
def chat(fetched_root, tiny_tokenizer):
    """A chat on the text profile, served in process: (client, session)."""
    backend = FakeBackend([" Hello!", " Again.", " More."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "text")
        yield client, session


def result(client, name, args=""):
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def thread(client) -> str:
    return html.unescape(get_view(client, "thread"))


# --- Edit on the last reply


def test_the_last_reply_s_edit_opens_a_box_with_its_answer(chat):
    client, _ = chat
    result(client, "say", "Hi")
    li = reply_li(get_view(client, "thread"))
    assert '<button type="button" class="wbtn" data-action="reply-edit">' in li
    box = re.search(r"<form [^>]*data-continue[^>]*hidden>.*?</form>", li, re.S)
    assert box, li
    form = box.group(0)
    assert ">Editing the reply</label>" in form
    assert re.search(r'<textarea id="continue-text"[^>]*> Hello!</textarea>', form)
    assert 'data-action="reply-edit-cancel">Cancel</button>' in form
    assert '<button type="submit" class="btn pri">Continue</button>' in form


def test_edit_is_on_the_last_reply_only(chat):
    client, _ = chat
    result(client, "say", "Hi")
    result(client, "say", "Again")
    fragment = get_view(client, "thread")
    assert fragment.count('data-action="reply-edit"') == 1
    assert fragment.count("data-continue") == 1
    assert 'data-action="reply-edit"' in reply_li(fragment, -1)


def test_edit_is_not_on_a_reply_with_no_answer(fetched_root, harmony_tokenizer):
    """Continue edits the answer: a reply that stopped before its answer has none."""
    reply = HARMONY.format(reasoning="Made-up reasoning.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply]) as client:
        chat_with(client, max_tokens=40)
        result(client, "say", "Hello")
        assert result(client, "state")["turns"][-1]["text"] == ""
        li = reply_li(get_view(client, "thread"))
    assert 'data-action="regen"' in li  # the toolbar is there
    assert 'data-action="reply-edit"' not in li and "data-continue" not in li


def test_while_a_reply_is_written_the_reply_s_edit_isn_t_drawn(chat):
    client, session = chat
    result(client, "say", "Hi")
    session.backend.replies, session.backend.piece_delay = [" A slow reply"], 1.0
    worker = threading.Thread(target=lambda: command(client, "say", "Again"))
    worker.start()
    wait_until(lambda: writing(client))
    try:
        fragment = thread(client)
    finally:
        worker.join(10)
    assert 'data-action="reply-edit"' not in fragment and "data-continue" not in fragment


def test_the_page_writes_continue_as_it_writes_the_other_replies():
    """The reply commands the page sends and waits on as replies: Continue among them (its
    writing line, Stop, and the box back on a failure)."""
    code = (STATIC / "app.js").read_text(encoding="utf-8")
    found = re.search(r"const WRITES = new Set\(\[([^\]]*)\]\)", code)
    page = set(re.findall(r'"(\w+)"', found.group(1))) if found else set()
    assert page == web.REPLY_COMMANDS - {"replay", "sweep"}


# --- the part you wrote, shaded


def test_a_prefilled_reply_shades_the_part_you_wrote(chat):
    client, _ = chat
    result(client, "set", 'prefill "He said"')
    result(client, "say", "Hi")
    turn = result(client, "state")["turns"][-1]
    assert turn["text"] == "He said Hello!"
    li = reply_li(get_view(client, "thread"))
    assert f'<div class="msg">{YOU_WROTE}He said</span> Hello!</div>' in li
    # Copy gives the reply as written, without the markup.
    assert "data-text='\"He said Hello!\"'" in li


def test_a_reply_without_a_prefill_has_no_shading(chat):
    client, _ = chat
    result(client, "say", "Hi")
    assert "you-wrote" not in get_view(client, "thread")


def test_continue_shades_your_text_and_the_reasoning_it_kept(fetched_root, harmony_tokenizer):
    reply = HARMONY.format(reasoning="Made-up reasoning.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply, " on."]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        first = result(client, "state")["turns"][-1]
        result(client, "continue", "He climbs")
        turn = result(client, "state")["turns"][-1]
        li = reply_li(get_view(client, "thread"))
    assert turn.get("continues") == first["turn_id"]
    assert f'<div class="rsn">{KEPT}Made-up reasoning.</span></div>' in li
    assert f'<div class="msg">{YOU_WROTE}He climbs</span> on.</div>' in li


def test_history_and_compare_name_the_reply_continue_edited(chat):
    client, _ = chat
    result(client, "say", "Hi")
    first = result(client, "state")["turns"][-1]
    result(client, "continue", "Well,")
    turns = result(client, "history")["turns"]
    assert turns[-1].get("continues") == first["turn_id"]
    assert "continues" not in turns[-2] and "continues" not in first
    replies = result(client, "compare")["replies"]
    assert [r.get("continues") for r in replies] == [None, first["turn_id"]]


def test_compare_cards_shade_the_part_you_wrote(chat):
    client, _ = chat
    result(client, "say", "Hi")
    reply = result(client, "continue", "Well,")["replies"][0]["call"]
    response = client.get(
        "/view/compare", params={"call": reply["call_id"]}, headers={**AUTH, **SAME}
    )
    fragment = html.unescape(response.text)
    assert f"{YOU_WROTE}Well,</span> Again." in fragment


def test_compare_and_the_replies_show_the_end_of_a_long_prefill(chat):
    """A group's prefill is cut to its end, where /continue's text differs, as the terminal
    cuts it; the card still shows the whole reply."""
    from clarity_chat.profiles import written

    client, _ = chat
    result(client, "say", "Hi")
    typed = "Made-up words " * 8 + "and the end"
    reply = result(client, "continue", typed)["replies"][0]["call"]
    for view in ("compare", "replies"):
        response = client.get(
            f"/view/{view}", params={"call": reply["call_id"]}, headers={**AUTH, **SAME}
        )
        fragment = html.unescape(response.text)
        assert written(typed) not in fragment, view
        assert 'and the end"' in fragment, view
        if view == "compare":
            assert f"{YOU_WROTE}{typed}</span>" in fragment


# --- the line above the message box


def test_state_gives_the_chat_s_prefill_as_settings_does(chat):
    client, _ = chat
    assert result(client, "state").get("prefill") == {"value": "", "origin": "default"}
    result(client, "set", 'prefill " Dear"')
    assert result(client, "state").get("prefill") == {
        "value": " Dear",
        "origin": "chat",
        "profile": {"value": "", "origin": "default"},
    }


def test_state_has_no_prefill_before_a_chat(fetched_root, tiny_tokenizer):
    backend = FakeBackend([], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        state = result(client, "state")
    assert "prefill" in state and state["prefill"] is None


def test_the_message_box_has_a_line_for_the_prefill_with_clear():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    line = re.search(r'<div class="starts" id="starts" hidden>.*?</div>', page, re.S)
    assert line, "no prefill line"
    assert "Replies start with:" in line.group(0)
    assert 'id="starts-text"' in line.group(0)
    assert 'data-action="prefill-clear">Clear</button>' in line.group(0)
    assert page.index('id="starts"') < page.index('id="chips"')  # above the chips and the box


# --- Details


def test_details_draws_the_prefill_as_its_own_piece(chat):
    client, _ = chat
    result(client, "set", 'prefill "He said"')
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    text = fragment.split('<pre class="pre" data-pane="text">')[1].split("</pre>")[0]
    assert text.endswith('<mark class="prefill">He said</mark>')
    assert (
        '<span class="sw prefill" aria-hidden="true"></span>The prefill: the start of the reply.'
        in fragment
    )


def test_details_has_no_prefill_key_without_one(chat):
    client, _ = chat
    call = result(client, "say", "Hi")["call"]
    assert "sw prefill" not in details(client, call["call_id"])


def test_probabilities_cover_the_model_s_part_and_say_the_prefill_has_none(chat):
    client, session = chat
    tokenizer = session.tokenizer
    result(client, "set", 'prefill "He said"')
    ids = tokenizer.encode(" Hello!") + [tokenizer.tok.eos_token_id]
    session.backend.logprobs = fake_logprobs(tokenizer, ids)
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    shaded = fragment.split('<div class="msg shaded" hidden>')[1].split("</div>")[0]
    assert shaded.startswith(f"{YOU_WROTE}He said</span><button")
    assert (
        "The prefill has no probabilities: its tokens were part of the prompt, so the model "
        "didn’t choose them."
    ) in fragment


def test_probabilities_without_a_prefill_don_t_mention_one(chat):
    client, session = chat
    tokenizer = session.tokenizer
    session.backend.logprobs = fake_logprobs(tokenizer, tokenizer.encode(" Hello!"))
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    assert "The prefill has no probabilities" not in fragment and "you-wrote" not in fragment


def test_details_settings_show_a_long_prefill_by_its_end(chat):
    """The prompt view shows it whole; the settings list shows where your text is."""
    client, _ = chat
    long = "Once upon a time " * 6 + "the end"
    result(client, "set", f'prefill "{long}"')
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    listed = re.search(r"<dt>prefill</dt><dd>(.*?)</dd>", fragment)
    assert listed, "no prefill row"
    assert listed.group(1).startswith("…") and listed.group(1).endswith('the end"')
    assert len(listed.group(1)) == 50
