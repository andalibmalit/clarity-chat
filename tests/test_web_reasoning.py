"""A reply's reasoning on the page, offline: the Reasoning disclosure above the answer, a reply
with no answer, and the facts line's words for a reply the format splits.

The fake backend writes made-up replies in gpt-oss's and Gemma 4's shapes, on made-up
tokenizers that hold each format's markers (tests/conftest.py).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.cli import SHOWN_CONTROLS
from clarity_chat.session import Session
from tests.conftest import TOY_TEMPLATE, build_tokenizer
from tests.fakes import FakeBackend
from tests.test_web import ORIGIN, PORT, SECRET, command
from tests.test_web_shell import get_view

HARMONY = "<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{answer}"  # noqa: E501
ICONS = "".join(  # the summary's: closed, open
    f'<svg class="icon sm" aria-hidden="true"><use href="#i-{name}"></use></svg>'
    for name in ("right", "down")
)
TOOL_CALL = (
    "<|channel|>analysis<|message|>Made-up reasoning.<|end|><|start|>assistant"
    "<|channel|>commentary to=functions.made_up <|constrain|>json<|message|>{}"
)


def served(root, tokenizer, replies: list[str], end: str | None = None):
    backend = FakeBackend(replies, tokenizer=tokenizer)
    backend.end = end
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    return TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN)


def result(client, name, args=""):
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def chat_with(client, max_tokens: int = 400) -> None:
    result(client, "profile", "chat")
    result(client, "set", f"max_tokens {max_tokens}")


def reply_li(fragment: str, k: int = -1) -> str:
    """The k-th reply's markup in the thread, as the server sends it (escaped)."""
    return re.findall(r'<li class="turn assistant reply.*?</li>', fragment, re.S)[k]


def test_a_reply_with_reasoning_has_it_closed_above_its_answer(fetched_root, harmony_tokenizer):
    reply = HARMONY.format(reasoning="Made-up <b>reasoning</b>\x07.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        turn = result(client, "state")["turns"][-1]
        call = result(client, "prompt", turn["call_id"])["call"]
        spans = [s for s in call["output_spans"] if s["kind"] == "reasoning"]
        own = sum(s["tokens"][1] - s["tokens"][0] for s in spans)
        assert 0 < own < len(call["output_ids"])  # its own tokens, not the markers
        assert turn.get("reasoning_tokens") == own
        li = reply_li(get_view(client, "thread"))
    disclosure = (
        f'<details class="reasoning"><summary>{ICONS}Reasoning '
        f'<span class="n">· {own} tokens</span></summary>'
        '<div class="rsn">Made-up &lt;b&gt;reasoning&lt;/b&gt;⟨U+0007⟩.</div></details>'
    )
    assert disclosure in li  # closed: no `open`; the text escaped, its controls shown
    assert li.index(disclosure) < li.index('<div class="msg">Made-up answer.</div>')
    assert 'data-action="copy"' in li  # Copy gives the answer: .msg holds it alone


def test_an_answer_shows_its_controls_and_copy_keeps_it_as_written(
    fetched_root, harmony_tokenizer, tiny_tokenizer
):
    """A reply's answer shows a control as ⟨U+202E⟩, as its reasoning does, so it can't
    reorder the page; Copy gives the answer as the model wrote it. On a thinking model and on
    one with no format."""
    answer = "Made-up\x1b answer\u202e."
    drawn = []
    for tokenizer, reply, profile in (
        (harmony_tokenizer, HARMONY.format(reasoning="Made-up.", answer=answer), "chat"),
        (tiny_tokenizer, " " + answer, "text"),
    ):
        with served(fetched_root, tokenizer, [reply]) as client:
            result(client, "profile", profile)
            result(client, "set", "max_tokens 400")
            result(client, "say", "Hello")
            li = reply_li(get_view(client, "thread"))
        msg = re.search(r'<div class="msg">(.*?)</div>', li, re.S)
        drawn.append((msg and msg.group(1).strip(), copied(li)))
    assert drawn == [
        ("Made-up⟨U+001B⟩ answer⟨U+202E⟩.", [answer]),
        ("Made-up⟨U+001B⟩ answer⟨U+202E⟩.", [" " + answer]),
    ]


def test_an_earlier_reply_s_copy_keeps_its_answer_as_written(fetched_root, harmony_tokenizer):
    first = HARMONY.format(reasoning="Made-up.", answer="Made-up\x1b answer\u202e.")
    second = HARMONY.format(reasoning="Made-up.", answer="Another answer.")
    with served(fetched_root, harmony_tokenizer, [first, second]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        result(client, "say", "Again")
        li = reply_li(get_view(client, "thread"), 0)
    assert copied(li) == ["Made-up\x1b answer\u202e."]  # the earlier reply's Copy icon


def copy_attributes(li: str) -> list[str]:
    """Each Copy button's data-text, as the page's markup writes it."""
    return [v for _, v in re.findall(r'data-action="copy" data-text=(["\'])(.*?)\1', li, re.S)]


def copied(li: str) -> list[str]:
    """What each Copy button gives: its data-text, read and parsed as the page's script does."""
    return [json.loads(as_a_browser_reads(v)) for v in copy_attributes(li)]


def as_a_browser_reads(value: str) -> str:
    """An attribute's value as the page's script gets it: before it reads character
    references, the HTML parser makes CR LF and CR into LF, and a NUL into U+FFFD."""
    return html.unescape(value.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "\ufffd"))


@pytest.mark.parametrize("answer", ["Made-up\r\nanswer\r.", "Made-up\0 answer."], ids=["CR", "NUL"])
def test_copy_keeps_a_carriage_return_and_a_nul(fetched_root, harmony_tokenizer, answer):
    """The HTML parser changes a CR or a NUL in an attribute, so Copy's text goes as JSON,
    which writes both as escapes the parser leaves alone, and the script parses it."""
    reply = HARMONY.format(reasoning="Made-up.", answer=answer)
    with served(fetched_root, harmony_tokenizer, [reply]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        li = reply_li(get_view(client, "thread"))
    written = copy_attributes(li)
    assert [as_a_browser_reads(v) for v in written] == [html.unescape(v) for v in written]
    assert copied(li) == [answer]


def test_one_reasoning_token_is_counted_in_the_singular(fetched_root, harmony_tokenizer):
    reply = HARMONY.format(reasoning="A", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        assert result(client, "state")["turns"][-1].get("reasoning_tokens") == 1
        assert 'Reasoning <span class="n">· 1 token</span></summary>' in get_view(client, "thread")


def test_a_reply_with_no_reasoning_has_no_disclosure(fetched_root, gemma_tokenizer):
    """Gemma 4 with thinking on can answer without a thought block: the answer alone, as a
    model with no format shows it."""
    with served(fetched_root, gemma_tokenizer, ["Made-up answer."]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        turn = result(client, "state")["turns"][-1]
        assert not {"reasoning", "reasoning_tokens", "stop_type"} & turn.keys()
        li = reply_li(get_view(client, "thread"))
    assert "Reasoning" not in li and "<details" not in li
    assert '<div class="msg">Made-up answer.</div>' in li


def test_a_model_with_no_format_draws_its_reply_as_before(fetched_root, tiny_tokenizer):
    with served(fetched_root, tiny_tokenizer, [" Hello!"]) as client:
        result(client, "profile", "text")
        result(client, "say", "Hi")
        turn = result(client, "state")["turns"][-1]
        assert not {"reasoning", "reasoning_tokens", "stop_type"} & turn.keys()
        fragment = get_view(client, "thread")
    assert "Reasoning" not in fragment and "noanswer" not in fragment


def test_the_token_limit_before_the_answer_says_so_under_the_reply(fetched_root, harmony_tokenizer):
    """The box says why there's no answer; the facts line keeps the number and Settings'
    link. A reply with reasoning isn't called empty, and with no answer has no Copy."""
    reply = HARMONY.format(reasoning="Made-up reasoning.", answer="Made-up answer.")
    with served(fetched_root, harmony_tokenizer, [reply, reply]) as client:
        chat_with(client, max_tokens=40)
        result(client, "say", "Hello")
        turn = result(client, "state")["turns"][-1]
        assert (turn["text"], turn.get("stop_type")) == ("", "limit")
        li = reply_li(get_view(client, "thread"))
        box = (
            '<p class="noanswer">The reply stopped at the token limit before its answer began.</p>'
        )
        assert box in li
        assert "Raise max_tokens to leave room for one." not in li  # said by the link
        assert "stopped at the token limit (max_tokens 40) · " in li
        assert 'data-action="settings">raise max_tokens in Settings</button>' in li
        assert "empty reply" not in li
        assert 'data-action="copy"' not in li
        result(client, "set", "max_tokens 400")
        result(client, "say", "Again")
        earlier = reply_li(get_view(client, "thread"), -2)
    assert box in earlier and 'data-action="copy"' not in earlier  # an earlier reply too


def test_a_reply_stopped_while_it_reasons_has_no_no_answer_box(fetched_root, harmony_tokenizer):
    """You stopped it, so the box would only say what you did: the reasoning so far shows, and
    the facts line says it was stopped."""
    reply = HARMONY.format(reasoning="Made-up reasoning, cut.", answer="Made-up answer.")
    backend = FakeBackend([reply], tokenizer=harmony_tokenizer)
    backend.cancel_after = reply.index(", cut.")  # mid-reasoning
    session = Session(
        fetched_root, backend=backend, tokenizer_loader=lambda r, v: harmony_tokenizer
    )
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        chat_with(client)
        result(client, "say", "Hello")
        turn = result(client, "state")["turns"][-1]
        li = reply_li(get_view(client, "thread"))
    assert (turn["text"], turn["reasoning"], turn["stop_type"]) == (
        "",
        "Made-up reasoning",
        "cancelled",
    )
    assert '<div class="rsn">Made-up reasoning</div>' in li
    assert "noanswer" not in li


def test_a_tool_call_ends_without_an_answer_and_is_flagged(fetched_root, harmony_tokenizer):
    with served(fetched_root, harmony_tokenizer, [TOOL_CALL], end="<|call|>") as client:
        chat_with(client)
        result(client, "say", "Hello")
        li = reply_li(get_view(client, "thread"))
    assert '<p class="noanswer">The reply ended without an answer.</p>' in li
    assert (
        '<p class="warn">! part of this reply is neither reasoning nor answer · '
        '<button type="button" class="linkbtn" data-action="details">Details</button></p>'
    ) in li
    assert "empty reply" not in li and 'data-action="copy"' not in li


def test_a_control_token_in_a_reply_with_no_format_is_said(fetched_root, tmp_path: Path):
    tokenizer = build_tokenizer(tmp_path, True, True, TOY_TEMPLATE, ("<|weird|>",))
    with served(fetched_root, tokenizer, ["Made-up<|weird|> answer."]) as client:
        chat_with(client)
        result(client, "say", "Hello")
        li = reply_li(get_view(client, "thread"))
    assert (
        '<p class="warn">! this reply holds a control token before its end, which its text '
        "doesn&#39;t show · "
        '<button type="button" class="linkbtn" data-action="details">Details</button></p>'
    ) in li


@pytest.mark.parametrize(
    ("spans", "plain"),
    [
        ([{"kind": "reasoning", "tokens": [0, 3], "text": "Hm."}], []),
        (
            [{"kind": "answer", "tokens": [0, 1], "text": " "}],
            ["empty reply (nothing, or only blank space)"],
        ),  # noqa: E501
        ([], ["empty reply (nothing, or only blank space)"]),
    ],
)
def test_only_a_reply_without_reasoning_is_called_empty(spans, plain):
    call = {"flags": ["empty_reply"], "output_spans": spans, "warnings": []}
    assert web.facts_line(call, steerable=False)["plain"] == plain


def test_the_no_answer_sentences_leave_the_facts_line():
    """The box under the reply says them; the facts line doesn't say them again."""
    from clarity_chat.session import NO_ANSWER

    for sentence in NO_ANSWER:
        call = {"flags": ["empty_reply"], "warnings": [sentence, "Made-up warning."]}
        warn = [w["text"] for w in web.facts_line(call, steerable=False)["warn"]]
        assert warn == ["! Made-up warning."]


def test_the_page_shows_the_same_controls_as_the_terminal():
    """The streamed reasoning is shown in app.js with the notation the thread's `controls`
    filter gives: the same characters, each as ⟨U+XXXX⟩."""
    script = (Path(web.__file__).parent / "web_static" / "app.js").read_text(encoding="utf-8")
    found = re.search(r"^const CONTROLS = /\[(.+?)\]/g;$", script, re.M)
    assert found, "app.js has no CONTROLS character class"
    shown = re.compile(f"[{found[1]}]")
    page = {i for i in range(0x3000) if shown.fullmatch(chr(i))}
    assert page == set(SHOWN_CONTROLS)
    assert "`⟨U+${" in script and '.padStart(4, "0")' in script
