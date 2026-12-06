"""Details' "What the model wrote", offline: the reply decoded with its markers, highlighted,
its parts labelled, as Text, Whitespace or Token IDs; and, under the prompt, the date the
chat template wrote and what it does with earlier reasoning.

The fake backend writes made-up replies in gpt-oss's and Gemma 4's shapes, on made-up
tokenizers that hold each format's markers (tests/conftest.py).
"""

from __future__ import annotations

import html
import re
from contextlib import contextmanager
from pathlib import Path

from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.conftest import CHAT_PROFILE, TOY_TEMPLATE, build_tokenizer
from tests.fakes import FakeBackend
from tests.test_dated_template import DATED, LATE, PIN
from tests.test_thinking_call import GEMMA_REPLY
from tests.test_thinking_prompt import made_up
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command

TOOL_CALL = (
    "<|channel|>analysis<|message|>Made-up thought.<|end|><|start|>assistant"
    "<|channel|>commentary to=functions.made_up <|constrain|>json<|message|>{}"
)
REASONING = "Made-up thought,\non two lines."
HARMONY = (
    f"<|channel|>analysis<|message|>{REASONING}<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Made-up answer."
)


@contextmanager
def served(root, tokenizer, replies: list[str], end: str | None = None, profile: str = "chat"):
    backend = FakeBackend(replies, tokenizer=tokenizer)
    backend.end = end
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        result(client, "profile", profile)
        result(client, "set", "max_tokens 400")
        yield client


def result(client, name, args=""):
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def details(client, call_id: str) -> str:
    response = client.get(f"/view/details?call={call_id}", headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    return response.text


def wrote(fragment: str) -> str:
    """The "What the model wrote" section, as the server sends it (escaped)."""
    found = re.search(r'<details class="sec" data-key="wrote".*?</details>', fragment, re.S)
    assert found, "Details has no What the model wrote"
    return found[0]


def pane(section: str, name: str) -> str:
    found = re.search(rf'<pre class="pre wrote" data-pane="{name}"[^>]*>(.*?)</pre>', section, re.S)
    assert found, f"no {name} pane"
    return found[1]


def text_of(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def test_what_the_model_wrote_has_its_markers_highlighted_and_its_parts_labelled(
    fetched_root, harmony_tokenizer
):
    with served(fetched_root, harmony_tokenizer, [HARMONY], end="<|return|>") as client:
        call = result(client, "say", "Hello")["call"]
        fragment = details(client, call["call_id"])
    section = wrote(fragment)
    assert fragment.index("What the model got") < fragment.index("What the model wrote")
    assert fragment.index("What the model wrote") < fragment.index("Summary")
    assert (
        f'What the model wrote <span class="n">{len(call["output_ids"])} tokens</span>' in section
    )
    text = pane(section, "text")
    for span in call["output_spans"]:
        shown = html.escape(span["text"], quote=False)
        if span["kind"] == "marker":
            assert f"<mark>{shown}</mark>" in text
        else:
            assert f'<span data-k="{span["kind"]}">{shown}</span>' in text
    # The labels are drawn by CSS: the pane's text is the reply as written, markers included.
    assert text_of(text) == "".join(span["text"] for span in call["output_spans"])
    assert "<|return|>" in text_of(text)  # the end token, which output_text leaves out
    assert "Highlighted: markers the model wrote." in section
    assert "Clarity’s labels. The model didn’t write them." in section
    assert "Other:" not in section


def test_its_switches_show_the_reply_three_ways_labelled_or_as_one_plain_block(
    fetched_root, harmony_tokenizer
):
    with served(fetched_root, harmony_tokenizer, [HARMONY], end="<|return|>") as client:
        call = result(client, "say", "Hello")["call"]
        section = wrote(details(client, call["call_id"]))
    assert (
        '<div class="seg" role="group" aria-label="Show the reply as">'
        '<button type="button" aria-pressed="true" data-pane="text">Text</button>'
        '<button type="button" aria-pressed="false" data-pane="whitespace">Whitespace</button>'
        '<button type="button" aria-pressed="false" data-pane="ids">Token IDs</button></div>'
    ) in section
    assert (
        '<div class="seg" role="group" aria-label="Draw the reply">'
        '<button type="button" aria-pressed="true" data-plain="false">Labelled</button>'
        '<button type="button" aria-pressed="false" data-plain="true">One plain block</button>'
        "</div>"
    ) in section
    # Whitespace: each line end marked; Text: as written.
    assert text_of(pane(section, "whitespace")) == text_of(pane(section, "text")).replace(
        "\n", "↵\n"
    )
    assert "↵" not in pane(section, "text") and REASONING.replace("\n", "↵\n") in text_of(
        pane(section, "whitespace")
    )
    # Token IDs: the reply's, not the prompt's, drawn as the Text pane is, span by span, so
    # Labelled marks which IDs are markers and which are reasoning or answer.
    ids, spans = call["output_ids"], call["output_spans"]
    assert text_of(pane(section, "ids")) == " ".join(map(str, ids))
    runs = [(span["kind"], " ".join(map(str, ids[slice(*span["tokens"])]))) for span in spans]
    drawn = [
        f"<mark>{run}</mark>" if kind == "marker" else f'<span data-k="{kind}">{run}</span>'
        for kind, run in runs
    ]
    assert pane(section, "ids") == " ".join(drawn)


def test_a_part_that_is_neither_reasoning_nor_answer_is_labelled_other(
    fetched_root, harmony_tokenizer
):
    with served(fetched_root, harmony_tokenizer, [TOOL_CALL], end="<|call|>") as client:
        call = result(client, "say", "Hello")["call"]
        section = wrote(details(client, call["call_id"]))
    other = next(s for s in call["output_spans"] if s["kind"] == "other")
    assert f'<span data-k="other">{html.escape(other["text"], quote=False)}</span>' in section
    assert "Other: neither reasoning nor answer." in section


def test_a_gemma_reply_is_drawn_by_its_own_markers(fetched_root, gemma_tokenizer):
    with served(fetched_root, gemma_tokenizer, [GEMMA_REPLY], end="<turn|>") as client:
        call = result(client, "say", "Hello")["call"]
        text = pane(wrote(details(client, call["call_id"])), "text")
    assert "<mark>&lt;|channel&gt;thought\n</mark>" in text
    assert '<span data-k="reasoning">Made-up reasoning.</span>' in text


def test_a_reply_with_no_format_and_no_control_token_has_no_such_section(
    fetched_root, tiny_tokenizer
):
    with served(fetched_root, tiny_tokenizer, [" Hello!"], profile="text") as client:
        call = result(client, "say", "Hi")["call"]
        fragment = details(client, call["call_id"])
    assert "What the model wrote" not in fragment


def test_a_control_token_in_a_reply_with_no_format_is_shown_highlighted(
    fetched_root, tmp_path: Path
):
    tokenizer = build_tokenizer(tmp_path, True, True, TOY_TEMPLATE, ("<|weird|>",))
    with served(fetched_root, tokenizer, ["Made-up<|weird|> answer."]) as client:
        call = result(client, "say", "Hello")["call"]
        section = wrote(details(client, call["call_id"]))
    assert "control_tokens_in_output" in call["flags"]
    text = pane(section, "text")
    assert "<mark>&lt;|weird|&gt;</mark>" in text
    assert "<mark>&lt;/s&gt;</mark>" in text  # the end token too: the reply as generated
    assert text_of(text) == "Made-up<|weird|> answer.</s>"
    assert "data-k=" not in text  # no format: nothing to label
    weird, end = (tokenizer.tok.convert_tokens_to_ids(t) for t in ("<|weird|>", "</s>"))
    ids = pane(section, "ids")
    assert f"<mark>{weird}</mark>" in ids and ids.endswith(f" <mark>{end}</mark>")
    assert text_of(ids) == " ".join(map(str, call["output_ids"]))
    assert "Highlighted: control tokens the model wrote. The reply’s text leaves them out." in (
        section
    )


def test_under_the_prompt_the_template_s_date_and_its_origin(fetched_root, tmp_path_factory):
    tokenizer = build_tokenizer(tmp_path_factory.mktemp("tok"), True, True, DATED)
    folder = fetched_root / "profiles"
    (folder / "pinned.toml").write_text(PIN + CHAT_PROFILE, encoding="utf-8")
    (folder / "today.toml").write_text('template_date = "today"\n' + CHAT_PROFILE, "utf-8")
    with served(fetched_root, tokenizer, [" R1.", " R2."], profile="pinned") as client:
        call = result(client, "say", "Hi")["call"]
        pinned = details(client, call["call_id"])
        result(client, "profile", "today")
        call = result(client, "say", "Hi")["call"]
        today = details(client, call["call_id"])
        date = result(client, "settings")["template_date"]["value"]
    assert '<p class="tline">The template’s date: 2026-11-30 (from the profile)</p>' in pinned
    assert f'<p class="tline">The template’s date: {date} (today, when this chat started)</p>' in (
        today
    )
    assert pinned.index("text the chat template wrote.") < pinned.index("The template’s date")


def test_the_date_line_is_the_call_s_own(fetched_root, tmp_path_factory):
    """A template that writes the date only in a longer chat: the first call's prompt holds
    no date, so its Details has no date line; a later call's does."""
    tokenizer = build_tokenizer(tmp_path_factory.mktemp("tok"), True, True, LATE)
    (fetched_root / "profiles" / "pinned.toml").write_text(PIN + CHAT_PROFILE, "utf-8")
    with served(fetched_root, tokenizer, [" R1.", " R2."], profile="pinned") as client:
        first = result(client, "say", "Hi")["call"]
        second = result(client, "say", "More")["call"]
        lines = ["The template’s date" in details(client, c["call_id"]) for c in (first, second)]
    assert ("date" in first["template"], "date" in second["template"]) == (False, True)
    assert lines == [False, True]


def test_under_the_prompt_what_the_template_does_with_earlier_reasoning(
    fetched_root, gemma_tokenizer
):
    with served(fetched_root, gemma_tokenizer, [GEMMA_REPLY], end="<turn|>") as client:
        call = result(client, "say", "Hello")["call"]
        fragment = details(client, call["call_id"])
    line = (
        '<p class="tline">Earlier replies’ reasoning: left out of the prompt by this model’s '
        "chat template, in a plain chat.</p>"
    )
    assert line in fragment
    assert "The template’s date" not in fragment  # this template writes none


def test_a_template_s_refusal_is_shown_with_its_controls_visible(fetched_root, tmp_path):
    """The reason is the template's own text, from raise_exception: a control character in
    it shows as ⟨U+001B⟩, and a text-direction one can't reorder the line. Clarity's words
    take the page's apostrophes; the reason keeps its own."""
    rule = "A made-up rule\x1b[2J: a system message \u202efirst, or it won't start."
    template = (
        f"{{% if messages[0].role != 'system' %}}{{{{ raise_exception(\"{rule}\") }}}}{{% endif %}}"
        + TOY_TEMPLATE
    )
    tokenizer = made_up(tmp_path, template)
    with served(fetched_root, tokenizer, [GEMMA_REPLY], end="<turn|>") as client:
        call = result(client, "say", "Hello")["call"]
        fragment = details(client, call["call_id"])
        seen = result(client, "settings")["earlier_reasoning"]
    assert seen == {"unknown": f"TemplateError: {rule}"}  # the log keeps it whole
    shown = "A made-up rule⟨U+001B⟩[2J: a system message ⟨U+202E⟩first, or it won't start."
    assert (
        '<p class="tline">Earlier replies’ reasoning: Clarity couldn’t tell '
        f"(TemplateError: {shown}).</p>"
    ) in html.unescape(fragment)


def test_both_panes_show_a_reply_s_control_characters_as_the_thread_does(
    fetched_root, harmony_tokenizer
):
    """An escape in a reply could rewrite what the pane shows; the thread shows it as
    ⟨U+001B⟩, and so do Details' Text and Whitespace panes."""
    reply = HARMONY.replace("Made-up answer.", "Made-up\x1b answer‮.")
    with served(fetched_root, harmony_tokenizer, [reply], end="<|return|>") as client:
        call = result(client, "say", "Hello")["call"]
        section = wrote(details(client, call["call_id"]))
    shown = [text_of(pane(section, name)) for name in ("text", "whitespace")]
    assert [("Made-up⟨U+001B⟩ answer⟨U+202E⟩." in s, "\x1b" in s) for s in shown] == [
        (True, False),
        (True, False),
    ]


def test_both_prompt_panes_show_its_control_characters_as_the_thread_does(
    fetched_root, harmony_tokenizer
):
    with served(fetched_root, harmony_tokenizer, [HARMONY], end="<|return|>") as client:
        call = result(client, "say", "Made-up\x1b question‮?")["call"]
        fragment = details(client, call["call_id"])
    shown = [
        text_of(fragment.split(f'<pre class="pre" data-pane="{name}"')[1].split("</pre>")[0])
        for name in ("text", "whitespace")
    ]
    assert [("Made-up⟨U+001B⟩ question⟨U+202E⟩?" in s, "\x1b" in s) for s in shown] == [
        (True, False),
        (True, False),
    ]


def test_token_ids_are_drawn_by_span_only_when_the_spans_cover_every_id_in_order():
    """Otherwise the pane lists the bare IDs, all of them, rather than drop or repeat one."""
    ids = [7, 8, 9]
    spans = [{"kind": "marker", "tokens": [0, 1]}, {"kind": "answer", "tokens": [1, 3]}]
    assert web.ids_by_span(ids, spans) == [("7", "marker"), ("8 9", "answer")]
    for broken in (
        [{"kind": "answer", "tokens": [0, 2]}],  # one short
        [{"kind": "marker", "tokens": [0, 2]}, {"kind": "answer", "tokens": [1, 3]}],  # overlap
        [{"kind": "marker", "tokens": [1, 3]}],  # not from the start
        [  # backwards: the ends meet, but 8 would show twice
            {"kind": "marker", "tokens": [0, 2]},
            {"kind": "other", "tokens": [2, 1]},
            {"kind": "answer", "tokens": [1, 3]},
        ],
        {"unavailable": "made-up reason"},
        [],
    ):
        assert web.ids_by_span(ids, broken) is None
