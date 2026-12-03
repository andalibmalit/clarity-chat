"""A thinking model's reply split by its token IDs: each ID a marker, reasoning, answer or
other, by the format its tokenizer has (harmony for gpt-oss, gemma4 for Gemma 4).

On made-up tokenizers that have each format's marker tokens, built here: one token per byte,
plus a few ordinary words so a token can hold a newline and the next word. The replies'
shapes are those llama-server streamed for the two models; the words are made up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clarity_chat import thinking
from clarity_chat.render import Tokenizer

HARMONY = [
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|end|>",
    "<|return|>",
    "<|constrain|>",
    "<|call|>",
    "<|endoftext|>",
    "<|weird|>",  # a special token that isn't one of the format's
]
GEMMA = [
    "<|channel>",
    "<channel|>",
    "<turn|>",
    "<eos>",
    "<|tool_response>",
    "<|tool_call>",
    "<tool_call|>",
    "<|think|>",
]
FIXTURES = Path(__file__).parent / "fixtures"
WORDS = ["thought", "\nZorp", "analysis", "final", "assistant"]  # ordinary tokens


def made_up(special: list[str], words: list[str] = WORDS) -> Tokenizer:
    """A byte-level tokenizer with these special tokens and ordinary words."""
    from tokenizers import Tokenizer as RawTokenizer
    from tokenizers import decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = RawTokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    raw.decoder = decoders.ByteLevel()
    raw.add_tokens(words)
    raw.add_special_tokens(special)
    fast = PreTrainedTokenizerFast(tokenizer_object=raw)
    return Tokenizer(tok=fast, source={"path": "made-up"}, config={})


@pytest.fixture(scope="module")
def harmony() -> Tokenizer:
    return made_up(HARMONY)


@pytest.fixture(scope="module")
def gemma() -> Tokenizer:
    return made_up(GEMMA)


def split(tokenizer: Tokenizer, reply: str) -> list[tuple[str, str]]:
    """The reply's spans as (kind, the span's IDs decoded), after checking that the spans
    cover every ID once, in order, and that feeding the IDs one at a time never changes a
    label once given."""
    fmt = thinking.format_of(tokenizer)
    assert fmt is not None
    ids = tokenizer.encode(reply)
    labels = thinking.labels(fmt, tokenizer.decode, ids)
    assert len(labels) == len(ids)
    assert streamed(fmt, tokenizer, ids) == labels
    spans = thinking.spans(labels)
    assert covers(spans, len(ids))
    return [(s["kind"], tokenizer.decode(ids[slice(*s["tokens"])])) for s in spans]


def streamed(fmt: Any, tokenizer: Tokenizer, ids: list[int]) -> list[str]:
    """The labels as a stream gives them: each `feed` extends those given before."""
    labeller, given = thinking.Labeller(fmt, tokenizer.decode), []
    for token in ids:
        given.extend(labeller.feed(token))
    return given + labeller.finish()


def covers(spans: list[dict[str, Any]], n: int) -> bool:
    ends = [0] + [s["tokens"][1] for s in spans]
    return (
        [s["tokens"][0] for s in spans] == ends[:-1]
        and ends[-1] == n
        and (all(s["tokens"][0] < s["tokens"][1] for s in spans))
    )


# --- which format a tokenizer has


def test_each_format_comes_from_the_tokenizer_s_special_tokens(harmony, gemma):
    fmt = thinking.format_of(harmony)
    assert fmt is not None and fmt.name == "harmony"
    assert fmt.ids["return"] == harmony.tok.convert_tokens_to_ids("<|return|>")
    assert fmt.ends == {harmony.tok.convert_tokens_to_ids("<|endoftext|>")}
    fmt = thinking.format_of(gemma)
    assert fmt is not None and fmt.name == "gemma4"
    ends = {gemma.tok.convert_tokens_to_ids(t) for t in ("<turn|>", "<eos>", "<|tool_response>")}
    assert fmt.ends == ends


@pytest.mark.parametrize(
    "special",
    [[], ["<|channel|>", "<|message|>", "<|start|>"], ["<|channel>"], ["<s>", "</s>"]],
    ids=["none", "half of harmony's", "one of Gemma's", "another model's"],
)
def test_a_tokenizer_without_a_whole_set_of_markers_has_no_format(special):
    assert thinking.format_of(made_up(special)) is None


def test_markers_that_aren_t_special_tokens_make_no_format():
    """Text that only looks like a marker is ordinary words."""
    assert thinking.format_of(made_up([], WORDS + HARMONY + GEMMA)) is None


@pytest.mark.parametrize(
    "model, markers",
    [
        ("gpt-oss-20b", HARMONY[:5] + ["<|call|>"]),
        ("gemma-4-e4b", GEMMA[:2] + ["<turn|>", "<|tool_response>", "<|tool_call>"]),
    ],
)
def test_the_made_up_markers_are_those_each_model_s_template_writes(model, markers):
    """Not `<|constrain|>`, `<|endoftext|>` or `<eos>`: the model writes those, not the template."""
    template = (FIXTURES / model / "chat_template.jinja").read_text(encoding="utf-8")
    assert [marker for marker in markers if marker not in template] == []
    if model == "gemma-4-e4b":
        assert "<|channel>thought\\n" in template  # a block of reasoning, as the model writes it


# --- harmony (gpt-oss)

REASONING = "<|channel|>analysis<|message|>Blip wants a frob.<|end|>"
FINAL = "<|start|>assistant<|channel|>final<|message|>A frob is teal.<|return|>"


def test_harmony_reasoning_then_the_answer(harmony):
    """The guide's shape, as llama-server streamed it: the prompt ends `<|start|>assistant`,
    so the reply opens with `<|channel|>`."""
    assert split(harmony, REASONING + FINAL) == [
        ("marker", "<|channel|>analysis<|message|>"),
        ("reasoning", "Blip wants a frob."),
        ("marker", "<|end|><|start|>assistant<|channel|>final<|message|>"),
        ("answer", "A frob is teal."),
        ("marker", "<|return|>"),
    ]


def test_harmony_a_reply_ended_by_endoftext(harmony):
    """llama.cpp ends a gpt-oss reply at `<|endoftext|>` too: a marker, not misplaced text."""
    assert split(harmony, "<|channel|>final<|message|>Teal.<|endoftext|>") == [
        ("marker", "<|channel|>final<|message|>"),
        ("answer", "Teal."),
        ("marker", "<|endoftext|>"),
    ]


def test_harmony_two_reasoning_messages(harmony):
    second = "<|start|>assistant<|channel|>analysis<|message|>Teal, then.<|end|>"
    assert [kind for kind, _ in split(harmony, REASONING + second + FINAL)] == [
        "marker",
        "reasoning",
        "marker",
        "reasoning",
        "marker",
        "answer",
        "marker",
    ]


@pytest.mark.parametrize(
    "header",
    [
        "<|channel|>analysis to=functions.zap",
        "<|start|>assistant to=functions.zap<|channel|>analysis",
    ],
    ids=["after the channel", "before it"],
)
def test_harmony_reasoning_to_a_recipient_is_other(harmony, header):
    """The guide puts a recipient in either place."""
    assert split(harmony, header + "<|message|>{}<|call|>") == [
        ("marker", header + "<|message|>"),
        ("other", "{}"),
        ("marker", "<|call|>"),
    ]


def test_harmony_a_commentary_message_and_a_call(harmony):
    header = "<|start|>assistant<|channel|>commentary to=functions.zap <|constrain|>json<|message|>"
    reply = REASONING + header + '{"n": 1}<|call|>'
    assert split(harmony, reply)[-3:] == [
        ("marker", "<|end|>" + header),
        ("other", '{"n": 1}'),
        ("marker", "<|call|>"),
    ]


@pytest.mark.parametrize(
    ("reply", "kinds"),
    [
        ("<|channel|>analy", ["marker"]),
        ("<|channel|>analysis<|message|>Blip wa", ["marker", "reasoning"]),
        (REASONING + "<|start|>assistant<|channel|>final<|message|>A fr", None),
    ],
    ids=["in a header", "in the reasoning", "in the answer"],
)
def test_harmony_a_reply_cut_short(harmony, reply, kinds):
    kinds = kinds or ["marker", "reasoning", "marker", "answer"]
    assert [kind for kind, _ in split(harmony, reply)] == kinds


def test_harmony_text_before_any_channel_is_other(harmony):
    assert split(harmony, "Zip.<|channel|>final<|message|>Zap.<|return|>") == [
        ("other", "Zip."),
        ("marker", "<|channel|>final<|message|>"),
        ("answer", "Zap."),
        ("marker", "<|return|>"),
    ]


def test_harmony_a_reply_with_no_markers_is_other(harmony):
    assert split(harmony, "Just words.") == [("other", "Just words.")]


def test_harmony_another_special_token_and_its_text_are_other(harmony):
    reply = "<|channel|>final<|message|>Teal<|weird|> or not.<|return|>"
    assert split(harmony, reply) == [
        ("marker", "<|channel|>final<|message|>"),
        ("answer", "Teal"),
        ("other", "<|weird|> or not."),
        ("marker", "<|return|>"),
    ]


def test_harmony_a_marker_out_of_place_is_still_a_marker(harmony):
    """Its text never joins the answer, though llama-server writes it as text."""
    reply = "<|channel|>final<|message|>Teal<|constrain|>.<|return|>"
    assert split(harmony, reply)[1:4] == [
        ("answer", "Teal"),
        ("marker", "<|constrain|>"),
        ("answer", "."),
    ]


def test_harmony_a_channel_of_another_name_is_other(harmony):
    assert split(harmony, "<|channel|>musings<|message|>Hm.<|end|>")[1] == ("other", "Hm.")


# --- gemma4 (Gemma 4)

THOUGHT = "<|channel>thought\nBlip blip.<channel|>"


@pytest.mark.parametrize("end", ["<turn|>", "<eos>"])
def test_gemma_a_thought_block_then_the_answer(gemma, end):
    """A reply ends with `<turn|>` or `<eos>`, and both are markers."""
    assert split(gemma, THOUGHT + "Teal." + end) == [
        ("marker", "<|channel>thought\n"),
        ("reasoning", "Blip blip."),
        ("marker", "<channel|>"),
        ("answer", "Teal."),
        ("marker", end),
    ]


def test_gemma_the_other_end_token_is_a_marker(gemma):
    assert split(gemma, "Teal.<|tool_response>") == [
        ("answer", "Teal."),
        ("marker", "<|tool_response>"),
    ]


def test_gemma_no_block_is_all_answer(gemma):
    assert split(gemma, "Teal.<turn|>") == [("answer", "Teal."), ("marker", "<turn|>")]


def test_gemma_a_reply_cut_in_the_answer_has_no_end_token(gemma):
    assert split(gemma, THOUGHT + "Te")[-1] == ("answer", "Te")


def test_gemma_a_block_that_doesn_t_start_thought_is_other(gemma):
    assert split(gemma, "<|channel>notes\nZorp.<channel|>Teal.<turn|>") == [
        ("marker", "<|channel>"),
        ("other", "notes\nZorp."),
        ("marker", "<channel|>"),
        ("answer", "Teal."),
        ("marker", "<turn|>"),
    ]


def test_gemma_a_block_never_closed_is_reasoning(gemma):
    assert split(gemma, "<|channel>thought\nBlip bl") == [
        ("marker", "<|channel>thought\n"),
        ("reasoning", "Blip bl"),
    ]


def test_gemma_two_blocks(gemma):
    reply = THOUGHT + "Te" + "<|channel>thought\nAgain.<channel|>" + "al.<turn|>"
    assert [kind for kind, _ in split(gemma, reply)] == [
        "marker",
        "reasoning",
        "marker",
        "answer",
        "marker",
        "reasoning",
        "marker",
        "answer",
        "marker",
    ]


def test_gemma_the_newline_in_one_token_with_the_reasoning(gemma):
    """`\\nZorp` is one token: it carries the reasoning's first characters, so it is
    reasoning, and the label before it is a marker."""
    ids = gemma.encode("<|channel>thought\nZorp.<channel|>")
    assert [gemma.decode([i]) for i in ids[:3]] == ["<|channel>", "thought", "\nZorp"]
    fmt = thinking.format_of(gemma)
    assert fmt is not None
    assert thinking.labels(fmt, gemma.decode, ids)[:3] == ["marker", "marker", "reasoning"]


def test_gemma_the_label_is_held_until_its_newline(gemma):
    """Fed one ID at a time, `thought` gets no label until the next ID shows it was the
    label: until then it could be the start of a block that is other."""
    fmt = thinking.format_of(gemma)
    assert fmt is not None
    labeller = thinking.Labeller(fmt, gemma.decode)
    ids = gemma.encode("<|channel>thought\nZ")
    given = [labeller.feed(token) for token in ids]
    assert given == [["marker"], [], ["marker", "marker"], ["reasoning"]]


def test_gemma_a_tool_call_is_other_not_the_answer(gemma):
    reply = "<|tool_call>call:zap{}<tool_call|><turn|>"
    assert split(gemma, reply) == [
        ("other", "<|tool_call>call:zap{}<tool_call|>"),
        ("marker", "<turn|>"),
    ]
    in_block = "<|channel>thought\nBlip<|tool_call>zap{}<tool_call|><channel|>Teal.<turn|>"
    assert [kind for kind, _ in split(gemma, in_block)] == [
        "marker",
        "reasoning",
        "other",
        "marker",
        "answer",
        "marker",
    ]


# --- any reply


@settings(max_examples=200, deadline=None)
@given(st.data())
def test_any_ids_get_a_label_each_and_never_an_error(harmony, gemma, data):
    tokenizer = data.draw(st.sampled_from([harmony, gemma]))
    fmt = thinking.format_of(tokenizer)
    assert fmt is not None
    ids = data.draw(st.lists(st.integers(0, len(tokenizer.tok) - 1), max_size=40))
    labels = thinking.labels(fmt, tokenizer.decode, ids)
    assert len(labels) == len(ids)
    assert set(labels) <= {"marker", "reasoning", "answer", "other"}
    assert streamed(fmt, tokenizer, ids) == labels
    assert covers(thinking.spans(labels), len(ids))
