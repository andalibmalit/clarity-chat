"""The pairs file's plain list, `[[pair]]` tables, each pair written whole. Every
pair here is made up and neutral."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from clarity_chat.maker import Pairs, prepare, read_pairs, render_pairs
from clarity_chat.profiles import ConfigError
from tests.test_maker_pairs import CROSSED, HEADER, write
from tests.test_maker_render import hf_root, profile, session_for

LISTED = (
    HEADER
    + '[[pair]]\nsystem = { positive = "Reply plainly.", negative = "Reply ornately." }\n'
    + 'message = "Boil an egg?"\n'
    + '[[pair]]\nmessage = { positive = "Boil an egg, briefly?", negative = "Boil an egg, at '
    + 'length?" }\n'
    + '[[pair]]\nsystem = "Answer the question."\nmessage = "Pack for a hike?"\n'
    + 'opening = { positive = "Briefly:", negative = "Well, let me tell you," }\n'
)


def outcome(path: Path) -> Pairs | str:
    """The file read, or the sentence it was refused with."""
    try:
        return read_pairs(path)
    except ConfigError as e:
        return str(e)


def test_a_list_reads_each_pair_as_written(tmp_path):
    pairs = outcome(write(tmp_path, LISTED))
    assert not isinstance(pairs, str), pairs
    fields = dataclasses.asdict(pairs)
    assert (fields.get("form"), fields["counts"]) == ("list", {"pairs": 3})
    assert fields["pairs"] == [
        {
            "system": ("Reply plainly.", "Reply ornately."),
            "message": ("Boil an egg?", "Boil an egg?"),
            "opening": ("", ""),
            "entries": ("pair 1", "pair 1's message", "pair 1's opening"),
        },
        {
            "system": (None, None),
            "message": ("Boil an egg, briefly?", "Boil an egg, at length?"),
            "opening": ("", ""),
            "entries": ("pair 2", "pair 2's message", "pair 2's opening"),
        },
        {
            "system": ("Answer the question.", "Answer the question."),
            "message": ("Pack for a hike?", "Pack for a hike?"),
            "opening": ("Briefly:", "Well, let me tell you,"),
            "entries": ("pair 3", "pair 3's message", "pair 3's opening"),
        },
    ]
    assert (pairs.description, pairs.author) == ("Plain replies against ornate ones.", "me")


def test_a_crossed_file_is_read_as_before_in_the_new_shape(tmp_path):
    pairs = outcome(write(tmp_path, CROSSED))
    assert not isinstance(pairs, str), pairs
    fields = dataclasses.asdict(pairs)
    assert (fields.get("form"), fields["counts"]) == (
        "crossed",
        {"systems": 2, "messages": 2, "openings": 2},
    )
    assert fields["pairs"][5] == {  # system pair 2, message 1, opening 2
        "system": ("Answer in few words.", "Answer in many words."),
        "message": ("Boil an egg?", "Boil an egg?"),
        "opening": ("Well,", "Well,"),
        "entries": ("system pair 2", "message 1", "opening 2"),
    }


def test_each_side_renders_from_its_own_fields_and_no_system_means_the_profiles(
    root, tmp_path, chat_tokenizer
):
    session = session_for(hf_root(root), chat_tokenizer)
    prepared = prepare(session, profile(root))  # its system message: "Be brief."
    pairs = outcome(write(tmp_path, LISTED))
    assert not isinstance(pairs, str), pairs
    assert [(r.pair, r.side, r.text) for r in render_pairs(prepared, pairs, 4096)] == [
        (1, "positive", "<system>Reply plainly.</s><user>Boil an egg?</s><assistant>"),
        (1, "negative", "<system>Reply ornately.</s><user>Boil an egg?</s><assistant>"),
        (2, "positive", "<system>Be brief.</s><user>Boil an egg, briefly?</s><assistant>"),
        (2, "negative", "<system>Be brief.</s><user>Boil an egg, at length?</s><assistant>"),
        (
            3,
            "positive",
            "<system>Answer the question.</s><user>Pack for a hike?</s><assistant>Briefly:",
        ),
        (
            3,
            "negative",
            "<system>Answer the question.</s><user>Pack for a hike?</s><assistant>"
            "Well, let me tell you,",
        ),
    ]


LIST_CONTROL = {
    "a system message on one side": (
        ('negative = "Reply ornately."', 'negative = "Reply </s>ornately."'),
        "pair 1's negative system message contains </s>",
    ),
    "a system message on both sides": (
        ('"Answer the question."', '"Answer <s> the question."'),
        "pair 3's system message contains <s>",
    ),
    "a message on one side": (
        ('"Boil an egg, at length?"', '"Boil an egg, </s> at length?"'),
        "pair 2's negative message contains </s>",
    ),
    "a message on both sides": (
        ('"Pack for a hike?"', '"Pack <s> for a hike?"'),
        "pair 3's message contains <s>",
    ),
    "an opening on one side": (
        ('"Well, let me tell you,"', '"Well, </s>"'),
        "pair 3's negative opening contains </s>",
    ),
}


@pytest.mark.parametrize("case", LIST_CONTROL)
def test_control_token_text_is_refused_with_its_field_and_side(
    root, tmp_path, chat_tokenizer, case
):
    (old, new), where = LIST_CONTROL[case]
    session = session_for(hf_root(root), chat_tokenizer)
    prepared = prepare(session, profile(root))
    path = write(tmp_path, LISTED.replace(old, new))
    pairs = outcome(path)
    assert not isinstance(pairs, str), pairs
    with pytest.raises(ConfigError) as e:
        render_pairs(prepared, pairs, 4096)
    assert str(e.value) == (
        f"{path}: {where}, which the tokenizer reads as a control token, not text. "
        "Take it out of the pair."
    )


PAIR_1 = '[[pair]]\nsystem = { positive = "Reply plainly.", negative = "Reply ornately." }\n'
TWO = HEADER + PAIR_1 + 'message = "Boil an egg?"\n' + PAIR_1 + 'message = "Pack for a hike?"\n'

LIST_REFUSALS = {
    "both forms": (
        CROSSED + '[[pair]]\nmessage = "Boil an egg?"\n',
        "{p} has both [[systems]] and [[pair]]; a pairs file uses one form.",
    ),
    "a crossed key in a list file": (
        'messages = ["Boil an egg?"]\n' + TWO,
        "{p}: unknown keys ['messages'] at the top level. Allowed there: author, description, "
        "pair.",
    ),
    "an unknown key in a pair": (
        TWO.replace('message = "Pack', 'colour = "red"\nmessage = "Pack'),
        "{p}: unknown keys ['colour'] in pair 2. Allowed there: system, message, opening.",
    ),
    "no message": (
        TWO.replace('message = "Pack for a hike?"\n', ""),
        "{p} needs message in pair 2: the user message, as text or a table with positive and "
        "negative.",
    ),
    "a message that isn't text": (
        TWO.replace('"Pack for a hike?"', "2"),
        "{p}: message in pair 2 must be text, or a table with positive and negative.",
    ),
    "a system table with one side": (
        TWO.replace(', negative = "Reply ornately." }\nmessage = "Boil', ' }\nmessage = "Boil'),
        "{p}: system in pair 1 must be text, or a table with positive and negative.",
    ),
    "a side table with another key": (
        TWO.replace('"Pack for a hike?"', '{ positive = "a?", negative = "b?", x = "c" }'),
        "{p}: message in pair 2 must be text, or a table with positive and negative.",
    ),
    "a side that isn't text": (
        TWO.replace('"Pack for a hike?"', '{ positive = "a?", negative = 1 }'),
        "{p}: message in pair 2 must be text, or a table with positive and negative.",
    ),
    "an opening that isn't text": (
        TWO.replace('message = "Pack for a hike?"', 'message = "Pack for a hike?"\nopening = []'),
        "{p}: opening in pair 2 must be text, or a table with positive and negative.",
    ),
    "an empty message": (
        TWO.replace('"Pack for a hike?"', '" "'),
        "{p}: pair 2's message is empty; a message needs text.",
    ),
    "an empty message on one side": (
        TWO.replace('"Pack for a hike?"', '{ positive = "Pack?", negative = "" }'),
        "{p}: pair 2's negative message is empty; a message needs text.",
    ),
    "a pair the same on both sides": (
        TWO.replace(
            'negative = "Reply ornately." }\nmessage = "Pack',
            'negative = "Reply plainly." }\nmessage = "Pack',
        ),
        "{p}: pair 2 has the same text on both sides.",
    ),
    "a pair whose side tables are the same": (
        HEADER
        + PAIR_1
        + 'message = "Boil an egg?"\n[[pair]]\nmessage = { positive = "a?", negative = "a?" }\n',
        "{p}: pair 2 has the same text on both sides.",
    ),
    "a pair that isn't a table": (
        HEADER + 'pair = ["Boil an egg?", "Pack for a hike?"]\n',
        "{p}: pair 1 must be a [[pair]] table.",
    ),
    "pair that isn't a list": (
        HEADER + 'pair = "Boil an egg?"\n',
        "{p}: pair must be a list of [[pair]] tables.",
    ),
    "one pair": (
        HEADER + PAIR_1 + 'message = "Boil an egg?"\n',
        "{p} makes 1 pair; make needs at least 2.",
    ),
    "no pairs": (HEADER + "pair = []\n", "{p} makes 0 pairs; make needs at least 2."),
    "1,025 pairs": (
        HEADER
        + "".join(
            f'[[pair]]\nsystem = "S."\nmessage = {{ positive = "a{i}", negative = "b" }}\n'
            for i in range(1025)
        ),
        "{p} makes 1,025 pairs; make takes at most 1,024.",
    ),
    "neither form": (
        HEADER,
        "{p} needs pair: one [[pair]] table per pair: a message, and a system message and an "
        "opening if you want them.",
    ),
    "no description": (
        TWO.replace('description = "Plain replies against ornate ones."\n', ""),
        "{p} needs description: one line saying what the two sides contrast.",
    ),
    "a description after the pairs": (
        TWO.replace('description = "Plain replies against ornate ones."\n', "")
        + 'description = "Plain."\n',
        "{p}: unknown keys ['description'] in pair 2. Allowed there: system, message, opening.",
    ),
}


@pytest.mark.parametrize("case", LIST_REFUSALS)
def test_each_list_refusal_with_its_sentence(tmp_path, case):
    text, sentence = LIST_REFUSALS[case]
    path = write(tmp_path, text)
    assert outcome(path) == sentence.format(p=path)


def test_1024_listed_pairs_are_accepted(tmp_path):
    text = HEADER + "".join(
        f'[[pair]]\nmessage = {{ positive = "a{i}", negative = "b{i}" }}\n' for i in range(1024)
    )
    pairs = outcome(write(tmp_path, text))
    assert not isinstance(pairs, str), pairs
    assert len(pairs.pairs) == 1024


def test_a_crossed_key_with_no_systems_still_asks_for_systems(tmp_path):
    path = write(tmp_path, HEADER + 'messages = ["Boil an egg?", "Pack for a hike?"]\n')
    assert outcome(path) == (
        f"{path} needs systems: one [[systems]] table per system pair, with positive and negative."
    )
