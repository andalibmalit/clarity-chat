"""The two helpers sentences use for what they name: joined() for names in a sentence, and
written() for one value shown as a person writes it in a profile (TOML)."""

from pathlib import Path

import pytest

from clarity_chat.profiles import joined, written


@pytest.mark.parametrize(
    ("items", "text"),
    [
        ([], ""),
        (["a"], "a"),
        (["a", "b"], "a and b"),
        (["a", "b", "c"], "a, b and c"),
        ([1, 2, 3], "1, 2 and 3"),  # opening numbers, block numbers
        ({"GGML_A": "1", "LLAMA_B": "2"}, "GGML_A and LLAMA_B"),  # a dict gives its keys
        ((str(n) for n in (4, 5)), "4 and 5"),  # a generator
        (map(str.upper, ["x", "y"]), "X and Y"),  # a map object
        ([Path("a/b.ini")], "a/b.ini"),
    ],
)
def test_joined_takes_any_iterable_and_turns_each_item_into_text(items, text):
    assert joined(items) == text


def test_joined_says_or_when_asked():
    assert joined(["cpu", "mps"], "or") == "cpu or mps"


def test_joined_prints_no_name_raw():
    assert joined(["ok", "bad\x1b[31m", "‮name"]) == "ok, bad\\x1b[31m and \\u202ename"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, "none"),
        (True, "true"),
        (False, "false"),
        (0, "0"),
        (2.0, "2.0"),  # a float stays one
        (1e-05, "1e-05"),
        ("all", '"all"'),
        ("1", '"1"'),  # a string apart from the number 1
        (["\n\n", "</s>"], '["\\n\\n", "</s>"]'),
        (("a", 1), '["a", 1]'),
        ({"file": "v.gguf", "scale": 2.0}, '{ file = "v.gguf", scale = 2.0 }'),
        ({"a key": 1}, '{ "a key" = 1 }'),
        ({}, "{}"),
        ([], "[]"),
        (Path("a/b.gguf"), "a/b.gguf"),
    ],
)
def test_written_gives_each_type_its_profile_form(value, text):
    assert written(value) == text


def test_written_keeps_printable_text_and_escapes_the_rest():
    assert written('tab\there "q" back\\slash é') == '"tab\\there \\"q\\" back\\\\slash é"'
    # A NUL, a lone surrogate, an escape sequence, a right-to-left override, a no-break space
    assert written("\x00\ud800\x1b‮\xa0") == '"\\u0000\\ud800\\u001b\\u202e\\u00a0"'
    assert written("\U000e0001") == '"\\U000e0001"'  # past U+FFFF, as TOML writes it


def test_written_prints_nothing_raw_from_anything_else():
    class Odd:
        def __str__(self):
            return "odd\x1b"

    assert written(Odd()) == "odd\\x1b"
