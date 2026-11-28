"""Label sets: `local/labels.toml`, read and checked (v0.4.8 F1, decision 1; states 5, 6).

Every set and label here is made up.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from clarity_chat import profiles
from clarity_chat.profiles import ConfigError

RULE = (
    "A set's name and a label are 1 to 64 characters: a to z, 0 to 9, - and _, starting "
    "with a letter or a digit."
)
NO_FILE = (
    "/set: label_set needs local/labels.toml, and there isn't one. It holds one table per "
    "set, with a line for each label and its definition."
)


def sets(root):
    """What `label_sets` returns or raises, so each test fails on its own assertion. Looked
    up by name, so the tests type-check without it."""
    try:
        return getattr(profiles, "label_sets")(root, "/set")  # noqa: B009 - type-checks before it exists
    except Exception as e:
        return e


def refusal(root) -> str:
    got = sets(root)
    return str(got) if isinstance(got, ConfigError) else f"not refused: {got!r}"


def unreadable(reason: str) -> str:
    return f"local/labels.toml isn't a label file Clarity can read: {reason}"


def write(root, text: str | bytes):
    path = root / "local" / "labels.toml"
    path.parent.mkdir(exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


TWO_SETS = """\
[weather]
windy = "Air moving fast enough to notice."
sunny = "No cloud in the made-up sky."
cloudy = ""

[rating]
3 = "Middle of the scale."
1 = "Lowest."
2 = "%s"
"""


def test_two_sets_keep_the_files_order_and_definitions_exact(tmp_path):
    long = "A long line of made-up text, " * 40
    write(tmp_path, TWO_SETS % long)
    got = sets(tmp_path)
    assert got == {
        "weather": [
            {"label": "windy", "definition": "Air moving fast enough to notice."},
            {"label": "sunny", "definition": "No cloud in the made-up sky."},
            {"label": "cloudy", "definition": ""},
        ],
        "rating": [
            {"label": "3", "definition": "Middle of the scale."},
            {"label": "1", "definition": "Lowest."},
            {"label": "2", "definition": long},
        ],
    }
    assert list(got) == ["weather", "rating"]  # G4: the file's order, not sorted


def test_a_label_in_a_set():
    labels = [{"label": "sunny", "definition": ""}, {"label": "windy", "definition": "x"}]
    in_set = getattr(profiles, "label_in_set", None)
    assert in_set is not None and in_set(labels, "windy") is True
    assert in_set(labels, "cloudy") is False
    assert in_set(labels, "x") is False  # a definition isn't a label


def test_no_file_is_state_5_and_leaves_no_file(tmp_path):
    assert refusal(tmp_path) == NO_FILE
    assert not (tmp_path / "local").exists()  # nothing made it, not even local/
    (tmp_path / "local").mkdir()
    assert refusal(tmp_path) == NO_FILE
    assert list((tmp_path / "local").iterdir()) == []


def test_a_folder_named_labels_toml_is_no_file(tmp_path):
    (tmp_path / "local" / "labels.toml").mkdir(parents=True)
    assert refusal(tmp_path) == NO_FILE


REFUSALS = [
    ("empty", "", "it has no sets."),
    ("a comment", "# only a comment\n", "it has no sets."),
    ("a string", 'weather = "sunny"\n', "weather isn't a table."),
    ("an array of tables", '[[weather]]\nsunny = ""\n', "weather isn't a table."),
    ("set: a capital", '[Weather]\nsunny = ""\n', f"Weather: {RULE}"),
    ("set: a space", '["two words"]\nsunny = ""\n', f"two words: {RULE}"),
    ("set: a dash first", '["-weather"]\nsunny = ""\n', f"-weather: {RULE}"),
    ("set: 65", f'["{"w" * 65}"]\nsunny = ""\n', f"{'w' * 65}: {RULE}"),
    ("label: a capital", '[weather]\nSunny = ""\n', f"weather.Sunny: {RULE}"),
    ("label: a space", '[weather]\n"a b" = ""\n', f"weather.a b: {RULE}"),
    ("label: 65", f'[weather]\n{"s" * 65} = ""\n', f"weather.{'s' * 65}: {RULE}"),
    (
        "label: a call ID",
        '[weather]\ncall-0123456789ab = ""\n',
        "weather: call-0123456789ab looks like a call ID.",
    ),
    (
        "two lines",
        '[weather]\nsunny = "one\\ntwo"\n',
        "weather.sunny's definition must be one line of text.",
    ),
    (
        "a return",
        '[weather]\nsunny = "one\\r"\n',
        "weather.sunny's definition must be one line of text.",
    ),
    (
        "a line separator",
        '[weather]\nsunny = "a\\u2028b"\n',
        "weather.sunny's definition must be one line of text.",
    ),
    ("a number", "[weather]\nsunny = 3\n", "weather.sunny's definition must be one line of text."),
    ("an array", "[weather]\nsunny = []\n", "weather.sunny's definition must be one line of text."),
    (
        "a table in a set",
        '[weather.sunny]\nwarm = ""\n',
        "weather.sunny's definition must be one line of text.",
    ),
    ("an empty set", "[weather]\n", "weather has no labels."),
    ("an empty second set", '[weather]\nsunny = ""\n[rating]\n', "rating has no labels."),
]


@pytest.mark.parametrize(("text", "reason"), [pytest.param(t, r, id=i) for i, t, r in REFUSALS])
def test_each_refusal_says_why(tmp_path, text, reason):
    write(tmp_path, text)
    assert refusal(tmp_path) == unreadable(reason)


def test_bad_toml_gives_tomls_own_reason(tmp_path):
    write(tmp_path, "[weather\nsunny = ")
    got = refusal(tmp_path)
    assert got.startswith(unreadable("")) and "line 1" in got, got
    assert got.endswith(".") and not got.endswith(".."), got


def test_a_file_nested_too_deeply_is_refused(tmp_path):
    """tomllib recurses once per level: past Python's limit it raises RecursionError."""
    write(tmp_path, f"a = {'[' * 2000}{']' * 2000}\n")
    got = refusal(tmp_path)
    assert got.startswith(unreadable("")) and "recursion" in got, got


def test_a_name_with_control_characters_is_shown_escaped(tmp_path):
    write(tmp_path, '["\\u001b[31mred"]\nsunny = ""\n')
    assert refusal(tmp_path) == unreadable(f"\\x1b[31mred: {RULE}")


def test_names_that_follow_the_rule_are_read(tmp_path):
    write(tmp_path, f'["1-to_5"]\n1 = ""\ncall-me = ""\n{"a" * 64} = ""\ncall-0123456789abc = ""\n')
    got = sets(tmp_path)
    assert isinstance(got, dict), got
    assert [e["label"] for e in got["1-to_5"]] == ["1", "call-me", "a" * 64, "call-0123456789abc"]


def test_a_file_over_64_kb_is_refused_before_it_is_parsed(tmp_path):
    body = '[weather]\nsunny = ""\n'
    pad = "#" * (64 * 1024 - len(body) - 1) + "\n"
    write(tmp_path, body + pad)  # exactly 64 KB: read
    assert isinstance(sets(tmp_path), dict), sets(tmp_path)
    write(tmp_path, body + pad + "[broken\n")  # past it, and bad TOML: the size is the reason
    assert refusal(tmp_path) == unreadable("it is larger than 64 KB.")


def test_bytes_that_arent_utf_8_are_refused(tmp_path):
    write(tmp_path, b'[weather]\nsunny = "\xff"\n')
    assert refusal(tmp_path).startswith(unreadable("")), refusal(tmp_path)


@settings(max_examples=300, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.binary(max_size=300) | st.text(max_size=300).map(str.encode))
def test_any_bytes_are_read_or_refused(tmp_path, data):
    write(tmp_path, data)
    got = sets(tmp_path)
    assert isinstance(got, dict | ConfigError), repr(got)
