"""One click's draft (v0.4.9 O1): the prompt in code, filled with a description, and a
model's reply checked as a pairs file without one on disk. Decisions 15 and 19, states 60
and 61. The descriptions and replies are made up; run-on-author.txt is a draft Gemma 4 E4B
wrote for a made-up description in the plan's first drafting run."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from clarity_chat import maker
from clarity_chat.profiles import ConfigError

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "pairs-prompt.md"
RUN_ON = Path(__file__).parent / "fixtures" / "pairs" / "run-on-author.txt"
SHOWN = Path("local/pairs/brief.toml")

EXAMPLE = (
    'description = "Short, plain replies, made up."\n'
    'author = "a made-up test"\n'
    'messages = ["How do I boil an egg?", "What should I pack for a walk?"]\n'
    'openings = ["", "Well,"]\n\n'
    "[[systems]]\n"
    'positive = "You are an assistant. You reply in few plain words."\n'
    'negative = "You are an assistant. You reply at length, ornately."\n'
)
SAME_SIDES = EXAMPLE.replace("ornately", "in few plain words").replace("at length, ", "")
NOT_TOML = 'description = "Made up."\nauthor = "a test", made up\n'
UNKNOWN = EXAMPLE + 'colour = "made up"\n'


def prompt() -> str:
    assert hasattr(maker, "PROMPT"), "no maker.PROMPT"
    return maker.PROMPT


def page_prompt() -> str:
    found = re.findall(r"## The prompt\n\n```\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)
    assert len(found) == 1, "the prompt is one fenced block"
    return found[0]


def fill(description: str) -> str:
    assert hasattr(maker, "fill"), "no maker.fill"
    return maker.fill(description)


def check(text: str, stop_type: str = "eos", max_tokens: int = 1024):
    assert hasattr(maker, "check_draft"), "no maker.check_draft"
    return maker.check_draft(text, stop_type, max_tokens)


def parsed(text: str):
    """parse_pairs on a reply's text, or the sentence it refused with."""
    try:
        return maker.parse_pairs(text, SHOWN)
    except ConfigError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001 (bytes only: the text isn't read)
        pytest.fail(f"parse_pairs doesn't take text: {e!r}")


def read(tmp_path: Path, text: str):
    """read_pairs on the same text, saved as SHOWN's name, or the sentence it refused with."""
    path = tmp_path / SHOWN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    try:
        return maker.read_pairs(path)
    except ConfigError as e:
        return str(e).replace(str(path), str(SHOWN))


# --- The prompt (decision 15) ----------------------------------------------------------------


def test_the_docs_prompt_is_the_one_in_code():
    assert page_prompt() == prompt()


def test_the_prompt_holds_the_two_revised_lines():
    """The first drafting run: one draft's author ran on past its closing quote, and 11 of
    12 wrote three openings, not four."""
    lines = prompt().splitlines()
    assert (
        'author = "from docs/pairs-prompt.md, by <your own name or model name, as you know it>"'
        in lines
    )
    assert 'openings = ["", <3 more reply openings: 4 openings in all>]' in lines
    assert prompt().count("{DESCRIPTION}") == 1
    assert "[[systems]]" in prompt() and "[[pair]]" not in prompt()  # the crossed form


@pytest.mark.parametrize(
    "description",
    ['Calm, "slow" replies, made up.', "Two lines,\nmade up.", "About {DESCRIPTION}, made up."],
    ids=["quotes", "line break", "the placeholder"],
)
def test_fill_puts_the_description_in_place_and_changes_nothing_else(description):
    before, after = prompt().split("{DESCRIPTION}")
    assert fill(description) == before + description + after


# --- The check (states 60 and 61) ------------------------------------------------------------


@pytest.mark.parametrize(
    "text", [EXAMPLE, SAME_SIDES, NOT_TOML, UNKNOWN], ids=["good", "same sides", "not TOML", "key"]
)
def test_parse_pairs_reads_a_reply_as_read_pairs_reads_the_file(tmp_path, text):
    got, want = parsed(text), read(tmp_path, text)
    if isinstance(want, str):
        assert got == want
    else:
        assert not isinstance(got, str), got
        assert (got.sha256, got.text, got.pairs, got.counts) == (
            want.sha256,
            want.text,
            want.pairs,
            want.counts,
        )
        assert (got.description, got.author, got.form) == (want.description, want.author, want.form)


def test_a_draft_cut_at_the_limit_is_named_before_the_reader_runs():
    with pytest.raises(ConfigError) as e:
        check(EXAMPLE, stop_type="limit", max_tokens=1024)
    assert str(e.value) == (
        "The draft stopped at max_tokens (1024) before it ended, so it can't be a whole file. "
        "Draft again, or choose a drafter that allows longer replies."
    )


def test_the_same_text_ended_on_its_own_gets_the_readers_sentence(tmp_path):
    with pytest.raises(ConfigError) as e:
        check(NOT_TOML, stop_type="eos")
    # The draft's sentence names the draft, since no file is written yet (item 22, D2).
    assert str(e.value) == read(tmp_path, NOT_TOML).replace(str(SHOWN), "the draft", 1)
    assert str(e.value).startswith("the draft isn't a TOML file: ")


def test_a_draft_that_is_the_docs_example_passes():
    example = re.findall(r"```toml\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)
    assert len(example) == 1
    assert len(check(example[0]).pairs) == 8


def test_the_run_on_author_line_gets_the_readers_toml_sentence():
    text = RUN_ON.read_text(encoding="utf-8")
    assert text.splitlines()[1] == 'author = "AI Model", from docs/pairs-prompt.md'
    with pytest.raises(ConfigError) as e:
        check(text)
    assert str(e.value) == (
        "the draft isn't a TOML file: Expected newline or end of document after a statement "
        "(at line 2, column 20)."
    )
