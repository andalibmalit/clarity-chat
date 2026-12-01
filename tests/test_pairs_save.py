"""C2 (v0.4.9): `/pairs save NAME`, with the text on the lines after the first. Its states
are 18 and 20 to 22 of `notes/plans/v0.4.9.md`, with decisions 4 to 6: the text travels in
the command's arguments, is written exactly as sent through a temporary file readable only
by you, and nothing is written through a link. Made-up pairs only."""

from __future__ import annotations

import io
import json
import os
import stat
from pathlib import Path

import pytest

from clarity_chat import files
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS
from clarity_chat.json_chat import JsonChat
from clarity_chat.maker import MAX_BYTES
from clarity_chat.profiles import ConfigError
from tests import test_pairs_command as c1
from tests.fakes import FakeBackend
from tests.test_maker_render import PAIRS
from tests.test_pairs_command import LIST, NAME_RULE, commands, pairs, refusal, symlink, terminal

scratch = c1.scratch  # C1's fixture: two profiles and two pairs files

USAGE = "Usage: /pairs save NAME, then the text on the next lines"
EMPTY = "There's nothing to save: the text is empty."


def save(c, name: str, text: str) -> dict:
    try:
        return pairs(c, f"save {name}\n{text}")
    except ConfigError as e:
        pytest.fail(f"/pairs save refused: {e}")


def saved(root: Path, name: str) -> bytes:
    return (root / "local" / "pairs" / f"{name}.toml").read_bytes()


def leftovers(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "local" / "pairs").iterdir() if p.name.startswith("."))


# --- State 18: a save ------------------------------------------------------------------------


def test_save_writes_the_text_exactly_readable_only_by_you(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    text = "  " + LIST + "\r\n# made-up last line, no newline at the end   "
    assert save(c, "draft", text) == {"saved": "local/pairs/draft.toml", "replaced": False}
    assert saved(scratch, "draft") == text.encode("utf-8")
    if os.name != "nt":  # CI runs Linux and macOS, where this always holds
        mode = stat.S_IMODE((scratch / "local" / "pairs" / "draft.toml").stat().st_mode)
        assert mode == 0o600
    assert leftovers(scratch) == []


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\n\n", "\n  \t"])
def test_the_texts_last_line_break_survives_byte_for_byte(scratch, chat_tokenizer, ending):
    """Its args go exactly (as /say's do), so nothing strips the text's end on any route."""
    text = LIST.rstrip() + ending
    c = commands(scratch, chat_tokenizer)
    save(c, "run", text)
    assert saved(scratch, "run") == text.encode("utf-8")
    chat = JsonChat(c.session, io.BytesIO(), io.StringIO())
    chat.execute({"command": "pairs", "args": f"save json\n{text}"})
    assert saved(scratch, "json") == text.encode("utf-8")
    assert terminal(c, f"/pairs save typed\n{text}") == "Saved as local/pairs/typed.toml.\n"
    assert saved(scratch, "typed") == text.encode("utf-8")


def test_a_second_save_replaces_and_says_so(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    assert save(c, "brief", LIST) == {"saved": "local/pairs/brief.toml", "replaced": True}
    assert saved(scratch, "brief") == LIST.encode()


def test_the_terminal_says_saved_or_replaced(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    assert terminal(c, f"/pairs save draft\n{LIST}") == "Saved as local/pairs/draft.toml.\n"
    assert terminal(c, f"/pairs save draft\n{PAIRS}") == "Replaced local/pairs/draft.toml.\n"
    assert saved(scratch, "draft") == PAIRS.encode()


def test_the_folder_is_made_when_there_is_none(root, chat_tokenizer):
    c = commands(root, chat_tokenizer)
    assert save(c, "draft", LIST)["saved"] == "local/pairs/draft.toml"
    assert saved(root, "draft") == LIST.encode()


def test_a_text_that_isnt_toml_is_saved_and_its_check_says_why(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    text = 'description = "unclosed\n'
    assert save(c, "draft", text)["replaced"] is False
    checked = pairs(c, "draft")
    assert checked["text"] == text and "isn't a TOML file" in checked["problem"]


# --- States 14, 20 to 22 and the usage: refusals that write nothing ----------------------


@pytest.mark.parametrize("name", ["../brief", "sub/brief", "brief.toml", ".brief", "a\\b"])
def test_a_name_with_other_characters_is_refused(scratch, chat_tokenizer, name):
    c = commands(scratch, chat_tokenizer)
    before = sorted(p.name for p in (scratch / "local" / "pairs").iterdir())
    assert refusal(c, f"save {name}\n{LIST}") == NAME_RULE
    assert sorted(p.name for p in (scratch / "local" / "pairs").iterdir()) == before


def test_the_name_save_is_refused(scratch, chat_tokenizer):
    """/pairs save is the save form, so a file named save could never be checked."""
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, f"save save\n{LIST}") == (
        "A pairs file can't be named save, the word that saves one."
    )
    assert not (scratch / "local" / "pairs" / "save.toml").exists()


@pytest.mark.parametrize("args", ["save", "save a b\n" + LIST, "save\n" + LIST])
def test_a_first_line_without_one_name_says_the_usage(scratch, chat_tokenizer, args):
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, args) == USAGE


@pytest.mark.parametrize("text", ["", "\n", "  \n\t\n"])
def test_an_empty_text_is_refused(scratch, chat_tokenizer, text):
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, f"save draft\n{text}") == EMPTY
    assert refusal(c, "save draft") == EMPTY
    assert not (scratch / "local" / "pairs" / "draft.toml").exists()


def test_a_4_mb_text_is_saved_and_one_byte_more_is_refused(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    text = "#" * MAX_BYTES
    assert save(c, "big", text)["saved"] == "local/pairs/big.toml"
    assert saved(scratch, "big") == text.encode()
    assert refusal(c, f"save huge\n{text}é") == (
        "local/pairs/huge.toml is over 4 MB; a pairs file is smaller."
    )
    assert not (scratch / "local" / "pairs" / "huge.toml").exists()


@pytest.mark.parametrize(
    ("where", "said"),
    [
        ("local", "local is a link or isn't a folder, so Clarity doesn't write there."),
        ("local/pairs", "local/pairs is a link or isn't a folder, so Clarity doesn't write there."),
        (
            "local/pairs/brief.toml",
            "local/pairs/brief.toml is a link or isn't a plain file, so Clarity doesn't "
            "replace it.",
        ),
    ],
)
def test_a_link_is_refused_and_nothing_is_written_through_it(
    scratch, chat_tokenizer, tmp_path, where, said
):
    target = tmp_path / "elsewhere-target"
    place = scratch / where
    if where == "local/pairs/brief.toml":
        target.write_text(PAIRS, encoding="utf-8")
        place.unlink()
    else:
        place.rename(target)
    symlink(place, target)
    before = (
        {p: p.read_bytes() for p in target.rglob("*") if p.is_file()}
        if target.is_dir()
        else {target: target.read_bytes()}
    )
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, f"save brief\n{LIST}") == said
    after = (
        {p: p.read_bytes() for p in target.rglob("*") if p.is_file()}
        if target.is_dir()
        else {target: target.read_bytes()}
    )
    assert after == before


def test_an_interrupted_write_leaves_the_old_file_whole(scratch, chat_tokenizer, monkeypatch):
    def fail(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(files.os, "replace", fail)
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, f"save brief\n{LIST}") == (
        "Can't save local/pairs/brief.toml: No space left on device."
    )
    assert saved(scratch, "brief") == PAIRS.encode()
    assert leftovers(scratch) == []


# --- /help, the terminal and --json ----------------------------------------------------------


def test_help_has_the_save_line(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    lines = {x["usage"]: x["help"] for x in c.run("help", "", lambda e: None)["commands"]}
    assert lines.get("/pairs save NAME") == (
        "save the text on the next lines (Alt+Enter) as local/pairs/NAME.toml"
    )


def test_the_terminal_takes_the_text_after_alt_enter(scratch, chat_tokenizer):
    """The terminal's own reader, fed keys: Alt+Enter (Esc, then Enter) starts each new line,
    and Enter sends the whole input."""
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from clarity_chat.cli import prompt_reader

    text = 'description = "Made up."\nauthor = "me"\n'
    keys = "/pairs save typed" + "".join(f"\x1b\r{line}" for line in text.split("\n")) + "\r"
    c = commands(scratch, chat_tokenizer)
    output: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        read = prompt_reader()
        loop = ChatLoop(c.session, "chat", read=read, write=output.append)
        assert loop.handle(read(""))
    assert "".join(output) == "Saved as local/pairs/typed.toml.\n"
    assert saved(scratch, "typed") == text.encode()


def test_json_saves_and_reads_back_the_same_text(scratch, chat_tokenizer):
    assert "pairs" in COMMANDS, "no /pairs command"
    c = commands(scratch, chat_tokenizer)
    text = LIST + "\n# a made-up comment, then two spaces  \n"
    stdout = io.StringIO()
    chat = JsonChat(c.session, io.BytesIO(), stdout)
    chat.execute({"command": "pairs", "args": f"save draft\n{text}"})
    chat.execute({"command": "pairs", "args": "draft"})
    first, second = (json.loads(x) for x in stdout.getvalue().splitlines()[-2:])
    assert first["event"] == "result", first
    assert first["result"] == {"saved": "local/pairs/draft.toml", "replaced": False}
    assert second["result"]["text"] == text and second["result"]["problem"] is None


def test_a_save_changes_no_chat_or_model(scratch, chat_tokenizer):
    backend = FakeBackend(["Hello."], tokenizer=chat_tokenizer)
    c = commands(scratch, chat_tokenizer, backend)
    c.run("profile", "chat", lambda e: None)
    c.run("say", "Hi.", lambda e: None)
    chat = c.session.conversation
    assert chat is not None
    before = (chat.head, dict(chat.turns), list(backend.started), chat.log.path.read_bytes())
    assert save(c, "draft", LIST)["saved"] == "local/pairs/draft.toml"
    after = (chat.head, dict(chat.turns), list(backend.started), chat.log.path.read_bytes())
    assert c.session.conversation is chat
    assert after == before
