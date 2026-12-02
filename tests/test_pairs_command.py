"""C1 (v0.4.9): `/pairs`, its three reads, `/profiles`' `mode` and the no-link open, on a
scratch root with made-up pairs. Their states are 8 to 17, 31 and 32 of
`notes/plans/v0.4.9.md`. A make's record holds `render_pairs`' prompts
(test_vector_make), so `/pairs NAME PROFILE`'s equal them too."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.maker import prepare, read_pairs, render_pairs
from clarity_chat.profiles import ConfigError
from tests.fakes import FakeBackend
from tests.test_maker_render import HF_CHAT, PAIRS, hf_root, profile

LIST = """\
description = "Short answers against long ones."
author = "me"
[[pair]]
message = "Name a fruit."
system = { positive = "Answer in one word.", negative = "Answer at length." }
[[pair]]
message = { positive = "Say hello.", negative = "Say hello, and go on." }
"""
NAME_RULE = "Name the pairs file with letters, digits, - and _ only: its name becomes the vector's."
FIRST = "The first pair, as hf-chat would send it (each prompt is read at its last token):"


def quiet(event: dict[str, Any]) -> None:
    pass


@pytest.fixture
def scratch(root, chat_tokenizer):
    """A root with a Transformers chat profile (hf-chat, a context of 256), a Transformers
    text profile (hf-text), the llama.cpp profiles chat and text, and two pairs files."""
    hf_root(root)
    profile(root, extra="ctx_size = 256")
    names = 'user_name = "User"\nassistant_name = "Assistant"\n'  # text mode has no system
    text_mode = HF_CHAT.replace('mode = "chat"', 'mode = "text"')
    profile(root, "hf-text", text=text_mode.replace('system = "Be brief."\n', names))
    folder = root / "local" / "pairs"
    folder.mkdir(parents=True)
    (folder / "brief.toml").write_text(PAIRS, encoding="utf-8", newline="\n")
    (folder / "short_2.toml").write_text(LIST, encoding="utf-8", newline="\n")
    return root


def commands(root: Path, tokenizer: Any, backend: FakeBackend | None = None) -> Commands:
    from clarity_chat.session import Session

    backend = backend or FakeBackend(["Hello."], tokenizer=tokenizer)
    return Commands(Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer))


def symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:  # CI runs Linux and macOS, where this never skips
        pytest.skip("symlinks need privileges on Windows")


def pairs(c: Commands, args: str = "") -> dict[str, Any]:
    assert "pairs" in COMMANDS, "no /pairs command"
    return c.run("pairs", args, quiet)


def refusal(c: Commands, args: str) -> str:
    assert "pairs" in COMMANDS, "no /pairs command"
    with pytest.raises(ConfigError) as e:
        c.run("pairs", args, quiet)
    return str(e.value)


def terminal(c: Commands, line: str) -> str:
    output: list[str] = []
    loop = ChatLoop(c.session, "chat", read=lambda default: "", write=output.append)
    loop.handle(line)
    return "".join(output)


def relative(root: Path, name: str, monkeypatch) -> Any:
    """read_pairs on local/pairs/NAME.toml as the root's relative path, so its sentences
    name the file as /pairs does."""
    monkeypatch.chdir(root)
    return read_pairs(Path("local") / "pairs" / f"{name}.toml")


# --- State 8 and 9: the list ----------------------------------------------------------------


def test_the_list_holds_only_toml_files_whose_names_pass_the_rule(scratch, chat_tokenizer):
    folder = scratch / "local" / "pairs"
    for name in ("two words.toml", "v1.2.toml", "notes.txt", ".hidden.toml"):
        (folder / name).write_text(LIST, encoding="utf-8")
    (folder / "sub.toml").mkdir()
    c = commands(scratch, chat_tokenizer)
    result = pairs(c)
    assert result == {"files": ["brief", "short_2"], "profiles": ["hf-chat"]}
    assert terminal(c, "/pairs") == "  brief\n  short_2\nProfiles a make can use: hf-chat.\n"


def test_no_pairs_files_yet(root, chat_tokenizer):
    c = commands(root, chat_tokenizer)
    assert pairs(c) == {"files": [], "profiles": []}
    (root / "local" / "pairs").mkdir(parents=True)
    assert pairs(c)["files"] == []
    assert terminal(c, "/pairs") == (
        "No pairs files in local/pairs/ yet.\nProfiles a make can use: none.\n"
    )


# --- State 10 and 11: one file's check ------------------------------------------------------


def test_a_file_that_passes(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    result = pairs(c, "short_2")
    assert result == {
        "name": "short_2",
        "text": LIST,
        "sha256": hashlib.sha256(LIST.encode()).hexdigest(),
        "form": "list",
        "counts": {"pairs": 2},
        "description": "Short answers against long ones.",
        "author": "me",
        "problem": None,
    }
    assert terminal(c, "/pairs short_2") == (
        "Pairs: 2, listed one by one.\n"
        '"Short answers against long ones." Written by me, as the pairs file says.\n'
    )
    assert terminal(c, "/pairs brief").startswith(
        "Pairs: 2 system pairs × 2 messages × 2 openings.\n"
    )


PROBLEMS = {
    "not TOML": b'description = "unclosed\n',
    "both forms": (PAIRS + '[[pair]]\nmessage = "Hi."\n').encode(),
    "no description": LIST.replace(
        'description = "Short answers against long ones."\n', ""
    ).encode(),
    "the same on both sides": LIST.replace(
        'system = { positive = "Answer in one word.", negative = "Answer at length." }\n', ""
    )
    .replace('{ positive = "Say hello.", negative = "Say hello, and go on." }', '"Hi."')
    .encode(),
    "one pair": b'description = "d"\nauthor = "me"\n[[pair]]\nmessage = "Hi."\nsystem = '
    b'{ positive = "a", negative = "b" }\n',
}


@pytest.mark.parametrize("kind", PROBLEMS)
def test_a_file_with_a_problem_gives_its_text_and_the_readers_sentence(
    scratch, chat_tokenizer, monkeypatch, kind
):
    data = PROBLEMS[kind]
    (scratch / "local" / "pairs" / "draft.toml").write_bytes(data)
    with pytest.raises(ConfigError) as e:
        relative(scratch, "draft", monkeypatch)
    said = str(e.value)
    assert said.startswith("local/pairs/draft.toml"), said
    c = commands(scratch, chat_tokenizer)
    result = pairs(c, "draft")
    assert result["name"] == "draft"
    assert (result["text"], result["problem"]) == (data.decode(), said)
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    assert terminal(c, "/pairs draft") == f"! {said}\n"


def test_text_that_isnt_utf8_or_is_over_4_mb_is_given_as_null(scratch, chat_tokenizer):
    folder = scratch / "local" / "pairs"
    (folder / "latin.toml").write_bytes(b'description = "caf\xe9"\n')
    (folder / "huge.toml").write_bytes(b"#" * (4 * 1024 * 1024 + 1))
    c = commands(scratch, chat_tokenizer)
    latin, huge = pairs(c, "latin"), pairs(c, "huge")
    assert latin["text"] is None and "isn't a TOML file" in latin["problem"]
    assert huge["text"] is None
    assert huge["problem"] == "local/pairs/huge.toml is over 4 MB; a pairs file is smaller."


# --- State 12 and 17: each prompt as a profile would send it ---------------------------------


def test_each_prompt_as_the_profile_would_send_it(scratch, chat_tokenizer, monkeypatch):
    c = commands(scratch, chat_tokenizer)
    result = pairs(c, "short_2 hf-chat")
    read = relative(scratch, "short_2", monkeypatch)
    expected = render_pairs(prepare(c.session, "hf-chat"), read, 256)
    by_pair = {i: read.pairs[i - 1].entries for i in range(1, 3)}
    assert result["prompts"] == [
        {"pair": p.pair, "side": p.side, "text": p.text, "ids": p.ids, "entries": by_pair[p.pair]}
        for p in expected
    ]
    assert result["profile"] == "hf-chat" and result["problem"] is None
    assert result["vector"] == {"file": "local/vectors/short_2-hf-chat.gguf", "exists": False}
    assert result["form"] == "list"  # state 10's fields too
    lines = terminal(c, "/pairs short_2 hf-chat").splitlines()
    assert lines[:2] == [
        "Pairs: 2, listed one by one.",
        '"Short answers against long ones." Written by me, as the pairs file says.',
    ]
    assert lines[2:] == [
        FIRST,
        "--- positive ---",
        *expected[0].text.splitlines(),
        "--- negative ---",
        *expected[1].text.splitlines(),
    ]


def test_vector_says_whether_a_make_would_find_its_file(scratch, chat_tokenizer):
    vectors = scratch / "local" / "vectors"
    vectors.mkdir(parents=True)
    (vectors / "brief-hf-chat.gguf").write_bytes(b"made up")
    c = commands(scratch, chat_tokenizer)
    assert pairs(c, "brief hf-chat")["vector"] == {
        "file": "local/vectors/brief-hf-chat.gguf",
        "exists": True,
    }


@pytest.mark.parametrize("kind", ["control token", "too long"])
def test_the_profiles_check_gives_its_problem(scratch, chat_tokenizer, monkeypatch, kind):
    name = "hf-chat"
    if kind == "too long":
        name = profile(scratch, "hf-small", extra="ctx_size = 16")
    else:
        bad = LIST.replace("Name a fruit.", "Name a fruit.</s>")
        (scratch / "local" / "pairs" / "short_2.toml").write_text(bad, encoding="utf-8")
    c = commands(scratch, chat_tokenizer)
    read = relative(scratch, "short_2", monkeypatch)
    size = 16 if kind == "too long" else 256
    with pytest.raises(ConfigError) as e:
        render_pairs(prepare(c.session, name), read, size)
    result = pairs(c, f"short_2 {name}")
    assert result["problem"] == str(e.value)
    assert result["prompts"] == [] and result["form"] == "list"
    assert terminal(c, f"/pairs short_2 {name}").endswith(f"! {e.value}\n")


# --- States 13 to 16: refusals ---------------------------------------------------------------


def test_no_such_file_names_the_folders_files(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, "other") == (
        "No pairs file named other in local/pairs/. Its files: brief, short_2."
    )
    shutil.rmtree(scratch / "local" / "pairs")
    assert refusal(c, "other") == "No pairs file named other in local/pairs/, which has none yet."


@pytest.mark.parametrize("name", ["../brief", "sub/brief", "brief.toml", "..", ".brief", "a\\b"])
def test_a_name_with_other_characters_is_refused(scratch, chat_tokenizer, name):
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, name) == NAME_RULE
    assert refusal(c, f"{name} hf-chat") == NAME_RULE


def test_wrong_arguments_say_the_usage(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, "brief hf-chat more") == "Usage: /pairs [NAME [PROFILE]]"


@pytest.mark.parametrize("where", ["local", "local/pairs", "local/pairs/brief.toml"])
def test_a_link_is_refused_and_its_target_never_shown(scratch, chat_tokenizer, tmp_path, where):
    at, away = scratch / where, tmp_path / "elsewhere-target"
    if at.is_dir():
        shutil.copytree(at, away)
        shutil.rmtree(at)
    else:
        shutil.copyfile(at, away)
        at.unlink()
    symlink(at, away)
    c = commands(scratch, chat_tokenizer)
    kind = "a plain file" if where.endswith(".toml") else "a folder"
    said = f"{where} is a link or isn't {kind}, so Clarity doesn't read it."
    seen = [refusal(c, "brief"), refusal(c, "brief hf-chat")]
    assert seen == [said, said]
    if where.endswith(".toml"):  # the list names it; reading it says why it isn't read
        seen.append(repr(pairs(c)))
    else:  # the list reads the folder
        seen.append(refusal(c, ""))
        assert seen[-1] == said
    assert not any("elsewhere-target" in s for s in seen), seen


def test_a_folder_at_the_files_place_is_refused(scratch, chat_tokenizer):
    (scratch / "local" / "pairs" / "dir.toml").mkdir()
    (scratch / "local" / "pairs" / "dir.toml" / "x").write_text("made up", encoding="utf-8")
    c = commands(scratch, chat_tokenizer)
    assert refusal(c, "dir") == (
        "local/pairs/dir.toml is a link or isn't a plain file, so Clarity doesn't read it."
    )


def test_profile_that_cant_be_used_hears_todays_sentence(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    for name in ("chat", "hf-text"):
        expected = refusal_of(lambda name=name: prepare(c.session, name))
        assert refusal(c, f"brief {name}") == expected, name
    assert refusal(c, "brief nope") == "Profile 'nope' not found in profiles/ or local/profiles/."
    assert refusal(c, "brief ../hf-chat") == (
        "/pairs takes a profile name from profiles/ or local/profiles/, not a path."
    )
    (scratch / "models" / "tiny-hf" / "config.json").unlink()  # the weights aren't fetched
    expected = refusal_of(lambda: prepare(c.session, "hf-chat"))
    assert refusal(c, "brief hf-chat") == expected


def refusal_of(run: Any) -> str:
    try:
        run()
    except ConfigError as e:
        return str(e)
    raise AssertionError("not refused")


# --- Neither form changes the chat, the model or any file ----------------------------------


def tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def test_no_form_changes_the_chat_the_model_or_a_file(scratch, chat_tokenizer):
    backend = FakeBackend(["Hello."], tokenizer=chat_tokenizer)
    c = commands(scratch, chat_tokenizer, backend)
    c.run("profile", "chat", quiet)
    c.run("say", "Hi.", quiet)
    chat = c.session.conversation
    assert chat is not None
    before = (chat.head, dict(chat.turns), list(backend.started), tree(scratch))
    for args in ("", "brief", "short_2 hf-chat", "other", "brief chat"):
        try:
            pairs(c, args)
        except ConfigError:
            pass
    after = (chat.head, dict(chat.turns), list(backend.started), tree(scratch))
    assert c.session.conversation is chat
    assert after == before


# --- /profiles' mode, /help, the docs ----------------------------------------------------------


def test_profiles_rows_have_their_mode(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    (scratch / "profiles" / "broken.toml").write_text("not = [toml", encoding="utf-8")
    rows = {row["name"]: row for row in c.run("profiles", "", quiet)["profiles"]}
    assert all("mode" in row for row in rows.values()), "no mode in /profiles' rows"
    modes = {name: row["mode"] for name, row in rows.items()}
    assert modes == {
        "broken": None,
        "chat": "chat",
        "hf-chat": "chat",
        "hf-text": "text",
        "text": "text",
    }


def test_help_says_what_pairs_does(scratch, chat_tokenizer):
    c = commands(scratch, chat_tokenizer)
    lines = {cmd["usage"]: cmd["help"] for cmd in c.run("help", "", quiet)["commands"]}
    assert lines.get("/pairs [NAME [PROFILE]]") == (
        "the pairs files in local/pairs/; NAME: check one; PROFILE: each prompt as that "
        "profile would send it"
    )


def test_pairs_needs_no_chat_and_runs_one_at_a_time():
    assert "pairs" in COMMANDS, "no /pairs command"
    command = COMMANDS["pairs"]
    assert not command.needs_conversation and not command.during_call
    assert not command.cancellable


def test_nothing_in_local_is_followed_when_the_root_itself_is_reached_by_a_link(
    scratch, chat_tokenizer, tmp_path
):
    """The root may be a link (a project on another disk): only local and below are
    checked."""
    via = tmp_path / "via"
    symlink(via, scratch)
    c = commands(via, chat_tokenizer)
    assert pairs(c)["files"] == ["brief", "short_2"]
    assert pairs(c, "brief")["problem"] is None
    assert os.path.islink(via)
