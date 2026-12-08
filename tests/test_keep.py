"""/keep steering_scale: this chat's strength written into the one steering_scale line of its
profile in local/profiles/, after `check` shows that line before and after.

The write is checked twice: the file must be the profile this chat logged but for that
line, and the new text must load as that profile with only steering_scale changed. A file
in profiles/, outside local/profiles/, reached through a link, gone, changed since the chat
started, or without one such line is refused, and nothing is written. Under --json the
plain form writes at once; the terminal asks first. Chats already logged keep the profile
they started with. The fake backend steers as Transformers does; the text is made up.
"""

from __future__ import annotations

import io
import json
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import files
from clarity_chat import keep as keeping
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.json_chat import JsonChat
from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from clarity_chat.steer import steered_profile_text
from tests.fakes import FakeBackend
from tests.test_meaning import raised
from tests.test_steering import directions, sha, steer_root, write
from tests.test_steering_chat import quiet, session_on

NO_KEEP = "no /keep command"
RESULT = {"name", "path", "line", "before", "after", "wrote"}
WHERE = "local/profiles/mine.toml"


def vector_lines(root: Path, file: str = "calm.gguf") -> str:
    digest = sha((root / "local" / "vectors" / file).read_bytes())
    return f'[steering]\nfile = "local/vectors/{file}"\nsha256 = "{digest}"\n'


def text_profile(root: Path, settings: str | None = None, header: str = '"A conversation.\\n\\n"'):
    """A steered text-mode profile on Transformers. `settings`: the [settings] table's text
    (default: steering_scale 1.0 on its own line), or a line that sets it another way."""
    if settings is None:
        settings = "[settings]\nsteering_scale = 1.0\ntemperature = 0.6\nmax_tokens = 16\nseed = 42"
    return (
        'backend = "transformers"\nmodel = "tiny"\nmode = "text"\n'
        f'header = {header}\nuser_name = "User"\nassistant_name = "Assistant"\n\n'
        f"{settings}\n\n{vector_lines(root)}"
    )


INLINE = "settings = { steering_scale = 1.0, temperature = 0.6, max_tokens = 16, seed = 42 }"


def chat_on(root: Path, tokenizer, name: str) -> Commands:
    """A chat on the profile `name`, or at a path as `clarity chat --profile PATH` takes."""
    backend = FakeBackend([" Hi."] * 8, tokenizer=tokenizer)
    backend.name = "transformers"
    c = Commands(session_on(root, tokenizer, backend))
    c.run("profile", name, quiet, paths=True)
    return c


def local_chat(root: Path, tokenizer, text: str | None = None, newline: str = "\n"):
    """A chat on local/profiles/mine.toml (`text`, else text_profile's), written with
    `newline` at each line end: (commands, the file)."""
    if not (root / "local" / "vectors").exists():  # a test that wrote `text` made it
        steer_root(root)
    path = root / "local" / "profiles" / "mine.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text is not None else text_profile(root), "utf-8", newline=newline)
    return chat_on(root, tokenizer, "mine"), path


def keep(c: Commands, args: str = "steering_scale") -> dict[str, Any]:
    """The result; a refused /keep fails here, on this assertion."""
    out: dict[str, Any] = {}
    refused = raised(lambda: out.update(c.run("keep", args, quiet)))
    assert refused is None, f"/keep was refused: {refused!r}"
    return out


def refusal(c: Commands, args: str = "steering_scale") -> str:
    e = raised(lambda: c.run("keep", args, quiet))
    assert e is not None, "/keep went on where it should refuse"
    return str(e)


def line_of(path: Path, line: str) -> int:
    return path.read_text(encoding="utf-8").splitlines().index(line) + 1


# --- the shape: what the terminal and the page's confirm are drawn from ---------------------


def test_check_gives_the_path_and_the_line_before_and_after_and_writes_nothing(
    root, tiny_tokenizer
):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    result = keep(c, "steering_scale check")
    assert result == {
        "name": "steering_scale",
        "path": WHERE,
        "line": line_of(path, "steering_scale = 1.0"),
        "before": "steering_scale = 1.0",
        "after": "steering_scale = 0.5",
        "wrote": False,
    }
    assert path.read_bytes() == before


def test_the_plain_form_writes_that_number_alone(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    result = keep(c)
    assert set(result) == RESULT
    assert (result["before"], result["after"], result["wrote"]) == (
        "steering_scale = 1.0",
        "steering_scale = 0.5",
        True,
    )
    assert path.read_bytes() == before.replace(b"steering_scale = 1.0", b"steering_scale = 0.5")


def test_the_strength_is_written_exactly(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 1.23456789", quiet)
    assert keep(c)["after"] == "steering_scale = 1.23456789"
    assert "steering_scale = 1.23456789\n" in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_comments_spacing_and_line_ends_stay(root, tiny_tokenizer, newline):
    steer_root(root)
    settings = (
        "# mine\n[settings]  # tuned\nsteering_scale   =  1.0   # by eye\n"
        "temperature = 0.6\nmax_tokens = 16\nseed = 42"
    )
    c, path = local_chat(root, tiny_tokenizer, text_profile(root, settings), newline)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    result = keep(c)
    assert (result["before"], result["after"]) == (
        "steering_scale   =  1.0   # by eye",
        "steering_scale   =  0.5   # by eye",
    )
    assert path.read_bytes() == before.replace(b"=  1.0   # by eye", b"=  0.5   # by eye")


def test_the_file_keeps_its_mode(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    os.chmod(path, 0o600)
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_same_strength_is_said_and_nothing_is_written(root, tiny_tokenizer):
    """A result, not a refusal: the page shows it as a status, --json as a result."""
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    before = path.read_bytes()
    for args in ("steering_scale check", "steering_scale"):
        result = keep(c, args)
        assert result["wrote"] is False
        assert result["already"] == f"{WHERE} already says steering_scale = 1.0."
        assert path.read_bytes() == before


def test_another_setting_gets_the_usage_line(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    before = path.read_bytes()
    for args in ("", "temperature", "steering_scale 0.5", "steering_scale look"):
        assert refusal(c, args) == "Usage: /keep steering_scale [check]", repr(args)
    assert path.read_bytes() == before


def test_check_after_two_spaces_is_still_check(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    assert keep(c, "steering_scale  check")["wrote"] is False
    assert path.read_bytes() == before


@pytest.mark.parametrize("written", ["1", "1e0", "10e-1"])
def test_a_number_written_another_way_is_read_as_its_value(root, tiny_tokenizer, written):
    """/keep compares the line's value, not its text, with the chat's strength."""
    steer_root(root)
    settings = (
        f"[settings]\nsteering_scale = {written}\ntemperature = 0.6\nmax_tokens = 16\nseed = 42"
    )
    c, path = local_chat(root, tiny_tokenizer, text_profile(root, settings))
    before = path.read_bytes()
    result = keep(c)
    assert result.get("already") == f"{WHERE} already says steering_scale = {written}.", result
    assert path.read_bytes() == before


# --- refused: no one steering_scale line ------------------------------------------------------

NO_LINE = (
    f"Clarity couldn't find one steering_scale line to change in {WHERE}, so it wrote nothing."
)


def chat_profile(root: Path) -> str:
    """A steered chat-mode profile whose only steering_scale line is in [template_kwargs]."""
    return (
        'backend = "transformers"\nmodel = "tiny"\nmode = "chat"\nsystem = "Be brief."\n'
        f"{INLINE}\n\n[template_kwargs]\nsteering_scale = 1.0\n\n{vector_lines(root)}"
    )


@pytest.mark.parametrize(
    "case",
    [
        "two-lines",
        "only-in-a-string",
        "only-in-a-string-at-0",
        "a-string-and-the-setting-at-0",
        "inline-table",
        "another-table",
    ],
)
def test_a_file_without_one_steering_scale_line_of_its_own_is_refused(
    root, tiny_tokenizer, chat_tokenizer, case
):
    """A line inside a multi-line string or another table looks like the setting but isn't
    it: changing it would change something else, so the new text doesn't load as the same
    profile with only steering_scale changed. At 0 in a string, another number there leaves
    the setting as it was; at the setting's own number, the same number would change
    nothing."""
    steer_root(root)
    string = '"""A conversation.\nsteering_scale = 1.0\n"""'
    at_0 = '"""A conversation.\nsteering_scale = 0\n"""'
    both_0 = '"""A conversation.\nsteering_scale = 0.0\n"""'
    text, tokenizer = {
        "two-lines": (text_profile(root, header=string), tiny_tokenizer),
        "only-in-a-string": (text_profile(root, INLINE, header=string), tiny_tokenizer),
        "only-in-a-string-at-0": (text_profile(root, INLINE, header=at_0), tiny_tokenizer),
        "a-string-and-the-setting-at-0": (
            text_profile(root, INLINE.replace("= 1.0", "= 0.0"), header=both_0),
            tiny_tokenizer,
        ),
        "inline-table": (text_profile(root, INLINE), tiny_tokenizer),
        "another-table": (chat_profile(root), chat_tokenizer),
    }[case]
    c, path = local_chat(root, tokenizer, text)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    assert refusal(c) == NO_LINE
    assert refusal(c, "steering_scale check") == NO_LINE
    assert path.read_bytes() == before


def test_a_line_whose_number_doesn_t_reach_the_setting_is_refused(
    root, tiny_tokenizer, monkeypatch
):
    """The line is the setting only if another number there gives steering_scale that
    number. A line whose new number loads as the same profile, the strength unchanged, is
    refused too. No profile text found does that alone (each line that isn't the setting
    changes another field), so a load that reads every text as the logged one stands in."""
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    real = keeping.load
    monkeypatch.setattr(
        keeping,
        "load",
        lambda root, profile, defaults, text: real(root, profile, defaults, profile.toml_text),
    )
    before = path.read_bytes()
    assert refusal(c) == NO_LINE
    assert refusal(c, "steering_scale check") == NO_LINE
    assert path.read_bytes() == before


# --- refused: the file isn't the profile this chat logged -------------------------------------

CHANGED = (
    f"{WHERE} has changed since this chat started, so Clarity wrote nothing. "
    "Start a new chat on it, and keep the strength there."
)


@pytest.mark.parametrize(
    "change", ["vector", "other-line", "a-comment", "a-line-added", "the-line-and-another", "utf-8"]
)
def test_a_file_changed_since_the_chat_started_is_refused(root, tiny_tokenizer, change):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    text = path.read_text(encoding="utf-8")
    if change == "vector":
        write(root / "local" / "vectors" / "other.gguf", directions(1, 2, width=8, seed=3))
        text = text.replace(vector_lines(root), vector_lines(root, "other.gguf"))
    elif change == "other-line":
        text = text.replace("temperature = 0.6", "temperature = 0.9")
    elif change == "a-comment":
        text = text.replace("[settings]", "[settings]  # changed")
    elif change == "a-line-added":
        text = text.replace("[settings]", "# by hand\n[settings]")
    elif change == "the-line-and-another":
        text = text.replace("steering_scale = 1.0", "steering_scale = 2.0")
        text = text.replace("max_tokens = 16", "max_tokens = 32")
    path.write_text(text, encoding="utf-8", newline="")
    if change == "utf-8":  # a byte that isn't UTF-8, in a comment
        path.write_bytes(path.read_bytes().replace(b"[settings]", b"[settings]  # \xff"))
    before = path.read_bytes()
    assert refusal(c) == CHANGED
    assert refusal(c, "steering_scale check") == CHANGED
    assert path.read_bytes() == before


def test_a_file_grown_past_what_keep_reads_is_refused_whole(root, tiny_tokenizer):
    """The steering line is the file's last, and a long comment on it pushes the lines added
    below past the read: what was read still differs from the log in that line alone, so
    only the file's length can tell it was cut short, and the write would drop the rest."""
    steer_root(root)
    settings = "[settings]\ntemperature = 0.6\nmax_tokens = 16\nseed = 42\nsteering_scale = 1.0\n"
    last = text_profile(root, settings).replace(settings, "") + settings
    assert last.endswith("steering_scale = 1.0\n")
    c, path = local_chat(root, tiny_tokenizer, last)
    grown = last.replace(
        "steering_scale = 1.0\n",
        f"steering_scale = 1.0  # {'what I saw at each strength. ' * 70}\n# my notes\ntop_k = 40\n",
    )
    path.write_text(grown, encoding="utf-8", newline="")
    c.run("set", "steering_scale 0.5", quiet)
    assert refusal(c) == CHANGED
    assert path.read_text(encoding="utf-8") == grown


KEEPS = ("steering_scale", "steering_scale check")


def break_head(head: Path, change: str) -> None:
    """head.txt changed since the chat started: rewritten, gone, re-saved in Latin-1, or
    made unreadable (undone by the caller)."""
    if change == "rewritten":
        head.write_text("Another conversation.\n\n", encoding="utf-8")
    elif change == "gone":
        head.unlink()
    elif change == "not-utf-8":
        head.write_bytes("A café.\n\n".encode("latin-1"))
    else:
        os.chmod(head, 0)


@pytest.mark.parametrize("change", ["rewritten", "gone", "not-utf-8", "unreadable"])
def test_a_file_the_profile_reads_changed_since_the_chat_started_is_refused(
    root, tiny_tokenizer, change
):
    """`header = { file = "head.txt" }`: the chat logged head.txt's text, so a strength kept
    beside another header is the profile changed since, as a changed line is. A text that
    can't be read is changed too, and /state goes on, with no strength to save."""
    steer_root(root)
    head = root / "local" / "profiles" / "head.txt"
    head.parent.mkdir(parents=True)
    head.write_text("A conversation.\n\n", encoding="utf-8")
    c, path = local_chat(root, tiny_tokenizer, text_profile(root, header='{ file = "head.txt" }'))
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    break_head(head, change)
    state: dict[str, Any] = {}
    try:
        said = [str(raised(lambda a=a: c.run("keep", a, quiet))) for a in KEEPS]
        failed = raised(lambda: state.update(c.run("state", "", quiet)))
    finally:
        if head.exists():
            os.chmod(head, 0o644)
    assert failed is None, f"/state failed: {failed!r}"
    assert said == [CHANGED, CHANGED]
    assert state["keep"] == {"path": WHERE, "value": None}
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("change", "reason"), [("not-utf-8", "not UTF-8 text"), ("unreadable", "Permission denied")]
)
def test_a_new_chat_on_a_profile_whose_file_can_t_be_read_is_refused(
    root, tiny_tokenizer, change, reason
):
    """The text a profile reads is re-saved in another encoding, or made unreadable: a new
    chat on it is refused with a sentence, and the chat that was open stays."""
    steer_root(root)
    head = root / "local" / "profiles" / "head.txt"
    head.parent.mkdir(parents=True)
    head.write_text("A conversation.\n\n", encoding="utf-8")
    c, _ = local_chat(root, tiny_tokenizer, text_profile(root, header='{ file = "head.txt" }'))
    break_head(head, change)
    try:
        refused = raised(lambda: c.run("profile", "mine", quiet, paths=True))
    finally:
        os.chmod(head, 0o644)
    assert isinstance(refused, ConfigError), f"not refused with a sentence: {refused!r}"
    assert str(refused).endswith(f"header file 'head.txt' can't be read ({reason})."), refused
    assert c.session.conversation is not None


@pytest.mark.parametrize("command", ["new", "profile"])
@pytest.mark.parametrize(
    ("change", "reason"), [("not-utf-8", "not UTF-8 text"), ("unreadable", "Permission denied")]
)
def test_a_new_chat_on_a_profile_file_that_can_t_be_read_is_refused(
    root, tiny_tokenizer, command, change, reason
):
    """The profile's own file is re-saved with a Latin-1 line, or made unreadable: /new and
    /profile refuse with a sentence, and the chat that was open stays."""
    c, path = local_chat(root, tiny_tokenizer)
    if change == "not-utf-8":
        with path.open("ab") as file:
            file.write("# A café.\n".encode("latin-1"))
    else:
        os.chmod(path, 0)
    try:
        args = "mine" if command == "profile" else ""
        refused = raised(lambda: c.run(command, args, quiet, paths=True))
    finally:
        os.chmod(path, 0o644)
    assert isinstance(refused, ConfigError), f"not refused with a sentence: {refused!r}"
    assert str(refused).endswith(f"mine.toml can't be read ({reason})."), refused
    assert c.session.conversation is not None


def test_a_file_the_profile_reads_unchanged_is_written(root, tiny_tokenizer):
    steer_root(root)
    head = root / "local" / "profiles" / "head.txt"
    head.parent.mkdir(parents=True)
    head.write_text("A conversation.\n\n", encoding="utf-8")
    c, path = local_chat(root, tiny_tokenizer, text_profile(root, header='{ file = "head.txt" }'))
    c.run("set", "steering_scale 0.5", quiet)
    assert keep(c)["after"] == "steering_scale = 0.5"
    assert "steering_scale = 0.5\n" in path.read_text(encoding="utf-8")


def test_a_file_whose_line_alone_changed_since_is_written(root, tiny_tokenizer):
    """A hand edit of that number, or this chat's own earlier /keep, leaves the file the
    logged profile but for that line, so a second /keep in one chat writes."""
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    c.run("set", "steering_scale 2", quiet)
    result = keep(c)
    assert (result["before"], result["after"]) == ("steering_scale = 0.5", "steering_scale = 2.0")
    assert "steering_scale = 2.0\n" in path.read_text(encoding="utf-8")


def test_a_second_keep_reads_a_line_the_first_made_longer(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 1.2345678901234567", quiet)
    keep(c)
    c.run("set", "steering_scale 2", quiet)
    assert keep(c)["after"] == "steering_scale = 2.0"
    assert "steering_scale = 2.0\n" in path.read_text(encoding="utf-8")


def test_a_hand_edit_that_doesn_t_load_is_said_as_the_file_now(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    path.write_text(
        path.read_text(encoding="utf-8").replace("steering_scale = 1.0", "steering_scale = 1e39"),
        encoding="utf-8",
        newline="",
    )
    before = path.read_bytes()
    said = refusal(c)
    assert said.startswith(f"{WHERE} doesn't load now ("), said
    assert said.endswith("), so Clarity wrote nothing."), said
    assert "as logged" not in said and str(root) not in said, said
    assert path.read_bytes() == before


def test_the_line_number_counts_lines_as_an_editor_does(root, tiny_tokenizer):
    """A line separator (U+2028) in a comment isn't a line end: only \\n is."""
    steer_root(root)
    settings = (
        "# mine\u2028still the same line\n[settings]\nsteering_scale = 1.0\ntemperature = 0.6\n"
        "max_tokens = 16\nseed = 42"
    )
    c, path = local_chat(root, tiny_tokenizer, text_profile(root, settings))
    c.run("set", "steering_scale 0.5", quiet)
    result = keep(c)
    text = path.read_text(encoding="utf-8")
    assert result["line"] == text.split("\n").index("steering_scale = 0.5") + 1
    assert "# mine\u2028still the same line\n[settings]\nsteering_scale = 0.5\n" in text


def test_keep_writes_what_steer_wrote_keeping_its_line_ends(root, tiny_tokenizer):
    """/steer's copy of a CRLF profile adds its steering_scale line with a bare \\n: /keep
    changes that number and keeps every byte around it."""
    digest = steer_root(root)
    settings = "[settings]\ntemperature = 0.6\nmax_tokens = 16\nseed = 42"
    base = text_profile(root, settings).replace(vector_lines(root), "").rstrip("\n") + "\n"
    target_path = root / "local" / "profiles" / "plain.toml"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(base, encoding="utf-8", newline="\r\n")
    target = load_profile(root, "plain", load_defaults(root))
    text = steered_profile_text(
        root, target, "local/vectors/calm.gguf", digest, 1, 1.0, "Steered: made up."
    )
    assert "\r\nsteering_scale = 1.0\n" in text  # the line /steer adds ends in \\n alone
    c, path = local_chat(root, tiny_tokenizer, text, newline="")
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    expected = text.replace("steering_scale = 1.0\n", "steering_scale = 0.5\n")
    assert path.read_bytes() == expected.encode("utf-8")


def test_a_file_gone_is_refused(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    path.unlink()
    assert refusal(c) == f"{WHERE} is gone, so Clarity wrote nothing."
    assert not path.exists()


# --- refused: where the profile is ------------------------------------------------------------


def test_a_profile_in_the_shipped_folder_is_refused_with_the_copy_hint(root, tiny_tokenizer):
    steer_root(root)
    shipped = root / "profiles" / "steered.toml"
    shipped.write_text(text_profile(root), encoding="utf-8", newline="\n")
    c = chat_on(root, tiny_tokenizer, "steered")
    c.run("set", "steering_scale 0.5", quiet)
    before = shipped.read_bytes()
    assert refusal(c) == (
        "steered is in profiles/, the folder of shipped files, which Clarity doesn't change. "
        "To keep a strength, copy it to local/profiles/ under a new name."
    )
    assert shipped.read_bytes() == before


def test_a_profile_given_as_a_path_outside_local_profiles_is_refused(
    root, tiny_tokenizer, tmp_path_factory
):
    steer_root(root)
    path = tmp_path_factory.mktemp("elsewhere") / "mine.toml"
    path.write_text(text_profile(root), encoding="utf-8", newline="\n")
    c = chat_on(root, tiny_tokenizer, str(path))
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    assert refusal(c) == (
        f"{path} isn't in local/profiles/, so Clarity wrote nothing. "
        "To keep a strength, copy it to local/profiles/ and start a chat on it."
    )
    assert path.read_bytes() == before


@pytest.mark.parametrize("link", ["file", "folder"])
def test_a_link_is_refused_and_what_it_leads_to_is_untouched(root, tiny_tokenizer, link):
    steer_root(root)
    real = root / "real-profiles"
    real.mkdir()
    (real / "mine.toml").write_text(text_profile(root), encoding="utf-8", newline="\n")
    (root / "local" / "profiles").parent.mkdir(exist_ok=True)
    if link == "folder":
        (root / "local" / "profiles").symlink_to(real, target_is_directory=True)
        named = "local/profiles is a link or isn't a folder"
    else:
        (root / "local" / "profiles").mkdir()
        (root / "local" / "profiles" / "mine.toml").symlink_to(real / "mine.toml")
        named = f"{WHERE} is a link or isn't a plain file"
    c = chat_on(root, tiny_tokenizer, "mine")
    c.run("set", "steering_scale 0.5", quiet)
    before = (real / "mine.toml").read_bytes()
    assert refusal(c) == f"{named}, so Clarity doesn't write there."
    assert (real / "mine.toml").read_bytes() == before


# --- refused: what the file or the chat allows -------------------------------------------------


def unsteered(root: Path, line: str) -> str:
    """A text profile with no [steering] table; `line` sets steering_scale, or is empty."""
    settings = f"[settings]\n{line}\ntemperature = 0.6\nmax_tokens = 16\nseed = 42"
    return text_profile(root, settings).replace(vector_lines(root), "")


@pytest.mark.parametrize("line", ["steering_scale = 0", ""], ids=["at-0", "no-line"])
def test_an_unsteered_profile_is_refused_first(root, tiny_tokenizer, line):
    steer_root(root)
    c, path = local_chat(root, tiny_tokenizer, unsteered(root, line))
    before = path.read_bytes()
    for args in ("steering_scale", "steering_scale check"):
        assert refusal(c, args) == "mine has no [steering] vector, so it has no strength to keep."
    assert path.read_bytes() == before


def test_a_read_only_file_is_refused(root, tiny_tokenizer):
    """Its mode says to leave it as it is: Clarity's replace would go round that."""
    c, path = local_chat(root, tiny_tokenizer)
    os.chmod(path, 0o444)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    for args in ("steering_scale", "steering_scale check"):
        assert refusal(c, args) == f"{WHERE} is read-only, so Clarity wrote nothing."
    assert path.read_bytes() == before
    assert stat.S_IMODE(path.stat().st_mode) == 0o444


def test_a_file_that_can_t_be_read_is_refused_and_state_goes_on(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    os.chmod(path, 0)
    try:
        said = refusal(c)
        state: dict[str, Any] = {}
        failed = raised(lambda: state.update(c.run("state", "", quiet)))
    finally:
        os.chmod(path, 0o644)
    assert said == f"{WHERE} can't be read (Permission denied), so Clarity wrote nothing."
    assert failed is None, f"/state failed: {failed!r}"
    assert state["keep"] == {"path": WHERE, "value": None}


def test_a_write_that_fails_leaves_the_file_as_it_was(root, tiny_tokenizer):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    os.chmod(path.parent, 0o555)  # the temp file can't be made beside it
    try:
        said = refusal(c)
        left = sorted(p.name for p in path.parent.iterdir())
    finally:
        os.chmod(path.parent, 0o755)
    assert said == (f"Clarity couldn't write {WHERE} (Permission denied); the file is as it was.")
    assert path.read_bytes() == before
    assert left == ["mine.toml"]


def test_a_0600_file_s_temp_copy_is_never_wider(root, tiny_tokenizer, monkeypatch):
    """The temp file opens with the file's mode; the chmod after only undoes the umask."""
    c, path = local_chat(root, tiny_tokenizer)
    os.chmod(path, 0o600)
    c.run("set", "steering_scale 0.5", quiet)
    seen: list[int] = []
    chmod = os.chmod

    def watched(target, mode, *args, **kwargs):
        seen.append(stat.S_IMODE(os.stat(target).st_mode))
        chmod(target, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", watched)
    keep(c)
    assert seen == [0o600]


@pytest.mark.parametrize("planted", ["symlink", "hard-link", "fifo"])
def test_what_sits_at_the_temp_name_is_replaced_not_written_through(
    root, tiny_tokenizer, monkeypatch, planted
):
    """The temp file's name is known ahead. A link left there isn't followed, so the file it
    leads to keeps its bytes, and a FIFO doesn't hold the write: the write goes to a new file,
    which then replaces the profile."""
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    outside = root / "outside.txt"
    outside.write_text("Not the profile.\n", encoding="utf-8")
    tmp = path.with_name(".mine.toml.planted.tmp")  # the name, known ahead
    monkeypatch.setattr(files, "temp_path", lambda _path: tmp)
    if planted == "symlink":
        tmp.symlink_to(outside)
    elif planted == "hard-link":
        os.link(outside, tmp)
    else:
        assert hasattr(os, "mkfifo")  # the tests run on macOS and Linux
        os.mkfifo(tmp)
    expected = path.read_bytes().replace(b"steering_scale = 1.0", b"steering_scale = 0.5")
    out: list[BaseException | None] = []
    worker = threading.Thread(target=lambda: out.append(raised(lambda: keep(c))), daemon=True)
    worker.start()
    worker.join(10)
    held = worker.is_alive()
    if held:  # a reader lets the blocked open go on, so the thread ends
        reader = os.open(tmp, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        worker.join(10)
        os.close(reader)
    assert not held, "the write waited on the FIFO"
    assert out == [None]
    assert outside.read_text(encoding="utf-8") == "Not the profile.\n"
    assert path.read_bytes() == expected
    assert stat.S_ISREG(os.lstat(path).st_mode)
    assert sorted(p.name for p in path.parent.iterdir()) == ["mine.toml"]


def test_a_file_made_at_the_temp_name_after_its_removal_is_never_written_through(
    root, tiny_tokenizer, monkeypatch
):
    """A link made at the temp name between its removal and the open: the open makes a new
    file only, so it fails and says so, and the file the link leads to keeps its bytes."""
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    outside = root / "outside.txt"
    outside.write_text("Not the profile.\n", encoding="utf-8")
    tmp = path.with_name(".mine.toml.planted.tmp")
    monkeypatch.setattr(files, "temp_path", lambda _path: tmp)
    os.link(outside, tmp)  # as if made just after the removal
    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda p, **kw: None if p == tmp else unlink(p, **kw))
    before = path.read_bytes()
    said = refusal(c)
    assert outside.read_text(encoding="utf-8") == "Not the profile.\n"
    assert said == f"Clarity couldn't write {WHERE} (File exists); the file is as it was."
    assert path.read_bytes() == before


# --- the terminal and --json -------------------------------------------------------------------


def terminal(c: Commands, answer: str | BaseException) -> tuple[ChatLoop, list[str], list[str]]:
    """The terminal's chat loop over `c`, answering `answer` when asked, or raising it:
    (loop, what it wrote, each prompt's prefill, one per ask)."""
    output: list[str] = []
    asked: list[str] = []

    def read(default: str) -> str:
        asked.append(default)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    loop = ChatLoop(c.session, "mine", read=read, write=output.append)
    loop.commands = c
    return loop, output, asked


def test_the_terminal_shows_the_line_and_asks_and_no_writes_nothing(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    loop, output, asked = terminal(c, "n")
    loop.handle("/keep steering_scale")
    text = "".join(output)
    line = line_of(path, "steering_scale = 1.0")
    assert f"{WHERE}, line {line}: steering_scale = 1.0 becomes steering_scale = 0.5." in text, text
    assert len(asked) == 1, "the terminal didn't ask"
    assert path.read_bytes() == before
    assert "Wrote" not in text


@pytest.mark.parametrize(
    "answer", [KeyboardInterrupt(), EOFError(), ""], ids=["ctrl-c", "end-of-input", "enter"]
)
def test_the_terminal_s_ctrl_c_or_end_of_input_at_the_ask_writes_nothing(
    root, tiny_tokenizer, answer
):
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    loop, output, asked = terminal(c, answer)
    loop.handle("/keep steering_scale")
    text = "".join(output)
    assert len(asked) == 1
    assert text.endswith("Write it? [y/N]\nNothing was written.\n"), text
    assert path.read_bytes() == before


@pytest.mark.parametrize("answer", ["y", "yes", " YES "])
def test_the_terminal_s_yes_writes_and_says_what_new_chats_get(root, tiny_tokenizer, answer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    loop, output, asked = terminal(c, answer)
    loop.handle("/keep steering_scale")
    text = "".join(output)
    assert len(asked) == 1
    assert "steering_scale = 0.5\n" in path.read_text(encoding="utf-8")
    assert text.rstrip().endswith(
        f"Wrote {WHERE}: steering_scale = 0.5 (it was 1.0). New chats on mine start there. "
        "Chats already logged keep the profile they started with."
    ), text


def test_the_terminal_s_check_and_the_same_strength_ask_nothing(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    loop, output, asked = terminal(c, "y")
    loop.handle("/keep steering_scale")
    assert f"{WHERE} already says steering_scale = 1.0." in "".join(output)
    c.run("set", "steering_scale 0.5", quiet)
    output.clear()
    loop.handle("/keep steering_scale check")
    assert "steering_scale = 1.0 becomes steering_scale = 0.5." in "".join(output)
    assert asked == []
    assert "steering_scale = 1.0\n" in path.read_text(encoding="utf-8")


def test_under_json_the_plain_form_writes_at_once(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    stdout = io.StringIO()
    chat = JsonChat(c.session, io.BytesIO(), stdout)
    chat.commands = c
    chat.execute({"command": "keep", "args": "steering_scale", "id": 1})
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    (done,) = [e for e in events if e["event"] == "result"]
    assert done["result"]["wrote"] is True, events
    assert "steering_scale = 0.5\n" in path.read_text(encoding="utf-8")


# --- after the write --------------------------------------------------------------------------


def test_the_chat_and_its_resume_keep_the_profile_they_started_with(root, tiny_tokenizer):
    """The write changes the file, not this chat: with its own value cleared, the chat is
    at the logged profile's 1.0, before and after a resume."""
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    logged = path.read_text(encoding="utf-8")
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    c.run("set", "steering_scale", quiet)
    conversation = c.session.conversation
    assert conversation is not None
    assert conversation.settings["steering_scale"].value == 1.0
    c.run("resume", conversation.conversation_id, quiet)
    resumed = c.session.conversation
    assert resumed is not None
    assert resumed.profile.toml_text == logged
    assert resumed.settings["steering_scale"].value == 1.0


def test_a_new_chat_on_the_profile_starts_at_the_kept_strength(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, _ = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    c.run("profile", "mine", quiet)
    conversation = c.session.conversation
    assert conversation is not None
    assert conversation.settings["steering_scale"].value == 0.5
    assert conversation.settings["steering_scale"].origin == "profile"


# --- /state: whether the page offers Save ------------------------------------------------------


def test_state_says_which_file_keep_writes_and_what_it_says_now(root, tiny_tokenizer):
    """The page offers Save when the chat's strength differs from `value`. null when /keep
    can't write the profile's folder: profiles/, or a path outside local/profiles/."""
    c, _ = local_chat(root, tiny_tokenizer)
    assert c.run("state", "", quiet).get("keep") == {"path": WHERE, "value": 1.0}
    c.run("set", "steering_scale 0.5", quiet)
    keep(c)
    assert c.run("state", "", quiet)["keep"] == {"path": WHERE, "value": 0.5}
    shipped = root / "profiles" / "steered.toml"
    shipped.write_text(text_profile(root), encoding="utf-8", newline="\n")
    c.run("profile", "steered", quiet)
    assert c.run("state", "", quiet)["keep"] is None


@pytest.mark.parametrize("case", ["changed", "elsewhere", "unsteered"])
def test_state_is_null_where_keep_would_refuse(root, tiny_tokenizer, tmp_path_factory, case):
    """A file /keep would refuse has no strength the page can offer Save against; a chat
    whose profile /keep can't write, or that isn't steered, has no `keep` at all."""
    steer_root(root)
    if case == "elsewhere":
        path = tmp_path_factory.mktemp("elsewhere") / "mine.toml"
        path.write_text(text_profile(root), encoding="utf-8", newline="\n")
        c = chat_on(root, tiny_tokenizer, str(path))
    else:
        text = unsteered(root, "steering_scale = 0") if case == "unsteered" else None
        c, path = local_chat(root, tiny_tokenizer, text)
    if case == "changed":
        path.write_text(path.read_text(encoding="utf-8").replace("0.6", "0.0"), encoding="utf-8")
    state: dict[str, Any] = {}
    failed = raised(lambda: state.update(c.run("state", "", quiet)))
    assert failed is None, f"/state failed: {failed!r}"
    expected = {"path": WHERE, "value": None} if case == "changed" else None
    assert state["keep"] == expected
