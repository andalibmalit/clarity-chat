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
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.json_chat import JsonChat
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


@pytest.mark.parametrize("case", ["two-lines", "only-in-a-string", "inline-table", "another-table"])
def test_a_file_without_one_steering_scale_line_of_its_own_is_refused(
    root, tiny_tokenizer, chat_tokenizer, case
):
    """A line inside a multi-line string or another table looks like the setting but isn't
    it: changing it would change something else, so the new text doesn't load as the same
    profile with only steering_scale changed."""
    steer_root(root)
    string = '"""A conversation.\nsteering_scale = 1.0\n"""'
    text, tokenizer = {
        "two-lines": (text_profile(root, header=string), tiny_tokenizer),
        "only-in-a-string": (text_profile(root, INLINE, header=string), tiny_tokenizer),
        "inline-table": (text_profile(root, INLINE), tiny_tokenizer),
        "another-table": (chat_profile(root), chat_tokenizer),
    }[case]
    c, path = local_chat(root, tokenizer, text)
    c.run("set", "steering_scale 0.5", quiet)
    before = path.read_bytes()
    assert refusal(c) == NO_LINE
    assert refusal(c, "steering_scale check") == NO_LINE
    assert path.read_bytes() == before


# --- refused: the file isn't the profile this chat logged -------------------------------------

CHANGED = (
    f"{WHERE} has changed since this chat started, so Clarity wrote nothing. "
    "Start a new chat on it, and keep the strength there."
)


@pytest.mark.parametrize("change", ["vector", "other-line", "a-comment", "the-line-and-another"])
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
    else:
        text = text.replace("steering_scale = 1.0", "steering_scale = 2.0")
        text = text.replace("max_tokens = 16", "max_tokens = 32")
    path.write_text(text, encoding="utf-8", newline="")
    before = path.read_bytes()
    assert refusal(c) == CHANGED
    assert refusal(c, "steering_scale check") == CHANGED
    assert path.read_bytes() == before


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


# --- the terminal and --json -------------------------------------------------------------------


def terminal(c: Commands, answer: str) -> tuple[ChatLoop, list[str], list[str]]:
    """The terminal's chat loop over `c`, answering `answer` when asked: (loop, what it
    wrote, each prompt's prefill, one per ask)."""
    output: list[str] = []
    asked: list[str] = []

    def read(default: str) -> str:
        asked.append(default)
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


def test_the_terminal_s_yes_writes_and_says_what_new_chats_get(root, tiny_tokenizer):
    assert "keep" in COMMANDS, NO_KEEP
    c, path = local_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0.5", quiet)
    loop, output, asked = terminal(c, "y")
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
