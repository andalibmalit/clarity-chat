"""`/steer`, one click. The draft and the chats run on the fake llama-server, which
replies with a made-up pairs file; the make reads the tiny Llama on the CPU for real."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import shlex
import shutil
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import maker
from clarity_chat.backends import BackendError
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.json_chat import JsonChat
from clarity_chat.profiles import ConfigError, fetch_hint, load_defaults, load_profile
from clarity_chat.session import Session
from tests import test_vector_make
from tests.conftest import CHAT_PROFILE, MODELS, by_backend
from tests.test_maker_render import HF_CHAT, PAIRS, profile
from tests.test_pairs_command import NAME_RULE
from tests.test_steering_llama_cpp import model_like
from tests.test_vector_make import GGUF, RECORD
from tests.test_vector_make_command import READING, STEPS, Server, chat_state, ended_line, quiet

project = test_vector_make.project  # the tiny Llama's project: hf-chat on the CPU

USAGE = (
    "Usage: /steer NAME DRAFTER TARGET, then the description on the next lines; "
    "or /steer NAME TARGET"
)
SIX = ["draft", "check", "save", "make", "profile", "open"]
PAIRS_FILE, PROFILE_FILE = "local/pairs/brief.toml", "local/profiles/brief-chat.toml"
DESCRIPTION = "Plain replies, made up.\nNo ornament."  # what you'd type: two lines
# The drafter's reply: brief.toml with a description of two lines, and no newline at the end,
# as a model's reply ends. The steered profile's description is one line.
DRAFT = PAIRS.replace(
    '"Plain replies against ornate ones."', '"""Plain replies\nagainst ornate ones."""'
).rstrip("\n")
DRAFTER = CHAT_PROFILE.replace('mode = "chat"\n', 'mode = "chat"\nctx_size = 4096\n').replace(
    "max_tokens = 16", "max_tokens = 1024"
)  # the filled prompt is 1,627 tokens on the byte tokenizer
WROTE = "Wrote local/profiles/brief-chat.toml: chat with the vector at strength 1.0, block 2."
DONE = (
    "Steered chat open on brief-chat. Made local/pairs/brief.toml (8 pairs), "
    "local/vectors/brief-hf-chat.gguf (its record: local/vectors/brief-hf-chat.json) and "
    "local/profiles/brief-chat.toml."
)
STOPPED_DRAFTING = "Stopped while drafting: nothing was saved. The draft chat is in Chats."
FIELDS = {"name", "draft", "pairs", "vector", "record", "profile", "conversation_id", "ended"}
FIELDS |= {"readout", "warnings", "weights_note"}


@pytest.fixture
def steering(project):
    """The tiny Llama's project, whose llama.cpp file reads as the same model (llama, width 8,
    4 blocks), with a drafter that allows a whole pairs file."""
    model_like(project)
    profile(project, "drafter", text=DRAFTER)
    return project


def chain(root: Path, tokenizer: Any, *replies: str) -> tuple[Commands, Server]:
    session = Session(root, tokenizer_loader=lambda r, v: tokenizer)
    server = Server(list(replies), tokenizer=tokenizer)
    return Commands(by_backend(session, server)), server


def click(c: Commands, args: str, emit: Any = quiet) -> dict[str, Any]:
    assert "steer" in COMMANDS, "no /steer command"
    try:
        return c.run("steer", args, emit)
    except (ConfigError, BackendError) as e:
        pytest.fail(f"/steer refused: {e}")


def refused(c: Commands, args: str, emit: Any = quiet) -> str:
    assert "steer" in COMMANDS, "no /steer command"
    with pytest.raises((ConfigError, BackendError)) as e:
        c.run("steer", args, emit)
    return str(e.value)


def steer_module() -> Any:
    return importlib.import_module("clarity_chat.steer")


def patch(monkeypatch, name: str, value: Any) -> None:
    module = steer_module()
    assert hasattr(module, name), f"no steer.{name}"
    monkeypatch.setattr(module, name, value)


def listing(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def nothing_made(root: Path) -> bool:
    return not any((root / p).exists() for p in (PAIRS_FILE, GGUF, RECORD, PROFILE_FILE))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Help and wrong arguments ---------------------------------------------------------------


def test_help_has_both_forms():
    c = Commands(Session.__new__(Session))
    assert "steer" in COMMANDS, "no /steer command"
    rows = {x["usage"]: x["help"] for x in c.run("help", "", quiet)["commands"]}
    assert rows.get("/steer NAME DRAFTER TARGET") == (
        "then a description on the next lines. A model writes pairs, Clarity makes a vector "
        "and opens a steered chat"
    )
    assert rows.get("/steer NAME TARGET") == (
        "the same from local/pairs/NAME.toml, or, if there's none, from this chat's reply"
    )


@pytest.mark.parametrize(
    "args",
    [
        "",
        "brief",
        "brief drafter chat",  # no description
        "brief chat\nA description, made up.",  # the second form takes none
        "brief drafter chat more\nA description, made up.",
        "brief drafter\nchat",  # a word on the second line is never a name
        "brief\ndrafter chat\nA description, made up.",
    ],
    ids=["none", "one", "no description", "two and one", "four", "second line", "first line"],
)
def test_wrong_arguments_get_the_usage_line_and_change_nothing(steering, chat_tokenizer, args):
    c, _ = chain(steering, chat_tokenizer)
    before = listing(steering)
    try:
        assert refused(c, args) == USAGE
    finally:
        c.session.close()
    assert listing(steering) == before


# --- A refused click changes nothing ---------------------------------------------------------


def add_small(root: Path) -> None:
    """A second model, not fetched, and a drafter on it."""
    small = MODELS.replace("[tiny]", "[small]").replace("test/tiny", "test/small")
    (root / "models.toml").write_text(MODELS + "\n" + small, encoding="utf-8")
    profile(root, "far", text=DRAFTER.replace('model = "tiny"', 'model = "small"'))


def write(path: str, text: str = "made up\n"):
    def setup(root: Path) -> None:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")

    return setup


DOTTED = CHAT_PROFILE.replace("\n[settings]\n", "\n").replace("max_tokens", "settings.max_tokens")
DOTTED = DOTTED.replace("seed", "settings.seed")  # the same settings, as dotted keys

REFUSALS = {
    "a name with a slash": ("../brief drafter chat\nPlain.", None, NAME_RULE),
    "a profile path": (
        "brief drafter profiles/chat\nPlain.",
        None,
        "/steer takes profile names from profiles/ or local/profiles/, not paths.",
    ),
    "no such profile": (
        "brief drafter nothere\nPlain.",
        None,
        "Profile 'nothere' not found in profiles/ or local/profiles/.",
    ),
    "a text-mode drafter": (
        "brief text chat\nPlain.",
        None,
        "text is in text mode; a draft needs a chat-mode profile.",
    ),
    "a text-mode target": (
        "brief drafter text\nPlain.",
        None,
        "text is in text mode; one click steers a chat-mode profile.",
    ),
    "the drafter not fetched": (
        "brief far chat\nPlain.",
        add_small,
        f"small isn't on this computer yet. {fetch_hint('small')}",
    ),
    "a target that can't be copied": (
        "brief drafter dotted\nPlain.",
        write("profiles/dotted.toml", DOTTED),
        "dotted can't be copied into a steered profile: its settings aren't a [settings] table.",
    ),
    "no maker": (
        "brief drafter other\nPlain.",
        write("profiles/other.toml", CHAT_PROFILE.replace("Be brief.", "Be long.")),
        "No unsteered Transformers chat profile reads the same prompt as other, so Clarity "
        "can't make its vector. To make one, copy other's profile into local/profiles/ under "
        'a new name, with backend = "transformers" and no [steering] table.',
    ),
    "two makers": (
        "brief drafter chat\nPlain.",
        lambda root: profile(root, "hf-twin", extra="ctx_size = 256"),
        "Two profiles can make chat's vector: profiles/hf-chat.toml and profiles/hf-twin.toml "
        "both read the same prompt as chat. Clarity needs exactly one, so move one of them out "
        "of its folder.",
    ),
    "the pairs file exists": (
        "brief drafter chat\nPlain.",
        write(PAIRS_FILE),
        f"{PAIRS_FILE} exists. Choose another name: one click never replaces a file.",
    ),
    "the vector exists": (
        "brief drafter chat\nPlain.",
        write(GGUF),
        f"{GGUF} exists. Choose another name: one click never replaces a file.",
    ),
    "its record exists": (
        "brief drafter chat\nPlain.",
        write(RECORD),
        f"{RECORD} exists. Choose another name: one click never replaces a file.",
    ),
    "the profile exists": (
        "brief drafter chat\nPlain.",
        write("profiles/brief-chat.toml", HF_CHAT.format(extra="")),
        "profiles/brief-chat.toml exists. Choose another name: one click never replaces a file.",
    ),
    "your profile exists": (
        "brief drafter chat\nPlain.",
        write(PROFILE_FILE, HF_CHAT.format(extra="")),
        f"{PROFILE_FILE} exists. Choose another name: one click never replaces a file.",
    ),
    "a wider file": (
        "brief drafter chat\nPlain.",
        lambda root: model_like(root, width=16),
        "hf-chat's model and chat's file don't match (width 8 against 16), so a vector made on "
        "one can't steer the other.",
    ),
    "more blocks": (
        "brief drafter chat\nPlain.",
        lambda root: model_like(root, blocks=6),
        "hf-chat's model and chat's file don't match (block count 4 against 6), so a vector "
        "made on one can't steer the other.",
    ),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_refused_click_changes_nothing(steering, chat_tokenizer, case):
    args, setup, said = REFUSALS[case]
    if setup is not None:  # before the session, which reads models.toml when it starts
        setup(steering)
    c, server = chain(steering, chat_tokenizer, "Hello.", "Hello again.")
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before, files, calls = chat_state(c, server), listing(steering), len(server.calls)
        assert refused(c, args) == said
        assert chat_state(c, server) == before and c.session.conversation is before[0]
        assert listing(steering) == files and len(server.calls) == calls
        assert c.run("say", "Why?", quiet)["call"]["output_text"] == "Hello again."
    finally:
        c.session.close()


def test_everything_missing_is_refused_at_once_with_the_roots_commands(
    steering, chat_tokenizer, monkeypatch
):
    """Torch, the maker's weights and a drafter not fetched: one refusal. The
    maker's size is the shipped lock's; torch's is the download's."""
    add_small(steering)
    (steering / "models" / "tiny-hf" / "config.json").unlink()
    shipped = {
        "schema_version": 1,
        "models": {
            "tiny": {
                "name": "tiny",
                "source_dir": "models/tiny-hf",
                "source_files": [
                    {"file": "model.safetensors", "size": 2_850_000_000, "sha256": "0" * 64}
                ],
            }
        },
    }
    (steering / "models.lock").write_text(json.dumps(shipped), encoding="utf-8")
    patch(monkeypatch, "torch_installed", lambda: False)
    on_mps(steering, monkeypatch)  # with no torch, no memory claim
    c, server = chain(steering, chat_tokenizer)
    before = listing(steering)
    try:
        said = refused(c, "brief far chat\nPlain.")
    finally:
        c.session.close()
    assert said.splitlines() == [
        "Before the first click, this needs a one-time setup (3.0 GB to download on a Mac). Quit "
        "Clarity, then run in a terminal:",
        f"cd {shlex.quote(str(steering))}",
        "uv sync --locked --inexact --no-dev --extra hf",
        "uv run --locked --no-dev clarity fetch tiny",
        "Start Clarity again.",
        f"small isn't on this computer yet. {fetch_hint('small')}",
    ]
    assert listing(steering) == before and server.calls == []


@pytest.mark.parametrize("gone", ["lock entry", "files"])
def test_a_maker_whose_model_isnt_fetched_lists_its_fetch_in_the_setup_once(
    steering, chat_tokenizer, gone
):
    """A maker on a model never fetched here, such as one of your own, or whose GGUF and
    official weights were both deleted: the click lists the setup with that model's fetch
    line. The drafter and the target on the same model aren't said again: the setup's fetch
    brings them."""
    c, server = chain(steering, chat_tokenizer, "Hello.")
    try:
        c.run("profile", "chat", quiet)
        if gone == "lock entry":
            lock = steering / "local" / "models.lock"
            written = json.loads(lock.read_text(encoding="utf-8"))
            del written["models"]["tiny"]
            lock.write_text(json.dumps(written), encoding="utf-8")
        else:
            (steering / "models" / "tiny" / "tiny-bf16.gguf").unlink()
            (steering / "models" / "tiny-hf" / "config.json").unlink()
        said = refused(c, "brief drafter chat\nPlain.")
    finally:
        c.session.close()
    size = "" if gone == "lock entry" else " (0.0 GB to download)"  # the made-up weights
    assert said.splitlines() == [
        f"Before the first click, this needs a one-time setup{size}. Quit Clarity, then run "
        "in a terminal:",
        f"cd {shlex.quote(str(steering))}",
        "uv run --locked --no-dev clarity fetch tiny",
        "Start Clarity again.",
    ]


def on_mps(root: Path, monkeypatch) -> None:
    """The maker on MPS, where Metal's made-up maximum is 10.6 GB."""
    from clarity_chat.backends import transformers_hf
    from tests.test_transformers import GPU

    profile(root, extra="ctx_size = 256", text=HF_CHAT.replace('"cpu"', '"mps"'))
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: GPU)


@pytest.mark.parametrize("target", ["chat", "hf-chat"])
def test_a_maker_too_large_for_the_gpu_is_refused_without_its_fetch(
    steering, chat_tokenizer, monkeypatch, target
):
    """With torch installed, one click checks the maker's weights against Metal's maximum
    before they're fetched, from the lock's sizes, so nothing is downloaded to be refused.
    The refusal stands in for the fetch's lines: following them would download weights
    that won't load. A target that is its own maker says it once."""
    from tests.test_transformers import too_large

    (steering / "models" / "tiny-hf" / "config.json").unlink()
    shipped = {
        "schema_version": 1,
        "models": {
            "tiny": {
                "name": "tiny",
                "source_dir": "models/tiny-hf",
                "weight_files": [{"file": "model.safetensors", "size": 16_400_000_000}],
            }
        },
    }
    (steering / "models.lock").write_text(json.dumps(shipped), encoding="utf-8")
    patch(monkeypatch, "torch_installed", lambda: True)
    on_mps(steering, monkeypatch)
    c, server = chain(steering, chat_tokenizer)
    before = listing(steering)
    try:
        said = refused(c, f"brief drafter {target}\nPlain.")
    finally:
        c.session.close()
    assert said.splitlines() == [too_large("tiny")]
    assert listing(steering) == before and server.calls == []


def test_the_second_form_with_no_file_and_no_reply_is_refused(steering, chat_tokenizer):
    c, _ = chain(steering, chat_tokenizer)
    before = listing(steering)
    try:
        assert refused(c, "brief chat") == (
            "local/pairs/brief.toml doesn't exist and the current turn isn't a reply, so "
            "there's nothing to steer from."
        )
    finally:
        c.session.close()
    assert listing(steering) == before


# --- The draft, and a draft that fails the check ---------------------------------------------


def reader(text: str) -> str:
    """The reader's sentence on a draft, which names the draft: no file is written yet."""
    with pytest.raises(ConfigError) as e:
        maker.parse_pairs(text, Path("the draft"))
    return str(e.value)


ONE_PAIR = """\
description = "Made up."
author = "me"
[[pair]]
message = "Name a fruit."
system = { positive = "Answer in one word.", negative = "Answer at length." }
"""
FAILING = {
    "not TOML": ('description = "Made up."\nauthor = "a test", made up\n', None),
    "the same sides": (PAIRS.replace("ornately", "plainly").replace("many", "few"), None),
    "too few pairs": (ONE_PAIR, None),
    "cut at the limit": (
        PAIRS + "#" * 1100,
        "The draft stopped at max_tokens (1024) before it ended, so it can't be a whole file. "
        "Draft again, or choose a drafter that allows longer replies.",
    ),
    "a control token": (  # the render's check, which needs the maker's tokenizer
        PAIRS.replace('"Well,"', '"Well,</s>"'),
        "the draft: opening 2 contains </s>, which the tokenizer reads as a control token, "
        "not text. Take it out of the pair.",
    ),
}


@pytest.mark.parametrize("case", list(FAILING))
def test_a_draft_that_fails_the_check_writes_nothing_and_stays_open(steering, chat_tokenizer, case):
    text, sentence = FAILING[case]
    c, server = chain(steering, chat_tokenizer, text)
    try:
        said = refused(c, f"brief drafter chat\n{DESCRIPTION}")
        assert (
            said
            == f"The draft didn't pass the check, so nothing was made: {sentence or reader(text)}"
        )
        chat = c.session.conversation
        assert chat is not None and chat.profile.name == "drafter"
        assert text.startswith(chat.current_reply("read").text)  # it ends on the reply
        assert c.run("state", "", quiet)["model"] == "ready"
    finally:
        c.session.close()
    assert nothing_made(steering)


# --- The whole click -------------------------------------------------------------------------


def test_one_click_runs_six_steps_in_order_and_state_names_each(steering, chat_tokenizer):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    events: list[dict[str, Any]] = []
    running: list[Any] = []

    def emit(event: dict[str, Any]) -> None:
        events.append(event)
        if event["event"] == "steer":
            running.append(c.run("state", "", quiet)["running"])

    try:
        result = click(c, f"brief drafter chat\n{DESCRIPTION}", emit)
        assert c.session.conversation is not None
        assert result["conversation_id"] == c.session.conversation.conversation_id
        assert c.session.conversation.profile.name == "brief-chat"
    finally:
        c.session.close()
    steps = [e for e in events if e["event"] == "steer"]
    assert [e["step"] for e in steps] == SIX
    assert [(r["command"], r["step"]) for r in running] == [("steer", s) for s in SIX]
    assert set(result) == FIELDS
    draft = result["draft"]
    assert steps[0]["conversation_id"] == draft["conversation_id"]
    assert isinstance(draft["call_id"], str) and len(server.calls) == 1  # opening makes no call
    assert result["pairs"] == {"path": PAIRS_FILE, "count": 8}
    assert (result["name"], result["vector"], result["record"]) == ("brief", GGUF, RECORD)
    assert result["profile"] == "brief-chat" and result["warnings"] == []
    log_id = result["ended"]["log_id"]
    notices = [e["text"] for e in events if e["event"] == "notice"]
    assert notices == [
        "Drafting with drafter in a new chat.",
        "Saved local/pairs/brief.toml.",
        READING,
        ended_line(log_id),
        WROTE,
    ]
    assert [(e["done"], e["total"]) for e in events if e["event"] == "making"] == STEPS
    readout = json.loads((steering / RECORD).read_text("utf-8"))["readout"]["blocks"]
    assert result["readout"] == readout
    assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT
    assert (steering / PAIRS_FILE).stat().st_mode & 0o777 == 0o600


def test_the_terminal_prints_the_steps_and_the_done_line(steering, chat_tokenizer):
    c, _ = chain(steering, chat_tokenizer, DRAFT)
    output: list[str] = []
    try:
        assert "steer" in COMMANDS, "no /steer command"
        ChatLoop(c.session, "chat", read=lambda d: "", write=output.append).handle(
            f"/steer brief drafter chat\n{DESCRIPTION}"
        )
        log_id = next(
            line.split("/resume ")[1].split()[0]
            for line in "".join(output).splitlines()
            if "/resume " in line
        )
    finally:
        c.session.close()
    assert "".join(output).splitlines() == [
        "Drafting with drafter in a new chat.",
        *DRAFT.splitlines(),
        "Saved local/pairs/brief.toml.",
        READING,
        ended_line(log_id),
        *[f"{k} of {n}" for k, n in STEPS],
        WROTE,
        DONE,
    ]


def test_json_ends_with_the_result(steering, chat_tokenizer):
    assert "steer" in COMMANDS, "no /steer command"
    c, _ = chain(steering, chat_tokenizer, DRAFT)
    stdout = io.StringIO()
    try:
        JsonChat(c.session, io.BytesIO(), stdout).execute(
            {"command": "steer", "args": f"brief drafter chat\n{DESCRIPTION}"}
        )
    finally:
        c.session.close()
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert events[-1]["event"] == "result", events[-1]
    assert set(events[-1]["result"]) == FIELDS
    texts = "".join(e["text"] for e in events if e["event"] == "text")
    assert texts == DRAFT


def test_the_files_equal_those_made_by_hand_from_the_same_reply(steering, chat_tokenizer, tmp_path):
    """`/pairs save`, `/vector make` and the steered profile's writer, byte for byte but for the
    time."""
    from clarity_chat import steer

    c, _ = chain(steering, chat_tokenizer, DRAFT)
    try:
        click(c, f"brief drafter chat\n{DESCRIPTION}")
    finally:
        c.session.close()
    files = (PAIRS_FILE, GGUF, RECORD, PROFILE_FILE)
    clicked = tmp_path / "clicked"
    for i, name in enumerate(files):
        (clicked / str(i)).parent.mkdir(exist_ok=True)
        shutil.move(steering / name, clicked / str(i))
    c, _ = chain(steering, chat_tokenizer)
    try:
        c.run("pairs", f"save brief\n{DRAFT}", quiet)
        made = c.run("vector", "make brief hf-chat", quiet)
    finally:
        c.session.close()
    target = load_profile(steering, "chat", load_defaults(steering))
    described = steer.steered_description(
        GGUF, PAIRS_FILE, "hf-chat", maker.read_pairs(steering / PAIRS_FILE).description
    )
    text = steer.steered_profile_text(
        steering, target, GGUF, sha(steering / GGUF), 2, 1.0, described
    )
    steer.write_profile(steering, "brief-chat", text, made["record"])

    def kept(path: Path) -> Any:
        if path.suffix == ".json" or path.name == "2":
            record = json.loads(path.read_text(encoding="utf-8"))
            del record["time"], record["backend"]["server_id"]
            return record
        return path.read_bytes(), path.stat().st_mode & 0o777

    for i, name in enumerate(files):
        assert kept(clicked / str(i)) == kept(steering / name), name
    assert 'description = "Steered by local/vectors/brief-hf-chat.gguf, made from ' in text
    assert 'on hf-chat: Plain replies against ornate ones."\n' in text


def test_the_steered_chats_first_call_names_the_vector(steering, chat_tokenizer):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    try:
        click(c, f"brief drafter chat\n{DESCRIPTION}")
        call = c.run("say", "Hi.", quiet)["call"]
    finally:
        c.session.close()
    assert call["request"]["steering"] == {
        "file": GGUF,
        "sha256": sha(steering / GGUF),
        "scale": 1.0,
        "layers": [2],
    }


def test_the_draft_is_an_ordinary_call_its_chat_resumes_and_replays_identical(
    steering, chat_tokenizer
):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    try:
        result = click(c, f"brief drafter chat\n{DESCRIPTION}")
        draft = result["draft"]
        c.run("resume", result["ended"]["log_id"], quiet)
        chat = c.session.conversation
        assert chat is not None and chat.conversation_id == draft["conversation_id"]
        turns = [t.text for t in chat.path_to(chat.head)]
        assert turns == [maker.fill(DESCRIPTION), DRAFT]
        server.replies.append(DRAFT)
        assert c.run("replay", draft["call_id"], quiet)["replay"]["identical"]
    finally:
        c.session.close()


# --- Stop ---------------------------------------------------------------------------------------


def stop_on(c: Commands, kind: str, when: Any = None) -> tuple[list, Any]:
    said: list[dict[str, Any]] = []

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == kind and not said and (when is None or when(event)):
            said.append(c.run("cancel", "", quiet))

    return said, emit


def test_stop_while_drafting_saves_nothing_and_the_draft_chat_is_in_chats(steering, chat_tokenizer):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    said, emit = stop_on(c, "text")
    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == STOPPED_DRAFTING
        assert said == [{"cancelled": True, "command": "steer"}]
        chat = c.session.conversation
        assert chat is not None and chat.profile.name == "drafter"
        chats = [x["log_id"] for x in c.run("chats", "", quiet)["chats"]]
        assert chat.log.path.stem in chats
    finally:
        c.session.close()
    assert nothing_made(steering)


def test_stop_while_the_drafter_loads_takes_effect_once_it_has_started(steering, chat_tokenizer):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    said, emit = stop_on(c, "status", lambda e: e["status"] == "starting")
    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == STOPPED_DRAFTING
        assert said == [{"cancelled": True, "command": "steer"}]
        assert server.calls == [] and server.started == ["tiny"]
        assert c.run("state", "", quiet)["model"] == "ready"
    finally:
        c.session.close()
    assert nothing_made(steering)


def test_stop_as_the_draft_ends_still_stops_while_drafting(steering, chat_tokenizer):
    """A Stop after the reply's last word, before its call returns: the reply isn't
    cancelled, but the click stops there."""
    c, server = chain(steering, chat_tokenizer, DRAFT)
    texts: list[int] = []

    def after_the_text(event: dict[str, Any]) -> bool:
        return bool(texts)  # the call's record, written once the reply is done

    said, stop = stop_on(c, "record", after_the_text)

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == "text":
            texts.append(1)
        stop(event)

    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == STOPPED_DRAFTING
        assert said == [{"cancelled": True, "command": "steer"}]
    finally:
        c.session.close()
    assert nothing_made(steering)


@pytest.mark.parametrize(
    "args",
    [f"brief drafter chat\n{DESCRIPTION}", "none-such chat"],
    ids=["with-a-drafter", "two-word-chain-that-would-be-refused"],
)
def test_a_stop_kept_while_the_click_waited_its_turn_starts_no_model(
    steering, chat_tokenizer, args
):
    """Stop pressed while the click waited behind another command: the click starts
    stopped, before any check or model, and makes nothing. You asked it to stop, so that's
    what it says, even where a check would have refused."""
    import threading

    c, server = chain(steering, chat_tokenizer, DRAFT)
    kept = threading.Event()
    kept.set()
    try:
        with pytest.raises(ConfigError) as e:
            c.run("steer", args, quiet, cancel=kept)
        assert (server.started, server.calls) == ([], []), "the stopped click loaded a model"
        assert str(e.value) == "Stopped before it started: nothing was made."
        assert c.session.conversation is None
    finally:
        c.session.close()
    assert nothing_made(steering)


def test_stop_in_the_make_keeps_the_pairs_and_the_second_form_goes_on_from_them(
    steering, chat_tokenizer
):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    said, emit = stop_on(c, "making", lambda e: e["done"] == 4)
    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == (
            "Stopped: no vector was written. The pairs are saved as local/pairs/brief.toml."
        )
        assert said == [{"cancelled": True, "command": "steer"}]
        assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT
        assert not (steering / GGUF).exists() and not (steering / PROFILE_FILE).exists()
        assert c.session.backends[("transformers", "cpu")].model is None  # ty: ignore
        assert c.run("state", "", quiet)["model"] == "none"
        calls = len(server.calls)
        events: list[dict[str, Any]] = []
        result = click(c, "brief chat", events.append)
        assert result["draft"] is None and len(server.calls) == calls
        assert [e["step"] for e in events if e["event"] == "steer"] == SIX[1:2] + SIX[3:]
        assert result["pairs"] == {"path": PAIRS_FILE, "count": 8}
        assert (steering / PROFILE_FILE).is_file() and (steering / GGUF).is_file()
        assert refused(c, "brief chat") == (
            f"{GGUF} exists. Choose another name: one click never replaces a file."
        )
    finally:
        c.session.close()


READ_DONE = (
    f"Steered chat open on brief-chat. Read {PAIRS_FILE} (8 pairs); made {GGUF} (its record: "
    f"{RECORD}) and {PROFILE_FILE}."
)


def test_the_terminal_says_read_when_the_pairs_file_was_there(steering, chat_tokenizer):
    """The second form goes on from a saved file: it reads the file, so the done line says so."""
    c, _ = chain(steering, chat_tokenizer)
    write(PAIRS_FILE, DRAFT)(steering)
    output: list[str] = []
    try:
        assert "steer" in COMMANDS, "no /steer command"
        ChatLoop(c.session, "chat", read=lambda d: "", write=output.append).handle(
            "/steer brief chat"
        )
    finally:
        c.session.close()
    assert "".join(output).splitlines()[-1] == READ_DONE


def test_a_stop_in_the_make_from_a_saved_file_says_the_pairs_are_still_there(
    steering, chat_tokenizer
):
    c, _ = chain(steering, chat_tokenizer)
    write(PAIRS_FILE, DRAFT)(steering)
    said, emit = stop_on(c, "making", lambda e: e["done"] == 4)
    try:
        assert refused(c, "brief chat", emit) == (
            f"Stopped: no vector was written. The pairs are in {PAIRS_FILE}, as they were."
        )
        assert said == [{"cancelled": True, "command": "steer"}]
    finally:
        c.session.close()
    assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT


def test_draft_again_regenerates_then_goes_on_from_the_reply(steering, chat_tokenizer):
    not_toml = 'description = "Made up."\nauthor = "a test", made up\n'
    c, server = chain(steering, chat_tokenizer, not_toml, DRAFT)
    try:
        refused(c, f"brief drafter chat\n{DESCRIPTION}")
        chat = c.session.conversation
        assert chat is not None
        again = c.run("regen", "", quiet)["replies"][0]
        assert server.calls[-1]["settings"]["seed"] == 43  # the drafter's 42, then the next
        result = click(c, "brief chat")
        assert result["draft"] == {
            "conversation_id": chat.conversation_id,
            "call_id": again["call"]["call_id"],
        }
        assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT
    finally:
        c.session.close()


# --- A profile that appears while the vector is made ------------------------------------------


def test_a_profile_that_appears_mid_chain_stops_at_the_profile_step(steering, chat_tokenizer):
    c, _ = chain(steering, chat_tokenizer, DRAFT)

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == "making" and event["done"] == 16:
            write(PROFILE_FILE)(steering)

    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == (
            f"Didn't write the profile: {PROFILE_FILE} appeared while the vector was made. The "
            f"vector is made; its lines to add are in its record, {RECORD}."
        )
    finally:
        c.session.close()
    assert (steering / PROFILE_FILE).read_text("utf-8") == "made up\n"
    assert (steering / PAIRS_FILE).is_file() and (steering / GGUF).is_file()
