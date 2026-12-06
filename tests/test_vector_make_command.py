"""`/vector make NAME PROFILE`, which ends the open chat. The make reads the tiny Llama on the CPU
for real; a chat on llama.cpp runs on the fake server. Every pair here is made up."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import maker
from clarity_chat.backends import BackendError
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.json_chat import JsonChat
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests import test_vector_make
from tests.fakes import FakeBackend
from tests.test_maker_render import profile
from tests.test_pairs_command import LIST, NAME_RULE, symlink
from tests.test_vector_make import GGUF, RECORD

project = test_vector_make.project  # the tiny Llama's project: hf-chat on the CPU

USAGE = "Usage: /vector make NAME PROFILE"
STEPS = [(k, 16) for k in (2, 4, 5, 7, 8, 10, 12, 13, 15, 16)]  # today's rule: ten, the last at N
READING = "Reading 16 prompts (8 pairs) with tiny on cpu…"
SWAPPED = """\
description = "Made up: one pair, then the same pair with its sides swapped."
author = "me"
[[pair]]
message = "Name a fruit."
system = { positive = "Answer in one word.", negative = "Answer at length." }
[[pair]]
message = "Name a fruit."
system = { positive = "Answer at length.", negative = "Answer in one word." }
"""


class Server(FakeBackend):
    """The fake llama-server, which close stops as the real one's does."""

    def close(self) -> None:
        super().close()
        self.stopped = True


@pytest.fixture
def scratch(project):
    """The tiny Llama's project with brief.toml in local/pairs/."""
    folder = project / "local" / "pairs"
    folder.mkdir(parents=True)
    shutil.copy(project / "brief.toml", folder / "brief.toml")
    return project


def mixed(root: Path, tokenizer: Any) -> tuple[Commands, Server]:
    """A session whose Transformers backend is real and whose llama.cpp one is the fake."""
    session = Session(root, tokenizer_loader=lambda r, v: tokenizer)
    server = Server(["Hello.", "Hello again."], tokenizer=tokenizer)
    session.backend.close()
    session.backends[("llama.cpp", None)] = server
    session.backend = server
    return Commands(session), server


def quiet(event: dict[str, Any]) -> None:
    pass


def vector(c: Commands, args: str, events: list | None = None) -> dict[str, Any]:
    assert "vector" in COMMANDS, "no /vector command"
    try:
        return c.run("vector", args, events.append if events is not None else quiet)
    except ConfigError as e:
        pytest.fail(f"/vector refused: {e}")


def refusal(c: Commands, args: str, events: list | None = None) -> str:
    assert "vector" in COMMANDS, "no /vector command"
    with pytest.raises((ConfigError, BackendError)) as e:
        c.run("vector", args, events.append if events is not None else quiet)
    return str(e.value)


def ended_line(log_id: str) -> str:
    return (
        "This chat has ended: making a vector loads tiny, and Clarity keeps one model loaded. "
        f"It's saved; /resume {log_id} opens it again."
    )


def transformers_model(c: Commands) -> Any:
    return c.session.backends[("transformers", "cpu")].model  # ty: ignore[unresolved-attribute]


def no_vector(root: Path) -> bool:
    vectors = root / "local" / "vectors"
    return not vectors.exists() or list(vectors.iterdir()) == []


# --- Made, as the CLI makes it ---------------------------------------------------------------


def test_the_vector_and_record_equal_the_clis(scratch, chat_tokenizer, monkeypatch, tmp_path):
    monkeypatch.chdir(scratch)  # the CLI given local/pairs/brief.toml, as /vector reads it
    session = test_vector_make.session_on(scratch, chat_tokenizer)
    try:
        maker.make(session, Path("local/pairs/brief.toml"), "hf-chat")
    finally:
        session.close()
    cli = tmp_path / "cli"
    shutil.move(scratch / "local" / "vectors", cli)
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        result = vector(c, "make brief hf-chat")
    finally:
        c.session.close()
    assert (scratch / GGUF).read_bytes() == (cli / Path(GGUF).name).read_bytes()

    def kept(path: Path) -> dict[str, Any]:  # the time, and the start's random server ID
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["time"], record["backend"]["server_id"]
        return record

    assert kept(scratch / RECORD) == kept(cli / Path(RECORD).name)
    assert (result["vector"], result["record"], result["ended"]) == (GGUF, RECORD, None)
    assert (
        result["readout"] == json.loads((scratch / RECORD).read_text("utf-8"))["readout"]["blocks"]
    )


def test_the_terminal_prints_the_reading_line_the_steps_and_the_readout_whole(
    scratch, chat_tokenizer, monkeypatch
):
    real, results = maker.make_vector, []

    def kept(*args, **kwargs):
        results.append(real(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(maker, "make_vector", kept)
    c, _ = mixed(scratch, chat_tokenizer)
    output: list[str] = []
    try:
        ChatLoop(c.session, "chat", read=lambda d: "", write=output.append).handle(
            "/vector make brief hf-chat"
        )
    finally:
        c.session.close()
    assert len(results) == 1, "".join(output)
    steps = [f"{k} of {n}" for k, n in STEPS]
    readout = "\n".join(maker.readout(results[0])).splitlines()  # the snippet is 4 lines
    assert "".join(output).splitlines() == [READING, *steps, *readout]


def test_json_sends_making_events_at_todays_steps_then_state_29s_fields(scratch, chat_tokenizer):
    assert "vector" in COMMANDS, "no /vector command"
    c, _ = mixed(scratch, chat_tokenizer)
    stdout = io.StringIO()
    try:
        JsonChat(c.session, io.BytesIO(), stdout).execute(
            {"command": "vector", "args": "make brief hf-chat"}
        )
    finally:
        c.session.close()
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert events[-1]["event"] == "result", events[-1]
    making = [(e["done"], e["total"]) for e in events if e["event"] == "making"]
    assert making == STEPS
    assert [e["text"] for e in events if e["event"] == "notice"] == [READING]
    fields = {"vector", "pairs", "readout", "record", "seconds", "first_pair", "snippet"}
    assert fields | {"unsteered", "ended"} <= set(events[-1]["result"])


def test_help_has_the_vector_line(scratch, chat_tokenizer):
    c, _ = mixed(scratch, chat_tokenizer)
    lines = {x["usage"]: x["help"] for x in c.run("help", "", quiet)["commands"]}
    assert lines.get("/vector make NAME PROFILE") == (
        "make a steering vector from a pairs file with a Transformers chat profile; it ends "
        "the open chat"
    )


# --- A refused make changes nothing ----------------------------------------------------------


def broken(root: Path) -> None:
    (root / "local" / "pairs" / "broken.toml").write_text('description = "unclosed\n', "utf-8")


def vector_there(root: Path) -> None:
    (root / "local" / "vectors").mkdir(parents=True)
    (root / GGUF).write_bytes(b"made before")


def small_context(root: Path) -> None:
    profile(root, "hf-small", extra="ctx_size = 16")


def linked(root: Path) -> None:
    place = root / "local" / "pairs" / "brief.toml"
    target = root / "elsewhere.toml"
    place.rename(target)
    symlink(place, target)


REFUSALS = {
    "no arguments": ("", None, USAGE),
    "no profile": ("make brief", None, USAGE),
    "one word more": ("make brief hf-chat more", None, USAGE),
    "not make": ("build brief hf-chat", None, USAGE),
    "a name with a slash": ("make ../brief hf-chat", None, NAME_RULE),
    "no such file": (
        "make missing hf-chat",
        None,
        "No pairs file named missing in local/pairs/. Its files: brief, short_2.",
    ),
    "a link": (
        "make brief hf-chat",
        linked,
        "local/pairs/brief.toml is a link or isn't a plain file, so Clarity doesn't read it.",
    ),
    "not TOML": ("make broken hf-chat", broken, re.compile(r"local/pairs/broken\.toml.*TOML")),
    "a profile path": (
        "make brief profiles/hf-chat",
        None,
        "/vector make takes a profile name from profiles/ or local/profiles/, not a path.",
    ),
    "no such profile": (
        "make brief nothere",
        None,
        "Profile 'nothere' not found in profiles/ or local/profiles/.",
    ),
    "a llama.cpp profile": (
        "make brief chat",
        None,
        "Profile chat runs on llama.cpp; make reads the model on the Transformers backend. "
        'Use a profile with backend = "transformers".',
    ),
    "the vector exists": (
        "make brief hf-chat",
        vector_there,
        f"{GGUF} already exists, and a profile may pin it by its sha256. Rename or delete it, "
        "or rename the pairs file.",
    ),
    "a prompt past the context": (
        "make brief hf-small",
        small_context,
        re.compile(r"Pair 1's positive prompt is \d+ tokens, more than this profile's context "),
    ),
}


def chat_state(c: Commands, server: Server) -> tuple:
    chat = c.session.conversation
    assert chat is not None
    model = c.run("state", "", quiet)["model"]
    log = chat.log.path.read_bytes()
    return (chat, chat.head, dict(chat.turns), dict(chat.chat_settings), model, server.started, log)


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_refused_make_changes_nothing(scratch, chat_tokenizer, case):
    args, setup, said = REFUSALS[case]
    (scratch / "local" / "pairs" / "short_2.toml").write_text(LIST, "utf-8")
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        if setup is not None:
            setup(scratch)
        before = chat_state(c, server)
        got = refusal(c, args)
        assert got == said if isinstance(said, str) else said.search(got), got
        assert chat_state(c, server) == before
        assert c.session.conversation is before[0]
        c.run("say", "Why?", quiet)
        sent = server.calls[-1]["token_ids"]
    finally:
        c.session.close()
    other, again = mixed(scratch, chat_tokenizer)  # the same chat with no make tried
    try:
        other.run("profile", "chat", quiet)
        other.run("say", "Hi.", quiet)
        other.run("say", "Why?", quiet)
    finally:
        other.session.close()
    assert sent == again.calls[-1]["token_ids"]
    if case != "the vector exists":
        assert no_vector(scratch)


# --- The make's model doesn't start -----------------------------------------------------------


def test_a_start_that_fails_brings_the_chats_model_back(scratch, chat_tokenizer, monkeypatch):
    from clarity_chat.backends import transformers_hf

    def fails(self, *args, **kwargs):
        raise BackendError("The model didn't load (made up).")

    monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        assert refusal(c, "make brief hf-chat") == "The model didn't load (made up)."
        assert c.session.conversation is chat
        assert c.session.backend is server and server.started == ["tiny", "tiny"]
        assert c.run("state", "", quiet)["model"] == "ready"
        assert c.run("say", "Why?", quiet)["call"]["output_text"] == "Hello again."
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_a_make_too_large_for_the_gpu_is_refused_before_its_model_loads(
    scratch, chat_tokenizer, monkeypatch
):
    """The make starts its model through the backend's start, so the same memory refusal
    stops it. A made-up 16.4 GB file beside the tiny weights stands for a large model."""
    torch = pytest.importorskip("torch")
    from clarity_chat.backends import transformers_hf
    from tests.test_maker_render import HF_CHAT
    from tests.test_transformers import GPU, sparse, too_large

    profile(scratch, extra="ctx_size = 256", text=HF_CHAT.replace('"cpu"', '"mps"'))
    sparse(scratch / "models" / "tiny-hf" / "extra.safetensors", 16_400_000_000)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)  # on any machine
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: GPU)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        assert refusal(c, "make brief hf-chat") == too_large("tiny")
        backend = c.session.backends.get(("transformers", "mps"))
        assert backend is None or backend.model is None  # ty: ignore[unresolved-attribute]
        assert c.session.conversation is chat and c.session.backend is server
    finally:
        c.session.close()
    assert no_vector(scratch)


# --- The chat is ended, and resumes as it was -----------------------------------------------


def test_once_started_the_chat_is_ended_and_its_attachments_dropped(
    scratch, chat_tokenizer, tmp_path
):
    note = tmp_path / "note.txt"
    note.write_text("A made-up note about kettles.\n", encoding="utf-8")
    c, server = mixed(scratch, chat_tokenizer)
    events: list[dict[str, Any]] = []
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        c.run("title", "Kettles", quiet)
        waiting = c.run("attach", str(note), quiet)["pending"]
        chat = c.session.conversation
        assert chat is not None
        log, log_id = chat.log.path.read_bytes(), chat.log.path.stem
        result = vector(c, "make brief hf-chat", events)
        assert result["ended"] == {"log_id": log_id, "title": "Kettles", "dropped": waiting}
        assert chat.log.path.read_bytes() == log
        notices = [e["text"] for e in events if e["event"] == "notice"]
        dropped = (
            "Not kept: note.txt, waiting for your next message. An attachment is logged only "
            "with the message it's sent with."
        )
        assert notices == [READING, ended_line(log_id), dropped]
        state = c.run("state", "", quiet)
        assert (state["model"], state["model_name"], state["conversation_id"]) == (
            "none",
            None,
            None,
        )
        assert transformers_model(c) is None
    finally:
        c.session.close()


def test_the_ended_chat_resumes_as_it_was_and_each_call_replays_identical(scratch, chat_tokenizer):
    """A chat on the make's own profile: one rule for every case."""
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "hf-chat", quiet)
        c.run("say", "Boil an egg?", quiet)
        c.run("say", "Pack for a hike?", quiet)
        chat = c.session.conversation
        assert chat is not None
        head, turns, path = chat.head, {k: t.text for k, t in chat.turns.items()}, chat.log.path
        assert vector(c, "make brief hf-chat")["ended"]["log_id"] == path.stem
        assert c.session.conversation is None and transformers_model(c) is None
        resumed = c.run("resume", path.stem, quiet)
        chat = c.session.conversation
        assert chat is not None and chat.head == head
        assert {k: t.text for k, t in chat.turns.items()} == turns
        assert resumed["differ"]["count"] == 0, resumed["differ"]
        calls = [r["call_id"] for r in read_records(path) if r["type"] == "call"]
        assert len(calls) == 2
        for call in calls:
            assert c.run("replay", call, quiet)["replay"]["identical"], call
    finally:
        c.session.close()


def test_the_embedder_stops_with_the_chat(scratch, chat_tokenizer):
    """Meaning search's embedder goes with the chat, so its memory is free too."""
    from tests.conftest import CHAT_PROFILE
    from tests.fakes import FakeEmbedder

    meaning = CHAT_PROFILE + '\n[documents]\nsearch_method = "meaning"\n'
    (scratch / "profiles" / "meaning.toml").write_text(meaning, encoding="utf-8")
    embedder = FakeEmbedder()
    c, _ = mixed(scratch, chat_tokenizer)
    c.session._embedder = embedder  # ty: ignore[invalid-assignment]
    try:
        c.run("profile", "meaning", quiet)  # a chat that searches by meaning keeps it running
        assert embedder.closed == 0
        vector(c, "make brief hf-chat")
        assert embedder.closed == 1
    finally:
        c.session.close()


# --- Stopped, or refused while reading --------------------------------------------------------


def test_a_cancel_while_reading_writes_nothing_and_frees_the_model(scratch, chat_tokenizer):
    c, _ = mixed(scratch, chat_tokenizer)
    events: list[dict[str, Any]] = []

    def emit(event: dict[str, Any]) -> None:
        events.append(event)
        if event["event"] == "making" and event["done"] == 4:
            assert c.run("cancel", "", quiet) == {"cancelled": True, "command": "vector"}

    try:
        c.run("profile", "chat", quiet)
        assert "vector" in COMMANDS, "no /vector command"
        with pytest.raises(ConfigError) as e:
            c.run("vector", "make brief hf-chat", emit)
        assert str(e.value) == "Stopped: no vector was written."
        assert [e["done"] for e in events if e["event"] == "making"] == [2, 4]
        assert c.session.conversation is None and transformers_model(c) is None
        assert c.run("state", "", quiet)["model"] == "none"
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_a_read_refusal_writes_nothing_and_frees_the_model(scratch, chat_tokenizer):
    (scratch / "local" / "pairs" / "swapped.toml").write_text(SWAPPED, "utf-8")
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        assert refusal(c, "make swapped hf-chat") == (
            "At block 1 the pairs' differences add up to zero, so there's no direction to add; "
            "check for a pair written twice with its sides swapped."
        )
        assert transformers_model(c) is None
        assert c.run("state", "", quiet)["model"] == "none"
    finally:
        c.session.close()
    assert no_vector(scratch)


# --- After a make: a llama.cpp chat starts as a fresh Clarity's would -------------------------


def test_after_a_make_a_llama_cpp_profile_starts_as_a_fresh_claritys_would(scratch, chat_tokenizer):
    def started(c: Commands, server: Server) -> tuple:
        result = c.run("profile", "chat", quiet)
        call = c.run("say", "Hi.", quiet)["call"]
        assert c.session.conversation is not None
        records = read_records(c.session.conversation.log.path)
        first = next(r for r in records if r["type"] == "conversation")
        same = {k: first[k] for k in ("profile", "settings", "ctx_size", "model", "warnings")}
        start = {k: v for k, v in (server.record or {}).items() if k != "server_id"}  # fake's count
        return result["warnings"], server.ctx_sizes[-1], start, same, call["prompt_ids"]

    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("set", "temperature 0.2", quiet)
        vector(c, "make brief hf-chat")
        after = started(c, server)
        assert transformers_model(c) is None
    finally:
        c.session.close()
    fresh, again = mixed(scratch, chat_tokenizer)
    try:
        assert after == started(fresh, again)
    finally:
        fresh.session.close()


def test_the_record_is_the_made_one_and_the_result_is_plain_data(scratch, chat_tokenizer):
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        result = vector(c, "make brief hf-chat")
    finally:
        c.session.close()
    json.dumps(result)
    digest = hashlib.sha256((scratch / GGUF).read_bytes()).hexdigest()
    assert f'sha256 = "{digest}"' in result["snippet"]
    assert set(result) == {f.name for f in dataclasses.fields(maker.Made)}
