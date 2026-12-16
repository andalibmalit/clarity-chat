"""A chat's model file changed while its llama-server runs.

llama-server maps the GGUF shared, so a write in place (`cp` over it, which keeps the inode)
changes the weights the running server reads, and the lock's sha256 would no longer name
them. `clarity fetch` replaces the file by rename (a new inode), and the server goes on
reading the old file. So Clarity holds the server's file open, and before each call another
size or modified time there stops the model and refuses the call, with nothing logged, even
after a fetch put a new file at the path. Start the model again checks the file's bytes
first.
The real llama.cpp backend on the fake llama-server (tests/fake_llama.py).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.backends import BackendError
from clarity_chat.commands import Commands
from clarity_chat.logs import read_records
from clarity_chat.models import read_lock, sha256_file, write_lock_entry
from tests.fake_llama import fake_llama, startup
from tests.test_meaning import raised
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import backend_on, quiet, say, session_on
from tests.test_steering_llama_cpp import model_like

SRC = Path(__file__).parent.parent / "src" / "clarity_chat"


@pytest.fixture
def chat(monkeypatch, root, tiny_tokenizer):
    """The command table over a chat on the `steered` profile (llama.cpp, the made-up tiny
    model), with one reply."""
    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    steered(root, backend="llama.cpp")
    entry = read_lock(root)["models"]["tiny"]
    entry["gguf"]["sha256"] = sha256_file(gguf(root))  # the fake fetch writes zeros
    write_lock_entry(root, "tiny", entry)
    session = session_on(root, tiny_tokenizer)
    c = Commands(session)
    c.run("profile", "steered", quiet)
    say(c, "Hello there")
    yield c
    session.close()


def gguf(root: Path) -> Path:
    return root / "models" / "tiny" / "tiny-bf16.gguf"


def later(path: Path) -> None:
    """The modified time a second on, as a write a moment later leaves it."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))


def written_in_place(root: Path) -> str:
    """Other bytes of the same size, written over the file (as `cp` does): same inode."""
    path = gguf(root)
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    later(path)
    return f"{path} changed while the model ran: its modified time"


def grown_in_place(root: Path) -> str:
    path = gguf(root)
    with path.open("ab") as f:
        f.write(b"more")
    return f"{path} changed while the model ran: its size"


def touched(root: Path) -> str:
    """Its time changed, its bytes the same (`touch`): a stat can't tell this from a write."""
    path = gguf(root)
    later(path)
    return f"{path} changed while the model ran: its modified time"


def fetched_again(root: Path) -> str:
    """Other bytes of the same size, put in place by rename as `clarity fetch` does, with
    its lock entry written. Returns the new file's sha256."""
    path = gguf(root)
    data = path.read_bytes()
    new = path.with_suffix(".part")
    new.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    os.replace(new, path)
    entry = read_lock(root)["models"]["tiny"]
    stat = path.stat()
    digest = sha256_file(path)
    entry["gguf"].update(sha256=digest, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    write_lock_entry(root, "tiny", entry)
    return digest


def log_of(c: Commands) -> Path:
    assert c.session.conversation is not None
    return c.session.conversation.log.path


def records(c: Commands) -> list[dict[str, Any]]:
    return list(read_records(log_of(c)))


def refused_and_stopped(
    c: Commands, run, sentence: str, events: list[dict[str, Any]]
) -> BackendError:
    """`run` raised the sentence, the model is stopped, the page was told, and the log holds
    nothing new. Returns the error."""
    before = records(c)
    error = raised(run)
    assert isinstance(error, BackendError), f"not refused: {error!r}"
    assert sentence in str(error)
    assert error.server_stopped
    assert c.session.backend.stopped
    assert {"event": "status", "status": "stopped"} in events
    assert records(c) == before
    return error


# --- a call --------------------------------------------------------------------------------

CALLS = {
    "a message": lambda c, emit: c.run("say", "Hello again", emit),
    "an edit": lambda c, emit: c.run("edit", "Hello again", emit),
    "a replay in the chat": lambda c, emit: c.run("replay", "", emit),
}
FAULTS = {
    "written in place": written_in_place,
    "grown in place": grown_in_place,
    "touched": touched,
}


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("call", CALLS)
def test_a_call_after_the_model_file_changed_in_place_stops_the_model_and_logs_nothing(
    chat, root, call, fault
):
    sentence = FAULTS[fault](root)
    events: list[dict[str, Any]] = []
    error = refused_and_stopped(chat, lambda: CALLS[call](chat, events.append), sentence, events)
    assert "so Clarity stopped the model. Nothing was sent. Start the model again" in str(error)


def test_a_message_refused_for_the_model_file_keeps_its_attachments_waiting(chat, root):
    """Nothing was sent, so the attachments wait for the message sent again. The made-up
    model reads text, which can't attach, so one waits as attach leaves it: the refusal
    comes before say reads it."""
    pending = [{"name": "notes.md", "unit": "line", "first": 1, "last": 2}]
    chat.session.conversation.pending = list(pending)
    sentence = written_in_place(root)
    events: list[dict[str, Any]] = []
    refused_and_stopped(chat, lambda: CALLS["a message"](chat, events.append), sentence, events)
    assert chat.session.conversation.pending == pending


def test_new_replies_after_the_model_file_changed_in_place_stop_before_the_first(chat, root):
    """/regen 3, as Compare's Add a seed asks: the first is refused, as a first reply's
    failure is, and the rest aren't tried."""
    sentence = written_in_place(root)
    events: list[dict[str, Any]] = []
    refused_and_stopped(chat, lambda: chat.run("regen", "3", events.append), sentence, events)


def test_a_sweep_after_the_model_file_changed_in_place_stops_the_model(chat, root):
    """/sweep and Try strengths start the model at each strength: the start refuses the
    changed file with the fetch hint, and stops the model the chat ran on."""
    written_in_place(root)
    events: list[dict[str, Any]] = []
    calls = [r for r in records(chat) if r["type"] == "call"]
    result = chat.run("sweep", "steering_scale 2", events.append)
    assert "sha256 isn't the one in" in result["stopped"]
    assert "clarity fetch tiny" in result["stopped"]
    assert result["server_stopped"]
    assert chat.session.backend.stopped
    assert [r for r in records(chat) if r["type"] == "call"] == calls


def test_a_batch_run_after_the_model_file_changed_in_place_stops_with_no_call_on_it(
    root, tiny_tokenizer, monkeypatch
):
    """A run's calls must all use one server and one file: the change stops the run, and no
    call after it is logged."""
    from clarity_chat.batch import RunError, run_batch

    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    steered(root, backend="llama.cpp")
    session = session_on(root, tiny_tokenizer)
    (root / "openings.txt").write_text("Hello there\n---\nGood morning\n", encoding="utf-8")
    real_say, said = session.say, []

    def say_then_write(*args, **kwargs):
        said.append(real_say(*args, **kwargs))
        written_in_place(root)
        return said[-1]

    monkeypatch.setattr(session, "say", say_then_write)
    run_dir = root / "runs" / "run-test"
    error = raised(
        lambda: run_batch(
            session, "run-test", run_dir, root / "openings.txt", ["steered"], 1, lambda _: None
        )
    )
    assert isinstance(error, RunError)
    assert len(said) == 1
    calls = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "call"]
    assert [c["call_id"] for c in calls] == [said[0].record["call_id"]]
    session.close()


def test_a_start_again_after_a_touch_goes_on(chat, root):
    """A touch stops the model at the next call, since a stat can't tell it from a write.
    Start the model again hashes the file, finds its bytes unchanged, and goes on."""
    touched(root)
    assert isinstance(raised(lambda: chat.run("say", "Hello again", quiet)), BackendError)
    chat.run("resume", log_of(chat).stem, quiet)
    assert not chat.session.backend.stopped
    say(chat, "Hello again")


def test_a_start_again_after_a_write_in_place_is_refused_until_a_fetch(chat, root):
    written_in_place(root)
    raised(lambda: chat.run("say", "Hello again", quiet))
    again = raised(lambda: chat.run("resume", log_of(chat).stem, quiet))
    assert "sha256 isn't the one in" in str(again)
    assert "clarity fetch tiny" in str(again)


@pytest.mark.parametrize("call", ["a message", "a replay in the chat"])
def test_a_write_in_place_during_a_reply_flags_its_call_and_stops_the_model(
    chat, root, call, monkeypatch
):
    """Written once the request is on its way, after the check before the call: the reply
    may come from either version of the file. It's complete, so its call is logged, with
    the check failed, and the model stops as before a call."""
    from clarity_chat.backends import llama_cpp

    stream = llama_cpp.httpx.stream

    def written_as_it_sends(*args, **kwargs):
        written_in_place(root)
        return stream(*args, **kwargs)

    monkeypatch.setattr(llama_cpp.httpx, "stream", written_as_it_sends)
    out = CALLS[call](chat, quiet)
    record = out["call"] if call == "a message" else out["replay"]
    assert "check_failed:model_file" in record["flags"]
    assert record["checks"]["model_file"] == {"ok": False, "changed": "modified time"}
    assert chat.session.backend.stopped


def test_a_reply_cancelled_after_a_write_in_place_flags_its_call(chat, root):
    """A cancelled reply is logged too, so it's checked as one."""
    import threading

    cancel = threading.Event()

    def write_and_cancel(*args: Any) -> None:
        if not cancel.is_set():
            written_in_place(root)
            cancel.set()

    outcome = chat.session.say("Hello again", on_text=write_and_cancel, cancel=cancel)
    assert outcome.record["stop_type"] == "cancelled"
    assert "check_failed:model_file" in outcome.record["flags"]
    assert chat.session.backend.stopped


def test_a_reply_on_an_unchanged_file_passes_the_check(chat):
    assert say(chat, "Hello again")["checks"]["model_file"] == {"ok": True}


@pytest.mark.parametrize("how", ["closed", "stopped by the check"])
def test_a_stopped_server_lets_go_of_its_model_file(chat, root, how):
    """The file is held only while the server runs: a stopped one keeps no descriptor, so
    a chat that starts the model many times doesn't run out of them."""
    backend = chat.session.backend
    server = backend.server
    held = server.held
    assert held is not None
    os.fstat(held)  # open
    if how == "closed":
        backend.close()
    else:
        assert backend.check_model_file() == {"ok": True}
        later(gguf(root))
        assert backend.check_model_file() == {"ok": False, "changed": "modified time"}
    assert server.held is None
    with pytest.raises(OSError):
        os.fstat(held)


# --- a restart in the chat ------------------------------------------------------------------


@pytest.mark.parametrize("command", ["ctx_size 4096", "steering_scale 2"])
def test_a_restart_after_the_model_file_changed_in_place_stops_the_model(chat, root, command):
    """The restart is refused with the fetch hint, as before, and the model the chat ran on
    stops too: its server reads the new bytes."""
    written_in_place(root)
    events: list[dict[str, Any]] = []
    sentence = f"{gguf(root)} changed since it was fetched: its sha256 isn't the one in"
    error = refused_and_stopped(
        chat, lambda: chat.run("set", command, events.append), sentence, events
    )
    assert "so Clarity stopped the model." in str(error)


def test_a_restart_refused_for_a_moved_pin_leaves_the_model_running(chat, root):
    """A refusal that isn't about the file in place stops nothing."""
    entry = read_lock(root)["models"]["tiny"]
    entry["revision"] = "1" * 40
    write_lock_entry(root, "tiny", entry)
    refused = raised(lambda: chat.run("set", "ctx_size 4096", quiet))
    assert "clarity fetch tiny" in str(refused)
    assert not chat.session.backend.stopped


def test_a_restart_refused_for_a_moved_pin_after_a_touch_says_why_the_model_stopped(chat, root):
    """The pin's refusal comes before the file is hashed, so the touch can't be told from a
    write: the model stops, and the refusal says it's for the file, not the pin."""
    said = touched(root)
    entry = read_lock(root)["models"]["tiny"]
    entry["revision"] = "1" * 40
    write_lock_entry(root, "tiny", entry)
    refused = str(raised(lambda: chat.run("set", "ctx_size 4096", quiet)))
    assert "clarity fetch tiny" in refused
    assert f"{said} isn't the one it started with. llama-server reads the file" in refused
    assert chat.session.backend.stopped


# --- a failed start brings the chat's own model back ----------------------------------------


@pytest.fixture
def hf_fails(chat, root, tiny_tokenizer, monkeypatch):
    """The chat, in a session that picks each profile's backend, with a Transformers
    profile on the same model whose start fails: /profile to it brings the chat's llama.cpp
    model back."""
    from clarity_chat.backends import transformers_hf
    from clarity_chat.session import Session

    def fails(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
    steered(root, "hf")
    session = Session(root, tokenizer_loader=lambda r, v: tiny_tokenizer)
    c = Commands(session)
    c.run("resume", log_of(chat).stem, quiet)
    yield c
    session.close()


def test_a_restore_after_the_model_file_changed_is_refused_and_ends_the_chat(hf_fails, root):
    """Bringing the chat's model back checks its file as any start in a chat does: other
    bytes are refused with the fetch hint, after the first failure, and no chat runs."""
    written_in_place(root)
    error = raised(lambda: hf_fails.run("profile", "hf", quiet))
    assert isinstance(error, BackendError), f"not refused: {error!r}"
    assert "tiny didn't start (RuntimeError: out of memory)." in str(error)
    assert "Restarting tiny for the current conversation failed too" in str(error)
    assert f"{gguf(root)} changed since it was fetched: its sha256 isn't the one in" in str(error)
    assert hf_fails.session.conversation is None


def test_a_restore_after_a_touch_goes_on_and_the_next_reply_says_so(hf_fails, root):
    """A touched file is hashed, its new time recorded, and the chat goes on: the next
    reply carries the line, and the one after doesn't."""
    touched(root)
    error = raised(lambda: hf_fails.run("profile", "hf", quiet))
    assert "tiny didn't start" in str(error)
    assert hf_fails.session.conversation is not None
    assert read_lock(root)["models"]["tiny"]["gguf"]["mtime_ns"] == gguf(root).stat().st_mtime_ns
    said = say(hf_fails, "Hello again")["warnings"]
    assert any("modified time changed" in line for line in said), said
    assert say(hf_fails, "And again")["warnings"] == []


# --- a fetch by rename: the server reads its old file ---------------------------------------


def test_a_call_after_a_fetch_runs_on_the_old_file_and_logs_its_sha256(chat, root):
    """The server still reads the file it started on, so the call goes on, and logs the
    sha256 of the bytes it ran on, not the new file's."""
    old = [r for r in records(chat) if r["type"] == "call"][-1]["model"]["gguf_sha256"]
    new = fetched_again(root)
    assert new != old
    assert say(chat, "Hello again")["model"]["gguf_sha256"] == old
    assert not chat.session.backend.stopped


def test_a_call_after_a_write_in_place_and_then_a_fetch_stops_the_model(chat, root):
    """A `cp` over the file changes the bytes the server reads. A fetch after it puts a new
    file at the path, but the server still reads the written one: the call is refused, and
    Start the model again runs the fetched file."""
    sentence = written_in_place(root)
    new = fetched_again(root)
    events: list[dict[str, Any]] = []
    refused_and_stopped(
        chat, lambda: chat.run("say", "Hello again", events.append), sentence, events
    )
    chat.run("resume", log_of(chat).stem, quiet)
    assert say(chat, "Hello again")["model"]["gguf_sha256"] == new


@pytest.mark.parametrize("command", ["ctx_size 4096", "steering_scale 2"])
def test_a_restart_after_a_fetch_logs_the_new_file_s_sha256(chat, root, command):
    """A new size or strength starts the fetched file, and the next call logs its sha256."""
    new = fetched_again(root)
    chat.run("set", command, quiet)
    assert say(chat, "Hello again")["model"]["gguf_sha256"] == new


# --- every way a call reaches llama-server is checked ---------------------------------------


def test_the_backend_refuses_a_call_on_a_file_written_in_place(root, tiny_tokenizer, monkeypatch):
    """The backend's own check, under the session's: a caller that skips the session's still
    can't send a call to a server whose file changed under it."""
    steer_root(root)
    model_like(root)
    fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    plain = steered(root, "plain", steering="", scale=None, backend="llama.cpp")
    backend = backend_on(root)
    session = session_on(root, tiny_tokenizer, backend)
    session.new_conversation(plain)
    sentence = written_in_place(root)
    assert session.conversation is not None
    settings, _ = session.resolve_settings(session.conversation.settings, None)
    values = {name: setting.value for name, setting in settings.items()}
    error = raised(lambda: backend.complete([1, 2], values, []))
    assert isinstance(error, BackendError)
    assert sentence in str(error)
    assert backend.stopped
    session.close()


def functions() -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Every function in src/, nested ones and module-level ones included, as Class.method
    or module.function."""
    found = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append((f"{prefix}.{child.name}", child))
                walk(child, f"{prefix}.{child.name}")
            else:
                walk(child, prefix)

    for path in sorted(SRC.rglob("*.py")):
        walk(ast.parse(path.read_text(encoding="utf-8")), path.stem)
    return found


def lines_calling(function: ast.AST, name: str, on_self: bool = False) -> list[int]:
    """The lines in function that call .name(), on self alone if on_self."""
    return [
        call.lineno
        for call in ast.walk(function)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == name
        and (
            not on_self or (isinstance(call.func.value, ast.Name) and call.func.value.id == "self")
        )
    ]


def checked_first(function: ast.AST, name: str) -> bool:
    """function checks the model file on a line before its first self.name() call."""
    checks = lines_calling(function, "_check_weights", on_self=True)
    return bool(checks) and min(checks) < min(lines_calling(function, name, on_self=True))


def test_every_caller_of_complete_checks_the_model_file_first():
    """A new way to send a call must check the file before it begins its record: add it
    here with a test above. The backend refuses anyway, but by then a caller may have
    logged a turn or a call. Session.call begins the turn and the record, so each of its
    callers checks first; Session.replay sends from the log, and checks itself."""
    every = functions()
    complete = {name for name, f in every if lines_calling(f, "complete")}
    assert complete == {"Session.call", "Session.replay"}
    replay = dict(every)["Session.replay"]
    checks = lines_calling(replay, "_check_weights", on_self=True)
    assert checks and min(checks) < min(lines_calling(replay, "complete"))
    callers = {
        name: f
        for name, f in every
        if name.startswith("Session.") and lines_calling(f, "call", on_self=True)
    }
    assert set(callers) == {
        "Session.say",
        "Session.regen",
        "Session.edit",
        "Session.continue_reply",
    }
    unchecked = [name for name, f in callers.items() if not checked_first(f, "call")]
    assert unchecked == []
