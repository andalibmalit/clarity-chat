"""`clarity replay` finds a call's model by its file: the call's name has its file, another
name has it, the call's name has another file, or neither (the pins are listed). In a
conversation, replay runs on the conversation's model and records `model_used`.

A scratch root with made-up model entries; made-up text only.
"""

from __future__ import annotations

import json

import pytest

from clarity_chat import cli
from clarity_chat.replay import model_for_call
from clarity_chat.session import Session
from tests.conftest import MODELS
from tests.fakes import FakeBackend

SHA = "0" * 64  # fake_fetch's gguf sha256
OTHER_SHA = "1" * 64
PINS = {
    "route": "convert",
    "repo": "test/tiny",
    "revision": "0123456789abcdef0123456789abcdef01234567",
    "tokenizer_repo": "test/tiny",
    "tokenizer_revision": "0123456789abcdef0123456789abcdef01234567",
}


def lock_of(**files) -> dict:
    """Lock entries by name: each the call's pins, with this gguf sha256."""
    return {name: {**PINS, "gguf": {"sha256": sha}} for name, sha in files.items()}


CALL = {"name": "tiny", **PINS, "gguf_sha256": SHA}


# --- the rule, alone ------------------------------------------------------------------------


def test_the_calls_own_name_wins_when_it_has_the_file():
    assert model_for_call(CALL, "llama.cpp", lock_of(aaa=SHA, tiny=SHA)) == "tiny"


def test_another_name_with_the_file_is_found_the_first_in_sorted_order():
    assert model_for_call(CALL, "llama.cpp", lock_of(zed=SHA, mid=SHA, other=OTHER_SHA)) == "mid"
    assert model_for_call(CALL, "llama.cpp", lock_of(tiny=OTHER_SHA, zed=SHA)) == "zed"


def test_the_calls_name_with_another_file_and_no_match_runs_on_that_name():
    assert model_for_call(CALL, "llama.cpp", lock_of(tiny=OTHER_SHA, b=OTHER_SHA)) == "tiny"


def test_no_name_and_no_file_is_none():
    assert model_for_call(CALL, "llama.cpp", lock_of(b=OTHER_SHA)) is None
    assert model_for_call(CALL, "llama.cpp", {}) is None


def test_tokenizer_pins_are_not_compared():
    lock = {"twin": {**PINS, "tokenizer_revision": "f" * 40, "gguf": {"sha256": SHA}}}
    assert model_for_call(CALL, "llama.cpp", lock) == "twin"


def test_transformers_matches_the_source_weights_not_the_gguf():
    """Transformers loads the source weights: the same repo and revision match."""
    lock = lock_of(twin=OTHER_SHA)
    assert model_for_call(CALL, "transformers", lock) == "twin"
    assert model_for_call(CALL, "llama.cpp", lock) is None
    moved = {"twin": {**PINS, "revision": "f" * 40, "gguf": {"sha256": SHA}}}
    assert model_for_call(CALL, "transformers", moved) is None


def test_a_call_without_gguf_sha256_matches_by_name():
    """Every Clarity log records gguf_sha256; one another program wrote may not."""
    call = {k: v for k, v in CALL.items() if k != "gguf_sha256"}
    assert model_for_call(call, "llama.cpp", lock_of(tiny=OTHER_SHA, aaa=SHA)) == "tiny"
    assert model_for_call(call, "llama.cpp", lock_of(aaa=SHA)) is None


# --- clarity replay --------------------------------------------------------------------------


@pytest.fixture
def logged(fetched_root, tiny_tokenizer):
    """A log with one call on tiny, made in a chat; returns (root, log path, call ID)."""
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(
        fetched_root,
        backend=backend,
        logs_dir=fetched_root / "logs",
        tokenizer_loader=lambda r, v: tiny_tokenizer,
    )
    conversation = session.new_conversation("text")
    call_id = session.say("Hi").record["call_id"]
    session.close()
    return fetched_root, conversation.log.path, call_id


def models_toml(root, *names: str) -> None:
    """models.toml with tiny's entry under each of `names`."""
    body = MODELS.split("\n", 1)[1]
    (root / "models.toml").write_text("".join(f"[{n}]\n{body}" for n in names), "utf-8")


def set_lock(root, **sha: str) -> None:
    """Each named lock entry as tiny's, with this sha256; tiny's own entry removed unless named."""
    path = root / "local" / "models.lock"  # where the fetch wrote
    lock = json.loads(path.read_text(encoding="utf-8"))
    tiny = lock["models"]["tiny"]
    lock["models"] = {
        n: {**tiny, "name": n, "gguf": {**tiny["gguf"], "sha256": s}} for n, s in sha.items()
    }
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")


def replay(monkeypatch, tokenizer, root, log, call_id, capsys, replies=(" Hello!",)):
    """`clarity replay LOG CALL_ID` on the fake backend: (exit status, output, backend)."""
    backend = FakeBackend(list(replies), tokenizer=tokenizer)

    def session(root, logs_dir, on_server=None):
        return Session(
            root, backend=backend, logs_dir=logs_dir, tokenizer_loader=lambda r, v: tokenizer
        )

    monkeypatch.setattr(cli, "Session", session)
    status = cli.main(["--root", str(root), "replay", str(log), call_id])
    return status, capsys.readouterr(), backend


def replays(log) -> list[dict]:
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["type"] == "replay"]


def test_replay_uses_the_calls_name_when_it_has_the_calls_file(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    models_toml(root, "aaa", "tiny")
    set_lock(root, aaa=SHA, tiny=SHA)
    status, out, backend = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 0 and backend.started == ["tiny"]
    assert replays(log)[-1].get("model_used") == "tiny"
    assert "Replayed on" not in out.out


def test_replay_uses_another_name_with_the_calls_file_and_says_so(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    models_toml(root, "renamed", "zzz")
    set_lock(root, renamed=SHA, zzz=SHA)
    status, out, backend = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 0, out.err
    assert backend.started == ["renamed"]
    assert replays(log)[-1].get("model_used") == "renamed"
    assert "Replayed on renamed, the models.toml entry with this call's file" in out.out


def test_replay_on_another_name_whose_file_is_missing_says_so(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    models_toml(root, "renamed")
    set_lock(root, renamed=SHA)
    (root / "models" / "tiny" / "tiny-bf16.gguf").unlink()
    status, out, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 1 and "is missing" in out.err


def test_replay_on_the_calls_name_with_another_file_lists_the_difference(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    models_toml(root, "tiny", "other")
    set_lock(root, tiny=OTHER_SHA, other=OTHER_SHA)
    status, out, backend = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert backend.started == ["tiny"]
    record = replays(log)[-1]
    assert record.get("model_used") == "tiny"
    assert "gguf_sha256" in record["differences"]


def test_replay_with_no_name_and_no_file_lists_the_pins(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    models_toml(root, "other")
    set_lock(root, other=OTHER_SHA)
    status, out, backend = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 1 and backend.started == []
    for key in (*PINS, "gguf_sha256"):
        assert key in out.err, key
    for value in (*PINS.values(), SHA, "f" * 40):  # f*40: converted_with's llama.cpp commit
        assert value in out.err, value
    assert "add an entry to local/models.toml with this route, repo, revision," in out.err
    assert "its file and sha256). Then fetch it." in out.err
    assert "isn't in models.toml" not in out.err


def test_replay_with_no_name_and_no_file_names_a_gguf_route_call_s_file(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["model"] |= {"route": "gguf", "file": "made-up-Q4_K_M.gguf"}
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    models_toml(root, "other")
    set_lock(root, other=OTHER_SHA)
    status, out, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 1 and "made-up-Q4_K_M.gguf" in out.err


def test_in_a_conversation_replay_is_as_before_with_model_used(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!", " Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    session.say("Hi")
    record = session.replay_current()
    assert record["identical"] and record.get("model_used") == "tiny"


# --- Transformers entries, a conversation's model, a name not fetched, pins and escapes


def test_transformers_matches_only_an_entry_with_the_source_weights():
    """A source repo can hold a .gguf too, so an entry fetched as a ready-made GGUF
    from it has the same repo and revision but not the weights Transformers loads."""
    lock = {"a-gguf": {**PINS, "route": "gguf", "gguf": {"sha256": SHA}}, "z": PINS}
    assert model_for_call(CALL, "transformers", lock) == "z"


def as_transformers(log) -> None:
    """The log's call as a Transformers call (the fake replays it all the same)."""
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["backend"] = {"backend": "transformers", "device": "cpu"}
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_transformers_replay_uses_another_name_with_the_calls_source_weights(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    """Two converted entries with the call's source weights but other GGUFs; the call's
    name is gone. Transformers matches on the source weights, so the first is used."""
    root, log, call_id = logged
    as_transformers(log)
    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    models_toml(root, "aaa", "bbb")
    set_lock(root, aaa=OTHER_SHA, bbb="2" * 64)
    path = root / "local" / "models.lock"  # where the fetch wrote
    lock = json.loads(path.read_text(encoding="utf-8"))
    for entry in lock["models"].values():
        entry["source_dir"] = "source"
    path.write_text(json.dumps(lock), encoding="utf-8")
    status, out, backend = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert backend.started == ["aaa"], out.err
    assert replays(log)[-1].get("model_used") == "aaa"


def test_a_transformers_replay_with_a_torch_that_won_t_import_says_how_to_reinstall_it(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    """A replay starts its backend without a new chat's memory check, so the start itself
    says it, and the command stops with exit 1 rather than a traceback."""
    from clarity_chat import steer
    from clarity_chat.backends.transformers_hf import TransformersBackend
    from tests.test_transformers import REINSTALL_LINE, torch_import_raises

    root, log, call_id = logged
    as_transformers(log)
    path = root / "local" / "models.lock"
    lock = json.loads(path.read_text(encoding="utf-8"))
    (root / "source").mkdir()
    (root / "source" / "config.json").write_text("{}", encoding="utf-8")
    lock["models"]["tiny"]["source_dir"] = "source"
    path.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    torch_import_raises(monkeypatch, OSError("dlopen(libtorch_cpu.dylib, 0x0006): made-up"))
    backend = TransformersBackend("cpu", 512)

    def session(root, logs_dir, on_server=None):
        return Session(
            root, backend=backend, logs_dir=logs_dir, tokenizer_loader=lambda r, v: tiny_tokenizer
        )

    monkeypatch.setattr(cli, "Session", session)
    try:
        status = cli.main(["--root", str(root), "replay", str(log), call_id])
    except OSError as e:
        status = repr(e)
    said = (
        "Clarity couldn't import torch (dlopen(libtorch_cpu.dylib, 0x0006): made-up). "
        f"{REINSTALL_LINE}"
    )
    err = capsys.readouterr().err
    assert (status, said in err) == (1, True), err


def test_in_a_conversation_the_conversations_model_is_used(logged, tiny_tokenizer):
    """Resumed after the entry's file changed, while another entry has the call's
    old file, /replay still runs on the conversation's model and lists the file."""
    root, log, call_id = logged
    models_toml(root, "tiny", "twin")
    set_lock(root, tiny=OTHER_SHA, twin=SHA)
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.resume(log)
    record = session.replay(log, call_id)
    assert backend.started[-1] == "tiny" and record.get("model_used") == "tiny"
    assert "gguf_sha256" in record["differences"]


def test_a_name_there_but_not_fetched_says_fetch_it(logged, monkeypatch, tiny_tokenizer, capsys):
    """Only models.toml's names are searched, so a name there but unfetched gets the
    usual "isn't on this computer yet" refusal, not the pins."""
    root, log, call_id = logged
    models_toml(root, "tiny", "other")
    set_lock(root, other=OTHER_SHA)
    status, out, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 1 and "tiny isn't on this computer yet." in out.err
    assert "Its pins" not in out.err


def test_the_refusal_lists_the_tokenizer_pins_with_their_own_values(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    """Each pin is printed with its own value."""
    root, log, call_id = logged
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["model"] |= {"tokenizer_repo": "test/tok", "tokenizer_revision": "e" * 40}
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    models_toml(root, "other")
    set_lock(root, other=OTHER_SHA)
    status, out, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert "tokenizer_repo test/tok" in out.err and f"tokenizer_revision {'e' * 40}" in out.err
    assert f"repo test/tiny; revision {PINS['revision']}" in out.err


def test_replay_shows_a_logged_model_name_s_control_character_escaped(
    logged, monkeypatch, tiny_tokenizer, capsys
):
    """The "Replayed on" line names the call's model from the log, which may
    be another person's; so does format_replay's own print, where a
    difference's path is a key from the log, unquoted (here the call's `client`)."""
    root, log, call_id = logged
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["model"]["name"] = "ti\x1bny"
            row["client"]["x\x1by"] = "made up"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    models_toml(root, "renamed")
    set_lock(root, renamed=SHA)
    status, out, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert "(the call used ti⟨U+001B⟩ny)." in out.out, (status, out.out, out.err)
    assert "  client: x⟨U+001B⟩y: 'made up' -> '(missing)'" in out.out, out.out
    assert "\x1b" not in out.out
