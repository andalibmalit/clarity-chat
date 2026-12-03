"""A steered call logs the model its vector was made on, from the record `clarity vector make`
wrote beside the vector, and the reply says so when that isn't the model that answered.

The record is a file Clarity didn't write by the time it reads it: no record, another
vector's, or one it can't read logs `{"unknown": reason}`, and the call goes ahead. The field
sits outside `request`, so replay neither compares nor copies it. Made-up text only.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from clarity_chat import steering, web
from clarity_chat.cli import ChatLoop
from clarity_chat.logs import read_records
from tests.test_documents_security import finishes
from tests.test_steering import sha, steer_root, steered

RECORD = "local/vectors/calm.json"  # beside steer_root's calm.gguf


@pytest.fixture
def session(root, tiny_tokenizer):
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    steer_root(root)
    backend = FakeBackend([" Hi."] * 20, tokenizer=tiny_tokenizer)
    backend.name = "transformers"
    return Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)


def made(session, model: str = "maker-model", digest: str | None = None) -> dict[str, Any]:
    """The parts of a make's record this reads, for the fixture vector unless `digest`."""
    vector = (session.root / "local" / "vectors" / "calm.gguf").read_bytes()
    return {
        "vector": {"file": "local/vectors/calm.gguf", "sha256": digest or sha(vector)},
        "backend": {"type": "server_start", "backend": "transformers", "model": {"name": model}},
    }


def write_record(session, record: Any) -> None:
    text = record if isinstance(record, str) else json.dumps(record)
    (session.root / RECORD).write_text(text, encoding="utf-8")


def steered_call(session, name: str = "steered") -> dict[str, Any]:
    session.new_conversation(name)
    return session.say("Hi").record


def test_a_steered_call_names_the_model_its_vector_was_made_on(session):
    write_record(session, made(session))
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {
        "record": RECORD,
        "model": "maker-model",
        "backend": "transformers",
    }
    assert "vector_made_on" not in call["request"]["steering"]
    logged = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"]
    assert logged[-1].get("vector_made_on") == call.get("vector_made_on")


def test_with_no_record_beside_the_vector_the_maker_is_unknown(session):
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {
        "unknown": f"no record beside the vector ({RECORD}); another tool may have made it"
    }
    assert call["output_text"] == " Hi."


def test_another_vector_s_record_leaves_the_maker_unknown(session):
    write_record(session, made(session, digest="0" * 64))
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {"unknown": f"{RECORD} is the record of another vector"}


NOT_A_RECORD = f"{RECORD} isn't a record clarity vector make writes"


@pytest.mark.parametrize(
    "record",
    [
        "{not json",
        "[]",
        '"text"',
        json.dumps({"vector": "calm", "backend": {}}),
        json.dumps({"vector": {}, "backend": {}}),
        "[" * 100_000 + "]" * 100_000,  # deeper than json's recursion limit
    ],
    ids=["not JSON", "a list", "a string", "vector a string", "no sha256", "too deep"],
)
def test_a_record_clarity_can_t_read_leaves_the_maker_unknown(session, record):
    write_record(session, record)
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {"unknown": NOT_A_RECORD}


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["backend"].pop("model"),
        lambda r: r["backend"].update(model="maker-model"),
        lambda r: r["backend"]["model"].update(name=7),
        lambda r: r["backend"].update(backend=None),
        lambda r: r.update(backend=None),
    ],
    ids=["no model", "model a string", "name a number", "backend not a string", "no backend"],
)
def test_a_record_of_the_wrong_shape_leaves_the_maker_unknown(session, change):
    record = made(session)
    change(record)
    write_record(session, record)
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {"unknown": NOT_A_RECORD}


def test_a_record_over_the_limit_isn_t_read(session, monkeypatch):
    write_record(session, made(session))
    size = (session.root / RECORD).stat().st_size
    monkeypatch.setattr(steering, "RECORD_BYTES", size - 1, raising=False)
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {"unknown": f"{RECORD} is over 64 MB"}


def test_a_record_linked_from_outside_the_project_is_never_read(session, tmp_path_factory):
    """The record gets the vector's own check: inside the project folder after links."""
    if os.name == "nt":
        pytest.skip("symlinks need privileges on Windows")
    outside = tmp_path_factory.mktemp("elsewhere") / "outside.json"  # root is tmp_path
    outside.write_text(json.dumps(made(session)), encoding="utf-8")  # it names a maker
    (session.root / RECORD).symlink_to(outside)
    call = steered_call(session, steered(session.root))
    assert call.get("vector_made_on") == {"unknown": f"{RECORD} is outside the project folder"}


def test_a_record_that_isn_t_a_regular_file_is_never_read(session):
    """A FIFO (a folder on Windows, which has none) where the record goes: made_on returns at
    once, rather than waiting on the FIFO for a writer that never comes."""
    record = session.root / RECORD
    if hasattr(os, "mkfifo"):
        os.mkfifo(record)
    else:
        record.mkdir()
    vector = sha((session.root / "local" / "vectors" / "calm.gguf").read_bytes())
    done, result = finishes(
        lambda: steering.made_on(session.root, "local/vectors/calm.gguf", vector)
    )
    assert done, "made_on waited on the FIFO"
    assert result == {"unknown": f"{RECORD} isn't a regular file"}


def test_an_unsteered_call_and_one_at_strength_0_have_no_key(session):
    write_record(session, made(session))
    plain = steered_call(session, steered(session.root, name="plain", steering="", scale=None))
    assert "vector_made_on" not in plain
    call = steered_call(session, steered(session.root, scale="0.0"))
    assert call["request"]["steering"] is None
    assert "vector_made_on" not in call
    session.set_setting("steering_scale", "2.0")
    again = session.say("Again").record
    assert (again.get("vector_made_on") or {}).get("model") == "maker-model"


def test_replay_neither_compares_nor_copies_it(session):
    write_record(session, made(session))
    call = steered_call(session, steered(session.root))
    path = session.conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:  # a record changed since: the replay still compares only the output
        if row.get("call_id") == call["call_id"] and row["type"] == "call":
            row["vector_made_on"] = {"unknown": "made-up"}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    session.backend.replies.append(call["output_text"])
    replay = session.replay(path, call["call_id"])
    assert replay["identical"]
    assert "vector_made_on" not in replay
    assert replay["differences"] == {}


def test_replay_doesn_t_read_the_record(session, monkeypatch):
    """The record can be 64 MB, and replay uses nothing from it."""
    write_record(session, made(session))
    call = steered_call(session, steered(session.root))
    read: list[str] = []
    monkeypatch.setattr(steering, "made_on", lambda root, file, sha256: read.append(file) or {})
    session.backend.replies.append(call["output_text"])
    replay = session.replay(session.conversation.log.path, call["call_id"])
    assert replay["identical"]
    assert read == []


# --- the line under the reply


def line_for(made_on: Any, answered: str = "tiny", steered_reply: bool = True) -> list[str]:
    """The facts line's "!" items for a reply with this record; the terminal says the same."""
    steering = {"file": "v.gguf", "sha256": "0", "scale": 4.0} if steered_reply else None
    call: dict[str, Any] = {"model": {"name": answered}, "request": {"steering": steering}}
    if steered_reply:
        call["vector_made_on"] = made_on
    return [w["text"] for w in web.facts_line(call, True)["warn"]]


ELSEWHERE = "steered with a vector made on maker-model, not on this model's weights"


def test_the_line_shows_only_when_the_maker_is_another_model():
    other = {"record": RECORD, "model": "maker-model", "backend": "transformers"}
    assert line_for(other) == [f"! {ELSEWHERE}"]
    assert line_for({**other, "model": "tiny"}) == []
    assert line_for({"unknown": "made-up"}) == []
    assert line_for(None, steered_reply=False) == []
    for odd in (None, "maker-model", [], {"model": 7}):  # a log Clarity didn't write
        assert line_for(odd) == []


def test_a_maker_s_name_shows_its_controls():
    named = {"record": RECORD, "model": "maker\x1b[2Jmodel", "backend": "transformers"}
    assert line_for(named) == [f"! {ELSEWHERE}".replace("maker-model", "maker⟨U+001B⟩[2Jmodel")]


def test_the_terminal_and_the_page_say_it_under_the_reply(session):
    write_record(session, made(session))
    output: list[str] = []
    loop = ChatLoop(session, "steered", read=lambda default: "", write=output.append)
    session.new_conversation(steered(session.root))
    loop.handle("Hi")
    lines = "".join(output).splitlines()
    assert lines[-2:-1] == [f"! {ELSEWHERE}"]
    call = session.conversation.last_call
    assert {"text": f"! {ELSEWHERE}", "details": False} in web.facts_line(call, True)["warn"]


def test_the_same_model_on_both_sides_says_nothing(session):
    write_record(session, made(session, model="tiny"))
    output: list[str] = []
    loop = ChatLoop(session, "steered", read=lambda default: "", write=output.append)
    session.new_conversation(steered(session.root))
    loop.handle("Hi")
    assert "made on" not in "".join(output)
    assert web.facts_line(session.conversation.last_call, True)["warn"] == []
