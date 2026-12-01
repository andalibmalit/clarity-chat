"""V1 (v0.4.9): `make` as a function. It returns what it made, takes a progress callback and a
cancel, and holds no model; the CLI prints the readout's lines from the result. Every pair
here is made up and neutral."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading

from clarity_chat import maker, steering
from clarity_chat.profiles import ConfigError
from tests import test_vector_make
from tests.test_vector_make import GGUF, RECORD, session_on

project = test_vector_make.project  # the tiny Llama's project, as V5's tests use it

STATE_29 = {"vector", "pairs", "readout", "record", "seconds", "first_pair", "snippet"}
STATE_29 |= {"unsteered", "ended"}


def functions():
    make_vector, readout = getattr(maker, "make_vector", None), getattr(maker, "readout", None)
    assert make_vector is not None and readout is not None, "maker has no make_vector or readout"
    return make_vector, readout


def run(root, chat_tokenizer, **kwargs):
    """make_vector's result, or the sentence it stopped with; and the model, once read."""
    make_vector, _ = functions()
    session = session_on(root, chat_tokenizer)
    try:
        try:
            return make_vector(session, root / "brief.toml", "hf-chat", **kwargs), session
        except ConfigError as e:
            return str(e), session
    finally:
        session.close()


def test_the_result_holds_state_29s_fields_and_no_model(project, chat_tokenizer):
    made, _ = run(project, chat_tokenizer, say=lambda line: None)
    assert not isinstance(made, str), made
    fields = dataclasses.asdict(made)
    assert STATE_29 <= set(fields)
    json.dumps(fields)  # plain data only: no model, tensor or session in it
    record = json.loads((project / RECORD).read_text("utf-8"))
    assert (fields["vector"], fields["record"]) == (GGUF, RECORD)
    assert fields["pairs"] == record["pairs"]
    assert fields["readout"] == record["readout"]["blocks"]
    assert fields["first_pair"] == (record["prompts"][0]["text"], record["prompts"][1]["text"])
    digest = hashlib.sha256((project / GGUF).read_bytes()).hexdigest()
    assert fields["snippet"] == (f'[steering]\nfile = "{GGUF}"\nsha256 = "{digest}"\nlayers = [2]')
    assert (fields["unsteered"], fields["ended"]) == (False, None)


def test_the_cli_prints_the_readout_of_the_result(project, chat_tokenizer, capsys, monkeypatch):
    make_vector, readout = functions()
    results = []

    def kept(*args, **kwargs):
        results.append(make_vector(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(maker, "make_vector", kept)
    session = session_on(project, chat_tokenizer)
    try:
        assert maker.make(session, project / "brief.toml", "hf-chat") == 0
    finally:
        session.close()
    assert len(results) == 1
    assert capsys.readouterr().out == "\n".join(readout(results[0])) + "\n"


def test_progress_and_the_reading_line_go_to_the_callbacks(project, chat_tokenizer, capsys):
    said, steps = [], []
    made, _ = run(
        project,
        chat_tokenizer,
        say=said.append,
        on_progress=lambda k, total: steps.append((k, total)),
    )
    assert not isinstance(made, str), made
    assert said == ["Reading 16 prompts (8 pairs) with tiny on cpu…"]
    assert steps == [(k, 16) for k in (2, 4, 5, 7, 8, 10, 12, 13, 15, 16)]
    assert capsys.readouterr().err.count(" of 16") == 0


def test_a_cancel_stops_before_the_next_prompt_writes_nothing_and_leaves_no_hook(
    project, chat_tokenizer
):
    cancel, steps = threading.Event(), []
    make_vector, _ = functions()
    session = session_on(project, chat_tokenizer)

    def progress(k, total):
        steps.append(k)
        if k == 4:
            cancel.set()

    try:
        try:
            make_vector(
                session,
                project / "brief.toml",
                "hf-chat",
                say=lambda line: None,
                on_progress=progress,
                cancel=cancel,
            )
            outcome = "made"
        except ConfigError as e:
            outcome = str(e)
        blocks = steering.model_blocks(session.backend.model)
        hooks = sum(len(block._forward_hooks) for block in blocks)
    finally:
        session.close()
    assert outcome == "Stopped: no vector was written."
    assert steps == [2, 4]  # 4 of 16 read, then stopped before the 5th
    assert not (project / GGUF).exists() and not (project / RECORD).exists()
    assert hooks == 0


def test_a_cancel_before_the_first_prompt_reads_none(project, chat_tokenizer):
    cancel = threading.Event()
    cancel.set()
    steps = []
    made, _ = run(
        project,
        chat_tokenizer,
        say=lambda line: None,
        on_progress=lambda k, total: steps.append(k),
        cancel=cancel,
    )
    assert made == "Stopped: no vector was written."
    assert steps == []
    assert not (project / "local" / "vectors").exists() or not any(
        (project / "local" / "vectors").iterdir()
    )


def test_a_cancel_after_the_last_prompt_changes_nothing(project, chat_tokenizer):
    cancel = threading.Event()

    def progress(k, total):
        if k == total:
            cancel.set()

    made, _ = run(
        project, chat_tokenizer, say=lambda line: None, on_progress=progress, cancel=cancel
    )
    assert not isinstance(made, str), made
    cancelled = (project / GGUF).read_bytes()
    for path in (GGUF, RECORD):
        (project / path).unlink()
    again, _ = run(project, chat_tokenizer, say=lambda line: None)
    assert not isinstance(again, str), again
    assert (project / GGUF).read_bytes() == cancelled
    assert made.readout == again.readout
