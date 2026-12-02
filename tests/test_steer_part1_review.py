"""Part 1's whole-branch review (v0.4.9, item 22): the fixes ruled on its findings and on the
terminal use's, each test-first. The pairs, descriptions and replies are made up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from clarity_chat import maker
from clarity_chat.backends import BackendError
from clarity_chat.commands import Commands
from tests import test_steer_command, test_vector_make, test_vector_make_command
from tests.test_pairs_command import symlink
from tests.test_steer_command import (
    DESCRIPTION,
    DRAFT,
    PAIRS_FILE,
    chain,
    listing,
    nothing_made,
    refused,
)
from tests.test_vector_make_command import (
    READING,
    chat_state,
    mixed,
    no_vector,
    quiet,
)

# The fixtures: the tiny Llama's project, with a pairs file (scratch) or a drafter (steering).
project = test_vector_make.project
scratch = test_vector_make_command.scratch
steering = test_steer_command.steering

LINKED = "local/vectors is a link or isn't a folder, so Clarity doesn't write there."
OUT_OF_MEMORY = "MPS backend out of memory, made up"


def link_vectors(root: Path) -> None:
    """local/vectors is a link to a folder elsewhere in the project."""
    (root / "elsewhere").mkdir()
    (root / "local").mkdir(exist_ok=True)
    symlink(root / "local" / "vectors", root / "elsewhere")


def maker_loaded(c: Commands) -> bool:
    """Whether a Transformers model is loaded: none is before the first make starts one."""
    backend = c.session.backends.get(("transformers", "cpu"))
    return backend is not None and backend.model is not None  # ty: ignore[unresolved-attribute]


def failed(c: Commands, command: str, args: str, emit: Any = quiet) -> Exception:
    """What a command raised, of any type, so a crash fails on the test's own assertion."""
    with pytest.raises(Exception) as e:
        c.run(command, args, emit)
    return e.value


# --- Finding 1: local/vectors is checked for a link, as local/pairs and local/profiles are --


def test_vector_make_refuses_a_link_at_local_vectors_before_the_model_starts(
    scratch, chat_tokenizer
):
    link_vectors(scratch)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before = chat_state(c, server)
        error = failed(c, "vector", "make brief hf-chat")
        assert str(error) == LINKED
        assert chat_state(c, server) == before and not maker_loaded(c)
    finally:
        c.session.close()
    assert list((scratch / "elsewhere").iterdir()) == []


def test_steer_refuses_a_link_at_local_vectors_before_the_draft(steering, chat_tokenizer):
    link_vectors(steering)
    c, server = chain(steering, chat_tokenizer, DRAFT)
    before = listing(steering)
    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}") == LINKED
        assert server.calls == [] and server.started == []
    finally:
        c.session.close()
    assert listing(steering) == before


# --- Finding 4: an unexpected error at the start or the read is said, and restored -----------


@pytest.mark.parametrize("command", ["vector make brief hf-chat", "profile hf-chat"])
def test_an_unexpected_start_error_brings_the_chats_model_back(
    scratch, chat_tokenizer, monkeypatch, command
):
    """MPS running out of memory while the weights load is a RuntimeError, not a
    BackendError: it's wrapped as one, and the chat's model starts again."""
    from clarity_chat.backends import transformers_hf

    def fails(self, *args, **kwargs):
        raise RuntimeError(OUT_OF_MEMORY)

    monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        name, _, args = command.partition(" ")
        error = failed(c, name, args)
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"tiny didn't start (RuntimeError: {OUT_OF_MEMORY})."
        assert c.session.conversation is chat
        assert c.session.backend is server and server.started == ["tiny", "tiny"]
        assert c.run("state", "", quiet)["model"] == "ready"
        assert c.run("say", "Why?", quiet)["call"]["output_text"] == "Hello again."
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_an_unexpected_read_error_is_said_and_frees_the_model(scratch, chat_tokenizer, monkeypatch):
    def fails(*args, **kwargs):
        raise RuntimeError(OUT_OF_MEMORY)

    monkeypatch.setattr(maker, "read_blocks", fails)
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        error = failed(c, "vector", "make brief hf-chat")
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"Reading the prompts failed (RuntimeError: {OUT_OF_MEMORY})."
        assert c.session.conversation is None and not maker_loaded(c)
        assert c.run("state", "", quiet)["model"] == "none"
    finally:
        c.session.close()
    assert no_vector(scratch)


# --- Finding 8 and the terminal's D7: a stop before the make's model starts --------------------


def test_a_stop_before_the_makes_model_starts_keeps_the_chat(scratch, chat_tokenizer):
    c, server = mixed(scratch, chat_tokenizer)

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == "notice" and event["text"] == READING:
            assert c.run("cancel", "", quiet) == {"cancelled": True, "command": "vector"}

    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before = chat_state(c, server)
        assert str(failed(c, "vector", "make brief hf-chat", emit)) == (
            "Stopped: no vector was written."
        )
        assert c.session.conversation is before[0]
        assert chat_state(c, server) == before and not maker_loaded(c)
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_a_stop_at_the_check_step_keeps_the_draft_chat_and_saves_the_pairs(
    steering, chat_tokenizer
):
    """The one check before the make's model starts: the check and the save don't stop, so
    the pairs are saved, as a stop in the make says."""
    c, server = chain(steering, chat_tokenizer, DRAFT)
    stopped: list[dict[str, Any]] = []

    def emit(event: dict[str, Any]) -> None:
        if event == {"event": "steer", "step": "check"}:
            stopped.append(c.run("cancel", "", quiet))

    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == (
            f"Stopped: no vector was written. The pairs are saved as {PAIRS_FILE}."
        )
        assert stopped == [{"cancelled": True, "command": "steer"}]
        chat = c.session.conversation
        assert chat is not None and chat.profile.name == "drafter"
        assert c.run("state", "", quiet)["model"] == "ready"
        assert server.started == ["tiny"]
    finally:
        c.session.close()
    assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT
    assert not nothing_made(steering)  # the pairs, and nothing else
    assert no_vector(steering)
