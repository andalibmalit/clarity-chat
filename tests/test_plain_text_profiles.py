"""The shipped plain-text profiles give the model the conversation's lines and nothing above
them, so what it continues is the exchange itself. No shipped profile adds a header or priming
of its own: whatever the prompt holds beyond the chat, the user wrote."""

from __future__ import annotations

import tomllib

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import REPO

PLAIN = [
    "llama-3.1-8b-base",
    "llama-3.1-8b-base-transformers",
    "olmo-3-7b-base",
    "olmo-3-7b-base-transformers",
    "olmo-3-7b-instruct-text",
    "olmo-3-7b-instruct-text-transformers",
    "qwen3-8b-base",
    "qwen3-8b-base-llamacpp",
    "smol-text",
]


@pytest.mark.parametrize("name", PLAIN)
def test_a_plain_text_profile_s_prompt_is_the_conversation_alone(olmo_tokenizer, name):
    """A text-mode prompt's text comes from the profile alone; any tokenizer renders it."""
    profile = load_profile(REPO, name, load_defaults(REPO))
    assert (profile.mode, profile.header, profile.priming_text) == ("text", "", "")
    turns = [("user", "hi"), ("assistant", " Hello."), ("user", "Who are you?")]
    prompt = build_prompt(olmo_tokenizer, profile, turns)
    assert prompt.text == "User: hi\nAssistant: Hello.\nUser: Who are you?\nAssistant:"


@pytest.mark.parametrize("path", sorted((REPO / "profiles").glob("*.toml")), ids=lambda p: p.stem)
def test_no_shipped_profile_has_a_header_or_priming(path):
    """Text a shipped profile puts before the chat is a default the user didn't choose."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    assert {"header", "priming"}.isdisjoint(data), f"{path.name}: {data.get('header')!r}"
