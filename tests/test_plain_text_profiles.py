"""The shipped plain-text profiles on OLMo 3, Llama 3.1 and Qwen3 give the model the
conversation's lines and nothing above them, so what it continues is the exchange itself. No
shipped profile takes text for its prompt from a file other than its own."""

from __future__ import annotations

import tomllib

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import REPO

PLAIN = [
    "4-raw-instruct",
    "4-raw-instruct-transformers",
    "5-raw-base",
    "5-raw-base-transformers",
    "llama-3.1-8b-base",
    "llama-3.1-8b-base-transformers",
    "qwen3-8b-base",
    "qwen3-8b-base-llamacpp",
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
def test_a_shipped_profile_s_header_is_written_in_its_own_file(path):
    """A header or priming in another file is text the profile's reader doesn't see."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for key in ("header", "priming"):
        assert isinstance(data.get(key, ""), str), f"{path.name}'s {key} reads {data[key]}"
