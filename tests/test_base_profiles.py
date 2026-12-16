"""The shipped base-model profiles give the model the conversation's lines and nothing above
them, so what a base model continues is the exchange itself."""

from __future__ import annotations

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import REPO

BASE = [
    "5-raw-base",
    "5-raw-base-transformers",
    "llama-3.1-8b-base",
    "llama-3.1-8b-base-transformers",
    "qwen3-8b-base",
    "qwen3-8b-base-llamacpp",
]


@pytest.mark.parametrize("name", BASE)
def test_a_base_profile_s_prompt_is_the_conversation_alone(olmo_tokenizer, name):
    """A text-mode prompt's text comes from the profile alone; any tokenizer renders it."""
    profile = load_profile(REPO, name, load_defaults(REPO))
    assert (profile.mode, profile.header, profile.priming_text) == ("text", "", "")
    turns = [("user", "hi"), ("assistant", " Hello."), ("user", "Who are you?")]
    prompt = build_prompt(olmo_tokenizer, profile, turns)
    assert prompt.text == "User: hi\nAssistant: Hello.\nUser: Who are you?\nAssistant:"
