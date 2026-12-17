"""The shipped base-model profiles continue your text: continuation mode, no names, no stop
string, 256 tokens a call, and a description that says so. The shipped text-mode profiles
say they read the chat as a User:/Assistant: transcript."""

from __future__ import annotations

import tomllib

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import REPO

BASE = [
    "olmo-3-7b-base",
    "olmo-3-7b-base-transformers",
    "qwen3-8b-base",
    "qwen3-8b-base-llamacpp",
]
TRANSCRIPT = ["olmo-3-7b-instruct-text", "olmo-3-7b-instruct-text-transformers", "smol-text"]
CONTINUES = (
    "Continues your text. The base model, not tuned for chat, gets exactly what you typed and "
    "what it wrote, with nothing added."
)


def shipped(name: str):
    return load_profile(REPO, name, load_defaults(REPO))


def written(name: str) -> dict:
    return tomllib.loads((REPO / "profiles" / f"{name}.toml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", BASE)
def test_a_base_profile_continues_your_text(name):
    profile = shipped(name)
    assert profile.mode == "continuation"
    assert {"user_name", "assistant_name", "stop"}.isdisjoint(written(name))
    assert profile.raw_settings.get("max_tokens") == 256
    assert (profile.description or "").startswith(CONTINUES), profile.description


@pytest.mark.parametrize("name", BASE)
def test_a_base_profile_sends_the_document_and_nothing_else(olmo_tokenizer, name):
    parts = [("user", "Once upon"), ("assistant", " a time"), ("user", " there")]
    assert build_prompt(olmo_tokenizer, shipped(name), parts).text == "Once upon a time there"


@pytest.mark.parametrize("name", TRANSCRIPT)
def test_a_text_mode_profile_says_it_reads_a_transcript(name):
    profile = shipped(name)
    assert profile.mode == "text"
    assert "User:/Assistant: transcript" in (profile.description or ""), profile.description
