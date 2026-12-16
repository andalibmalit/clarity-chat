"""A shipped profile whose chat template writes text of its own says so in its description, in
the template's words. Each phrase a description quotes is pinned here to the prompt that the
model's own template, copied at its pinned commit, renders for the profile. So a description
can't drift from what the model gets."""

from __future__ import annotations

import dataclasses
import re

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import FIXTURES, HARMONY_MARKERS, REPO, build_tokenizer
from tests.test_spans import SMOLLM2_TEMPLATE

CHATML = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def fixture(name: str) -> str:
    return (FIXTURES / name / "chat_template.jinja").read_text(encoding="utf-8")


TEMPLATE = {  # profile -> the model's template, its markers and its end token
    "olmo-3-7b-think": (fixture("olmo3-think"), CHATML, "<|endoftext|>"),
    "olmo-3-7b-think-llamacpp": (fixture("olmo3-think"), CHATML, "<|endoftext|>"),
    "gpt-oss-20b": (fixture("gpt-oss-20b"), HARMONY_MARKERS, "<|return|>"),
    "smol-chat": (SMOLLM2_TEMPLATE, CHATML, "<|im_end|>"),
}
OLMO_THINK = (
    "You are OLMo, a helpful function-calling AI assistant built by Ai2.",
    "You do not currently have access to any functions. <functions></functions>",
)
NAMED = {  # what each description must quote
    "olmo-3-7b-think": OLMO_THINK,
    "olmo-3-7b-think-llamacpp": OLMO_THINK,
    "gpt-oss-20b": (
        "You are ChatGPT, a large language model trained by OpenAI.",
        "Knowledge cutoff: 2024-06",
        "Current date: 2026-12-03",
        "Reasoning: medium",
        "# Instructions",
    ),
    "smol-chat": ("You are a helpful AI assistant named SmolLM, trained by Hugging Face",),
}
YOURS = "Be brief."  # a made-up system message
AFTER_YOURS = {  # where the template puts a system message of yours, as the description says
    "olmo-3-7b-think": f"\n{YOURS} {OLMO_THINK[1]}<|im_end|>",
    "olmo-3-7b-think-llamacpp": f"\n{YOURS} {OLMO_THINK[1]}<|im_end|>",
    "gpt-oss-20b": f"<|start|>developer<|message|># Instructions\n\n{YOURS}\n\n<|end|>",
    "smol-chat": f"<|im_start|>system\n{YOURS}<|im_end|>\n<|im_start|>user",
}


def quoted(description: str) -> list[str]:
    return re.findall(r'"([^"]+)"', description)


def prompts(folder, name: str) -> tuple[str, str]:
    """The profile's prompt for one message, without and with a system message of yours."""
    template, markers, end = TEMPLATE[name]
    tokenizer = build_tokenizer(folder, None, False, template, markers, end)
    profile = load_profile(REPO, name, load_defaults(REPO))
    turns = [("user", "hi")]
    alone = build_prompt(tokenizer, profile, turns).text
    with_yours = build_prompt(tokenizer, dataclasses.replace(profile, system=YOURS), turns).text
    return alone, with_yours


@pytest.mark.parametrize("name", sorted(NAMED))
def test_the_description_quotes_the_template_s_own_text(name):
    description = load_profile(REPO, name, load_defaults(REPO)).description or ""
    missing = [phrase for phrase in NAMED[name] if phrase not in quoted(description)]
    assert not missing, description


@pytest.mark.parametrize("name", sorted(NAMED))
def test_each_quoted_phrase_is_in_the_rendered_prompt(tmp_path, name):
    alone, with_yours = prompts(tmp_path, name)
    description = load_profile(REPO, name, load_defaults(REPO)).description or ""
    for phrase in quoted(description):
        assert phrase in alone or phrase in with_yours, phrase
    assert AFTER_YOURS[name] in with_yours
    assert YOURS not in alone


@pytest.mark.parametrize("path", sorted((REPO / "profiles").glob("*.toml")), ids=lambda p: p.stem)
def test_no_shipped_profile_writes_a_system_message_of_its_own(path):
    """Only olmo-3-7b-chat-blank sets one, a single space, which its description names: with
    none, the template writes its own, which the description quotes where the template has
    one."""
    profile = load_profile(REPO, path.stem, load_defaults(REPO))
    assert profile.system is None or (
        path.stem.startswith("olmo-3-7b-chat-blank") and profile.system == " "
    )
