"""Four shipped OLMo 3 profiles, the ones in FOUR, differ only as intended."""

from __future__ import annotations

import pytest

from clarity_chat.profiles import load_defaults, load_profile
from clarity_chat.render import build_prompt
from tests.conftest import REPO
from tests.test_chat import OLMO_BLANK_SYSTEM, OLMO_NO_SYSTEM

FOUR = ["olmo-3-7b-chat", "olmo-3-7b-chat-blank", "olmo-3-7b-instruct-text", "olmo-3-7b-base"]


def repo_profile(name):
    return load_profile(REPO, name, load_defaults(REPO))


def test_the_four_profiles_share_every_setting_but_base_s_max_tokens():
    """A base model has no turn to end, so its profile writes up to 256 tokens a call."""
    settings = [dict(repo_profile(name).settings) for name in FOUR]
    assert [s.pop("max_tokens").value for s in settings] == [1024, 1024, 1024, 256]
    assert all(s == settings[0] for s in settings)
    assert settings[0]["temperature"].value == 0.6


def test_the_four_profiles_models_and_modes():
    got = {name: (p.model, p.mode) for name in FOUR for p in [repo_profile(name)]}
    assert got["olmo-3-7b-chat"] == ("olmo-3-7b-instruct", "chat")
    assert got["olmo-3-7b-instruct-text"] == ("olmo-3-7b-instruct", "text")
    assert got["olmo-3-7b-base"] == ("olmo-3-7b-base", "continuation")


@pytest.mark.parametrize(
    ("name", "expected"),
    [("olmo-3-7b-chat", OLMO_NO_SYSTEM), ("olmo-3-7b-chat-blank", OLMO_BLANK_SYSTEM)],
)
def test_stock_and_blank_render_the_briefs_prompts(olmo_tokenizer, name, expected):
    prompt = build_prompt(olmo_tokenizer, repo_profile(name), [("user", "hi")])
    assert prompt.text == expected


def test_system_and_priming_reach_the_prompt(olmo_tokenizer, tmp_path):
    stock = (REPO / "profiles" / "olmo-3-7b-chat.toml").read_text(encoding="utf-8")
    path = tmp_path / "primed.toml"
    path.write_text(
        stock.replace(
            'mode = "chat"\n',
            'mode = "chat"\nsystem = "Be brief."\npriming = [\n'
            '  { role = "user", content = "An earlier question." },\n'
            '  { role = "assistant", content = "An earlier answer." },\n]\n',
        ),
        encoding="utf-8",
    )
    primed = build_prompt(olmo_tokenizer, repo_profile(str(path)), [("user", "hi")])
    assert primed.text.startswith("<|im_start|>system\nBe brief.<|im_end|>")
    assert "<|im_start|>user\nAn earlier question.<|im_end|>" in primed.text
    assert primed.text.index("An earlier answer.") < primed.text.index("user\nhi")


def test_raw_instruct_document(olmo_tokenizer):
    prompt = build_prompt(olmo_tokenizer, repo_profile("olmo-3-7b-instruct-text"), [("user", "hi")])
    assert prompt.text == "User: hi\nAssistant:"
    assert prompt.bos["prepended"] is False  # OLMo 3's tokenizer config sets no BOS
