"""OLMo 3 7B Think as shipped: its entry in models.toml, its two profiles, and what its
template writes. Offline: the template is the fixture in tests/fixtures/olmo3-think."""

from __future__ import annotations

import pytest

from clarity_chat.backends.transformers_hf import FIXED_ORDER
from clarity_chat.profiles import load_defaults, load_profile, read_models
from tests.conftest import FIXTURES, REPO

THINK = "olmo-3-7b-think"
REVISION = "d97e442d7cc678210054dbcc9b440894d62c89a4"


def shipped_profile(name: str):
    path = REPO / "profiles" / f"{name}.toml"
    assert path.is_file(), f"no profiles/{name}.toml"
    return load_profile(REPO, name, load_defaults(REPO))


def render(messages: list[dict[str, str]]) -> str:
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = (FIXTURES / "olmo3-think" / "chat_template.jinja").read_text(encoding="utf-8")
    return _compile_jinja_template(template).render(
        messages=messages, add_generation_prompt=True, eos_token="<|endoftext|>"
    )


def test_the_think_entry_converts_the_official_weights_at_its_pin():
    model = read_models(REPO / "models.toml").get(THINK)
    assert model is not None, f"no {THINK} in models.toml"
    assert model.to_json() == {
        "name": THINK,
        "route": "convert",
        "repo": "allenai/Olmo-3-7B-Think",
        "revision": REVISION,
        "tokenizer_repo": "allenai/Olmo-3-7B-Think",
        "tokenizer_revision": REVISION,
    }


@pytest.mark.parametrize(
    ("name", "backend"),
    [("olmo-3-7b-think", "transformers"), ("olmo-3-7b-think-llamacpp", "llama.cpp")],
)
def test_each_think_profile_uses_the_recommended_settings_and_room_to_reason(name, backend):
    """The model's own temperature and top_p, 4,096 tokens a reply, and a description that
    says it always reasons and that its template drops earlier reasoning. A Transformers
    profile lists its samplers in the order Transformers applies them."""
    profile = shipped_profile(name)
    assert (profile.backend, profile.model, profile.mode) == (backend, THINK, "chat")
    assert profile.use_recommended
    assert profile.raw_settings.get("max_tokens") == 4096
    description = profile.description or ""
    assert "every answer" in description and "earlier" in description, description
    samplers = profile.raw_settings.get("samplers")
    assert samplers == (FIXED_ORDER if backend == "transformers" else None)


def test_the_prompt_ends_by_opening_the_reasoning():
    text = render([{"role": "user", "content": "Name a river."}])
    assert text.endswith(
        "<|im_start|>user\nName a river.<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def test_the_template_leaves_an_earlier_reply_s_reasoning_out():
    messages = [
        {"role": "user", "content": "Name a river."},
        {"role": "assistant", "content": "The Nile.", "reasoning_content": "Pick a long one."},
        {"role": "user", "content": "Another?"},
    ]
    text = render(messages)
    assert "<|im_start|>assistant\nThe Nile.<|im_end|>" in text
    assert "Pick a long one." not in text
