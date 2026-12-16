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
    """The model's own temperature and top_p, 12,288 tokens a reply in a 16,384-token
    context, since a reasoning often runs past 4,096, and a description that says it always
    reasons and that its template drops earlier reasoning. Each lists its samplers in the
    order Transformers applies them, the llama.cpp twin too."""
    profile = shipped_profile(name)
    assert (profile.backend, profile.model, profile.mode) == (backend, THINK, "chat")
    assert profile.use_recommended
    assert (profile.raw_settings.get("max_tokens"), profile.ctx_size) == (12288, 16384)
    description = profile.description or ""
    assert "every answer" in description and "earlier" in description, description
    assert profile.raw_settings.get("samplers") == FIXED_ORDER


def test_only_the_olmo_3_and_gemma_thinking_profiles_set_a_context_size():
    """Every other shipped profile runs at server.toml's 8,192 tokens."""
    named = sorted(
        path.stem
        for path in (REPO / "profiles").glob("*.toml")
        if shipped_profile(path.stem).ctx_size is not None
    )
    gemma = ["gemma-4-e4b-official-think", "gemma-4-e4b-think"]
    assert named == [*gemma, THINK, f"{THINK}-llamacpp"]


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


def test_each_message_of_a_two_turn_chat_has_its_span(tmp_path):
    """The prompt is cut into messages on this template, an earlier reply's dropped reasoning
    included, so a call's spans aren't unavailable."""
    from clarity_chat.render import build_prompt, message_spans
    from tests.conftest import build_tokenizer

    template = (FIXTURES / "olmo3-think" / "chat_template.jinja").read_text(encoding="utf-8")
    special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    tokenizer = build_tokenizer(tmp_path, None, False, template, special, "<|endoftext|>")
    profile = shipped_profile(THINK)
    turns = [("user", "Name a river."), ("assistant", "The Nile."), ("user", "Another?")]
    reasoning = [None, "Pick a long one.", None]
    prompt = build_prompt(tokenizer, profile, turns, reasoning=reasoning)
    assert "Pick a long one." not in prompt.text
    ids = ["turn-0", "turn-1", "turn-2"]
    spans = message_spans(tokenizer, profile, turns, ids, prompt, reasoning=reasoning)
    assert isinstance(spans, list), spans
    messages = [s for s in spans if s["kind"] == "message"]
    assert [prompt.text[slice(*s["chars"])] for s in messages] == [t for _, t in turns]
