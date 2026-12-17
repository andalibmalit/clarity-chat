"""Qwen3 8B and Qwen3 8B Base as shipped: their entries in models.toml, their six profiles,
the steering table's line, and what the template writes with thinking off and on. Offline: nothing
here fetches or loads a model; the template is the fixture in tests/fixtures/qwen3-8b."""

from __future__ import annotations

import tomllib

import pytest

from clarity_chat.backends.transformers_hf import FIXED_ORDER
from clarity_chat.profiles import load_defaults, load_profile, read_models
from clarity_chat.steering import MODEL_TYPES, ModelType
from tests.conftest import FIXTURES, REPO

INSTRUCT, BASE = "qwen3-8b", "qwen3-8b-base"
# The model card's values for thinking off; its generation_config.json holds thinking on's.
NO_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
# The model card's values for thinking on.
THINKING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


def shipped_profile(name: str):
    path = REPO / "profiles" / f"{name}.toml"
    assert path.is_file(), f"no profiles/{name}.toml"
    return load_profile(REPO, name, load_defaults(REPO))


@pytest.mark.parametrize(
    ("name", "repo", "revision"),
    [
        (INSTRUCT, "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
        (BASE, "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
    ],
)
def test_each_qwen3_entry_converts_the_official_weights_at_its_pin(name, repo, revision):
    model = read_models(REPO / "models.toml").get(name)
    assert model is not None, f"no {name} in models.toml"
    assert model.to_json() == {
        "name": name,
        "route": "convert",
        "repo": repo,
        "revision": revision,
        "tokenizer_repo": repo,
        "tokenizer_revision": revision,
    }


@pytest.mark.parametrize(
    ("name", "backend", "model", "mode"),
    [
        ("qwen3-8b", "transformers", INSTRUCT, "chat"),
        ("qwen3-8b-llamacpp", "llama.cpp", INSTRUCT, "chat"),
        ("qwen3-8b-base", "transformers", BASE, "continuation"),
        ("qwen3-8b-base-llamacpp", "llama.cpp", BASE, "continuation"),
    ],
)
def test_each_qwen3_profile_writes_the_thinking_off_samplers(name, backend, model, mode):
    """Written out, not use_recommended: the model's file holds thinking on's values. Each
    lists its samplers in the order Transformers applies them, the llama.cpp twin too, so
    the two sample alike."""
    profile = shipped_profile(name)
    assert (profile.backend, profile.model, profile.mode) == (backend, model, mode)
    assert not profile.use_recommended
    assert {k: profile.raw_settings.get(k) for k in NO_THINKING} == NO_THINKING
    if mode == "chat":
        assert profile.template_kwargs == {"enable_thinking": False}
    else:
        assert "post-trained" in (profile.description or "")  # says whose samplers they are
    assert profile.raw_settings.get("samplers") == FIXED_ORDER


@pytest.mark.parametrize(
    ("name", "backend"),
    [("qwen3-8b-think", "transformers"), ("qwen3-8b-think-llamacpp", "llama.cpp")],
)
def test_each_qwen3_thinking_profile_writes_the_thinking_on_samplers(name, backend):
    """Thinking on, written out, with the model card's samplers for it and 4,096 tokens a
    reply in the default context. Each lists its samplers in the order Transformers applies
    them, the llama.cpp twin too, so the two sample alike."""
    profile = shipped_profile(name)
    assert (profile.backend, profile.model, profile.mode) == (backend, INSTRUCT, "chat")
    assert not profile.use_recommended
    assert profile.template_kwargs == {"enable_thinking": True}
    assert {k: profile.raw_settings.get(k) for k in THINKING} == THINKING
    assert (profile.raw_settings.get("max_tokens"), profile.ctx_size) == (4096, None)
    assert profile.raw_settings.get("seed") == 42
    assert profile.raw_settings.get("samplers") == FIXED_ORDER
    description = profile.description or ""
    assert "thinking on" in description and "earlier" in description, description


def test_each_llama_cpp_twin_has_the_transformers_profile_s_settings():
    for name in ("qwen3-8b", "qwen3-8b-base", "qwen3-8b-think"):
        hf, llama = shipped_profile(name), shipped_profile(f"{name}-llamacpp")
        same = ("model", "mode", "template_kwargs", "system", "header", "user_name")
        assert [getattr(llama, k) for k in same] == [getattr(hf, k) for k in same], name
        assert llama.raw_settings == hf.raw_settings, name


def test_steering_runs_on_qwen3_s_blocks():
    assert MODEL_TYPES.get("qwen3") == ModelType(("model", "layers"), None, "qwen3")


def test_thinking_off_ends_the_prompt_with_a_closed_block():
    """The chat profile's template_kwargs, on Qwen3's own template: an empty block, closed,
    after the generation prompt, so the model answers without reasoning."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = (FIXTURES / "qwen3-8b" / "chat_template.jinja").read_text(encoding="utf-8")
    kwargs = shipped_profile("qwen3-8b").template_kwargs
    messages = [{"role": "user", "content": "Name a river."}]
    text = _compile_jinja_template(template).render(
        messages=messages, add_generation_prompt=True, **kwargs
    )
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_thinking_on_leaves_the_block_to_the_reply():
    """The thinking profile's template_kwargs, on Qwen3's own template: the prompt ends at the
    generation prompt, so the reply opens its own block."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = (FIXTURES / "qwen3-8b" / "chat_template.jinja").read_text(encoding="utf-8")
    kwargs = shipped_profile("qwen3-8b-think").template_kwargs
    messages = [{"role": "user", "content": "Name a river."}]
    text = _compile_jinja_template(template).render(
        messages=messages, add_generation_prompt=True, **kwargs
    )
    assert text.endswith("<|im_start|>user\nName a river.<|im_end|>\n<|im_start|>assistant\n")


def test_the_qwen_tier_is_a_marker_and_off_by_default():
    options = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    options = options["pytest"]["ini_options"]
    assert "qwen" in {line.split(":")[0] for line in options["markers"]}
    assert "not qwen" in options["addopts"]


def test_the_template_leaves_an_earlier_reply_s_reasoning_out():
    """An earlier reply's reasoning, passed as reasoning_content, isn't in the next prompt;
    its answer is."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = (FIXTURES / "qwen3-8b" / "chat_template.jinja").read_text(encoding="utf-8")
    messages = [
        {"role": "user", "content": "Name a river."},
        {"role": "assistant", "content": "The Nile.", "reasoning_content": "Pick a long one."},
        {"role": "user", "content": "Another?"},
    ]
    text = _compile_jinja_template(template).render(
        messages=messages, add_generation_prompt=True, enable_thinking=False
    )
    assert "<|im_start|>assistant\nThe Nile.<|im_end|>" in text
    assert "Pick a long one." not in text


def test_each_message_of_a_two_turn_chat_has_its_span(tmp_path):
    """The prompt is cut into messages on this template with thinking off, an earlier
    reply's dropped reasoning included, so a call's spans aren't unavailable."""
    from clarity_chat.render import build_prompt, message_spans
    from tests.conftest import build_tokenizer

    template = (FIXTURES / "qwen3-8b" / "chat_template.jinja").read_text(encoding="utf-8")
    special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
    tokenizer = build_tokenizer(tmp_path, None, False, template, special, "<|im_end|>")
    profile = shipped_profile(INSTRUCT)
    turns = [("user", "Name a river."), ("assistant", "The Nile."), ("user", "Another?")]
    reasoning = [None, "Pick a long one.", None]
    prompt = build_prompt(tokenizer, profile, turns, reasoning=reasoning)
    assert "Pick a long one." not in prompt.text
    ids = ["turn-0", "turn-1", "turn-2"]
    spans = message_spans(tokenizer, profile, turns, ids, prompt, reasoning=reasoning)
    assert isinstance(spans, list), spans
    messages = [s for s in spans if s["kind"] == "message"]
    assert [prompt.text[slice(*s["chars"])] for s in messages] == [t for _, t in turns]
