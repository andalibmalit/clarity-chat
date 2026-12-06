"""gpt-oss-20b's entry in models.toml and the two thinking profiles, as shipped: gpt-oss
on llama.cpp, and Gemma 4 E4B with thinking on. Offline: nothing here fetches or loads a
model."""

from __future__ import annotations

import re
import tomllib

from clarity_chat.models import write_lock_entry
from clarity_chat.profiles import ConfigError, is_date, load_defaults, load_profile, read_models
from clarity_chat.session import Session
from tests.conftest import MODELS, REPO

GPT_OSS = "gpt-oss-20b"
THINK = "gemma-4-e4b-think"


def shipped_profile(name: str):
    path = REPO / "profiles" / f"{name}.toml"
    assert path.is_file(), f"no profiles/{name}.toml"
    return load_profile(REPO, name, load_defaults(REPO))


def test_the_gpt_oss_entry_converts_openai_s_released_weights_at_its_pin():
    model = read_models(REPO / "models.toml").get(GPT_OSS)
    assert model is not None, "no gpt-oss-20b in models.toml"
    assert model.to_json() == {
        "name": GPT_OSS,
        "route": "convert",
        "repo": "openai/gpt-oss-20b",
        "revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
        "quantization": "MXFP4",
        "as_released": True,
        "tokenizer_repo": "openai/gpt-oss-20b",
        "tokenizer_revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
    }


def test_the_gpt_oss_profile_holds_the_model_s_recommended_sampling():
    """OpenAI's recommended temperature and top_p are written in the profile:
    generation_config.json has none, so use_recommended would add nothing."""
    profile = shipped_profile(GPT_OSS)
    assert (profile.backend, profile.model, profile.mode) == ("llama.cpp", GPT_OSS, "chat")
    assert not profile.use_recommended
    assert profile.template_kwargs == {"reasoning_effort": "medium"}
    assert is_date(profile.template_date), profile.template_date  # its template writes one
    assert profile.raw_settings == {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096}
    assert "developer" in (profile.description or "")


def test_the_thinking_gemma_profile_is_gemma_s_with_thinking_on():
    plain, think = shipped_profile("gemma-4-e4b"), shipped_profile(THINK)
    assert think.template_kwargs == {"enable_thinking": True}
    assert think.raw_settings == {**plain.raw_settings, "max_tokens": 4096}
    same = ("backend", "model", "mode", "use_recommended", "system", "steering")
    assert [getattr(think, k) for k in same] == [getattr(plain, k) for k in same]


def test_a_transformers_profile_on_gpt_oss_is_refused(root):
    """Its converted file keeps the released MXFP4 experts; the Transformers backend loads
    bf16 weights, so gpt-oss runs on llama.cpp only."""
    text = (REPO / "models.toml").read_text(encoding="utf-8")
    found = re.search(r"^\[gpt-oss-20b\]\n.*?(?=^\[|\Z)", text, re.M | re.S)
    assert found, "no [gpt-oss-20b] in models.toml"
    (root / "models.toml").write_text(MODELS + "\n" + found.group(0), encoding="utf-8")
    model = read_models(root / "models.toml")[GPT_OSS]
    source = root / "source"  # the official weights, as a fetch leaves them
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    weights = root / "models" / GPT_OSS / f"{GPT_OSS}-MXFP4.gguf"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"GGUF fake weights")
    gguf = {"path": weights.relative_to(root).as_posix(), "size": 17, "quantization": "MXFP4"}
    write_lock_entry(root, GPT_OSS, {**model.to_json(), "source_dir": str(source), "gguf": gguf})
    (root / "profiles" / "hf.toml").write_text(
        f'backend = "transformers"\nmodel = "{GPT_OSS}"\nmode = "chat"\n', encoding="utf-8"
    )
    refused = None
    try:
        Session(root).prepare("hf")
    except ConfigError as e:
        refused = str(e)
    assert refused == (  # the words /profiles gives
        "Profile hf: gpt-oss-20b runs on llama.cpp only: its official weights are MXFP4, which "
        "its converted file keeps, and the Transformers backend loads bf16 weights. "
        'Set backend = "llama.cpp" in the profile.'
    )


def test_the_two_new_tiers_are_markers_and_off_by_default():
    options = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    options = options["pytest"]["ini_options"]
    named = {line.split(":")[0] for line in options["markers"]}
    for tier in ("gptoss", "gemma"):
        assert tier in named, tier
        assert f"not {tier}" in options["addopts"], tier
