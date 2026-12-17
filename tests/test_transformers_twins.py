"""The shipped Transformers twins of llama.cpp profiles: each reads its twin's prompt with
its twin's settings, lists its samplers in the order Transformers applies them, and is the
profile one click makes its twin's vector on. Every maker root is a scratch copy of the
shipped files: nothing reads local/."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from clarity_chat import steer
from clarity_chat.backends.transformers_hf import FIXED_ORDER
from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from tests.conftest import REPO

TWINS = {  # each new Transformers profile: the llama.cpp profile whose prompt it reads
    "olmo-3-7b-chat-transformers": "olmo-3-7b-chat",
    "olmo-3-7b-chat-blank-transformers": "olmo-3-7b-chat-blank",
    "olmo-3-7b-instruct-text-transformers": "olmo-3-7b-instruct-text",
    "olmo-3-7b-base-transformers": "olmo-3-7b-base",
    "llama-3.1-8b-chat-transformers": "llama-3.1-8b-chat",
    "llama-3.1-8b-base-transformers": "llama-3.1-8b-base",
    "gemma-4-e4b-official-think": "gemma-4-e4b-think",
    "gemma-4-e4b-official": "gemma-4-e4b",
}
# Fields a twin may differ in. Gemma's official weights are a model entry of their own.
OWN = {"name", "path", "toml_text", "description", "backend", "device", "settings"}
OWN |= {"raw_settings", "files"}


def shipped_profile(name: str):
    path = REPO / "profiles" / f"{name}.toml"
    assert path.is_file(), f"no profiles/{name}.toml"
    return load_profile(REPO, name, load_defaults(REPO))


def shipped_root(root: Path) -> Path:
    """A scratch root with the shipped config and profiles, and no local/."""
    for name in ("defaults.toml", "server.toml", "models.toml"):
        shutil.copy(REPO / name, root / name)
    shutil.copytree(REPO / "profiles", root / "profiles")
    return root


@pytest.mark.parametrize(("name", "twin"), TWINS.items())
def test_each_transformers_twin_reads_its_twin_s_prompt_with_its_settings(name, twin):
    profile, other = shipped_profile(name), shipped_profile(twin)
    assert (profile.backend, profile.device, profile.steering) == ("transformers", "mps", None)
    model = "gemma-4-e4b-official" if twin.startswith("gemma") else other.model
    assert profile.model == model
    fields = [f.name for f in dataclasses.fields(profile) if f.name not in OWN | {"model"}]
    assert {f: getattr(profile, f) for f in fields} == {f: getattr(other, f) for f in fields}
    order = other.raw_settings.get("samplers") or load_defaults(REPO)["samplers"]
    written = {k: v for k, v in profile.raw_settings.items() if k != "samplers"}
    assert written == {k: v for k, v in other.raw_settings.items() if k != "samplers"}
    assert profile.raw_settings.get("samplers") == [s for s in FIXED_ORDER if s in order]
    assert profile.description, name


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("olmo-3-7b-chat", "olmo-3-7b-chat-transformers"),
        ("olmo-3-7b-chat-blank", "olmo-3-7b-chat-blank-transformers"),
        ("llama-3.1-8b-chat", "llama-3.1-8b-chat-transformers"),
        ("gemma-4-e4b-think", "gemma-4-e4b-official-think"),
        ("gemma-4-e4b", "gemma-4-e4b-official"),
        ("qwen3-8b-llamacpp", "qwen3-8b"),
        ("qwen3-8b-think-llamacpp", "qwen3-8b-think"),
        ("olmo-3-7b-think-llamacpp", "olmo-3-7b-think"),
    ],
)
def test_one_click_makes_each_chat_profile_s_vector_on_its_twin(tmp_path, target, expected):
    root = shipped_root(tmp_path)
    assert (root / "profiles" / f"{expected}.toml").is_file(), f"no profiles/{expected}.toml"
    defaults = load_defaults(root)
    target_profile = load_profile(root, target, defaults)
    assert steer.maker_for(root, target_profile, defaults).name == expected


def test_no_two_shipped_profiles_read_the_same_prompt_on_transformers(tmp_path):
    """Otherwise one click on a shipped profile would name both and refuse."""
    root = shipped_root(tmp_path)
    defaults = load_defaults(root)
    refused = {}
    for path in sorted((root / "profiles").glob("*.toml")):
        profile = load_profile(root, path.stem, defaults)
        try:
            steer.maker_for(root, profile, defaults)
        except ConfigError as e:
            if profile.mode != "chat":  # refused before any maker is looked for
                ending = f"is in {profile.mode} mode; one click steers a chat-mode profile."
                if not str(e).endswith(ending):
                    refused[path.stem] = str(e)
                continue
            if not str(e).startswith("No unsteered Transformers chat profile"):
                refused[path.stem] = str(e)
    assert not refused
    assert set(TWINS) <= {p.stem for p in (root / "profiles").glob("*.toml")}
