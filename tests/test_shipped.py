"""The files Clarity ships: each loads through the loader Clarity uses, and none holds a
placeholder. Twice a shipped file broke only when someone first used it (v0.2.0's
models.toml, then the placeholder prompts)."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from clarity_chat.models import lock_entry, read_lock_file, source_files
from clarity_chat.profiles import (
    SAFETENSORS_ROUTE,
    load_defaults,
    load_profile,
    load_server_config,
    read_models,
)
from tests.conftest import REPO

PROFILES = sorted((REPO / "profiles").glob("*.toml"))
# Every file Clarity reads from the checkout, other than code.
SHIPPED = (
    [REPO / name for name in ("defaults.toml", "models.toml", "models.lock", "server.toml")]
    + PROFILES
    + sorted((REPO / "prompts").glob("*"))
)


def test_the_config_files_load():
    """Shipped files only: never the owner's local/models.toml or local/models.lock."""
    load_defaults(REPO)
    assert read_models(REPO / "models.toml")
    load_server_config(REPO)
    read_lock_file(REPO / "models.lock")


def shipped_and_locked() -> list[str]:
    return sorted(
        set(read_models(REPO / "models.toml")) & set(read_lock_file(REPO / "models.lock")["models"])
    )


@pytest.mark.parametrize("name", shipped_and_locked())
def test_each_locked_model_matches_its_entry_in_models_toml(tmp_path, name):
    """The whole-branch review's S8: the shipped models.lock was read only as JSON, so a
    revision changed in it alone passed. lock_entry checks it against models.toml, on
    copies of the two shipped files (never local/). Guards, green now."""
    for file in ("models.toml", "models.lock"):
        shutil.copy(REPO / file, tmp_path / file)
    entry = lock_entry(tmp_path, read_models(REPO / "models.toml")[name])
    if entry["route"] == SAFETENSORS_ROUTE:  # v0.4.7 R: its list of files is usable
        source_files(entry, "models.lock")


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_shipped_profile_loads(path):
    load_profile(REPO, path.stem, load_defaults(REPO))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_shipped_file_holds_a_placeholder(path):
    text = path.read_text(encoding="utf-8").lower()
    for word in ("placeholder", "todo", "fixme", "lorem ipsum"):
        assert word not in text, f"{path.name} contains {word!r}"


def test_the_tests_of_shipped_files_never_read_your_local_models(monkeypatch, tmp_path):
    """The whole-branch review's should 2: since B4, load_models and read_lock merge
    local/models.toml and local/models.lock, which are the owner's own files. The offline
    tests that read the repo's models read only the shipped ones. Here local/models.toml
    seems to exist, and reading it fails the test."""
    from pathlib import Path

    from clarity_chat import models, profiles
    from tests import test_models, test_recommended

    planted = REPO / "local" / "models.toml"
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == planted or is_file(p))
    read_toml = profiles.read_toml

    def read(path):
        assert Path(path) != planted, f"read the owner's {planted}"
        return read_toml(path)

    monkeypatch.setattr(profiles, "read_toml", read)
    monkeypatch.setattr(models, "read_toml", read)
    test_the_config_files_load()
    test_models.test_the_shipped_models_toml_loads()
    test_recommended.test_both_llama_profiles_take_meta_s_values_from_the_committed_lock()
    test_models.test_the_converter_s_environment_is_made_from_the_hashed_requirements(
        tmp_path, monkeypatch
    )


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_no_shipped_profile_names_a_label_set(path):
    """v0.4.8 S1: Clarity ships no labels, so no profile can name a set."""
    profile = load_profile(REPO, path.stem, load_defaults(REPO))
    assert getattr(profile, "label_set", "missing") is None


def test_clarity_ships_no_labels_toml():
    """v0.4.8 S1: local/labels.toml is yours alone. A guard, green before S1."""
    tracked = subprocess.run(
        ["git", "-C", str(REPO), "ls-files"], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    assert [name for name in tracked if name.endswith("labels.toml")] == []
