"""The files Clarity ships: each loads through the loader Clarity uses, and none holds a
placeholder. Without these checks, a broken shipped file shows only when someone first uses
it."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from clarity_chat.models import lock_entry, read_lock_file, source_files
from clarity_chat.profiles import (
    SAFETENSORS_ROUTE,
    ConfigError,
    load_defaults,
    load_profile,
    load_server_config,
    read_models,
)
from clarity_chat.shortlist import read_shortlist
from tests.conftest import REPO

PROFILES = sorted((REPO / "profiles").glob("*.toml"))
# Every file Clarity reads from the checkout, other than code.
SHIPPED = [
    REPO / name
    for name in ("defaults.toml", "models.toml", "models.lock", "server.toml", "shortlist.toml")
] + PROFILES


def test_the_config_files_load():
    """Shipped files only: never the user's local/models.toml or local/models.lock."""
    load_defaults(REPO)
    models = read_models(REPO / "models.toml")
    assert models
    assert read_shortlist(REPO, models)
    load_server_config(REPO)
    read_lock_file(REPO / "models.lock")


def shipped_and_locked() -> list[str]:
    return sorted(
        set(read_models(REPO / "models.toml")) & set(read_lock_file(REPO / "models.lock")["models"])
    )


@pytest.mark.parametrize("name", shipped_and_locked())
def test_each_locked_model_matches_its_entry_in_models_toml(tmp_path, name):
    """lock_entry checks the shipped models.lock against models.toml, on copies of the two
    shipped files (never local/), so a revision changed in the lock alone fails."""
    for file in ("models.toml", "models.lock"):
        shutil.copy(REPO / file, tmp_path / file)
    entry = lock_entry(tmp_path, read_models(REPO / "models.toml")[name])
    if entry["route"] == SAFETENSORS_ROUTE:  # its list of files is usable
        source_files(entry, "models.lock")


@pytest.mark.parametrize("name", sorted(read_lock_file(REPO / "models.lock")["models"]))
def test_setup_can_size_each_shipped_model_it_may_fetch_again(root, name):
    """A release that moves a model's pins has setup fetch it again, and its question
    gives the size first: a model it can't size would stop setup, llama.cpp's move with
    it. A setup in the `root` fixture, on fakes, sizes the shipped entry."""
    from clarity_chat.setup import GIB, Mac, Setup

    setup = Setup(
        root,
        Mac("Darwin", "arm64", 32 * GIB, 200 * GIB),
        lambda argv, env: (0, ""),
        lambda question: "n",
        lambda line: None,
        home=root.parent,
        desktop=root,
        uv="uv",
        cmake="cmake",
    )
    entry = read_lock_file(REPO / "models.lock")["models"][name]
    try:
        sized: tuple[int, int] | str = setup.again_size(name, entry)
    except ConfigError as e:
        sized = str(e)
    assert isinstance(sized, tuple) and 0 < sized[0] <= sized[1], sized


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_shipped_profile_loads(path):
    load_profile(REPO, path.stem, load_defaults(REPO))


@pytest.mark.parametrize("name", ["gemma-4-e4b-think", "gemma-4-e4b-official-think"])
def test_gemma_s_thinking_profiles_start_at_16384_tokens(name):
    """A reply of up to 4,096 tokens leaves 12,288 for the prompt, so a chat that searches
    documents isn't refused at its third question."""
    profile = load_profile(REPO, name, load_defaults(REPO))
    assert (profile.ctx_size, profile.settings["max_tokens"].value) == (16384, 4096)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_shipped_file_holds_a_placeholder(path):
    text = path.read_text(encoding="utf-8").lower()
    for word in ("placeholder", "todo", "fixme", "lorem ipsum"):
        assert word not in text, f"{path.name} contains {word!r}"


def test_the_tests_of_shipped_files_never_read_your_local_models(monkeypatch, tmp_path):
    """load_models and read_lock merge
    local/models.toml and local/models.lock, which are the user's own files. The offline
    tests that read the repo's models read only the shipped ones. Here local/models.toml
    seems to exist, and reading it fails the test."""
    from pathlib import Path

    from clarity_chat import models, profiles
    from tests import test_models, test_recommended, test_shortlist

    planted = REPO / "local" / "models.toml"
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p == planted or is_file(p))
    read_toml = profiles.read_toml

    def read(path):
        assert Path(path) != planted, f"read your own {planted}"
        return read_toml(path)

    monkeypatch.setattr(profiles, "read_toml", read)
    monkeypatch.setattr(models, "read_toml", read)
    test_the_config_files_load()
    test_models.test_the_shipped_models_toml_loads()
    test_recommended.test_both_llama_profiles_take_meta_s_values_from_the_committed_lock()
    test_models.test_the_converter_s_environment_is_made_from_the_hashed_requirements(
        tmp_path, monkeypatch
    )
    test_shortlist.test_the_shortlist_is_shipped_and_reads()
    test_shortlist.test_every_shipped_model_with_a_profile_is_in_the_shortlist_once()


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_no_shipped_profile_names_a_label_set(path):
    """Clarity ships no labels, so no profile can name a set."""
    profile = load_profile(REPO, path.stem, load_defaults(REPO))
    assert getattr(profile, "label_set", "missing") is None


# Folders that aren't shipped (.gitignore's, and git's own), skipped by name at any depth.
# The walk needs no git checkout, so it holds in a `git archive` copy or an sdist too.
NOT_SHIPPED = {
    "local", "logs", "runs", "notes", "models", "vendor", "build", "dist",
    ".git", ".venv", ".pytest_cache", ".ruff_cache", ".hypothesis", "__pycache__",
}  # fmt: skip


def labels_files(root: Path) -> list[str]:
    """Every labels.toml under root outside the folders that aren't shipped."""
    found = []
    for folder, names, files in os.walk(root):
        names[:] = [n for n in names if n not in NOT_SHIPPED]
        if "labels.toml" in files:
            found.append((Path(folder) / "labels.toml").relative_to(root).as_posix())
    return found


def test_clarity_ships_no_labels_toml():
    """local/labels.toml is yours alone."""
    assert labels_files(REPO) == []


def test_the_walk_finds_a_labels_toml_outside_local(tmp_path):
    for where in ("local", "docs", "src/pkg", "logs", ".venv/lib"):
        (tmp_path / where).mkdir(parents=True)
        (tmp_path / where / "labels.toml").write_text('[made_up]\na = ""\n', encoding="utf-8")
    assert sorted(labels_files(tmp_path)) == ["docs/labels.toml", "src/pkg/labels.toml"]


def test_no_shipped_description_says_yours():
    """The picker's search finds your own profiles by "yours", the heading they sit under, and
    it searches descriptions too. A shipped description that says "yours" would come up."""
    said = {
        path.stem
        for path in PROFILES
        if "yours" in (load_profile(REPO, path.stem, load_defaults(REPO)).description or "").lower()
    }
    assert said == set()
