"""Setup's torch step, on every run, and `clarity setup --steering`: setup, then what one
click needs (torch, through the `hf` extra, and the maker's official weights), with both
sizes in setup's one question. On setup's fakes (tests/test_setup.py): nothing here
downloads or runs uv."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import setup as clarity_setup
from clarity_chat import steer
from clarity_chat.backends import transformers_hf
from clarity_chat.models import lock_entry, source_weights, write_lock_entry
from clarity_chat.profiles import ConfigError, load_models
from clarity_chat.setup import SIZES
from tests.fakes import FakeRunner
from tests.test_setup import (
    MAC,
    Says,
    done_root,
    made,
    made_up_cmake,  # noqa: F401  autouse: a made-up cmake, as CI syncs none
    question,
)

OFFICIAL = "gemma-4-e4b-official"  # one click's maker, under a made-up repo
OFFICIAL_ENTRY = f"""
[{OFFICIAL}]
route = "safetensors"
repo = "test/official"
revision = "0123456789abcdef0123456789abcdef01234567"
tokenizer_repo = "test/official"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
"""
WEIGHTS = 16_000_000_000  # the shipped models.lock's size for the official weights
TORCH = (150 * 10**6, 700 * 10**6)  # the hf extra: what it downloads, what it keeps
UV = "/Users/made-up/.local/bin/uv"
SYNC = [UV, "sync", "--locked", "--inexact", "--no-dev", "--extra", "hf"]
INSTALLING = f"Installing torch for the Transformers backend: {steer.SYNC} …"
TORCH_DONE = "torch for the Transformers backend: already done."


class Both(Says):
    """Says, with each question in `lines` too, so their order shows."""

    def ask(self, prompt: str) -> str:
        self.lines.append(f"? {prompt}")
        return super().ask(prompt)


class Fetch:
    """models.fetch for the official weights: records each name, then leaves the files and
    the local lock entry a real fetch would, at sizes of their own."""

    def __init__(self, says: Says | None = None) -> None:
        self.names: list[str] = []
        self.says = says

    def __call__(self, root: Path, model: Any, server: Any) -> dict[str, Any]:
        self.names.append(model.name)
        if self.says is not None:
            self.says.lines.append(f"fetched {model.name}")
        return fetched(root)


def fetched(root: Path) -> dict[str, Any]:
    folder = root / "models" / "official"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"fake")
    entry = {
        **load_models(root)[OFFICIAL].to_json(),
        "source_dir": "models/official",
        "source_files": [{"file": "model.safetensors", "size": 4, "sha256": "0" * 64}],
    }
    write_lock_entry(root, OFFICIAL, entry)
    return entry


@pytest.fixture
def official(root, monkeypatch):
    """The official entry in models.toml and its size in the shipped models.lock, and
    torch not installed, on a Mac whose GPU can hold the weights."""
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(OFFICIAL_ENTRY)
    shipped = {
        "schema_version": 1,
        "models": {
            OFFICIAL: {
                "name": OFFICIAL,
                "source_dir": "models/official",
                "source_files": [
                    {"file": "model.safetensors", "size": WEIGHTS, "sha256": "0" * 64}
                ],
            }
        },
    }
    (root / "models.lock").write_text(json.dumps(shipped), encoding="utf-8")
    monkeypatch.setattr(steer, "torch_installed", lambda: False)
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: 2 * WEIGHTS)  # it fits
    return root


@pytest.fixture
def steering(official):
    """`official`, with setup's own steps already done."""
    return done_root(official)


def with_steering(root: Path, state: Any, **kw: Any) -> clarity_setup.Setup:
    """A Setup on fakes that also sets up one click, as `--steering` makes it."""
    setup = made(root, state=state, uv=UV, **kw)
    setup.steering = OFFICIAL  # what cmd_setup's steering= sets
    return setup


def folder(root: Path) -> str:
    return f"~/{root.name}"  # the home folder is root's parent here


def test_the_question_adds_torch_and_the_official_weights(steering):
    root, state = steering
    says = Says(answers=["n"])
    with_steering(root, state, says=says).go()
    assert says.asked == [question(TORCH[0] + WEIGHTS, TORCH[1] + WEIGHTS, folder(root))]


@pytest.mark.parametrize("done", ["torch", "weights"])
def test_a_step_already_done_says_so_and_leaves_the_question_the_other(steering, monkeypatch, done):
    root, state = steering
    if done == "torch":
        monkeypatch.setattr(steer, "torch_installed", lambda: True)
        sizes = (WEIGHTS, WEIGHTS)
    else:
        fetched(root)
        sizes = TORCH
    says, run, fetch = Says(), FakeRunner(), Fetch()
    with_steering(root, state, says=says, run=run, fetch=fetch).go()
    assert says.asked == [question(*sizes, folder(root))]
    if done == "torch":
        assert TORCH_DONE in says.lines and fetch.names == [OFFICIAL]
        assert SYNC not in [argv[: len(SYNC)] for argv in run.argvs]
    else:
        assert f"{OFFICIAL}: already done." in says.lines and fetch.names == []


def test_both_done_asks_nothing_and_says_each_is_done(steering, monkeypatch):
    root, state = steering
    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    fetched(root)
    says, fetch = Says(answers=[]), Fetch()
    with_steering(root, state, says=says, fetch=fetch).go()
    assert says.asked == [] and fetch.names == []
    assert TORCH_DONE in says.lines and f"{OFFICIAL}: already done." in says.lines


def test_the_steps_run_in_order_each_said_before_it_runs(steering):
    root, state = steering
    says, run = Both(), FakeRunner()
    run.effects[UV] = lambda argv: says.lines.append("ran uv sync")
    with_steering(root, state, says=says, run=run, fetch=Fetch(says)).go()
    syncs = [argv for argv in run.argvs if argv[0] == UV]
    assert syncs == [[*SYNC, "--directory", str(root)]]  # in this folder, as one click says
    steps = [line for line in says.lines if not line.startswith("Made Clarity.command")]
    assert steps[:-1] == [
        f"? {question(TORCH[0] + WEIGHTS, TORCH[1] + WEIGHTS, folder(root))}",
        "llama.cpp's source: already done.",
        "llama-server: already done.",
        INSTALLING,
        "ran uv sync",
        "torch is installed.",
        f"fetched {OFFICIAL}",
    ]
    assert steps[-1].startswith("Setup is done.")


@pytest.mark.parametrize("no", ["n", "no"])
def test_no_downloads_nothing(steering, no):
    root, state = steering
    says, run, fetch = Says(answers=[no]), FakeRunner(), Fetch()
    with_steering(root, state, says=says, run=run, fetch=fetch).go()
    assert [argv for argv in run.argvs if argv[0] == UV] == [] and fetch.names == []
    assert says.lines[-1:] == ["Setup stopped. Nothing was downloaded."]


def test_a_failed_sync_stops_before_the_fetch_and_a_second_run_goes_on(steering):
    root, state = steering
    run, fetch = FakeRunner([(1, "Resolved 90 packages\nerror: made-up failure\n")]), Fetch()
    try:
        with_steering(root, state, run=run, fetch=fetch).go()
        said = "no refusal"
    except ConfigError as e:
        said = str(e)
    assert said == (
        "Installing torch failed: error: made-up failure. Run the same command again: it goes "
        "on from there."
    )
    assert fetch.names == []
    again = Fetch()
    with_steering(root, state, fetch=again).go()
    assert again.names == [OFFICIAL]


@pytest.mark.parametrize("torch_there", [False, True])
def test_weights_too_large_for_the_gpu_are_refused_once_torch_is_there_and_before_the_fetch(
    steering, monkeypatch, torch_there
):
    """The check needs torch. With torch installed already, it runs before the question,
    which would otherwise count 16 GB that one click would refuse to load; on a fresh
    install, it runs once torch is set up, before the download."""
    root, state = steering
    monkeypatch.setattr(steer, "torch_installed", lambda: torch_there)
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: 10_600_000_000)
    says, fetch = Both(), Fetch()
    try:
        with_steering(root, state, says=says, fetch=fetch).go()
        said = "no refusal"
    except ConfigError as e:
        said = str(e)
    assert said == (
        f"{OFFICIAL}'s weights are 16.0 GB, and Metal recommends at most 10.6 GB for this "
        "Mac's GPU, so Clarity won't load them. Run clarity setup without --steering to set up "
        "the chat."
    )
    assert fetch.names == []
    if torch_there:
        assert says.asked == [] and says.lines == []
    else:
        assert says.asked == [question(TORCH[0] + WEIGHTS, TORCH[1] + WEIGHTS, folder(root))]
        assert says.lines[-1] == "torch is installed."


@pytest.mark.parametrize("torch_there", [False, True])
def test_a_torch_that_won_t_import_stops_setup_with_how_to_reinstall_it(
    steering, monkeypatch, torch_there
):
    """Found but broken, after an interrupted sync or with a wheel for a newer macOS: the
    GPU check can't import it, so setup stops there, before the weights' download."""
    root, state = steering

    def broken():
        raise OSError("dlopen(libtorch_cpu.dylib, 0x0006): made-up reason")

    monkeypatch.setattr(steer, "torch_installed", lambda: torch_there)
    monkeypatch.setattr(transformers_hf, "metal_limit", broken)
    fetch = Fetch()
    try:
        with_steering(root, state, says=Both(), fetch=fetch).go()
        said = "no refusal"
    except ConfigError as e:
        said = str(e)
    except OSError as e:
        said = repr(e)
    assert said == (
        "Clarity couldn't import torch (dlopen(libtorch_cpu.dylib, 0x0006): made-up reason). "
        "To reinstall it, run this in Clarity's folder, then run clarity setup --steering "
        "again: uv sync --locked --inexact --no-dev --extra hf --reinstall-package torch"
    )
    assert fetch.names == []


def test_a_fresh_torch_install_clears_the_import_caches_before_the_check(steering, monkeypatch):
    """Setup imports torch in the process that just installed it, and Python caches the
    directory listings it imports from, so the caches go before the import."""
    import importlib

    root, state = steering
    happened: list[str] = []
    monkeypatch.setattr(importlib, "invalidate_caches", lambda: happened.append("caches"))
    monkeypatch.setattr(
        transformers_hf, "metal_limit", lambda: happened.append("torch") or 2 * WEIGHTS
    )
    with_steering(root, state, says=Both(), fetch=Fetch()).go()
    assert happened == ["caches", "torch"]


def test_afterwards_one_click_finds_the_official_weights(steering):
    """What one click's check reads, the Transformers backend's weights, is there, and setup
    counts it as done the next time."""
    root, state = steering
    fetch = Fetch()
    with_steering(root, state, fetch=fetch).go()
    assert fetch.names == [OFFICIAL]
    assert source_weights(root, lock_entry(root, load_models(root)[OFFICIAL])).is_dir()
    says = Says(answers=["n"])
    with_steering(root, state, says=says).go()
    assert says.asked == [question(*TORCH, folder(root))]  # torch is still the fake's "no"


def test_plain_setup_installs_torch_after_one_question(steering):
    """Without `--steering`, torch is set up all the same, and the official weights aren't."""
    root, state = steering
    says, run, fetch = Both(), FakeRunner(), Fetch()
    run.effects[UV] = lambda argv: says.lines.append("ran uv sync")
    made(root, state=state, says=says, run=run, uv=UV, fetch=fetch).go()
    assert [argv for argv in run.argvs if argv[0] == UV] == [[*SYNC, "--directory", str(root)]]
    steps = [line for line in says.lines if not line.startswith("Made Clarity.command")]
    assert steps[:-1] == [
        f"? {question(*TORCH, folder(root))}",
        "llama.cpp's source: already done.",
        "llama-server: already done.",
        INSTALLING,
        "ran uv sync",
        "torch is installed.",
    ]
    assert fetch.names == [] and not any(OFFICIAL in line for line in says.lines)


def test_plain_setup_with_torch_installed_says_it_is_done_and_asks_nothing(steering, monkeypatch):
    root, state = steering
    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    says, run = Says(answers=[]), FakeRunner()
    made(root, state=state, says=says, run=run, uv=UV).go()
    assert says.asked == [] and [argv for argv in run.argvs if argv[0] == UV] == []
    assert TORCH_DONE in says.lines


def test_plain_setup_installs_torch_after_its_models(steering, monkeypatch):
    """A failed torch install leaves setup's own models fetched, so the chat works."""
    root, state = steering
    says, run = Both(), FakeRunner()
    run.effects[UV] = lambda argv: says.lines.append("ran uv sync")
    fetch = Fetch(says)
    monkeypatch.setattr(clarity_setup, "SIZES", {**SIZES, OFFICIAL: (WEIGHTS, WEIGHTS)})
    # a model of setup's own, standing in for gemma-4-e4b
    made(root, state=state, says=says, run=run, uv=UV, fetch=fetch, models=(OFFICIAL,)).go()
    steps = [f"fetched {OFFICIAL}", INSTALLING]
    assert [line for line in says.lines if line in steps] == steps


def test_a_failed_torch_install_leaves_the_launcher_written(steering):
    """The chat works without torch, so the launcher is written before the torch step."""
    root, state = steering
    run = FakeRunner([(1, "error: made-up failure\n")])
    with pytest.raises(ConfigError, match="Installing torch failed"):
        made(root, state=state, run=run, uv=UV).go()
    assert (root / "Desktop" / "Clarity.command").is_file()


def test_the_flag_reaches_setup(official, tmp_path, monkeypatch, capsys):
    import io

    from clarity_chat import cli

    root = official
    home = tmp_path / "home"  # cmd_setup's Path.home(): never the real Desktop
    (home / "Desktop").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Path.home() on Windows
    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    monkeypatch.setattr(clarity_setup, "SETUP_MODELS", ())
    monkeypatch.setenv("UV", UV)
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    try:
        code = cli.main(["--root", str(root), "setup", "--steering"])
    except SystemExit as e:  # an unknown flag
        code = e.code
    assert code == 1  # the question declined; an unknown flag would be 2
    out = capsys.readouterr().out
    total = f"{(SIZES['source'][0] + SIZES['build'][0] + TORCH[0] + WEIGHTS) / 1e9:.1f}"
    assert f"Setup will download about {total} GB" in out
    assert shlex.join(SYNC[1:]) not in out  # "no": nothing ran


def test_without_the_weights_size_setup_stops_before_the_question(steering):
    root, state = steering
    (root / "models.lock").unlink()
    says = Says(answers=[])
    try:
        with_steering(root, state, says=says).go()
        said = "no refusal"
    except ConfigError as e:
        said = str(e)
    assert said == f"models.lock doesn't list {OFFICIAL}'s files, so setup can't size it."
    assert says.asked == []
