"""The live tier (`-m setup`): setup's own functions fetch llama.cpp at an earlier pin
from GitHub into a temporary folder, move it to the pin and build llama-server there (the
source and build steps only: no models, no launcher). Needs network to GitHub,
`uv sync --group setup` (cmake) and about 5 minutes; nothing here touches the checkout's
vendor/llama.cpp.

    uv run pytest -m setup -v -s
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from clarity_chat.logs import git_state
from clarity_chat.profiles import ConfigError, load_server_config
from clarity_chat.setup import Setup, run_logged, this_mac, venv_cmake
from tests.conftest import REPO

pytestmark = pytest.mark.setup

# server.toml's pin before the one it has now, so the test fetches there first.
EARLIER = "f477f795cb071baf5b8af6488378366a72034ac4"


def shape(folder: Path, env: dict[str, str]) -> dict[str, object]:
    """What setup's fetch, and a build in it, leave in a checkout, read with git in setup's
    own environment: the shape setup moves to a new pin and any other checkout doesn't have."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(folder), *args], env=env, capture_output=True, text=True
        )

    shallow = folder / ".git" / "shallow"
    return {
        "own .git": (folder / ".git").is_dir(),
        "detached": git("symbolic-ref", "-q", "HEAD").returncode == 1,
        "refs": git("for-each-ref").stdout,
        "remotes": git("remote").stdout,
        "shallow": shallow.read_text().split() if shallow.is_file() else None,
        "commits": git("rev-list", "--count", "HEAD").stdout.strip(),
        "status": git("status", "--porcelain", "--ignored").stdout.splitlines(),
    }


def fresh(commit: str, status: list[str]) -> dict[str, object]:
    """The shape at commit, with that status."""
    return {
        "own .git": True, "detached": True, "refs": "", "remotes": "", "shallow": [commit],
        "commits": "1", "status": status,
    }  # fmt: skip


def test_setup_fetches_llama_cpp_moves_it_to_the_pin_and_builds_it(tmp_path):
    """The source step alone, through setup's own functions: the Mac's checks, the
    never-touch check, then the .partial fetch and rename, at an earlier pin. Then the move to
    today's pin, one build, and the shape again. Not go(): it also fetches the models (bge-m3:
    2.27 GB) and writes the launcher on the real Desktop. Without network the fetch is refused
    (a ConfigError), so the test fails; it never skips. A refused move is kept and asserted
    last: what's there is still built, so the shape after a build is read either way.

    The platform and memory checks are real: CI's macOS runner, with 7 GB, takes the path
    an 8 GB Mac does."""
    shutil.copy(REPO / "defaults.toml", tmp_path / "defaults.toml")
    pinned = (REPO / "server.toml").read_text(encoding="utf-8")
    pin = load_server_config(REPO).llama_cpp_commit
    assert pin != EARLIER and pinned.count(pin) == 1
    (tmp_path / "server.toml").write_text(pinned.replace(pin, EARLIER), encoding="utf-8")
    said: list[str] = []
    mac = this_mac(tmp_path)
    print(f"\nthis Mac's memory: {mac.memory / 1024**3:.1f} GiB")

    def setup() -> Setup:
        return Setup(
            tmp_path, mac, run_logged, lambda q: "n", said.append,
            home=tmp_path, desktop=tmp_path / "Desktop", uv="uv", cmake=str(venv_cmake()),
        )  # fmt: skip

    early = setup()
    early.check_mac()
    assert early.check_source() is False  # nothing there yet
    early.fetch_source()
    folder = load_server_config(tmp_path).llama_cpp_dir
    assert folder.is_relative_to(tmp_path)
    assert git_state(folder) == {"commit": EARLIER, "dirty": False}
    assert not (folder.parent / "llama.cpp.partial").exists()
    print("the shape after the fetch:", shape(folder, early.git_env()))
    assert shape(folder, early.git_env()) == fresh(EARLIER, [])

    (tmp_path / "server.toml").write_text(pinned, encoding="utf-8")
    late = setup()
    try:
        assert late.check_source() is False  # at another commit, with setup's shape
        late.fetch_source()
        refused = None
    except ConfigError as e:
        refused = str(e)
    # Getting started's lines, the venv's cmake, the cleared environment.
    built = early if refused else late
    built.build()
    assert built.built(), "llama-server doesn't report the pin"
    print("the shape after the build:", shape(folder, built.git_env()))
    assert shape(folder, built.git_env()) == fresh(built.pin, ["!! build/"])
    log = (folder / "build" / "clarity-build.log").read_text(encoding="utf-8")
    print("\n" + "\n".join(said))
    print("LLAMA_CURL in the build's output:", [
        line for line in log.splitlines() if "LLAMA_CURL" in line
    ] or "nothing")  # fmt: skip
    assert refused is None, f"the move was refused: {refused}"
    assert git_state(folder) == {"commit": pin, "dirty": False}
    assert not (folder.parent / "llama.cpp.partial").exists()
    assert f"Deleting {late.named} at {EARLIER[:12]}, which setup made." in said
