"""`clarity setup`'s checks, its one question and llama.cpp's source, offline.

The Mac's facts (platform, memory, free disk) and the home folder are parameters; every
command goes through FakeRunner, and git_state through a fake, so nothing here runs git,
touches the network or reads the checkout's vendor/llama.cpp. What the fakes imitate is
gated live by `-m setup` (tests/test_setup_live.py).
"""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import setup as clarity_setup
from clarity_chat import steer
from clarity_chat.profiles import ConfigError, load_server_config
from clarity_chat.setup import GIB, SIZES, Mac, Setup
from tests.fakes import FakeRunner

MAC = Mac(system="Darwin", machine="arm64", memory=32 * GIB, free=212 * 10**9)


@pytest.fixture(autouse=True)
def made_up_cmake(monkeypatch, tmp_path_factory):
    """Every test here stands in a made-up cmake for the setup group's, so `clarity setup`
    through cli.main gets past its cmake check whatever this environment synced: CI syncs
    without the setup group, and a local .venv may keep its cmake from an earlier sync. The
    test of the refusal sets its own missing path."""
    cmake = tmp_path_factory.mktemp("venv") / "cmake"
    cmake.write_text("made up", encoding="utf-8")
    monkeypatch.setattr(clarity_setup, "venv_cmake", lambda: cmake)


@pytest.fixture(autouse=True)
def torch_there(monkeypatch):
    """torch installed, whatever this environment synced, so setup's torch step is already
    done here; tests/test_setup_steering.py tests the step."""
    monkeypatch.setattr(steer, "torch_installed", lambda: True)


CMAKE = "/Users/made-up/Clarity/.venv/bin/cmake"  # the venv's own, by path


class Says:
    """What setup said, and the answers it gets, in order."""

    def __init__(self, answers: list[str] | None = None) -> None:
        self.lines: list[str] = []
        self.asked: list[str] = []
        self.answers = list(answers or ["y"])

    def say(self, line: str) -> None:
        self.lines.append(line)

    def ask(self, prompt: str) -> str:
        self.asked.append(prompt)
        return self.answers.pop(0)


def pin(root: Path) -> str:
    return load_server_config(root).llama_cpp_commit


def states(root: Path, **by_folder: dict[str, Any]):
    """A git_state fake: each folder's state by name (`partial`, `source`); a folder not
    named isn't a checkout. Records the folders asked about."""
    asked: list[Path] = []
    envs: list[dict[str, str] | None] = []  # the environment each git_state ran with

    def state(folder: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
        asked.append(folder)
        envs.append(env)
        key = "partial" if folder.name.endswith(".partial") else "source"
        return by_folder.get(key, {"commit": None, "dirty": None, "error": "not a git repo"})

    state.asked = asked  # ty: ignore[unresolved-attribute]
    state.envs = envs  # ty: ignore[unresolved-attribute]
    return state


def made(
    root: Path,
    mac: Mac = MAC,
    run=None,
    says=None,
    state=None,
    home=None,
    models=(),
    fetch=None,
    desktop=None,
    uv="/Users/made-up/.local/bin/uv",
    cmake=CMAKE,
) -> Setup:
    """A Setup on fakes. `models`: the models it sets up (none by default);
    `fetch`: a fake fetch (a FakeFetch)."""
    says = says or Says()
    return Setup(
        root,
        mac,
        run if run is not None else FakeRunner(),
        says.ask,
        says.say,
        state or states(root, partial={"commit": pin(root), "dirty": False}),
        home=home or root.parent,
        models=models,
        fetch=fetch or FakeFetch(),
        desktop=desktop or desktop_of(root),
        uv=uv,
        cmake=cmake,
    )


def desktop_of(root: Path) -> Path:
    """A Desktop of the test's own (root's parent is shared by a session's tests)."""
    desktop = root / "Desktop"
    desktop.mkdir(exist_ok=True)
    return desktop


class FakeFetch:
    """models.fetch offline: records each name, and leaves what a real fetch would (a
    weights file and its lock entry, conftest's fake_fetch), or raises `fails[name]`."""

    def __init__(self, fails: dict[str, Exception] | None = None) -> None:
        self.names: list[str] = []
        self.fails = fails or {}

    def __call__(self, root: Path, model: Any, server: Any) -> dict[str, Any]:
        from tests.conftest import fake_fetch

        self.names.append(model.name)
        if model.name in self.fails:
            raise self.fails[model.name]
        fake_fetch(root, model.name)
        return {}


def binary(root: Path) -> Path:
    """Where the build puts llama-server, made so the build step finds it done."""
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"  # as server_binary finds it
    path = load_server_config(root).llama_cpp_dir / "build" / "bin" / exe
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"made up")
    return path


def source(root: Path, checkout: bool = True) -> Path:
    """vendor/llama.cpp, with a .git of its own (a checkout, whose state the fake gives)
    unless `checkout` is False (a plain folder)."""
    folder = load_server_config(root).llama_cpp_dir
    folder.mkdir(parents=True, exist_ok=True)
    if checkout:
        (folder / ".git").mkdir(exist_ok=True)
    return folder


# --- the Mac, before anything runs


@pytest.mark.parametrize(
    "system, machine", [("Linux", "x86_64"), ("Windows", "AMD64"), ("Darwin", "x86_64")]
)
def test_another_platform_is_refused_before_any_step(root, system, machine):
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, Mac(system, machine, 32 * GIB, MAC.free), run, says).go()
    assert str(refused.value) == (
        f"Setup needs a Mac with Apple silicon; this computer is {system} on {machine}. To "
        'install by hand, follow "Install by hand" in docs/getting-started.md.'
    )
    assert run.calls == [] and says.asked == []


@pytest.mark.parametrize("memory", [8, 32])
def test_any_mac_s_memory_passes_and_the_question_says_it(root, memory):
    """No memory floor: an 8 GB Mac is told the same line as the 32 GB Mac the figures
    were measured on."""
    says = Says()
    try:
        made(root, Mac("Darwin", "arm64", memory * GIB, MAC.free), says=says).go()
    except ConfigError as e:
        pytest.fail(f"setup refused: {e}")
    assert says.asked == [
        question(*missing_bytes("source", "build"), f"~/{root.name}", memory=memory)
    ]


# --- the disk and the one question


def missing_bytes(*pieces: str) -> tuple[int, int]:
    return sum(SIZES[p][0] for p in pieces), sum(SIZES[p][1] for p in pieces)


def test_too_little_disk_is_refused_before_the_question(root):
    _, keep = missing_bytes("source", "build")
    free = keep + 5 * 10**9 - 1
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, Mac("Darwin", "arm64", 32 * GIB, free), run, says).go()
    need = f"{(keep + 5 * 10**9) / 1e9:.1f}"
    assert str(refused.value) == (
        f"Setup needs {need} GB free for what it still has to keep, with 5 GB to spare; this "
        f"disk has {free / 1e9:.1f} GB free."
    )
    assert run.calls == [] and says.asked == []


# The question's sentence for the converter's share of the sizes, as Getting started gives it.
ESTIMATE = (
    "Those figures hold estimates for the tools that convert a model to GGUF: 0.5 GB of the "
    "download and 1.2 GB of what's kept."
)


def question(
    download: int,
    keep: int,
    folder: str = "~/Clarity",
    memory: int = 32,
    move: str = "",
    converter: bool = False,
) -> str:
    """Setup's one question, on a Mac with `memory` GB (MAC's by default), with the line
    that says llama.cpp's move, if it moves. With the converter in the sizes, it says its
    share is an estimate."""
    estimate = f" {ESTIMATE}" if converter else ""
    return (
        f"This Mac has {memory} GB of memory. The first model and the search model together "
        "used about 4.4 GB of GPU memory and about 3.2 GB of other memory. That was measured "
        "on a 32 GB Mac, the only size Clarity has been tested on.\n"
        f"{move + chr(10) if move else ''}"
        f"Setup will download about {download / 1e9:.1f} GB and keep about {keep / 1e9:.1f} GB "
        f"in {folder} and your Hugging Face and uv caches.{estimate} Free: 212.0 GB. "
        "Continue? [Y/n] "
    )


def test_getting_started_gives_the_question_s_estimate_sentence():
    from tests.conftest import REPO

    doc = (REPO / "docs" / "getting-started.md").read_text(encoding="utf-8")
    assert ESTIMATE in doc


def test_the_question_adds_up_what_is_missing(root):
    folder = f"~/{root.name}"  # the home folder is root's parent here
    says = Says()
    made(root, says=says).go()
    assert says.asked == [question(*missing_bytes("source", "build"), folder)]
    shutil.rmtree(source(root) / "build")  # the source there, llama-server not built
    says = Says()
    made(root, says=says, state=states(root, source={"commit": pin(root), "dirty": False})).go()
    assert says.asked == [question(*missing_bytes("build"), folder)]


def test_nothing_missing_asks_nothing_and_says_each_step_is_done(root):
    source(root)
    binary(root)
    says, run = Says(answers=[]), FakeRunner()
    made(
        root, run=run, says=says, state=states(root, source={"commit": pin(root), "dirty": False})
    ).go()
    assert says.asked == [] and run.of("git") == [] and run.of("cmake") == []
    assert "llama.cpp's source: already done." in says.lines


@pytest.mark.parametrize("no", ["n", "no", "N"])
def test_no_runs_nothing(root, no):
    run, says = FakeRunner(), Says(answers=[no])
    made(root, run=run, says=says).go()
    assert run.calls == []
    assert says.lines[-1:] == ["Setup stopped. Nothing was downloaded."]
    assert not (load_server_config(root).llama_cpp_dir.parent / "llama.cpp.partial").exists()


# --- llama.cpp's source


def git_argvs(root: Path) -> list[list[str]]:
    partial = str(load_server_config(root).llama_cpp_dir.parent / "llama.cpp.partial")
    commit = pin(root)
    return [
        ["git", "-C", partial, "init", "-q"],
        ["git", "-C", partial, "fetch", "--depth", "1", "-q", clarity_setup.LLAMA_URL, commit],
        ["git", "-C", partial, "checkout", "--detach", "-q", commit],
    ]


def test_the_source_is_fetched_into_partial_and_renamed(root):
    run, says = FakeRunner(), Says()
    made(root, run=run, says=says).go()
    assert run.of("git") == git_argvs(root)
    folder = load_server_config(root).llama_cpp_dir
    assert folder.is_dir() and not (folder.parent / "llama.cpp.partial").exists()
    assert f"Fetching llama.cpp's source at {pin(root)[:12]} …" in says.lines


def test_git_runs_with_a_cleared_environment(root, monkeypatch):
    monkeypatch.setenv("GIT_DIR", "/elsewhere")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/made/up/gitconfig")
    run = FakeRunner()
    made(root, run=run, home=Path("/Users/made-up")).go()
    assert run.calls, "git never ran"
    for argv, env in run.calls:
        if argv[0] != "git":
            continue
        assert set(env) == {
            "PATH", "HOME", "LANG", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL",
            "GIT_TERMINAL_PROMPT",
        }  # fmt: skip
        # HOME as setup builds it, from a Path: backslashes on Windows
        assert env["GIT_CONFIG_GLOBAL"] == os.devnull and env["HOME"] == str(Path("/Users/made-up"))


def test_a_failed_fetch_leaves_partial_and_the_next_run_starts_again(root):
    run, says = FakeRunner([(0, ""), (128, "fatal: unable to access 'made up'")]), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says).go()
    assert str(refused.value) == (
        "Fetching llama.cpp's source failed: fatal: unable to access 'made up'. Run setup "
        "again: it starts the fetch over."
    )
    partial = load_server_config(root).llama_cpp_dir.parent / "llama.cpp.partial"
    assert partial.is_dir() and not load_server_config(root).llama_cpp_dir.exists()
    run, says = FakeRunner(), Says()
    made(root, run=run, says=says).go()
    assert "Deleting vendor/llama.cpp.partial, left by a setup that didn't finish." in says.lines
    assert run.of("git") == git_argvs(root)


@pytest.mark.parametrize("dirty", [True, None], ids=["dirty", "status-failed"])
def test_a_partial_that_isn_t_at_the_pin_and_clean_isn_t_renamed(root, dirty):
    """At the pin, with changes or with a git status that failed
    (dirty None): neither is known clean, so neither is renamed."""
    state = states(root, partial={"commit": pin(root), "dirty": dirty})
    with pytest.raises(ConfigError) as refused:
        made(root, state=state).go()
    assert "didn't check out" in str(refused.value)
    assert not load_server_config(root).llama_cpp_dir.exists()


@pytest.mark.parametrize(
    "state, why",
    [
        ({"commit": "0" * 40, "dirty": False}, "is at commit 000000000000, not the pinned "),
        ({"commit": "PIN", "dirty": True}, "has uncommitted changes"),
        (None, "isn't a git checkout"),
    ],
    ids=["another-commit", "dirty", "not-a-checkout"],
)
def test_a_source_setup_didn_t_make_is_refused_untouched(root, state, why):
    folder = source(root, checkout=state is not None)
    (folder / "mine.txt").write_text("made up", encoding="utf-8")
    if state is not None and state["commit"] == "PIN":
        state = {**state, "commit": pin(root)}
    run, says = FakeRunner(), Says()
    fake = states(root, source=state) if state is not None else states(root)
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=fake).go()
    assert str(refused.value).startswith(f"vendor/llama.cpp {why}")
    assert str(refused.value).endswith(
        "so setup leaves it alone: it may be your own work. Move it out of vendor/, then run "
        "setup again."
    )
    assert run.calls == [] and says.asked == []
    assert sorted(p.name for p in folder.iterdir()) == (
        [".git", "mine.txt"] if state is not None else ["mine.txt"]
    )


# --- the lock


def test_setup_while_clarity_runs_is_refused(root, capsys, monkeypatch):
    from clarity_chat import cli, instance

    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    with instance.hold(root, "ui"):
        assert cli.main(["--root", str(root), "setup"]) == 1
    assert "Clarity is already running in this project" in capsys.readouterr().err


def test_setup_says_what_it_found_left_by_a_clarity_that_crashed(root, capsys, monkeypatch):
    """As chat, ui, run, replay and vector make say it: the lock's record may stop a
    llama-server, and setup deletes the record when it exits."""
    from clarity_chat import cli, setup

    (root / "local").mkdir(exist_ok=True)
    (root / "local" / "clarity.json").write_text('{"server": 5}', encoding="utf-8")
    monkeypatch.setattr(setup, "cmd_setup", lambda root, steering: 0)
    assert cli.main(["--root", str(root), "setup"]) == 0
    assert "can't be read; nothing was stopped" in capsys.readouterr().err


# --- The models and the end

TINY2 = """
[tiny2]
route = "gguf"
repo = "test/tiny2-gguf"
revision = "0123456789abcdef0123456789abcdef01234567"
file = "tiny2.gguf"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"  # fake_fetch's
tokenizer_repo = "test/tiny2"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
"""


@pytest.fixture
def two_models(root, monkeypatch):
    """The made-up `tiny` (convert route) and `tiny2` (gguf route), with sizes, and
    llama.cpp's source and build already there."""
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(TINY2)
    monkeypatch.setitem(SIZES, "tiny", (3 * 10**9, 4 * 10**9))
    monkeypatch.setitem(SIZES, "tiny2", (2 * 10**9, 2 * 10**9))
    source(root)
    binary(root)
    return root, states(root, source={"commit": pin(root), "dirty": False})


def test_each_missing_model_is_fetched_in_order_after_one_question(two_models):
    root, state = two_models
    says, fetch = Says(), FakeFetch()
    made(root, says=says, state=state, models=("tiny", "tiny2"), fetch=fetch).go()
    download, keep = missing_bytes("tiny", "tiny2", "converter")
    assert says.asked == [question(download, keep, f"~/{root.name}", converter=True)]
    assert fetch.names == ["tiny", "tiny2"]


def test_a_fetched_model_is_already_done_and_nothing_is_asked(two_models):
    from tests.conftest import fake_fetch

    root, state = two_models
    fake_fetch(root, "tiny")
    fake_fetch(root, "tiny2")
    says, fetch = Says(answers=[]), FakeFetch()
    made(root, says=says, state=state, models=("tiny", "tiny2"), fetch=fetch).go()
    assert fetch.names == [] and says.asked == []
    assert "tiny: already done." in says.lines and "tiny2: already done." in says.lines


def test_the_converter_counts_only_while_a_convert_model_is_missing(two_models):
    from tests.conftest import fake_fetch

    root, state = two_models
    fake_fetch(root, "tiny")  # the convert route's model is there
    says = Says()
    made(root, says=says, state=state, models=("tiny", "tiny2"), fetch=FakeFetch()).go()
    assert says.asked == [question(*missing_bytes("tiny2"), f"~/{root.name}")]


def test_a_failed_fetch_stops_setup_and_the_next_run_fetches_only_what_s_missing(two_models):
    root, state = two_models
    failing = FakeFetch({"tiny2": ConfigError("A made-up refusal.")})
    with pytest.raises(ConfigError, match="A made-up refusal."):
        made(root, state=state, models=("tiny", "tiny2"), fetch=failing).go()
    assert failing.names == ["tiny", "tiny2"]
    again = FakeFetch()
    made(root, state=state, models=("tiny", "tiny2"), fetch=again).go()
    assert again.names == ["tiny2"]


def test_the_end_says_how_to_start_next_time(two_models):
    root, state = two_models
    says = Says()
    made(root, says=says, state=state, models=("tiny",), fetch=FakeFetch()).go()
    assert says.lines[-1] == (
        "Setup is done. Next time, double-click Clarity.command on your Desktop to start "
        "Clarity, or run the same command again to check the setup."
    )


class Terminal(io.StringIO):
    """A terminal's screen for progress bars: it says it's a TTY, so tqdm draws, and
    `screen` renders carriage returns and cursor-up moves as a terminal would."""

    def isatty(self) -> bool:
        return True

    def screen(self) -> list[str]:
        rows: list[list[str]] = [[]]
        row = column = 0
        text = self.getvalue().replace("\x1b[A", "\0")
        for char in text:
            if char == "\n":
                row, column = row + 1, 0
            elif char == "\r":
                column = 0
            elif char == "\0":
                row -= 1
            else:
                while len(rows) <= row:
                    rows.append([])
                line = rows[row]
                line.extend(" " * (column + 1 - len(line)))
                line[column] = char
                column += 1
            while len(rows) <= row:
                rows.append([])
        return [shown for line in rows if (shown := "".join(line).rstrip())]


def hub(downloads: int):
    """huggingface_hub 2.4's snapshot_download, offline: it opens its two byte bars with
    the class it's given, moves them by `downloads` bytes (0 when every file is already
    cached), marks them complete, and leaves them open. A reference cycle keeps them until a
    garbage collection, which may come after setup's last line."""
    import logging

    from huggingface_hub.utils.tqdm import _create_progress_bar, tqdm

    def snapshot_download(repo, *, tqdm_class=None, **kwargs):
        bars = [
            _create_progress_bar(
                cls=tqdm_class or tqdm,
                log_level=logging.WARNING,
                name=name,
                desc=desc,
                total=0,
                initial=0,
                unit="B",
                unit_scale=True,
            )
            for name, desc in (
                ("huggingface_hub.snapshot_download.transfer", "Downloading bytes"),
                ("huggingface_hub.snapshot_download", "Reconstructing (incomplete total...)"),
            )
        ]
        for bar in bars:
            bar.total = downloads
            bar.update(downloads)
        bars[0].set_description_str("Download complete")
        bars[1].set_description("Reconstruction complete")
        cycle: list[Any] = [*bars]
        cycle.append(cycle)
        return str(Path(repo))

    return snapshot_download


def setup_through_the_hub(two_models, monkeypatch, downloads: int) -> tuple[list[str], list[str]]:
    """Setup fetching `tiny2` through models' download of its tokenizer, on `hub`, with
    setup's lines and the bars on one terminal: the screen after a garbage collection, and
    the lines setup said."""
    import gc

    import huggingface_hub

    from clarity_chat import models
    from tests.conftest import fake_fetch

    root, state = two_models
    terminal = Terminal()
    monkeypatch.setattr("sys.stderr", terminal)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub(downloads))

    def fetch(root: Path, model: Any, server: Any) -> dict[str, Any]:
        models._download("test/tokenizer", "a" * 40, ["*.json"])
        fake_fetch(root, model.name)
        return {}

    said: list[str] = []
    says = Says()
    says.say = lambda line: (said.append(line), terminal.write(f"{line}\n"))  # ty: ignore[invalid-assignment]
    made(root, says=says, state=state, models=("tiny2",), fetch=fetch).go()
    gc.collect()  # as at exit: whatever was left open closes now
    return terminal.screen(), said


def test_a_cached_download_leaves_no_progress_lines(two_models, monkeypatch):
    """Every file already in the Hugging Face cache: setup's output has no "Download
    complete" or "Reconstruction complete" line, and ends with its own last line."""
    screen, said = setup_through_the_hub(two_models, monkeypatch, downloads=0)
    assert screen == said


def test_a_download_s_progress_lines_come_before_setup_s_last_line(two_models, monkeypatch):
    """A download that moved bytes keeps its bars' last lines, closed before setup goes on:
    none comes after "Setup is done"."""
    screen, said = setup_through_the_hub(two_models, monkeypatch, downloads=5)
    bars = [line.split(":")[0] for line in screen if line not in said]
    assert bars == ["Download complete", "Reconstruction complete"], screen
    assert [line for line in screen if line in said] == said
    assert screen[-1] == said[-1]


def test_the_sizes_table_covers_setup_s_models_as_models_toml_has_them():
    from clarity_chat.profiles import load_models
    from clarity_chat.setup import SETUP_MODELS
    from tests.conftest import REPO

    shipped = load_models(REPO)
    assert SETUP_MODELS and set(SETUP_MODELS) <= set(shipped)
    for name in SETUP_MODELS:
        download, keep = SIZES[name]
        assert 0 < download <= keep, name  # a model keeps at least what it downloads
    if any(shipped[name].route == "convert" for name in SETUP_MODELS):
        assert SIZES["converter"][0] > 0


# --- The launcher


def done_root(root: Path) -> tuple[Path, Any]:
    """Everything before the launcher already done."""
    source(root)
    binary(root)
    return root, states(root, source={"commit": pin(root), "dirty": False})


def launcher_lines(
    folder: Path, uv: str = "/Users/made-up/.local/bin/uv", run: str = "run --locked --no-dev"
) -> str:
    """The launcher's three lines; `run="run"` gives the lines v0.4.2 to v0.4.5 wrote."""
    import shlex

    # A shebang first, so the file runs under sh whatever the login shell
    return f"#!/bin/sh\ncd {shlex.quote(str(folder))}\nexec {shlex.quote(uv)} {run} clarity ui\n"


def test_the_launcher_is_written_with_three_lines_and_mode_0755(tmp_path, root):
    import shlex

    folder = tmp_path / "Its folder, with a space and a 'quote'"
    folder.mkdir()
    for name in ("defaults.toml", "server.toml", "models.toml"):
        (folder / name).write_bytes((root / name).read_bytes())
    _, state = done_root(folder)
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    says = Says()
    made(folder, says=says, state=state, desktop=desktop, uv="/Users/a b/.local/bin/uv").go()
    launcher = desktop / "Clarity.command"
    assert launcher.is_file(), "no launcher on the Desktop"
    text = launcher.read_text(encoding="utf-8")
    assert text == launcher_lines(folder, "/Users/a b/.local/bin/uv")
    assert text.splitlines()[0] == "#!/bin/sh"
    assert shlex.split(text.splitlines()[1]) == ["cd", str(folder)]
    assert shlex.split(text.splitlines()[2]) == [
        "exec", "/Users/a b/.local/bin/uv", "run", "--locked", "--no-dev", "clarity", "ui"
    ]  # fmt: skip
    # Windows keeps only a read-only flag (chmod there can't mark a file executable), so
    # its 0755 reads back as 0666. Setup runs on macOS; the file's content is checked above.
    assert launcher.stat().st_mode & 0o777 == (0o666 if os.name == "nt" else 0o755)
    assert "Made Clarity.command on your Desktop: double-click it to start Clarity." in says.lines


def test_the_same_launcher_is_left_and_already_done(root):
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    launcher.write_text(launcher_lines(root), encoding="utf-8", newline="")
    launcher.chmod(0o755)
    before = launcher.stat().st_mtime_ns
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.stat().st_mtime_ns == before
    assert "Clarity.command on your Desktop: already done." in says.lines
    assert says.lines[-1].startswith("Setup is done. Next time, double-click Clarity.command")


def test_the_launcher_an_earlier_release_wrote_is_replaced(root):
    """The lines v0.4.2 to v0.4.5 wrote, for this folder and this uv, are
    setup's own, so they're replaced with the new lines (the lock checked, no dev group)."""
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    launcher.write_text(launcher_lines(root, run="run"), encoding="utf-8", newline="")
    launcher.chmod(0o644)
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.read_text(encoding="utf-8") == launcher_lines(root)
    assert launcher.stat().st_mode & 0o777 == (0o666 if os.name == "nt" else 0o755)
    assert "Made Clarity.command on your Desktop: double-click it to start Clarity." in says.lines


@pytest.mark.parametrize("other", ["folder", "uv", "crlf"])
def test_an_earlier_launcher_not_byte_for_byte_is_left_alone(root, other):
    """Only the exact earlier lines are setup's own: for another folder or another uv, or
    saved with CRLF line ends, the file is someone's own, left
    as it is, and the new lines printed."""
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    folder, uv = root, "/Users/made-up/.local/bin/uv"
    if other == "folder":
        folder = root / "elsewhere"
    elif other == "uv":
        uv = "/opt/made-up/bin/uv"
    earlier = launcher_lines(folder, uv, run="run")
    if other == "crlf":
        earlier = earlier.replace("\n", "\r\n")
    launcher.write_text(earlier, encoding="utf-8", newline="")
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.read_text(encoding="utf-8", newline="") == earlier
    said = "\n".join(says.lines)
    assert "Your Desktop already has a Clarity.command that setup didn't write" in said
    assert launcher_lines(root).rstrip("\n") in said


def test_a_link_to_the_earlier_lines_is_left_alone(root, tmp_path):
    """A link isn't setup's own, even to the exact earlier lines: replacing it would write
    through the link to a file elsewhere."""
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    target = tmp_path / "elsewhere.command"
    target.write_text(launcher_lines(root, run="run"), encoding="utf-8", newline="")
    try:
        launcher.symlink_to(target)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.is_symlink()
    assert target.read_text(encoding="utf-8") == launcher_lines(root, run="run")
    assert any(line.startswith("Your Desktop already has a Clarity.command") for line in says.lines)


def test_another_file_of_that_name_is_left_alone_and_the_lines_printed(root):
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    launcher.write_text("echo mine\n", encoding="utf-8")
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.read_text(encoding="utf-8") == "echo mine\n"
    said = "\n".join(says.lines)
    assert (
        "Your Desktop already has a Clarity.command that setup didn't write, so setup leaves "
        "it alone. To start Clarity from a file of your own, put these three lines in it:" in said
    )
    assert launcher_lines(root).rstrip("\n") in said


def test_a_desktop_macos_won_t_let_setup_write_is_said_and_setup_still_ends(root, monkeypatch):
    root, state = done_root(root)
    desktop = desktop_of(root)

    def refused(self, *args, **kwargs):
        raise PermissionError(1, "Operation not permitted", str(self))

    monkeypatch.setattr(Path, "write_text", refused)
    says = Says()
    made(root, says=says, state=state).go()  # no exception: setup ends with 0
    said = "\n".join(says.lines)
    assert (
        "Setup couldn't write Clarity.command to your Desktop (Operation not permitted). To "
        "make the launcher yourself, put these three lines in a file named Clarity.command "
        "there:" in said
    )
    assert launcher_lines(root).rstrip("\n") in said
    assert not (desktop / "Clarity.command").exists()


def test_a_launcher_setup_can_t_read_is_said_and_setup_still_ends(root, monkeypatch):
    """QA-driver check's could: a Clarity.command whose read is refused (Desktop access
    revoked after the first run) is said, with the lines printed, and left alone."""
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    launcher.write_bytes(b"echo mine\n")  # the bytes compared at the end, on Windows too
    real_read_text = Path.read_text

    def refused(self, *args, **kwargs):
        if self.name == "Clarity.command":
            raise PermissionError(1, "Operation not permitted", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refused)
    says = Says()
    try:
        made(root, says=says, state=state).go()
    except OSError as e:
        pytest.fail(f"setup raised {e!r}, so it would end with an error, not 0")
    said = "\n".join(says.lines)
    assert (
        "Setup couldn't read the Clarity.command on your Desktop (Operation not permitted), "
        "so setup leaves it alone. To start Clarity from a file of your own, put these three "
        "lines in it:" in said
    )
    assert launcher_lines(root).rstrip("\n") in said
    assert launcher.read_bytes() == b"echo mine\n"


NO_LAUNCHER_END = "Setup is done. Run the same command again to check the setup."


@pytest.mark.parametrize("case", ["no desktop", "another file", "can't read", "can't write"])
def test_the_end_names_the_launcher_only_when_it_is_setup_s_own(root, monkeypatch, case):
    """Setup's last line names the launcher only when it is setup's own: with no Desktop, another
    file there, or one it can't read or write, it doesn't name one."""
    root, state = done_root(root)
    desktop = desktop_of(root)
    launcher = desktop / "Clarity.command"
    if case == "no desktop":
        desktop.rmdir()
    elif case == "another file":
        launcher.write_text("echo mine\n", encoding="utf-8")
    elif case == "can't read":
        launcher.write_text("echo mine\n", encoding="utf-8")
        real_read_text = Path.read_text

        def unreadable(self, *args, **kwargs):
            if self.name == "Clarity.command":
                raise PermissionError(1, "Operation not permitted", str(self))
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", unreadable)
    else:

        def refused(self, *args, **kwargs):
            raise PermissionError(1, "Operation not permitted", str(self))

        monkeypatch.setattr(Path, "write_text", refused)
    says = Says()
    made(root, says=says, state=state, desktop=desktop).go()
    assert not any("double-click" in line for line in says.lines), says.lines
    assert says.lines[-1] == NO_LAUNCHER_END


# --- what setup needs, its question, which folder is a git checkout, and links it meets


def test_home_desktop_and_uv_are_required():
    """Nothing defaults to the real home folder or Desktop."""
    import inspect

    params = inspect.signature(Setup).parameters
    defaulted = [n for n in ("home", "desktop", "uv") if params[n].default is not params[n].empty]
    assert defaulted == []


def cli_setup(root: Path, monkeypatch, stdin: str) -> int:
    """`clarity setup` through cli.main, on this Mac's stand-in, with `stdin` typed."""
    import io

    from clarity_chat import cli

    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    monkeypatch.setattr(clarity_setup, "SETUP_MODELS", ())
    monkeypatch.setenv("UV", "/Users/made-up/.local/bin/uv")
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    try:
        return cli.main(["--root", str(root), "setup"])
    except EOFError:  # input() at the question met the end of stdin
        return -1


@pytest.mark.parametrize("stdin", ["", "no\n", "n\n"], ids=["eof", "no", "n"])
def test_eof_or_no_at_the_question_stops_with_nothing_downloaded(root, monkeypatch, capsys, stdin):
    """Under `curl | sh` without a terminal, input() meets EOF: that's "no", not a
    traceback. Status 1, so install.sh (set -e) stops before it opens a page with no model."""
    assert cli_setup(root, monkeypatch, stdin) == 1
    out = capsys.readouterr().out
    assert "Setup stopped. Nothing was downloaded." in out
    assert not load_server_config(root).llama_cpp_dir.parent.exists()


def git(folder: Path, *args: str) -> None:
    import subprocess

    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=made-up", "-c", "user.email=m@example.com",
         *args], check=True, capture_output=True, env=env,
    )  # fmt: skip


def test_a_plain_folder_inside_a_git_clone_isn_t_a_checkout(root):
    """git_state in vendor/llama.cpp finds the clone around it (Clarity's own), so a
    plain folder there read as a checkout at the clone's commit. Real git, in tmp_path."""
    from clarity_chat.logs import git_state

    git(root, "init", "-q")
    git(root, "add", "defaults.toml")
    git(root, "commit", "-q", "-m", "made up")
    folder = source(root, checkout=False)
    (folder / "mine.txt").write_text("made up", encoding="utf-8")
    run = FakeRunner()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=git_state).go()
    assert str(refused.value).startswith("vendor/llama.cpp isn't a git checkout")
    assert run.calls == []


def test_a_partial_whose_git_can_t_be_read_inside_a_repository_is_refused(root, repo_around):
    """git_state in a .partial with an empty .git walked up to the repository
    around it (~/Clarity is a clone) and said its commit was the .partial's. Real git."""
    from clarity_chat.logs import git_state

    partial = load_server_config(root).llama_cpp_dir.with_name("llama.cpp.partial")
    (partial / ".git").mkdir(parents=True)
    run = FakeRunner()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=git_state).go()
    assert repo_around[:12] not in str(refused.value)
    assert str(refused.value).startswith(
        "vendor/llama.cpp.partial isn't a fetch setup started (its .git isn't a git "
        "repository of its own), so setup leaves it alone"
    )
    assert run.calls == [] and (partial / ".git").is_dir()


def test_a_source_whose_git_can_t_be_read_inside_a_repository_isn_t_a_checkout(root, repo_around):
    """The same walk-up in vendor/llama.cpp named the enclosing commit. Real git."""
    from clarity_chat.logs import git_state

    source(root)  # an empty .git
    run = FakeRunner()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=git_state).go()
    assert repo_around[:12] not in str(refused.value)
    assert str(refused.value).startswith("vendor/llama.cpp isn't a git checkout")
    assert run.calls == []


def test_git_state_answers_for_a_folder_s_own_repository_only_unless_enclosing(root, repo_around):
    """A plain folder inside a repository has no commit of its own, while client_git's
    enclosing=True still finds the clone around Clarity's package folder. A `git init`
    with nothing fetched yet is a repository of its own, so setup's .partial rule
    still takes it as setup's. Real git."""
    from clarity_chat.logs import NOT_OWN_CHECKOUT, git_state

    plain = root / "plain"
    plain.mkdir()
    state = git_state(plain)
    assert state["commit"] is None and state["error"].startswith(NOT_OWN_CHECKOUT)
    assert git_state(plain, enclosing=True)["commit"] == repo_around
    assert git_state(root) == {"commit": repo_around, "dirty": False}
    partial = load_server_config(root).llama_cpp_dir.with_name("llama.cpp.partial")
    partial.mkdir(parents=True)
    git(partial, "init", "-q")
    state = git_state(partial)
    assert state["commit"] is None and not state["error"].startswith(NOT_OWN_CHECKOUT)
    made(root, state=git_state).check_partial()  # setup's: no refusal


def test_git_state_answers_for_its_folder_reached_in_another_letter_case(tmp_path):
    """On a filesystem that ignores case (a Mac's, by default),
    `--root ~/clarity` reaches the folder Clarity. resolve() keeps the case typed, while git
    names the folder in its own, so comparing the two paths read it as another repository
    and every start was refused. Real git; skipped where the filesystem tells case apart
    (CI's Linux), since there the other case is another folder."""
    from clarity_chat.logs import git_state

    folder = tmp_path / "Clarity"
    folder.mkdir()
    other_case = tmp_path / "clarity"
    if not other_case.exists():
        pytest.skip("this filesystem tells letter case apart")
    (folder / "made-up.txt").touch()
    git(folder, "init", "-q")
    git(folder, "add", "made-up.txt")
    git(folder, "commit", "-q", "-m", "made up")
    own = git_state(folder)["commit"]
    assert own is not None
    assert git_state(other_case)["commit"] == own


def test_client_git_finds_the_clone_around_clarity_s_package(tmp_path, monkeypatch):
    """Clarity's package folder sits inside its clone, so client_git
    reads the clone around it (enclosing=True); without that every record's client.commit
    would be None. Real git, in tmp_path (a source download of Clarity has no clone)."""
    from clarity_chat import logs

    (tmp_path / "made-up.txt").touch()
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "made-up.txt")
    git(tmp_path, "commit", "-q", "-m", "made up")
    head = logs.git_state(tmp_path)["commit"]
    package = tmp_path / "src" / "clarity_chat"
    package.mkdir(parents=True)
    assert head is not None
    assert logs.git_state(package, enclosing=True)["commit"] == head
    calls = []
    monkeypatch.setattr(logs, "git_state", lambda *a, **k: calls.append((a, k)) or {})
    logs.client_git.__wrapped__()
    assert calls == [((Path(logs.__file__).resolve().parent,), {"enclosing": True})]


def test_git_state_reads_the_folder_with_the_env_it_s_given(root, tmp_path, monkeypatch):
    """Setup passes git_state its cleared env, and git runs in
    that env, not this process's. Here GIT_DIR points at another repository: git_state
    with setup's env still returns the folder's own commit, and without it, the other's.
    Real git, in tmp_path."""
    from clarity_chat.logs import git_state

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for folder, name in ((root, "defaults.toml"), (elsewhere, "made-up.txt")):
        (folder / name).touch()
        git(folder, "init", "-q")
        git(folder, "add", name)
        git(folder, "commit", "-q", "-m", "made up")
    own, other = (git_state(folder)["commit"] for folder in (root, elsewhere))
    assert own != other
    (elsewhere / "made-up.txt").write_text("changed", encoding="utf-8")  # the other is dirty
    monkeypatch.setenv("GIT_DIR", str(elsewhere / ".git"))
    assert git_state(root)["commit"] == other  # the inherited env reads the other repository
    assert git_state(root, made(root).git_env())["commit"] == own
    # git status too: this folder is clean, the other isn't
    assert git_state(root, made(root).git_env())["dirty"] is False


def test_nothing_missing_needs_no_free_disk(root):
    """The disk check is for what's still to keep; with nothing missing it isn't made."""
    source(root)
    binary(root)
    state = states(root, source={"commit": pin(root), "dirty": False})
    try:
        made(root, Mac("Darwin", "arm64", 32 * GIB, 1), state=state, says=Says(answers=[])).go()
    except ConfigError as e:
        pytest.fail(f"refused with nothing to keep: {e}")


def test_the_build_lines_are_getting_started_s():
    from tests.conftest import REPO

    doc = (REPO / "docs" / "getting-started.md").read_text(encoding="utf-8")
    for line in clarity_setup.BUILD_LINES:
        assert line.replace("-j N", "-j 8") in doc, line


def test_setup_s_help_says_what_steering_fetches(capsys):
    """`--steering`'s help line says what it does: it fetches weights."""
    from clarity_chat import cli

    with pytest.raises(SystemExit):
        cli.main(["setup", "--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert "also fetch the weights that one click makes Gemma's steering vector on" in shown


def test_setup_refuses_without_uv(root, monkeypatch, capsys):
    """The launcher needs uv's path; without it, setup says so before anything."""
    monkeypatch.delenv("UV", raising=False)
    monkeypatch.setattr(clarity_setup.shutil, "which", lambda name: None)
    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    monkeypatch.setattr(clarity_setup, "SETUP_MODELS", ())
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("n\n"))
    from clarity_chat import cli

    assert cli.main(["--root", str(root), "setup"]) == 1
    assert (
        "clarity: Setup can't find uv, which runs Clarity. Install it from its page, "
        "https://docs.astral.sh/uv/, then run setup again." in capsys.readouterr().err
    )


def test_uv_s_path_keeps_its_link(root, monkeypatch, tmp_path):
    """absolute(), not resolve(): ~/.local/bin/uv is often a link to a versioned file,
    which an update replaces; the launcher keeps the link."""
    from clarity_chat import cli

    target = tmp_path / "uv-0.9.0"
    target.write_text("made up", encoding="utf-8")
    link = tmp_path / "bin" / "uv"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    seen: dict[str, Any] = {}

    class Recorded:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen.update(kwargs)

        def go(self) -> bool:
            return True

    monkeypatch.setenv("UV", str(link))
    monkeypatch.setattr(clarity_setup, "Setup", Recorded)
    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    assert cli.main(["--root", str(root), "setup"]) == 0
    assert seen["uv"] == str(link)


def test_a_link_in_vendor_s_place_is_refused_naming_where_it_points(root, tmp_path):
    """A dangling link would be replaced by the rename; a live one is named with its
    target, the folder the user would look in."""
    vendor = load_server_config(root).llama_cpp_dir
    vendor.parent.mkdir(parents=True)
    nowhere = tmp_path / "nowhere"
    try:
        vendor.symlink_to(nowhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    run = FakeRunner()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run).go()
    assert str(refused.value).startswith(
        f"vendor/llama.cpp is a link to {os.readlink(vendor)}, which doesn't exist, so setup "
        "leaves it alone"
    )
    assert run.calls == [] and vendor.is_symlink()
    nowhere.mkdir()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run).go()
    assert str(refused.value).startswith(
        f"vendor/llama.cpp (a link to {vendor.resolve()}) isn't a git checkout"
    )


# --- setup's guards: launcher link, Desktop, partials, git status and environment, models, errors


def test_a_dangling_link_named_clarity_command_is_left_alone(root, tmp_path):
    """A link counts as a file setup didn't write, even when it points nowhere."""
    root, state = done_root(root)
    launcher = desktop_of(root) / "Clarity.command"
    try:
        launcher.symlink_to(tmp_path / "nowhere")
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    says = Says()
    made(root, says=says, state=state).go()
    assert launcher.is_symlink() and not (tmp_path / "nowhere").exists()
    assert any(line.startswith("Your Desktop already has a Clarity.command") for line in says.lines)


def test_a_missing_desktop_is_said_and_setup_ends(root):
    """Any OSError from the write is said in its own words, not only macOS's."""
    root, state = done_root(root)
    says = Says()
    made(root, says=says, state=state, desktop=root / "no-such-desktop").go()
    said = "\n".join(says.lines)
    assert (
        "Setup couldn't write Clarity.command to your Desktop (No such file or directory)" in said
    )


def test_a_partial_at_another_commit_isn_t_renamed(root):
    """The rename needs the pin, not only a clean tree."""
    state = states(root, partial={"commit": "0" * 40, "dirty": False})
    with pytest.raises(ConfigError, match="didn't check out"):
        made(root, state=state).go()
    assert not load_server_config(root).llama_cpp_dir.exists()


def test_a_source_whose_git_status_failed_is_refused(root):
    """git_state's dirty is None when `git status` failed; that isn't clean."""
    source(root)
    run = FakeRunner()
    state = states(root, source={"commit": pin(root), "dirty": None, "error": "made up"})
    with pytest.raises(ConfigError, match="so setup leaves it alone"):
        made(root, run=run, state=state).go()
    assert run.calls == []


def test_git_s_whole_environment(root):
    """Every value but PATH, not only the names."""
    run = FakeRunner()
    made(root, run=run, home=Path("/Users/made-up")).go()
    for argv, env in run.calls:
        if argv[0] != "git":
            continue
        assert {k: v for k, v in env.items() if k != "PATH"} == {
            "HOME": str(Path("/Users/made-up")), "LANG": "C", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
        }  # fmt: skip


def test_git_state_runs_with_git_s_cleared_environment(root):
    """The rename check reads git_state under the same environment as the fetch."""
    state = states(root, partial={"commit": pin(root), "dirty": False})
    setup = made(root, state=state, home=Path("/Users/made-up"))
    setup.go()
    assert state.envs and all(env == setup.git_env() for env in state.envs)


def test_a_model_whose_weights_are_gone_is_fetched_again(two_models):
    """Its lock entry alone isn't "already done"."""
    from tests.conftest import fake_fetch

    root, state = two_models
    fake_fetch(root, "tiny")
    (root / "models" / "tiny" / "tiny-bf16.gguf").unlink()  # where fake_fetch puts it
    fetch = FakeFetch()
    made(root, state=state, models=("tiny",), fetch=fetch).go()
    assert fetch.names == ["tiny"]


def test_each_model_in_the_sizes_table_covers_its_gguf_in_the_lock():
    """The sizes table against the shipped lock's figures: the convert route keeps its GGUF
    beside what it downloads; the gguf route downloads the GGUF itself."""
    import json

    from tests.conftest import REPO

    lock = json.loads((REPO / "models.lock").read_text(encoding="utf-8"))["models"]
    sized = [name for name in SIZES if name in lock]
    assert {"bge-m3", "gemma-4-e4b", "gpt-oss-20b", "smollm2-135m-instruct"} <= set(sized)
    short = []
    for name in sized:
        gguf, (download, keep) = lock[name]["gguf"]["size"], SIZES[name]
        kept = keep - download if lock[name]["route"] == "convert" else download
        if kept < gguf:
            short.append(f"{name}: {kept:,} bytes for a GGUF of {gguf:,}")
    assert not short


def test_an_os_error_without_its_own_words_is_still_said(root, monkeypatch):
    """An OSError's strerror can be None; the sentence then names the error itself."""
    root, state = done_root(root)

    def refused(self, *args, **kwargs):
        raise OSError("made up")

    monkeypatch.setattr(Path, "write_text", refused)
    says = Says()
    made(root, says=says, state=state).go()
    said = "\n".join(says.lines)
    assert "Setup couldn't write Clarity.command to your Desktop (made up)." in said


# --- the build step


def cmake_argvs(root: Path, cmake: str = CMAKE) -> list[list[str]]:
    """Getting started's two lines, as setup runs them: the venv's cmake by path, the
    folders under this root, -j the CPU count."""
    import shlex

    argvs = []
    for line in clarity_setup.BUILD_LINES:
        words = shlex.split(line.replace("-j N", f"-j {os.cpu_count() or 1}"))
        argvs.append([cmake, *(str(root / w) if w.startswith("vendor/") else w for w in words[1:])])
    return argvs


def test_llama_server_at_the_pin_is_already_done(root):
    root, state = done_root(root)
    run, says = FakeRunner(), Says(answers=[])
    made(root, run=run, says=says, state=state).go()
    assert run.of("cmake") == []
    assert "llama-server: already done." in says.lines


def test_a_missing_llama_server_is_built_with_getting_started_s_lines(root):
    source(root)
    run, says = FakeRunner(), Says()
    made(
        root, run=run, says=says, state=states(root, source={"commit": pin(root), "dirty": False})
    ).go()
    assert run.of("cmake") == cmake_argvs(root)
    log = root / "vendor" / "llama.cpp" / "build" / "clarity-build.log"
    assert log.read_text(encoding="utf-8").startswith("cmake version 4.4.5")
    assert any(line.startswith(f"Building llama-server at {pin(root)[:12]} with cmake 4.4.5")
               for line in says.lines)  # fmt: skip
    assert "llama-server is built." in says.lines
    assert says.lines[-1].startswith("Setup is done.")


def test_a_llama_server_from_another_commit_is_built_again(root):
    root, state = done_root(root)
    setup_built(root)  # setup's own build folder
    run = FakeRunner(llama_commit="0000000")
    built = run.effects["build"]

    def at_the_pin(argv):  # the new build reports the pin
        built(argv)
        run.llama_commit = pin(root)[:7]

    run.effects["build"] = at_the_pin
    says = Says()
    made(root, run=run, says=says, state=state).go()
    assert run.of("cmake") == cmake_argvs(root)
    assert says.asked == [question(*missing_bytes("build"), f"~/{root.name}")]


def test_a_llama_server_that_can_t_run_is_built_again(root):
    """A llama-server the system can't run (OSError: a truncated file, another
    architecture's) isn't built, so setup builds it again instead of stopping with a
    traceback."""
    root, state = done_root(root)
    setup_built(root)
    run, says = FakeRunner(), Says()
    fake = run.__call__
    runs = []

    def runner(argv, env):
        if Path(argv[0]).name.startswith("llama-server") and not runs:
            runs.append(argv)
            raise OSError(8, "Exec format error")
        return fake(argv, env)

    try:
        made(root, run=runner, says=says, state=state).go()
    except OSError as error:
        raise AssertionError(f"setup stopped with a traceback: {error!r}") from error
    assert runs and run.of("cmake") == cmake_argvs(root)
    assert "llama-server is built." in says.lines


def test_a_build_that_doesn_t_report_the_pin_is_refused(root):
    source(root)
    run = FakeRunner(llama_commit="0000000")
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=states(root, source={"commit": pin(root), "dirty": False})).go()
    assert str(refused.value) == (
        f"The llama-server setup built reports commit 0000000, not the pinned {pin(root)[:12]}. "
        "The build's output is in vendor/llama.cpp/build/clarity-build.log."
    )


def test_a_failed_build_is_refused_naming_its_log(root):
    source(root)
    run = FakeRunner([(1, "CMake Error: made up\n")])  # the first scripted step: configure
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=states(root, source={"commit": pin(root), "dirty": False})).go()
    assert str(refused.value) == (
        "Building llama-server failed: CMake Error: made up. Its whole output is in "
        "vendor/llama.cpp/build/clarity-build.log."
    )
    log = root / "vendor" / "llama.cpp" / "build" / "clarity-build.log"
    assert "CMake Error: made up" in log.read_text(encoding="utf-8")


BUILD_CHANGER_NAMES = [
    "CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "OBJC", "OBJCXX", "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET", "CMAKE_PREFIX_PATH", "GGML_METAL", "LLAMA_CURL",
]  # fmt: skip


@pytest.mark.parametrize("name", BUILD_CHANGER_NAMES)
def test_each_name_that_can_change_a_build_is_said_and_dropped(root, monkeypatch, name):
    """Every name BUILD_CHANGERS matches (one of each prefix's) is said and kept out of
    cmake's environment."""
    for other in [k for k in os.environ if clarity_setup.BUILD_CHANGERS.fullmatch(k)]:
        monkeypatch.delenv(other)
    monkeypatch.setenv(name, "made-up")
    source(root)
    run, says = FakeRunner(), Says()
    made(root, run=run, says=says, state=states(root, source={"commit": pin(root), "dirty": False}),
         home=Path("/Users/made-up")).go()  # fmt: skip
    assert all(name not in env for argv, env in run.calls if argv[0] == CMAKE)
    assert (
        f"The build runs without {name} from your environment, so they can't change it."
        in says.lines
    ), says.lines


def test_the_build_runs_with_four_names_and_says_which_it_dropped(root, monkeypatch):
    monkeypatch.setenv("CC", "/made/up/cc")
    monkeypatch.setenv("SDKROOT", "/made/up/sdk")
    monkeypatch.setenv("GGML_METAL", "0")
    source(root)
    run, says = FakeRunner(), Says()
    made(root, run=run, says=says, state=states(root, source={"commit": pin(root), "dirty": False}),
         home=Path("/Users/made-up")).go()  # fmt: skip
    cmake_envs = [env for argv, env in run.calls if argv[0] == CMAKE]
    assert cmake_envs
    for env in cmake_envs:
        assert set(env) <= {"PATH", "HOME", "TMPDIR", "LANG"} and env["HOME"] == str(
            Path("/Users/made-up")
        )
    assert (
        "The build runs without CC, GGML_METAL and SDKROOT from your environment, so they "
        "can't change it." in says.lines
    )


def test_setup_needs_the_cmake_of_its_own_environment(root, monkeypatch, capsys, tmp_path):
    from clarity_chat import cli

    monkeypatch.setattr(clarity_setup, "venv_cmake", lambda: tmp_path / "no-cmake")
    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: MAC)
    monkeypatch.setattr(clarity_setup, "SETUP_MODELS", ())
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("n\n"))
    monkeypatch.setenv("UV", "/Users/made-up/.local/bin/uv")
    assert cli.main(["--root", str(root), "setup"]) == 1
    assert (
        "clarity: Setup needs the cmake in its own environment. Run it as: uv run --group "
        "setup clarity setup" in capsys.readouterr().err
    )


def test_another_platform_is_said_before_uv_or_cmake(root, monkeypatch, capsys, tmp_path):
    """On Linux, without uv or the setup group's cmake,
    setup says it needs a Mac, not how to run it with the setup group."""
    from clarity_chat import cli

    monkeypatch.setattr(clarity_setup, "venv_cmake", lambda: tmp_path / "no-cmake")
    monkeypatch.setattr(clarity_setup, "this_mac", lambda r: Mac("Linux", "x86_64", 32 * GIB, 0))
    monkeypatch.delenv("UV", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))  # no uv on it
    assert cli.main(["--root", str(root), "setup"]) == 1
    assert capsys.readouterr().err.startswith(
        "clarity: Setup needs a Mac with Apple silicon; this computer is Linux on x86_64."
    )


# --- Setup builds into, and deletes, only what it made


def setup_built(root: Path) -> None:
    """Mark the build folder as setup's: it holds clarity-build.log, written before cmake."""
    build = load_server_config(root).llama_cpp_dir / "build"
    build.mkdir(parents=True, exist_ok=True)
    (build / "clarity-build.log").write_text("cmake version 4.4.5\n", encoding="utf-8")


def test_the_cmake_argvs_name_server_toml_s_folder(root):
    """llama_cpp_dir's folder, not vendor/llama.cpp, whatever server.toml names."""
    toml = root / "server.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(text.replace('"vendor/llama.cpp"', '"third_party/llama.cpp"'), encoding="utf-8")
    folder = root / "third_party" / "llama.cpp"
    n = str(os.cpu_count() or 1)
    assert made(root).cmake_argvs() == [
        [CMAKE, "-S", str(folder), "-B", str(folder / "build"), "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_CURL=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"],
        [CMAKE, "--build", str(folder / "build"), "--config", "Release", "-j", n, "--target",
         "llama-server"],
    ]  # fmt: skip


def refused_build(root: Path, thing: str) -> str:
    n = os.cpu_count() or 1
    return (
        f"llama-server needs building at {pin(root)[:12]}, but {thing}, so setup leaves it "
        "alone: it may be your own work. Setup builds only into a build folder it made, never "
        f"through a link. To build llama-server yourself, run Getting started's two lines in "
        f"~/{root.name}, then run setup again:\n"
        "cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release "
        "-DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF\n"
        f"cmake --build vendor/llama.cpp/build --config Release -j {n} --target llama-server"
    )


@pytest.mark.parametrize("kind", ["their-build", "build-link", "source-link"])
def test_a_build_folder_setup_didn_t_make_is_refused_and_no_cmake_runs(root, tmp_path, kind):
    """A checkout at the pin whose llama-server is stale is built again only in a build
    folder setup made (it holds clarity-build.log), and never through a link. Anything else
    is refused before the question, with Getting started's two lines, and left as it was."""
    vendor = load_server_config(root).llama_cpp_dir
    elsewhere = tmp_path / "elsewhere"
    if kind == "their-build":
        source(root)
        thing = "vendor/llama.cpp/build holds a build setup didn't make"
        mine = vendor / "build"
    elif kind == "build-link":
        source(root)
        mine = elsewhere
        elsewhere.mkdir()
        try:
            (vendor / "build").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks need privileges on Windows")
        thing = f"vendor/llama.cpp/build is a link to {os.readlink(vendor / 'build')}"
    else:
        vendor.parent.mkdir(parents=True)
        mine = elsewhere
        (elsewhere / ".git").mkdir(parents=True)
        try:
            vendor.symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks need privileges on Windows")
        thing = f"vendor/llama.cpp is a link to {os.readlink(vendor)}"
    binary(root)  # through the link, if there is one: llama-server from another commit
    if kind == "their-build":
        (vendor / "build" / "CMakeCache.txt").write_text("made up", encoding="utf-8")
    else:
        setup_built(root)  # even a build folder setup made isn't built through a link
    before = sorted(str(p.relative_to(mine)) for p in mine.rglob("*"))
    run, says = FakeRunner(llama_commit="0000000"), Says()
    state = states(root, source={"commit": pin(root), "dirty": False})
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=state).go()
    assert str(refused.value) == refused_build(root, thing)
    assert [argv for argv, _ in run.calls if argv[0] == CMAKE] == [] and says.asked == []
    assert sorted(str(p.relative_to(mine)) for p in mine.rglob("*")) == before


def partial_of(root: Path) -> Path:
    return load_server_config(root).llama_cpp_dir.parent / "llama.cpp.partial"


def test_a_partial_that_is_a_link_is_refused_untouched(root, tmp_path):
    """A .partial setup would delete is one it made: a folder, not a link."""
    partial, mine = partial_of(root), tmp_path / "mine"
    mine.mkdir()
    (mine / ".git").mkdir()
    partial.parent.mkdir(parents=True)
    try:
        partial.symlink_to(mine, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says).go()
    assert str(refused.value) == (
        f"vendor/llama.cpp.partial is a link to {os.readlink(partial)}, so setup leaves it "
        "alone: it may be your own work. Move it out of vendor/, then run setup again."
    )
    assert run.calls == [] and says.asked == [] and partial.is_symlink()
    assert sorted(p.name for p in mine.iterdir()) == [".git"]


def test_a_partial_without_git_is_refused_untouched(root):
    """One with no .git isn't a fetch setup started (git init makes .git first)."""
    partial = partial_of(root)
    partial.mkdir(parents=True)
    (partial / "mine.txt").write_text("made up", encoding="utf-8")
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says).go()
    assert str(refused.value) == (
        "vendor/llama.cpp.partial isn't a fetch setup started (it has no .git), so setup "
        "leaves it alone: it may be your own work. Move it out of vendor/, then run setup again."
    )
    assert run.calls == [] and says.asked == []
    assert sorted(p.name for p in partial.iterdir()) == ["mine.txt"]


# --- a checkout through a link above it, a leftover .partial, sentences naming the folder


def vendor_through_a_link(root: Path, elsewhere: Path) -> Path:
    """vendor/ itself a link to `elsewhere`: the last component, llama.cpp, isn't one."""
    vendor = load_server_config(root).llama_cpp_dir.parent
    elsewhere.mkdir(parents=True, exist_ok=True)
    try:
        vendor.symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    return vendor


def test_a_checkout_through_a_link_above_it_isn_t_built_into(root, tmp_path):
    """vendor/ a link to a folder holding a checkout at the pin, with no build/: setup
    builds only in a folder it reaches without a link, so it refuses and runs no cmake."""
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "llama.cpp" / ".git").mkdir(parents=True)
    vendor = vendor_through_a_link(root, elsewhere)
    run, says = FakeRunner(), Says()
    state = states(root, source={"commit": pin(root), "dirty": False})
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=state).go()
    assert str(refused.value) == refused_build(root, f"vendor is a link to {os.readlink(vendor)}")
    assert [argv for argv, _ in run.calls if argv[0] == CMAKE] == [] and says.asked == []
    assert sorted(p.name for p in (elsewhere / "llama.cpp").iterdir()) == [".git"]


def test_a_built_checkout_through_a_link_above_it_is_used_as_it_is(root, tmp_path):
    """One at the pin with llama-server built at the pin is used, without building."""
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "llama.cpp" / ".git").mkdir(parents=True)
    vendor_through_a_link(root, elsewhere)
    binary(root)
    run, says = FakeRunner(), Says(answers=[])
    state = states(root, source={"commit": pin(root), "dirty": False})
    made(root, run=run, says=says, state=state).go()
    assert [argv for argv, _ in run.calls if argv[0] == CMAKE] == []
    assert "llama-server: already done." in says.lines


def test_the_source_isn_t_fetched_through_a_link_above_it(root, tmp_path):
    """With vendor/ a link, the fetch would write outside the project: refused before
    the question, nothing run and nothing written there."""
    elsewhere = tmp_path / "elsewhere"
    vendor = vendor_through_a_link(root, elsewhere)
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says).go()
    assert str(refused.value) == (
        f"llama.cpp's source needs fetching into vendor/llama.cpp, but vendor is a link to "
        f"{os.readlink(vendor)}, so setup leaves it alone: it fetches and builds only in a "
        "folder it reaches without a link. Replace the link with a folder, then run setup "
        "again."
    )
    assert run.calls == [] and says.asked == [] and list(elsewhere.iterdir()) == []


def test_a_partial_at_another_commit_is_refused_untouched(root):
    """Setup's .partial is one where `git rev-parse HEAD` fails (nothing fetched yet)
    or reports the pin; a checkout at another commit is someone's work, not deleted."""
    partial = partial_of(root)
    (partial / ".git").mkdir(parents=True)
    (partial / "mine.txt").write_text("made up", encoding="utf-8")
    other = "0123456789ab" + "0" * 28
    run, says = FakeRunner(), Says()
    state = states(root, partial={"commit": other, "dirty": False})
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=state).go()
    assert str(refused.value) == (
        "vendor/llama.cpp.partial isn't a fetch setup started (it's a checkout at commit "
        f"0123456789ab, not the pinned {pin(root)[:12]}), so setup leaves it alone: it may be "
        "your own work. Move it out of vendor/, then run setup again."
    )
    assert run.calls == [] and says.asked == []
    assert sorted(p.name for p in partial.iterdir()) == [".git", "mine.txt"]


@pytest.mark.parametrize(
    "head",
    [{"commit": None, "dirty": None, "error": "made up"}, "pin"],
    ids=["nothing-fetched", "at-the-pin"],
)
def test_a_partial_with_nothing_fetched_or_at_the_pin_is_fetched_again(root, head):
    """Guards, green now: what an interrupted fetch leaves is deleted and fetched over."""
    (partial_of(root) / ".git").mkdir(parents=True)
    head = {"commit": pin(root), "dirty": False} if head == "pin" else head
    run, says = FakeRunner(), Says()

    def state(folder: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
        fetched = any("checkout" in argv for argv, _ in run.calls)
        return {"commit": pin(root), "dirty": False} if fetched else head

    made(root, run=run, says=says, state=state).go()
    assert "Deleting vendor/llama.cpp.partial, left by a setup that didn't finish." in says.lines
    assert run.of("git") == git_argvs(root)


def third_party(root: Path) -> Path:
    """server.toml's llama_cpp_dir as third_party/llama.cpp."""
    toml = root / "server.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(text.replace('"vendor/llama.cpp"', '"third_party/llama.cpp"'), encoding="utf-8")
    return root / "third_party" / "llama.cpp"


def test_the_source_s_sentences_name_server_toml_s_folder(root, tmp_path):
    """llama_cpp_dir's folder in every sentence, not vendor/llama.cpp."""
    folder = third_party(root)
    (folder / ".git").mkdir(parents=True)
    state = states(root, source={"commit": "0" * 40, "dirty": False})
    with pytest.raises(ConfigError) as refused:
        made(root, state=state).go()
    assert str(refused.value) == (
        f"third_party/llama.cpp is at commit {'0' * 12}, not the pinned {pin(root)[:12]}, so "
        "setup leaves it alone: it may be your own work. Move it out of third_party/, then "
        "run setup again."
    )
    shutil.rmtree(folder)
    try:
        folder.symlink_to(tmp_path / "nowhere", target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    with pytest.raises(ConfigError) as refused:
        made(root).go()
    assert str(refused.value) == (
        f"third_party/llama.cpp is a link to {os.readlink(folder)}, which doesn't exist, so "
        "setup leaves it alone: it may be your own work. Move it out of third_party/, then "
        "run setup again."
    )
    (tmp_path / "nowhere").mkdir()
    with pytest.raises(ConfigError) as refused:
        made(root).go()
    assert str(refused.value).startswith(
        f"third_party/llama.cpp (a link to {folder.resolve()}) isn't a git checkout"
    )


def test_the_fetch_s_sentences_name_server_toml_s_folder(root):
    """The .partial deleted and the folder fetched into, as server.toml names them."""
    folder = third_party(root)
    (folder.parent / "llama.cpp.partial" / ".git").mkdir(parents=True)
    says = Says()
    made(root, says=says).go()
    assert "Deleting third_party/llama.cpp.partial, left by a setup that didn't finish." in (
        says.lines
    )
    assert "llama.cpp's source is in third_party/llama.cpp." in says.lines
    assert folder.is_dir()


# --- an empty build folder or .partial is setup's own


def test_an_empty_build_folder_is_setup_s_and_built_into(root):
    """Setup makes build/ before it writes clarity-build.log; a setup stopped between
    the two leaves it empty, which holds nothing of anyone's, so it's built into."""
    (source(root) / "build").mkdir()
    run, says = FakeRunner(), Says()
    state = states(root, source={"commit": pin(root), "dirty": False})
    made(root, run=run, says=says, state=state).go()
    assert run.of("cmake") == cmake_argvs(root)
    assert "llama-server is built." in says.lines


def test_an_empty_partial_is_setup_s_and_fetched_over(root):
    """Setup makes .partial before `git init`; a setup stopped between the two leaves it
    empty, so it's deleted and fetched over, as the .partial rule has it."""
    partial_of(root).mkdir(parents=True)
    run, says = FakeRunner(), Says()
    made(root, run=run, says=says).go()
    assert "Deleting vendor/llama.cpp.partial, left by a setup that didn't finish." in says.lines
    assert run.of("git") == git_argvs(root)


# --- server.toml rewritten after its check


def test_server_toml_rewritten_after_its_check_is_held_to_the_required_folder(root, monkeypatch):
    """setup reads server.toml twice: load_server_config, which checks
    CLARITY_REQUIRE_LLAMA_CPP_DIR, then the file as written, which names the folder it
    builds and runs from. A file rewritten between the two reads chose that folder. The fake
    load_server_config gives the first read; the file on disk is the second."""
    checked = load_server_config(root)
    run = FakeRunner()  # before the variable: it reads the checkout's own server.toml
    state = states(root, partial={"commit": checked.llama_cpp_commit, "dirty": False})
    monkeypatch.setenv("CLARITY_REQUIRE_LLAMA_CPP_DIR", str(checked.llama_cpp_dir))
    made(root, run=run, state=state)  # the folder the variable allows passes
    monkeypatch.setattr(clarity_setup, "load_server_config", lambda root: checked)
    server = root / "server.toml"
    text = server.read_text(encoding="utf-8")
    rewritten = text.replace('llama_cpp_dir = "vendor/llama.cpp"', 'llama_cpp_dir = "made-up"')
    assert rewritten != text
    server.write_text(rewritten, encoding="utf-8")
    try:
        made(root, run=run, state=state)
        got = None
    except ConfigError as e:
        got = e
    assert got is not None and "CLARITY_REQUIRE_LLAMA_CPP_DIR" in str(got), got


# --- moving llama.cpp to a new pin


def git_out(folder: Path, *args: str) -> str:
    import subprocess

    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=made-up", "-c", "user.email=m@example.com",
         *args], check=True, capture_output=True, env=env, text=True,
    ).stdout.strip()  # fmt: skip


def refusal(step: Any) -> str | None:
    """What a setup step refused, or None when it ran to its end."""
    try:
        step()
    except ConfigError as e:
        return str(e)
    return None


def setup_s_checkout(root: Path) -> tuple[Path, str]:
    """A made-up llama.cpp upstream with two commits, ignoring what llama.cpp's .gitignore
    does; vendor/llama.cpp fetched at the first as setup's fetch does it, and server.toml
    pinned at the second. Returns the checkout and the first commit."""
    upstream = root.parent / f"{root.name}-upstream"
    (upstream / "conversion").mkdir(parents=True)
    ignored = "/build*\n__pycache__/\n*.gguf\n.DS_Store\n"
    (upstream / ".gitignore").write_text(ignored, encoding="utf-8")
    (upstream / "conversion" / "convert.py").write_text("made up\n", encoding="utf-8")
    (upstream / "README.md").write_text("made up\n", encoding="utf-8")
    git_out(upstream, "init", "-q")
    git_out(upstream, "add", ".")
    git_out(upstream, "commit", "-q", "-m", "one")
    first = git_out(upstream, "rev-parse", "HEAD")
    (upstream / "README.md").write_text("made up, again\n", encoding="utf-8")
    git_out(upstream, "commit", "-q", "-a", "-m", "two")
    second = git_out(upstream, "rev-parse", "HEAD")
    git_out(upstream, "config", "uploadpack.allowAnySHA1InWant", "true")
    folder = source(root, checkout=False)
    git_out(folder, "init", "-q")
    git_out(folder, "fetch", "--depth", "1", "-q", upstream.as_uri(), first)
    git_out(folder, "checkout", "--detach", "-q", first)
    toml = root / "server.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(text.replace(pin(root), second), encoding="utf-8")
    return folder, first


def used(folder: Path, *where: str) -> None:
    """What a build and a conversion leave: build/ and __pycache__/ folders."""
    (folder / "build" / "bin").mkdir(parents=True)
    (folder / "build" / "clarity-build.log").write_text("made up", encoding="utf-8")
    for place in where:
        (folder / place / "__pycache__").mkdir(parents=True)
        (folder / place / "__pycache__" / "convert.cpython-312.pyc").write_bytes(b"made up")


@pytest.mark.parametrize(
    "where",
    [None, (), (".",), ("conversion",), (".", "conversion")],
    ids=["fresh", "built", "pycache-at-the-top", "pycache-below", "pycache-both"],
)
def test_a_checkout_setup_made_at_another_commit_is_to_move(root, where):
    """Real git: the shape setup's fetch and use leave, fresh or with build/ and
    __pycache__/ folders at any depth, is moved, not refused."""
    from clarity_chat.logs import git_state

    folder, first = setup_s_checkout(root)
    if where is not None:
        used(folder, *where)
    says = Says(answers=["n"])
    assert refusal(made(root, says=says, state=git_state).go) is None
    assert f"\nllama.cpp moves from {first[:12]} to {pin(root)[:12]}: " in says.asked[0]


@pytest.mark.parametrize("where", [".", "conversion", "conversion/__pycache__", "build"])
def test_finder_s_files_leave_a_checkout_setup_made_to_move(root, where):
    """Real git: Finder's .DS_Store files, which llama.cpp's .gitignore ignores, at any
    depth: the checkout is still setup's, and moved."""
    from clarity_chat.logs import git_state

    folder, first = setup_s_checkout(root)
    used(folder, ".", "conversion")
    (folder / where / ".DS_Store").write_bytes(b"made up")
    says = Says(answers=["n"])
    assert refusal(made(root, says=says, state=git_state).go) is None
    assert f"\nllama.cpp moves from {first[:12]} to {pin(root)[:12]}: " in says.asked[0]


def test_a_shallow_list_that_isn_t_a_file_is_read_as_unlike_setup_s(root):
    """A pipe at .git/shallow would hold a read until something writes to it: the shape
    test answers at once, without reading it."""
    import threading

    folder, first = setup_s_checkout(root)
    shallow = folder / ".git" / "shallow"
    shallow.unlink()
    assert hasattr(os, "mkfifo")  # setup runs on macOS only
    os.mkfifo(shallow)
    answers: list[bool] = []
    env = dict(os.environ)
    thread = threading.Thread(
        target=lambda: answers.append(clarity_setup.setup_shape(folder, first, env)), daemon=True
    )
    thread.start()
    thread.join(timeout=10)
    waited = thread.is_alive()
    if waited:  # the read waits for a writer: give it one, so the thread ends
        with shallow.open("w", encoding="utf-8") as f:
            f.write(f"{first}\n")
        thread.join(timeout=10)
    assert not waited
    assert answers == [False]


def unlike(folder: Path, how: str, root: Path) -> None:
    """One way a checkout differs from setup's."""
    if how == "branch":
        git_out(folder, "branch", "mine")
    elif how == "tag":
        git_out(folder, "tag", "mine")
    elif how == "remote":
        git_out(folder, "remote", "add", "origin", "https://example.com/made-up.git")
    elif how == "stash":
        (folder / "README.md").write_text("mine\n", encoding="utf-8")
        git_out(folder, "stash", "-q")
    elif how == "second-commit":
        (folder / "README.md").write_text("mine\n", encoding="utf-8")
        git_out(folder, "commit", "-q", "-a", "-m", "mine")
    elif how == "changed-file":
        (folder / "README.md").write_text("mine\n", encoding="utf-8")
    elif how == "hidden-change":
        (folder / "README.md").write_text("mine\n", encoding="utf-8")
        git_out(folder, "update-index", "--assume-unchanged", "README.md")
    elif how == "untracked-file":
        (folder / "mine.txt").write_text("mine\n", encoding="utf-8")
    elif how == "untracked-hidden":
        (folder / "mine.txt").write_text("mine\n", encoding="utf-8")
        git_out(folder, "config", "status.showUntrackedFiles", "no")
    elif how == "ignored-gguf":
        (folder / "mine.gguf").write_bytes(b"made up")
    elif how == "gguf-in-pycache":
        (folder / "conversion" / "__pycache__" / "mine.gguf").write_bytes(b"made up")
    elif how == "another-build-folder":
        (folder / "build-mine").mkdir()
        (folder / "build-mine" / "mine.txt").write_text("mine\n", encoding="utf-8")
    elif how == "gguf-in-build":
        (folder / "build" / "bin" / "mine.gguf").write_bytes(b"made up")
    elif how == "ds-store-link":
        (root / "elsewhere.txt").write_text("mine\n", encoding="utf-8")
        (folder / "conversion" / ".DS_Store").symlink_to(root / "elsewhere.txt")
    elif how == "ds-store-folder":
        (folder / ".DS_Store").mkdir()
        (folder / ".DS_Store" / "mine.txt").write_text("mine\n", encoding="utf-8")
    elif how == "build-link":
        shutil.rmtree(folder / "build")
        (root / "elsewhere").mkdir()
        (folder / "build").symlink_to(root / "elsewhere", target_is_directory=True)
    elif how == "not-shallow":  # a clone with its history, as `git clone` without --depth
        (folder / ".git" / "shallow").unlink()
    elif how == "git-file":
        shutil.move(folder / ".git", root / "the-git")
        (folder / ".git").write_text(f"gitdir: {root / 'the-git'}\n", encoding="utf-8")
    else:
        raise AssertionError(how)


@pytest.mark.parametrize(
    "how",
    [
        "branch", "tag", "remote", "stash", "second-commit", "changed-file", "hidden-change",
        "untracked-file", "untracked-hidden", "ignored-gguf", "gguf-in-pycache",
        "gguf-in-build", "ds-store-link", "ds-store-folder", "another-build-folder",
        "build-link", "git-file", "not-shallow",
    ],
)  # fmt: skip
def test_a_checkout_unlike_setup_s_gets_today_s_refusal(root, how):
    """Real git: each way a checkout differs from what setup's fetch and use leave, one at
    a time, is refused as any checkout at another commit is, and left as it was."""
    from clarity_chat.logs import git_state

    folder, first = setup_s_checkout(root)
    used(folder, ".", "conversion")
    unlike(folder, how, root)
    head = git_out(folder, "rev-parse", "HEAD")  # a second commit moves it
    before = sorted(p.relative_to(folder) for p in folder.rglob("*"))
    with pytest.raises(ConfigError) as refused:
        made(root, state=git_state).check_source()
    assert str(refused.value) == (
        f"vendor/llama.cpp is at commit {head[:12]}, not the pinned {pin(root)[:12]}, so "
        "setup leaves it alone: it may be your own work. Move it out of vendor/, then run "
        "setup again."
    )
    assert sorted(p.relative_to(folder) for p in folder.rglob("*")) == before


def test_a_checkout_setup_made_through_a_link_gets_today_s_refusal(root):
    """The folder setup would delete is reached through a link: refused, untouched."""
    from clarity_chat.logs import git_state

    folder, first = setup_s_checkout(root)
    elsewhere = root.parent / f"{root.name}-elsewhere"
    shutil.move(folder, elsewhere)
    folder.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ConfigError) as refused:
        made(root, state=git_state).check_source()
    assert str(refused.value) == (
        f"vendor/llama.cpp (a link to {elsewhere.resolve()}) is at commit {first[:12]}, not "
        f"the pinned {pin(root)[:12]}, so setup leaves it alone: it may be your own work. Move "
        "it out of vendor/, then run setup again."
    )
    assert (elsewhere / ".git").is_dir()


def test_a_checkout_setup_made_outside_clarity_s_folder_gets_today_s_refusal(root):
    """server.toml's folder outside Clarity's: setup deletes nothing there."""
    from clarity_chat.logs import git_state

    folder, first = setup_s_checkout(root)
    outside = root.parent / f"{root.name}-outside"
    outside.mkdir()
    shutil.move(folder, outside / "llama.cpp")
    toml = root / "server.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(
        text.replace('"vendor/llama.cpp"', f'"../{outside.name}/llama.cpp"'), encoding="utf-8"
    )
    with pytest.raises(ConfigError) as refused:
        made(root, state=git_state).check_source()
    assert f"is at commit {first[:12]}, not the pinned {pin(root)[:12]}" in str(refused.value)
    assert (outside / "llama.cpp" / ".git").is_dir()


OLD = "0123456789ab" + "0" * 28  # the commit the checkout setup made is at


def moving(root: Path) -> Path:
    """vendor/llama.cpp, a checkout setup made at OLD, built there, with a 0.42 GB file (a
    sparse one: its size, not its blocks) and a mark to see it go."""
    folder = source(root)
    (folder / "build").mkdir()
    (folder / "build" / "clarity-build.log").write_text("made up", encoding="utf-8")
    with (folder / "build" / "big").open("wb") as f:
        f.truncate(420_000_000)
    (folder / "mark").write_text("the old checkout", encoding="utf-8")
    return folder


def shaped(monkeypatch, answer=lambda folder, commit, env: True) -> None:
    """setup's read of a checkout's shape, made up: one setup made, or `answer`'s word."""
    monkeypatch.setattr(clarity_setup, "setup_shape", answer)


def move_states(root: Path, **partial: Any):
    return states(
        root,
        source={"commit": OLD, "dirty": False},
        partial=partial or {"commit": pin(root), "dirty": False},
    )


def test_the_move_is_in_the_question_with_what_it_deletes(root, monkeypatch):
    shaped(monkeypatch)
    moving(root)
    says = Says(answers=["n"])
    assert refusal(made(root, says=says, state=move_states(root)).go) is None
    move = (
        f"llama.cpp moves from 0123456789ab to {pin(root)[:12]}: setup fetches its source "
        "again, builds llama-server again, and deletes the old source and build (0.4 GB)."
    )
    folder = f"~/{root.name}"
    assert says.asked == [question(*missing_bytes("source", "build"), folder, move=move)]


def test_the_old_checkout_is_deleted_after_the_new_one_is_fetched_and_checked(root, monkeypatch):
    folder = moving(root)
    run, says = FakeRunner(), Says()
    shapes: list[tuple[Path, str]] = []

    def shape(at: Path, commit: str, env: dict[str, str]) -> bool:
        shapes.append((at, commit))
        return True

    shaped(monkeypatch, shape)
    assert refusal(made(root, run=run, says=says, state=move_states(root)).go) is None
    assert run.of("git") == git_argvs(root)
    assert shapes == [(folder, OLD), (folder, OLD)]  # checked, then again before the delete
    fetching = f"Fetching llama.cpp's source at {pin(root)[:12]} …"
    deleting = "Deleting vendor/llama.cpp at 0123456789ab, which setup made."
    there = "llama.cpp's source is in vendor/llama.cpp."
    assert [line for line in says.lines if line in (fetching, deleting, there)] == [
        fetching, deleting, there,
    ]  # fmt: skip
    assert not (folder / "mark").exists() and not (folder / "build" / "big").exists()
    assert not partial_of(root).exists()
    assert run.of("cmake") == cmake_argvs(root)


def test_a_failed_fetch_leaves_the_old_checkout(root, monkeypatch):
    shaped(monkeypatch)
    folder = moving(root)
    run = FakeRunner([(0, ""), (128, "fatal: unable to access 'made up'")])
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, state=move_states(root)).go()
    assert str(refused.value).startswith("Fetching llama.cpp's source failed:")
    assert (folder / "mark").is_file() and (folder / "build" / "big").is_file()


def test_a_fetch_that_doesn_t_check_out_cleanly_leaves_the_old_checkout(root, monkeypatch):
    shaped(monkeypatch)
    folder = moving(root)
    state = move_states(root, commit=pin(root), dirty=True)
    with pytest.raises(ConfigError) as refused:
        made(root, state=state).go()
    assert "didn't check out" in str(refused.value)
    assert (folder / "mark").is_file()


def test_a_checkout_changed_while_setup_fetched_is_left(root, monkeypatch):
    """The shape is read again before the delete: a checkout that has lost it since the
    question is refused, and both folders stay."""
    folder = moving(root)
    answers = iter([True, False])
    shaped(monkeypatch, lambda *a: next(answers))
    says = Says()
    with pytest.raises(ConfigError) as refused:
        made(root, says=says, state=move_states(root)).go()
    assert str(refused.value) == (
        "vendor/llama.cpp changed while setup fetched llama.cpp's new source, so setup leaves "
        "it alone: it may be your own work. Move it out of vendor/, then run setup again."
    )
    assert (folder / "mark").is_file() and (partial_of(root) / ".git").is_dir()
    assert not any(line.startswith("Deleting vendor/llama.cpp at") for line in says.lines)


def test_a_run_stopped_after_the_delete_goes_on(root, monkeypatch):
    """Stopped between the delete and the rename: the next run finds no checkout and the
    fetch at the pin in .partial, and starts the fetch over."""
    shaped(monkeypatch)
    folder = moving(root)
    rmtree = shutil.rmtree

    def stopped(path):
        rmtree(path)
        if Path(path) == folder:
            raise KeyboardInterrupt

    monkeypatch.setattr(shutil, "rmtree", stopped)
    try:
        stopped_by = refusal(made(root, state=move_states(root)).go)
    except KeyboardInterrupt:
        stopped_by = "the stop"
    assert stopped_by == "the stop"
    monkeypatch.setattr(shutil, "rmtree", rmtree)
    assert not folder.exists() and (partial_of(root) / ".git").is_dir()
    run, says = FakeRunner(), Says()
    assert refusal(made(root, run=run, says=says, state=move_states(root)).go) is None
    assert "Deleting vendor/llama.cpp.partial, left by a setup that didn't finish." in says.lines
    assert run.of("git") == git_argvs(root)
    assert folder.is_dir() and not (folder / "mark").exists()


def test_a_build_folder_setup_didn_t_make_is_refused_before_the_move_s_question(root, monkeypatch):
    shaped(monkeypatch)
    folder = moving(root)
    (folder / "build" / "clarity-build.log").unlink()
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=move_states(root)).go()
    assert "vendor/llama.cpp/build holds a build setup didn't make" in str(refused.value)
    assert run.calls == [] and says.asked == [] and (folder / "mark").is_file()


def test_a_partial_setup_didn_t_make_is_refused_before_the_move(root, monkeypatch):
    shaped(monkeypatch)
    moving(root)
    (partial_of(root) / "mine.txt").parent.mkdir(parents=True)
    (partial_of(root) / "mine.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        made(root, state=move_states(root)).go()
    assert "vendor/llama.cpp.partial isn't a fetch setup started" in str(refused.value)


# --- setup deletes only inside Clarity's folder, never through a link


def test_a_stale_partial_outside_clarity_s_folder_is_left(root):
    """server.toml can name a folder outside Clarity's; a .partial beside it is left, before
    the question, though it looks like one setup started."""
    outside = root.parent / f"{root.name}-outside"
    (outside / "llama.cpp.partial" / ".git").mkdir(parents=True)
    toml = root / "server.toml"
    text = toml.read_text(encoding="utf-8")
    toml.write_text(
        text.replace('"vendor/llama.cpp"', f'"../{outside.name}/llama.cpp"'), encoding="utf-8"
    )
    run, says = FakeRunner(), Says()
    assert refusal(made(root, run=run, says=says, state=states(root)).go) == (
        f"../{outside.name}/llama.cpp.partial is outside Clarity's folder, so setup leaves it "
        f"alone: it may be your own work. Move it out of ../{outside.name}/, then run setup "
        "again."
    )
    assert run.calls == [] and says.asked == []
    assert (outside / "llama.cpp.partial" / ".git").is_dir()


def test_a_partial_that_became_a_link_after_the_check_is_left(root):
    """The delete itself checks its folder: a .partial made a link since setup's question
    is left, with a refusal, not an error."""
    elsewhere = root.parent / f"{root.name}-elsewhere"
    (elsewhere / ".git").mkdir(parents=True)
    (elsewhere / "mine.txt").write_text("mine", encoding="utf-8")
    partial = partial_of(root)
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.symlink_to(elsewhere, target_is_directory=True)
    try:
        made(root).fetch_source()
        caught: Exception | None = None
    except Exception as e:  # today's rmtree raises OSError on a link
        caught = e
    assert str(caught) == (
        f"vendor/llama.cpp.partial is a link to {elsewhere}, so setup leaves it alone: it may "
        "be your own work. Move it out of vendor/, then run setup again."
    )
    assert (elsewhere / "mine.txt").is_file()


def test_a_checkout_with_setup_s_shape_reached_through_a_linked_folder_isn_t_moved(
    root, monkeypatch
):
    """vendor/ itself a link out of Clarity's folder: the checkout through it, with setup's
    shape, gets the same refusal as any checkout at another commit and keeps its files."""
    shaped(monkeypatch)
    elsewhere = root.parent / f"{root.name}-elsewhere"
    vendor = root / "vendor"
    (elsewhere / "llama.cpp" / ".git").mkdir(parents=True)
    (elsewhere / "llama.cpp" / "mark").write_text("mine", encoding="utf-8")
    if vendor.exists():
        shutil.rmtree(vendor)
    vendor.symlink_to(elsewhere, target_is_directory=True)
    run, says = FakeRunner(), Says()
    with pytest.raises(ConfigError) as refused:
        made(root, run=run, says=says, state=move_states(root)).go()
    assert str(refused.value).startswith(f"vendor/llama.cpp is at commit {OLD[:12]}, not the")
    assert run.calls == [] and says.asked == [] and (elsewhere / "llama.cpp" / "mark").is_file()


# --- a shipped model you have that this release changed


TINY3 = """
[tiny3]
route = "safetensors"
repo = "test/tiny3"
revision = "0123456789abcdef0123456789abcdef01234567"
tokenizer_repo = "test/tiny3"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
"""
OLD_REVISION = "a" * 40


def lock_path(root: Path, local: bool) -> Path:
    from clarity_chat.profiles import LOCAL_LOCK

    return root / LOCAL_LOCK if local else root / "models.lock"


def change_lock(root: Path, name: str, local: bool, **changes: Any) -> None:
    """Put `changes` over `name`'s entry: in local/models.lock (as an earlier release
    fetched it), or in the shipped models.lock, where the entry starts as the local one."""
    import json

    from clarity_chat.models import LOCK_SCHEMA_VERSION

    mine = json.loads(lock_path(root, True).read_text("utf-8"))["models"][name]
    path = lock_path(root, local)
    empty = {"schema_version": LOCK_SCHEMA_VERSION, "models": {}}
    lock: dict[str, Any] = json.loads(path.read_text("utf-8")) if path.is_file() else empty
    lock["models"][name] = {**(lock["models"].get(name) or mine), **changes}
    path.write_text(json.dumps(lock, indent=2), "utf-8")


def gguf_of(root: Path, name: str, **changes: Any) -> dict[str, Any]:
    """`name`'s local gguf record with `changes` over it."""
    import json

    return {
        **json.loads(lock_path(root, True).read_text("utf-8"))["models"][name]["gguf"],
        **changes,
    }


EARLIER_SIZE = 1_500_000_000  # a fetched GGUF's size, as a sparse file: no blocks


def grown(root: Path, name: str) -> None:
    """`name`'s fetched GGUF made 1.5 GB, and its local record with it."""
    path = root / "models" / name / f"{name}-bf16.gguf"
    with path.open("r+b") as f:
        f.truncate(EARLIER_SIZE)
    stat = path.stat()
    change_lock(
        root, name, True, gguf=gguf_of(root, name, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    )


def cached(root: Path, name: str) -> None:
    """`name`'s weights in a made-up Hugging Face cache, where its local entry says."""
    folder = root / "hf" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors").write_bytes(b"made up")
    change_lock(root, name, True, source_dir=f"hf/{name}")


@pytest.fixture
def shipped(two_models):
    """two_models, with `tiny3` (safetensors route) too, and each fetched as this release
    ships it: the local entries and the shipped lock's agree, with sizes in the shipped
    lock (tiny's download 3 GB and GGUF 4 GB, tiny2's GGUF 2 GB, tiny3's download 1 GB).
    tiny's and tiny2's fetched GGUFs are 1.5 GB; tiny's weights are still cached."""
    from tests.conftest import fake_fetch

    root, state = two_models
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(TINY3)
    fake_fetch(root, "tiny")
    fake_fetch(root, "tiny2")
    from clarity_chat.models import write_lock_entry
    from clarity_chat.profiles import load_models

    (root / "hf" / "tiny3").mkdir(parents=True)
    files = [{"file": "model.safetensors", "size": 10**9, "sha256": "6" * 64}]
    write_lock_entry(
        root,
        "tiny3",
        {**load_models(root)["tiny3"].to_json(), "source_dir": "hf/tiny3", "source_files": files},
    )
    grown(root, "tiny")
    grown(root, "tiny2")
    cached(root, "tiny")
    weights = [{"file": "model.safetensors", "size": 3 * 10**9, "sha256": "5" * 64}]
    change_lock(
        root, "tiny", False, gguf=gguf_of(root, "tiny", size=4 * 10**9), weight_files=weights
    )
    change_lock(root, "tiny2", False, gguf=gguf_of(root, "tiny2", size=2 * 10**9))
    change_lock(root, "tiny3", False)
    return root, state


def again(root: Path, state: Any, models: tuple[str, ...] = ()) -> tuple[Says, FakeFetch]:
    says, fetch = Says(), FakeFetch()
    made(root, says=says, state=state, models=models, fetch=fetch).go()
    return says, fetch


def test_a_release_that_changed_nothing_you_have_asks_nothing(shipped):
    says, fetch = again(*shipped)
    assert says.asked == [] and fetch.names == []


@pytest.mark.parametrize(
    "name, line",
    [
        (
            "tiny",
            "tiny was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
            "fetches it again (3.0 GB) and keeps the earlier file (1.5 GB).",
        ),
        (
            "tiny2",
            "tiny2 was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
            "fetches it again (2.0 GB) and keeps the earlier file (1.5 GB).",
        ),
        (
            "tiny3",
            "tiny3 was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
            "fetches it again (1.0 GB).",
        ),
    ],
    ids=["convert", "gguf", "safetensors"],
)
def test_a_model_whose_pins_moved_is_listed_and_fetched_again(shipped, name, line):
    root, state = shipped
    change_lock(root, name, True, revision=OLD_REVISION)
    says, fetch = again(root, state)
    assert len(says.asked) == 1 and f"\n{line}\n" in says.asked[0]
    assert fetch.names == [name]


@pytest.mark.parametrize(
    "shipped_entry, line",
    [
        (
            {"llama_cpp": {"commit": "e" * 40, "dirty": False}},
            "tiny was converted with llama.cpp ffffffffffff; this release converts it with "
            "eeeeeeeeeeee. Setup converts it again and keeps the earlier file (1.5 GB), so "
            "calls made on it still replay.",
        ),
        (
            {"converter": {"requirements_sha256": "3" * 64}},
            "tiny was converted with the converter's requirements 000000000000; this release "
            "converts it with 333333333333. Setup converts it again and keeps the earlier file "
            "(1.5 GB), so calls made on it still replay.",
        ),
    ],
    ids=["llama.cpp", "requirements"],
)
def test_a_model_whose_conversion_moved_is_listed_and_converted_again(shipped, shipped_entry, line):
    root, state = shipped
    change_lock(root, "tiny", False, gguf=gguf_of(root, "tiny", sha256="1" * 64), **shipped_entry)
    says, fetch = again(root, state)
    assert len(says.asked) == 1 and f"\n{line}\n" in says.asked[0]
    assert fetch.names == ["tiny"]


def test_the_search_model_converted_again_replaces_its_file(shipped, monkeypatch):
    from clarity_chat import models

    monkeypatch.setattr(models, "SEARCH_MODEL", "tiny")
    root, state = shipped
    change_lock(
        root,
        "tiny",
        False,
        gguf=gguf_of(root, "tiny", sha256="1" * 64),
        llama_cpp={"commit": "e" * 40, "dirty": False},
    )
    says, fetch = again(root, state)
    line = (
        "tiny was converted with llama.cpp ffffffffffff; this release converts it with "
        "eeeeeeeeeeee. Setup converts it again and replaces its earlier file: no call replays "
        "on it."
    )
    assert len(says.asked) == 1 and f"\n{line}\n" in says.asked[0]
    assert fetch.names == ["tiny"]


@pytest.mark.parametrize(
    "shipped_entry",
    [
        {"llama_cpp": {"commit": "e" * 40, "dirty": False}},  # the same bytes
        {"sha256": "1" * 64},  # other bytes, from the same commit and requirements
    ],
    ids=["same-bytes", "same-commit"],
)
def test_a_conversion_that_didn_t_move_needs_nothing(shipped, shipped_entry):
    root, state = shipped
    sha = shipped_entry.pop("sha256", "0" * 64)
    change_lock(root, "tiny", False, gguf=gguf_of(root, "tiny", sha256=sha), **shipped_entry)
    says, fetch = again(root, state)
    assert says.asked == [] and fetch.names == []


def test_a_model_whose_file_you_deleted_is_left_alone(shipped):
    root, state = shipped
    change_lock(root, "tiny", True, revision=OLD_REVISION)
    (root / "models" / "tiny" / "tiny-bf16.gguf").unlink()
    shutil.rmtree(root / "hf" / "tiny3")
    change_lock(root, "tiny3", True, revision=OLD_REVISION)
    says, fetch = again(root, state)
    assert says.asked == [] and fetch.names == []


def test_a_model_of_your_own_is_left_alone(shipped):
    from tests.conftest import fake_fetch

    root, state = shipped
    (root / "local" / "models.toml").write_text(
        TINY2.replace("[tiny2]", "[mine]").replace("tiny2", "mine"), "utf-8"
    )
    fake_fetch(root, "mine")
    change_lock(root, "mine", True, revision=OLD_REVISION)
    says, fetch = again(root, state)
    assert says.asked == [] and fetch.names == []


def test_setup_s_own_model_whose_conversion_moved_is_converted_again(shipped):
    root, state = shipped
    change_lock(
        root,
        "tiny",
        False,
        gguf=gguf_of(root, "tiny", sha256="1" * 64),
        llama_cpp={"commit": "e" * 40, "dirty": False},
    )
    says, fetch = again(root, state, models=("tiny", "tiny2"))
    assert len(says.asked) == 1 and "\ntiny was converted with llama.cpp" in says.asked[0]
    assert fetch.names == ["tiny"] and "tiny2: already done." in says.lines


# --- the question's sums for what moves, and a disk without room for the earlier files

TINY4 = (
    TINY3.replace("[tiny3]", "[tiny4]")
    .replace("tiny3", "tiny4")
    .replace('"safetensors"', '"convert"')
)
MOVED_CONVERSION = {"llama_cpp": {"commit": "e" * 40, "dirty": False}}


def converted_again(root: Path, name: str = "tiny", size: int = 4 * 10**9) -> None:
    """`name`'s conversion moved: the shipped lock's GGUF, of `size`, is from another
    llama.cpp commit."""
    change_lock(
        root, name, False, gguf=gguf_of(root, name, sha256="1" * 64, size=size), **MOVED_CONVERSION
    )


def tiny_line(how: str) -> str:
    """tiny's line in the question, `pins` moved or `converted` again."""
    if how == "pins":
        return (
            "tiny was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
            "fetches it again (3.0 GB) and keeps the earlier file (1.5 GB)."
        )
    return (
        "tiny was converted with llama.cpp ffffffffffff; this release converts it with "
        "eeeeeeeeeeee. Setup converts it again and keeps the earlier file (1.5 GB), so calls "
        "made on it still replay."
    )


TINY2_LINE = (
    "tiny2 was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
    "fetches it again (2.0 GB) and keeps the earlier file (1.5 GB)."
)
TINY3_LINE = (
    "tiny3 was fetched at revision aaaaaaaaaaaa; this release pins 0123456789ab. Setup "
    "fetches it again (1.0 GB)."
)


def test_the_question_counts_a_moved_pin_with_the_converter(shipped):
    """tiny's weights (3 GB) and GGUF (4 GB), and the converter's environment."""
    root, state = shipped
    change_lock(root, "tiny", True, revision=OLD_REVISION)
    says, _ = again(root, state)
    download, keep = 3 * 10**9 + SIZES["converter"][0], 7 * 10**9 + SIZES["converter"][1]
    assert says.asked == [
        question(download, keep, f"~/{root.name}", move=tiny_line("pins"), converter=True)
    ]


def test_the_question_counts_a_conversion_with_the_converter(shipped):
    """Nothing downloaded for tiny itself; its new GGUF (4 GB) and the converter kept."""
    root, state = shipped
    converted_again(root)
    says, _ = again(root, state)
    download, keep = SIZES["converter"][0], 4 * 10**9 + SIZES["converter"][1]
    assert says.asked == [
        question(download, keep, f"~/{root.name}", move=tiny_line("converted"), converter=True)
    ]


DOWNLOADS_TINY = (
    "tiny was converted with llama.cpp ffffffffffff; this release converts it with "
    "eeeeeeeeeeee. Setup downloads its weights (3.0 GB), converts it again and keeps the "
    "earlier file (1.5 GB), so calls made on it still replay."
)


def test_a_conversion_whose_weights_left_the_cache_counts_their_download(shipped):
    """The Hugging Face cache was cleared: converting again downloads tiny's weights (3 GB)
    first, which the cache keeps beside its new GGUF (4 GB)."""
    root, state = shipped
    converted_again(root)
    shutil.rmtree(root / "hf" / "tiny")
    says, _ = again(root, state)
    download, keep = 3 * 10**9 + SIZES["converter"][0], 7 * 10**9 + SIZES["converter"][1]
    assert says.asked == [
        question(download, keep, f"~/{root.name}", move=DOWNLOADS_TINY, converter=True)
    ]


def test_a_conversion_with_one_weight_file_left_in_the_cache_counts_their_download(shipped):
    """The shipped lock lists two weight files and the cache holds one: a fetch downloads
    them again."""
    root, state = shipped
    shards = [
        {"file": f"model-0000{n}-of-00002.safetensors", "size": 15 * 10**8, "sha256": "5" * 64}
        for n in (1, 2)
    ]
    converted_again(root)
    change_lock(root, "tiny", False, weight_files=shards)
    (root / "hf" / "tiny" / shards[0]["file"]).write_bytes(b"made up")
    says, _ = again(root, state)
    download, keep = 3 * 10**9 + SIZES["converter"][0], 7 * 10**9 + SIZES["converter"][1]
    assert says.asked == [
        question(download, keep, f"~/{root.name}", move=DOWNLOADS_TINY, converter=True)
    ]


def test_a_conversion_whose_one_named_weights_file_is_cached_downloads_nothing(shipped):
    """tiny4's models.toml entry names its weights file (pytorch_model.bin), which the
    cache holds; the shipped lock lists no weight files, and there is no safetensors file.
    Converting it again downloads nothing."""
    root, state = shipped
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(TINY4 + f'weights = "pytorch_model.bin"\nweights_sha256 = "{"7" * 64}"\n')
    from tests.conftest import fake_fetch

    fake_fetch(root, "tiny4")
    (root / "hf" / "tiny4").mkdir(parents=True)
    (root / "hf" / "tiny4" / "pytorch_model.bin").write_bytes(b"made up")
    change_lock(root, "tiny4", True, source_dir="hf/tiny4")
    change_lock(root, "tiny4", False)
    converted_again(root, "tiny4", size=5 * 10**9)
    says, _ = again(root, state)
    line = (
        "tiny4 was converted with llama.cpp ffffffffffff; this release converts it with "
        "eeeeeeeeeeee. Setup converts it again and keeps the earlier file (0.0 GB), so "
        "calls made on it still replay."
    )
    download, keep = SIZES["converter"][0], 5 * 10**9 + SIZES["converter"][1]
    assert says.asked == [question(download, keep, f"~/{root.name}", move=line, converter=True)]


@pytest.mark.parametrize(
    "name, models", [("tiny", ()), ("tiny2", ("tiny2",))], ids=["converted again", "set up"]
)
def test_a_broken_earlier_list_is_refused_before_the_question(shipped, name, models):
    """A fetch refuses the list, so setup says so before it asks: tiny's conversion moved,
    and tiny2 is one of setup's own models, at the pins it was fetched at."""
    root, state = shipped
    converted_again(root)
    change_lock(root, name, True, earlier="broken")
    says, fetch = Says(), FakeFetch()
    refused = refusal(made(root, says=says, state=state, models=models, fetch=fetch).go)
    assert refused == (
        f"local/models.lock's entry for {name!r} has a broken earlier list. Fix the list, or "
        "remove its earlier key: calls made on the files it lists then replay on the current "
        "file."
    )
    assert says.asked == [] and fetch.names == []


@pytest.mark.parametrize(
    "field, shipped_entry, line",
    [
        (
            ("revision",),
            {},
            "tiny was fetched at an earlier release's pins; this release pins revision "
            "0123456789ab. Setup fetches it again (3.0 GB) and keeps the earlier file (1.5 GB).",
        ),
        (
            ("llama_cpp", "commit"),
            MOVED_CONVERSION,
            "tiny was converted with an earlier release's llama.cpp; this release converts it "
            "with llama.cpp eeeeeeeeeeee. Setup converts it again and keeps the earlier file "
            "(1.5 GB), so calls made on it still replay.",
        ),
        (
            ("converter", "requirements_sha256"),
            {"converter": {"requirements_sha256": "3" * 64}},
            "tiny was converted with an earlier release's converter; this release converts it "
            "with the converter's requirements 333333333333. Setup converts it again and keeps "
            "the earlier file (1.5 GB), so calls made on it still replay.",
        ),
    ],
    ids=["pin", "llama.cpp", "requirements"],
)
def test_a_field_an_earlier_release_didn_t_record_is_named_as_that(
    shipped, field, shipped_entry, line
):
    """An entry fetched before the lock recorded a field: the line says so, never None."""
    import json

    root, state = shipped
    if shipped_entry:
        gguf = gguf_of(root, "tiny", sha256="1" * 64)
        change_lock(root, "tiny", False, gguf=gguf, **shipped_entry)
    path = lock_path(root, True)
    lock = json.loads(path.read_text("utf-8"))
    *within, key = field
    record = lock["models"]["tiny"]
    for name in within:
        record = record[name]
    del record[key]
    path.write_text(json.dumps(lock, indent=2), "utf-8")
    says, _ = again(root, state)
    assert len(says.asked) == 1 and f"\n{line}\n" in says.asked[0]
    assert "None" not in says.asked[0]


def test_a_moved_model_setup_can_t_size_says_how_to_fetch_it(shipped):
    """tiny4's shipped entry lists no weight files and SIZES has no row for it: setup stops
    and names the fetch that moves it by hand."""
    root, state = shipped
    with_tiny4(root)
    change_lock(root, "tiny4", True, revision=OLD_REVISION)
    says, fetch, refused = on_a_disk(root, state, free=200 * 10**9)
    assert refused == (
        "models.lock doesn't list tiny4's files, so setup can't size it. Run clarity fetch "
        "tiny4, then run setup again."
    )
    assert fetch.names == []


def test_the_question_counts_each_model_whose_pins_moved(shipped):
    root, state = shipped
    for name in ("tiny", "tiny2", "tiny3"):
        change_lock(root, name, True, revision=OLD_REVISION)
    says, fetch = again(root, state)
    download = (3 + 2 + 1) * 10**9 + SIZES["converter"][0]
    keep = (7 + 2 + 1) * 10**9 + SIZES["converter"][1]
    lines = "\n".join([tiny_line("pins"), TINY2_LINE, TINY3_LINE])
    assert says.asked == [question(download, keep, f"~/{root.name}", move=lines, converter=True)]
    assert fetch.names == ["tiny", "tiny2", "tiny3"]


def test_the_question_counts_llama_cpp_s_move_and_every_model_together(shipped, monkeypatch):
    root, state = shipped
    shaped(monkeypatch)
    (source(root) / "build" / "clarity-build.log").write_text("made up", encoding="utf-8")
    converted_again(root)
    for name in ("tiny2", "tiny3"):
        change_lock(root, name, True, revision=OLD_REVISION)
    says = Says(answers=["n"])
    assert refusal(made(root, says=says, state=move_states(root)).go) is None
    move = (
        f"llama.cpp moves from 0123456789ab to {pin(root)[:12]}: setup fetches its source "
        "again, builds llama-server again, and deletes the old source and build (0.0 GB)."
    )
    lines = "\n".join([move, tiny_line("converted"), TINY2_LINE, TINY3_LINE])
    pieces = missing_bytes("source", "build", "converter")
    download, keep = pieces[0] + 3 * 10**9, pieces[1] + (4 + 2 + 1) * 10**9
    assert says.asked == [question(download, keep, f"~/{root.name}", move=lines, converter=True)]
    assert says.lines[-1] == "Setup stopped. Nothing was downloaded."


def with_tiny4(root: Path) -> None:
    """A second convert-route model, tiny4, fetched as this release ships it, with its
    weights still cached. The shipped lock doesn't list them."""
    from tests.conftest import fake_fetch

    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(TINY4)
    fake_fetch(root, "tiny4")
    cached(root, "tiny4")
    change_lock(root, "tiny4", False)


def on_a_disk(root: Path, state: Any, free: int) -> tuple[Says, FakeFetch, str | None]:
    says, fetch = Says(), FakeFetch()
    mac = Mac("Darwin", "arm64", 32 * GIB, free)
    refused = refusal(made(root, mac, says=says, state=state, fetch=fetch).go)
    return says, fetch, refused


def test_without_room_for_its_earlier_file_a_conversion_is_left(shipped):
    """tiny's new GGUF (4 GB) and the converter don't fit beside the 5 GB to spare;
    without them nothing is left to keep, so setup asks nothing and goes on."""
    root, state = shipped
    converted_again(root)
    says, fetch, refused = on_a_disk(root, state, free=6 * 10**9)
    assert refused is None and says.asked == [] and fetch.names == []
    assert says.lines[0] == (
        "There isn't room to convert tiny again (4.0 GB) and keep its earlier file, so setup "
        "leaves it as it is. To convert it later, run: clarity fetch tiny. Or delete a model "
        "you don't use, then run setup again."
    )
    assert says.lines[-1].startswith("Setup is done.")


def test_without_room_two_conversions_are_left_and_named_each_with_its_line(shipped):
    root, state = shipped
    with_tiny4(root)
    converted_again(root)
    converted_again(root, "tiny4", size=5 * 10**9)
    says, fetch, refused = on_a_disk(root, state, free=6 * 10**9)
    assert refused is None and says.asked == [] and fetch.names == []
    assert says.lines[0] == (
        "There isn't room to convert tiny (4.0 GB) and tiny4 (5.0 GB) again and keep their "
        "earlier files, so setup leaves them as they are. To convert them later, run: clarity "
        "fetch tiny, then clarity fetch tiny4. Or delete a model you don't use, then run setup "
        "again."
    )


def test_without_room_only_as_many_conversions_as_needed_are_left(shipped):
    """Leaving tiny4 (5 GB) makes room for tiny (4 GB): the larger is left first."""
    root, state = shipped
    with_tiny4(root)
    converted_again(root)
    converted_again(root, "tiny4", size=5 * 10**9)
    says, fetch, refused = on_a_disk(root, state, free=11 * 10**9)
    assert refused is None and fetch.names == ["tiny"]
    assert says.lines[0].startswith("There isn't room to convert tiny4 again (5.0 GB)")
    assert len(says.asked) == 1 and f"\n{tiny_line('converted')}\n" in says.asked[0]
    assert "tiny4" not in says.asked[0]


def test_a_model_whose_pins_moved_is_fetched_while_a_conversion_is_left(shipped):
    root, state = shipped
    converted_again(root)
    change_lock(root, "tiny2", True, revision=OLD_REVISION)
    says, fetch, refused = on_a_disk(root, state, free=7_100_000_000)
    assert refused is None and fetch.names == ["tiny2"]
    assert says.lines[0].startswith("There isn't room to convert tiny again (4.0 GB)")
    assert len(says.asked) == 1 and f"\n{TINY2_LINE}\n" in says.asked[0]
    assert "Setup will download about 2.0 GB and keep about 2.0 GB" in says.asked[0]


def test_a_model_whose_pins_moved_is_never_left(shipped):
    """It wouldn't start at its old pins, so a disk without room for it refuses setup."""
    root, state = shipped
    change_lock(root, "tiny", True, revision=OLD_REVISION)
    says, fetch, refused = on_a_disk(root, state, free=6 * 10**9)
    assert refused == (
        "Setup needs 13.2 GB free for what it still has to keep, with 5 GB to spare; this disk "
        "has 6.0 GB free."
    )
    assert says.lines == [] and says.asked == [] and fetch.names == []
