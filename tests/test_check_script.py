"""The checks before a commit, scripts/check.sh. It runs each check CI's tests job runs, so a
check added to CI and not to the script, or dropped from the script, fails here: both files are
read as text, as test_ci_browsers reads tests.yml. And it records the tree it checked only when
the run saw exactly the index: that runs the script in a made-up checkout, with a made-up uv."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO

SCRIPT = REPO / "scripts/check.sh"
WORKFLOW = REPO / ".github" / "workflows" / "tests.yml"
# The tests job's `uv run` steps that aren't checks, each with why the script leaves it out.
NOT_CHECKS = {
    "python scripts/cpu_info.py": "it prints the runner's CPU, to help read a failure; not a check",
}
# Options the script adds to one of CI's checks, with why. Any other difference fails.
SCRIPT_OPTIONS = {
    "pytest": "-q -n 8 --dist loadfile",  # quiet, and in parallel: about 2 minutes, not 6
}
# uv's own options that take a value, as in `uv run --extra hf ty check`.
UV_VALUES = {"--extra", "--group", "--no-group", "--only-group", "--with", "--python", "-p"}


def job(workflow: str, name: str) -> str:
    """One job of a workflow, from its key to the next job's."""
    text = workflow.split(f"\n  {name}:\n", 1)[1]
    return re.split(r"\n  [a-z][a-z_-]*:\n", text, maxsplit=1)[0]


def run_commands(job: str) -> list[str]:
    """Every command a job's steps run: each `run:` value, with or without `- ` or a step's
    name before it, and each line of a `run: |` block."""
    lines = job.splitlines()
    commands = []
    for number, line in enumerate(lines):
        found = re.match(r"^( *)(?:- )?run: *(.*)$", line)
        if not found:
            continue
        value = found[2].strip()
        if not value.startswith(("|", ">")):
            commands.append(value)
            continue
        for body in lines[number + 1 :]:
            if body.strip() and len(body) - len(body.lstrip()) <= len(found[1]):
                break  # the block ends where the indent comes back to the key's
            if body.strip() and not body.lstrip().startswith("#"):
                commands.append(body.strip())
    return commands


def ci_checks(job: str) -> tuple[list[str], list[str]]:
    """The checks a job runs, each as the command after `uv run`, and the commands this test
    can't read: any that isn't `uv sync`, a step in NOT_CHECKS, or one plain `uv run` command.
    A check run another way fails the test, rather than passing unread."""
    checks, unread = [], []
    for command in run_commands(job):
        if command.startswith("uv sync"):
            continue
        found = re.fullmatch(r"uv run ([^|&;<>()$`'\"\\]+)", command)
        if not found:
            unread.append(command)
        elif without_uv_options(found[1]) not in NOT_CHECKS:
            checks.append(without_uv_options(found[1]))
    return checks, unread


def without_uv_options(command: str) -> str:
    """What `uv run` runs: the command after uv's own options."""
    words = shlex.split(command)
    while words and words[0].startswith("-"):
        words = words[2:] if words[0] in UV_VALUES else words[1:]
    return " ".join(words)


def script_checks(lines: list[str]) -> list[str]:
    """What each `uv run` in the script's lines runs, up to a redirect."""
    runs = []
    for line in lines:
        if not line.lstrip().startswith("#") and "uv run " in line:
            command = re.split(r" [0-9]*>| *;| *&&| *\|", line.split("uv run ", 1)[1])[0]
            runs.append(without_uv_options(command))
    return runs


def script_lines() -> list[str]:
    assert SCRIPT.is_file(), "no scripts/check.sh"
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def test_it_runs_each_check_cis_tests_job_runs():
    checks, unread = ci_checks(job(WORKFLOW.read_text(encoding="utf-8"), "test"))
    assert not unread, f"this test can't read these steps of CI's tests job: {unread}"
    # So a change to how the workflow is read can't pass by finding nothing.
    assert {"ruff check", "ruff format --check", "ty check", "pytest"} <= set(checks), checks
    runs = script_checks(script_lines())
    for check in checks:
        # Exactly CI's command: ty's Windows run doesn't stand in for its own.
        exact = f"{check} {SCRIPT_OPTIONS[check]}" if check in SCRIPT_OPTIONS else check
        assert exact in runs, f"scripts/check.sh doesn't run {exact}: it runs {runs}"


# A made-up job with each way a workflow step runs a command.
MADE_UP_JOB = """    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@0000000000000000000000000000000000000000 # made up
      - run: uv sync --locked --extra hf
      - run: uv run ruff check
      - name: Lint the shell scripts
        run: uv run shellcheck install.sh
      - run: |
          # a comment in the block
          uv run ty check
          uv run pytest
      - name: Made up
        run: >-
          python3 scripts/made_up.py
      - run: uv run pytest | tee made-up.log
"""


def test_the_drift_test_reads_every_way_a_step_runs_a_command():
    checks, unread = ci_checks(MADE_UP_JOB)
    assert checks == ["ruff check", "shellcheck install.sh", "ty check", "pytest"]
    assert unread == ["python3 scripts/made_up.py", "uv run pytest | tee made-up.log"]


def test_a_check_counts_only_when_the_script_runs_it_exactly():
    lines = [
        'step "ty check (win32)" uv run --isolated --extra hf ty check --python-platform win32',
        'step "ruff format" uv run ruff format',
        'uv run pytest -q -n 8 --dist loadfile > "$out" 2>&1',
        "# uv run ruff check, in a comment",
    ]
    runs = script_checks(lines)
    assert runs == [
        "ty check --python-platform win32",
        "ruff format",
        "pytest -q -n 8 --dist loadfile",
    ]
    assert "ty check" not in runs and "ruff format --check" not in runs


def test_it_is_executable():
    assert SCRIPT.is_file() and os.access(SCRIPT, os.X_OK), "scripts/check.sh isn't executable"


# git in a made-up repository, with no setting or variable from the one running these tests.
ENV = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")} | {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Made Up",
    "GIT_AUTHOR_EMAIL": "made-up@example.com",
    "GIT_COMMITTER_NAME": "Made Up",
    "GIT_COMMITTER_EMAIL": "made-up@example.com",
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=repo, env=ENV, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def test_it_refuses_outside_clarity_root(tmp_path: Path):
    """Run from another git repository, ruff and pytest would check that repository instead."""
    git(tmp_path, "init", "-q")
    out = subprocess.run(
        ["bash", str(SCRIPT)], cwd=tmp_path, env=ENV, capture_output=True, text=True
    )
    assert out.returncode == 1, (out.returncode, out.stderr)
    assert "isn't Clarity's root" in out.stdout + out.stderr


# The tree the script records, run with a made-up uv: no ruff, ty or pytest runs. The fake
# exits FAKE_CODE from the step whose arguments hold FAKE_FAIL, and 0 from the others. For
# pytest it first runs FAKE_DURING, if set, then prints FAKE_SUMMARY, as pytest -q's last line.
FAKE_UV = """#!/bin/sh
case "$*" in *pytest*)
  if [ -n "${FAKE_DURING:-}" ]; then sh -c "$FAKE_DURING"; fi
  echo "${FAKE_SUMMARY:-3 passed in 0.01s}" ;;
esac
case "$*" in *"${FAKE_FAIL:-no step}"*) exit "${FAKE_CODE:-1}" ;; esac
exit 0
"""


@pytest.fixture
def clarity(tmp_path: Path) -> Path:
    """A made-up checkout with Clarity's root files, committed, and the fake uv on PATH."""
    root = tmp_path / "clarity"
    (root / "src" / "clarity_chat").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "made-up"\n', encoding="utf-8")
    (root / "src" / "clarity_chat" / "__init__.py").write_text("", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "A made-up commit")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV, encoding="utf-8")
    (bin_dir / "uv").chmod(0o755)
    return root


def check(
    root: Path, fake: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess:
    env = ENV | {"PATH": f"{root.parent / 'bin'}{os.pathsep}{ENV['PATH']}"} | (fake or {})
    return subprocess.run(
        ["bash", str(SCRIPT)], cwd=cwd or root, env=env, capture_output=True, text=True
    )


def record(root: Path) -> Path:
    return root / git(root, "rev-parse", "--git-path", "clarity-checked-tree")


def test_a_clean_run_records_the_index_tree(clarity: Path):
    """The index's tree, the commit to come, not HEAD's: a staged file tells them apart."""
    (clarity / "staged.txt").write_text("made up\n", encoding="utf-8")
    git(clarity, "add", "staged.txt")
    out = check(clarity)
    assert out.returncode == 0, out.stdout + out.stderr
    tree = git(clarity, "write-tree")
    assert tree != git(clarity, "rev-parse", "HEAD^{tree}")
    assert record(clarity).read_text(encoding="utf-8") == tree + "\n"
    assert out.stdout.splitlines()[-1] == "pytest: 3 passed in 0.01s"


def test_failing_tests_record_the_tree_so_a_red_commit_can_be_made(clarity: Path):
    out = check(clarity, {"FAKE_FAIL": "pytest", "FAKE_SUMMARY": "1 failed, 2 passed in 0.01s"})
    assert out.returncode == 1
    assert record(clarity).read_text(encoding="utf-8") == git(clarity, "write-tree") + "\n"
    assert out.stdout.splitlines()[-1] == "pytest FAILED: 1 failed, 2 passed in 0.01s"


@pytest.mark.parametrize(
    ("fail", "code"),
    [
        ("pytest", "2"),  # interrupted, or a usage or internal error
        ("pytest", "130"),  # stopped with Ctrl-C
        ("ruff check", "1"),
        ("win32", "1"),
    ],
)
def test_a_run_that_stops_records_nothing(clarity: Path, fail: str, code: str):
    out = check(clarity, {"FAKE_FAIL": fail, "FAKE_CODE": code})
    assert out.returncode == 1
    assert not record(clarity).exists(), out.stdout


def test_a_stopped_run_removes_an_older_record(clarity: Path):
    record(clarity).write_text(git(clarity, "write-tree") + "\n", encoding="utf-8")
    out = check(clarity, {"FAKE_FAIL": "ruff check"})
    assert out.returncode == 1
    assert not record(clarity).exists(), out.stdout


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ("unstaged", "NOT the next commit's tree"),
        ("untracked", "NOT the next commit's tree"),
        ("staged during the run", "NOT recorded: the index changed during the run"),
    ],
)
def test_a_run_that_didnt_see_exactly_the_index_records_nothing(
    clarity: Path, change: str, says: str
):
    fake: dict[str, str] = {}
    if change == "unstaged":
        (clarity / "pyproject.toml").write_text("# an edit\n", encoding="utf-8")
    elif change == "untracked":
        (clarity / "notes.txt").write_text("a made-up note\n", encoding="utf-8")
    else:
        fake["FAKE_DURING"] = "echo new > new.txt && git add new.txt"
    out = check(clarity, fake)
    assert says in out.stdout, out.stdout
    assert not record(clarity).exists(), out.stdout


def test_a_run_from_a_subfolder_records_the_same_tree(clarity: Path):
    out = check(clarity, cwd=clarity / "src")
    assert out.returncode == 0, out.stdout + out.stderr
    assert record(clarity).read_text(encoding="utf-8") == git(clarity, "write-tree") + "\n"


@pytest.mark.parametrize(
    "summary",
    ["1 passed, 1 error in 0.01s", "1 failed, 2 passed, 3 errors in 0.01s", "2 errors in 0.01s"],
)
def test_tests_that_error_record_nothing(clarity: Path, summary: str):
    """In parallel, pytest counts a module that fails to import as an error and finishes; run
    serially, as CI runs it, it stops. A test whose setup fails is an error too. Neither is a
    failing test, so the tree isn't recorded for a commit."""
    out = check(clarity, {"FAKE_FAIL": "pytest", "FAKE_SUMMARY": summary})
    assert out.returncode == 1
    assert "NOT recorded: pytest counted an error" in out.stdout, out.stdout
    assert not record(clarity).exists(), out.stdout
    assert out.stdout.splitlines()[-1] == f"pytest FAILED: {summary}"


def test_it_says_to_run_it_with_bash_under_another_shell(clarity: Path):
    """Under dash, Debian's and Ubuntu's sh, `sh scripts/check.sh` would fail on bash's syntax
    and then say the folder isn't Clarity's root. CI's runners and macOS have dash."""
    dash = shutil.which("dash")
    if dash is None:
        pytest.skip("no dash on this system")
    out = subprocess.run([dash, str(SCRIPT)], cwd=clarity, env=ENV, capture_output=True, text=True)
    assert out.returncode == 1
    assert "run it with bash" in out.stderr, out.stdout + out.stderr
    assert "isn't Clarity's root" not in out.stdout + out.stderr


def test_it_names_each_step_as_it_starts(clarity: Path):
    """A step's own output is kept until it fails, so without these lines a run is silent for
    minutes, and a first run, fetching the hf extra's packages for ty, looks stuck."""
    out = check(clarity)
    assert out.stdout.splitlines()[:5] == [
        "ruff check...",
        "ruff format --check...",
        "ty check...",
        "ty check (win32)...",
        "pytest...",
    ], out.stdout
