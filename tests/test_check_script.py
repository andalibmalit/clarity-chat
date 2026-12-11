"""The checks before a commit, scripts/check.sh: it runs each check CI's tests job runs, so a
check added to CI and not to the script, or dropped from the script, fails here. Read as text,
as test_ci_browsers reads tests.yml."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from tests.conftest import REPO

SCRIPT = REPO / "scripts" / "check.sh"
WORKFLOW = REPO / ".github" / "workflows" / "tests.yml"
# The tests job's `uv run` steps that aren't checks, each with why the script leaves it out.
NOT_CHECKS = {
    "python scripts/cpu_info.py": "it prints the runner's CPU, to help read a failure; not a check",
}


def ci_checks() -> list[str]:
    """The command after `uv run` in each step of CI's tests job, in order."""
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow.split("\n  test:\n", 1)[1]
    job = re.split(r"\n  [a-z][a-z_-]*:\n", job, maxsplit=1)[0]
    runs = re.findall(r"^      - run: uv run (.+)$", job, flags=re.MULTILINE)
    return [run.strip() for run in runs if run.strip() not in NOT_CHECKS]


def script_lines() -> list[str]:
    assert SCRIPT.is_file(), "no scripts/check.sh"
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def test_it_runs_each_check_cis_tests_job_runs():
    checks = ci_checks()
    # So a change to how the workflow is read can't pass by finding nothing.
    assert {"ruff check", "ruff format --check", "ty check", "pytest"} <= set(checks), checks
    lines = script_lines()
    for check in checks:
        # `uv run`, any options of its own (ty's fresh environment), then the check itself.
        runs = re.compile(rf"\buv run\b.*\s{re.escape(check)}(\s|$)")
        assert any(runs.search(line) for line in lines), f"scripts/check.sh doesn't run {check}"


def test_it_is_executable():
    assert SCRIPT.is_file() and os.access(SCRIPT, os.X_OK), "scripts/check.sh isn't executable"


def test_it_refuses_outside_clarity_root(tmp_path: Path):
    """Run from another git repository, ruff and pytest would check that repository instead."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    out = subprocess.run(
        ["bash", str(SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert out.returncode == 1, (out.returncode, out.stderr)
    assert "isn't Clarity's root" in out.stdout + out.stderr
