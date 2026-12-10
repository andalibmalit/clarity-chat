"""The test suite's own setup, in conftest.py."""

from __future__ import annotations

import re
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest
from hypothesis import settings
from hypothesis.database import DirectoryBasedExampleDatabase
from hypothesis.errors import InvalidArgument

from tests.conftest import MODEL_TIERS, REPO


def test_the_tiers_that_keep_the_real_gpu_limit_are_the_tiers_addopts_leaves_out():
    """A tier added to one list and not the other would read no limit, or this Mac's. The
    browser tiers load no model, so they're the two left out."""
    pytest_options = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = pytest_options["tool"]["pytest"]["ini_options"]["addopts"]
    left_out = set(re.findall(r"not (\w+)", addopts))
    assert left_out - {"browser", "pagefuzz"} == MODEL_TIERS


def test_the_long_page_fuzz_run_has_its_profile():
    """`pytest -m pagefuzz --hypothesis-profile=pagefuzz-long` is the long run: with no such
    profile, pytest stops before it starts. Its failing sequences are kept under the temporary
    folder, never in the repo."""
    try:
        long = settings.get_profile("pagefuzz-long")
    except InvalidArgument:
        long = None
    assert long is not None, "no pagefuzz-long profile"
    assert long.stateful_step_count > 12 and not long.derandomize
    assert isinstance(long.database, DirectoryBasedExampleDatabase)
    assert Path(long.database.path).is_relative_to(tempfile.gettempdir())


def test_the_default_page_fuzz_run_has_its_profile():
    """`pytest -m pagefuzz` runs the small profile: the same few short sequences each time,
    with nothing kept. Hypothesis's own default profile stays as it was for every other test."""
    try:
        short = settings.get_profile("pagefuzz")
    except InvalidArgument:
        short = None
    assert short is not None, "no pagefuzz profile"
    assert short.max_examples < settings.get_profile("pagefuzz-long").max_examples
    assert short.derandomize and short.database is None
    assert settings.get_current_profile_name() != "pagefuzz"


def test_an_offline_test_reads_no_metal_limit(monkeypatch):
    """Not this Mac's, and with no torch import: here, torch's import fails, as in CI's
    offline and browser jobs, which don't install it."""
    from clarity_chat.backends import transformers_hf

    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` raises ImportError
    try:
        limit = transformers_hf.metal_limit()
    except ImportError as e:
        limit = repr(e)
    assert limit is None


@pytest.mark.filterwarnings("error::pytest.PytestRemovedIn10Warning")
def test_the_browser_tests_base_url_brings_no_pytest_10_warning(base_url):
    """Playwright's page asks for `base_url`. pytest-playwright's own is a session-scoped
    fixture written as an instance method, a form pytest 9 warns that pytest 10 removes, so
    the suite has its own. The browser tests open whole URLs: there's no base URL."""
    assert base_url is None
