"""The test suite's own setup, in conftest.py."""

from __future__ import annotations

import re
import sys
import tomllib

import pytest

from tests.conftest import MODEL_TIERS, REPO


def test_the_tiers_that_keep_the_real_gpu_limit_are_the_tiers_addopts_leaves_out():
    """A tier added to one list and not the other would read no limit, or this Mac's. The
    browser tiers load no model, so they're the two left out."""
    pytest_options = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = pytest_options["tool"]["pytest"]["ini_options"]["addopts"]
    left_out = set(re.findall(r"not (\w+)", addopts))
    assert left_out - {"browser", "pagefuzz"} == MODEL_TIERS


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
