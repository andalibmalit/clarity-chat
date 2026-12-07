"""The test suite's own setup, in conftest.py."""

from __future__ import annotations

import re
import sys
import tomllib

from tests.conftest import MODEL_TIERS, REPO


def test_the_tiers_that_keep_the_real_gpu_limit_are_the_tiers_addopts_leaves_out():
    """A tier added to one list and not the other would read no limit, or this Mac's."""
    pytest_options = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = pytest_options["tool"]["pytest"]["ini_options"]["addopts"]
    left_out = set(re.findall(r"not (\w+)", addopts))
    assert left_out - {"browser"} == MODEL_TIERS - {"gpu"}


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
