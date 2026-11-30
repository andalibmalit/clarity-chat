"""The demo video's text guard (tools/demo-video/guard.py): the denylist it builds at run
time, its matching, and its check of the files the stages write. Every term is made up."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


guard = load("demo_guard", REPO / "tools" / "demo-video" / "guard.py")


@pytest.fixture
def made_up(monkeypatch, tmp_path):
    """A home with two folders under git/, git's settings and a local list, all made up."""
    home = tmp_path / "home" / "jqpublic"
    for name in (REPO.name, "secretproject", "ab"):
        (home / "git" / name).mkdir(parents=True)
    local = tmp_path / "demo-denylist.txt"
    local.write_text("Zorbtown\n\nab\n", encoding="utf-8")
    monkeypatch.setattr(guard.getpass, "getuser", lambda: "jqpublic")
    monkeypatch.setattr(guard.socket, "gethostname", lambda: "Quill-Mac.local")
    settings = {"user.name": "Jane Q Publicson", "user.email": "jane@example.org"}
    monkeypatch.setattr(guard, "git", lambda key: settings[key])
    return home, local


def test_the_denylist_holds_each_fact_of_the_machine_by_kind(made_up):
    home, local = made_up
    assert guard.terms(home, local) == {
        "jqpublic": "the user name",
        str(home): "the home path",
        "Quill-Mac.local": "the hostname",
        "Quill-Mac": "the hostname",
        "Jane Q Publicson": "git's user.name",
        "Jane": "git's user.name",
        "Publicson": "git's user.name",
        "jane@example.org": "git's user.email",
        "secretproject": "a folder name under ~/git",
        "Zorbtown": "a term in local/demo-denylist.txt",
    }  # this repo's own name, short terms and blank lines left out


def test_a_term_matches_in_any_case_as_a_whole_word_and_names_only_its_kind():
    denied = {"jqpublic": "the user name", "Zorbtown": "a local term"}
    assert guard.hits("Signed in as JQPUBLIC.", denied) == ["the user name"]
    assert guard.hits("zorbtown and jqpublic", denied) == ["a local term", "the user name"]
    assert guard.hits("jqpublicity, xzorbtown", denied) == []


def test_a_link_key_or_any_home_but_the_shared_folder_is_a_hit_without_a_list():
    assert guard.hits("http://127.0.0.1:8765/#key=abc_DEF-1", {}) == ["a link key"]
    assert guard.hits("Share /Users/someone/runs/x", {}) == ["a home path"]
    assert guard.hits("Share /Users/Shared/clarity-demo/root and /Users/Shared", {}) == []


def test_the_check_reads_every_text_file_and_names_the_file_and_kind(tmp_path):
    (tmp_path / "voice").mkdir()
    (tmp_path / "shots.json").write_text(json.dumps({"card": "By Jqpublic"}), encoding="utf-8")
    (tmp_path / "voice" / "a.srt").write_text("1\nfine\n", encoding="utf-8")
    (tmp_path / "walkthrough.md").write_text("At /Users/someone\n", encoding="utf-8")
    (tmp_path / "frame.png").write_bytes(b"jqpublic")  # not text: frames are checked as pages
    got = guard.check(tmp_path, {"jqpublic": "the user name"})
    assert got == ["shots.json: the user name", "walkthrough.md: a home path"]
    assert guard.check(tmp_path / "voice", {"jqpublic": "the user name"}) == []
