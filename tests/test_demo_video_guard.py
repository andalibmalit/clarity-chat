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
    """A home with folders under git/, git's settings, a local list and a checkout, all
    made up, so no test reads this machine or this checkout's untracked folders. Three
    folders have ordinary names, two of which the checkout's top level also has."""
    home = tmp_path / "home" / "jqpublic"
    for name in (REPO.name, "secretproject", "ab", "data", "logs", "scripts"):
        (home / "git" / name).mkdir(parents=True)
    checkout = tmp_path / "elsewhere" / REPO.name
    for name in ("logs", "scripts", "src"):
        (checkout / name).mkdir(parents=True)
    page = checkout / "src" / "clarity_chat" / "web_static" / "index.html"
    page.parent.mkdir(parents=True)
    base = "https://github.com/made-up-account/clarity-chat/tree/"
    page.write_text(f'<a id="help" data-base="{base}">Help</a>\n', encoding="utf-8")
    local = tmp_path / "demo-denylist.txt"
    # a term typed in the local file may be short
    local.write_text("Zorbtown\n\nQz\n", encoding="utf-8")
    monkeypatch.setattr(guard.getpass, "getuser", lambda: "jqpublic")
    monkeypatch.setattr(guard.socket, "gethostname", lambda: "Quill-Mac.local")
    settings = {"user.name": "Jane Q Publicson", "user.email": "jane@example.org"}
    monkeypatch.setattr(guard, "git", lambda key: settings[key])
    names = {"ComputerName": "Jane's Quill", "LocalHostName": "Quill-Mini"}
    monkeypatch.setattr(guard, "scutil", lambda key: names[key])
    return home, local, settings, names, checkout


FOLDER, LOCAL_TERM = "a folder name under ~/git", "a term in local/demo-denylist.txt"


def test_the_denylist_holds_each_fact_of_the_machine_by_kind_and_how_it_matches(made_up):
    home, local, _, _, checkout = made_up
    denied = guard.terms(home, local, checkout)
    assert denied.anywhere == {
        "jqpublic": "the user name",
        str(home): "the home path",
        "Quill-Mac.local": "the hostname",
        "Quill-Mac": "the hostname",
        "Jane's Quill": "the hostname",
        "Quill-Mini": "the hostname",
        "Jane Q Publicson": "git's user.name",
        "Jane": "git's user.name",
        "Publicson": "git's user.name",
        "jane@example.org": "git's user.email",
        "Zorbtown": LOCAL_TERM,
        "Qz": LOCAL_TERM,
    }
    assert denied.parts == {"secretproject": FOLDER, "data": FOLDER}
    assert guard.set_aside(denied) == [
        f"set aside 1 of {FOLDER}: shorter than 4 characters",
        f"set aside 1 of {FOLDER}: the checkout's own name",
        f"set aside 2 of {FOLDER}: the checkout's top level has them too",
        "set aside 1 of git's user.name: shorter than 4 characters",
        "set aside 2 of the links to Clarity's repository: cut before matching, the account"
        " read from index.html",
    ]  # by kind and count, never by name


def test_a_folder_name_matches_only_as_a_path_part_and_a_local_term_anywhere(made_up):
    """A reply saying "data" or "logs", or the shot list itself, is no hit; a path is."""
    home, local, _, _, checkout = made_up
    denied = guard.terms(home, local, checkout)
    build = load("demo_build", REPO / "tools" / "demo-video" / "build.py")
    assert guard.hits(json.dumps(build.shots_json()), denied) == []
    assert guard.hits("The data is in the logs, and the scripts in data-profile.", denied) == []
    assert guard.hits("Open ~/git/secretproject/notes or /Data", denied) == [FOLDER]
    assert guard.hits("ZORBTOWNish", denied) == [LOCAL_TERM]
    # a term typed in the local file has no length rule
    assert guard.hits("aqzb", denied) == [LOCAL_TERM]
    assert guard.hits("secretproject", denied) == []


def test_a_folder_name_matches_only_as_a_whole_path_part(made_up):
    """A path part that only starts with a folder's name is another folder: `/dataset`
    isn't `data`. A path part ends at anything but a letter, digit or _."""
    home, local, _, _, checkout = made_up
    denied = guard.terms(home, local, checkout)
    assert guard.hits("Load it from /dataset or /data_2 or /Database.", denied) == []
    for path in ("/data", "/data/x", "/data.csv", "/data-2", "(/Data)"):
        assert guard.hits(f"Load it from {path}", denied) == [FOLDER], path


def test_a_personal_term_matches_in_any_case_inside_any_word_and_names_only_its_kind(made_up):
    home, local, _, _, checkout = made_up
    denied = guard.terms(home, local, checkout)
    assert guard.hits("Signed in as JQPUBLIC.", denied) == ["the user name"]
    assert guard.hits("zorbtown and jqpublic", denied) == [LOCAL_TERM, "the user name"]
    assert guard.hits("jqpublicity", denied) == ["the user name"]
    assert guard.hits("on quill-mini2 by janet", denied) == ["git's user.name", "the hostname"]


@pytest.mark.parametrize(
    "source", ["user.name", "user.email", "ComputerName", "LocalHostName", "hostname", "user"]
)
def test_a_source_that_comes_back_empty_is_refused(made_up, monkeypatch, source):
    home, local, settings, names, checkout = made_up
    if source in settings:
        settings[source] = ""
    elif source in names:
        names[source] = " "
    elif source == "hostname":
        monkeypatch.setattr(guard.socket, "gethostname", lambda: "")
    else:
        monkeypatch.setattr(guard.getpass, "getuser", lambda: "")
    with pytest.raises(guard.Refused, match="came back empty"):
        guard.terms(home, local, checkout)


def test_a_link_key_or_any_home_but_the_shared_folder_is_a_hit_without_a_list():
    none = guard.Denied()
    assert guard.hits("http://127.0.0.1:8765/#key=abc_DEF-1", none) == ["a link key"]
    assert guard.hits("Share /Users/someone/runs/x", none) == ["a home path"]
    assert guard.hits("Share /Users/Shared/clarity-demo/root and /Users/Shared", none) == []


def test_the_check_reads_every_text_file_and_names_the_file_and_kind(tmp_path):
    (tmp_path / "voice").mkdir()
    (tmp_path / "shots.json").write_text(json.dumps({"card": "By Jqpublic"}), encoding="utf-8")
    (tmp_path / "voice" / "a.srt").write_text("1\nfine\n", encoding="utf-8")
    (tmp_path / "walkthrough.md").write_text("At /Users/someone\n", encoding="utf-8")
    (tmp_path / "frame.png").write_bytes(b"jqpublic")  # not text: frames are checked as pages
    denied = guard.Denied(anywhere={"jqpublic": "the user name"})
    got = guard.check(tmp_path, denied)
    assert got == (["shots.json: the user name", "walkthrough.md: a home path"], [])
    assert guard.check(tmp_path / "voice", denied) == ([], [])


def test_the_check_reads_a_run_s_transcript_shots_and_events(tmp_path):
    """The recorder's text files: transcript.txt, a dry pass's NNN-NAME.txt and
    .aria.yml, and events.jsonl, whose cut labels the assembler draws on cards. A file
    named to note is reported apart: Clarity's own output never reaches the video."""
    denied = guard.Denied(anywhere={"jqpublic": "the user name"})
    for name in ("transcript.txt", "001-intro.txt", "001-intro.aria.yml", "events.jsonl"):
        (tmp_path / name).write_text("Jqpublic\n", encoding="utf-8")
    failed = [
        f"{name}: the user name" for name in ("001-intro.aria.yml", "001-intro.txt", "events.jsonl")
    ]
    assert guard.check(tmp_path, denied) == (failed + ["transcript.txt: the user name"], [])
    noted = guard.check(tmp_path, denied, noted=("transcript.txt",))
    assert noted == (failed, ["transcript.txt: the user name"])


def test_the_links_to_clarity_s_own_repository_are_cut_before_matching(made_up):
    """The account in Clarity's URLs can hold a word of the user's name (git's user.name). The two
    exact repository prefixes, with the account read from the shipped index.html, are cut and
    counted; the account anywhere else still hits."""
    home, local, _, _, checkout = made_up
    page = checkout / "src" / "clarity_chat" / "web_static" / "index.html"
    base = "https://github.com/publicsonjane/clarity-chat/tree/"
    page.write_text(f'<a id="help" data-base="{base}">Help</a>\n', encoding="utf-8")
    denied = guard.terms(home, local, checkout)
    raw = "https://raw.githubusercontent.com/publicsonjane/clarity-chat"
    install = f"curl -fsSL {raw}/main/install.sh | sh"
    assert guard.hits(install, denied) == []
    assert (
        guard.hits(f"Help: {base}v1/docs and github.com/publicsonjane/clarity-chat.", denied) == []
    )
    assert denied.cut == 3
    name = ["git's user.name"]
    assert guard.hits("github.com/publicsonjane/other", denied) == name
    assert guard.hits("github.com/publicsonjane/clarity-chat-fork", denied) == name
    assert guard.hits("by publicsonjane", denied) == name
    assert guard.hits("Publicson", denied) == name
    assert any("Clarity's repository" in line for line in guard.set_aside(denied))
