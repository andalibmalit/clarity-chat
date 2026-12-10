"""The paths main() takes. Each folder is resolved once and that one path used from then on,
and the transcript and the steps are reached from local/, the QA folder's parent, one folder at
a time, without following a link. The terminal is faked, so Clarity never starts."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qa_session", REPO / "scripts" / "qa_session.py")
assert spec and spec.loader
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


class Exec(Exception):
    """Stands in for os.execve, carrying the argv Clarity would have started with."""


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Each step's checks walk the Hugging Face cache in HOME: an empty, made-up one here."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture
def qa_dir(tmp_path: Path, monkeypatch) -> Path:
    """A made-up local/qa, so main's scratch-path check passes."""
    folder = tmp_path / "local" / "qa"
    folder.mkdir(parents=True)
    monkeypatch.setattr(qa, "QA_DIR", folder)
    return folder


def outcome(call) -> object:
    """What `call` raised, or None: so a test fails on its own assertion, whatever it is."""
    try:
        call()
    except (Exception, SystemExit) as e:
        return e
    return None


def run_main(monkeypatch, *argv: str) -> object:
    monkeypatch.setattr(sys, "argv", ["qa_session.py", *argv])
    return outcome(qa.main)


@pytest.mark.parametrize(("folder", "accepted"), [("local", True), ("notes", False)])
def test_scratch_paths_go_below_the_checkout_s_local_qa(monkeypatch, folder, accepted):
    """The scratch folder is fixed in code: local/qa/, which git ignores and Clarity never
    reads. A path below the folder the drivers used before, qa in a local notes folder, is
    refused. The dry run is faked, so nothing is read or made."""
    got = []
    monkeypatch.setattr(qa, "dry_run", lambda root, argv, steps, base: got.append((root, base)))
    qa_dir = qa.REPO / folder / "qa"
    argv = ["--root", str(qa_dir / "r"), "--out", str(qa_dir / "o.txt"), "--dry-run", "--", "chat"]
    raised = run_main(monkeypatch, *argv)
    if accepted:
        assert raised is None and got == [(qa_dir / "r", qa.REPO / "local")], (raised, got)
    else:
        assert isinstance(raised, SystemExit) and raised.code == 2 and got == [], (raised, got)


def test_main_gives_one_resolved_root_to_the_check_prepare_root_clarity_and_chdir(
    qa_dir, monkeypatch
):
    """`..` after a link is the checkout's local/ by text and local/qa/local on disk.
    main checked the resolved path, then passed the text on, and only Clarity's --root and
    the chdir got the resolved one."""
    (qa_dir / "t" / "1" / "2" / "3").mkdir(parents=True)
    (qa_dir / "s").mkdir()
    (qa_dir / "s" / "a").symlink_to(qa_dir / "t" / "1" / "2" / "3")
    given = str(qa_dir / "s" / "a" / ".." / ".." / ".." / ".." / "local")
    (qa_dir / "local").mkdir()
    got: dict[str, object] = {}
    real_check = qa.check_clarity_args

    def check_clarity_args(root, argv):
        got["checked"] = root
        return real_check(root, argv)

    def execve(path, argv, env):
        raise Exec(argv)

    monkeypatch.setitem(sys.modules, "pty", types.SimpleNamespace(fork=lambda: (0, -1)))
    monkeypatch.setattr(qa, "check_clarity_args", check_clarity_args)
    monkeypatch.setattr(qa, "prepare_root", lambda path, init=False: got.update(prepared=path))
    monkeypatch.setattr(qa.os, "chdir", lambda path: got.update(chdir=Path(path)))
    monkeypatch.setattr(qa.os, "execve", execve)
    raised = run_main(monkeypatch, "--root", given, "--out", str(qa_dir / "out.txt"), "--", "chats")
    assert isinstance(raised, Exec), raised
    argv = raised.args[0]
    got["clarity"] = Path(argv[argv.index("--root") + 1])
    want = qa_dir / "local"
    assert got == {"checked": want, "prepared": want, "chdir": want, "clarity": want}


# --- the transcript -------------------------------------------------------------------


@pytest.fixture
def parent(qa_dir, monkeypatch) -> Path:
    """main() as the parent, with a root: Clarity "starts" and ends at once, nothing is
    typed and the root isn't prepared (each test sets its own prepare_root)."""
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    monkeypatch.setitem(sys.modules, "pty", types.SimpleNamespace(fork=lambda: (4242, read_fd)))
    monkeypatch.setattr(qa, "send", lambda fd, log, data: None)
    monkeypatch.setattr(qa, "wait", lambda pid: 0)
    monkeypatch.setattr(qa, "read_until_quiet", lambda fd, log, timeout, quiet=0.0: None)
    (qa_dir / "root").mkdir()
    return qa_dir / "root"


def test_a_link_planted_at_the_transcript_s_place_is_replaced_not_written_through(
    parent, qa_dir, tmp_path, monkeypatch
):
    """main checked --out, then opened it by path, following a link planted since."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"made up, not a transcript")
    out = qa_dir / "out.txt"
    out.write_bytes(b"an earlier transcript")
    monkeypatch.setattr(qa, "prepare_root", lambda path, init=False: plant(out, outside))
    got = run_main(monkeypatch, "--root", str(parent), "--out", str(out), "--", "chats")
    assert outside.read_bytes() == b"made up, not a transcript"
    assert not out.is_symlink()
    assert out.read_bytes().startswith(b"$ clarity --root "), out.read_bytes()
    assert got is None, got


def plant(at: Path, target: Path) -> None:
    """A link at `at`'s place, to `target`: a file is unlinked, a folder removed."""
    if at.is_dir():
        at.rmdir()
    else:
        at.unlink()
    at.symlink_to(target)


def test_the_transcript_s_folder_swapped_for_a_link_is_refused(
    parent, qa_dir, tmp_path, monkeypatch
):
    """`mkdir(parents=True, exist_ok=True)` and open() both follow a link at a folder."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (qa_dir / "o").mkdir()
    monkeypatch.setattr(qa, "prepare_root", lambda path, init=False: plant(qa_dir / "o", outside))
    out = qa_dir / "o" / "out.txt"
    got = run_main(monkeypatch, "--root", str(parent), "--out", str(out), "--", "chats")
    assert list(outside.iterdir()) == []
    assert isinstance(got, SystemExit) and got.code == 2, got


def test_the_transcript_s_missing_folders_are_made(parent, qa_dir, monkeypatch):
    monkeypatch.setattr(qa, "prepare_root", lambda path, init=False: None)
    out = qa_dir / "new" / "deep" / "out.txt"
    got = run_main(monkeypatch, "--root", str(parent), "--out", str(out), "--", "chats")
    assert got is None, got
    assert out.read_bytes().startswith(b"$ clarity --root "), out.read_bytes()


# --- the steps -----------------------------------------------------------------------------


def test_a_steps_file_that_is_a_link_is_refused(tmp_path):
    """--steps was read by path, following a link, so the driver read and typed a file the
    agent's sandbox may deny."""
    (tmp_path / "away.txt").write_text("made-up steps\n", encoding="utf-8")
    (tmp_path / "steps.txt").symlink_to(tmp_path / "away.txt")
    got = outcome(lambda: qa.parse_steps(tmp_path / "steps.txt", json_mode=False))
    assert isinstance(got, qa.Refused), got


@pytest.mark.skipif(not hasattr(os, "link"), reason="no hard links")
def test_a_steps_file_with_a_second_name_is_refused(tmp_path):
    """A hard link may be a file outside local/qa, as read_own refuses in qa_browser."""
    (tmp_path / "away.txt").write_text("made-up steps\n", encoding="utf-8")
    os.link(tmp_path / "away.txt", tmp_path / "steps.txt")
    got = outcome(lambda: qa.parse_steps(tmp_path / "steps.txt", json_mode=False))
    assert isinstance(got, qa.Refused), got


def test_the_steps_folder_swapped_for_a_link_after_the_check_is_refused(
    parent, qa_dir, tmp_path, monkeypatch
):
    """main reaches the steps from the QA folder one folder at a time: a link planted at a folder
    above them after the check is refused, not followed."""
    away = tmp_path / "away"
    (away / "in").mkdir(parents=True)
    (away / "in" / "steps.txt").write_text("made-up steps from outside\n", encoding="utf-8")
    (qa_dir / "st" / "in").mkdir(parents=True)
    (qa_dir / "st" / "in" / "steps.txt").write_text("hello\n", encoding="utf-8")
    real_check = qa.check_clarity_args

    def check_clarity_args(root, argv):  # after the local/qa check, before the read
        shutil.rmtree(qa_dir / "st")
        (qa_dir / "st").symlink_to(away)
        return real_check(root, argv)

    monkeypatch.setattr(qa, "check_clarity_args", check_clarity_args)
    monkeypatch.setattr(qa, "prepare_root", lambda path, init=False: None)
    out, steps = qa_dir / "out.txt", qa_dir / "st" / "in" / "steps.txt"
    argv = ["--root", str(parent), "--out", str(out), "--steps", str(steps), "--", "chats"]
    got = run_main(monkeypatch, *argv)
    assert isinstance(got, SystemExit) and got.code == 2, got
