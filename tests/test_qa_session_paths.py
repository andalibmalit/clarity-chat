"""Driver batch 3 (notes/research/reviews/v048-driver-safety-read-3.md): the paths main()
takes. Each folder is resolved once and that one path used from then on (M2), and the
transcript and the steps are reached from notes/ one folder at a time, without following a
link (M3, and the --steps read). The terminal is faked, so Clarity never starts."""

from __future__ import annotations

import importlib.util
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


@pytest.fixture
def qa_dir(tmp_path: Path, monkeypatch) -> Path:
    """A made-up notes/qa, so main's scratch-path check passes."""
    folder = tmp_path / "notes" / "qa"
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


def test_main_gives_one_resolved_root_to_the_check_prepare_root_clarity_and_chdir(
    qa_dir, monkeypatch
):
    """M2: `..` after a link is the checkout's local/ by text and notes/qa/local on disk.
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
