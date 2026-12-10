"""The browser QA driver's checks: its steps are parsed and refused before anything runs,
and its paths must be scratch paths (it runs outside the agent's sandbox). Playwright isn't
needed here; the driver imports it only to drive."""

from __future__ import annotations

import importlib.util
import io
import os
import signal
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qa_browser", REPO / "scripts" / "qa_browser.py")
assert spec and spec.loader
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


def steps(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "steps.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def opened(path: Path):
    """DIR as the driver holds it: opened once, a Folder."""
    return qa.qa_session().Folder.open(path)


def test_ordinary_steps_parse_as_verb_and_argument(tmp_path):
    parsed = qa.parse_steps(
        steps(
            tmp_path,
            "# start a chat",
            "click [data-profile=smol-chat]",
            "wait #thread .intro",
            "fill #message :: Hello :: there",
            "press Shift+Enter",
            "type more",
            "gone #stop",
            "sleep 1.5",
            "shot after-reply",
            "reload",
            "width 720",
            "height 364",
        )
    )
    assert parsed[0] == ("click", "[data-profile=smol-chat]")
    assert ("fill", "#message :: Hello :: there") in parsed and ("reload", "") in parsed
    assert parsed[-1] == ("height", "364") and len(parsed) == 11


@pytest.mark.parametrize(
    "line",
    [
        "goto https://example.com",  # no other address
        "eval document.title",  # no script in the page
        "click",
        "fill #message Hello",
        "press Enter; rm",  # a key name only, so nothing after it
        "shot ../../elsewhere",
        "sleep forever",
        "width wide",
        "height tall",
        "height",
        "width 0",  # Chrome would keep its own size without saying so
        "height 4001",
        "reload now",
    ],
)
def test_steps_outside_the_list_are_refused(tmp_path, line):
    with pytest.raises(qa.Refused):
        qa.parse_steps(steps(tmp_path, line))


@pytest.mark.parametrize(
    "line",
    [
        "press Meta+v",  # would paste the real clipboard into the page
        "press Control+v",
        "press Alt+x",
        "press Meta+a",
        "sleep 3600",  # holds the port until someone kills the driver
    ],
)
def test_chords_that_reach_the_clipboard_and_long_sleeps_are_refused(tmp_path, line):
    with pytest.raises(qa.Refused):
        qa.parse_steps(steps(tmp_path, line))


class FakePage:
    """What run_step uses of a Playwright page. Like Playwright, a screenshot given a path
    writes it in this process, following a link."""

    def __init__(self):
        self.fills = []
        self.viewport_size = {"width": 1280, "height": 900}

    def set_viewport_size(self, size):
        self.viewport_size = dict(size)

    def fill(self, selector, text):
        self.fills.append((selector, text))

    def screenshot(self, path=None, full_page=False):
        if path is not None:
            Path(path).write_bytes(b"png")
        return b"png"

    def locator(self, selector):
        return self

    def inner_text(self):
        return "the page's text"

    def aria_snapshot(self):
        return '- button "Send"'


def test_fill_can_empty_a_box(tmp_path):
    try:
        parsed = qa.parse_steps(
            steps(tmp_path, "fill #set-temperature :: ", "fill #set-top_p ::", "fill #m :: a :: b")
        )
    except qa.Refused as e:  # what the driver does
        parsed = [("refused", str(e))]
    page = FakePage()
    for verb, arg in parsed:
        if verb == "fill":
            qa.run_step(page, verb, arg, tmp_path, 1)
    assert page.fills == [("#set-temperature", ""), ("#set-top_p", ""), ("#m", "a :: b")], parsed


@pytest.mark.parametrize("name", ["01-a.png", "01-a.txt"])
def test_a_shot_never_writes_through_a_link_planted_in_dir(tmp_path, name):
    out = tmp_path / "run"
    out.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    (out / name).symlink_to(outside)
    with opened(out) as folder, pytest.raises(FileExistsError):
        qa.run_step(FakePage(), "shot", "a", folder, 1)
    assert outside.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(
    ("during", "kept"),
    [("screenshot", []), ("inner_text", ["01-a.png"]), ("aria_snapshot", ["01-a.png", "01-a.txt"])],
)
def test_a_dir_swapped_during_a_shot_gets_none_of_the_files_after(tmp_path, during, kept):
    """DIR is checked before each step, but a shot comes up to 150 s later; if DIR is swapped
    for a link meanwhile, the shot's files must not go wherever it leads. A file written
    before the swap moved with the folder; none goes through the link."""
    out, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    out.mkdir()

    def swap():
        out.rename(elsewhere)
        out.symlink_to(elsewhere, target_is_directory=True)

    class Swapping(FakePage):
        def __getattribute__(self, name):
            if name == during:
                swap()
            return super().__getattribute__(name)

    refused = None
    try:
        with opened(out) as folder:
            qa.shot(Swapping(), folder, "01-a")
    except qa.Refused as e:
        refused = e
    assert sorted(p.name for p in elsewhere.iterdir()) == kept
    assert refused is not None and "moved or replaced by a link" in str(refused)


class MadeUpPageError(Exception):
    """Stands in for Playwright's error: offline tests run where Playwright isn't installed."""


def test_a_failure_shot_into_a_moved_dir_is_skipped_and_said(tmp_path, monkeypatch):
    # `failed` names page_error() in its except clause, which imports Playwright; CI's offline
    # job has none, so pin that and stand the error in.
    for name in ("playwright", "playwright.sync_api"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(qa, "page_error", lambda: MadeUpPageError)
    out, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    out.mkdir()
    folder = opened(out)
    out.rename(elsewhere)
    out.symlink_to(elsewhere, target_is_directory=True)
    with folder, (tmp_path / "transcript.txt").open("w", encoding="utf-8") as file:
        got = qa.failed(FakePage(), folder, qa.Transcript(file), 1, RuntimeError("made up"))
    assert (got, list(elsewhere.iterdir())) == ([], [])
    assert "no failure screenshot" in (tmp_path / "transcript.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_stop_signal_during_clarity_s_cleanup_doesn_t_cut_it_short(tmp_path, monkeypatch, name):
    """`start`'s SIGTERM, or a second signal in step-list mode, landing while the driver waits
    for Clarity to stop doesn't raise there; if it did, the kill fallback would be skipped and
    Clarity and llama-server would stay up, unseen from the sandbox. Ctrl-C too, whose
    handler, Python's own, raises KeyboardInterrupt."""
    handlers: dict[int, object] = {signal.SIGINT: signal.default_int_handler}
    monkeypatch.setattr(
        qa.signal, "signal", lambda signum, handler: handlers.update({signum: handler})
    )
    qa.stop_on_signals()  # as the session and step-list mode do first

    class Clarity:
        stdout = io.StringIO(f"Clarity is at {qa.CLARITY}#key=made-up\n")
        returncode = None

        def send_signal(self, signum):
            pass

        def wait(self, timeout=None):
            handler = handlers[getattr(signal, name)]
            if callable(handler):  # the signal lands now
                handler(getattr(signal, name), None)
            self.returncode = 0
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(qa.subprocess, "Popen", lambda *args, **kwargs: Clarity())
    path = tmp_path / "transcript.txt"
    stopped = None
    try:
        with path.open("w", encoding="utf-8") as file, qa.clarity_ui(tmp_path, qa.Transcript(file)):
            pass
    except (SystemExit, KeyboardInterrupt) as e:
        stopped = e
    assert stopped is None, repr(stopped)
    assert "[qa: clarity ui exited with status 0]" in path.read_text(encoding="utf-8")


def test_a_stop_signal_just_after_the_session_starts_still_stops_it(tmp_path, monkeypatch):
    """start_session starts the session, then enters the `try` whose `finally` stops it. A
    signal in between, here as run.log closes, mustn't leave the detached session running,
    unseen from the sandbox."""
    stopped: list[str] = []

    class Session:
        def terminate(self):
            stopped.append("terminated")

        def poll(self):
            return None

    real_create = qa.create

    def create(folder, name, mode):
        opened = real_create(folder, name, mode)
        if name != "run.log":
            return opened

        class SignalOnClose:
            def __enter__(self):
                return opened

            def __exit__(self, *exc):
                opened.close()
                raise SystemExit(143)  # what stop() raises for SIGTERM

        return SignalOnClose()

    monkeypatch.setattr(qa, "QA_DIR", tmp_path / "qa")
    monkeypatch.setattr(qa, "stop_on_signals", lambda: None)
    monkeypatch.setattr(qa, "create", create)
    monkeypatch.setattr(qa.subprocess, "Popen", lambda *args, **kwargs: Session())
    try:
        qa.start_session(tmp_path / "qa" / "root", tmp_path / "qa" / "out", init=False)
    except SystemExit:
        pass
    assert stopped == ["terminated"]


def started(*args, **kwargs):
    raise AssertionError("clarity ui started")


class FakeSession:
    """qa_session.py with a scratch root that needs no model; the steps are read for real."""

    Refused = qa.qa_session().Refused
    Folder = qa.qa_session().Folder
    has_control = staticmethod(qa.qa_session().has_control)

    @staticmethod
    def prepare_root(root, init=False):
        root.mkdir(parents=True, exist_ok=True)


@pytest.mark.parametrize("planted", ["link", "dangling link", "an earlier run"])
def test_dir_holding_a_link_or_a_run_is_refused_before_clarity_starts(
    tmp_path, monkeypatch, planted
):
    qa_dir = tmp_path / "qa"
    out = qa_dir / "run1"
    out.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    if planted == "link":
        outside.write_text("keep", encoding="utf-8")
    if planted == "an earlier run":
        (out / "transcript.txt").write_text("the earlier run", encoding="utf-8")
    else:
        (out / "transcript.txt").symlink_to(outside)
    path = steps(qa_dir, "reload")

    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "qa_session", lambda: FakeSession)
    monkeypatch.setattr(qa.subprocess, "Popen", started)
    argv = ["qa_browser.py", "--root", str(qa_dir / "root"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--steps", str(path)])
    with pytest.raises(SystemExit) as caught:
        qa.main()
    assert caught.value.code == 2
    if planted == "link":
        assert outside.read_text(encoding="utf-8") == "keep"
    if planted == "dangling link":
        assert not outside.exists()


@pytest.mark.parametrize(("folder", "accepted"), [("local", True), ("notes", False)])
def test_scratch_paths_go_below_the_checkout_s_local_qa(monkeypatch, folder, accepted):
    """The scratch folder is fixed in code: local/qa/, which git ignores and Clarity never
    reads. A path below the folder the drivers used before, qa in a local notes folder, is
    refused. The dry run is faked, so nothing is read or made."""
    got = []
    monkeypatch.setattr(qa, "dry_run", lambda steps, root, base: got.append((root, base)) or 0)
    qa_dir = qa.REPO / folder / "qa"
    argv = ["--root", qa_dir / "r", "--out", qa_dir / "o", "--steps", qa_dir / "s.txt"]
    try:
        code = qa.main([*map(str, argv), "--dry-run"])
    except SystemExit as e:
        code = f"exit {e.code}"
    if accepted:
        assert code == 0 and got == [(qa_dir / "r", qa.REPO / "local")], (code, got)
    else:
        assert code == "exit 2" and got == [], (code, got)


@pytest.mark.parametrize("which", ["--root", "--out", "--steps"])
def test_each_path_must_be_below_the_qa_folder(tmp_path, monkeypatch, which):
    qa_dir = tmp_path / "qa"
    qa_dir.mkdir()
    paths = {"--root": qa_dir / "root", "--out": qa_dir / "out", "--steps": steps(qa_dir, "reload")}
    paths[which] = qa_dir if which == "--root" else tmp_path / "elsewhere"
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "qa_session", lambda: FakeSession)
    monkeypatch.setattr(qa.subprocess, "Popen", started)
    monkeypatch.setattr(
        sys, "argv", ["qa_browser.py", *(str(x) for kv in paths.items() for x in kv)]
    )
    with pytest.raises(SystemExit) as caught:
        qa.main()
    assert caught.value.code == 2


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("http://127.0.0.1:8765/", True),
        ("http://127.0.0.1:8765/events", True),
        ("data:text/plain,x", True),
        ("blob:http://127.0.0.1:8765/3f2a", True),  # a Download's file
        ("about:blank", True),
        # A file the agent wrote, run outside the sandbox.
        ("file:///tmp/clarity-open.html", False),
        ("file:///Users/someone/.ssh/", False),
        ("javascript:alert(1)", False),
        ("ftp://127.0.0.1:8765/", False),
        ("https://github.com/andalibmalit/clarity-chat/tree/main/docs", False),
        ("http://127.0.0.1:8080/", False),
        ("http://127.0.0.1:8765.example.com/", False),
        ("http://localhost:8765/", False),
    ],
)
def test_the_browser_reaches_only_clarity(url, ok):
    assert qa.allowed(url) is ok


def test_a_sleep_lets_the_page_s_requests_through(tmp_path, monkeypatch):
    """The driver routes every request through a handler that runs in Playwright's own loop.
    time.sleep would stop that loop, so every request the page made during a sleep would
    wait for the next step, and redraws would land after the next click (Details would open
    the reply that was last before the redraw). A sleep waits in Playwright, which keeps
    serving the requests."""
    waited: list[float] = []
    page = FakePage()
    page.wait_for_timeout = waited.append  # ty: ignore[unresolved-attribute]
    import time

    monkeypatch.setattr(time, "sleep", lambda seconds: waited.append(-seconds))
    qa.run_step(page, "sleep", "2.5", tmp_path, 1)
    assert waited == [2500]


@pytest.mark.parametrize(
    "planted", ["local/models.toml", "local/models.lock", "a link", "a link in the cache"]
)
def test_a_file_planted_during_a_run_refuses_the_next_step(tmp_path, monkeypatch, planted):
    """Clarity reads the lock afresh at each model start and each time the picker opens, so
    before each step the root is checked again, as qa_session.py does before typing one. Step
    1 runs; something is planted meanwhile; step 2 is refused before the page is touched.
    The Hugging Face cache too: Clarity loads a tokenizer from it at a model start."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # a made-up cache
    root = tmp_path / "root"
    root.mkdir()
    page = FakePage()
    qa.run_step(page, "fill", "#m :: one", tmp_path, 1, root=root)
    (root / "local").mkdir()
    if planted == "a link in the cache":
        snapshot = (
            tmp_path / "home/.cache/huggingface/hub/models--made-up--x/snapshots" / ("e" * 40)
        )
        snapshot.mkdir(parents=True)
        (snapshot / "chat_template.jinja").symlink_to(tmp_path / "root" / "local")
    elif planted == "a link":
        try:
            (root / "local" / "elsewhere").symlink_to(tmp_path)
        except OSError:
            pytest.skip("symlinks need privileges on Windows")
    else:
        (root / planted).write_text("", encoding="utf-8")
    with pytest.raises(qa.Refused):
        qa.run_step(page, "fill", "#m :: two", tmp_path, 2, root=root)
    assert page.fills == [("#m", "one")]


def test_width_and_height_each_keep_the_other(tmp_path):
    """A short window at a narrow width takes two steps, in either order."""
    page = FakePage()
    sizes = []
    for verb, arg in (("height", "364"), ("width", "390"), ("height", "257")):
        qa.run_step(page, verb, arg, tmp_path, 1)
        sizes.append((page.viewport_size["width"], page.viewport_size["height"]))
    assert sizes == [(1280, 364), (390, 364), (390, 257)]


def test_the_driver_s_constants_match_what_they_copy():
    """The address, the longest step line and the longest wait, each from the code it
    follows: Clarity's port, qa_session.py's limit and server.toml's model start."""
    from clarity_chat import web
    from clarity_chat.profiles import load_server_config

    assert qa.CLARITY == f"http://127.0.0.1:{web.PORT}/"
    assert qa.LINE_MAX == qa.qa_session().STEP_MAX_BYTES
    assert qa.WAIT_MS / 1000 >= load_server_config(REPO).startup_timeout_s


@pytest.mark.parametrize("planted", ["link", "second name"])
def test_a_steps_file_at_a_link_or_with_a_second_name_is_refused(tmp_path, planted):
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("reload\n", encoding="utf-8")
    path = tmp_path / "qa" / "steps.txt"
    path.parent.mkdir()
    if planted == "link":
        path.symlink_to(elsewhere)
    else:
        os.link(elsewhere, path)
    with pytest.raises(qa.Refused):
        qa.parse_steps(path)


def linked_steps(tmp_path: Path) -> Path:
    """A steps file whose folder, qa/briefs, is a link to a folder outside qa/."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "steps.txt").write_text("reload\n", encoding="utf-8")
    (tmp_path / "qa").mkdir()
    (tmp_path / "qa" / "briefs").symlink_to(outside, target_is_directory=True)
    return tmp_path / "qa" / "briefs" / "steps.txt"


def test_the_steps_are_not_read_through_a_link_at_their_folder(tmp_path):
    with pytest.raises(qa.Refused):
        qa.parse_steps(linked_steps(tmp_path), tmp_path)


def test_a_dry_run_does_not_read_the_steps_through_a_link_at_their_folder(tmp_path, capsys):
    code = qa.dry_run(linked_steps(tmp_path), tmp_path)
    out = capsys.readouterr().out
    assert "allowed" not in out
    assert code == 2


def test_with_a_base_the_steps_are_not_read_through_a_link_above_their_folder(tmp_path, capsys):
    outside = tmp_path / "outside"
    (outside / "briefs").mkdir(parents=True)
    (outside / "briefs" / "steps.txt").write_text("reload\n", encoding="utf-8")
    (tmp_path / "qa").mkdir()
    (tmp_path / "qa" / "link").symlink_to(outside, target_is_directory=True)
    path = tmp_path / "qa" / "link" / "briefs" / "steps.txt"
    with pytest.raises(qa.Refused):
        qa.parse_steps(path, tmp_path, tmp_path)
    assert qa.dry_run(path, tmp_path, tmp_path) == 2
    assert "allowed" not in capsys.readouterr().out


@pytest.mark.parametrize("dry", [False, True])
def test_a_run_reaches_the_steps_from_the_checkout(tmp_path, monkeypatch, dry):
    qa_dir = tmp_path / "qa"
    path = steps(qa_dir / "briefs", "reload")
    given = []
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "run_steps", lambda *a: given.append(a[-1]) or 0)
    monkeypatch.setattr(qa, "dry_run", lambda *a: given.append(a[-1]) or 0)
    argv = ["--root", qa_dir / "root", "--out", qa_dir / "out", "--steps", path]
    assert qa.main([*map(str, argv), *(["--dry-run"] if dry else [])]) == 0
    assert given == [tmp_path]


@pytest.mark.parametrize("mode", [["--dry-run"], [], ["--session", "start"]])
def test_a_link_at_the_scratch_folder_itself_is_not_followed(tmp_path, monkeypatch, capsys, mode):
    """Every path through the link resolves below its target, so the check compares against
    the scratch folder as named, as qa_session.py does."""
    elsewhere = tmp_path / "elsewhere"
    steps(elsewhere, "made-up line one", "made-up line two")
    qa_dir = tmp_path / "qa"
    qa_dir.symlink_to(elsewhere)
    called = []
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "run_steps", lambda *a: called.append("run") or 0)
    monkeypatch.setattr(qa, "start_session", lambda *a: called.append("start") or 0)
    argv = ["--root", qa_dir / "root", "--out", qa_dir / "out"]
    argv += [] if mode == ["--session", "start"] else ["--steps", qa_dir / "steps.txt"]
    with pytest.raises(SystemExit) as caught:
        qa.main([*map(str, argv), *mode])
    assert caught.value.code == 2
    assert "made-up" not in "".join(capsys.readouterr())
    assert called == []
    assert sorted(p.name for p in elsewhere.iterdir()) == ["steps.txt"]


def test_a_session_start_through_a_link_at_the_scratch_folder_writes_nothing_there(
    tmp_path, monkeypatch
):
    """start_session makes DIR/session/ and its run.log before the session can refuse the
    root, so main must refuse first."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    qa_dir = tmp_path / "qa"
    qa_dir.symlink_to(elsewhere)
    started = []

    def popen(*args, **kwargs):
        started.append(args)
        raise qa.Refused("a stand-in: nothing starts here")

    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "stop_on_signals", lambda: None)
    monkeypatch.setattr(qa.subprocess, "Popen", popen)
    argv = ["--root", qa_dir / "root", "--out", qa_dir / "out", "--session", "start"]
    with pytest.raises(SystemExit) as caught:
        qa.main([str(a) for a in argv])
    assert caught.value.code == 2
    assert sorted(str(p.relative_to(elsewhere)) for p in elsewhere.rglob("*")) == []
    assert started == []


@pytest.mark.parametrize("mode", ["start", "step", "stop"])
def test_a_folder_above_dir_swapped_for_a_link_after_the_check_isnt_followed(
    tmp_path, monkeypatch, capsys, mode
):
    """main checks DIR, then the command works in it. A folder above DIR swapped for a link
    in between mustn't carry the command's reads and writes to the link's target. Here the
    swap lands just after the check; a real one races it."""
    qa_dir, elsewhere = tmp_path / "qa", tmp_path / "elsewhere"
    above, out = qa_dir / "a", qa_dir / "a" / "run1"
    above.mkdir(parents=True)
    if mode != "start":  # a session in DIR, and an ended one in the link's target
        (out / "session").mkdir(parents=True)
        (elsewhere / "run1" / "session").mkdir(parents=True)
        ended = '{"reason": "made-up outside reason", "refused": false}'
        (elsewhere / "run1" / "session" / "ended").write_text(ended, encoding="utf-8")
    elsewhere.mkdir(exist_ok=True)
    before = sorted(str(p.relative_to(elsewhere)) for p in elsewhere.rglob("*"))
    checked, real = out.resolve(), Path.is_relative_to

    def swap_after_the_check(self, other):
        result = real(self, other)
        if self == checked and not above.is_symlink():
            above.rename(tmp_path / "moved")
            above.symlink_to(elsewhere, target_is_directory=True)
        return result

    def popen(*args, **kwargs):
        raise qa.Refused("a stand-in: nothing starts here")

    monkeypatch.setattr(Path, "is_relative_to", swap_after_the_check)
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "stop_on_signals", lambda: None)
    monkeypatch.setattr(qa.subprocess, "Popen", popen)
    argv = ["--out", out, "--session", mode]
    argv += ["--root", qa_dir / "root"] if mode == "start" else []
    argv += ["click #ok"] if mode == "step" else []
    try:
        code = qa.main([str(a) for a in argv])
    except SystemExit as e:
        code = e.code
    assert above.is_symlink()  # the swap happened
    assert sorted(str(p.relative_to(elsewhere)) for p in elsewhere.rglob("*")) == before
    assert "made-up outside reason" not in "".join(capsys.readouterr())
    assert code == 2


def test_an_os_error_in_a_command_is_said_without_a_traceback(tmp_path, monkeypatch, capsys):
    """A folder that changes under a command can raise an OSError anywhere in it."""
    qa_dir = tmp_path / "qa"
    (qa_dir / "run1" / "session").mkdir(parents=True)

    def send_step(*args):
        raise FileNotFoundError(2, "made up: the folder went away", "session")

    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "send_step", send_step)
    try:
        code = qa.main(["--out", str(qa_dir / "run1"), "--session", "step", "click #ok"])
    except OSError as e:
        code = e
    assert code == 1
    assert "made up: the folder went away" in capsys.readouterr().err


def test_a_run_reads_the_steps_at_their_own_name_not_a_link_s_target(tmp_path, monkeypatch):
    qa_dir = tmp_path / "qa"
    (qa_dir / "briefs").mkdir(parents=True)
    (qa_dir / "briefs" / "real.txt").write_text("reload\n", encoding="utf-8")
    (qa_dir / "briefs" / "steps.txt").symlink_to(qa_dir / "briefs" / "real.txt")
    given = []
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "run_steps", lambda root, out, path, *rest: given.append(path) or 0)
    argv = [
        "--root",
        qa_dir / "root",
        "--out",
        qa_dir / "out",
        "--steps",
        qa_dir / "briefs" / "steps.txt",
    ]
    assert qa.main([str(a) for a in argv]) == 0
    assert [path.name for path in given] == ["steps.txt"]


def test_a_dry_run_gives_each_step_its_verdict(tmp_path, capsys):
    root = tmp_path / "qa" / "root"
    root.mkdir(parents=True)
    (root / "brief.txt").write_text("Made-up text.", encoding="utf-8")
    lines = ["# a comment", "", "click text=Send", "press Meta+v", "upload input :: brief.txt"]
    path = steps(tmp_path / "qa", *lines, "upload input :: ../x.txt", "sleep 3600", "shot one")
    dry_run = getattr(qa, "dry_run", lambda *a: None)
    assert dry_run(path, root) == 2
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out[:-1]] == [
        *("allowed", "refused", "allowed", "refused", "refused", "allowed")
    ]
    assert out[0] == f"allowed  {path}:3  click text=Send"
    assert out[1].startswith(f"refused  {path}:4: press takes a key name")
    assert out[3].startswith(f"refused  {path}:6: upload takes a file in the scratch root")
    assert out[-1] == "Refused: 3 of 6 steps; nothing was started."


def test_a_dry_run_shows_a_control_character_escaped(tmp_path, capsys):
    path = steps(tmp_path, "type a\x1b[2Jb")
    getattr(qa, "dry_run", lambda *a: None)(path, tmp_path)
    out = capsys.readouterr().out
    assert "\x1b" not in out and out.startswith(f"refused  {path}:1: ")


@pytest.mark.parametrize("line", ["type a\x1b[2Jb", "fill #message :: a\x07b", "type a\x9b2Jb"])
def test_a_step_list_refuses_a_control_character_as_a_session_step_does(tmp_path, line):
    """A run types the step and writes it to the transcript, so an escape sequence there
    would reach a terminal."""
    with pytest.raises(qa.Refused, match="control character"):
        qa.parse_steps(steps(tmp_path, line))


def test_dry_run_takes_a_run_s_command_line_and_starts_nothing(tmp_path, monkeypatch, capsys):
    qa_dir = tmp_path / "qa"
    path = steps(qa_dir / "briefs", "reload")
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "run_steps", lambda *a: pytest.fail("a dry run starts nothing"))
    argv = ["--root", qa_dir / "root", "--out", qa_dir / "out", "--steps", path, "--init"]
    try:
        code = qa.main([*map(str, argv), "--dry-run"])
    except SystemExit as e:
        code = f"exit {e.code}"
    assert code == 0
    assert capsys.readouterr().out.splitlines()[-1] == "Refused: 0 of 1 steps; nothing was started."
    assert sorted(p.name for p in qa_dir.iterdir()) == ["briefs"]


def test_dry_run_judges_a_run_s_steps_not_a_session(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qa, "QA_DIR", tmp_path / "qa")
    argv = ["--root", tmp_path / "qa" / "root", "--out", tmp_path / "qa" / "out"]
    with pytest.raises(SystemExit) as caught:
        qa.main([*map(str, argv), "--session", "start", "--dry-run"])
    assert caught.value.code == 2
    assert "--session start takes no --dry-run" in capsys.readouterr().err
