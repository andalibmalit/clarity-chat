"""The browser QA driver's session mode: start a session once, send one step per command and
read that step's shot before choosing the next, then stop. Offline: Clarity and Chrome are
fakes, and the session runs in a thread where `--session start` would put it in the background.
The driver runs outside the agent's sandbox, so the refusals and limits of step-list mode hold
here too, and nothing in DIR/session/ is read through a link. Clarity's process is a fake too,
but its output goes through the driver's own `clarity_ui`, which takes the link from it."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import signal
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qa_browser", REPO / "scripts" / "qa_browser.py")
assert spec and spec.loader
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)
real_session = qa.qa_session()
KEY = "abcDEF_-123xyz"  # made up; the real one is secrets.token_urlsafe(32)
LINK = f"http://127.0.0.1:8765/#key={KEY}"


class FakeError(Exception):
    """Playwright's Error, for a step that fails."""


class FakePage:
    """What a session uses of a Playwright page. `#missing` matches nothing; `#noisy` logs a
    console error and a blocked request, as the real page's handlers would."""

    def __init__(self, log, world):
        self.log = log
        self.world = world
        self.done = []
        self.keyboard = self

    def goto(self, url):
        self.done.append(("goto", url))
        time.sleep(self.world.goto_s)
        if self.world.goto_fails:  # as Playwright's error names the address
            raise FakeError(f"net::ERR_CONNECTION_REFUSED at {url}")

    def wait_for_selector(self, selector, **kwargs):
        pass

    def click(self, selector):
        if selector == "#missing":
            raise FakeError(f"no element matches {selector}")
        if selector == "#swap":  # the agent swaps a folder for a link while a step runs
            self.world.swap("DIR")
        if selector == "#leaky":  # an error naming the page's address, key included
            raise FakeError(f"navigation to {LINK} was interrupted")
        if selector == "#noisy":
            self.log.error("console error: a made-up failure")
            self.log.blocked("https://example.com/")
        self.done.append(("click", selector))

    def press(self, key):
        self.done.append(("press", key))

    def reload(self):
        self.done.append(("reload", ""))

    def screenshot(self, full_page=False):
        return b"png"

    def locator(self, selector):
        return self

    def inner_text(self):
        return f"after {self.done[-1]}"

    def aria_snapshot(self):
        return '- button "Send"'

    def wait_for_timeout(self, ms):
        time.sleep(ms / 1000)


class FakeSession:
    """qa_session.py with a scratch root that needs no model; the root checks are real."""

    Refused = real_session.Refused
    Folder = real_session.Folder
    has_control = staticmethod(real_session.has_control)
    no_links = staticmethod(real_session.no_links)
    no_local_models = staticmethod(real_session.no_local_models)
    check_cache = staticmethod(real_session.check_cache)
    hub_env = staticmethod(real_session.hub_env)

    @staticmethod
    def prepare_root(root, init=False):
        root.mkdir(parents=True, exist_ok=True)


class FakeClarity:
    """`clarity --root ROOT ui`'s process: it prints what the world says, and stops on SIGINT."""

    def __init__(self, world):
        self.world = world
        self.stdout = io.StringIO(world.clarity_prints)
        self.returncode = None

    def poll(self):
        return 0 if self.world.clarity_exited else None

    def send_signal(self, signum):
        self.world.clarity_exited = True

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.world.clarity_exited = True


class Child:
    """The background process `start` spawns: here a thread running the driver's `run`."""

    def __init__(self, argv):
        self.code = None
        self.pid = 4242
        self.terminated = False
        self.thread = threading.Thread(target=self.run, args=(argv,), daemon=True)
        self.thread.start()

    def run(self, argv):
        self.code = run(argv)

    def poll(self):
        return None if self.thread.is_alive() else self.code

    def terminate(self):  # SIGTERM, which the session unwinds as it does `stop`
        self.terminated = True


class World:
    """The fakes one test shares: the spawned children, the page, and Clarity's state."""

    def __init__(self, qa_dir):
        self.root, self.out = qa_dir / "root", qa_dir / "run1"
        self.elsewhere = qa_dir.parent / "elsewhere"  # outside local/qa, and the sandbox's limits
        self.children = []
        self.page = None
        self.clarity_exited = False
        self.clarity_prints = (
            f"Clarity is at {LINK}\n(the link works until Clarity stops). Enter opens it again; "
            "Ctrl-C stops Clarity.\n"
        )
        self.clarity_env = None
        self.goto_fails = False
        self.goto_s = 0.0  # how long the first load takes

    def popen(self, argv, **kwargs):
        if Path(argv[0]).name == "clarity":
            assert argv[1:] == ["--root", str(self.root.resolve()), "ui"], argv
            self.clarity_env = kwargs.get("env")
            return FakeClarity(self)
        script, *rest = argv[1:]
        assert Path(script) == REPO / "scripts" / "qa_browser.py", argv  # only the session
        self.children.append((argv, kwargs, child := Child(rest)))
        return child

    def swap(self, which):
        """Move DIR or DIR/session elsewhere and leave a link to it in its place."""
        path = self.out if which == "DIR" else self.out / "session"
        path.rename(self.elsewhere)
        path.symlink_to(self.elsewhere, target_is_directory=True)

    @contextlib.contextmanager
    def chrome(self, log):
        self.page = FakePage(log, self)
        yield self.page

    def ended(self, within=5.0):
        for _, _, child in self.children:
            child.thread.join(within)
        return all(not child.thread.is_alive() for _, _, child in self.children)


def run(argv) -> int:
    try:
        return qa.main([str(arg) for arg in argv])
    except SystemExit as e:
        return int(e.code or 0)


@pytest.fixture
def world(tmp_path, monkeypatch):
    qa_dir = tmp_path / "qa"
    qa_dir.mkdir()
    world = World(qa_dir)
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    monkeypatch.setattr(qa, "qa_session", lambda: FakeSession)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # a Hugging Face cache of its own
    monkeypatch.setattr(qa.signal, "signal", lambda *args: None)  # the session is a thread here
    monkeypatch.setattr(qa.subprocess, "Popen", world.popen)
    monkeypatch.setattr(qa, "chrome", world.chrome)
    monkeypatch.setattr(qa, "page_error", lambda: FakeError)
    yield world
    if not world.ended(within=0):
        (world.out / "session" / "stop").touch()
        world.ended()


def start(world) -> int:
    return run(["--root", world.root, "--out", world.out, "--session", "start"])


def step(world, line) -> int:
    return run(["--out", world.out, "--session", "step", line])


def stop(world) -> int:
    return run(["--out", world.out, "--session", "stop"])


def test_start_returns_once_the_page_has_loaded_and_prints_the_first_screen(world, capsys):
    code = start(world)
    printed = capsys.readouterr().out
    assert code == 0, printed
    for ext in (".png", ".txt", ".aria.yml"):
        assert f"{world.out.resolve() / '00-start'}{ext}" in printed
        assert (world.out / f"00-start{ext}").is_file()
    argv, kwargs, _ = world.children[0]
    assert argv[-2:] == ["--session", "run"]  # the session itself, in the background
    assert kwargs["start_new_session"] is True  # not stopped with the agent's shell
    assert world.page.done == [("goto", LINK)]  # the link Clarity printed
    assert stop(world) == 0
    assert world.ended()


def test_clarity_may_run_only_the_checkout_s_llama_cpp(world, tmp_path, monkeypatch):
    """An agent can rewrite ROOT/server.toml after the driver checks it;
    the variable makes Clarity refuse any llama_cpp_dir but the checkout's, even one the
    agent's own environment names."""
    monkeypatch.setenv("CLARITY_REQUIRE_LLAMA_CPP_DIR", str(tmp_path))
    assert start(world) == 0
    want = str(REPO / "vendor" / "llama.cpp")
    assert world.clarity_env["CLARITY_REQUIRE_LLAMA_CPP_DIR"] == want
    assert stop(world) == 0


def test_a_step_runs_a_failing_step_leaves_the_session_up_and_stop_ends_it(world, capsys):
    assert start(world) == 0
    capsys.readouterr()
    assert step(world, "click #ok") == 0
    printed = capsys.readouterr().out
    assert f"{world.out.resolve() / '01-step.png'}" in printed
    assert (world.out / "01-step.txt").read_text(encoding="utf-8") == "after ('click', '#ok')"
    assert step(world, "click #missing") == 1
    printed = capsys.readouterr().out
    assert "no element matches #missing" in printed
    assert (world.out / "02-failed.png").is_file()
    assert step(world, "press Escape") == 0  # still up
    assert stop(world) == 0
    assert world.ended()
    assert world.page.done[1:] == [("click", "#ok"), ("press", "Escape")]
    transcript = (world.out / "transcript.txt").read_text(encoding="utf-8")
    assert "[qa step 1: click #ok]" in transcript and "[qa step 3: press Escape]" in transcript
    assert "#key=…" in transcript and "[qa: session ended: stopped]" in transcript


@pytest.mark.parametrize(
    "line",
    [
        "goto https://example.com",
        "eval document.title",
        "press Meta+v",
        "sleep 3600",
        "",
        "type \x9b2J",
    ],
)
def test_a_step_outside_the_language_is_refused_and_the_session_stays_up(world, capsys, line):
    assert start(world) == 0
    assert step(world, line) == 2
    assert "refused" in capsys.readouterr().out
    assert world.page.done[1:] == []  # the page wasn't touched
    assert step(world, "click #ok") == 0


def test_each_step_prints_the_console_errors_and_blocked_urls_since_the_last(world, capsys):
    assert start(world) == 0
    capsys.readouterr()
    assert step(world, "click #noisy") == 0
    printed = capsys.readouterr().out
    assert "a made-up failure" in printed and "https://example.com/" in printed
    assert step(world, "click #ok") == 0
    printed = capsys.readouterr().out
    assert "a made-up failure" not in printed and "https://example.com/" not in printed


def test_the_session_stops_after_its_idle_time(world, monkeypatch, capsys):
    monkeypatch.setattr(qa, "IDLE_S", 0.3)
    assert start(world) == 0
    assert world.ended()
    assert step(world, "click #ok") == 2
    assert "no step in 0.3 s" in capsys.readouterr().out
    assert world.page.done[1:] == []


def test_the_session_stops_when_clarity_exits(world, capsys):
    assert start(world) == 0
    world.clarity_exited = True
    assert world.ended()
    assert step(world, "click #ok") == 2
    assert "clarity ui exited" in capsys.readouterr().out


def test_a_link_planted_in_the_root_fails_the_step_and_ends_the_session(world, tmp_path, capsys):
    """Step-list mode's root check before each step: a run ends on it, and so does a session."""
    assert start(world) == 0
    assert step(world, "click #ok") == 0
    (world.root / "local").mkdir()
    (world.root / "local" / "elsewhere").symlink_to(tmp_path)
    assert step(world, "click #two") == 1
    assert "is a link" in capsys.readouterr().out
    assert world.ended()
    assert world.page.done[1:] == [("click", "#ok")]


def test_a_step_file_planted_as_a_link_is_not_read_through(world, tmp_path, capsys):
    """The session runs outside the sandbox: a link at DIR/session/01.step must not carry a
    file the sandbox denies into the page or the transcript."""
    secret = tmp_path / "secret.txt"
    secret.write_text("click #xyzzy-hidden-line\n", encoding="utf-8")
    assert start(world) == 0
    (world.out / "session" / "01.step").symlink_to(secret)
    for _ in range(50):
        if (world.out / "session" / "01.reply").exists():
            break
        time.sleep(0.1)
    reply = json.loads((world.out / "session" / "01.reply").read_text(encoding="utf-8"))
    assert reply["status"] == "refused"
    assert world.page.done[1:] == []
    assert step(world, "click #ok") == 0  # step 2: the session stays up
    assert "xyzzy" not in (world.out / "transcript.txt").read_text(encoding="utf-8")


def test_a_reply_planted_as_a_link_is_not_printed(world, tmp_path, capsys):
    """The step command also runs outside the sandbox, and prints the reply it reads."""
    secret = tmp_path / "secret.txt"
    secret.write_text('{"status": "ran", "message": "an xyzzy line"}', encoding="utf-8")
    assert start(world) == 0
    (world.out / "session" / "01.reply").symlink_to(secret)
    code = step(world, "click #ok")
    captured = capsys.readouterr()
    assert code == 2, captured
    assert "xyzzy" not in captured.out + captured.err  # not "private": macOS paths hold it


def test_start_refuses_a_dir_that_holds_a_session_before_anything_starts(world, capsys):
    (world.out / "session").mkdir(parents=True)
    assert start(world) == 2
    assert "use a new DIR" in capsys.readouterr().err
    assert world.children == []


def test_a_step_with_no_session_in_dir_is_refused(world, capsys):
    world.out.mkdir()
    assert step(world, "click #ok") == 2
    assert "holds no session" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "says"),
    [
        (["--session", "step", "click #ok", "--root", "ROOT"], "takes no --root"),
        (["--session", "step"], "needs a step"),
        (["--session", "start", "--steps", "STEPS"], "takes no --steps"),
        (["--session", "stop", "--init"], "takes no --init"),
        (["--session", "start"], "needs --root"),
    ],
)
def test_each_mode_takes_only_its_own_options(world, capsys, args, says):
    paths = {"ROOT": world.root, "STEPS": world.root.parent / "steps.txt"}
    assert run(["--out", world.out, *(paths.get(arg, arg) for arg in args)]) == 2
    assert says in capsys.readouterr().err
    assert world.children == []


def test_step_list_mode_still_runs_its_steps(world):
    """The same Clarity and Chrome as a session's; one run, no background process."""
    steps = world.root.parent / "steps.txt"
    steps.write_text("click #ok\nshot after\n", encoding="utf-8")
    assert run(["--root", world.root, "--out", world.out, "--steps", steps]) == 0
    assert world.page.done == [("goto", LINK), ("click", "#ok")]
    assert (world.out / "02-after.png").is_file()
    assert world.children == []
    assert not os.path.lexists(world.out / "session")


# --- the first page, and the link's key ----------


def test_the_redirect_file_is_never_loaded_even_when_overwritten(world, capsys):
    """Clarity writes ROOT/local/clarity-open.html, which the sandboxed agent can overwrite
    before Chrome, outside the sandbox, opens it. The driver loads the link Clarity printed
    instead, so whatever the file holds never runs."""
    (world.root / "local").mkdir(parents=True)
    planted = world.root / "local" / "clarity-open.html"
    planted.write_text("<script>/* an agent's page */</script>", encoding="utf-8")
    assert start(world) == 0, capsys.readouterr()
    assert step(world, "reload") == 0
    gotos = [url for verb, url in world.page.done if verb == "goto"]
    assert gotos == [LINK], gotos
    assert stop(world) == 0


@pytest.mark.parametrize(
    "printed",
    [
        "Clarity is at file:///elsewhere/page.html#key=abc\n",
        "Clarity is at http://127.0.0.1:8765.example.com/#key=abc\n",
        "Clarity is at http://127.0.0.1:8765/\n",  # no key: not the link Clarity prints
    ],
)
def test_a_link_that_isn_t_clarity_s_own_is_never_loaded(world, capsys, printed):
    world.clarity_prints = printed
    code = start(world)
    assert world.page is None or world.page.done == [], world.page.done
    assert code != 0
    assert world.ended()


def secret_free(world, captured) -> None:
    """The key is nowhere the agent reads: the transcript, the replies, how the session
    ended, and what the commands printed."""
    texts = {"stdout and stderr": captured.out + captured.err}
    for path in [world.out / "transcript.txt", *(world.out / "session").iterdir()]:
        texts[path.name] = path.read_text(encoding="utf-8")
    for name, text in texts.items():
        assert KEY not in text, name


def test_a_failed_step_s_error_reaches_no_reply_or_transcript_with_the_key(world, capsys):
    assert start(world) == 0
    assert step(world, "click #leaky") == 1
    assert stop(world) == 0
    assert world.ended()
    captured = capsys.readouterr()
    assert "navigation to http://127.0.0.1:8765/#key=… was interrupted" in captured.out
    secret_free(world, captured)


def test_a_failed_first_load_names_the_address_without_its_key(world, capsys):
    world.goto_fails = True
    assert start(world) == 1
    assert world.ended()
    captured = capsys.readouterr()
    assert "ERR_CONNECTION_REFUSED at http://127.0.0.1:8765/#key=…" in captured.out
    secret_free(world, captured)


def test_the_transcript_never_holds_the_key(tmp_path):
    """Every line goes through Transcript.write, Clarity's output included."""
    with (tmp_path / "transcript.txt").open("w", encoding="utf-8") as file:
        log = qa.Transcript(file)
        log.write(f"[qa: the first load failed: at {LINK} (x)]\n")
        log.error(f"page error: {LINK}")
    text = (tmp_path / "transcript.txt").read_text(encoding="utf-8")
    assert KEY not in text
    assert text.count("#key=…") == 2


# --- a folder swapped for a link --------


@pytest.mark.parametrize("which", ["DIR", "DIR/session"])
def test_a_folder_swapped_for_a_link_ends_the_session_before_its_next_step(world, which):
    """The session runs outside the sandbox and writes by path: with DIR or DIR/session
    swapped for a link, the next step's shot and reply would land wherever the link points.
    The agent can write the step file there itself, so the session must end without it."""
    assert start(world) == 0
    assert step(world, "click #ok") == 0
    world.swap(which)
    folder = world.elsewhere / "session" if which == "DIR" else world.elsewhere
    (folder / "02.step").write_text("click #two\n", encoding="utf-8")
    world.ended(within=3)
    assert world.page.done[1:] == [("click", "#ok")]
    assert not os.path.lexists(folder / "02.reply")
    assert not list(world.elsewhere.rglob("02-*"))
    assert world.ended()
    transcript = (world.out / "transcript.txt").read_text(encoding="utf-8")
    assert "was moved or replaced by a link" in transcript


def test_a_dir_swapped_during_a_step_list_stops_the_run_before_the_next_step(world):
    steps = world.root.parent / "steps.txt"
    steps.write_text("click #swap\nclick #two\nshot after\n", encoding="utf-8")
    code = run(["--root", world.root, "--out", world.out, "--steps", steps])
    assert world.page.done == [("goto", LINK), ("click", "#swap")]
    assert not list(world.elsewhere.glob("0[23]-*"))
    assert code == 1


# --- a stop signal at any point still ends cleanly ------


@pytest.fixture
def handlers(monkeypatch):
    """The signal handlers the driver installs. As with the real call, only the main
    thread can install one: the session runs as a thread here."""
    installed = {}

    def install(signum, handler):
        if threading.current_thread() is threading.main_thread():
            installed[signum] = handler

    monkeypatch.setattr(qa.signal, "signal", install)
    return installed


def signal_now(handlers, seen):
    """SIGTERM lands here: what is installed runs, as the process would; with no handler
    the process would die on the spot, its `finally` skipped."""
    handler = handlers.get(signal.SIGTERM)
    seen.append(handler)
    if callable(handler):
        handler(signal.SIGTERM, None)


def test_a_start_stopped_by_a_signal_stops_its_session(world, monkeypatch, handlers):
    """Bash's 120 s timeout sends SIGTERM; with no handler, `start` died without its
    cleanup and left the session running to its idle limit, unseen from the sandbox."""
    seen = []

    def waits(folder, names, wait_s, alive=lambda: True):
        signal_now(handlers, seen)
        return None

    monkeypatch.setattr(qa, "await_files", waits)
    code = start(world)
    _, _, child = world.children[0]
    assert seen == [qa.stop]
    assert (code, child.terminated) == (128 + signal.SIGTERM, True)
    assert os.path.lexists(world.out / "session" / "stop")


def test_a_session_stopped_by_a_signal_while_it_prepares_says_how_it_ended(
    world, monkeypatch, handlers
):
    """A SIGTERM before Clarity started killed the session with no `ended`, so a later
    `step` waited its full 150 s for a reply."""
    seen = []

    def prepare_root(root, init=False):
        signal_now(handlers, seen)
        if not callable(handlers.get(signal.SIGTERM)):  # the process is gone; end it here
            raise FakeSession.Refused("made up: no handler, so the process died here")

    monkeypatch.setattr(FakeSession, "prepare_root", staticmethod(prepare_root))
    (world.out / "session").mkdir(parents=True)
    stopped = None
    try:
        qa.run_session(world.root, world.out, False)
    except SystemExit as e:
        stopped = e.code
    assert (seen, stopped) == ([qa.stop], 128 + signal.SIGTERM)
    ended = json.loads((world.out / "session" / qa.ENDED).read_text(encoding="utf-8"))
    assert ended["reason"].startswith("it stopped on an error or a signal")


# --- a session's upper limits ----------------------


def test_a_session_ends_at_its_time_limit_however_often_it_gets_steps(world, monkeypatch, capsys):
    """Each step resets the idle clock, and a sandboxed command can't see or stop the
    detached session, so it needs a limit of its own: 2 hours, here 1 s."""
    monkeypatch.setattr(qa, "SESSION_S", 1.0, raising=False)
    assert start(world) == 0
    began = time.monotonic()
    for _ in range(30):  # a step every 0.2 s for up to 6 s
        if (code := step(world, "press Escape")) != 0:
            break
        time.sleep(0.2)
    printed = capsys.readouterr().out
    assert "time limit" in printed, printed[-300:]
    assert code in (1, 2) and time.monotonic() - began < 4
    assert world.ended()


def test_a_session_ends_after_its_step_limit(world, monkeypatch, capsys):
    """500 steps, here 3; a refused step counts too. The last step's reply says so."""
    monkeypatch.setattr(qa, "MAX_STEPS", 3, raising=False)
    assert start(world) == 0
    assert step(world, "press Escape") == 0
    assert step(world, "goto https://example.com") == 2
    capsys.readouterr()
    assert step(world, "press Escape") == 0
    printed = capsys.readouterr().out
    assert "the session has ended: it reached its limit of 3 steps" in printed, printed
    assert world.ended()
    assert step(world, "press Escape") == 2
    assert world.page.done[1:] == [("press", "Escape")] * 2


# --- a failed start stops its session ---------------


def no_first_screen(world, monkeypatch):
    monkeypatch.setattr(qa, "START_S", 0.3)
    world.goto_s = 1.0


def unreadable_reply(world, monkeypatch):
    def refused(folder, names, wait_s, alive=lambda: True):
        raise qa.Refused(f"{folder.path / names[-1]} isn't a session's reply")  # made up

    monkeypatch.setattr(qa, "await_files", refused)


def first_load_fails(world, monkeypatch):
    world.goto_fails = True


@pytest.mark.parametrize("fail", [no_first_screen, unreadable_reply, first_load_fails])
def test_a_failed_start_stops_its_session(world, monkeypatch, fail):
    """The session is detached and a sandboxed command can't see or signal it, so a start
    that fails (its own time limit, a reply it can't read, a failed first load) must stop
    the session itself: it writes `stop` and sends SIGTERM."""
    fail(world, monkeypatch)
    assert start(world) != 0
    _, _, child = world.children[0]
    assert os.path.lexists(world.out / "session" / "stop")
    assert child.terminated
    assert world.ended()
