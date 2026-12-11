"""Drive Clarity's web interface in a real browser for a QA pass, and save what it showed.

    uv run --project REPO --group browser python REPO/scripts/qa_browser.py \
        --root ROOT --out DIR --steps STEPS [--init] [--dry-run]
    ... qa_browser.py --root ROOT --out DIR --session start [--init]
    ... qa_browser.py --out DIR --session step 'STEP'
    ... qa_browser.py --out DIR --session stop

Prepares ROOT as qa_session.py does (a scratch project that loads only SmolLM2, bge-m3,
and Gemma 4 E4B and gpt-oss-20b if this checkout has fetched them; refused if it holds
local/models.toml or local/models.lock, or a link; checked again before each step, since
Clarity reads the root while it runs), starts `clarity --root ROOT ui` with no browser of
its own, opens its link in Chrome through Playwright, and runs STEPS, one per line.
SELECTOR is a Playwright selector: CSS, or `text=Regenerate` and
`role=button[name="Copy"]` (none of its engines runs script).
Chrome loads the link Clarity printed, and only if it is Clarity's own address with a key;
never the redirect file Clarity writes, which the agent could overwrite first.

    click SELECTOR          click the element (the rest of the line)
    fill SELECTOR :: TEXT   put TEXT in a text box; `fill SELECTOR ::` empties it
    upload SELECTOR :: FILE give a file input FILE, a file in the scratch root (relative
                            to it, or absolute) under 50 MiB, as choosing it in the picker
                            would; the driver reads it and gives the page its bytes
    type TEXT               type at the focus
    press KEY               press a key, or Shift with one: Enter, Escape, Tab, Shift+Tab,
                            Shift+Enter, Space, ArrowRight, Home (no Meta, Control or Alt,
                            so no paste from the clipboard)
    wait SELECTOR           wait until it's visible (a model start or a reply: up to 5 min)
    gone SELECTOR           wait until it's hidden or removed (up to 5 min)
    sleep SECONDS           wait that long, up to 60
    shot NAME               save DIR/NN-NAME.png, the page's text as DIR/NN-NAME.txt, and its
                            accessibility tree (roles, names, values, states) as
                            DIR/NN-NAME.aria.yml
    reload                  load the page again
    width PIXELS            resize the window to that width, keeping its height
    height PIXELS           resize the window to that height, keeping its width;
                            each side is 100 to 4000 pixels

Lines starting with `#` are skipped. `--dry-run` judges each line of STEPS as a run would,
prints each one's verdict, with what to do instead of a refused one, and starts nothing:
run it on a brief's steps before its QA pass. Everything happens through the page, as a user's
clicks and keys: no script runs in it, and the web interface takes no file paths. The
browser may load only Clarity (http://127.0.0.1:8765/) and data:, blob: and about: URLs;
no file: URL. Any other request is aborted and written to the transcript as
`[qa: blocked URL]`, so a link's address is evidence without being fetched. To test
Ctrl-C mid-reply, end the steps right after the send: the driver then stops Clarity as
Ctrl-C does, while the reply streams.

DIR/transcript.txt gets each step, what Clarity printed as it printed it, the page's
JavaScript and console errors, what was blocked, and a failure whole, with
DIR/NN-failed.png, .txt and .aria.yml. The link's key is cut from everything the driver
writes or prints: the transcript, a session's replies and its commands' output. The exit
status is 0 when every step ran, 1 when one failed (the rest are skipped), 2 when the
root, the paths or the steps are refused. Every file is created new: DIR must not hold an
earlier run, and nothing is written through a link.

Session mode runs the same steps one per command, so each can be chosen after
reading the screen before it. `start` prepares ROOT and starts Clarity and Chrome as a
run does, and returns once the page has loaded, printing the paths of its shot
(DIR/00-start.png, .txt and .aria.yml); the session itself (`--session run`, which only
`start` should run) goes on in the background. A `start` that fails stops its session.
Each `step` runs one step line and shoots
the screen after it as DIR/NN-step (NN-failed when it failed), then prints the shot's
paths, the page's errors since the last step and the URLs it blocked. It exits 0 when the
step ran, 1 when it failed (the session stays up), 2 when it was refused. `stop` stops
Clarity as Ctrl-C does and closes Chrome. A session also stops after 15 minutes with no
step, after 2 hours or 500 steps in all (a refused step counts), when Clarity exits, and
when a step finds a link or local model entries in the root.
The commands and the session talk only through files in DIR/session/ (NN.step, NN.reply,
stop, ended, and run.log for the session's own output), never a port, and none of those
files is read through a link. A run, the session and each command open DIR once, reached
from the checkout without following a link, and read and write its files through that
open folder. Before each step, a run or a session ends if DIR or DIR/session no longer
resolves to where it did at the start (moved, or swapped for a link).

Not driven here; these stay on the release's by-hand list, so report them as not
covered: a second tab and "Use it here", Enter in the terminal, a closed terminal,
opening by the printed link, Safari and Firefox, the file Download saves, and what Copy
put on the clipboard (a click on Copy may still write to your real clipboard).

An AI agent's shell can be confined to a restricted environment, its sandbox, such as
Claude Code's sandbox, which limits the files it reads and writes, hides the GPU and can't
launch Chrome. This driver is meant to run outside that sandbox: an agent starts it, and
the user allows (allowlists) its command past the sandbox. Here "the sandbox" means that
environment. So the driver refuses what would carry the agent past its limits, and
the root, DIR and STEPS must be in folders below local/qa/ in this checkout, a folder git
ignores and Clarity doesn't read.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import importlib.util
import json
import mimetypes
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route
    from qa_session import Folder  # loaded at run time by qa_session()

REPO = Path(__file__).resolve().parents[1]
QA_DIR = REPO / "local" / "qa"  # git ignores local/; scratch roots, steps, what they showed
CLARITY = "http://127.0.0.1:8765/"  # web.PORT
VERBS = {
    *("click", "fill", "upload", "type", "press", "wait", "gone"),
    *("sleep", "shot", "reload", "width", "height"),
}
WINDOW_MIN, WINDOW_MAX = 100, 4000  # a window side, in pixels
NAME = re.compile(r"[A-Za-z0-9_-]+")
KEY = re.compile(r"(Shift\+)?[A-Za-z0-9]+")
LINK_S = 90  # `clarity ui` prints its link once it listens, in seconds on SmolLM2
# A model start, which server.toml's startup_timeout_s lets take 300 s on gpt-oss-20b's
# 14 GB, or a reply of up to 4,096 tokens; a wrong selector still fails in time.
WAIT_MS = 300_000
SLEEP_MAX_S = 60
IDLE_S = 15 * 60  # a session with no step this long stops
SESSION_S = 2 * 60 * 60  # and any session stops this long after it started
MAX_STEPS = 500  # or after this many steps, refused ones included
STEP_S = WAIT_MS / 1000 + 30  # a step's reply: a `wait` step's 5 min, then the shot
START_S = LINK_S + STEP_S  # Clarity's link, then the first load and its shot
STOP_S = STEP_S + 60  # a step still running, then Clarity's 30 s to stop
POLL_S = 0.1
LINE_MAX = 1000  # bytes in a step line, as qa_session.py allows
REPLY_MAX = 1_000_000
UPLOAD_MAX = 50 * 1024 * 1024 - 1  # Playwright refuses a file of 50 MiB or more
STEP_FILE = re.compile(r"([0-9]{2,})\.step")
KEY_TEXT = re.compile(r"#key=[A-Za-z0-9_-]+")  # the link's secret, as web.py makes it
LINK = re.compile(re.escape(CLARITY) + KEY_TEXT.pattern)
SESSION, ENDED = "session", "ended"  # DIR/session/, and the file saying how it ended


class Refused(Exception):
    """A path or step the driver won't run."""


class RootChanged(Refused):
    """The root gained a link or local model entries while Clarity ran: the run ends."""


def scrub(text: str) -> str:
    """`text` with the link's key cut, for anything the agent reads: a Playwright error names
    the address it was loading."""
    return KEY_TEXT.sub("#key=…", text)


class Transcript:
    """DIR/transcript.txt, written from the steps, Clarity's output and the page's events."""

    def __init__(self, file: IO[str]) -> None:
        self.file = file
        self.lock = threading.Lock()
        self.errors: list[str] = []  # the page's, until a session's next reply takes them
        self.urls: list[str] = []

    def write(self, text: str) -> None:
        with self.lock:
            self.file.write(scrub(text))
            self.file.flush()

    def error(self, text: str) -> None:
        """A JavaScript error or a console error, as `page error: …` or `console error: …`."""
        self.write(f"[{text}]\n")
        self.errors.append(text)

    def blocked(self, url: str) -> None:
        self.write(f"[qa: blocked {url}]\n")
        self.urls.append(url)

    def take(self) -> dict[str, list[str]]:
        """The errors and blocked URLs since the last call, for a step's reply."""
        seen = {"errors": self.errors, "blocked": self.urls}
        self.errors, self.urls = [], []
        return seen


@functools.cache
def qa_session() -> ModuleType:
    """scripts/qa_session.py, for its scratch root (prepare_root), its attachment rule and
    its reads that follow no link (Folder)."""
    spec = importlib.util.spec_from_file_location("qa_session", REPO / "scripts" / "qa_session.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reach(out: Path, make: bool) -> Folder:
    """DIR, reached from the checkout one part at a time and made if it's missing and
    `make` (Folder.reach): a link on the way is refused, not followed. A run, the session
    and each command open DIR once, and read and write its files through that open folder,
    so a folder swapped for a link later sends none of them elsewhere."""
    session = qa_session()
    try:
        return session.Folder.reach(QA_DIR.parent, out, make=make)
    except session.Refused as e:
        raise Refused(str(e)) from e


def create(folder: Folder, name: str, mode: str) -> IO:
    """Open a new file `name` in `folder`, made through its descriptor: anything already
    there, a link included, is refused, so nothing is replaced or written through."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd, binary = os.open(name, flags, 0o666, dir_fd=folder.fd), "b" in mode
    except OSError as e:  # named whole, as a path's error would be
        raise OSError(e.errno, e.strerror, str(folder.path / name)) from None
    return os.fdopen(fd, "wb" if binary else "w", encoding=None if binary else "utf-8")


def new_file(folder: Folder, name: str, data: str | bytes) -> None:
    with create(folder, name, "xb" if isinstance(data, bytes) else "x") as f:
        f.write(data)


def fill_parts(arg: str) -> tuple[str, str] | None:
    """`SELECTOR :: TEXT` as (selector, text); TEXT may be empty."""
    selector, sep, text = arg.partition(" ::")
    if not sep or not selector or (text and not text.startswith(" ")):
        return None
    return selector, text[1:]


def parse_steps(
    path: Path, root: Path | None = None, base: Path | None = None
) -> list[tuple[str, str]]:
    """The steps as (verb, argument), all checked before anything starts, read as
    steps_text reads them."""
    lines = enumerate(steps_text(path, base).splitlines(), 1)
    return [step for n, line in lines if (step := parse_line(line, f"{path}:{n}", root))]


def steps_text(path: Path, base: Path | None) -> str:
    """The steps file, read as qa_session.py reads one (Folder.read): a plain file with one
    name, not reached through a link at its name or its folder. With `base`, its folder is
    reached from there one part at a time (Folder.reach), so not through a link above it
    either."""
    session = qa_session()
    try:
        folder = (
            session.Folder.reach(base, path.parent, make=False)
            if base
            else session.Folder.open(path.parent)
        )
        with folder:
            return folder.read(path.name)
    except session.Refused as e:
        raise Refused(str(e)) from e
    except OSError as e:
        raise Refused(f"{path} can't be read as the steps: {e}") from e


def parse_line(line: str, where: str, root: Path | None) -> tuple[str, str] | None:
    """One step line as (verb, argument), or None for a blank line or a comment."""
    if not line.strip() or line.startswith("#"):
        return None
    if qa_session().has_control(line):  # a run types it and writes it to the transcript
        raise Refused(f"{where}: a step is one line, with no control character")
    verb, _, arg = line.strip().partition(" ")
    if verb not in VERBS:
        raise Refused(f"{where}: unknown step {verb!r}; the steps are {sorted(VERBS)}")
    if verb in ("click", "wait", "gone", "type") and not arg:
        raise Refused(f"{where}: {verb} needs an argument")
    if verb == "fill" and fill_parts(arg) is None:
        raise Refused(f"{where}: fill takes SELECTOR :: TEXT")
    if verb == "upload":
        upload_file(where, arg, root)
    if verb == "press" and not KEY.fullmatch(arg):
        raise Refused(f"{where}: press takes a key name, or Shift+ one, such as Shift+Enter")
    if verb == "shot" and not NAME.fullmatch(arg):
        raise Refused(f"{where}: shot takes a name of letters, digits, - and _")
    if verb == "sleep" and not (
        re.fullmatch(r"[0-9]+(\.[0-9]+)?", arg) and float(arg) <= SLEEP_MAX_S
    ):
        raise Refused(f"{where}: sleep takes a number of seconds, up to {SLEEP_MAX_S}")
    if verb in ("width", "height") and not (
        re.fullmatch(r"[0-9]{1,4}", arg) and WINDOW_MIN <= int(arg) <= WINDOW_MAX
    ):
        raise Refused(
            f"{where}: {verb} takes a whole number of pixels, {WINDOW_MIN} to {WINDOW_MAX}"
        )
    if verb == "reload" and arg:
        raise Refused(f"{where}: reload takes nothing")
    return verb, arg


def dry_run(path: Path, root: Path, base: Path | None = None) -> int:
    """Judge each line of the steps file as a run would, and print a verdict for each: 0
    when nothing is refused, else 2. It starts nothing and writes nothing; the root's own
    checks wait for the run."""
    try:
        lines = steps_text(path, base).splitlines()
    except Refused as e:
        print(f"refused  {e}")
        return 2
    steps = refused = 0
    for n, line in enumerate(lines, 1):
        try:
            if parse_line(line, f"{path}:{n}", root) is None:
                continue
            shown = line.strip() if line.isprintable() else repr(line.strip())  # no escapes
            print(f"allowed  {path}:{n}  {shown}")
        except Refused as e:
            print(f"refused  {e}")
            refused += 1
        steps += 1
    print(f"Refused: {refused} of {steps} steps; nothing was started.")
    return 2 if refused else 0


def upload_file(where: str, arg: str, root: Path | None) -> Path:
    """The file an `upload SELECTOR :: FILE` step gives the page, resolved. The driver reads it
    outside the sandbox, so it must be a plain file in the scratch root, judged by
    qa_session.py's rule for attachments (links followed, `~` expanded, no second name).
    Checked when the steps are read and again when the step runs."""
    parts = fill_parts(arg)
    if parts is None or not parts[1]:
        raise Refused(f"{where}: upload takes SELECTOR :: FILE")
    if root is None:
        raise Refused(f"{where}: upload needs the scratch root to judge its file")
    value = parts[1]
    if (problem := qa_session().attach_problem(root, value)) is None:
        # The path given to the page is judged itself, as given: inside the root, a plain
        # file, one name. attach_problem's readings are the extra check.
        try:
            path = (root / Path(value).expanduser()).resolve()  # an absolute path replaces root
            if not path.is_relative_to(root.resolve()):
                problem = f"{value!r} is outside it"
            elif not path.is_file():
                problem = f"{value!r} isn't a file"
            elif path.stat().st_nlink > 1:
                problem = f"{value!r} has a second name (a hard link)"
        except (RuntimeError, ValueError, OSError) as e:
            problem = f"{value!r} can't be judged ({type(e).__name__})"
    if problem is not None:
        raise Refused(f"{where}: upload takes a file in the scratch root: {problem}")
    return path


def upload_payload(path: Path, root: Path, base: Path | None = None) -> dict[str, Any]:
    """The file an upload step gives the page, as the bytes the driver read. Given a path,
    Playwright would open it itself, outside the sandbox, following a link planted there
    since upload_file's check. Read without following a link, at its name or at any folder
    from `base` down (Folder.reach), or waiting on a pipe, as a plain file with one name,
    under Playwright's limit for bytes. `base` is the checkout unless the caller's root is
    elsewhere, as the demo recorder's is."""
    session = qa_session()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    # Inside the root as main resolved it: upload_file resolves the root again, through a
    # link planted at it since. From the base, so the root is one of the folders walked.
    if not path.is_relative_to(root):
        raise Refused(f"{path} must be inside the scratch root, {root}")
    try:
        start = QA_DIR.parent if base is None else base
        with session.Folder.reach(start, path.parent, make=False) as folder:
            fd = os.open(path.name, flags, dir_fd=folder.fd)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > UPLOAD_MAX:
                raise Refused(f"{path} isn't a plain file of at most {UPLOAD_MAX} bytes, one name")
            data = f.read(UPLOAD_MAX + 1)
    except session.Refused as e:
        raise Refused(str(e)) from e
    except OSError as e:
        raise Refused(f"{path} can't be read as a file of its own: {e}") from e
    if len(data) > UPLOAD_MAX:  # it grew after fstat
        raise Refused(f"{path} isn't a plain file of at most {UPLOAD_MAX} bytes, one name")
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return {"name": path.name, "mimeType": kind, "buffer": data}


def allowed(url: str) -> bool:
    """Whether the browser may load `url`: Clarity's own address, or a data:, blob: or about:
    URL. No file: URL: the agent can write files that Chrome, outside the sandbox, would run
    as a page able to read other local files."""
    return url.startswith((CLARITY, "data:", "blob:", "about:"))


def shot(page: Page, out: Folder, stem: str) -> list[Path]:
    """The screen, its text and its ARIA snapshot, as three new files in DIR. DIR is checked
    again before each write: a shot can come long after its step's check."""
    names = [f"{stem}{ext}" for ext in (".png", ".txt", ".aria.yml")]
    takes = (
        lambda: page.screenshot(full_page=True),
        lambda: page.locator("body").inner_text(),
        lambda: page.locator("body").aria_snapshot(),
    )
    for name, take in zip(names, takes, strict=True):
        data = take()
        if (why := moved(out.path)) is not None:
            raise Refused(f"{name} not written: {why}")
        new_file(out, name, data)
    return [out.path / name for name in names]


def run_step(
    page: Page,
    verb: str,
    arg: str,
    out: Folder,
    n: int,
    root: Path | None = None,
    base: Path | None = None,  # where an upload's walk starts: upload_payload's
) -> None:
    if root is not None:  # again before each step: Clarity reads the root while it runs
        session = qa_session()
        try:
            session.no_links(root)
            session.no_local_models(root)
            session.check_cache(root)
        except session.Refused as e:
            raise RootChanged(f"step {n} not run: {e}") from e
    if verb == "click":
        page.click(arg)
    elif verb == "fill":
        parts = fill_parts(arg)
        assert parts is not None  # parse_steps checked it
        page.fill(*parts)
    elif verb == "upload":
        selector = arg.partition(" ::")[0]
        path = upload_file(f"step {n}", arg, root)
        assert root is not None  # upload_file refuses an upload without one
        page.set_input_files(selector, upload_payload(path, root, base))
    elif verb == "type":
        page.keyboard.type(arg)
    elif verb == "press":
        page.keyboard.press(arg)
    elif verb == "wait":
        page.wait_for_selector(arg, timeout=WAIT_MS)
    elif verb == "gone":
        page.wait_for_selector(arg, state="hidden", timeout=WAIT_MS)
    elif verb == "sleep":
        page.wait_for_timeout(float(arg) * 1000)  # time.sleep would hold every routed request
    elif verb == "shot":
        shot(page, out, f"{n:02d}-{arg}")
    elif verb == "reload":
        page.reload()
        page.wait_for_selector("body[data-page]", state="attached", timeout=WAIT_MS)
    elif verb in ("width", "height"):
        # Each keeps the other side, so a short, narrow window takes two steps in either order.
        size = page.viewport_size or {"width": 1280, "height": 900}
        width = int(arg) if verb == "width" else size["width"]
        height = int(arg) if verb == "height" else size["height"]
        page.set_viewport_size({"width": width, "height": height})


def cut(line: str) -> str:
    """A line of Clarity's output with the link's secret cut."""
    return line.split("#key=")[0] + "#key=…\n" if "#key=" in line else line


SAYS_LINK = "Clarity is at "


def copy_output(stream: IO[str], log: Transcript, links: list[str], ready: threading.Event) -> None:
    """Copy Clarity's output to the transcript as it comes, so the pipe never fills. The
    first link Clarity prints goes in `links`, uncut, before the line is cut for the
    transcript. `ready` is set once Clarity prints its link or exits."""
    for line in stream:
        if SAYS_LINK in line and not links:
            links.append(line.split(SAYS_LINK, 1)[1].strip())
            ready.set()
        log.write(cut(line))
    ready.set()


@contextlib.contextmanager
def clarity_ui(root: Path, log: Transcript) -> Iterator[tuple[subprocess.Popen[str], str] | None]:
    """`clarity --root ROOT ui` and the link it printed, yielded once it has printed one that
    is Clarity's own address with a key (None, with why in the transcript, when it didn't),
    then stopped as Ctrl-C does."""
    program = Path(sys.executable).parent / "clarity"
    # BROWSER=true: `clarity ui` opens its redirect file with a command that does nothing.
    # The driver never loads that file (the agent can overwrite it first): it loads the link
    # Clarity printed. hub_env: no downloads (the root lists fetched models only), and the
    # cache the driver checks. PYTHONUNBUFFERED: whatever Clarity prints reaches the
    # transcript at once. CLARITY_REQUIRE_LLAMA_CPP_DIR: Clarity reads ROOT/server.toml
    # after the driver checks it, so it refuses any llama_cpp_dir but the checkout's, and an
    # agent's rewrite can't choose the llama-server it runs.
    env = {
        **os.environ,
        "BROWSER": "true",
        **qa_session().hub_env(),
        "PYTHONUNBUFFERED": "1",
        "CLARITY_REQUIRE_LLAMA_CPP_DIR": str(REPO / "vendor" / "llama.cpp"),
    }
    clarity = subprocess.Popen(
        [str(program), "--root", str(root), "ui"],
        cwd=root,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert clarity.stdout is not None
    links: list[str] = []
    ready = threading.Event()
    reader = threading.Thread(
        target=copy_output, args=(clarity.stdout, log, links, ready), daemon=True
    )
    reader.start()
    try:
        # Clarity prints its link once it listens, or why it can't and exits.
        if not ready.wait(LINK_S):
            log.write(f"[qa: clarity ui printed no link in {LINK_S} s]\n")
            yield None
        elif not links:
            log.write("[qa: clarity ui didn't print its link]\n")
            yield None
        elif not LINK.fullmatch(links[0]):
            log.write(f"[qa: clarity ui's link isn't {CLARITY} with a key; not loaded]\n")
            yield None
        else:
            yield clarity, links[0]
    finally:
        # A stop signal from here on would raise inside the wait below and skip the kill,
        # leaving Clarity and llama-server up: this is the cleanup the signal asks for.
        # Ctrl-C too: its handler raises KeyboardInterrupt.
        for name in ("SIGTERM", "SIGHUP", "SIGINT"):  # Windows has no SIGHUP
            if (signum := getattr(signal, name, None)) is not None:
                signal.signal(signum, signal.SIG_IGN)
        clarity.send_signal(signal.SIGINT)  # as Ctrl-C in its terminal
        try:
            clarity.wait(timeout=30)
        except subprocess.TimeoutExpired:
            clarity.kill()
            clarity.wait()
        reader.join(timeout=5)
        log.write(f"\n[qa: clarity ui exited with status {clarity.returncode}]\n")


@contextlib.contextmanager
def chrome(log: Transcript) -> Iterator[Page]:
    """Chrome through Playwright, with a fresh profile, loading only Clarity and data:, blob:
    and about: URLs (see allowed); the page's errors and each blocked request go to the
    transcript."""
    from playwright.sync_api import sync_playwright

    def route(route: Route) -> None:
        if allowed(route.request.url):
            route.continue_()
        else:
            log.blocked(route.request.url)
            route.abort()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        context.route("**/*", route)  # covers new tabs too
        page = context.new_page()
        page.on("pageerror", lambda error: log.error(f"page error: {error}"))
        page.on(
            "console",
            lambda message: (
                log.error(f"console error: {message.text}") if message.type == "error" else None
            ),
        )
        yield page


def page_error() -> type[Exception]:
    """Playwright's error, which a failing step raises; imported only to drive."""
    from playwright.sync_api import Error

    return Error


def load(page: Page, link: str) -> None:
    """Open the link Clarity printed, checked again here: Clarity's address and a key only."""
    if not LINK.fullmatch(link):
        raise Refused(f"the link isn't {CLARITY} with a key; not loaded")
    page.goto(link)
    page.wait_for_selector("body[data-page=ready]", timeout=WAIT_MS)


def failed(page: Page, out: Folder, log: Transcript, n: int, error: Exception) -> list[Path]:
    """Write why step n (0: the first load) failed, whole, and shoot the screen it left."""
    log.write(f"[qa: {f'step {n}' if n else 'the first load'} failed: {error}]\n")
    try:
        return shot(page, out, f"{n:02d}-failed")
    except (page_error(), OSError, Refused) as e:
        log.write(f"[qa: no failure screenshot: {e}]\n")
        return []


def moved(*paths: Path) -> str | None:
    """Why one of `paths`, each resolved at the start, now resolves elsewhere (moved, or
    swapped for a link); None when none has. Files go through the folders opened at the
    start, so none goes through a link; this ends a run or a session, before each step and
    each file of a shot, rather than go on writing to a folder that has moved."""
    for path in paths:
        if os.path.realpath(path) != str(path):
            return f"{path} was moved or replaced by a link"
    return None


def stop(signum: int, frame: object) -> None:
    raise SystemExit(128 + signum)  # so the cleanup in `finally` runs and frees port 8765


def stop_on_signals() -> None:
    for name in ("SIGTERM", "SIGHUP"):  # Windows has no SIGHUP
        if (signum := getattr(signal, name, None)) is not None:
            signal.signal(signum, stop)


def run_steps(
    root: Path, out: Path, steps_path: Path, init: bool, given_root: Path, base: Path
) -> int:
    """Step-list mode: every step checked, then Clarity and Chrome started and the steps run."""
    session = qa_session()
    try:
        steps = parse_steps(steps_path, root, base)
        session.prepare_root(root, init=init)
    except session.Refused as e:
        raise Refused(str(e)) from e
    with reach(out, make=True) as folder:
        try:
            file = create(folder, "transcript.txt", "x")
        except FileExistsError as e:
            raise Refused(
                f"{out} already holds a run's transcript.txt (or a link there): use a new DIR"
            ) from e
        with file:
            log = Transcript(file)
            log.write(f"$ clarity --root {given_root} ui\n")
            stop_on_signals()
            with clarity_ui(root, log) as started:
                if started is None:
                    return 1
                return drive(started[1], steps, folder, log, root)


def drive(link: str, steps: list[tuple[str, str]], out: Folder, log: Transcript, root: Path) -> int:
    with chrome(log) as page:
        n = 0
        try:
            load(page, link)
            for n, (verb, arg) in enumerate(steps, 1):
                if (why := moved(out.path)) is not None:  # no failure shot: DIR has moved
                    log.write(f"[qa: step {n} not run: {why}]\n")
                    return 1
                log.write(f"[qa step {n}: {verb} {arg}]\n" if arg else f"[qa step {n}: {verb}]\n")
                run_step(page, verb, arg, out, n, root)
        except (page_error(), OSError, Refused) as e:
            failed(page, out, log, n, e)
            return 1
    return 0


# --- session mode: the background process ----------------------------------------------


def read_own(folder: Folder, name: str, limit: int) -> str:
    """A file in DIR/session/, read only if it is a plain file with one name and at most
    `limit` bytes. The session and the commands run outside the sandbox, so a link planted
    there mustn't carry a file the sandbox denies into a step, a reply or the transcript.
    (No following, and no waiting on a pipe, on macOS and Linux.)"""
    path = folder.path / name
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(name, flags, dir_fd=folder.fd), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                raise Refused(f"{path} isn't a plain file of at most {limit} bytes, one name")
            return f.read(limit).decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise Refused(f"{path} can't be read as a file of its own: {e}") from e


def publish(folder: Folder, name: str, text: str) -> None:
    """Write `name` in `folder` whole, so its reader never sees half: a new file beside it,
    renamed into place. Refused, as create() refuses, when anything is at `name` already."""
    part = f"{name}.part"
    new_file(folder, part, text)
    if folder.lstat(name) is not None:
        raise FileExistsError(errno.EEXIST, "already exists", str(folder.path / name))
    os.rename(part, name, src_dir_fd=folder.fd, dst_dir_fd=folder.fd)


def run_session(root: Path, out_path: Path, init: bool) -> int:
    """The session, which `--session start` runs in the background: the root prepared,
    Clarity and Chrome started, then serve(). DIR/session/ended says how it ended."""
    with reach(out_path, make=False) as out, session_folder(out) as folder:
        session = qa_session()
        why, code = f"it stopped on an error or a signal; see {folder.path / 'run.log'}", 1
        try:
            stop_on_signals()  # first: a signal from here on still writes `ended`
            try:
                session.prepare_root(root, init=init)
                file = create(out, "transcript.txt", "x")
            except (Refused, session.Refused, FileExistsError) as e:
                why, code = f"refused: {e}", 2
                return code
            with file:
                log = Transcript(file)
                log.write(f"$ clarity --root {root} ui\n")
                with clarity_ui(root, log) as started:
                    if started is None:
                        why = "clarity ui didn't start; see the transcript"
                    else:
                        clarity, link = started
                        with chrome(log) as page:
                            why = serve(
                                page, link, out, folder, log, root, lambda: clarity.poll() is None
                            )
                        code = 0
                log.write(f"[qa: session ended: {why}]\n")
            return code
        finally:
            ended = scrub(json.dumps({"reason": why, "refused": code == 2}))
            if (gone := moved(out.path, folder.path)) is None:
                publish(folder, ENDED, ended)
            else:  # it would reach no command: to run.log, which `start` opened
                print(f"ended not written ({gone}): {ended}", flush=True)


def serve(
    page: Page,
    link: str,
    out: Folder,
    folder: Folder,
    log: Transcript,
    root: Path,
    running: Callable[[], bool],
) -> str:
    """The first screen as step 0, then each step DIR/session/NN.step holds, in order, each
    answered in NN.reply. Returns why the session ended."""

    def answer(n: int, reply: dict[str, Any]) -> str | None:
        # Scrubbed whole: no field may carry the key. JSON escapes none of its characters.
        text = scrub(json.dumps({**reply, **log.take()}, default=str))
        if (why := moved(out.path, folder.path)) is not None:
            return f"step {n}'s reply not written: {why}"
        try:
            publish(folder, f"{n:02d}.reply", text)
        except OSError as e:
            return f"step {n}'s reply can't be written: {e}"
        return reply.get("ended")

    try:
        load(page, link)
        first: dict[str, Any] = {"status": "ran", "shot": shot(page, out, "00-start")}
    except (page_error(), OSError, Refused) as e:
        first = {"status": "failed", "message": str(e), "shot": failed(page, out, log, 0, e)}
        first["ended"] = "the first load failed"
    # The time limit counts on both clocks: the monotonic one stops while the Mac sleeps.
    began = time.monotonic(), time.time()
    n, last, ended = 1, time.monotonic(), answer(0, first)
    while ended is None:
        if (why := moved(out.path, folder.path)) is not None:  # before anything else
            return why
        if max(time.monotonic() - began[0], time.time() - began[1]) > SESSION_S:
            return f"it reached its time limit of {SESSION_S / 3600:g} hours; start a new one"
        if folder.lstat("stop") is not None:
            return "stopped"
        if not running():
            return "clarity ui exited"
        if time.monotonic() - last > IDLE_S:
            return f"no step in {IDLE_S:g} s"
        if folder.lstat(f"{n:02d}.step") is not None:
            reply = session_step(page, folder, out, log, root, n)
            if n >= MAX_STEPS:  # said in the last step's reply, so its command prints it
                reply.setdefault(
                    "ended", f"it reached its limit of {MAX_STEPS} steps; start a new one"
                )
            ended = answer(n, reply)
            n, last = n + 1, time.monotonic()
        else:
            page.wait_for_timeout(POLL_S * 1000)  # not time.sleep: it holds the page's requests
    return ended


def session_step(
    page: Page, folder: Folder, out: Folder, log: Transcript, root: Path, n: int
) -> dict[str, Any]:
    """Step n: its line read and checked as a step list's lines are, run, and the screen
    shot after it. A refused step leaves the page untouched."""
    try:
        line = read_own(folder, f"{n:02d}.step", LINE_MAX).removesuffix("\n")
        if qa_session().has_control(line):
            raise Refused(f"step {n}: a step is one line, with no control character")
        if (step := parse_line(line, f"step {n}", root)) is None:
            raise Refused(f"step {n}: a blank line or a comment isn't a step")
    except Refused as e:
        log.write(f"[qa: step {n} refused: {e}]\n")
        return {"status": "refused", "message": str(e)}
    verb, arg = step
    log.write(f"[qa step {n}: {verb} {arg}]\n" if arg else f"[qa step {n}: {verb}]\n")
    try:
        run_step(page, verb, arg, out, n, root)
        return {"status": "ran", "shot": shot(page, out, f"{n:02d}-step")}
    except (page_error(), OSError, Refused) as e:
        reply = {"status": "failed", "message": str(e), "shot": failed(page, out, log, n, e)}
        if isinstance(e, RootChanged):  # as a step list's run, the session ends
            reply["ended"] = f"step {n} found the root changed"
        return reply


# --- session mode: the commands --------------------------------------------------------


def session_folder(out: Folder) -> Folder:
    """DIR/session/, opened without following a link."""
    session = qa_session()
    try:
        folder = out.find(SESSION)
    except session.Refused:  # a link or a file
        folder = None
    if folder is None:
        raise Refused(f"{out.path} holds no session: start one with --session start")
    return folder


def read_json(folder: Folder, name: str) -> dict[str, Any]:
    try:
        data = json.loads(read_own(folder, name, REPLY_MAX))
    except json.JSONDecodeError as e:
        raise Refused(f"{folder.path / name} isn't a session's reply: {e}") from e
    if not isinstance(data, dict):
        raise Refused(f"{folder.path / name} isn't a session's reply")
    return data


def await_files(
    folder: Folder, names: list[str], wait_s: float, alive: Callable[[], bool] = lambda: True
) -> tuple[str, dict[str, Any]] | None:
    """The first of `names` to appear in `folder`, read; None after `wait_s`, or once the
    process that would write it has exited."""
    deadline = time.monotonic() + wait_s
    while True:
        last_look = time.monotonic() > deadline or not alive()
        for name in names:
            if folder.lstat(name) is not None:
                return name, read_json(folder, name)
        if last_look:
            return None
        time.sleep(POLL_S)


def say(text: str) -> None:
    """Print what a command shows the agent, with the link's key cut."""
    print(scrub(text))


def report(label: str, reply: dict[str, Any]) -> str:
    """A reply as the commands print it."""
    message = f": {reply['message']}" if reply.get("message") else ""
    lines = [f"{label} {reply['status']}{message}", *(f"shot: {p}" for p in reply.get("shot", []))]
    for key, title in (("errors", "console and page errors"), ("blocked", "blocked URLs")):
        lines.append(f"{title} since the last step: {len(reply.get(key, [])) or 'none'}")
        lines += [f"  {item}" for item in reply.get(key, [])]
    if reply.get("ended"):
        lines.append(f"the session has ended: {reply['ended']}")
    return "\n".join(lines)


def start_session(root: Path, out: Path, init: bool) -> int:
    """Start the session in the background, and return once it shows the first screen."""
    stop_on_signals()  # so a timeout's SIGTERM still runs the `finally` that stops it
    with reach(out, make=True) as top:
        if top.lstat("transcript.txt") is not None or top.lstat(SESSION) is not None:
            raise Refused(f"{out} already holds a run or a session: use a new DIR")
        os.mkdir(SESSION, dir_fd=top.fd)
        folder = session_folder(top)
    command = [sys.executable, str(Path(__file__).resolve()), "--root", str(root), "--out"]
    command += [str(out), "--session", "run", *(["--init"] if init else [])]
    code, child = 1, None
    with folder:
        try:  # from before the session starts, so a signal just after still stops it
            with create(folder, "run.log", "x") as output:  # the session's own output
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # not stopped with the shell that ran `start`
                )
            code = first_screen(folder, out, child)
            return code
        finally:
            # A sandboxed command can't see or signal the detached session, so a start that
            # fails in any way, an error included, stops it here: `stop`, then SIGTERM.
            if code != 0 and child is not None:
                with contextlib.suppress(OSError):  # asked already
                    new_file(folder, "stop", "")
                child.terminate()


def first_screen(folder: Folder, out: Path, child: subprocess.Popen) -> int:
    """Wait for the session's first screen and print it: 0 when it loaded."""
    got = await_files(folder, ["00.reply", ENDED], START_S, alive=lambda: child.poll() is None)
    if got is None:
        say(f"the session showed no first screen; its output is in {folder.path / 'run.log'}")
        return 1
    name, reply = got
    if name == ENDED:
        say(f"the session didn't start: {reply['reason']}")
        return 2 if reply.get("refused") else 1
    say(report("step 0 (the first screen)", reply))
    if reply["status"] != "ran":
        return 1
    say(f"session {child.pid} is up; send each step with --out {out} --session step 'STEP'")
    return 0


def send_step(out: Path, line: str) -> int:
    """Send one step to the session in DIR and print its reply: 0 ran, 1 failed, 2 refused."""
    with reach(out, make=False) as top, session_folder(top) as folder:
        if folder.lstat(ENDED) is not None:
            say(f"the session has ended: {read_json(folder, ENDED)['reason']}")
            return 2
        sent = sorted(int(m[1]) for name in folder.names() if (m := STEP_FILE.fullmatch(name)))
        if sent and folder.lstat(f"{sent[-1]:02d}.reply") is None:
            raise Refused(f"step {sent[-1]} hasn't finished: wait for it, or stop the session")
        n = sent[-1] + 1 if sent else 1
        try:
            publish(folder, f"{n:02d}.step", line + "\n")
        except FileExistsError as e:
            raise Refused(f"another step is being sent ({e.filename})") from e
        got = await_files(folder, [f"{n:02d}.reply", ENDED], STEP_S)
    if got is None:
        say(f"step {n}: no reply in {STEP_S:g} s; it may still be running")
        return 1
    name, reply = got
    if name == ENDED:
        say(f"the session ended before step {n} ran: {reply['reason']}")
        return 1
    say(report(f"step {n}", reply))
    return {"ran": 0, "failed": 1}.get(reply["status"], 2)


def send_stop(out: Path) -> int:
    """Ask the session in DIR to stop, and wait until it has."""
    with reach(out, make=False) as top, session_folder(top) as folder:
        with contextlib.suppress(FileExistsError):  # asked already
            new_file(folder, "stop", "")
        got = await_files(folder, [ENDED], STOP_S)
    if got is None:
        say(f"the session didn't stop in {STOP_S:g} s")
        return 1
    say(f"the session has ended: {got[1]['reason']}\ntranscript: {out / 'transcript.txt'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--session", choices=("start", "step", "stop", "run"))
    parser.add_argument("step", nargs="?", help="with --session step: one step line")
    args = parser.parse_args(argv)
    mode = f"--session {args.session}" if args.session else "a run of --steps"
    if (args.step is not None) != (args.session == "step"):
        parser.error("--session step needs a step, and only it takes one")
    needs = {None: ["--root", "--steps"], "start": ["--root"], "run": ["--root"]}
    takes = needs.get(args.session, []) + (["--init"] if args.session in needs else [])
    takes += ["--dry-run"] if args.session is None else []  # it judges a run's steps
    given = {"--root": args.root, "--steps": args.steps, "--init": args.init}
    given["--dry-run"] = args.dry_run
    for name in (name for name, value in given.items() if value and name not in takes):
        parser.error(f"{mode} takes no {name}")
    for name in (name for name in needs.get(args.session, []) if not given[name]):
        parser.error(f"{mode} needs {name}")
    # Each path is resolved once, so the path checked is the path used: a folder swapped for
    # a link between two resolves would give another. The steps' folder resolved, their
    # name not: steps_text refuses a link there, and reaches the folder from the checkout
    # one part at a time, as qa_session.py does. QA_DIR as named, not resolved: it's already
    # the real path unless local or qa is a link, and a path through such a link resolves
    # outside it, so it's refused (as qa_session.py).
    root = args.root.resolve() if args.root else Path().resolve()
    out = args.out.resolve()
    steps = args.steps.parent.resolve() / args.steps.name if args.steps else None
    for given, path in ((args.root, root), (args.out, out), (args.steps, steps)):
        if given is not None and (path == QA_DIR or not path.is_relative_to(QA_DIR)):
            parser.error(f"{given} must be in a folder below {QA_DIR}")  # scratch paths only
    try:
        if args.session == "step":
            return send_step(out, args.step)
        if args.session == "stop":
            return send_stop(out)
        if args.session == "start":
            return start_session(root, out, args.init)
        if args.session == "run":
            return run_session(root, out, args.init)
        assert steps is not None  # a run of --steps needs it
        if args.dry_run:
            return dry_run(steps, root, QA_DIR.parent)
        return run_steps(root, out, steps, args.init, args.root, QA_DIR.parent)
    except Refused as e:
        parser.error(scrub(str(e)))
    except OSError as e:  # a folder changed under the command: said, not a traceback
        print(f"{parser.prog}: error: {scrub(str(e))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
