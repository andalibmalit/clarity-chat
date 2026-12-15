"""Record one chapter of the demo video from Clarity's web interface: the page's frames and
when each shot starts, for tools/demo-video/assemble.py. Run it as a command of its own,
outside an agent's sandbox (below), after `uv sync --extra hf --group browser`:

    uv run --project REPO --no-sync python REPO/scripts/demo_record.py setup CHAPTER
    uv run --project REPO --no-sync python REPO/scripts/demo_record.py dry CHAPTER
    uv run --project REPO --no-sync python REPO/scripts/demo_record.py take CHAPTER

REPO is the checkout's absolute path. An AI agent's shell can be confined to a restricted
environment, its sandbox, such as Claude Code's sandbox, which limits the files it reads and
writes. The recorder drives Chrome, so it is meant to run outside that sandbox, with its
command allowed (allowlisted) past it by the user. The allowlist matches the command's text,
so a relative path would run whatever scripts/demo_record.py the caller's folder holds.

Reads tools/demo-video/out/shots.json (build.py writes it) and refuses one older than
build.py or a file it made the steps from (it records their sha256), a chapter or shot
name that isn't a to z, 0 to 9 and hyphens, a chapter while a docs row is pending or a
page shot has no steps, a run's folder that is already there and not one it may clear
(below), a take whose dry pass fails the guard's end check, and a run with less than
FREE_GB free. Then
rebuilds the demo's root, /Users/Shared/clarity-demo/root, from the checkout: the three
models below with their shortlist entries, the chapter's profiles, the documents its upload
steps name, the demo's label sets and server.toml; its logs start empty each run. A chapter
on Gemma's official weights lists them where the fetch put them, in the Hugging Face cache,
after checking every file there is the cache's own. Then
starts `clarity ui` and Chrome through scripts/qa_browser.py's guards and runs each shot's
step lines, in that driver's grammar, while Chrome's screencast saves the page's frames:
never the screen.

`setup` runs a chapter's setup lines first, for the files a page starts from that take
longer to make than a take's deadline allows: `/vector make NAME PROFILE` from the demo's
local/pairs/NAME.toml, and `/track NAME PROFILE`, nothing else. It runs them in `clarity
chat --json` on the rebuilt root and writes /Users/Shared/clarity-demo/setup/CHAPTER/:
Clarity's output, the files the lines wrote below local/vectors/ and local/profiles/, and
setup.jsonl, what each command printed, for a card. A line it prints with a denied term or
a path outside the demo's root stops it. It is refused while a dry pass or take of that
chapter is there, since they show the setup it would replace. A dry pass or a take of that
chapter is refused until its setup has run, and copies those files into the root it
rebuilds.

`dry` writes /Users/Shared/clarity-demo/dry/CHAPTER/: the frames, a screenshot with its
text after each action, and each call's output token IDs. Each run's folder holds
commit.json, the checkout's commit and whether a tracked file had changed, which the
title card names. `take` writes
/Users/Shared/clarity-demo/takes/CHAPTER/ and stops when a call's output token IDs differ
from the dry pass's.

A run's first file in its folder is a marker, `.recorder-run`. A later run of the same
kind and chapter deletes that folder, and says so, once nothing else can refuse the run,
but only when the marker is a plain file of yours with one name and the recorder's text,
and no link is in the folder or on its path. Anything else is refused before the root is
rebuilt, naming the folder for you to delete by hand.

Each second and after each action the page's text goes through tools/demo-video/guard.py;
a hit deletes the folder, however the run then ends. At the end the guard reads the
folder's text files too, and a hit there fails the run and names the file. Waits are on
the page, never on the narration; a step's wait marked in the shot list as a cut is
written as one, for a card that says so. Each step's start is written too, numbered as in
the shot list, so a narration line can play from the step it describes. The recorder
never clicks Copy or Download, and never fills an endpoint, key, token or password
field. Each run, a setup's included, stops DEADLINE_S after it starts and says which ran
out, so its cleanup runs inside a foreground command's 10 minutes, then names any
llama-server or demo `clarity ui` or `clarity chat` still running: stopping one is yours
to do.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import queue
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, NoReturn

import qa_browser as qa

if TYPE_CHECKING:
    from playwright.sync_api import Page
    from qa_session import Folder

REPO = qa.REPO
DEMO = Path("/Users/Shared/clarity-demo")
ROOT, DRY, TAKES, SETUP = DEMO / "root", DEMO / "dry", DEMO / "takes", DEMO / "setup"
SHOTS = REPO / "tools" / "demo-video" / "out" / "shots.json"
OWN = REPO / "tools" / "demo-video" / "root"  # the demo's own profiles, over the shipped ones
DOCUMENTS = Path("documents")  # below OWN and the root: the files the documents chapter uploads
LABELS = Path("local", "labels.toml")  # below OWN and the root: the demo's label sets
MODELS = ("gemma-4-e4b", "smollm2-135m-instruct", "bge-m3")  # as build.py's MODELS
OFFICIAL = ("gemma-4-e4b-official",)  # as build.py's OFFICIAL: read in place, in the HF cache
CLARITY = Path(sys.executable).parent / "clarity"  # the checkout's own, as qa_browser starts it
# A setup line: one of the two commands a setup runs, on two names, never a path.
SETUP_LINE = re.compile(r"/(vector make|track) ([A-Za-z0-9_-]{1,64}) ([A-Za-z0-9_-]{1,64})")
LOCAL = ("vectors", "profiles")  # below local/: the folders a setup's lines write
A_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")  # a file a setup wrote, one part
FILE_MAX = 1 << 26  # a vector is a few hundred KB
# A path in what a setup printed: not "/track" alone (it has one slash), nor the rest of
# local/vectors/NAME, ./NAME/x or ../NAME/x; but after any other character, accented
# letters and a word's "-" or "." included, and with any number of leading slashes.
A_PATH = re.compile(r"(?<![A-Za-z0-9_/~])(?<!(?<![A-Za-z0-9_])\.)(~[\w.-]*/\S*|/+[^\s/]+/\S*)")
DEADLINE_S = 8 * 60
FREE_GB = 20  # the weights' copy is about 6 GB, and the frames have no cap of their own
DOCUMENT = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\.(md|txt)")  # a document's name, one part
A_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")  # a chapter's or shot's name, as files
NO_CLICK = re.compile(r"\b(copy|download)\b", re.IGNORECASE)
NO_FILL = re.compile(r"\b(endpoint|url|api|key|token|secret|password)\b", re.IGNORECASE)
# The first file a run writes in its folder, so a later run of the chapter may clear it. No
# text suffix: the guard's end check reads only the run's own text.
MARKER = ".recorder-run"
MARKER_TEXT = "A run of scripts/demo_record.py made this folder.\n"
BUILD = "tools/demo-video/build.py"  # the first input shots.json records: build.py itself
STALE = "shots.json is older than build.py; run build.py"
A_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")  # one part of an input's path: no . or ..


@dataclass
class Run:
    """What main() and the recording share: the deadline, the phase it is for (a setup's
    or a page's: each is its own command, with its own), and whether the page leaked."""

    deadline: float
    leaked: bool = False
    phase: str = "page"

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise Stop(f"the {self.phase}'s {DEADLINE_S // 60}-minute deadline passed")


class Stop(qa.Refused):
    """The run stops; the folder stays, for a look at why."""


class Leak(Stop):
    """The page showed a denied term; the folder is deleted."""


def guard() -> Any:
    path = REPO / "tools" / "demo-video" / "guard.py"
    spec = importlib.util.spec_from_file_location("demo_guard", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclass looks itself up here
    spec.loader.exec_module(module)
    return module


def read_file(path: Path, limit: int) -> str:
    """The file at `path` as qa_browser reads a session's file (read_own): not through a
    link at its name, and plain, with one name and at most `limit` bytes."""
    folder = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    with qa.qa_session().Folder(path.parent, folder) as opened:
        return qa.read_own(opened, path.name, limit)


def own_folder(path: Path) -> None:
    """Make `path` if it's missing, readable only by its owner; refuse a link, a folder of
    another user, or one others can read."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise qa.Refused(f"{path} must be a folder of yours, not a link, that only you can read")


def clear(out: Path, *, delete: bool = True) -> None:
    """Delete `out`, the folder an earlier run of this chapter left, so the chapter can run
    again. Only DRY/CHAPTER or TAKES/CHAPTER, a folder of yours with no link on its path or
    in it, whose MARKER is a plain file of yours with one name that holds MARKER_TEXT.
    Anything else is refused in one line naming the folder, for you to delete by hand.
    SETUP/CHAPTER too, as a setup run writes it.
    With `delete=False`, only checks: a run refuses early, then deletes last."""

    def refuse(why: str) -> NoReturn:
        raise qa.Refused(f"{out} is there, but {why}; delete it by hand")

    def unreadable(error: OSError) -> NoReturn:
        refuse(f"a folder in it can't be read ({error.strerror})")

    if out.parent not in (DRY, TAKES, SETUP) or not A_NAME.fullmatch(out.name):
        refuse(f"it isn't a chapter's folder in {DRY}, {TAKES} or {SETUP}")
    if os.path.realpath(out) != os.path.abspath(out):
        refuse("a link is on its path")
    info = os.lstat(out)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        refuse("it isn't a folder of yours")
    for where, folders, files in os.walk(out, onerror=unreadable):
        if any(os.path.islink(os.path.join(where, name)) for name in folders + files):
            refuse("it holds a link")
    try:
        marker = os.lstat(out / MARKER)
    except FileNotFoundError:
        refuse("it has no marker from a run of the recorder")
    if not stat.S_ISREG(marker.st_mode) or marker.st_nlink != 1 or marker.st_uid != os.getuid():
        refuse("its marker isn't a plain file of yours with one name")
    try:
        text = read_file(out / MARKER, len(MARKER_TEXT))
    except (qa.Refused, qa.qa_session().Refused, OSError, UnicodeDecodeError):
        text = None
    if text != MARKER_TEXT:
        refuse("its marker isn't the recorder's")
    if not shutil.rmtree.avoids_symlink_attacks:  # it would follow a link made after the walk
        refuse("this system can't delete a folder without following links")
    if delete:
        shutil.rmtree(out)


def current(shots: dict[str, Any]) -> None:
    """Refuse a shots.json older than what build.py made it from: its `inputs` map each
    file's path in the checkout to the sha256 build.py read, or None for one it looked for
    and didn't find. A missing record, a changed or gone file, or one there now that wasn't,
    is refused in one line. The recorder never runs build.py itself."""
    inputs = shots.get("inputs")
    if not isinstance(inputs, dict) or BUILD not in inputs:
        raise qa.Refused(STALE)
    for name, digest in inputs.items():
        parts = name.split("/")
        if not all(A_PART.fullmatch(part) for part in parts):
            raise qa.Refused(f"shots.json names an input outside the checkout: {name!r}")
        path = REPO.joinpath(*parts)
        if not os.path.lexists(path):
            if digest is not None:
                raise qa.Refused(STALE)
        elif (
            digest is None
            or hashlib.sha256(read_file(path, 1 << 20).encode("utf-8")).hexdigest() != digest
        ):
            raise qa.Refused(STALE)


def chapter(name: str, text: str) -> dict[str, Any]:
    """The chapter `name` of shots.json, refused while it can't be recorded as planned."""
    if not A_NAME.fullmatch(name):
        raise qa.Refused(f"{name!r} isn't a chapter name: a to z, 0 to 9 and -")
    shots = json.loads(text)
    if shots["pending"]:
        raise qa.Refused(f"docs rows wait for their shot: {', '.join(sorted(shots['pending']))}")
    for c in shots["chapters"]:
        if c["name"] == name:
            bad = [s["name"] for s in c["shots"] if not A_NAME.fullmatch(s["name"])]
            if bad:
                raise qa.Refused(f"{bad[0]!r} isn't a shot name: a to z, 0 to 9 and -")
            empty = [s["name"] for s in c["shots"] if "card" not in s and not s["steps"]]
            if empty:
                raise qa.Refused(f"{name}: these shots have no steps yet: {', '.join(empty)}")
            return c
    raise qa.Refused(f"shots.json has no chapter {name!r}")


def steps(shot: dict[str, Any], root: Path | None = None) -> list[tuple[int, str, str]]:
    """The shot's steps as qa_browser parses them, with the recorder's own refusals, each
    with its number in the shot list, which a cut or a cue names: a comment numbers none.
    An upload's file is judged in `root`: the demo's root (the default) as a run reads it,
    or the demo's own folder before prepare() copies from it."""
    out = []
    for n, line in enumerate(shot["steps"]):
        where = f"{shot['name']} step {n}"
        step = qa.parse_line(line, where, ROOT if root is None else root)
        if step is None:
            continue
        verb, arg = step
        target = arg.partition(" ::")[0]
        if verb == "click" and NO_CLICK.search(arg):
            raise qa.Refused(f"{where}: the recorder never clicks Copy or Download")
        if verb in ("click", "fill", "upload") and NO_FILL.search(target):
            raise qa.Refused(f"{where}: the recorder never fills an endpoint or key field")
        out.append((n, verb, arg))
    return out


def uploads(chap: dict[str, Any]) -> list[str]:
    """The names of the documents the chapter's upload steps give the page, each
    documents/NAME: prepare copies only these, so a stray file there stops no chapter."""
    names = []
    for shot in chap.get("shots", []):
        for line in shot.get("steps", []):
            verb, _, arg = line.strip().partition(" ")
            if verb != "upload":
                continue
            value = (qa.fill_parts(arg) or ("", ""))[1]
            name = value.removeprefix(f"{DOCUMENTS}/")
            if name == value or not DOCUMENT.fullmatch(name):
                raise qa.Refused(f"{shot['name']}: the recorder uploads only documents/NAME")
            names.append(name)
    return sorted(set(names))


def setup_lines(chap: dict[str, Any]) -> list[tuple[str, str, str]]:
    """The chapter's setup lines, each as (command, its args, the pairs' name), as `clarity
    chat --json` takes a command. Only `/vector make NAME PROFILE` and `/track NAME PROFILE`,
    on names alone: a setup runs outside the sandbox, so it runs no other command."""
    out = []
    for line in chap.get("setup", []):
        found = SETUP_LINE.fullmatch(line) if isinstance(line, str) else None
        if found is None:
            raise qa.Refused(
                f"{line!r} isn't a setup line the recorder runs:"
                " /vector make NAME PROFILE or /track NAME PROFILE"
            )
        command = found[1].split()[0]
        out.append((command, line.removeprefix(f"/{command} "), found[2]))
    return out


def outside(text: str) -> str | None:
    """The first path in `text` that isn't in the demo's root, or None. A setup's notices
    go on a card, where a path may only be the demo's own: never one in your home."""
    roots = {os.path.abspath(ROOT), os.path.realpath(ROOT)}
    for found in A_PATH.finditer(text):
        path = found[1].rstrip(".,;:!?)]}'\"")
        if path.startswith("~"):
            return path
        normal = os.path.normpath(path)
        if not any(normal == root or normal.startswith(root + os.sep) for root in roots):
            return path
    return None


def own_bytes(folder: Folder, name: str) -> bytes:
    """The file `name` in `folder`, read as qa_browser's read_own reads one, but as bytes (a
    vector is binary): never through a link, a plain file with one name, at most FILE_MAX."""
    path = folder.path / name
    odd = f"{path} isn't a plain file of at most {FILE_MAX} bytes with one name"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(name, flags, dir_fd=folder.fd), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > FILE_MAX:
                raise qa.Refused(odd)
            data = f.read(FILE_MAX + 1)  # it may have grown since
    except OSError as e:
        raise qa.Refused(f"{odd} ({e.strerror})") from e
    if len(data) > FILE_MAX:
        raise qa.Refused(odd)
    return data


def copy_local(source: Folder, target: Folder) -> list[str]:
    """Copy local/vectors/ and local/profiles/ from `source` to `target`: what a setup's
    lines wrote, from the root to the setup's folder, then from there to a run's root.
    Every file is read before any is written, so a refusal copies nothing. Their names."""
    files = []
    for part in LOCAL:
        with source.sub(Path("local", part), make=False) as folder:
            for name in sorted(folder.names()):
                if not A_FILE.fullmatch(name):
                    raise qa.Refused(f"{folder.path / name} isn't a file name a setup writes")
                files.append((part, name, own_bytes(folder, name)))
    for part, name, data in files:
        with target.sub(Path("local", part)) as folder:
            folder.write(name, data)
    return [name for _, name, _ in files]


def local_names(folder: Path) -> list[str]:
    """The names of the files a setup copied into `folder`, which the end check notes: a
    vector's record names the weights it was made from, in your cache, and never reaches the
    video. The page that shows what it holds is checked live."""
    return [
        name
        for part in LOCAL
        if (folder / "local" / part).is_dir()
        for name in os.listdir(folder / "local" / part)
    ]


def read_events(stream: IO[str], log: Any, events: queue.Queue[dict[str, Any] | None]) -> None:
    """Each line Clarity prints, to the transcript; each JSON event, to `events`; then None."""
    try:
        for line in stream:
            log.write(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue  # a warning on stderr, say: the transcript has it
            if isinstance(event, dict):
                events.put(event)
    finally:
        events.put(None)


def run_setup(
    lines: list[tuple[str, str, str]], out: Folder, run: Run, checks: Any, denied: Any
) -> list[str]:
    """Run the setup's lines in `clarity chat --json` on the demo's root, as a person types
    them in a chat, each after the one before has its result. Clarity's output goes to
    transcript.txt; the files the lines wrote below local/ are copied to `out`; then what
    each command printed, its notices, to setup.jsonl, last, for a card. Stops at a
    command's error, at a notice with a denied term or a path outside the root, at the
    end of Clarity's output, and at the deadline; then Clarity is stopped as Ctrl-C does.
    The names of the files copied."""
    env = {  # as qa_browser starts `clarity ui`: no downloads, the cache it checked
        **os.environ,
        **qa.qa_session().hub_env(),
        "PYTHONUNBUFFERED": "1",
        "CLARITY_REQUIRE_LLAMA_CPP_DIR": str(REPO / "vendor" / "llama.cpp"),
    }
    said: list[dict[str, str]] = []
    with qa.create(out, "transcript.txt", "x") as file:
        log = qa.Transcript(file)
        qa.stop_on_signals()
        clarity = subprocess.Popen(
            [str(CLARITY), "--root", str(ROOT), "chat", "--json"],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert clarity.stdin is not None and clarity.stdout is not None
        events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        reader = threading.Thread(
            target=read_events, args=(clarity.stdout, log, events), daemon=True
        )
        reader.start()
        try:
            for n, (command, args, _) in enumerate(lines, 1):
                sent = json.dumps({"command": command, "args": args, "id": n})
                log.write(f"[demo: sent {sent}]\n")
                clarity.stdin.write(sent + "\n")
                clarity.stdin.flush()
                while True:
                    run.check()
                    try:
                        event = events.get(timeout=1)
                    except queue.Empty:
                        continue
                    if event is None:
                        raise Stop(
                            f"clarity chat ended before /{command}'s result; see transcript.txt"
                        )
                    if event.get("event") == "error":
                        raise Stop(
                            f"/{command} failed ({event.get('type')}: {event.get('message')})"
                        )
                    if event.get("event") == "notice":
                        text = str(event.get("text", ""))
                        if outside(text) is not None:
                            raise Stop(
                                f"/{command} printed a path outside the demo's root;"
                                " see transcript.txt"
                            )
                        if found := checks.hits(text, denied):
                            raise Stop(
                                f"/{command} printed a denied term ({', '.join(found)});"
                                " see transcript.txt"
                            )
                        said.append({"command": command, "text": text})
                    if event.get("event") == "result" and event.get("id") == n:
                        break
            clarity.stdin.close()  # the end of input: Clarity quits
            while True:
                run.check()
                try:
                    status = clarity.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if status != 0:
                raise Stop(f"clarity chat exited with status {status}; see transcript.txt")
        finally:
            # As clarity_ui stops `clarity ui`: a second Ctrl-C, or a timeout's SIGTERM,
            # during the wait must not skip the kill. The handlers are put back after.
            ignored = {}
            for name in ("SIGTERM", "SIGHUP", "SIGINT"):  # Windows has no SIGHUP
                if (signum := getattr(signal, name, None)) is not None:
                    ignored[signum] = signal.signal(signum, signal.SIG_IGN)
            try:
                if clarity.poll() is None:
                    with contextlib.suppress(OSError):
                        clarity.stdin.close()
                    clarity.send_signal(signal.SIGINT)  # as Ctrl-C in its terminal
                    try:
                        clarity.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        clarity.kill()
                        clarity.wait()
                reader.join(timeout=5)
                log.write(f"\n[demo: clarity chat exited with status {clarity.returncode}]\n")
            finally:
                for signum, handler in ignored.items():
                    if handler is not None:  # None: set outside Python, so not put back
                        signal.signal(signum, handler)
    with qa.qa_session().Folder.reach(DEMO, ROOT, make=False) as root:
        names = copy_local(root, out)
    # As the card draws it: a term with a curly apostrophe must match here, not hide in a
    # \u escape.
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in said)
    qa.new_file(out, "setup.jsonl", text)
    return names


def own_text(own: Path, path: Path) -> str | None:
    """The file at `path` below `own`, as text; None if it or a folder on the way isn't
    there. Read as Folder.read reads one: a plain UTF-8 file with one name, never through
    a link, and neither `own` nor a folder on the way may be a link."""
    if os.path.realpath(own) != os.path.abspath(own):
        raise qa.Refused(f"{own} must name its folder without a link")
    with contextlib.ExitStack() as stack:
        here = stack.enter_context(qa.qa_session().Folder.open(own))
        for part in path.parent.parts:
            if (found := here.find(part)) is None:  # find refuses a link
                return None
            here = stack.enter_context(found)
        return None if here.lstat(path.name) is None else here.read(path.name)


def prepare(chap: dict[str, Any], repo: Path = REPO, base: Path = DEMO, own: Path = OWN) -> None:
    """The demo's root, base/root, rebuilt but for its weights, each checked by hash."""
    from clarity_chat.files import sha256_file
    from clarity_chat.models import weights_path

    session = qa.qa_session()
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    official = [m for m in chap.get("models", []) if m in OFFICIAL]
    if missing := [m for m in (*MODELS, *official) if m not in lock["models"]]:
        raise qa.Refused(f"{', '.join(missing)} not fetched: run uv run clarity fetch NAME")
    for name in chap["profiles"]:
        if not qa.NAME.fullmatch(name):
            raise qa.Refused(f"{name!r} isn't a profile name")
    # The demo's own files, read before the root is wiped: a refusal keeps the last root.
    mine = {name: own_text(own, Path("profiles", f"{name}.toml")) for name in chap["profiles"]}
    labels = own_text(own, LABELS)
    texts = {}
    for name in uploads(chap):
        if (text := own_text(own, DOCUMENTS / name)) is None:
            raise qa.Refused(f"{DOCUMENTS / name} isn't in {own}")
        texts[name] = text
    pairs = {}  # the pairs each /vector make line reads, as the brief chapter types them
    for command, _, name in setup_lines(chap):
        if command == "vector":
            if (text := own_text(own, Path("local", "pairs", f"{name}.toml"))) is None:
                raise qa.Refused(f"local/pairs/{name}.toml isn't in {own}")
            pairs[name] = text
    with session.Folder.reach(base, base / "root") as top:
        session.no_links(top)
        session.left_server(top)  # a crashed run's server record stays until someone checks it
        for name in top.names():
            if name != "models":
                top.remove(name)
        top.write("defaults.toml", repo / "defaults.toml")
        tables = (
            f"[{m}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in shipped[m].items())
            for m in (*MODELS, *official)
        )
        top.write("models.toml", "\n".join(tables).encode())
        top.write("shortlist.toml", session.shortlist_for(repo, {*MODELS, *official}))
        entries = {}
        for m in MODELS:
            gguf = lock["models"][m]["gguf"]
            source = weights_path(repo, lock["models"][m])  # `~/...` as Clarity reads it
            if source.name in ("", ".", ".."):
                raise qa.Refused(f"models.lock names no file for {m}")
            entries[m] = {
                **lock["models"][m],
                "gguf": {**gguf, "path": f"models/{m}/{source.name}"},
            }
            with top.sub(Path("models", m)) as folder:
                if folder.sha256(source.name) != gguf["sha256"]:
                    if sha256_file(source) != gguf["sha256"]:
                        raise qa.Refused(f"{m}'s weights don't match models.lock: clarity verify")
                    folder.write(source.name, source, keep_time=True)
                # The copy's own size and time: a start that finds another one writes
                # local/models.lock, which the page's steps refuse.
                entries[m] = session.on_disk(entries[m], folder.lstat(source.name), source)
        for m in official:  # 16 GB, read where the fetch put them: check_cache, below
            entries[m] = lock["models"][m]
        top.write(
            "models.lock", (json.dumps({**lock, "models": entries}, indent=2) + "\n").encode()
        )
        with top.sub("profiles") as profiles:
            for name, text in mine.items():
                shipped_profile = repo / "profiles" / f"{name}.toml"
                profiles.write(f"{name}.toml", shipped_profile if text is None else text.encode())
        with top.sub(DOCUMENTS) as documents:
            for name, text in texts.items():
                documents.write(name, text.encode())
        if labels is not None:
            with top.sub(LABELS.parent) as local:
                local.write(LABELS.name, labels.encode())
        if pairs:
            with top.sub(Path("local", "pairs")) as folder:
                for name, text in pairs.items():
                    folder.write(f"{name}.toml", text.encode())
        session.check_server_toml(top, repo, True)
        if official:  # Transformers reads them outside the root: each must be the cache's own
            session.check_cache(top)


def checkout_state(repo: Path = REPO) -> dict[str, Any]:
    """The checkout's commit, and whether a tracked file has changed, as Clarity's own
    records count a checkout's changes. A run's commit.json holds it for the title card.

    The recorder runs outside the sandbox, so git must run no program the checkout names.
    The flags turn off the fsmonitor program, hooks and the index write, and
    GIT_NO_LAZY_FETCH a fetch of a missing object. git 2.44 and later read that variable and
    older git ignores it, where the --no-lazy-fetch flag would be refused. git reads only the
    checkout's own config, with no other GIT_* variable. A git folder elsewhere or a
    submodule, each with a config of its own, is refused. A filter driver can then come only
    from .git/config."""

    def git(*args: str) -> str:
        try:
            done = subprocess.run(
                ["/usr/bin/git", "-C", str(repo), "--no-optional-locks",
                 "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30, env={
                    "PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "LANG": "C",
                    "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1",
                },
            )  # fmt: skip
        except subprocess.TimeoutExpired as e:
            raise qa.Refused(f"git couldn't read {repo}'s commit: git didn't answer in 30 s") from e
        if done.returncode != 0:
            raise qa.Refused(f"git couldn't read {repo}'s commit: {done.stderr.strip()}")
        return done.stdout.strip()

    head = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise qa.Refused(f"git's answer for {repo}'s HEAD isn't a commit of 40 hex digits")
    dot_git = repo / ".git"
    if dot_git.is_symlink() or not dot_git.is_dir():
        raise qa.Refused(f"{dot_git} isn't a plain folder, so the recorder won't read it")
    commondir = dot_git / "commondir"
    if commondir.is_symlink() or commondir.exists():
        raise qa.Refused(f"{dot_git} has a commondir, so the recorder won't read it")
    if any(line.startswith("160000 ") for line in git("ls-files", "--stage").splitlines()):
        raise qa.Refused(f"{repo}'s index has a submodule, so the recorder won't read it")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=dirty")
    return {"commit": head, "dirty": bool(dirty)}


def output_ids(root: Path = ROOT) -> list[list[int]]:
    """Each call's output token IDs in the root's chat logs, in the order the calls ended. A
    line still being written is read on the next look."""
    calls = []
    for path in sorted((root / "logs").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("type") != "call":
                continue
            if "output_ids" not in record:
                raise Stop(f"{path.name} has a call with no output token IDs")
            calls.append((record["time"], record["output_ids"]))
    return [ids for _, ids in sorted(calls, key=lambda call: call[0])]


def compare(got: list[list[int]], dry: list[list[int]], done: bool = False) -> None:
    for k, ids in enumerate(got, 1):
        if k > len(dry) or ids != dry[k - 1]:
            raise Stop(f"call {k}'s output token IDs differ from the dry pass's")
    if done and len(got) != len(dry):
        raise Stop(f"the take made {len(got)} calls and the dry pass {len(dry)}")


class Recording:
    """One run: the frames from Chrome's screencast, the shots' times, the checks."""

    def __init__(
        self,
        page: Page,
        out: Folder,
        events: IO[str],
        frames: IO[str],
        expected: Any,
        denied: Any,
        run: Run,
    ) -> None:
        self.page, self.out, self.events, self.frames = page, out, events, frames
        self.expected = expected  # the dry pass's output token IDs; None in the dry pass
        self.guard, self.start = guard(), time.monotonic()
        self.denied, self.count, self.actions = denied, 0, 0
        self.shared, self.broken = run, ""  # not self.run, which would hide run()

    def now(self) -> float:
        return time.monotonic() - self.start

    def event(self, **fields: Any) -> None:
        self.events.write(json.dumps({"t": fields.pop("t", self.now()), **fields}) + "\n")
        self.events.flush()

    def on_frame(self, params: dict[str, Any]) -> None:
        """Playwright re-raises an error from here where nothing traces it, so it's kept
        for check() instead."""
        try:
            name = f"{self.count:06d}.png"
            with self.out.sub("frames", make=False) as folder:
                qa.new_file(folder, name, base64.b64decode(params["data"]))
            self.frames.write(json.dumps({"t": self.now(), "file": name}) + "\n")
            self.count += 1
            self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
        except Exception as e:  # noqa: BLE001 - any error, kept for check()
            self.broken = self.broken or f"a frame wasn't saved: {qa.scrub(repr(e))}"

    def screencast(self) -> None:
        self.cdp = cdp = self.page.context.new_cdp_session(self.page)
        cdp.on("Page.screencastFrame", self.on_frame)
        cdp.send("Page.startScreencast", {"format": "png", "maxWidth": 1280, "maxHeight": 900})
        for _ in range(50):
            if self.count:
                return
            self.page.wait_for_timeout(100)
        raise Stop("Chrome's screencast sent no frame in 5 seconds")

    def check(self) -> None:
        if self.broken:
            raise Stop(self.broken)
        self.shared.check()
        if (why := qa.moved(self.out.path, self.out.path / "frames")) is not None:
            raise Stop(why)
        body = self.page.locator("body")
        if found := self.guard.hits(body.inner_text() + "\n" + body.aria_snapshot(), self.denied):
            self.shared.leaked = True  # main() deletes the folder however the run ends
            raise Leak(f"the page showed {', '.join(found)}")
        if self.expected is not None:
            compare(output_ids(), self.expected)

    def step(self, verb: str, arg: str) -> None:
        """A wait in one-second slices, each checked; any other step as qa_browser runs it."""
        self.actions += 1
        if verb not in ("wait", "gone", "sleep"):
            # The root isn't in the checkout: an upload's walk starts at the demo's folder.
            qa.run_step(self.page, verb, arg, self.out, self.actions, ROOT, base=DEMO)
            return
        until = self.now() + (float(arg) if verb == "sleep" else qa.WAIT_MS / 1000)
        while True:
            self.check()
            left = until - self.now()
            if verb == "sleep":
                if left <= 0:
                    return
                self.page.wait_for_timeout(min(1.0, left) * 1000)
                continue
            try:
                state = "hidden" if verb == "gone" else "visible"
                self.page.wait_for_selector(arg, state=state, timeout=1000)
                return
            except qa.page_error():
                if left <= 0:
                    raise

    def run(self, chap: dict[str, Any]) -> None:
        for shot in chap["shots"]:
            if "card" in shot:
                continue
            self.event(event="shot", shot=shot["name"])
            for n, verb, arg in steps(shot):
                began = self.now()
                self.event(t=began, event="step", shot=shot["name"], n=n)
                self.step(verb, arg)
                if label := shot["cuts"].get(str(n)):
                    self.event(t=began, event="cut", end=self.now(), label=label)
                self.check()
                if self.expected is None:
                    qa.shot(self.page, self.out, f"{self.actions:03d}-{shot['name']}")
        self.event(event="end")
        if self.expected is not None:
            compare(output_ids(), self.expected, done=True)


def record(chap: dict[str, Any], out: Path, expected: Any, denied: Any, run: Run) -> None:
    os.mkdir(out / "frames", 0o700)
    with (
        qa.qa_session().Folder.open(out) as folder,
        qa.create(folder, "transcript.txt", "x") as file,
        qa.create(folder, "events.jsonl", "x") as events,
        qa.create(folder, "frames.jsonl", "x") as frames,
    ):
        log = qa.Transcript(file)
        qa.stop_on_signals()
        with qa.clarity_ui(ROOT, log) as started:
            if started is None:
                raise Stop("clarity ui gave no link; see transcript.txt")
            with qa.chrome(log) as page:
                page.emulate_media(color_scheme="light", reduced_motion="reduce")
                qa.load(page, started[1])
                take = Recording(page, folder, events, frames, expected, denied, run)
                take.screencast()
                take.run(chap)
        if expected is None:
            qa.new_file(folder, "output_ids.json", json.dumps(output_ids()) + "\n")


def main(argv: list[str] | None = None) -> int:
    run = Run(deadline=time.monotonic() + DEADLINE_S)
    parser = argparse.ArgumentParser(description="Record one chapter of the demo video.")
    parser.add_argument("kind", choices=("setup", "dry", "take"))
    parser.add_argument("chapter")
    args = parser.parse_args(argv)
    out = {"setup": SETUP, "dry": DRY, "take": TAKES}[args.kind] / args.chapter
    run.phase = "setup" if args.kind == "setup" else "page"
    checks = guard()
    try:
        denied = checks.terms()
    except checks.Refused as e:
        print(f"demo: {e}", file=sys.stderr)
        return 2
    for line in checks.set_aside(denied):
        print(f"demo: {line}", file=sys.stderr)
    try:
        for folder in (DEMO, ROOT, DRY, TAKES, SETUP):
            own_folder(folder)
        text = read_file(SHOTS, 1 << 20)
        current(json.loads(text))
        chap = chapter(args.chapter, text)
        for shot in chap["shots"]:
            steps(shot, OWN)  # the root is rebuilt from OWN only after this check
        lines = setup_lines(chap)
        made = SETUP / args.chapter
        if args.kind == "setup" and not lines:
            raise qa.Refused(f"{args.chapter} has no setup lines")
        if args.kind == "setup":  # what was recorded on the setup this would replace
            if there := [
                str(f / args.chapter) for f in (DRY, TAKES) if os.path.lexists(f / args.chapter)
            ]:
                were, them = ("was", "it") if len(there) == 1 else ("were", "them")
                raise qa.Refused(
                    f"{' and '.join(there)} {were} recorded on the setup this would replace:"
                    f" delete {them} first"
                )
        if args.kind != "setup" and lines:
            if not os.path.lexists(made / "setup.jsonl"):
                raise qa.Refused(
                    f"{args.chapter} has setup lines: run demo_record.py setup {args.chapter} first"
                )
            # The setup's end check, again: the page starts from what it wrote.
            noted = ("transcript.txt", *local_names(made))
            if found := checks.check(made, denied, noted=noted)[0]:
                raise qa.Refused(f"the setup failed its end check ({', '.join(found)})")
        state = checkout_state()
        if os.path.lexists(out):  # refused before prepare() wipes the root
            clear(out, delete=False)
        if (free := shutil.disk_usage(DEMO).free // 10**9) < FREE_GB:
            raise qa.Refused(f"only {free} GB free for {DEMO}; a run needs {FREE_GB} GB")
        expected = None
        if args.kind == "take":
            expected = json.loads(read_file(DRY / args.chapter / "output_ids.json", 1 << 24))
            # The dry pass's end check, again: a take would record the same pages.
            if found := checks.check(DRY / args.chapter, denied, noted=("transcript.txt",))[0]:
                raise qa.Refused(f"the dry pass failed its end check ({', '.join(found)})")
        prepare(chap)
        if os.path.lexists(out):  # last, so a refused run keeps the earlier one's folder
            clear(out)
            print(
                f"demo: deleted {out}, which an earlier run of this chapter left", file=sys.stderr
            )
        os.mkdir(out, 0o700)
        with qa.qa_session().Folder.open(out) as folder:  # first, before anything else
            qa.new_file(folder, MARKER, MARKER_TEXT)
            qa.new_file(folder, "commit.json", json.dumps(state) + "\n")
        if args.kind != "setup" and lines:
            with (
                qa.qa_session().Folder.reach(DEMO, made, make=False) as source,
                qa.qa_session().Folder.reach(DEMO, ROOT) as root,
            ):
                copy_local(source, root)
    except FileExistsError:
        print(f"demo: {out} is there already; delete it first", file=sys.stderr)
        return 2
    except (qa.Refused, qa.qa_session().Refused, OSError) as e:
        print(f"demo: {e}", file=sys.stderr)
        return 2
    try:
        if args.kind == "setup":
            with qa.qa_session().Folder.open(out) as folder:
                run_setup(lines, folder, run, checks, denied)
        else:
            record(chap, out, expected, denied, run=run)
        # The page was checked live; its files weren't. Clarity's output in transcript.txt
        # never reaches the video, so a hit there is noted, not failed; so is one in the
        # files a setup wrote (see local_names).
        noted = ("transcript.txt", *local_names(out))
        found, noted = checks.check(out, denied, noted=noted)
        for line in found + [f"{line} (noted, not failed)" for line in noted]:
            print(f"demo: {line}", file=sys.stderr)
        return 1 if found else 0
    except (qa.page_error(), OSError, qa.Refused, qa.qa_session().Refused) as e:
        print(f"demo: {qa.scrub(str(e))}", file=sys.stderr)
        return 1
    finally:
        print(f"demo: {checks.counted(denied)}", file=sys.stderr)
        if run.leaked:
            try:
                shutil.rmtree(out)
                print(f"demo: {out} is deleted", file=sys.stderr)
            except OSError as e:
                print(
                    f"demo: {out} showed a denied term and couldn't be deleted"
                    f" ({qa.scrub(str(e))}); delete it before sharing anything",
                    file=sys.stderr,
                )
        running = (
            ("llama-server", "llama-server"),
            ("clarity ui", f"clarity --root {ROOT} ui"),
            ("clarity chat", f"clarity --root {ROOT} chat"),
        )
        for name, pattern in running:
            found = subprocess.run(["/usr/bin/pgrep", "-f", pattern], capture_output=True)
            if found.returncode == 0:
                print(
                    f"demo: a {name} is still running; stop it by hand",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    raise SystemExit(main())
