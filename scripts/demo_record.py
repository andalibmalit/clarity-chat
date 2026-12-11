"""Record one chapter of the demo video from Clarity's web interface: the page's frames and
when each shot starts, for tools/demo-video/assemble.py. Run it as a command of its own,
outside an agent's sandbox (below), after `uv sync --extra hf --group browser`:

    uv run --project REPO --no-sync python REPO/scripts/demo_record.py dry CHAPTER
    uv run --project REPO --no-sync python REPO/scripts/demo_record.py take CHAPTER

REPO is the checkout's absolute path. An AI agent's shell can be confined to a restricted
environment, its sandbox, such as Claude Code's sandbox, which limits the files it reads and
writes. The recorder drives Chrome, so it is meant to run outside that sandbox, with its
command allowed (allowlisted) past it by the user. The allowlist matches the command's text,
so a relative path would run whatever scripts/demo_record.py the caller's folder holds.

Reads tools/demo-video/out/shots.json (build.py writes it) and refuses a chapter or shot
name that isn't a to z, 0 to 9 and hyphens, a chapter while a docs row is pending or a
page shot has no steps, a run's folder that is already there (delete it first), a take
whose dry pass fails the guard's end check, and a run with less than FREE_GB free. Then
rebuilds the demo's root, /Users/Shared/clarity-demo/root, from the checkout: the three
models below, the chapter's profiles and server.toml; its logs start empty each run. Then
starts `clarity ui` and Chrome through scripts/qa_browser.py's guards and runs each shot's
step lines, in that driver's grammar, while Chrome's screencast saves the page's frames:
never the screen.

`dry` writes /Users/Shared/clarity-demo/dry/CHAPTER/: the frames, a screenshot with its
text after each action, and each call's output token IDs. `take` writes
/Users/Shared/clarity-demo/takes/CHAPTER/ and stops when a call's output token IDs differ
from the dry pass's.

Each second and after each action the page's text goes through tools/demo-video/guard.py;
a hit deletes the folder, however the run then ends. At the end the guard reads the
folder's text files too, and a hit there fails the run and names the file. Waits are on
the page, never on the narration; a step's wait marked in the shot list as a cut is
written as one, for a card that says so. The recorder never clicks Copy or Download, and
never fills an endpoint, key, token or password field. It stops DEADLINE_S after it
starts, so its cleanup runs inside a foreground command's 10 minutes, then names any
llama-server or demo `clarity ui` still running: stopping one is yours to do.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import qa_browser as qa

if TYPE_CHECKING:
    from playwright.sync_api import Page
    from qa_session import Folder

REPO = qa.REPO
DEMO = Path("/Users/Shared/clarity-demo")
ROOT, DRY, TAKES = DEMO / "root", DEMO / "dry", DEMO / "takes"
SHOTS = REPO / "tools" / "demo-video" / "out" / "shots.json"
OWN = REPO / "tools" / "demo-video" / "root"  # the demo's own profiles, over the shipped ones
DOCUMENTS = Path("documents")  # below OWN and the root: the files the documents chapter uploads
LABELS = Path("local", "labels.toml")  # below OWN and the root: the demo's label sets
MODELS = ("gemma-4-e4b", "smollm2-135m-instruct", "bge-m3")  # as build.py's MODELS
DEADLINE_S = 8 * 60
FREE_GB = 20  # the weights' copy is about 6 GB, and the frames have no cap of their own
A_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")  # a chapter's or shot's name, as files
NO_CLICK = re.compile(r"\b(copy|download)\b", re.IGNORECASE)
NO_FILL = re.compile(r"\b(endpoint|url|api|key|token|secret|password)\b", re.IGNORECASE)


@dataclass
class Run:
    """What main() and the recording share: the deadline, and whether the page leaked."""

    deadline: float
    leaked: bool = False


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


def steps(shot: dict[str, Any]) -> list[tuple[str, str]]:
    """The shot's steps as qa_browser parses them, with the recorder's own refusals."""
    out = []
    for n, line in enumerate(shot["steps"]):
        where = f"{shot['name']} step {n}"
        step = qa.parse_line(line, where, ROOT)
        if step is None:
            continue
        verb, arg = step
        target = arg.partition(" ::")[0]
        if verb == "click" and NO_CLICK.search(arg):
            raise qa.Refused(f"{where}: the recorder never clicks Copy or Download")
        if verb in ("click", "fill", "upload") and NO_FILL.search(target):
            raise qa.Refused(f"{where}: the recorder never fills an endpoint or key field")
        out.append(step)
    return out


def own_texts(own: Path, folder: Path) -> dict[str, str]:
    """The files of the folder `folder` below `own`, by name, as text; none if it isn't
    there. Each is read as Folder.read reads one: a plain UTF-8 file with one name, never
    through a link. Neither `own` nor the folder may be or hold a link, and the folder
    holds files only."""
    if os.path.realpath(own) != os.path.abspath(own):
        raise qa.Refused(f"{own} must name its folder without a link")
    with contextlib.ExitStack() as stack:
        here = stack.enter_context(qa.qa_session().Folder.open(own))
        for part in folder.parts:
            if (found := here.find(part)) is None:  # find refuses a link
                return {}
            here = stack.enter_context(found)
        return {name: here.read(name) for name in sorted(here.names())}


def toml_value(value: Any) -> str:
    """A shortlist.toml value written back: text, true or false, a date, or a table of these."""
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (str, bool)):
        return json.dumps(value)  # a JSON string is a TOML basic string
    raise qa.Refused(f"shortlist.toml has a value the recorder can't copy: {value!r}")


def shortlist(text: str) -> bytes:
    """The shipped shortlist.toml with only the demo's models, since Clarity refuses one that
    names a model its models.toml doesn't have. A model left with no entry is dropped."""
    tables = []
    for model in tomllib.loads(text)["models"]:
        entries = [e for e in model.get("entries", []) if e["model"] in MODELS]
        if entries:
            rows = [(k, v) for k, v in model.items() if k != "entries"]
            tables.append("[[models]]\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in rows))
            for e in entries:
                rows = "".join(f"{k} = {toml_value(v)}\n" for k, v in e.items())
                tables.append("[[models.entries]]\n" + rows)
    return "\n".join(tables).encode()


def prepare(chap: dict[str, Any], repo: Path = REPO, base: Path = DEMO, own: Path = OWN) -> None:
    """The demo's root, base/root, rebuilt but for its weights, each checked by hash."""
    from clarity_chat.files import sha256_file
    from clarity_chat.models import weights_path

    session = qa.qa_session()
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    if missing := [m for m in MODELS if m not in lock["models"]]:
        raise qa.Refused(f"{', '.join(missing)} not fetched: run uv run clarity fetch NAME")
    with session.Folder.reach(base, base / "root") as top:
        session.no_links(top)
        session.left_server(top)  # a crashed run's server record stays until someone checks it
        for name in top.names():
            if name != "models":
                top.remove(name)
        top.write("defaults.toml", repo / "defaults.toml")
        tables = (
            f"[{m}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in shipped[m].items())
            for m in MODELS
        )
        top.write("models.toml", "\n".join(tables).encode())
        top.write("shortlist.toml", shortlist((repo / "shortlist.toml").read_text("utf-8")))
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
        top.write(
            "models.lock", (json.dumps({**lock, "models": entries}, indent=2) + "\n").encode()
        )
        with top.sub("profiles") as profiles:
            for name in chap["profiles"]:
                if not qa.NAME.fullmatch(name):
                    raise qa.Refused(f"{name!r} isn't a profile name")
                mine = own / "profiles" / f"{name}.toml"
                profiles.write(
                    f"{name}.toml", mine if mine.is_file() else repo / "profiles" / f"{name}.toml"
                )
        with top.sub(DOCUMENTS) as documents:
            for name, text in own_texts(own, DOCUMENTS).items():
                documents.write(name, text.encode())
        if (labels := own_texts(own, LABELS.parent).get(LABELS.name)) is not None:
            with top.sub(LABELS.parent) as local:
                local.write(LABELS.name, labels.encode())
        session.check_server_toml(top, repo, True)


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
        self.run, self.broken = run, ""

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
        if time.monotonic() > self.run.deadline:
            raise Stop(f"the {DEADLINE_S // 60}-minute deadline passed")
        if (why := qa.moved(self.out.path, self.out.path / "frames")) is not None:
            raise Stop(why)
        body = self.page.locator("body")
        if found := self.guard.hits(body.inner_text() + "\n" + body.aria_snapshot(), self.denied):
            self.run.leaked = True  # main() deletes the folder however the run ends
            raise Leak(f"the page showed {', '.join(found)}")
        if self.expected is not None:
            compare(output_ids(), self.expected)

    def step(self, verb: str, arg: str) -> None:
        """A wait in one-second slices, each checked; any other step as qa_browser runs it."""
        self.actions += 1
        if verb not in ("wait", "gone", "sleep"):
            qa.run_step(self.page, verb, arg, self.out, self.actions, ROOT)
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
            for n, (verb, arg) in enumerate(steps(shot)):
                began = self.now()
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
    parser.add_argument("kind", choices=("dry", "take"))
    parser.add_argument("chapter")
    args = parser.parse_args(argv)
    out = (DRY if args.kind == "dry" else TAKES) / args.chapter
    checks = guard()
    try:
        denied = checks.terms()
    except checks.Refused as e:
        print(f"demo: {e}", file=sys.stderr)
        return 2
    for line in checks.set_aside(denied):
        print(f"demo: {line}", file=sys.stderr)
    try:
        for folder in (DEMO, ROOT, DRY, TAKES):
            own_folder(folder)
        chap = chapter(args.chapter, read_file(SHOTS, 1 << 20))
        for shot in chap["shots"]:
            steps(shot)
        if os.path.lexists(out):  # before prepare() wipes the root
            raise FileExistsError(out)
        if (free := shutil.disk_usage(DEMO).free // 10**9) < FREE_GB:
            raise qa.Refused(f"only {free} GB free for {DEMO}; a run needs {FREE_GB} GB")
        expected = None
        if args.kind == "take":
            expected = json.loads(read_file(DRY / args.chapter / "output_ids.json", 1 << 24))
            # The dry pass's end check, again: a take would record the same pages.
            if found := checks.check(DRY / args.chapter, denied, noted=("transcript.txt",))[0]:
                raise qa.Refused(f"the dry pass failed its end check ({', '.join(found)})")
        prepare(chap)
        os.mkdir(out, 0o700)
    except FileExistsError:
        print(f"demo: {out} is there already; delete it first", file=sys.stderr)
        return 2
    except (qa.Refused, qa.qa_session().Refused, OSError) as e:
        print(f"demo: {e}", file=sys.stderr)
        return 2
    try:
        record(chap, out, expected, denied, run=run)
        # The page was checked live; its files weren't. Clarity's output in transcript.txt
        # never reaches the video, so a hit there is noted, not failed.
        found, noted = checks.check(out, denied, noted=("transcript.txt",))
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
        running = ("llama-server", "llama-server"), ("clarity ui", f"clarity --root {ROOT} ui")
        for name, pattern in running:
            found = subprocess.run(["/usr/bin/pgrep", "-f", pattern], capture_output=True)
            if found.returncode == 0:
                print(
                    f"demo: a {name} is still running; stop it by hand",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    raise SystemExit(main())
