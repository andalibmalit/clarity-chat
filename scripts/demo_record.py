"""Record one chapter of the demo video from Clarity's web interface: the page's frames and
when each shot starts, for tools/demo-video/assemble.py.

    uv run --group browser python scripts/demo_record.py dry CHAPTER
    uv run --group browser python scripts/demo_record.py take CHAPTER

Reads tools/demo-video/out/shots.json (build.py writes it) and refuses a chapter while a
docs row is pending or a page shot has no steps. Rebuilds the demo's root,
/Users/Shared/clarity-demo/root, from the checkout: the three models below, the chapter's
profiles and server.toml; its logs start empty each run. Then starts `clarity ui` and
Chrome through scripts/qa_browser.py's guards and runs each shot's step lines, in that
driver's grammar, while Chrome's screencast saves the page's frames: never the screen.

`dry` writes /Users/Shared/clarity-demo/dry/CHAPTER/: the frames, a screenshot with its
text after each action, and each call's output token IDs. `take` writes
/Users/Shared/clarity-demo/takes/CHAPTER/ and stops when a call's output token IDs differ
from the dry pass's. Either refuses a folder that is already there: delete it first.

Each second and after each action the page's text goes through tools/demo-video/guard.py;
a hit deletes the folder. Waits are on the page, never on the narration; a step's wait
marked in the shot list as a cut is written as one, for a card that says so. The recorder
never clicks Copy or Download, and never fills an endpoint, key, token or password field.
It stops after DEADLINE_S, so its cleanup runs inside a foreground command's 10 minutes,
then lists any llama-server still running: stopping one is the owner's step.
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
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import qa_browser as qa

if TYPE_CHECKING:
    from playwright.sync_api import Page

REPO = qa.REPO
DEMO = Path("/Users/Shared/clarity-demo")
ROOT, DRY, TAKES = DEMO / "root", DEMO / "dry", DEMO / "takes"
SHOTS = REPO / "tools" / "demo-video" / "out" / "shots.json"
OWN = REPO / "tools" / "demo-video" / "root"  # the demo's own profiles, over the shipped ones
MODELS = ("gemma-4-e4b", "smollm2-135m-instruct", "bge-m3")  # as build.py's MODELS
DEADLINE_S = 8 * 60
NO_CLICK = re.compile(r"\b(copy|download)\b", re.IGNORECASE)
NO_FILL = re.compile(r"\b(endpoint|url|api|key|token|secret|password)\b", re.IGNORECASE)


class Stop(qa.Refused):
    """The run stops; the folder stays, for a look at why."""


class Leak(Stop):
    """The page showed a denied term; the folder is deleted."""


def guard() -> Any:
    path = REPO / "tools" / "demo-video" / "guard.py"
    spec = importlib.util.spec_from_file_location("demo_guard", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def own_folder(path: Path) -> None:
    """Make `path` if it's missing, readable only by its owner; refuse a link, a folder of
    another user, or one others can read."""
    with contextlib.suppress(FileExistsError):  # stub
        os.mkdir(path)


def chapter(name: str, text: str) -> dict[str, Any]:
    """The chapter `name` of shots.json, refused while it can't be recorded as planned."""
    return json.loads(text)["chapters"][0]  # stub


def steps(shot: dict[str, Any]) -> list[tuple[str, str]]:
    """The shot's steps as qa_browser parses them, with the recorder's own refusals."""
    return []  # stub


def prepare(chap: dict[str, Any], repo: Path = REPO, base: Path = DEMO, own: Path = OWN) -> None:
    """The demo's root, base/root, rebuilt but for its weights, each checked by hash."""
    return None  # stub


def output_ids(root: Path = ROOT) -> list[list[int]]:
    """Each call's output token IDs in the root's chat logs, in the order the calls ended. A
    line still being written is read on the next look."""
    return []  # stub


def compare(got: list[list[int]], dry: list[list[int]], done: bool = False) -> None:
    return None  # stub


class Recording:
    """One run: the frames from Chrome's screencast, the shots' times, the checks."""

    def __init__(
        self, page: Page, out: Path, events: IO[str], frames: IO[str], expected: Any
    ) -> None:
        self.page, self.out, self.events, self.frames = page, out, events, frames
        self.expected = expected  # the dry pass's output token IDs; None in the dry pass
        self.guard, self.start = guard(), time.monotonic()
        self.denied, self.count, self.actions = self.guard.terms(), 0, 0
        self.deadline = self.start + DEADLINE_S

    def now(self) -> float:
        return time.monotonic() - self.start

    def event(self, **fields: Any) -> None:
        self.events.write(json.dumps({"t": fields.pop("t", self.now()), **fields}) + "\n")
        self.events.flush()

    def screencast(self) -> None:
        cdp = self.page.context.new_cdp_session(self.page)

        def frame(params: dict[str, Any]) -> None:
            name = f"{self.count:06d}.png"
            qa.new_file(self.out / "frames" / name, base64.b64decode(params["data"]))
            self.frames.write(json.dumps({"t": self.now(), "file": name}) + "\n")
            self.count += 1
            cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})

        cdp.on("Page.screencastFrame", frame)
        cdp.send("Page.startScreencast", {"format": "png", "maxWidth": 1280, "maxHeight": 900})
        for _ in range(50):
            if self.count:
                return
            self.page.wait_for_timeout(100)
        raise Stop("Chrome's screencast sent no frame in 5 seconds")

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise Stop(f"the {DEADLINE_S // 60}-minute deadline passed")
        if (why := qa.moved(self.out, self.out / "frames")) is not None:
            raise Stop(why)
        body = self.page.locator("body")
        if found := self.guard.hits(body.inner_text() + "\n" + body.aria_snapshot(), self.denied):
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


def record(chap: dict[str, Any], out: Path, expected: Any) -> None:
    os.mkdir(out / "frames", 0o700)
    with (
        qa.create(out / "transcript.txt", "x") as file,
        qa.create(out / "events.jsonl", "x") as events,
        qa.create(out / "frames.jsonl", "x") as frames,
    ):
        log = qa.Transcript(file)
        qa.stop_on_signals()
        with qa.clarity_ui(ROOT, log) as started:
            if started is None:
                raise Stop("clarity ui gave no link; see transcript.txt")
            with qa.chrome(log) as page:
                page.emulate_media(color_scheme="light", reduced_motion="reduce")
                qa.load(page, started[1])
                take = Recording(page, out, events, frames, expected)
                take.screencast()
                take.run(chap)
    if expected is None:
        qa.new_file(out / "output_ids.json", json.dumps(output_ids()) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record one chapter of the demo video.")
    parser.add_argument("kind", choices=("dry", "take"))
    parser.add_argument("chapter")
    args = parser.parse_args(argv)
    out = (DRY if args.kind == "dry" else TAKES) / args.chapter
    try:
        for folder in (DEMO, ROOT, DRY, TAKES):
            own_folder(folder)
        chap = chapter(args.chapter, qa.read_own(SHOTS, 1 << 20))
        for shot in chap["shots"]:
            steps(shot)
        expected = None
        if args.kind == "take":
            expected = json.loads(qa.read_own(DRY / args.chapter / "output_ids.json", 1 << 24))
        prepare(chap)
        os.mkdir(out, 0o700)
    except FileExistsError:
        print(f"demo: {out} is there already; delete it first", file=sys.stderr)
        return 2
    except (qa.Refused, qa.qa_session().Refused, OSError) as e:
        print(f"demo: {e}", file=sys.stderr)
        return 2
    try:
        record(chap, out, expected)
        return 0
    except (qa.page_error(), OSError, qa.Refused, qa.qa_session().Refused) as e:
        print(f"demo: {qa.scrub(str(e))}", file=sys.stderr)
        if isinstance(e, Leak):
            shutil.rmtree(out)
            print(f"demo: {out} is deleted", file=sys.stderr)
        return 1
    finally:
        left = subprocess.run(["/usr/bin/pgrep", "-lf", "llama-server"], capture_output=True)
        if left.returncode == 0:
            print("demo: a llama-server is still running; stopping it is the owner's step")


if __name__ == "__main__":
    raise SystemExit(main())
