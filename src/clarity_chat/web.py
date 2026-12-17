"""The web interface's server: a local page over the same command table as the terminal.

The route table, the checks and their reasons are in docs/design.md ("The web layer") and
docs/reference.md ("The web interface"). In short: the server listens on 127.0.0.1 only;
every response carries the security headers; the shell page and its static files hold no
data; every data route needs the per-start secret as a Bearer header, the exact Host, and
same-origin fetch metadata; a POST also needs the exact Origin and JSON. The secret comes to
the page in the link's fragment, which the server never sees.

One worker thread owns the Session (`Worker`): commands queue and run in order, as in
`clarity chat --json`, except those the command table lets run at once.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import html
import json
import math
import os
import queue
import re
import secrets
import socket
import sys
import threading
import tomllib
import traceback
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route
from starlette.types import Message, Receive, Scope, Send

from clarity_chat import maker, thinking
from clarity_chat import track as tracking
from clarity_chat.backends import CHECK_HELP, BackendError
from clarity_chat.backends.transformers_hf import FIXED_ORDER
from clarity_chat.cli import (
    APPLY_VECTOR,
    CHECK,
    CONTEXT_FULL,
    MACHINE_FACTS,
    NO_ANSWER_BOX,
    RETOKENIZED,
    SEND_VECTOR,
    compare_order,
    ending,
    flag_words,
    made_elsewhere,
    memory_line,
    profile_tags,
    visible_controls,
)
from clarity_chat.commands import (
    CALL_ID,
    COMMANDS,
    READS,
    REPLY_COMMANDS,
    UPLOAD_ID,
    Commands,
    earlier_reasoning_line,
    is_profile_name,
    model_starts,
    setting_text,
)
from clarity_chat.documents import (
    CONSIDERED,
    MAX_BYTES,
    NOTHING_SENT,
    SENTENCES,
    DocumentRefused,
    SearchRefused,
    checked_name,
    counted,
    document_name,
    how_words,
    more_than,
    problem_words,
    shown_score,
    slow_read,
    too_big,
    visible_bidi,
    way_out,
)
from clarity_chat.export import gaps, holds
from clarity_chat.json_chat import JsonChat
from clarity_chat.logs import unreadable
from clarity_chat.models import gb, mark_words, marked
from clarity_chat.profiles import (
    CHAT_KEYS,
    NAME_RULE,
    NEUTRAL,
    SETTING_HELP,
    SETTING_RANGES,
    TOKEN_GLOSS,
    ConfigError,
    joined,
    run_line,
    run_where,
    written,
)
from clarity_chat.replay import (
    CANNOT_CHANGE_OUTPUT,
    cancelled_refusal,
    compared_all,
    replay_notes,
)
from clarity_chat.session import (
    CONTEXT_WARN_FRACTION,
    NO_ANSWER,
    PREPARING,
    ContextError,
    Session,
)

PORT = 8765  # fixed, a constant: server.toml describes llama-server only
STATIC = Path(__file__).parent / "web_static"
STATIC_FILES = {  # nothing else is served: the name in the URL, its file and type
    "app.js": ("app.js", "text/javascript"),
    "app.css": ("app.css", "text/css"),
    "clarity-ds.css": ("clarity-ds.css", "text/css"),
    # The publishers' unmodified files, each family with its OFL.txt (fonts/*/).
    "Rasa-Regular.ttf": ("fonts/rasa/Rasa-Regular.ttf", "font/ttf"),
    "IBMPlexSans-Regular.woff2": ("fonts/ibm-plex-sans/IBMPlexSans-Regular.woff2", "font/woff2"),
    "IBMPlexSans-Medium.woff2": ("fonts/ibm-plex-sans/IBMPlexSans-Medium.woff2", "font/woff2"),
    "IBMPlexSans-SemiBold.woff2": ("fonts/ibm-plex-sans/IBMPlexSans-SemiBold.woff2", "font/woff2"),
    "IBMPlexMono-Regular.woff2": ("fonts/ibm-plex-mono/IBMPlexMono-Regular.woff2", "font/woff2"),
}
MAX_BODY = 64 * 1024  # any route's body
# /command's: any message a profile's context can take (the terminal and --json have no
# cap, so the page mustn't be the odd one out for a realistic message).
MAX_COMMAND = 8 * 1024 * 1024
HEARTBEAT = 15.0  # seconds between keep-alive lines on the event stream
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; object-src 'none'; "
    "frame-ancestors 'none'; require-trusted-types-for 'script'; trusted-types clarity"
)
HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"cache-control", b"no-store"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"cross-origin-opener-policy", b"same-origin"),
]
templates = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "web_templates"),
    autoescape=select_autoescape(default=True, default_for_string=True),
)
templates.filters["bidi"] = visible_bidi  # a document's text on screen
# A label's definition, which a resumed chat takes from its log: every control shown.
templates.filters["controls"] = visible_controls


class Worker:
    """Owns the Session's command table on one thread. Each command waits its turn; the
    commands the table lets run during another (its `during_call` and `during_reply`
    flags) run at once on the caller's thread."""

    def __init__(self, session: Session) -> None:
        # The upload waiting to be attached, by its ID: one for the app, in memory, replaced
        # by the next and dropped when attached. The page's /attach takes only these IDs.
        self.uploads: dict[str, tuple[bytes, str]] = {}
        self.commands = Commands(session, uploads=self.uploads)
        self.jobs: queue.Queue[
            tuple[
                str | Callable[[], Any],
                str,
                concurrent.futures.Future,
                threading.Event | None,  # a command's cancel, from `wait_turn`
            ]
        ]
        self.jobs = queue.Queue()
        self.listeners: list[Callable[[dict[str, Any]], None]] = []  # one per open stream
        self.lock = threading.Lock()
        self.failed: str | None = None  # an unexpected error ended the session
        # This start's last /export answer, for the sheet and Download, with the log it was
        # for (by its file name: a copied log has the same conversation ID).
        self.exported: tuple[str, dict[str, Any]] | None = None
        self.probs: dict[str, dict[str, Any]] = {}  # /probs by call ID, for Details
        # The last refused send's sentence and problems: the failed box's lines and buttons,
        # which a call record's error, a sentence, doesn't carry.
        self.refused: tuple[str, list[dict[str, Any]]] | None = None
        # This start's last /vector answer, with its arguments: the Make part's readout or
        # its stop, refusal or failure. And, by arguments,
        # what the part said before Make was pressed: a page loaded during the make shows
        # it again without asking /pairs, which waits behind the make.
        self.made: tuple[str, dict[str, Any]] | None = None
        self.make_lines: dict[str, dict[str, Any]] = {}
        # One click's last step (from its events: Commands.step is gone once it ends) and
        # this start's last /steer: its arguments, answer, last step and the chat it ended on.
        self.steer_step: str | None = None
        self.steered: tuple[str, dict[str, Any], str | None, str | None] | None = None
        threading.Thread(target=self._loop, daemon=True, name="clarity-worker").start()

    def emit(self, event: dict[str, Any]) -> None:
        """Send an event to every open stream. Never raises: it runs inside the session (a
        record's event follows the record), so one broken stream, such as one whose event
        loop has closed, is dropped instead of ending the session."""
        if event["event"] == "steer":
            self.steer_step = event["step"]
        with self.lock:
            listeners = list(self.listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:  # noqa: BLE001 - see above
                self.stop_listening(listener)

    def listen(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self.lock:
            self.listeners.append(listener)

    def stop_listening(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self.lock:
            if listener in self.listeners:
                self.listeners.remove(listener)

    def enqueue(self, name: str, args: str) -> tuple[bool, concurrent.futures.Future]:
        """Decide once whether `name` runs at once; if not, queue it. Returns the decision
        and the future its result arrives in (unused when it runs at once)."""
        future: concurrent.futures.Future = concurrent.futures.Future()
        if self.commands.at_once_now(name):
            return True, future
        self.jobs.put((name, args, future, self.commands.wait_turn(name)))
        return False, future

    def _loop(self) -> None:
        while True:
            name, args, future, cancel = self.jobs.get()
            try:
                answer = name() if callable(name) else self._run(name, args, cancel=cancel)
                future.set_result(answer)
            except BaseException as e:  # noqa: BLE001 - the thread must live to serve the next
                future.set_exception(e)
            finally:  # a command refused before it ran is still listed as waiting
                self.commands.unqueue(cancel)

    async def ask(self, name: str, args: str) -> dict[str, Any]:
        """A command's answer, for an async route: at once on a thread if the table lets it
        run beside whatever runs, else from the queue, waited for in the event loop (so
        queued commands can't use up the threads `cancel` needs)."""
        now, future = self.enqueue(name, args)
        if now:
            return await run_in_threadpool(self._run, name, args, True)
        # Shielded: a request cancelled while its command waits (a dropped connection, a
        # server shutting down) mustn't cancel the queued future, which the worker would then
        # fail to answer, ending its thread. The command runs anyway, as a dropped POST's does.
        return await asyncio.shield(asyncio.wrap_future(future))

    async def ask_now(self, name: str, args: str) -> dict[str, Any] | None:
        """A command's answer if the table lets it run at once now, else None: it isn't
        queued."""
        if not self.commands.at_once_now(name):
            return None
        return await run_in_threadpool(self._run, name, args, True)

    async def read(self, fn: Callable[[], Any]) -> Any:
        """`fn()`, run on the worker's thread between commands, as a queued read is; during a
        reply, at once on a thread, as `/pairs` runs then. Its one caller, Steer a model's
        first checks, reads profiles, files and the machine, and changes no session state."""
        if self.commands.reply_running():
            return await run_in_threadpool(fn)
        future: concurrent.futures.Future = concurrent.futures.Future()
        self.jobs.put((fn, "", future, None))
        return await asyncio.shield(asyncio.wrap_future(future))

    def export_now(self) -> dict[str, Any]:
        """This start's last /export answer if it was for the log that's open, else {}."""
        conversation = self.commands.session.conversation
        if self.exported is None or conversation is None:
            return {}
        log, answer = self.exported
        return answer if log == conversation.log.path.stem else {}

    def _run(
        self,
        name: str,
        args: str,
        at_once: bool | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        if name == "steer":
            self.steer_step = None
        answer = self._answer(name, args, at_once, cancel)
        if name == "vector":
            self.made = (args, answer)
        if name == "steer":
            chat = self.commands.session.conversation
            ended_on = chat.conversation_id if chat is not None else None
            self.steered = (args, answer, self.steer_step, ended_on)
        return answer

    def _answer(
        self, name: str, args: str, at_once: bool | None, cancel: threading.Event | None
    ) -> dict[str, Any]:
        if self.failed:
            return {"error": self.failed, "type": "Stopped", "stopped": True}
        conversation = self.commands.session.conversation
        try:
            result = self.commands.run(name, args, self.emit, at_once=at_once, cancel=cancel)
        except (ConfigError, ContextError, BackendError) as e:
            if name == "export" and conversation is not None:
                self.exported = (conversation.log.path.stem, {"error": str(e)})
            problems = {"problems": e.problems} if isinstance(e, SearchRefused) else {}
            if isinstance(e, SearchRefused) and e.at_send:
                self.refused = (str(e), e.problems)
            return {"error": str(e), "type": type(e).__name__, **problems}
        except Exception as e:  # noqa: BLE001 - as in --json, it ends the session
            traceback.print_exc()  # for a report: the page shows only the last line
            self.failed = f"Clarity stopped after an unexpected error: {type(e).__name__}: {e}"
            self.emit({"event": "stopped", "reason": self.failed})
            return {"error": self.failed, "type": "Stopped", "stopped": True}
        if name == "export":
            assert conversation is not None
            self.exported = (conversation.log.path.stem, {"result": result})
        return {"result": result}


class Security:
    """Every request: the exact Host, no OPTIONS, and the security headers on every
    response, refusals and server errors included. It wraps the whole app, outside
    Starlette's error handling, so a 500 gets them too."""

    def __init__(self, app: Starlette, port: int) -> None:
        self.app, self.host = app, f"127.0.0.1:{port}".encode()
        self.routes, self.state = app.routes, app.state

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":  # none is served: refused before any route sees it
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":  # lifespan, which `clarity ui` turns off
            await self.app(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *HEADERS]
            await send(message)

        host = dict(scope["headers"]).get(b"host")
        if host != self.host:
            await PlainTextResponse("Wrong host.", 403)(scope, receive, with_headers)
        elif scope["method"] == "OPTIONS":
            await PlainTextResponse("Not allowed.", 405)(scope, receive, with_headers)
        else:
            await self.app(scope, receive, with_headers)


class Refused(Exception):
    def __init__(self, status: int, why: str) -> None:
        super().__init__(why)
        self.status = status


# Where a command's control is on the page, or for /track, which has none, where it runs;
# the others name no place.
PLACES = {"mark": "box_marks", "unmark": "box_marks", "note": "box_marks"} | {
    "set": "box_settings", "settings": "box_settings", "sweep": "box_settings",  # Try strengths
    "track": "box_track",
}  # fmt: skip


def from_the_box(text: str) -> tuple[str, str | None]:
    """A message from the page's box: "//" sends it with one slash removed; a
    first word that is "/" and a command's name isn't sent, and the refusal says where that
    control is. Not --json's rule: it names its commands, so nothing there can be misread."""
    if text.startswith("//"):
        return text[1:], None
    first = re.match(r"/([^ \n\t]*)", text)  # the terminal's first word (cli.split_command)
    if first is None or first[1] not in COMMANDS:
        return text, None
    place = PLACES.get(first[1])
    return text, SENTENCES["box_command"].format(place=f" {SENTENCES[place]}" if place else "")


async def read_json(request: Request, is_command: bool = True) -> dict[str, Any]:
    """The request's JSON object, by --json's rules for a command."""
    limit = MAX_COMMAND if is_command else MAX_BODY
    words = f"{limit // 1024 // 1024} MB" if limit >= 1024 * 1024 else f"{limit // 1024} KB"
    chunks, size = [], 0
    async for chunk in request.stream():  # counted as it arrives, chunked bodies too
        size += len(chunk)
        if size > limit:
            raise Refused(413, f"Too big: Clarity takes at most {words} at a time.")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if is_command:
        parsed = JsonChat.parse(raw)
        if "error" in parsed:
            raise Refused(400, parsed["error"])
        return parsed
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise Refused(400, f"Not JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise Refused(400, "Send a JSON object.")
    return parsed


def make_app(
    session: Session,
    secret: bytes,
    port: int = PORT,
    on_first_use: Callable[[], None] | None = None,
) -> Security:
    """The app. `on_first_use` runs once, at a new tab's first /events (the page the
    redirect file opened); `app.state.rearm(callback)` sets it again (the terminal's Enter
    makes a new redirect), and the tab already open can't use it up."""
    if len(secret) < 16:  # an empty one would let every request through
        raise ValueError("The secret must be at least 16 bytes.")
    worker = Worker(session)
    first_use = [on_first_use]
    origin = f"http://127.0.0.1:{port}"
    # The live tab; open streams per tab; tabs told they aren't live, which take over only
    # by POST /tab, never by reconnecting their stream.
    tabs: dict[str, Any] = {"live": None, "streams": {}, "told": set(), "seen": set()}
    endings: set[Callable[[], None]] = set()  # one per open stream: ends it, for a stop
    reading = [False]  # an upload's body is being read (one event loop: no lock needed)

    def check(request: Request, post: bool = False, kind: str = "application/json") -> None:
        """The secret, fetch metadata and, for a POST, the Origin and the content type."""
        given = request.headers.get("authorization", "")
        token = given[7:].encode("utf-8", "replace") if given.startswith("Bearer ") else b""
        if not secrets.compare_digest(token, secret):
            raise Refused(
                401, "Open Clarity from the window where you started it: press Enter there."
            )
        if request.headers.get("sec-fetch-site", "same-origin") != "same-origin":
            raise Refused(403, "Only Clarity's own page can ask for this.")
        if post:
            if request.headers.get("origin") != origin:
                raise Refused(403, "Only Clarity's own page can ask for this.")
            if request.headers.get("content-type", "").split(";")[0].strip() != kind:
                raise Refused(415, "Send JSON." if kind == "application/json" else f"Send {kind}.")

    def live(tab: str) -> None:
        if tabs["live"] is None:
            tabs["live"] = tab
        if tab != tabs["live"]:
            raise Refused(409, "Clarity is open in another tab.")

    def shell(request: Request) -> Response:
        # Sentences the page says before or without the server, or fills from an event: the
        # sheet's "Stopped reading NAME." for a Cancel before the server has answered,
        # the slow read's line, "Not kept: NAMES."
        # after New chat, a profile, a chat or Quit drops attachments, and "Preparing NAME…"
        # from a `building` event.
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        for attribute, sentence in (
            ("data-stopped", SENTENCES["stopped"]),
            ("data-slow", slow_read()),
            ("data-not-kept", SENTENCES["not_kept"]),
            ("data-preparing", PREPARING),
        ):
            page = page.replace(f'{attribute}=""', f'{attribute}="{html.escape(sentence)}"', 1)
        return HTMLResponse(page)

    def static(request: Request) -> Response:
        name = request.path_params["file"]
        if name not in STATIC_FILES:
            return PlainTextResponse("Not found.", 404)
        path, media_type = STATIC_FILES[name]
        return FileResponse(STATIC / path, media_type=media_type)

    async def command(request: Request) -> Response:
        try:
            check(request, post=True)
            parsed = await read_json(request)
            tab = parsed.get("tab")
            if not isinstance(tab, str):
                raise Refused(400, "A command names its tab.")
            live(tab)
        except Refused as e:
            return PlainTextResponse(str(e), e.status)
        args = parsed.get("args", "")
        if parsed["command"] == "say":
            args, refusal = from_the_box(args)
            if refusal:  # the page puts the text back in the box and shows the sentence
                return json_response(
                    {"id": parsed.get("id"), "error": refusal, "type": "ConfigError"}
                )
        if parsed["command"] == "export" and args:  # only a hand-made request has any
            return json_response(
                {"id": parsed.get("id"), "error": PAGE_EXPORT, "type": "ConfigError"}
            )
        answer = await worker.ask(parsed["command"], args)
        response = json_response({"id": parsed.get("id"), **answer})
        if parsed["command"] == "quit" and "result" in answer:  # Quit Clarity, from the page
            response.background = BackgroundTask(lambda: app.state.quit())
        return response

    async def upload(request: Request) -> Response:
        """A file's bytes, kept in memory for /attach. Every check runs before any of the
        body is read: the secret, the Origin, the type, the length's form, the tab, the
        name, then the length itself, so its refusal names the file."""
        try:
            check(request, post=True, kind="application/octet-stream")
            length = request.headers.get("content-length", "")
            if not re.fullmatch(r"[0-9]+", length):
                raise Refused(411, "Send the file's length (Content-Length).")
            tab = request.query_params.get("tab", "")
            if not tab:
                raise Refused(400, "An upload names its tab.")
            live(tab)
            try:  # a browser sends the file's own name; keep only its last part
                name = checked_name(re.split(r"[/\\]", request.query_params.get("name", ""))[-1])
            except DocumentRefused as e:
                raise Refused(400, str(e)) from e
            if len(length) > 18 or int(length) > MAX_BYTES:  # int() refuses over 4,300 digits
                raise Refused(413, too_big(name))
            if reading[0]:  # each holds up to 128 MB until it replaces the last: one at a time
                raise Refused(409, "Another file is being uploaded. Wait for it, then try again.")
            reading[0] = True
            try:
                chunks, size = [], 0
                async for chunk in request.stream():  # counted again: the length can lie
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise Refused(413, too_big(name))
                    chunks.append(chunk)
            finally:
                reading[0] = False
        except Refused as e:
            return PlainTextResponse(str(e), e.status)
        upload_id = f"upload-{secrets.token_hex(6)}"
        with worker.lock:
            worker.uploads.clear()
            worker.uploads[upload_id] = (b"".join(chunks), name)
        return JSONResponse({"upload": upload_id, "name": name, "bytes": size})

    async def take_tab(request: Request) -> Response:
        try:
            check(request, post=True)
            tab = (await read_json(request, is_command=False)).get("tab")
            if not isinstance(tab, str):
                raise Refused(400, "Name the tab.")
        except Refused as e:
            return PlainTextResponse(str(e), e.status)
        if tabs["live"] not in (None, tab):
            tabs["told"].add(tabs["live"])
        tabs["told"].discard(tab)
        tabs["live"] = tab
        worker.emit({"event": "not_live", "live": tab})
        return JSONResponse({"live": tab})

    async def events(request: Request) -> Response:
        try:
            check(request)
        except Refused as e:
            return PlainTextResponse(str(e), e.status)
        tab = request.query_params.get("tab", "")
        if tab not in tabs["seen"]:  # a new tab: the page a redirect file opened
            tabs["seen"].add(tab)
            if first_use[0] is not None:
                done, first_use[0] = first_use[0], None
                done()
        # Live at once if no live tab is listening, unless this tab was told it isn't live.
        if not tabs["streams"].get(tabs["live"]) and tab not in tabs["told"]:
            tabs["live"] = tab
        loop = asyncio.get_running_loop()
        inbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()  # None ends the stream

        def push(event: dict[str, Any]) -> None:  # from the worker's thread
            loop.call_soon_threadsafe(inbox.put_nowait, event)

        def end() -> None:  # on the loop, as the server stops: after any event pushed before
            loop.call_soon(inbox.put_nowait, None)

        live_here = tab == tabs["live"]

        async def lines() -> AsyncIterator[bytes]:
            # Registered here, where the finally below undoes it: a client gone before the
            # body starts never runs this, so it leaves nothing registered. Still before
            # hello, so nothing sent after hello is lost.
            endings.add(end)
            if live_here:
                worker.listen(push)
                tabs["streams"][tab] = tabs["streams"].get(tab, 0) + 1
            try:  # a client that leaves cancels this at its next await
                yield json.dumps({"event": "hello"}).encode() + b"\n"
                if not live_here:
                    yield json.dumps({"event": "not_live", "live": tabs["live"]}).encode() + b"\n"
                    return
                while True:
                    try:
                        event = await asyncio.wait_for(inbox.get(), HEARTBEAT)
                    except TimeoutError:
                        yield b'{"event": "heartbeat"}\n'
                        continue
                    if event is None:
                        return
                    yield event_line(event)
                    if event["event"] == "not_live" and event.get("live") != tab:
                        return
            finally:
                endings.discard(end)
                if live_here:
                    worker.stop_listening(push)
                    tabs["streams"][tab] -= 1

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    async def view(request: Request) -> Response:
        """A part of the page as HTML. Its data comes through the command table like any
        command's (Worker.ask), and each view reads only the parameters it checks."""
        try:
            check(request)
            renderer = VIEW_RENDERERS.get(request.path_params["name"])
            if renderer is None:
                raise Refused(404, "No such view.")
            call = request.query_params.get("call")
            if call is not None and not CALL_ID.fullmatch(call):
                raise Refused(400, "That isn't a call ID.")
            params: dict[str, str | None] = {"call": call}
            if request.path_params["name"] == "attach":
                params.update(attach_params(request.query_params))
            if request.path_params["name"] == "pairs":
                params.update(pairs_params(request.query_params))
            if request.path_params["name"] == "picker":
                params["library"] = request.query_params.get("library")
            if request.path_params["name"] in {"settings", "details"}:
                params["redraw"] = request.query_params.get("redraw")
            try:
                html = await renderer(worker, params)
                return Response(status_code=204) if html is None else HTMLResponse(html)
            # As a read refuses; a log's n_ctx of 0 is one Clarity didn't write.
            except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError) as e:
                traceback.print_exc()  # the page's sentence allows a bug in Clarity
                raise Refused(503, unreadable(e)) from e
        except Refused as e:
            return PlainTextResponse(str(e), e.status)

    def export(request: Request) -> Response:
        try:
            check(request)
        except Refused as e:
            return PlainTextResponse(str(e), e.status)
        result = worker.export_now().get("result")
        path = Path(result["path"]) if result else None
        if path is None or not path.is_file():
            return PlainTextResponse(NOT_EXPORTED, 409)
        return FileResponse(path, media_type="application/x-ndjson", filename=path.name)

    app = Starlette(
        routes=[
            Route("/", shell, methods=["GET"]),
            Route("/static/{file}", static, methods=["GET"]),
            Route("/command", command, methods=["POST"]),
            Route("/events", events, methods=["GET"]),
            Route("/view/{name}", view, methods=["GET"]),
            Route("/tab", take_tab, methods=["POST"]),
            Route("/export", export, methods=["GET"]),
            Route("/upload", upload, methods=["POST"]),
        ]
    )
    app.state.worker = worker
    app.state.rearm = lambda callback: first_use.__setitem__(0, callback)
    app.state.quit = lambda: None  # after a quit's answer is sent; serve() stops the server

    def end_streams() -> None:
        for end in list(endings):
            end()

    app.state.end_streams = end_streams
    return Security(app, port)


def serve(
    root: Path,
    port: int = PORT,
    session_factory: Callable[[], Session] | None = None,
    opener: Callable[[Path], Any] | None = None,
    on_ready: Callable[[Any], None] | None = None,
    write: Callable[[str], Any] = lambda text: print(text, flush=True),  # a pipe sees it now
    read_lines: bool = True,
) -> int:
    """`clarity ui`: serve the page until Ctrl-C, Quit or a closed terminal. The link, with
    a secret made for this start in its fragment, is printed and opened through a private
    redirect file (a link in `open`'s arguments would show in other users' process lists).
    Enter prints and opens it again."""
    import uvicorn

    listener = listening_socket(port)  # bound and listening before any link exists
    secret = secrets.token_urlsafe(32)
    link = f"http://127.0.0.1:{port}/#key={secret}"
    redirect = root / "local" / "clarity-open.html"
    redirect.parent.mkdir(exist_ok=True)

    def write_redirect() -> None:
        redirect.unlink(missing_ok=True)  # one left before: this one is made new, private
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(redirect, flags, 0o600), "w", encoding="utf-8") as f:
            f.write(REDIRECT.format(link=html.escape(link, quote=True)))

    write_redirect()
    try:
        session = (session_factory or (lambda: Session(root)))()
    except BaseException:
        listener.close()
        raise
    app = make_app(
        session, secret.encode(), port, on_first_use=lambda: redirect.unlink(missing_ok=True)
    )
    open_page = opener or (lambda path: webbrowser.open(path.as_uri()))
    write(
        f"Clarity is at {link}\n(the link works until Clarity stops). Enter opens it again; "
        "Ctrl-C stops Clarity.\nKeep this window open while you use Clarity.\n"
    )
    open_page(redirect)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        access_log=False,  # its lines would hold request paths; the secret is in the fragment
        log_level="warning",
        lifespan="off",
        timeout_graceful_shutdown=2,  # a handler that doesn't finish mustn't hold the exit
    )
    worker: Worker = app.state.worker

    class Server(uvicorn.Server):
        def handle_exit(self, sig: int, frame: Any) -> None:
            # Ctrl-C or SIGTERM: the page says Clarity has stopped, sent before the server
            # closes the stream (a closed stream alone says it isn't answering, and the page
            # keeps trying).
            worker.emit({"event": "stopped"})
            super().handle_exit(sig, frame)

        async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
            # The page's event stream never ends by itself: ended here, it closes cleanly,
            # and the server needn't cancel it at its timeout (which prints a traceback).
            app.state.end_streams()
            await super().shutdown(sockets)

    server = Server(config)
    app.state.quit = lambda: setattr(server, "should_exit", True)
    if on_ready:
        on_ready(server)
    if read_lines:

        def again() -> None:
            for _ in sys.stdin:  # the redirect again, never the link: `open` shows its argv
                write_redirect()
                app.state.rearm(lambda: redirect.unlink(missing_ok=True))
                write(f"Clarity is at {link}\n")
                open_page(redirect)

        threading.Thread(target=again, daemon=True).start()
    try:
        server.run(sockets=[listener])
    finally:
        worker.commands.run("cancel", "", lambda event: None)  # a reply in progress stops
        with worker.commands.busy:  # and its record is written before the session closes
            pass
        session.close()
        redirect.unlink(missing_ok=True)
    return 0


def listening_socket(port: int) -> socket.socket:
    """127.0.0.1:`port`, bound and listening, so the page is never opened before the server
    can answer, and no other program can take the port in between. Refused here, with a
    sentence, if something else has it. SO_REUSEADDR lets Clarity start again at once after
    quitting (its own closed connections wait in TIME_WAIT); on Windows that option would
    let another program share the port, so SO_EXCLUSIVEADDRUSE is used instead."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen(128)
    except OSError as e:
        sock.close()
        raise ConfigError(f"Can't start: port {port} is in use ({e.strerror}).") from e
    return sock


REDIRECT = """<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0;url={link}">
<title>Opening Clarity</title>
<p><a href="{link}">Open Clarity</a></p>
"""


def page_words(sentence: str) -> str:
    """A read's refusal as the page says it: without the terminal command's name it starts
    with ("/probs: Can't read this chat's records …"), which the page has no use for."""
    return re.sub(r"^/[a-z]+: (?=Can't read this chat's records)", "", sentence)


async def result_of(worker: Worker, name: str, args: str = "") -> dict[str, Any]:
    """A command's result for a view. Any error (the session stopped, or a read refused)
    answers 503 with its sentence, which the page shows."""
    answer = await worker.ask(name, args)
    if "error" in answer:
        raise Refused(503, page_words(answer["error"]))
    return answer["result"]


async def result_now(worker: Worker, name: str, args: str = "") -> dict[str, Any] | None:
    """As result_of, for what a view can be drawn without: None when the command would wait
    its turn."""
    answer = await worker.ask_now(name, args)
    if answer is None:
        return None
    if "error" in answer:
        raise Refused(503, page_words(answer["error"]))
    return answer["result"]


Read = Callable[..., Awaitable[dict[str, Any] | None]]  # result_of or result_now


# Commands that only read (commands.READS). Queued, one of them sets /state's `running` while
# it runs (another view's /branches, say), but the chat isn't changing: a view mustn't wait
# for it. app.js keeps the same list (test_web_thread). /chats and /profiles answer at once,
# so they never wait their turn.
def changing(state: dict[str, Any]) -> dict[str, Any] | None:
    """The running command that changes the chat, or None when nothing does."""
    running = state["running"]
    return None if running is None or running["command"] in READS else running


def waits_words(state: dict[str, Any]) -> str | None:
    """Why a view's controls wait: a model start, a reply, or another command that changes
    the chat (an export, a switch); None when nothing does."""
    running = changing(state)
    if running is None:
        return None
    if state["model"] == "starting":
        return "Waits until the model has started."
    if running["command"] == "sweep":
        return "Waits until the strengths are tried."
    if running["command"] in REPLY_COMMANDS:
        return "Waits until the reply is done."
    return "Waits until the command is done."


def starting_profile(state: dict[str, Any], profiles: list[dict[str, Any]]) -> dict | None:
    """The profile a model start is for, as /profiles lists it, or None when nothing starts.
    /state's chat is still the one before the start, so the name comes from the command."""
    running = state["running"]
    if state["model"] != "starting" or running is None:
        return None
    same_chat = running["args"] == state["log_id"]  # Start the model again
    name = {
        "profile": running["args"],
        "new": state["profile"],
        "resume": state["profile"] if same_chat else None,
        "set": state["profile"],  # a new ctx_size starts the chat's own model again
        "sweep": state["profile"],  # a new strength, on llama.cpp
    }.get(running["command"])
    row = next((p for p in profiles if p["name"] == name), None)
    return row or {"name": name, "model_name": None, "backend": None}


PICKER_FILTER_PAST = 8  # a model's screen shows its filter box past this many profile rows


def picker_screens(result: dict[str, Any], current: str | None = None) -> dict[str, Any]:
    """The picker's two screens from /profiles' `result`: the model list, in its order
    (shortlisted, then yours, then the test model), each model with what its screen lists; the
    profiles that don't load; and the memory line. `current`: the chat's profile."""
    rows, families = result["profiles"], result["families"]
    owner = {e["model"]: n for n, m in enumerate(families) for e in m["entries"]}
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["error"] is None:
            groups.setdefault(owner[row["model"]], []).append(row)
    sections: list[dict[str, Any]] = []
    for n, family in enumerate(families):
        if n not in groups:
            continue
        heading = (
            None
            if family["shortlisted"]
            else "Your models"
            if family["family"] is None
            else "Test model"
        )
        if not sections or sections[-1]["heading"] != heading:
            sections.append({"heading": heading, "models": []})
        view = picker_model(family, groups[n], result, current)
        sections[-1]["models"].append({**view, "id": f"pk-m{n}"})
    broken = [row for row in rows if row["error"] is not None]
    return {
        "sections": sections,
        "broken": [{"name": row["name"], "error": row["error"]} for row in broken],
        "memory": memory_line(
            result["memory_bytes"], result["gpu_limit_bytes"], result["torch_error"]
        ),
        "nothing_fetched": not any(row["fetched"] for row in rows),
    }


def picker_model(
    family: dict[str, Any], rows: list[dict[str, Any]], result: dict[str, Any], current: str | None
) -> dict[str, Any]:
    """One model: its row on the model list (its why line, how many profiles or its one profile
    and its values, their size and the mark), and its screen (the values every profile shares, its
    profiles under their checkpoints and yours under "Yours", the NDIF date in its head when
    no checkpoint heading carries it, and how to fetch it when nothing is on this computer)."""
    shipped = [row for row in rows if not row["local"]]
    headed = len({row["checkpoint"] for row in shipped}) > 1
    tags = [profile_tags(row, headed) for row in rows]
    shared = [t for t in tags[0] if len(rows) > 1 and all(t in other for other in tags)]
    greyed = not any(row["fetched"] for row in rows)
    partly = not greyed and not all(row["fetched"] for row in rows)
    views = []
    for row, own in zip(rows, tags, strict=True):
        known = [row["name"], row["description"] or "", row["checkpoint"] or ""]
        if row["local"] and shipped:
            known.append("yours")  # the heading it sits under
        views.append(
            {
                "name": row["name"],
                "description": row["description"],
                "tags": [value for field, value in own if (field, value) not in shared],
                "size": size_range([row["size_bytes"]]),
                "marked": marked(row["size_bytes"], result),
                "fetched": row["fetched"],
                "not_here": partly and not row["fetched"],
                "current": row["name"] == current,
                "words": " ".join(dict.fromkeys([*known, *(value for _, value in own)])).lower(),
            }
        )
    sections, checkpoint = [], None
    for row, view in zip(rows, views, strict=True):
        heading = (
            "Yours"
            if row["local"] and shipped
            else row["checkpoint"]
            if headed and not row["local"]
            else None
        )
        if not sections or heading != checkpoint:
            checkpoint = heading
            sections.append(checkpoint_group(family, heading, rows if heading == "Yours" else []))
        sections[-1]["rows"].append(view)
    yours = sum(row["local"] for row in rows)
    count = f"{len(rows)} profile{'s' if len(rows) != 1 else ''}"
    if yours and family["family"] is not None:
        count += f", {yours} of them yours"
    model_ndif = ndif_date(family["entries"])
    model = {
        "key": family["family"] or family["entries"][0]["model"],
        "name": family["name"],
        "why": family["why"],
        "size": size_range([row["size_bytes"] for row in rows]),
        "marked": all(marked(row["size_bytes"], result) for row in rows),
        "greyed": greyed,
        "count": count,
        "one": views[0] if len(rows) == 1 else None,
        "ndif": model_ndif,
        "current": next((row["name"] for row in rows if row["name"] == current), None),
        "shared": [v for _, v in shared]
        or None,  # drawn as tags, so "Q4_0, quantized" reads as one
        "head_ndif": None if any(g["ndif"] for g in sections) else model_ndif,
        "groups": sections,
        "filter": len(rows) > PICKER_FILTER_PAST,
        "notice": fetch_notice(family, rows, headed, result) if greyed or partly else None,
    }
    return model


def checkpoint_group(
    family: dict[str, Any], heading: str | None, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """A group on a model's screen: a checkpoint's heading with its NDIF date and line, "Yours" with
    how many (the page counts the rows its filter leaves), or no heading."""
    if heading is None or heading == "Yours":
        label = f"Yours · {sum(row['local'] for row in rows)}" if heading else None
        return {"heading": label, "ndif": None, "line": None, "yours": bool(heading), "rows": []}
    entries = [e for e in family["entries"] if e["checkpoint"] == heading]
    line = next((e["line"] for e in entries if e["line"]), None)
    return {
        "heading": heading,
        "ndif": ndif_date(entries),
        "line": line,
        "yours": False,
        "rows": [],
    }


def ndif_date(entries: list[dict[str, Any]]) -> str | None:
    """The latest date NDIF listed any of `entries`, or None when none has one."""
    dates = [e["ndif_checked"] for e in entries if e["ndif_checked"]]
    return max(dates) if dates else None


def size_range(sizes: list[int | None]) -> str | None:
    """A size in decimal GB, as /profiles gives it, or the range of the known ones."""
    known = [size for size in sizes if size is not None]
    if not known:
        return None
    low, high = gb(min(known)), gb(max(known))
    return f"{low} GB" if low == high else f"{low} to {high} GB"


def fetch_notice(
    family: dict[str, Any], rows: list[dict[str, Any]], headed: bool, result: dict[str, Any]
) -> dict[str, Any] | None:
    """What a model's screen says when some or all of its profiles aren't on this computer: first,
    when every one is marked, that it won't start once fetched either; then the line to run
    for each checkpoint (or weights) that isn't here, as a start's refusal words it. When some
    are here, a line whose missing profiles are all larger than Metal's limit is left out (a
    start refuses them fetched too), and with no line left, None."""
    some = any(row["fetched"] for row in rows)  # then the rows say which are missing
    lead = None
    if not some and all(marked(row["size_bytes"], result) for row in rows):
        lead = (
            "Every profile here is larger than Metal's recommended maximum for this Mac's GPU. "
            "Clarity won't start any of them on the GPU, even once fetched."
            if result["gpu_limit_bytes"] is not None
            else "Every profile here is larger than this computer's memory. They might not "
            "start, even once fetched."
        )
    entries = family["entries"]
    lines = []
    for entry in entries:
        missing = [row for row in rows if row["model"] == entry["model"] and not row["fetched"]]
        if not missing or (
            some
            and result["gpu_limit_bytes"] is not None
            and all(marked(row["size_bytes"], result) for row in missing)
        ):
            continue
        weights = {row["weights"] for row in rows if row["model"] == entry["model"]}
        label = (
            entry["checkpoint"]
            if headed
            else next(iter(weights))
            if len(entries) > 1 and len(weights) == 1
            else None
        )
        lines.append({"label": label, "line": run_line(f"fetch {entry['model']}")})
    if not lines:
        return None
    which = (
        "this line"
        if len(lines) == 1
        else "the line for the checkpoint you want"
        if headed
        else "the line for the weights you want"
    )
    what = (
        "The profiles marked “not on this computer yet” can't start until their weights are "
        "fetched. To fetch them"
        if some
        else f"{family['name']} isn't on this computer yet, so these can't start. To fetch it"
    )
    # The picker reads the profiles again each time it opens, so reopening it is the retry.
    text = f"{what}, {run_where()}, run {which}. Then open this list again."
    return {"lead": lead, "text": text, "lines": lines}


def picker_view(
    result: dict[str, Any], current: str | None = None, in_chat: bool = False
) -> dict[str, Any]:
    """What pickmenu.html draws: the screens, with the chat's profile, and the mark's words."""
    return {
        "screens": picker_screens(result, current),
        "mark": mark_words(result),
        "in_chat": in_chat,
    }


def steering_words(settings: dict[str, Any]) -> str | None:
    """How a new chat says it's steered: "steered ×0.5", "not steered" at 0, or nothing."""
    if settings["steering"] is None:
        return None
    return setting_words("steering_scale", settings["settings"]["steering_scale"]["value"])


def tracking_words(settings: dict[str, Any]) -> str | None:
    """How a new chat says what it tracks: "tracking calm, plain", or nothing."""
    names = [PurePosixPath(t["file"]).stem for t in settings["track"] or []]
    return f"tracking {', '.join(names)}" if names else None


async def context_figure(
    worker: Worker, state: dict[str, Any], read: Read = result_of
) -> dict[str, Any] | None:
    """The last prompt's share of the context. A message refused for its size or by search
    isn't counted (nothing was sent); the reply at the head is. None, too, when `read`
    (result_now) leaves /prompt out."""
    last = await read(worker, "prompt")
    call = last["call"] if last is not None else None
    if call and (call.get("error") or "").startswith(("ContextError", "SearchRefused")):
        replies = [
            t["call_id"]
            for t in state["turns"]
            if t["role"] == "assistant" and CALL_ID.fullmatch(t["call_id"] or "")
        ]
        head = await read(worker, "prompt", replies[-1]) if replies else None
        call = head["call"] if head is not None else None
    if not call or "n_prompt_client" not in call:
        return None
    n, ctx = call["n_prompt_client"], call["n_ctx"]
    return {
        "text": f"Context {n / ctx:.0%} · {n:,} of {ctx:,} tokens",
        "hot": n > CONTEXT_WARN_FRACTION * ctx,
    }


def no_answer(reply: dict[str, Any]) -> str | None:
    """The box under a reply with reasoning and no answer, saying why (unless you stopped it)."""
    if "reasoning" in reply and not reply["text"].strip() and reply["stop_type"] != "cancelled":
        return NO_ANSWER_BOX[reply["stop_type"] == "limit"]
    return None


def facts_line(call: dict[str, Any], steerable: bool) -> dict[str, Any]:
    """What the last reply's call record says under it: plain facts, joined by " · ", and
    each "!" item on a line of its own. `steerable`: the profile has a steering vector."""
    flags = call.get("flags") or []
    words = flag_words(call)
    steering = (call.get("request") or {}).get("steering")
    steered = [f"steered ×{steering['scale']}"] if steering else []
    steered = steered or (["not steered"] if steerable else [])
    said = set(NO_ANSWER)  # under the reply, as its box
    warn = [w for w in words["warn"] if not w.get("no_answer")]
    warn += [
        {"text": f"! {w}", "details": False} for w in call.get("warnings") or [] if w not in said
    ]
    if line := made_elsewhere(call):
        warn.append({"text": f"! {line}", "details": False})
    return {
        "plain": steered + words["plain"],
        "context_full": words["context_full"],
        "token_limit": "length" in flags,
        "warn": warn,
        "restart": f"{CHECK}server_running" in flags or f"{CHECK}model_file" in flags,
    }


def replay_facts(replay: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """A replay's own flags in the facts line's words. The replay ran with the call's
    settings, so its max_tokens is the call's. It has no box under a reply, so a reply
    with reasoning and no answer says why here."""
    words = flag_words(replay, call["settings"])
    full = [CONTEXT_FULL] if words["context_full"] else []
    return {
        "plain": " · ".join(words["plain"] + full),
        "warn": [w["text"] for w in words["warn"]],
    }


def label_set_in_force(settings: dict[str, Any]) -> dict[str, Any] | None:
    """The popover's set, from /settings: the chat's own, not the file's."""
    view = settings["label_set"]
    return {"name": view["value"], "labels": view["labels"]} if view["value"] else None


def mark_label(turn: dict[str, Any]) -> str:
    """The bookmark's accessible name, by what the reply has."""
    if turn["marks"]:
        labels = visible_controls(", ".join(m["label"] for m in turn["marks"]))
        return f"Marked: {labels}. Edit marks and note"
    return "Not marked, has a note. Open the note" if turn["notes"] else "Mark this reply"


def versions(turns: list[dict[str, Any]], forks: list[dict[str, Any]]) -> None:
    """Each turn at a fork learns which of its versions it is (k of n) and its neighbours'
    IDs, for your message's counter and a reply's "N replies"."""
    by_parent = {fork["at"]: fork["options"] for fork in forks}
    parent = None
    for turn in turns:
        ids = [o["turn_id"] for o in by_parent.get(parent, [])]
        if turn["turn_id"] in ids:
            k = ids.index(turn["turn_id"])
            turn["versions"] = {
                "k": k + 1,
                "n": len(ids),
                "prev": ids[k - 1] if k else None,
                "next": ids[k + 1] if k + 1 < len(ids) else None,
            }
        parent = turn["turn_id"]


def failed_line(call: dict[str, Any] | None, state: dict[str, Any]) -> dict[str, Any] | None:
    """A failed message's line, from its call record: the message is back in the box
    (`unanswered`), and the record is the last call. A failed Regenerate isn't one (the head
    stays on the reply), so the page shows that from the command's answer."""
    if not call or not call.get("error") or not state["unanswered"]:
        return None
    kind, _, message = call["error"].partition(": ")
    # No controls without a call ID (a log another program wrote), as for a reply.
    call_id = call["call_id"] if CALL_ID.fullmatch(call["call_id"] or "") else None
    return {"kind": kind, "message": message, "call_id": call_id}


async def _thread(worker: Worker, params: dict[str, str | None]) -> str:
    """The thread, from /state: the turns, or the first screen (a pointer to earlier chats, a
    model starting, a new chat's profile) and the start warnings. While a command runs, only
    reads that run at once are asked, and the turns come without their controls (they wait);
    when idle, /branches, /settings and /prompt give the counters, the facts line and a
    failed message's line."""
    state = await result_of(worker, "state")
    turns = state["turns"]
    for turn in turns:  # a reply's controls name its call: none without a call ID (old logs)
        turn["controls"] = bool(CALL_ID.fullmatch(turn["call_id"] or ""))
        # Reasoning and no answer: no Copy, and a box says why (the facts line has the rest).
        turn["bare"] = "reasoning" in turn and not turn["text"].strip()
        turn["no_answer"] = no_answer(turn)
        # Your message's attachments, each with its cost when attached, and Edit's line.
        attached = turn.get("attachments") or []
        turn["attached"] = [
            SENTENCES["attached_line"].format(
                name=a["name"], how=how_words(a), tokens=f"{a['tokens']:,}"
            )
            for a in attached
        ]
        # Edit keeps them as chips, each with an × that leaves it out:
        # the Keeps sentence around the chips, its place for `/edit --drop N`.
        lead, rule = SENTENCES["keeps"].split(" {names}. ")
        turn["keeps"] = {
            "lead": lead,
            "rule": rule,
            "none": SENTENCES["keeps_none"],
            "group": SENTENCES["keeps_group"],
            "chips": [
                {
                    "n": n,
                    "name": a["name"],
                    "meta": f"· {how_words(a)} · {a['tokens']:,} tokens when attached",
                    "drop": SENTENCES["keeps_drop"].format(name=a["name"]),
                }
                for n, a in enumerate(attached, 1)
            ],
        } if attached else None  # fmt: skip
    # Edit can't take waiting chips along: its box says which stay.
    waiting = [a["name"] for a in state["pending"]]
    stays = (
        SENTENCES["stays_waiting" if len(waiting) == 1 else "stay_waiting"].format(
            names=", ".join(waiting)
        )
        if waiting
        else None
    )
    # Your message's attachment line opens Details for its reply, at Attachments.
    for turn, after in zip(turns, turns[1:], strict=False):
        if after["role"] == "assistant" and after["controls"]:
            turn["reply_call"] = after["call_id"]
    starting = has_chats = intro = facts = failed = in_force = None
    idle = changing(state) is None
    # Reopened with your last message unanswered: one sentence says it's back in the box,
    # in place of the failed line.
    back_in_box = state["resume_differ"] is not None and state["unanswered"] is not None
    if state["model"] == "starting":
        starting = starting_profile(state, (await result_of(worker, "profiles"))["profiles"])
        # A new chat, or another chat resumed: this chat's turns aren't drawn. Any other start
        # (Start the model again, a replay that restarts the server) keeps it on screen.
        running = state["running"] or {"command": None, "args": None}
        other = running["command"] == "resume" and running["args"] != state["log_id"]
        if running["command"] in ("profile", "new") or other:
            turns = []
    elif state["conversation_id"] is None:
        has_chats = bool((await result_of(worker, "chats"))["chats"])
    elif idle:
        settings = await result_of(worker, "settings")
        in_force = label_set_in_force(settings)
        if not any(turn["role"] == "user" for turn in turns):
            intro = {
                "backend": settings["backend"],
                "steering": steering_words(settings),
                "tracking": tracking_words(settings),
            }
        versions(turns, (await result_of(worker, "branches"))["forks"])
        if turns and turns[-1]["role"] == "assistant" and turns[-1]["controls"]:
            call = (await result_of(worker, "prompt", turns[-1]["call_id"]))["call"]
            facts = facts_line(call, steerable=settings["steering"] is not None)
        if not back_in_box:
            failed = failed_line((await result_of(worker, "prompt"))["call"], state)
    for turn, after in zip(turns, turns[1:], strict=False):  # "From documents"
        if turn["role"] == "user" and turn.get("found") is not None:
            # Keyed by the message: a list opened while the reply is written stays open.
            after["found_line"] = {**found_line(turn["found"]), "key": turn["turn_id"]}
    writing = None  # the line above a reply being written: its message is the last turn
    if turns and turns[-1]["role"] == "user" and turns[-1].get("found") is not None:
        if (changing(state) or {}).get("command") in REPLY_COMMANDS:
            writing = {**found_line(turns[-1]["found"]), "key": turns[-1]["turn_id"]}
    # Continuation mode draws the chat as one document. The model's text being written goes
    # at its end, and a Regenerate writes in place of the model's last part.
    doc = state["mode"] == "continuation"
    now = (changing(state) or {}).get("command")
    doc_writing = doc and bool(turns) and now in REPLY_COMMANDS - {"replay", "sweep"}
    if doc_writing and turns[-1]["role"] == "assistant":
        if now == "regen":
            turns = turns[:-1]
        else:
            doc_writing = False  # the reply has joined the turns: it isn't drawn twice
    refused = None
    if failed and failed["kind"] == "SearchRefused":
        refused = send_refusal_lines(worker.refused, failed["message"], state["searching"])
    users = [i for i, turn in enumerate(turns) if turn["role"] == "user"]
    return templates.get_template("thread.html").render(
        doc=doc,
        doc_writing=doc_writing,
        priming=state["priming"],
        writing=writing,
        refused=refused,
        nothing_sent=NOTHING_SENT,
        new_with_documents=SENTENCES["new_with_documents"],
        new_with=SENTENCES["new_with_documents_does"].format(
            names=joined([d["name"] for d in state["searching"]])
        )
        if state["searching"]
        else None,
        searched_names=" ".join(d["name"] for d in state["searching"]),
        state=state,
        turns=turns,
        idle=idle,
        last_user=users[-1] if users else None,
        starting=starting,
        sweeping=sweep_status(state["running"]),
        has_chats=has_chats,
        intro=intro,
        facts=facts,
        failed=failed,
        stopped=state["model"] == "stopped",
        mark_label=mark_label,
        label_set=in_force,
        differ=state["resume_differ"] if starting is None else None,
        differ_line=differ_line,
        changed_lines=changed_lines,
        back_in_box=back_in_box,
        stays=stays,
        edit_searched=SENTENCES["edit_searched"] if state["searching"] else None,
    )


async def _picker(worker: Worker, params: dict[str, str | None]) -> str:
    """The row under the message box: the picker button and its list of profiles, Settings
    with how many settings this chat changed, and the context figure."""
    state = await result_of(worker, "state")
    listed = await result_of(worker, "profiles")
    profiles = listed["profiles"]
    starting = starting_profile(state, profiles)
    in_chat = state["conversation_id"] is not None and starting is None
    running = (changing(state) or {}).get("command")
    waits = (
        "Waits until the model has started."
        if starting
        else "Waits until the reply is done."
        if running in REPLY_COMMANDS
        else None
    )
    changed = context = None
    # /settings waits behind one click's chain, which keeps a chat open from its draft: a page
    # drawn mid-chain (a reload) would wait for the whole chain. The view covers the
    # row meanwhile, so it's drawn without Settings until the chain ends.
    # While a command runs, these reads are made only if they run at once: a reply's command
    # can start a model after /state was read (a sweep's next strength), and a read queued
    # then waits until the command ends (in a sweep, the rest of the sweep). Left out, they're
    # drawn by a later redraw whose reads run at once: in a sweep, the one when the start
    # ends; at the latest, the one when the command ends.
    read: Read = result_of if running is None else result_now
    if in_chat and running != "steer" and (settings := await read(worker, "settings")):
        changed = len(changed_names(settings))
        if running is None or running in REPLY_COMMANDS:  # /prompt runs at once then too
            context = await context_figure(worker, state, read)
    button = starting or (
        {"name": state["profile"], "model_name": state["model_name"]} if in_chat else None
    )
    search = None
    if in_chat:
        # The chooser lists the rest of the library only when it opens (`library`): /documents
        # isn't a read that runs at once, and the row is drawn on every refresh.
        reading = params.get("library") == "1" and state["running"] is None
        docs = (await result_of(worker, "documents"))["documents"] if reading else None
        search = searching_chooser(state, docs)
    return templates.get_template("picker.html").render(
        search=search,
        button=button,
        waits=waits,
        changed=changed,
        context=context,
        **picker_view(listed, state["profile"] if in_chat else None, in_chat),
    )


STATE_LABELS = {"ready": "Ready", "missing": "! Missing",
                "unreadable": "! Can’t be read"}  # fmt: skip


def searching_chooser(state: dict[str, Any], docs: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The Searching button and its chooser: the chat's documents, ticked, each
    with its state and its way out, then the rest of the library; a control-token
    count; sending /search when a row is ticked or unticked."""
    searching = state["searching"]
    n = len(searching)
    label = SENTENCES["searching_some"].format(documents=counted(n, "document")) if n else (
        SENTENCES["searching_none"])  # fmt: skip
    hot = any(d["state"] != "ready" for d in searching)
    chooser: dict[str, Any] = {"label": label, "hot": hot, "rows": [], "text_mode": None}
    if state["mode"] != "chat":  # pressing Searching in a text-mode chat; its label
        chooser["label"] = SENTENCES["searching_off"].format(mode=state["mode"])
        chooser["text_mode"] = SENTENCES["text_mode_search"].format(
            profile=state["profile"], mode=state["mode"]
        )
        return chooser
    unread, docs = docs is None, docs or []  # unread: /documents waits behind a reply
    library = {d["name"]: d for d in docs}
    head = "searching_head_meaning" if state["search_method"] == "meaning" else "searching_head"
    chooser.update(head=SENTENCES[head], applies=SENTENCES["searching_applies"],
                   others=SENTENCES["searching_others"],
                   empty=None if docs or searching or unread
                   else SENTENCES["searching_empty"])  # fmt: skip
    chooser["origin"] = (
        SENTENCES["searching_profile"].format(profile=state["profile"])
        if state["searching_origin"] == "profile"
        else SENTENCES["searching_chat"]
    )
    for d in searching:
        row = {"name": d["name"], "checked": True, "state": STATE_LABELS[d["state"]],
               "bad": d["state"] != "ready", "note": None,
               "control": None}  # fmt: skip
        doc = library.get(d["name"], {})
        row["desc"] = (
            f"{doc['original']} · {counted(doc['parts'], 'part')}"
            if "original" in doc
            else "not in your documents"
            if d["state"] == "missing"
            else f"local/documents/{d['name']}/"
        )
        if d["state"] == "missing":
            row["note"] = SENTENCES["searching_missing"]
        elif d["state"] == "unreadable":  # the reason, then the page's way out
            row["note"] = page_why(d)
        chooser["rows"].append(row)
    others = [d for d in docs if d["name"] not in {s["name"] for s in searching}]
    for i, doc in enumerate(others):
        unreadable = doc["state"] == "unreadable"  # its state, as /documents says it
        chooser["rows"].append({
            "name": doc["name"], "checked": False, "others": i == 0,
            "state": STATE_LABELS["unreadable"] if unreadable else None, "bad": unreadable,
            "desc": f"{doc['original']} · {counted(doc['parts'], 'part')}"
            if "original" in doc else f"local/documents/{doc['name']}/",
        })  # fmt: skip
    return chooser


async def _about(worker: Worker, params: dict[str, str | None]) -> str:
    """About Clarity: the version and commit running, and the llama.cpp commit it pins."""
    state = await result_of(worker, "state")
    return templates.get_template("about.html").render(
        clarity=state["clarity"], llama_cpp_commit=state["llama_cpp_commit"]
    )


# --- The replies pop-out and Compare, from /compare


def value_words(value: Any, name: str = "") -> str:
    """A value as Python writes it (1.0, 1e-05), so the screen matches the log and /set; an
    amount of 1,000 or more has separators, as the page's other numbers do. `name` (a setting,
    or a record's dotted path) keeps an
    ID plain, to be copied: a seed, a token ID, anything `*_id` (a list of IDs is joined
    plain). A number box keeps the plain number. A text setting (prefill) is quoted, as a
    profile writes it, so its edge spaces and line breaks show."""
    if SETTING_RANGES.get(name, ("",))[0] == "text":
        return written(value)
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    last = name.rsplit(".", 1)[-1]
    amount = last != "seed" and not last.endswith("_id")
    if amount and isinstance(value, int) and abs(value) >= 1000:
        return f"{value:,}"
    return str(value)


def setting_words(name: str, value: Any) -> str:
    """A setting as a row or a card says it, when it's what differs."""
    if name == "steering_scale":
        return "not steered" if value == 0 else f"steered ×{value}"
    return f"{name} {differs_words(value, name)}"


def differs_words(value: Any, name: str) -> str:
    """A value where replies differ in it: `value_words`, but a long text setting cut to its
    end, as the terminal's Compare cuts it, since a /continue prefill differs there."""
    if SETTING_RANGES.get(name, ("",))[0] == "text":
        return ending(value)
    return value_words(value, name)


def changed_words(settings: dict[str, Any], joiner: str = " ") -> str:
    """Settings as "now at …" and the divider say them: steering's strength by that word."""
    names = {"steering_scale": "strength"}
    return joined(f"{names.get(n, n)}{joiner}{differs_words(v, n)}" for n, v in settings.items())


def numbers(ks: list[int]) -> str:
    """Reply numbers as a range when they run on ("4–6"), else listed ("1, 3")."""
    run = ks == list(range(ks[0], ks[0] + len(ks))) and len(ks) > 2
    return f"{ks[0]}–{ks[-1]}" if run else ", ".join(str(k) for k in ks)


def pair_note(pair: dict[str, Any], same_answer: bool = False) -> str | None:
    """What a matched pair shows instead of a split marker, if anything."""
    if pair["first_different_token"] is None:
        return "the same text"
    if pair.get("reasoning_differs"):
        if same_answer:
            return "the same answer; the reasoning differs"
        return "the reasoning differs, so the answers aren’t marked"
    if pair["prefix"]:
        return "the same until the shorter one ends"
    if pair["first_different_char"] is None:  # equal answers on a thinking model
        return "parts outside the reasoning and the answer"
    return None


STOPS = {"cancelled": "stopped by you", "limit": "stopped at the token limit"}


def same_seeds(n: int) -> str:
    return "the same seed" if n == 1 else f"the same {n} seeds"


def reply_rows(compared: dict[str, Any]) -> list[dict[str, Any]]:
    """The pop-out's rows: what differs (the seed, and the settings when the replies fall in
    groups), how each stopped and where its branch went, and a divider where a group starts,
    stating its settings: not how it was made, which a sweep or a Regenerate could have."""
    replies, groups = compared["replies"], compared["groups"]
    rows: list[dict[str, Any]] = []
    for i, reply in enumerate(replies):
        words = [f"seed {reply['seed']}"]
        if len(groups) > 1:
            words += [setting_words(n, v) for n, v in groups[reply["group"]]["settings"].items()]
        if reply["stop_type"] in STOPS:
            words.append(STOPS[reply["stop_type"]])
        later = reply["later_turns"]  # said only for a reply that went on (rows show what differs)
        if later:
            words.append(f"continued, {later} more turn{'' if later == 1 else 's'}")
        divider = None
        if i and reply["group"] != replies[i - 1]["group"]:
            divider = "At " + changed_words(groups[reply["group"]]["settings"])
        rows.append({**reply, "words": " · ".join(words), "divider": divider})
    return rows


def answers_last(compared: dict[str, Any], state: dict[str, Any]) -> bool:
    """Whether /compare's message is your last one, answered: where /regen acts."""
    turns = state["turns"]
    return (
        len(turns) > 1
        and turns[-2]["turn_id"] == compared["message"]["turn_id"]
        and turns[-1]["role"] == "assistant"
    )


async def _replies(worker: Worker, params: dict[str, str | None]) -> str:
    """The replies pop-out for the message the call answers: its replies, More replies and
    the same seeds again (for your last message, where /regen acts), and Compare."""
    if not params["call"]:
        raise Refused(400, "Name a reply's call.")
    compared = await result_of(worker, "compare", params["call"])
    state = await result_of(worker, "state")
    return templates.get_template("replies.html").render(
        n=len(compared["replies"]),
        rows=reply_rows(compared),
        last=answers_last(compared, state),
        again=compared["again"],
        again_words=changed_words(compared["again"]["now"]) if compared["again"] else None,
        same_seeds=same_seeds,
    )


async def _compare(worker: Worker, params: dict[str, str | None]) -> str:
    """Compare: the replies side by side. Matched seeds line up in rows, with a column per
    group of settings and a marker where each parts from the first column's; otherwise cards,
    with a warning when both the seed and a setting differ."""
    if not params["call"]:
        raise Refused(400, "Name a reply's call.")
    compared = await result_of(worker, "compare", params["call"])
    state = await result_of(worker, "state")
    settings = await result_of(worker, "settings")
    backend = settings["backend"]
    replies, groups = compared["replies"], compared["groups"]
    differ = [n for n in (groups[0]["settings"] if len(groups) > 1 else {})]
    names = joined("strength" if n == "steering_scale" else n for n in differ)
    order = compare_order(compared)  # by value when one number differs
    for reply in replies:
        words = [f"seed {reply['seed']}"]
        if len(groups) > 1:
            words += [setting_words(n, v) for n, v in groups[reply["group"]]["settings"].items()]
        reply["head"] = f"reply {reply['k']} of {len(replies)} · " + " · ".join(words)
        reply["stop"] = STOPS.get(reply["stop_type"])
        count = reply["output_tokens"]
        reply["count"] = f"{count} token{'' if count == 1 else 's'}"
        reply["no_answer"] = no_answer(reply)
        # The thread's bookmark on each card, named for its reply ("reply K of N"); none
        # while a command changes the chat, or without a call ID (a log another program wrote).
        which = f"reply {reply['k']} of {len(replies)}"
        named = reply["marks"] or reply["notes"]
        reply["bookmark"] = (
            (f"{mark_label(reply)}, {which}" if named else f"Mark {which}")
            if changing(state) is None and CALL_ID.fullmatch(reply["call_id"] or "")
            else None
        )
    rows, columns, sentence = [], [], None
    if compared["pairs"]:
        # Either reply of a pair may be the first column's, when the columns are sorted: the
        # cut holds for both, since their tokens agree before it.
        pairs = {}
        for p in compared["pairs"]:
            pairs[p["a"], p["b"]] = pairs[p["b"], p["a"]] = p
        for g in order:
            # A strength column is "Strength 0.0", not "not steered".
            label = " · ".join(changed_words({n: v}) for n, v in groups[g]["settings"].items())
            value = groups[g]["settings"].get("steering_scale")
            columns.append({"label": label[:1].upper() + label[1:], "value": value})
        for seed in dict.fromkeys(r["seed"] for r in replies):
            cells = [[r for r in replies if r["seed"] == seed and r["group"] == g] for g in order]
            for i in range(max(len(c) for c in cells)):
                row = [c[i] if i < len(c) else None for c in cells]
                first = row[0]
                for cell in row[1:]:
                    pair = first and cell and pairs.get((first["call_id"], cell["call_id"]))
                    if pair:
                        cell["note"] = pair_note(pair, first["text"] == cell["text"])
                        cut = pair["first_different_char"]
                        if cell["note"] is None and cut is not None:
                            cell["parts"] = (cell["text"][:cut], cell["text"][cut:])
                rows.append({"seed": seed, "cells": row})
        # "differs only in" holds only when every reply had the same prompt.
        # In each row, the reply made first is the one whose seed the others reused.
        if all(all(row["cells"]) for row in rows) and compared["same_prompt"]:
            made_first = sorted(
                (min(row["cells"], key=lambda r: r["k"]) for row in rows), key=lambda r: r["k"]
            )
            firsts = {r["k"] for r in made_first}
            later_ks = [r["k"] for r in replies if r["k"] not in firsts]
            noun = "seed" if len({r["seed"] for r in made_first}) == 1 else "seeds"
            whose = "reply" if len(made_first) == 1 else "replies"
            sentence = (
                f"{'Reply' if len(later_ks) == 1 else 'Replies'} {numbers(later_ks)} reused the "
                f"{noun} of {whose} {numbers([r['k'] for r in made_first])}, so each row differs "
                f"only in {names}."
            )
            if differ == ["steering_scale"] and len(rows) > 1:  # too many numbers to read
                sentence = "Each row reuses one seed, so its replies differ only in strength."
    strength = bool(rows) and differ == ["steering_scale"]
    seeding = None  # Add a seed: only for your last message, where /regen and /sweep act
    if strength:
        strength_columns(
            columns,
            replies,
            groups,
            settings["settings"]["steering_scale"],
            state["keep"],
            starts=backend == "llama.cpp",
        )
        if answers_last(compared, state):
            seeding = {"waits": seed_waits(compared, columns, settings["settings"])}
            if not seeding["waits"]:  # what it makes from where the chat is now
                now = settings["settings"]["steering_scale"]["value"]
                # Its sweep also makes each seed with no reply at a strength: a gap in the
                # seed's first row. It tries the chat's own strength only for a gap there.
                firsts: dict[Any, list] = {}
                for row in rows:
                    firsts.setdefault(row["seed"], row["cells"])
                gaps = [
                    sum(cells[i] is None for cells in firsts.values()) for i in range(len(columns))
                ]
                plan = [
                    c["value"]
                    for c, gap in zip(columns, gaps, strict=True)
                    if c["value"] != now or gap
                ]
                starts = model_starts(now, plan)
                filled = sum(gaps)
                makes = f"Add a seed makes {len(columns) + filled} more replies" + (
                    f": one at each strength, and {filled} where a seed has none yet"
                    if filled
                    else ", one at each strength"
                )
                if backend == "llama.cpp" and starts:  # its /regen at `now` starts nothing
                    makes += f"; on llama.cpp, {starts} model starts"
                seeding["makes"] = makes + "."
                # The line while its first reply is made, at the chat's strength.
                at = value_words(now)
                seeding["adding"] = f"Adding a seed: strength {at} (1 of {1 + len(plan)})…"
    keeping = None
    if any(c.get("save") for c in columns):
        chat = value_words(settings["settings"]["steering_scale"]["value"])
        keeping = {
            "title": f"Save strength {chat} to the profile?",
            "consequence": (
                f"Nothing else in the file changes. New chats on "
                f"{PurePosixPath(state['keep']['path']).stem} start at {chat}. This chat and "
                "other logged chats keep the profile they started with."
            ),
        }
    # Only what tells the replies apart from a default run: not a sampler at its neutral
    # value, an off setting, the sampler list, "not steered" on a profile with no vector, or
    # repeat_last_n when every penalty is neutral (it changes nothing then).
    shown = compared["same"]
    penalties = ("repeat_penalty", "presence_penalty", "frequency_penalty")
    penalties_off = all(n in shown and at_rest(n, shown[n]) for n in penalties)
    same = [
        setting_words(n, v)
        for n, v in shown.items()
        if n != "samplers"
        and not (n == "repeat_last_n" and penalties_off)
        and not (at_rest(n, v) and not (n == "steering_scale" and settings["steering"]))
    ]
    return templates.get_template("compare.html").render(
        compared=compared,
        replies=replies,
        rows=rows,
        columns=columns,
        sentence=sentence,
        mixed=len(groups) > 1 and not compared["pairs"],
        marked=any(cell and cell.get("parts") for row in rows for cell in row["cells"]),
        names=names,
        strength=strength,
        keeping=keeping,
        seeds=seed_line(rows, columns) if strength else None,
        seeding=seeding,
        waits=waits_words(state),
        label_set=label_set_in_force(settings),
        same=" · ".join(
            [f"profile {state['profile']}", f"{state['model_name']} · runs on {backend}", *same]
            + (["the prompt"] if compared["same_prompt"] else [])
        ),
    )


def seed_line(rows: list[dict[str, Any]], columns: list[dict[str, Any]]) -> str:
    """Compare's seed line: how many seeds each strength has, as one count when every row
    has a reply at each; a stopped Add a seed leaves some with one fewer, and a reply at a
    strength the others lack makes a row of its own."""
    counts = [sum(1 for row in rows if row["cells"][i]) for i in range(len(columns))]
    if len(set(counts)) == 1 and not all(all(row["cells"]) for row in rows):
        n = counts[0]
        return f"{n} seed{'s' if n != 1 else ''} at each strength, {len(rows)} in all."
    if len(set(counts)) == 1:
        n = counts[0]
        return "1 seed: one sample at each strength." if n == 1 else f"{n} seeds at each strength."
    parts = []
    for n in sorted(set(counts), reverse=True):
        values = joined(
            [value_words(c["value"]) for c, k in zip(columns, counts, strict=True) if k == n]
        )
        parts.append(f"{n} seeds at strength {values}" if not parts else f"{n} at {values}")
    return ", ".join(parts) + "."


def seed_waits(
    compared: dict[str, Any], columns: list[dict[str, Any]], chat: dict[str, Any]
) -> str | None:
    """Why Add a seed waits, though no command runs: its /regen makes the new seed's first
    reply at the chat's settings, so they must be Compare's, at one of its strengths."""
    now = chat["steering_scale"]["value"]
    if now not in [c["value"] for c in columns]:
        return (
            f"This chat is at strength {value_words(now)}, which has no reply here. Add a seed "
            "waits until the chat is at one of these strengths."
        )
    moved = {n: v for n, v in compared["same"].items() if n in chat and chat[n]["value"] != v}
    if moved:
        return f"Waits until this chat is back at {changed_words(moved)}."
    return None


def strength_columns(
    columns: list[dict[str, Any]],
    replies: list[dict[str, Any]],
    groups: list[dict[str, Any]],
    setting: dict[str, Any],
    keep: dict[str, Any] | None,
    starts: bool = False,
) -> None:
    """Compare's strength columns: "Use V in this chat" on each (`use`), except the chat's
    own strength, which says so (`here`), from the next reply if the reply shown was made at
    another. Use of the profile's strength goes back to it, so the chat no longer differs.
    When a new strength `starts` the model (llama.cpp), Use carries the line the page shows
    until it has.

    The chat's own column offers Save to the profile (`save`) when /keep could write the
    file (`keep`, from /state) and it says another strength, or none /keep can read: then
    Save's check says why it won't write."""
    chat = setting["value"]
    profile = (setting.get("profile") or {}).get("value") if setting["origin"] == "chat" else None
    shown = next(
        (groups[r["group"]]["settings"]["steering_scale"] for r in replies if r["current"]), None
    )
    for column in columns:
        value = column["value"]
        if value == chat:
            later = "" if shown == chat else ", from the next reply"
            column["here"] = f"In this chat{later}"
            if keep is not None and keep["value"] != chat:
                column["save"] = f"Save {value_words(value)} to the profile…"
        else:
            column["use"] = {
                "args": "steering_scale"
                if value == profile
                else f"steering_scale {setting_text(value)}",
                "label": f"Use {value_words(value)} in this chat",
                "starting": f"Starting the model at strength {value_words(value)}…"
                if starts
                else None,
            }
        column["args"] = setting_text(value)


# --- Settings, from /settings

COMMON = ("temperature", "top_p", "max_tokens", "seed")
SLIDERS = {"temperature": (0, 2, 0.05), "top_p": (0, 1, 0.01), "min_p": (0, 1, 0.01)}
PENALTY_ROWS = ("repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty")
OFF = {
    "logprobs": 0,
    "steering_scale": 0.0,
    "prefill": "",
}  # a sampler at its NEUTRAL value is "neutral"


def at_rest(name: str, value: Any) -> str | None:
    """ "neutral" for a sampler at the value that leaves it without effect (temperature 1
    isn't off), "off" for logprobs or steering at 0, else None."""
    if name in NEUTRAL:
        return "neutral" if value == NEUTRAL[name] else None
    return "off" if value == OFF.get(name) else None


def setting_row(name: str, setting: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """One row: its value and origin, its line of help, a slider where SLIDERS has one
    (with the neutral and the model's value marked), and its one way back when changed."""
    value, origin = setting["value"], setting["origin"]
    row: dict[str, Any] = {
        "name": name,
        "value": value,
        "in_use": value_words(value, name),
        "origin": origin,
        "help": SETTING_HELP.get(name),
        "slider": SLIDERS.get(name),
        "integer": SETTING_RANGES[name][0] == "integer",
        "text": SETTING_RANGES[name][0] == "text",
        "marks": [],
        "buttons": [],
        "choices": None,
    }
    if row["slider"]:
        if name in NEUTRAL:
            row["marks"].append((NEUTRAL[name], f"neutral {value_words(NEUTRAL[name])}"))
        if name in model:
            row["marks"].append((model[name], f"model {value_words(model[name])}"))
    if name == "steering_scale" and value != 0:  # Off (0) whenever steering is on
        row["buttons"].append(("steering_scale 0", "Off (0)"))
    if origin == "chat":
        back = setting["profile"]
        rest = at_rest(name, back["value"]) if name != "steering_scale" else None
        label = (
            f"{rest.capitalize()} ({value_words(back['value'], name)})"
            if rest
            else f"Back to {value_words(back['value'], name)} ({back['origin']})"
        )
        row["buttons"].append((name, label))
    return row


def changed_names(settings: dict[str, Any]) -> list[str]:
    """What this chat changed, from /settings: for Reset all and the picker's count. The
    Documents rows count; ctx_size doesn't, as it has its own way back."""
    both = {**settings["settings"], **(settings.get("documents") or {})}
    both["label_set"] = settings["label_set"]  # its row is in the panel too
    return [name for name, setting in both.items() if setting["origin"] == "chat"]


def labels_row(view: dict[str, Any]) -> dict[str, Any] | None:
    """The Labels section's row: a button per set in the file, the
    one in force pressed, and its way back when this chat changed it. None when there's no
    file, no set in force and nothing to say about the file."""
    value, base = view["value"], view["base"]
    if not (view["sets"] or value or view["problem"]):
        return None
    back = f"Back to {base['value']} ({base['origin']})" if base["value"] else "Back to no set"
    return {
        "name": "label_set",
        "value": value,
        "in_use": value or "no set",
        "origin": view["origin"],
        "help": SETTING_HELP["label_set"],
        "choices": [(f"label_set {name}", name, name == value) for name in view["sets"]],
        "buttons": [("label_set", back)] if view["origin"] == "chat" else [],
        "labels": view["labels"],
        "problem": view["problem"],
    }


CTX_PRESETS = (4096, 8192, 16384, 32768)  # the four sizes the row offers


def ctx_choices(size: dict[str, Any]) -> list[int]:
    """The Context row's sizes: the presets up to the size the running model was trained on
    (all four before a model runs), and the size in use, in size order."""
    most = size["trained"] or max(CTX_PRESETS)
    return sorted({*(c for c in CTX_PRESETS if c <= most), size["value"]})


def choice_row(
    name: str, setting: dict[str, Any], choices: list[Any] | None, integer: bool
) -> dict[str, Any]:
    """A Documents row or the Context row: a button for each choice, the one in
    use pressed, or a number box; and Back to the base when this chat set it.
    The template reads a missing slider, marks or choices as none."""
    value, origin, base = setting["value"], setting["origin"], setting["base"]
    row = {
        "name": name,
        "value": value,
        "in_use": value_words(value, name),
        "origin": origin,
        "help": SETTING_HELP[name],
        "integer": integer,
        "buttons": [(name, f"Back to {value_words(base['value'], name)} ({base['origin']})")]
        if origin == "chat"
        else [],
    }
    if choices:
        row["choices"] = [(f"{name} {c}", value_words(c, name), c == value) for c in choices]
    return row


def try_strengths(settings: dict[str, Any], running: dict[str, Any] | None) -> dict[str, Any]:
    """The Strength row's Try strengths: the line under it (`line`, or None), and whether
    the button waits for the reason in its line (`blocked`); while a command runs it waits
    with the panel's other controls.
    The strengths are the ones /settings' `sweep` would make a reply at, never worked out
    here; while a sweep runs, `sweep` is planned from the strength being tried, so the line
    gives the sweep's place from /state instead."""
    place = (running or {}).get("sweep") if (running or {}).get("command") == "sweep" else None
    if place is not None:
        line = (
            f"Trying strength {value_words(place['value'])} ({place['k']} of {place['n']})… "
            "The strength goes back when it's done."
        )
        return {"line": line, "blocked": False}
    if running is not None and running["command"] not in READS:
        return {"line": None, "blocked": False}  # the panel's waits line says why
    sweep = settings["sweep"]
    if sweep is None:
        setting = settings["settings"]["steering_scale"]
        profile = (setting.get("profile") or {}).get("value", setting["value"])
        if not setting["value"] and not (setting["origin"] == "chat" and profile):
            line = (
                "This chat's strength is 0, in the chat and in its profile. Set a strength first."
            )
        else:
            line = "Try strengths waits until your last message has a reply."
        return {"line": line, "blocked": True}
    to_make = [v for v in sweep["values"] if v["seeds"]]
    if not to_make:
        listed = joined([value_words(v["value"]) for v in sweep["values"]])
        line = (
            f"This message already has a reply at strength {listed}. Try strengths opens "
            "Compare. To try others, change the strength first."
        )
        return {"line": line, "blocked": False}
    replies = sum(len(v["seeds"]) for v in to_make)
    seeds = {s for v in to_make for s in v["seeds"]}
    count = f"{replies} {'reply' if replies == 1 else 'replies'}"
    same = f"the same {'seeds' if len(seeds) > 1 else 'seed'} ({count})"
    line = (
        "Answers your last message again at strength "
        f"{joined([value_words(v['value']) for v in to_make])} with {same}, then opens Compare."
    )
    if sweep["starts"]:
        line += (
            " On llama.cpp the model starts again for each new strength and once to come "
            f"back: {sweep['starts']} starts."
        )
    return {"line": line, "blocked": False}


def sweep_status(running: dict[str, Any] | None) -> str | None:
    """The thread's line while Try strengths runs: the strength being tried, or the start
    that comes back to the chat's own. None before the first strength, or for another
    command."""
    place = (running or {}).get("sweep") if (running or {}).get("command") == "sweep" else None
    if place is None:
        return None
    if place.get("back"):
        return "Going back to this chat's strength…"
    return f"Trying strength {value_words(place['value'])} ({place['k']} of {place['n']})…"


def panel_waits(command: str | None) -> str | None:
    """Why Settings' controls wait, from the command that runs."""
    return (
        "Changes wait until the strengths are tried."
        if command == "sweep"
        else "Changes wait until this reply is done."
        if command in REPLY_COMMANDS
        else "Changes wait until the file is read."
        if command == "attach"
        else None
    )


def settings_panel(
    settings: dict[str, Any], waits: str | None, running: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What the Settings panel draws, from /settings: Common, Documents (chat mode),
    Steering, Probabilities, Context, Stop (text mode), Labels, More
    settings, and the Transformers lines from `not_applied`."""
    values = settings["settings"]
    model = (settings["recommended"] or {}).get("values", {})
    transformers = settings["backend"] == "transformers"
    samplers = values["samplers"]["value"]
    more = ["min_p", "top_k"]
    # Continuation mode has no prefill: what you send is already the start of the model's text.
    prefill = [] if settings["profile"]["mode"] == "continuation" else ["prefill"]
    if "penalties" in samplers:
        more += ["repeat_penalty"] if transformers else list(PENALTY_ROWS)
    unused = [{**e, "value": value_words(e["value"], e["name"])} for e in settings["not_applied"]]
    found = settings.get("documents")  # chat mode only
    documents = found and [
        choice_row(
            n,
            found[n],
            ["meaning", "words"] if n == "search_method" else None,
            integer=n == "budget",
        )  # fmt: skip
        for n in CHAT_KEYS  # words search has no minimum, so its row goes
        if n != "min_similarity" or found["search_method"]["value"] == "meaning"
    ]
    return {
        "profile": settings["profile"]["name"],
        "waits": waits,
        "changed": changed_names(settings),
        "documents": documents,
        "applies": SENTENCES["searching_applies"],
        "context": (size := settings.get("ctx_size"))
        and choice_row("ctx_size", size, ctx_choices(size), integer=True),
        "memory": (settings.get("memory") or {}).get("text"),  # Metal's figures only
        # The profile's stop strings, as it writes them; chat mode sends none.
        "stop": {
            "strings": ", ".join(map(written, settings["stop"])) or "none",
            "origin": settings["stop_origin"],
        }
        if settings["profile"]["mode"] != "chat"
        else None,
        "no_embedder": problem_words(
            {"state": "no_embedder"}, terminal=False, where="chat", at_send=False
        ),
        "common": [setting_row(n, values[n], model) for n in COMMON],
        "steering": settings["steering"],
        "strength": setting_row("steering_scale", values["steering_scale"], model)
        if settings["steering"]
        else None,
        "try_strengths": try_strengths(settings, running) if settings["steering"] else None,
        "track": [
            {
                "name": PurePosixPath(t["file"]).stem,
                "line": tracking.table_words(t),
                "sha256": t["sha256"][:12],
            }
            for t in settings["track"] or []
        ],
        "logprobs": setting_row("logprobs", values["logprobs"], model),
        "more": [setting_row(n, values[n], model) for n in [*more, *prefill]],
        "labels": labels_row(settings["label_set"]),
        "labels_keep": SENTENCES["labels_keep"],
        "penalties_off": "penalties" not in samplers,
        "samplers": samplers,
        "samplers_origin": values["samplers"]["origin"],
        "transformers": transformers,
        "fixed_order": FIXED_ORDER,
        "unused": unused if transformers else [],
    }


def redraw_read(params: dict[str, str | None], state: dict[str, Any]) -> Read:
    """How a panel reads after /state. A redraw while a command runs reads only what answers
    at once: a sweep can start a model after /state was read, and a read queued then waits
    until the sweep ends. A panel you open waits for it."""
    return result_now if params.get("redraw") == "1" and changing(state) else result_of


async def _settings(worker: Worker, params: dict[str, str | None]) -> str | None:
    """The Settings panel. /settings answers during a reply or a file's read; its controls
    then wait, and say until when. None (204) for a redraw that would wait: the page keeps
    the panel as drawn until a redraw whose reads run at once, such as the one when a
    sweep's start ends, or the one when the command ends."""
    state = await result_of(worker, "state")
    settings = await redraw_read(params, state)(worker, "settings")
    if settings is None:
        return None
    waits = panel_waits((state["running"] or {}).get("command"))
    panel = settings_panel(settings, waits, state["running"])
    return templates.get_template("settings.html").render(**panel)


# --- Details, from /prompt CALL_ID

STOP_WORDS = {  # Stopped, in words, then the record's own code
    "eos": "end of text",
    "word": "at a stop word",
    "limit": "at the token limit",
    "cancelled": "stopped by you",
    "none": "none",
}


def unhighlighted(call: dict[str, Any]) -> str | None:
    """Why the prompt isn't highlighted, or None when it is: `message_spans` is
    {"unavailable": REASON}, or missing from a call logged before v0.2.1."""
    spans = call.get("message_spans")
    if spans is None:
        return "this call was logged before Clarity recorded which text the template wrote (v0.2.1)"
    if isinstance(spans, dict):  # a log another program wrote may give no reason
        return str(spans.get("unavailable", "the log gives no reason")).rstrip(".")
    return None


def ids_by_span(ids: list[int], spans: Any) -> list[tuple[str, str | None]] | None:
    """The reply's IDs by span, for Token IDs to draw as Text does; None, for the bare list,
    unless the spans cover every ID in order."""
    if not isinstance(spans, list) or not thinking.covers(spans, len(ids)):
        return None
    return [(" ".join(map(str, ids[slice(*span["tokens"])])), span["kind"]) for span in spans]


def call_date(call: dict[str, Any]) -> dict[str, str] | None:
    """The date the call's chat template wrote, if it asked for one, and whether the profile or
    the chat's start set it."""
    date = (call.get("template") or {}).get("date")
    if not date:
        return None
    today = tomllib.loads(call["profile"]["toml"]).get("template_date") == "today"
    return {"value": date, "origin": "today" if today else "profile"}


def prompt_pieces(call: dict[str, Any]) -> list[tuple[str, str | None]]:
    """The prompt text in pieces, each with who put it there: "template" when the template
    or the profile wrote it, "added" for a framing line or a document Clarity put in your
    message (`added`), "prefill" for the start of the reply you gave, "retokenized" for a
    model's part in continuation mode that came back as other tokens than it wrote, else
    None; one piece when the spans aren't there (see unhighlighted)."""
    text, pieces, at = call.get("prompt_text") or "", [], 0
    spans = call.get("message_spans")
    for span in spans if isinstance(spans, list) else []:
        start, end = span["chars"]
        if start > at:
            pieces.append((text[at:start], None))
        if span["kind"] in ("template", "profile"):
            pieces.append((text[start:end], "template"))
        elif span["kind"] == "prefill":
            pieces.append((text[start:end], "prefill"))
        elif span.get("as_written") == "retokenized":
            pieces.append((text[start:end], "retokenized"))
        else:
            inner = start
            for added in span.get("added", []):
                first, last = added["chars"]
                if first > inner:
                    pieces.append((text[inner:first], None))
                pieces.append((text[first:last], "added"))
                inner = max(inner, last)
            if end > inner:
                pieces.append((text[inner:end], None))
        at = max(at, end)
    if at < len(text):
        pieces.append((text[at:], None))
    return pieces


def attachment_rows(call: dict[str, Any], turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    # `turns`: /prompt's prompt_attachments, the call's own messages with attachments, on
    # whatever branch.
    """Details' Attachments row: each document in this prompt and each framing line,
    the message it was sent with, and where it sits in the prompt's tokens with its count,
    from the spans' `added`."""
    by_id = {turn["turn_id"]: turn for turn in turns}
    spans = call.get("message_spans")
    rows = []
    for entry in spans if isinstance(spans, list) else []:
        turn = by_id.get(entry.get("turn_id"))
        if turn is None:  # no attachments: its framing line and parts are search's
            continue
        for added in entry.get("added", []):
            if added["what"] == "attachment":
                attachment = turn["attachments"][added["index"]]
                what = f"{attachment['name']} · {how_words(attachment)}"
            elif added["what"] == "framing":
                what = "Framing line"
            else:  # a found part: Details draws those in their own section
                continue
            start, end = added["tokens"]
            said = turn["text"] if len(turn["text"]) <= 40 else turn["text"][:40].rstrip() + "…"
            rows.append(
                {
                    "kind": added["what"],
                    "what": what,
                    "with": f"“{visible_controls(said)}”",
                    "tokens": f"{start:,} to {end - 1:,} · {end - start:,} tokens",
                }
            )
    return rows


def stopped_words(call: dict[str, Any], eog: list[dict[str, Any]] | None) -> str:
    """ "end of text · eos · <|im_end|>": the words, the code, and what stopped it: the end
    token's text when llama-server's startup named it, else its ID; the stop word."""
    code = call.get("stop_type") or "none"
    words = [STOP_WORDS.get(code, code), code]
    if code == "eos" and call.get("output_ids"):
        end = call["output_ids"][-1]
        texts = {t["id"]: t["text"] for t in eog or []}
        words.append(texts.get(end, str(end)))
    elif code == "word":
        words.append(call.get("stopping_word", "").replace("\n", "\\n"))
    return " · ".join(words)


SHOWN_CHANGES = 5  # per fact, as the terminal shows them; the record has the rest


def changed_lines(differences: dict[str, list[dict[str, Any]]], record: str) -> list[str]:
    """Each recorded difference as "machine · macos.version 26.0.1 → 26.1", at
    most SHOWN_CHANGES per fact, then how many more `record` holds. A replay's result in
    Details and a reopened chat's list of what changed both say changes this way."""

    def clipped(entry: dict[str, Any], key: str) -> str:  # a /props entry can be long
        words = value_words(entry[key], entry["path"])  # the record has it all
        return words if len(words) <= 70 else words[:69] + "…"

    lines = []
    for fact, entries in differences.items():
        lines += [
            f"{fact} · {e['path']} {clipped(e, 'logged')} → {clipped(e, 'now')}"
            for e in entries[:SHOWN_CHANGES]
        ]
        if len(entries) > SHOWN_CHANGES:
            lines.append(f"{fact} · {len(entries) - SHOWN_CHANGES} more in {record}")
    return lines


def replay_result(replay: dict[str, Any]) -> dict[str, Any]:
    """A replay's short label, what changed since the
    call (changed_lines), its notes and its own flags."""
    differences = replay.get("differences") or {}
    facts = [n for n in differences if n not in CANNOT_CHANGE_OUTPUT]
    # A changed try record isn't counted, since it can't change the reply, but it's listed:
    # it changes what the readings say. The client and the libraries aren't.
    shown = [n for n in differences if n in facts or n == "held_out"]
    changed = changed_lines({n: differences[n] for n in shown}, "the replay record")
    if replay["identical"]:
        label = "Identical"
    elif replay.get("unexplained_difference"):
        which = "that" if compared_all(replay) else "compared that"  # its notes say what wasn't
        label = f"The replay differs, and nothing {which} could explain it changed"
    else:
        noun = "thing" if len(facts) == 1 else "things"
        label = f"Different · {len(facts)} {noun} changed since"
    return {
        **replay,
        # None when the replay matched: the record has no such key, which the template
        # would read as present (Jinja's Undefined isn't None).
        "first_different_token": replay.get("first_different_token"),
        "label": label,
        "changed": changed,
        "notes": replay_notes(replay),
    }


def percent(chance: float) -> str:
    # Rounded to whole percents, 0.996 would read "100%", certain; it isn't.
    if chance >= 0.995:
        return "over 99%"
    return f"{chance:.0%}" if chance >= 0.01 else "under 1%"


def probs_section(probs: dict[str, Any] | None, reply: str) -> dict[str, Any]:
    """Probabilities, from /probs: each token's piece of the reply, its band of shading (under
    10%, 10–30%, 30–60%, or none), its chance and log-probability, and the likeliest tokens
    the record holds; or, without them, the reason code."""
    if probs is None:
        return {"reason": "waits"}
    if probs.get("reason"):
        return {"reason": probs["reason"], "why": probs["unavailable"]}
    tokens = []
    for t in probs["tokens"]:
        chance = math.exp(t["logprob"])
        band = "p0" if chance < 0.1 else "p1" if chance < 0.3 else "p2" if chance < 0.6 else ""
        tokens.append(
            {
                **t,
                "piece": reply[t["start"] : t["end"]] if t["start"] is not None else None,
                "band": band,
                "pct": percent(chance),
                "top": [
                    (o["text"], percent(math.exp(o["logprob"])), o["id"] == t["id"])
                    for o in t["top"]
                ],
            }
        )
    return {
        "reason": None,
        "n": probs["logprobs"]["n"],
        "tokens": tokens,
        "shaded": all(t["piece"] is not None for t in tokens),
    }


PROBS_KEPT = 32  # calls whose /probs result Details keeps: the record doesn't change


def record_text(call: dict[str, Any]) -> str:
    """The whole record, indented, with each list of numbers on one line (a prompt's IDs
    would take a line each). JSON strings hold no line breaks, so the pattern only meets
    the layout."""
    text = json.dumps(call, indent=2, ensure_ascii=False, default=str)
    return re.sub(
        r"\[\n\s*(-?\d+(?:\.\d+)?(?:,\n\s*-?\d+(?:\.\d+)?)*)\n\s*\]",
        lambda m: "[" + ", ".join(n.strip() for n in m.group(1).split(",")) + "]",
        text,
    )


async def read_or_refusal(worker: Worker, name: str, args: str) -> dict[str, Any]:
    """A read's answer, `result` or a refusal's `error`, for a view that draws without it.
    The session stopping still answers 503."""
    answer = await worker.ask(name, args)
    if answer.get("stopped"):
        raise Refused(503, answer["error"])
    return answer


BAR_WIDTH = 400  # the Track bar's viewBox, scaled to the panel


def track_section(
    call: dict[str, Any], turns: list[dict[str, Any]] | tuple[()] = ()
) -> dict[str, Any] | None:
    """Details' Track section for a tracked call, or None. The main reading is the first
    table and block whose vector passed, or the first: its sentences, and its bar when it
    passed, whose axis is the reading itself, with a mark for each earlier reply in `turns`
    (/state's branch) read on the same table and block. Every other table and block is a
    line, as /history gives it. A failed track check comes first: the reading may sit beside
    the wrong token."""
    reading = tracking.summary(call)
    if reading is None:
        return None
    if isinstance(reading, dict):  # stopped, or changed in memory
        (line,) = tracking.reading_lines(reading)  # the heading says it: no lines under it
        return {
            "summary": line,
            "lines": [],
            "bar": None,
            "key": None,
            "so_far": None,
            "check": None,
        }
    main = next((at for at in reading if at["fraction"] is not None), reading[0])
    held = next(t["held_out"] for t in call["request"]["track"] if t["file"] == main["file"])
    lines = tracking.reading_sentences(main, held, bool(thinking.prefill_of(call)))
    lines += tracking.reading_lines([main])[1:]  # the steering's line
    lines += tracking.reading_lines([at for at in reading if at is not main])
    ids = [t["call_id"] for t in turns]
    before = turns[: ids.index(call["call_id"])] if call["call_id"] in ids else []
    earlier = [
        at
        for t in before
        if isinstance(t.get("track"), list)  # not a stopped reply's
        for at in t["track"]
        if (at["file"], at["block"]) == (main["file"], main["block"]) and at["fraction"] is not None
    ]
    bar = so_far = key = None
    if main["fraction"] is not None:
        sides = held["blocks"][str(main["block"])]
        dots = [v for v in (main["before"], main["reply_mean"]) if tracking.number(v)]
        dots += [at["before"] for at in earlier]
        values = [*dots, *(sides[s][k] for s in tracking.SIDES for k in ("lowest", "highest"))]
        low, high = min(values), max(values)
        pad = (high - low) * 0.06 or 1.0

        def x(v: float) -> float:
            return round(8 + (BAR_WIDTH - 16) * (v - low + pad) / (high - low + 2 * pad), 1)

        bar = {
            "width": BAR_WIDTH,
            "before": x(main["before"]),
            "reply": x(main["reply_mean"]) if tracking.number(main["reply_mean"]) else None,
            "marks": [x(at["before"]) for at in earlier],
            **{
                s: {
                    "lowest": x(sides[s]["lowest"]),
                    "width": round(x(sides[s]["highest"]) - x(sides[s]["lowest"]), 1),
                    "mean": x(sides[s]["mean"]),
                }
                for s in tracking.SIDES
            },
        }
        key = tracking.TRACK_HELP["bar"]
        if bar["reply"] is not None:  # a reply with a mean has its hollow dot
            key += " " + tracking.TRACK_HELP["hollow"]
        so_far = earlier and tracking.TRACK_HELP["so far"].format(
            fractions=" · ".join(tracking.typeset(at["fraction"]) for at in earlier)
        )
    return {
        "summary": tracking.reading_lines([main])[0],
        "lines": lines,
        "bar": bar,
        "key": key,
        "so_far": so_far or None,
        "check": CHECK_HELP["track"][1] if failed_check(call, "track") else None,
    }


def failed_check(call: dict[str, Any], name: str) -> bool:
    """Whether the call's check failed, by its flag or its own entry, as Details' summary
    counts it."""
    entry = (call.get("checks") or {}).get(name)
    return CHECK + name in (call.get("flags") or []) or (entry is not None and not entry.get("ok"))


async def _details(worker: Worker, params: dict[str, str | None]) -> str | None:
    """Details for one call: what the model got, the summary, Replay, the settings as logged
    and the whole record. /state comes first, so the queued reads after it (/compare,
    /probs) are asked only when nothing changes the chat; /prompt and /settings answer
    during a reply (a replay included). None (204) for a redraw that would wait, as in
    Settings."""
    if not params["call"]:
        raise Refused(400, "Name a call.")
    state = await result_of(worker, "state")
    ask = redraw_read(params, state)
    read = await ask(worker, "prompt", params["call"])
    settings = None if read is None else await ask(worker, "settings")
    if read is None or settings is None:
        return None
    call, replays = read["call"], read["replays"]
    turns = state["turns"]
    head = turns[-1]["call_id"] if turns and turns[-1]["role"] == "assistant" else None
    running = changing(state)
    k = n = None
    if call.get("turn_id") and running is None:  # /compare waits its turn
        compared = await read_or_refusal(worker, "compare", params["call"])
        # Refused (a log another program wrote), or the message's only reply: no "reply k of
        # n", which on a chat's third reply would read "reply 1 of 1".
        if "result" in compared and len(replies := compared["result"]["replies"]) > 1:
            k = next((r["k"] for r in replies if r["call_id"] == call["call_id"]), None)
            n = len(replies)
    flags = call.get("flags") or []
    failed = [f.removeprefix(CHECK) for f in flags if f.startswith(CHECK)]
    failed += [
        c for c, v in (call.get("checks") or {}).items() if not v.get("ok") and c not in failed
    ]
    timings = call.get("timings") or {}
    known = "prompt_ms" in timings or "predicted_ms" in timings
    seconds = (timings.get("prompt_ms", 0) + timings.get("predicted_ms", 0)) / 1000
    produced = call.get("tokens_predicted") or len(call.get("output_ids") or [])
    first = call.get("prompt_ids") or [None]
    error = call.get("error")
    replaying = running is not None and (running["command"], running["args"]) == (
        "replay",
        call["call_id"],
    )
    probs = worker.probs.get(call["call_id"])
    if probs is None and not error and running is None:  # /probs waits its turn
        read_probs = await read_or_refusal(worker, "probs", call["call_id"])
        probs = read_probs.get("result") or {
            "reason": "unreadable",
            "unavailable": page_words(read_probs["error"]),
        }
        worker.probs[call["call_id"]] = probs
        if len(worker.probs) > PROBS_KEPT:
            del worker.probs[next(iter(worker.probs))]
    seen = settings["earlier_reasoning"]
    return templates.get_template("details.html").render(
        call=call,
        k=k,
        n=n,
        earlier=bool(call.get("turn_id")) and call["call_id"] != head,
        error=error.partition(": ")[2] or error if error else None,
        # None when the call doesn't say (no prompt IDs, or no `bos` record): say neither.
        bos=None
        if first[0] is None or (call.get("bos") or {}).get("bos_token_id") is None
        else first[0] == call["bos"]["bos_token_id"],
        pieces=prompt_pieces(call),
        retokenized=RETOKENIZED.capitalize() + ".",
        track=track_section(call, turns),
        not_highlighted=unhighlighted(call),
        template_date=call_date(call),
        earlier_reasoning=earlier_reasoning_line(seen, "’") if seen else None,
        # The reply with its markers, by kind: a thinking format's spans, or a reply with no
        # format that wrote control tokens; None for any other.
        wrote=(wrote := call.get("output_spans") or read["control_runs"]),
        wrote_ids=ids_by_span(call.get("output_ids") or [], wrote),
        highlight_added=SENTENCES["highlight_added"],
        token_gloss=TOKEN_GLOSS,
        attachments=attachment_rows(call, read["prompt_attachments"]),
        documents=documents_section(call, read["found"], read["placement"]),
        attachments_caption=SENTENCES["attachments_caption"],
        attached=bool(read["prompt_attachments"]),  # a message in this prompt had some
        prompt_mode=(call.get("bos") or {}).get("mode"),
        stopped=stopped_words(call, settings.get("eog_tokens")),
        length=f"{produced} tokens · " + (f"{seconds:.1f} s" if known else "time unknown"),
        model_line=f"{call['model']['tokenizer_repo'].rsplit('/', 1)[-1]} · runs on "
        f"{(call.get('backend') or {}).get('backend', 'llama.cpp')}",
        failed=failed,
        check_help=CHECK_HELP,
        checks=[
            (name, v.get("ok") and name not in failed)
            for name, v in (call.get("checks") or {}).items()
        ],
        ignored=[e for e in call.get("not_applied") or [] if e.get("affects_output")],
        replays=[{**replay_result(r), "facts": replay_facts(r, call)} for r in replays],
        # A cancelled reply can't be replayed: said up front, with the refusal's sentence.
        unreplayable=cancelled_refusal(call["call_id"])
        if call.get("stop_type") == "cancelled"
        else None,
        replaying=replaying,
        waits=waits_words(state),  # Replay's, once it isn't replaying; and Probabilities'
        settings=[
            (name, listed_value(name, v["value"]), at_rest(name, v["value"]), v["origin"])
            for name, v in call["settings"].items()
        ],
        seed_drawn=call.get("seed_drawn"),
        record=record_text(call),
        probs=probs_section(probs, call.get("output_text") or ""),
        # The reply's probabilities cover the model's part: the answer's start you gave
        # leads the shaded copy, unshaded.
        prefilled=bool(thinking.prefill_of(call)),
        prefilled_answer=prefilled_answer(call),
    )


def listed_value(name: str, value: Any) -> str:
    """A value in Details' settings list: a long text setting (prefill) by its end, where
    your text is; the prompt view above shows it whole."""
    if SETTING_RANGES.get(name, ("",))[0] == "text":
        return ending(value)
    return value_words(value, name)


def prefilled_answer(call: dict[str, Any]) -> str:
    """The start of a prefilled reply's answer you gave, as the thread shows it; "" with
    none."""
    given = call.get("prefill_parts")
    return thinking.parts(given, call.get("thinking_format", ""))[0] if given else ""


# --- Branches, from /branches all


def branch_source(source: dict[str, Any] | None) -> str:
    """Where a branch left the rest: a reply ("reply 2 of 4 · seed 43") or a message beside
    another ("your message 1 of 2 · seed 42"). Either message may be the edited one, or one
    sent after going back, so the words don't say which."""
    if source is None:
        return ""
    what = "your message" if source["kind"] == "edit" else "reply"
    return f"{what} {source['k']} of {source['n']} · seed {source['seed']}"


def end_label(end: dict[str, Any]) -> str:
    """A branch end's heading: where it came from, or, when it's that fork's own reply and
    went no further, which reply it is."""
    source = end["from"]
    if source is None:
        label = f"seed {end['seed']}"
    elif source["kind"] == "reply" and not end["continued"]:
        label = f"Reply {source['k']} of {source['n']} · seed {source['seed']}, not continued"
    else:
        label = "From " + branch_source(source)
    if end.get("steering_scale"):
        label += f" · steered ×{end['steering_scale']}"
    return label


async def _branches(worker: Worker, params: dict[str, str | None]) -> str:
    """The Branches panel: every branch end, newest first, and the marked replies ("Marked
    only", a filter in the page). /branches waits its turn, so it isn't asked mid-reply."""
    state = await result_of(worker, "state")
    if changing(state):
        return templates.get_template("branches.html").render(waits=waits_words(state))
    found = await result_of(worker, "branches", "all")
    ends = [{**e, "label": end_label(e)} for e in found["ends"]]
    marked = [
        {
            **m,
            "where": f"on the branch from {branch_source(m['from'])}" if m["from"] else "",
            "note": m["notes"][-1]["text"] if m.get("notes") else None,
        }
        for m in found["marked"]
    ]
    return templates.get_template("branches.html").render(waits=False, ends=ends, marked=marked)


# --- Chats and export, from /chats, /state and /export


NOT_EXPORTED = "Export this chat first; the file is made when you export it."
# The page's sheet is for a Python notebook, and nothing on the page asks for an Inspect log.
PAGE_EXPORT = (
    "The page exports for a Python notebook only. Write an Inspect log with clarity export "
    "--format inspect."
)


def chat_date(chat_id: str, today: date) -> tuple[str, str | None]:
    """A chat's group, "today" or "earlier", and when it started as its row shows it: the
    time for today's ("14:25", so a day of same-titled chats can be told apart), the date for
    an earlier one ("30 Oct", with the year when it isn't this one). Read from the start of
    its ID, the local time the chat started; an ID that doesn't start with one is earlier,
    undated."""
    try:
        moment = datetime.strptime(chat_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return "earlier", None
    started = moment.date()
    if started == today:
        return "today", moment.strftime("%H:%M")
    words = f"{started.day} {started.strftime('%b')}"
    return "earlier", words if started.year == today.year else f"{words} {started.year}"


def differ_line(differ: dict[str, Any]) -> str:
    """ "2 things differ", from /resume's count."""
    n = differ["count"]
    return f"{n} thing differs" if n == 1 else f"{n} things differ"


async def _chats(worker: Worker, params: dict[str, str | None]) -> str:
    """The Chats drawer: every chat, newest first, under Today and Earlier, the current one
    marked. While a command changes the chat, picking one waits."""
    state = await result_of(worker, "state")
    chats = (await result_of(worker, "chats"))["chats"]
    today = datetime.now().date()
    groups: dict[str, list[dict[str, Any]]] = {"today": [], "earlier": []}
    for chat in chats:
        group, when = chat_date(chat["log_id"], today)
        groups[group].append({**chat, "date": when, "current": chat["log_id"] == state["log_id"]})
    return templates.get_template("chats.html").render(
        today=groups["today"],
        earlier=groups["earlier"],
        in_chat=state["conversation_id"] is not None,
        waits=waits_words(state),
    )


# --- Attach: the sheet from `/attach ID [range] check`, and the waiting chips


def attach_params(query: Any) -> dict[str, str | None]:
    """/view/attach's parameters: an upload ID, and a range (unit, first, last) or none."""
    upload = query.get("upload", "")
    if not UPLOAD_ID.fullmatch(upload):
        raise Refused(400, "That isn't an upload ID.")
    unit, first, last = (query.get(k) for k in ("unit", "first", "last"))
    if (unit, first, last) == (None, None, None):
        return {"upload": upload, "range": None, "first": None, "last": None}
    if unit not in ("pages", "lines") or not all(
        n is not None and re.fullmatch(r"[0-9]{1,9}", n) for n in (first, last)
    ):
        raise Refused(400, "A range is pages or lines, then two whole numbers.")
    return {"upload": upload, "range": f"{unit} {first}-{last}", "first": first, "last": last}


async def _attach(worker: Worker, params: dict[str, str | None]) -> str:
    """The attach sheet for an upload, from `/attach ID [range] check`: the choices and
    their numbers in the table's words, or the refusal. With no range, a file that doesn't
    fit opens on the part the sheet preselects; a range the file doesn't have shows
    its sentence in the part, with the rest drawn."""
    upload, chosen = params["upload"], params["range"]
    assert upload is not None  # attach_params checked it
    answer = await read_or_refusal(
        worker, "attach", " ".join(filter(None, (upload, chosen))) + " check"
    )
    part_error = None
    if "error" in answer and chosen:  # the range, not the file: draw the rest
        whole = await read_or_refusal(worker, "attach", f"{upload} check")
        if "result" in whole:
            part_error, answer = answer["error"], whole
    if "error" in answer:
        return templates.get_template("attach.html").render(error=answer["error"])
    check = answer["result"]["check"]
    pre = check["preselected"]
    if not chosen and not check["fits"] and pre:
        units = pre["unit"]
        # The cache makes this second read count only the range.
        found = await read_or_refusal(
            worker, "attach", f"{upload} {units} 1-{pre['range'][1]} check"
        )
        if "error" in found:  # a cancel or a refusal here is shown, not dropped
            return templates.get_template("attach.html").render(error=found["error"])
        check = found["result"]["check"]
    state = await result_of(worker, "state")
    typed = (params["first"], params["last"]) if part_error else None
    sheet = attach_sheet(check, upload, state["pending"], part_error, typed)
    if state["mode"] == "chat" and upload in worker.uploads:  # "Search it"
        sheet["search"] = search_choice(worker.uploads[upload][1], state)
        sheet.update(searched_sentence=SENTENCES["searches_next"],
                     replaced_sentence=SENTENCES["replaced"])  # fmt: skip
    return templates.get_template("attach.html").render(error=None, s=sheet)


def search_choice(filename: str, state: dict[str, Any]) -> dict[str, Any]:
    """The sheet's third choice, "Search it": what it does, where the copy
    goes, whatever the box names, a document of that name replaced,
    and the name box. A control token is said when a message finds its part."""
    budget = state["budget"]
    origin = SENTENCES[f"budget_{budget['origin']}"]
    how = SENTENCES["search_it_words"]
    if state["search_method"] == "meaning":  # the minimum and its origin, as Details says them
        minimum = state["min_similarity"]
        how = SENTENCES["search_it_meaning"].format(
            minimum=f"{minimum['value']:g}", origin=SENTENCES[f"origin_{minimum['origin']}"]
        )
    note = SENTENCES["search_it"].format(how=how, considered=CONSIDERED,
                                         budget=f"{budget['tokens']:,}", origin=origin)  # fmt: skip
    name, why = document_name(filename, None)
    # The warning that bge-m3 isn't fetched, said once Search it's /search answers with it.
    no_embedder = problem_words({"state": "no_embedder"}, terminal=False, where="chat",
                                at_send=False)  # fmt: skip
    return {"note": note, "ok": True, "name": name, "lines": [SENTENCES["keeps_copy"]],
            "why": why, "rule": NAME_RULE if why is not None and not name else None,
            "no_embedder": no_embedder}  # fmt: skip


KINDS = {"text": "Text", "html": "HTML", "pdf": "PDF"}


def size_words(n: int) -> str:
    """A file's size, as the sheet shows it."""
    if n < 1024:
        return counted(n, "byte")
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n / 1024 / 1024:.1f} MB"


PREVIEW_LINE = 2000  # characters of each line the preview shows


def preview(text: str) -> dict[str, Any]:
    """The extracted text the sheet shows: its first six lines, then, past eight, how many
    are left out and the last two. Each line is cut at PREVIEW_LINE
    characters, saying how many more it has, so the whole is at most eight cut lines."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    def shown(part: list[str]) -> list[dict[str, str | None]]:
        return [
            {"text": line[:PREVIEW_LINE], "cut": None}
            if len(line) <= PREVIEW_LINE
            else {
                "text": line[:PREVIEW_LINE],
                "cut": SENTENCES["more_characters"].format(count=f"{len(line) - PREVIEW_LINE:,}"),
            }
            for line in part
        ]

    if len(lines) <= 8:
        return {"start": shown(lines), "more": None, "end": []}
    more = SENTENCES["more_lines"].format(count=f"{len(lines) - 8:,}")
    return {"start": shown(lines[:6]), "more": more, "end": shown(lines[-2:])}


def attach_sheet(
    check: dict[str, Any],
    upload: str,
    pending: list[dict[str, Any]],
    part_error: str | None,
    typed: tuple[str | None, str | None] | None,
) -> dict[str, Any]:
    """Everything the sheet draws, in the table's words."""
    max_tokens = check["max_tokens"]  # what its numbers were counted with
    unit, units = check["unit"], f"{check['unit']}s"
    free = f"{check['free']:,}"
    facts = KINDS[check["kind"]] + " · " + counted(check["total"], unit)
    if check["empty_units"]:
        facts += ", " + SENTENCES["empty_units"].format(count=f"{check['empty_units']:,}")
    if check["encrypted"]:
        facts += ", " + SENTENCES["encrypted"]
    facts += " · " + size_words(check["bytes"])
    # A searching chat's numbers name the parts search adds.
    left = SENTENCES["left_search" if check["aside"] else "left"]
    if check["fits"]:
        whole_note = (
            SENTENCES["whole"].format(tokens=f"{check['tokens_whole']:,}")
            + " "
            + left.format(left=f"{check['left_whole']:,}")
        )
    else:
        whole_note = SENTENCES["doesnt_fit"].format(
            tokens=more_than(check["tokens_whole"], check["tokens_whole_at_least"]), free=free
        )
    start, pre, chosen = check["start_that_fits"], check["preselected"], check["chosen"]
    # With nothing counted, the boxes open on 1 to the preselected end, else 1 to 1;
    # choosing the part counts them.
    opening = pre["range"][1] if pre else 1
    part: dict[str, Any] = {"first": 1, "last": opening, "ok": False, "notes": []}
    part["counted"] = bool(typed or chosen)
    if typed:
        part.update(first=typed[0], last=typed[1], notes=[part_error])
    elif chosen:
        first, last = chosen["range"]
        part.update(first=first, last=last, ok=chosen["left"] is not None and chosen["left"] >= 0)
        if part["ok"]:
            part["count"] = f"{chosen['tokens']:,} tokens"
            part["notes"].append(
                left.format(left=f"{chosen['left']:,}")
                + " "
                + SENTENCES["reply_share"].format(max_tokens=f"{max_tokens:,}")
            )
        else:
            needed = more_than(chosen["tokens"], chosen["tokens_at_least"])
            part["notes"].append(SENTENCES["doesnt_fit"].format(tokens=needed, free=free))
    # The suggested range, what it buys, and the most that fits with what that leaves, so
    # the two don't read as a contradiction.
    suggested = bool(pre and chosen and chosen["range"] == pre["range"])
    if start:
        part["max"] = start["range"][1]
        if not check["fits"]:
            at_most = SENTENCES["at_most"].format(
                units=units, last=f"{start['range'][1]:,}", left=f"{start['left']:,}"
            )
            if suggested:
                assert pre is not None
                filled = SENTENCES["filled_in"].format(
                    units=units, last=f"{pre['range'][1]:,}", max_tokens=f"{max_tokens:,}"
                )
                if check["aside"]:
                    filled = SENTENCES["filled_in_search"].format(
                        units=units,
                        last=f"{pre['range'][1]:,}",
                        max_tokens=f"{max_tokens:,}",
                        budget=f"{check['aside']:,}",
                        origin=SENTENCES[f"budget_{check['aside_origin']}"],
                    )
                part["notes"] += [
                    f"{filled} {at_most}",
                    SENTENCES["longer_chat"].format(units=units),
                ]
            else:
                part["notes"].append(at_most)
    else:
        part["max"] = check["total"]
    if not check["fits"] and not pre:
        none = SENTENCES["none_fits"].format(unit=unit)
        no_start = SENTENCES["no_start"].format(unit=unit, max_tokens=f"{max_tokens:,}")
        part["notes"].append(none if start is None else no_start)
    part["args"] = f"{upload} {units} {part['first']}-{part['last']}"
    marker = chosen["marker"] if chosen else None
    choice = "part" if chosen or typed else "whole" if check["fits"] else None
    new = not check["fits"] and check["fits_new_chat"]
    names = ", ".join(a["name"] for a in pending)
    origin = SENTENCES[f"origin_{check['framing_origin']}"]
    own_marker = check["excerpt_marker_origin"]
    marker_origin = SENTENCES["origin_default" if own_marker == "default" else "origin_profile"]
    return {
        "name": check["name"],
        "upload": upload,
        "facts": facts,
        "free": SENTENCES["free"].format(free=free, max_tokens=f"{max_tokens:,}"),
        # A PDF's boxes take file pages, not printed ones.
        "pdf_pages": SENTENCES["pdf_pages"] if check["kind"] == "pdf" else None,
        "already": SENTENCES["already"] if check["already_in_chat"] else None,
        "choice": choice,
        "whole": {"fits": check["fits"], "note": whole_note},
        "part": part,
        "units": units.capitalize(),
        "unit_plural": units,
        "total": f"{check['total']:,}",
        "excerpt": SENTENCES["no_marker"]
        if own_marker == "none"
        else SENTENCES["excerpt"].format(units=units),
        "new": {
            "does": SENTENCES["new_chat_does"],
            "whole": SENTENCES["whole"].format(tokens=f"{check['tokens_new_chat']:,}"),
            "left": SENTENCES["left"].format(left=f"{check['left_new_chat']:,}"),
            "drops": SENTENCES["not_kept"].format(names=names) if names else None,
        }
        if new
        else None,
        "warnings": [
            *(
                [SENTENCES["control_tokens"].format(tokens=", ".join(check["control_tokens"]))]
                if check["control_tokens"]
                else []
            ),
            *([SENTENCES["closing_tag"]] if check["has_closing_tag"] else []),
        ],
        "framing_label": SENTENCES["framing_label"].format(origin=origin),
        "framing": check["framing"],
        "no_framing": SENTENCES["no_framing"].format(origin=origin),
        "marker_label": SENTENCES["marker_label"].format(origin=marker_origin),
        "marker": marker,
        "preview": preview(chosen["text"] if chosen else check["text"]),
        # Open for a PDF or a web page, the one check that the text came out right.
        "preview_open": check["kind"] in ("pdf", "html"),
        "choose": SENTENCES["choose"],
        "described_by": {"whole": "attach-whole-note", "part": "attach-part-note"}.get(
            choice or "", "attach-why"
        ),
    }


async def _pending(worker: Worker, params: dict[str, str | None]) -> str:
    """The attachments waiting for your next message, as chips."""
    state = await result_of(worker, "state")
    for a in state["pending"]:  # the cost when attached, as the thread's line says
        a["cost"] = SENTENCES["chip_tokens"].format(tokens=f"{a['tokens']:,}")
        a["shown"] = how_words(a)  # as your sent message's line says it
    return templates.get_template("pending.html").render(pending=state["pending"])


def pairs_params(query: Any) -> dict[str, str | None]:
    """/view/pairs' parameters: the pairs file to open, by a name the rule allows, or none;
    and the profile whose prompts to show, by name, or none."""
    name, profile = query.get("name"), query.get("profile")
    if name is not None and not maker.STEM.fullmatch(name):
        raise Refused(400, maker.NAME_RULE)
    picked = {"profile": profile, "drafter": query.get("drafter"), "target": query.get("target")}
    # The profile What the model reads uses, and one click's drafter and target.
    for value in picked.values():
        if value is not None and not (value and is_profile_name(value)):
            raise Refused(400, "That isn't a profile name.")
    return {"name": name, **picked}


async def _pairs(worker: Worker, params: dict[str, str | None]) -> str:
    """Steer a model: a view in the thread's
    place. The pairs editor lists local/pairs/ from `/pairs` and opens a file from `/pairs
    NAME`; a refusal of either shows above it, with the box empty. An open file's check shows
    under the box, and, once it passes, What the model reads: `/pairs NAME PROFILE`'s prompts
    for the chosen profile, from the saved file, or that profile's problem; then Make. During
    a make the view is the make alone, drawn from /state: /pairs would wait for it to end."""
    state = await result_of(worker, "state")
    running = state["running"]
    if running is not None and running["command"] == "vector":
        return templates.get_template("pairs.html").render(make=making(worker, state, running))
    top = await steer_top(worker, state, params)
    if top["running"]:
        return templates.get_template("pairs.html").render(s=top)
    listed = await read_or_refusal(worker, "pairs", "")
    files = listed["result"]["files"] if "result" in listed else []
    opened = await read_or_refusal(worker, "pairs", params["name"]) if params["name"] else listed
    error = listed.get("error") or opened.get("error")
    result = opened.get("result") or {}
    text = result.get("text")
    check = None
    if "name" in result:  # a file read: its problem, or its counts and description
        check = result["problem"] or maker.about(
            result["counts"], result["description"], result["author"]
        )
    reads = make = None
    if text is not None and result["problem"] is None:
        read = None
        if params["profile"]:
            read = await read_or_refusal(worker, "pairs", f"{result['name']} {params['profile']}")
            reads = pairs_reads(read)
        make = make_part(worker, state, result["name"], params["profile"], read)
    return templates.get_template("pairs.html").render(
        files=files,
        name=result.get("name") if text is not None else "",
        text=text or "",
        problem=page_words(error) if error else None,
        rule=maker.NAME_RULE,
        profiles=listed["result"]["profiles"] if "result" in listed else None,
        profile=params["profile"],
        check=check,
        reads=reads,
        make=make,
        s=top,
    )


STEER_STEPS = [
    ("draft", "Draft"),
    ("check", "Check"),
    ("save", "Save the pairs"),
    ("make", "Make the vector"),
    ("profile", "Write the profile"),
    ("open", "Open the chat"),
]


async def steer_top(
    worker: Worker, state: dict[str, Any], params: dict[str, str | None]
) -> dict[str, Any]:
    """One click's part of the view. While /steer runs: its
    steps, at /state's step (a step the chain skips shows as done). Otherwise: the choices,
    from /profiles, each chat profile that loads; what Steer writes, or what's missing, read on the
    worker's thread as the click's first checks read it; and this start's last click: why
    it ended, with its way on, or, once, its notice for the thread."""
    from clarity_chat import steer

    running = state["running"]
    if running is not None and running["command"] == "steer":
        first, _, description = running["args"].strip().partition("\n")
        name, *_, target = first.split() or ["", ""]
        # Before its first step, as the page drew it at the click: a two-word chain has no draft.
        # /state gives only the command, its args and its step, so the args say which: /steer
        # takes a drafter only as the middle of three words on the first line, as click() reads.
        drafts = len(first.split()) == 3
        at = [s for s, _ in STEER_STEPS].index(
            running.get("step") or ("draft" if drafts else "check")
        )
        return {  # no choices: they can't change while the chain runs
            "running": True,
            "name": name,
            "target": target,
            "description": description.strip(),
            "steps": STEER_STEPS,
            "at": at,
            "stopped": steer.STOPPED_DRAFTING,
        }
    rows = (await result_of(worker, "profiles"))["profiles"]
    # Only names /steer can take: whitespace would split its arguments, and the view answers
    # 400 to a name that isn't a profile name (a leading dot, say) once it's chosen.
    # By name, shipped then yours, not /profiles' grouping by model: the first is the default
    # when gemma-4-e4b isn't there.
    chats = sorted(
        (
            r
            for r in rows
            if r["mode"] == "chat"
            and not r["error"]
            and is_profile_name(r["name"])
            and len(r["name"].split()) == 1
        ),
        key=lambda r: (r["local"], r["name"]),
    )
    top: dict[str, Any] = {"running": False, "rule": maker.NAME_RULE, "description": ""}
    top |= {"steps": STEER_STEPS, "at": 0, "stopped": steer.STOPPED_DRAFTING}  # for the page
    asked: list[str | None] = [None, None, None]
    if worker.steered is not None:
        args, answer, step, ended_on = worker.steered
        first, _, description = args.strip().partition("\n")
        words = first.split()
        if "result" in answer:  # once
            result, worker.steered = answer["result"], None
            top["done"] = {
                "name": result["name"],
                "profile": result["profile"],
                "count": result["pairs"]["count"],
                "weights": result["weights_note"],
            }
        else:
            name = words[0] if words else ""
            pairs = worker.commands.session.root / "local" / "pairs" / f"{name}.toml"
            here = ended_on is not None and ended_on == state["conversation_id"]
            # Two words: Draft again, whose drafter is the profile of the chat it ran in. Seen
            # from another chat, that profile isn't known here, so the default is offered.
            drafter = words[1] if len(words) == 3 else state["profile"] if here else None
            asked = [drafter, words[-1] if words else None, None]
            top |= {
                "said": page_words(answer["error"]),
                "args": f"{name} {asked[1]}",
                "name": name,
                "again": step == "check" and here and not os.path.lexists(pairs),
                "remake": step == "make",
                "description": description.strip(),
            }

    def pick(names: list[str], wanted: str | None) -> str | None:
        for name in (wanted, "gemma-4-e4b"):
            if name in names:
                return name
        return names[0] if names else None

    top["drafters"] = [(r["name"], r["steered"]) for r in chats]
    targets = top["targets"] = [r["name"] for r in chats if not r["steered"]]
    drafter = top["drafter"] = pick([d for d, _ in top["drafters"]], params["drafter"] or asked[0])
    wanted = params["target"] or asked[1]
    target = top["target"] = pick(targets, wanted)
    if target is None or drafter is None:
        top["problem"] = "No chat-mode profile here loads, so there's nothing to steer."
        return top
    session = worker.commands.session

    def first_checks() -> tuple[str, Any, Any, dict[str, str]]:
        chosen = target
        # The official weights where they fit, so the vector is made on the weights it
        # steers. Read here, as the check reads the machine: Metal's limit imports torch.
        if wanted not in targets and steer.OFFICIAL_TARGET in targets:
            if steer.fits(session.root, session.load_profile(steer.OFFICIAL_TARGET)):
                chosen = steer.OFFICIAL_TARGET
        profile = session.load_profile(chosen)
        made_on = steer.maker_for(session.root, profile, session.defaults)
        taken = steer.taken_names(session.root, made_on.name, chosen)
        return chosen, made_on, steer.gathered(worker.commands, made_on, drafter, profile), taken

    try:
        target, made_on, found, top["taken"] = await worker.read(first_checks)
        top["target"] = target
        top["taken_said"] = steer.taken("{path}")
    except (ConfigError, BackendError) as e:
        top["problem"] = page_words(str(e))
        return top
    minutes = made_on.model == steer.SHIPPED_PAIR[0]  # measured only on Gemma's pair
    line = f"Makes local/pairs/{{name}}.toml, a vector on {made_on.name}, and the profile "
    line += f"{{name}}-{target}."
    if state["conversation_id"]:
        line += " It ends your open chat (it stays in Chats)"
        line += " and takes 2 to 10 minutes." if minutes else "."
        top["ended"] = ended_line(state["title"], "{drafter}")
    elif minutes:
        line += " It takes 2 to 10 minutes."
    return top | {"line": line, "missing": found.missing, "refused": found.refused}


MAKE_WAITS = "Waits until the vector is made."
ENDS_CHAT = "Clarity keeps one model loaded, so this ends your open chat. It stays in Chats."


def ended_line(title: str | None, model: str) -> str:
    title = visible_controls(title or "New chat")
    return f"Your chat “{title}” was ended to load {shown(model)}. It's in Chats."


def make_part(
    worker: Worker, state: dict[str, Any], name: str, profile: str | None, read: Any
) -> dict[str, Any]:
    """The Make part: what Make writes, or why it waits; and this
    start's last make of this file with this profile, its readout or why it ended."""
    args = f"make {name} {profile}" if profile else ""
    part: dict[str, Any] = {"args": args, "making": False, "line": None, "waits": None}
    result = (read or {}).get("result") or {}
    if profile is None:
        part["waits"] = "Waits until you choose a profile."
    elif "error" in read or result["problem"] is not None:
        part["waits"] = "Waits until the problem above is fixed."
    elif result["vector"]["exists"]:
        file = result["vector"]["file"]
        record = file.removesuffix(".gguf") + ".json"
        part["line"] = f"{shown(file)} exists. Its lines to add are in its record beside it, "
        part["line"] += f"{shown(record)}."
        part["waits"] = "Waits until that file is renamed or deleted."
    if profile is not None and "result" in read and result["problem"] is None:
        prompts, model = len(result["prompts"]), shown(result["model"])
        on = f"with {model} on {shown(result['device'])}"
        chat = state["conversation_id"]
        lines = {
            "reading": f"Reading {prompts} prompts ({prompts // 2} pairs) {on}…",
            "ended": ended_line(state["title"], result["model"]) if chat else None,
            "conversation_id": chat,
        }
        worker.make_lines[args] = lines
        part |= lines
        if part["waits"] is None:  # Make can run
            part["line"] = f"Makes {shown(result['vector']['file'])} and its record, reading "
            part["line"] += f"{prompts} prompts {on}." + (f" {ENDS_CHAT}" if chat else "")
    if worker.made is not None and args and worker.made[0] == args:
        answer = worker.made[1]
        if "error" in answer:  # stopped, refused or failed
            part["said"] = page_words(answer["error"])
        else:
            part["made"] = made_readout(answer["result"])
    return part


def made_readout(result: dict[str, Any]) -> dict[str, Any]:
    """The readout as `clarity vector make` prints it, its table as rows, and the
    lines to add, copied only when every line is printable."""
    made = maker.Made(**result)
    lines = maker.readout(made)
    snippet = made.snippet.split("\n")
    return {
        # The readout's head without the file's counts and description (lines 1 and 2),
        # which the check above shows: the Made line, and the unsteered line if any.
        "head": [lines[0], *lines[3 : lines.index("")]],
        "ended": ended_line(made.ended["title"], made.model) if made.ended else None,
        "rows": [
            [
                str(x["block"]),
                f"{x['activation_size']:.2f}",
                f"{x['gap']:.2f}",
                f"{x['agreement']:+.2f}",
            ]
            for x in made.readout
        ],
        "legend": maker.LEGEND,
        "facts": "These are facts about the pairs, not a score.",
        "to_try": lines[-3],
        "snippet": "\n".join(map(shown, snippet)),
        "to_copy": made.snippet if all(line.isprintable() for line in snippet) else None,
    }


def making(worker: Worker, state: dict[str, Any], running: dict[str, Any]) -> dict[str, Any]:
    """The make that runs, as the part said it before Make was pressed, its count
    from the next step. Its chat's line shows once that chat has ended."""
    lines = worker.make_lines.get(running["args"]) or {}
    ended = lines.get("ended")
    return {
        "args": running["args"],
        "making": True,
        "reading": lines.get("reading") or f"Making a vector: /vector {running['args']}…",
        "ended": ended,
        "ended_shown": bool(ended) and state["conversation_id"] != lines.get("conversation_id"),
    }


def pairs_reads(answer: dict[str, Any]) -> dict[str, Any]:
    """What the model reads: the profile's problem, or one row per pair with its
    two prompts, each shown as the readout prints it (`maker.escaped`)."""
    result = answer.get("result") or {}
    if "error" in answer or result["problem"] is not None:
        return {"problem": page_words(answer["error"]) if "error" in answer else result["problem"]}
    prompts = result["prompts"]
    rows = []
    for positive, negative in zip(prompts[::2], prompts[1::2], strict=True):
        crossed = result["form"] == "crossed"  # a list's entries only repeat its pair number
        rows.append(
            {
                "pair": positive["pair"],
                "where": " · ".join(positive["entries"]) if crossed else None,
                "sides": [
                    {"side": p["side"], "tokens": len(p["ids"]), "text": maker.escaped(p["text"])}
                    for p in (positive, negative)
                ],
            }
        )
    return {"problem": None, "rows": rows}


def export_sheet(answer: dict[str, Any]) -> dict[str, Any]:
    """The export sheet: the file and what it holds, from /export's result, or the
    refusal's sentence."""
    if "error" in answer:
        return {"error": answer["error"]}
    result = answer["result"]
    n = result["failed_calls_left_out"] + result["calls_without_a_turn_left_out"]
    return {
        "error": None,
        "path": result["path"],
        "replaced": result["replaced"],
        "holds": holds(result),
        "left_out": f"{n} call that produced no reply"
        if n == 1
        else f"{n} calls that produced no reply"
        if n
        else None,
        # From the log, which another program can write: control or invisible characters
        # show as escapes, with no Copy (the copy wouldn't name the file).
        "steered": [
            {**v, "file": shown(v["file"]), "can_copy": v["file"].isprintable()}
            for v in result["steered"]
        ],
        "apply_vector": APPLY_VECTOR if result["steered_on_transformers"] else None,
        "gaps": gaps(result),
        # The terminal's sentences, said here too.
        "machine_facts": MACHINE_FACTS,
        "send_vector": SEND_VECTOR,
    }


def shown(text: str) -> str:
    """`text`, or, if it holds control or invisible characters, `text` with those written
    as Python writes them (\\x1b, \\u202e)."""
    return text if text.isprintable() else repr(text)[1:-1]


async def _export(worker: Worker, params: dict[str, str | None]) -> str:
    """The sheet after Export: this start's last /export for the chat that's open."""
    answer = worker.export_now()
    if not answer:
        raise Refused(409, NOT_EXPORTED)
    return templates.get_template("export.html").render(**export_sheet(answer))


def event_line(event: dict[str, Any]) -> bytes:
    """One line of the event stream. A value JSON can't carry (NaN or infinity) would break
    the page's parser and drop the stream, so it's sent as an error event instead."""
    try:
        return json.dumps(event, allow_nan=False).encode() + b"\n"
    except ValueError:
        why = "An event held a number JSON can't carry (NaN or infinity); it isn't shown."
        return json.dumps({"event": "error", "type": "NotJSON", "message": why}).encode() + b"\n"


def json_response(content: dict[str, Any]) -> Response:
    """JSON as the page can read it. A value JSON can't carry (NaN or infinity, from a log
    another program wrote) is refused with a sentence, never sent as invalid JSON."""
    try:
        body = json.dumps(content, allow_nan=False)
    except ValueError:
        return PlainTextResponse(
            "The result holds a number JSON can't carry (NaN or infinity), from a log "
            "Clarity didn't write.",
            500,
        )
    return Response(body, media_type="application/json")


def page_why(doc: dict[str, Any]) -> str:
    """An unreadable document's reason, then the page's way out when it's adding the file
    again."""
    way = f" {way_out(doc['name'], 'page')}" if doc.get("add_again") else ""
    return f"{doc.get('why')}{way}"


def found_view(found: dict[str, Any]) -> dict[str, Any]:
    """What a search found, from /history's summary of it (session.found_summary), as "From
    documents" shows it: the count, each part with its rank and why (its tokens are in
    Details), the notes on what was left out, the words."""
    if found.get("method") == "meaning":
        return meaning_view(found)
    counts = found["left_out"]
    already, budget = counts.get("already in the chat", 0), counts.get("budget", 0)
    words = SENTENCES["found_words"].format(words=", ".join(found["words"]))
    if found["ignored"]:
        words += " " + SENTENCES["found_ignored"].format(words=", ".join(found["ignored"]))
    view: dict[str, Any] = {"rows": [], "notes": [], "words": words, "empty": None}
    if not found["words"]:
        key = "found_all_common" if found["ignored"] else "found_no_words"
        return {**view, "summary": SENTENCES["found_nothing_words"], "empty": SENTENCES[key],
                "words": None}  # fmt: skip
    if not found["matched"]:
        documents = joined(found["documents"], "or")
        empty = SENTENCES["found_no_match"].format(documents=documents)
        return {**view, "summary": SENTENCES["found_nothing_matched"], "empty": empty}
    for p in found["parts"]:
        view["rows"].append({"rank": p["rank"], "label": part_label(p), "why": match_words(p)})
    if budget:
        key = "found_left_budget" if found["parts"] else "found_left_budget_none"
        view["notes"].append(SENTENCES[key].format(n=f"{budget:,}", budget=f"{found['budget']:,}"))
    if unconsidered := counts.get("not considered", 0):
        view["notes"].append(SENTENCES["found_unconsidered"].format(
            n=f"{unconsidered:,}", considered=found["considered"]))  # fmt: skip
    if found["parts"]:
        summary = SENTENCES["found_parts"].format(
            parts=counted(len(found["parts"]), "part"), tokens=f"{found['tokens']:,}"
        )
        if already:
            summary += " · " + SENTENCES["found_already_more"].format(n=f"{already:,}")
    elif already and not budget:
        summary = SENTENCES["found_nothing_new"].format(n=f"{already:,}")
    else:
        summary = SENTENCES["found_nothing_fit"].format(n=f"{budget:,}")
    return {**view, "summary": summary}


def meaning_view(found: dict[str, Any]) -> dict[str, Any]:
    """A meaning search's "From documents": each part with its similarity; when
    none reached the minimum, what the minimum did. /history's summary of it has no left-out
    counts, so Details says why parts were left out."""
    view: dict[str, Any] = {"rows": [], "notes": [], "words": None, "empty": None}
    if not found["matched"]:
        return {
            **view,
            "summary": SENTENCES["found_nothing_matched"],
            "empty": below_minimum(found),
        }
    view["rows"] = [
        {"rank": p["rank"], "label": part_label(p), "why": similar(p, found["min_similarity"])}
        for p in found["parts"]
    ]
    if not found["parts"]:
        return {**view, "summary": SENTENCES["found_nothing_added"]}
    parts = counted(len(found["parts"]), "part")
    return {
        **view,
        "summary": SENTENCES["found_parts"].format(parts=parts, tokens=f"{found['tokens']:,}"),
    }


def similar(part: dict[str, Any], minimum: float) -> str:
    """Why a part was found by meaning: its similarity, as the terminal says it."""
    return SENTENCES["found_similar"].format(score=shown_score(part["score"], minimum))


def below_minimum(found: dict[str, Any]) -> str:
    """What the minimum did when no part reached it."""
    names = found["documents"]
    documents = joined([d if isinstance(d, str) else d["name"] for d in names], "or")
    return SENTENCES["found_below_minimum"].format(
        documents=documents, minimum=f"{found['min_similarity']:g}"
    )


def found_line(found: dict[str, Any]) -> dict[str, Any]:
    """ "From documents" above a reply: found_view, and what Regenerate does with it."""
    footer = SENTENCES["found_footer" if found["parts"] else "searched_footer"]
    return {**found_view(found), "footer": footer}


def match_words(part: dict[str, Any]) -> str:
    """Why a part matched: the words found in its title, then in its text."""
    why = []
    if part["title_words"]:
        why.append(SENTENCES["found_in_title"].format(words=", ".join(part["title_words"])))
    if part["words"]:
        why.append(SENTENCES["found_in_text"].format(words=", ".join(part["words"])))
    return "; ".join(why)


def part_label(part: dict[str, Any]) -> str:
    """A part as the lists name it: its document and title (and page), else its page
    and number; a part named only by its ID (one left out) by its document and number."""
    document, _, ordinal = part["id"].rpartition(":")
    page = part.get("page")
    if part.get("title"):
        return f'{document} · "{part["title"]}"' + (f", page {page}" if page else "")
    where = f"page {page} · " if page else ""
    return f"{document} · {where}part {ordinal}"


def documents_section(
    call: dict[str, Any], found: dict[str, Any] | None, placement: str | None
) -> dict[str, Any] | None:
    """Details' Documents section: what search found for this call's message,
    as its turn logged it (/prompt's `found`), and where its framing line and parts sit in
    the prompt (the spans' `added`)."""
    if found is None:
        return None
    spans = call.get("message_spans")
    spans = spans if isinstance(spans, list) else []
    entry = next((s for s in spans if s.get("turn_id") == call.get("parent_id")), {})
    added = entry.get("added", [])
    at = {a["index"]: a["tokens"] for a in added if a["what"] == "part"}
    framing = next((a["tokens"] for a in added if a["what"] == "framing"), None)
    if any(a["what"] == "attachment" for a in added):
        framing = None  # an attachment brought it: Details' Attachments lists it
    meaning = found.get("method") == "meaning"  # no words, a minimum instead
    parts, budget = found["parts"], found["budget"]
    words = [] if meaning else found["words"]

    def span(first: int, end: int) -> dict[str, str]:
        return {"first": f"{first:,}", "last": f"{end - 1:,}", "n": f"{end - first:,}"}

    if parts:
        head = f"{counted(len(parts), 'part')} · {found['tokens']:,} of {budget:,} tokens"
    elif not words and not meaning:
        head = SENTENCES["found_nothing_words"]
    else:
        head = SENTENCES["found_nothing_added" if found["matched"] else "found_nothing_matched"]
    rows = [("Searched for", f"“{found['searched_for']}”")]
    if words:
        rows.append(("Words searched", ", ".join(words)))
    if not meaning and found["ignored"]:
        rows.append(("Ignored", ", ".join(found["ignored"])))
    if at:
        ranges = [*([framing] if framing else []), *at.values()]
        where = span(min(a for a, _ in ranges), max(b for _, b in ranges))
        where["placement"] = placement or "start"  # as the turn logged it
        rows.append(("Where", SENTENCES["details_where"].format(**where)))
        if framing is not None:
            rows.append(("Framing line", SENTENCES["details_framing"].format(**span(*framing))))
    if words:
        engine = found["engine"]
        search = SENTENCES["details_search"].format(
            rule=engine["word_rule"], common=engine["common_words"], sqlite=engine["sqlite"]
        )
        rows.append(("Search", search))
    elif meaning:  # one line for the method, model and minimum
        search = SENTENCES["details_search_meaning"].format(
            model=found["engine"]["model"],
            minimum=f"{found['min_similarity']:g}",
            origin=SENTENCES[f"origin_{found['min_similarity_origin']}"],
        )
        rows.append(("Search", search))
    if (words or meaning) and found["matched"]:
        considered = SENTENCES["details_considered"].format(
            parts=counted(found["matched"], "part"), considered=found["considered"]
        )
        rows.append(("Considered", considered))
        origin = SENTENCES[f"origin_{found['budget_origin']}"]
        reasons = {
            "budget": SENTENCES["details_budget"].format(budget=f"{budget:,}", origin=origin),
            "already in the chat": "already in the chat",
            "not considered": "not considered",
        }
        groups = []
        for why, reason in reasons.items():
            ids = [
                (o["rank"], o["id"].rpartition(":")) for o in found["left_out"] if o["why"] == why
            ]
            if ids:
                named = " · ".join(f"rank {r}, {doc} part {n}" for r, (doc, _, n) in ids)
                groups.append(f"{named}: {reason}")
        if groups:
            rows.append(("Left out", "; ".join(groups)))
    table = []
    for i, p in enumerate(parts):
        tokens = "{first} to {last} · {n} tokens".format(**span(*at[i])) if i in at else ""
        table.append(
            {
                "rank": p["rank"],
                "label": part_label(p),
                "why": similar(p, found["min_similarity"]) if meaning else match_words(p),
                "tokens": tokens,
            }
        )
    builds = " · ".join(f"{d['name']} {d['build_id'][:8]}…" for d in found["documents"])
    caption = SENTENCES["details_caption"].format(builds=builds) if words else None
    if meaning and not found["matched"]:  # what the minimum did; no caption
        caption = below_minimum(found)
    return {"head": head, "rows": rows, "table": table, "caption": caption}


# Meaning search's refusals: the chat's, or (too_long) a part's.
MEANING_STATES = ("no_embedder", "embedder", "too_long")


def send_refusal_lines(
    refused: tuple[str, list[dict[str, Any]]] | None, message: str, searching: list[dict[str, Any]]
) -> list[dict[str, Any]] | None:
    """A refused Send's box: a line for each problem the chat still has, with its
    buttons, from the Worker's last refusal when it is this failed message's; a line goes
    once its document is ready, no longer searched, or clear of control tokens. Without
    that refusal (another start), the call's sentence as one line."""
    if refused is None or refused[0] != message:
        return [{"text": message.removeprefix(NOTHING_SENT).strip()}]
    states = {d["name"]: d for d in searching}
    lines = []
    for p in refused[1]:
        doc = states.get(p.get("document", ""))
        if p["state"] == "no_fts5" or (p["state"] in MEANING_STATES and "document" not in p):
            still = bool(searching)  # the chat's, not a document's: while it searches
        elif p["state"] in ("control_tokens", "too_long"):  # a part's: while it's searched
            still = doc is not None
        else:
            still = doc is not None and doc["state"] != "ready"
        if still:
            lines.append(refusal_line(p, at_send=True))
    return lines


def refusal_line(problem: dict[str, Any], at_send: bool) -> dict[str, Any]:
    """One problem's line and its button: Stop searching it, for any document."""
    return {
        "text": problem_words(problem, terminal=False, where="chat", at_send=at_send),
        "stop": problem.get("document"),
    }


VIEW_RENDERERS = {
    "thread": _thread,
    "picker": _picker,
    "about": _about,
    "replies": _replies,
    "compare": _compare,
    "settings": _settings,
    "details": _details,
    "branches": _branches,
    "chats": _chats,
    "export": _export,
    "attach": _attach,
    "pending": _pending,
    "pairs": _pairs,
}
