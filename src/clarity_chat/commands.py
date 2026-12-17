"""Every chat command in one table, for the terminal, `clarity chat --json` and the web UI.

`Commands(session).run(name, args, emit)` runs one command and returns a JSON-able result.
`emit` receives the command's events while it runs (the reference's Scripting with --json
lists them). Errors are raised (ConfigError, ContextError, BackendError); each front end
shows them its own way.

Commands run one at a time, except those the table marks `during_call` or `during_reply`,
which run at once: always, or while a reply is written or replayed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import os
import re
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clarity_chat import documents, thinking
from clarity_chat.backends import START_AGAIN, BackendError
from clarity_chat.documents import (
    DocumentRefused,
    SearchRefused,
    counted,
    more_than,
    problem_words,  # noqa: F401 (for cli: it can't import the documents package)
    shown_score,  # noqa: F401 (the same)
    summaries,
)
from clarity_chat.keep import USAGE as KEEP_USAGE
from clarity_chat.keep import keep, kept
from clarity_chat.logs import LOG_NAME, list_chats, unreadable
from clarity_chat.profiles import (
    CALL_ID,
    CHAT_KEYS,
    SETTING_NAMES,
    SETTING_RANGES,
    ConfigError,
    Profile,
    Setting,
    check_setting,
    joined,
    label_sets,
    labels_file_present,
    parse_setting,
    profile_path,
    shown,
    written,
)
from clarity_chat.session import (
    READ_AS_ONE_TOKEN,
    CallOutcome,
    CancelledBeforeReply,
    ContextError,
    Conversation,
    DoesntFit,
    Session,
    label_warning,
    log_setting,
    searching_needs_chat,
)

Emit = Callable[[dict[str, Any]], None]
MESSAGE_COMMANDS = {"say", "edit", "continue"}  # their args are text, sent exactly
EXACT_ARGS = MESSAGE_COMMANDS | {"pairs"}  # /pairs save's text is saved exactly
# Commands that write or replay a reply.
REPLY_COMMANDS = {"say", "regen", "edit", "continue", "replay", "sweep"}
# Commands that only read the conversation's records: one waiting its turn doesn't change
# the chat, and one that meets a record another program wrote without a field it needs is
# refused, as resume and export refuse such a log, not an unexpected error.
READS = {"history", "branches", "compare", "prompt", "probs", "settings"}


@dataclass(frozen=True)
class Command:
    usage: str  # "/mark LABEL"
    help: str
    run: Callable[[Commands, str, Emit], dict[str, Any]]
    during_call: bool = False  # runs at once, even while another command runs
    during_reply: bool = False  # runs at once while a reply is written or replayed
    needs_conversation: bool = True
    cancellable: bool = False  # /cancel can stop it (it sends a request to the model)


class Commands:
    def __init__(
        self, session: Session, uploads: dict[str, tuple[bytes, str]] | None = None
    ) -> None:
        self.session = session
        # The page's uploads, by ID: set only for the page, whose /attach takes upload IDs
        # and never a path. The terminal and --json read paths.
        self.uploads = uploads
        self.reading: str | None = None  # the file /attach is reading, for /state
        self.cancelled_upload: str | None = None  # the page's Cancel, by its upload ID
        self.preread: dict[str, documents.Document] = {}  # --attach files, read before a start
        self.busy = threading.Lock()  # held while a command runs: one at a time
        self.cancel_event: threading.Event | None = None  # the running command's cancel event
        self.running: str | None = None  # the running command's name
        # The page's queued commands that a cancel can stop, in order, each with the cancel
        # it will run with: the page shows Stop from the press, so a Stop pressed while one
        # waits its turn is kept for it (`wait_turn`). Read and changed under `progress`.
        self.waiting: list[tuple[str, threading.Event]] = []
        # What /state reads while a command runs on another thread, kept consistent by
        # `progress`: the command, its args, which reply of /regen N, and the reply so far.
        # Reentrant: the terminal's Ctrl-C handler runs /cancel on the thread that may
        # hold it while it records a streamed piece, and a plain lock would wait for itself.
        self.progress = threading.RLock()
        self.streamed: list[str] = []
        self.streamed_end = 0  # characters (code points) streamed into the current reply
        self.streamed_parts: dict[str, str] | None = None  # the same by part, once one has one
        self.running_args = ""
        self.reply_k_of_n: dict[str, int | None] = {"k": None, "n": None}
        self.sweep_place: dict[str, Any] | None = None  # /sweep's value and its place
        self.starting = False  # a model start is under way (from the status events)
        self.step: str | None = None  # /steer's step: draft, check, save, make, profile, open
        self.written: str | None = None  # the reply whose turn record is logged
        # Paths only from the command line (--profile, --resume), which you type. The browser
        # sends commands too, so they take names and IDs.
        self.paths = False
        # Random, made for this start: a page that reads another value from its port isn't
        # talking to this Clarity (another program took the port after it stopped).
        self.start = secrets.token_urlsafe(16)

    def _call(self, name: str, args: str, emit: Emit) -> dict[str, Any]:
        if name not in READS and name != "state":  # /state reads the history too
            return COMMANDS[name].run(self, args, emit)
        try:
            return COMMANDS[name].run(self, args, emit)
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            # A log Clarity didn't write, or a bug. ValueError: a field that won't unpack.
            raise ConfigError(f"/{name}: {unreadable(e)}") from e

    def run(
        self,
        name: str,
        args: str,
        emit: Emit,
        *,
        paths: bool = False,
        at_once: bool | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run one command. `at_once`: a caller that already decided whether it runs at once
        (`at_once_now`) passes its decision, so it isn't decided twice: a reply ending in
        between mustn't send it for the lock the queue's next command needs. `cancel`: the
        one `wait_turn` made for it as it was queued, set if a Stop came while it waited."""
        command = COMMANDS.get(name)
        if command is None:
            raise ConfigError(f"Unknown command /{name}. /help lists them.")
        if name not in EXACT_ARGS:  # a message goes exactly; names and labels don't
            args = args.strip()
        if command.needs_conversation and self.session.conversation is None:
            raise ConfigError("No conversation is running. Start one with a profile first.")
        if at_once if at_once is not None else self.at_once_now(name):
            return self._call(name, args, emit)
        if not self.busy.acquire(blocking=False):
            raise ConfigError(
                "Another command is still running. Wait for it to finish, or cancel it if it "
                "can be cancelled."
            )
        # Made before the command starts, so a cancel that arrives early isn't lost.
        self.cancel_event = cancel if cancel is not None else threading.Event()
        with self.progress:  # running, and no longer waiting, in one step for /cancel
            self.waiting = [w for w in self.waiting if w[1] is not cancel]
            self.running, self.running_args = name, args
            self.reply_k_of_n = {"k": None, "n": None}
            self.sweep_place = None
            self.streamed, self.streamed_end, self.written = [], 0, None
            self.streamed_parts = None
        self.paths = paths

        def tracked(event: dict[str, Any]) -> None:
            if event["event"] == "text":
                with self.progress:  # each piece's place, so a page joins /state and events
                    at = self.streamed_end
                    self.streamed.append(event["text"])
                    self.streamed_end = at + len(event["text"])
                    if "part" in event:
                        parts = self.streamed_parts or {"reasoning": "", "answer": ""}
                        parts[event["part"]] += event["text"]
                        self.streamed_parts = parts
                event = {**event, "at": at, "end": self.streamed_end}
            elif event["event"] == "reply_start":
                with self.progress:
                    self.streamed, self.streamed_end, self.written = [], 0, None
                    self.streamed_parts = None
                    self.reply_k_of_n = {"k": event["k"], "n": event["n"]}
            elif event["event"] == "sweep_value":
                with self.progress:
                    place = ("name", "value", "k", "n", "from_reply")
                    self.sweep_place = {k: event[k] for k in place}
            elif event["event"] == "status":
                with self.progress:
                    self.starting = event["status"] == "starting"
            elif (event.get("record") or {}).get("type") == "turn" and (
                event["record"].get("role") == "assistant"
            ):  # logged, but the head moves after: /state drops the text once it has
                with self.progress:
                    self.written = event["record"]["turn_id"]
            emit(event)

        self.session.on_record = lambda record: tracked({"event": "record", "record": record})
        self.session.on_building = lambda name, done, total: tracked(
            {"event": "building", "name": name, "done": done, "total": total}
        )
        self.session.on_notice = lambda text: tracked({"event": "notice", "text": text})
        try:
            return self._call(name, args, tracked)
        except (BackendError, ConfigError) as e:
            # A call that found the server gone, or a start that failed and left the open
            # chat's model stopped (a ConfigError too: llama.cpp moved, say).
            stopped = getattr(e, "server_stopped", False)
            if stopped or (self.session.conversation is not None and self.session.backend.stopped):
                tracked({"event": "status", "status": "stopped"})
            raise
        finally:
            self.session.on_record = None
            self.session.on_building = None
            self.session.on_notice = None
            self.cancel_event = None
            with self.progress:  # done, or failed: /state reads what runs now
                self.streamed, self.streamed_end, self.running = [], 0, None
                self.written, self.streamed_parts = None, None
                self.starting = False
                self.step = None
                self.sweep_place = None
            self.paths = False
            self.busy.release()

    def wait_turn(self, name: str) -> threading.Event | None:
        """`name` is queued to run when its turn comes: the cancel it will run with, listed
        in `waiting` until it starts, or None if a cancel can't stop it."""
        command = COMMANDS.get(name)
        if command is None or not command.cancellable:
            return None
        cancel = threading.Event()
        with self.progress:
            self.waiting.append((name, cancel))
        return cancel

    def unqueue(self, cancel: threading.Event | None) -> None:
        """The queued command with `cancel` has ended, or was refused before it ran."""
        with self.progress:
            self.waiting = [w for w in self.waiting if w[1] is not cancel]

    def at_once_now(self, name: str) -> bool:
        """Whether `name` runs at once, beside whatever runs, rather than waiting its turn."""
        command = COMMANDS.get(name)
        return command is not None and (
            command.during_call or (command.during_reply and self.reply_running())
        )

    def reply_running(self) -> bool:
        """A reply is being written or replayed, or a file read, not a model started: /set
        can't run meanwhile, so the settings hold, and Settings can open with its controls
        waiting. A file's read changes no setting or call, so a page drawn during it (a
        reload mid-read) needn't wait for it."""
        with self.progress:
            return self.running in {*REPLY_COMMANDS, "attach"} and not self.starting

    def call(self, emit: Emit, start: Callable[..., CallOutcome]) -> dict[str, Any]:
        def on_text(text: str, part: str | None) -> None:
            emit({"event": "text", "text": text, **({"part": part} if part else {})})

        outcome = start(on_text=on_text, cancel=self.cancel_event)
        reasoning = outcome.turn.reasoning if outcome.turn else None
        return {
            "call": outcome.record,
            "warnings": outcome.warnings,
            **({"reasoning": reasoning} if reasoning is not None else {}),
        }


def target(c: Commands, args: str) -> tuple[dict[str, Any] | None, str]:
    """The call a command's first word names, and the rest of its arguments. Only a whole
    call ID names a call, and it must be one of this conversation's, failed calls included;
    any other first word is the command's own text. None: the current reply."""
    # Any whitespace ends the ID: a newline (Alt+Enter) or a tab, not only a space.
    first, rest = re.fullmatch(r"(\S*)\s*(.*)", args, re.S).groups()  # ty: ignore
    if not CALL_ID.fullmatch(first):
        return None, args
    conversation = c.session.conversation
    assert conversation is not None
    call = conversation.calls.get(first)
    if call is None:
        raise ConfigError(f"{first} isn't a call in this conversation.")
    return call, rest.strip()


def needs(args: str, usage: str) -> str:
    if not args:
        raise ConfigError(f"Usage: {usage}")
    return args


def _say(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    pending = c.session.conversation.pending if c.session.conversation else []
    if not args.strip() and pending:
        names = [a["name"] for a in pending]
        raise ConfigError(SENTENCES["empty_with_attachments"].format(names=joined(names)))
    # one sentence for every front end, spaces and line breaks too; a continuation-mode
    # chat sends what you type as it is, nothing included
    if not c.session.continuing() and not args.strip():
        raise ConfigError(SENTENCES["empty_message"])
    return c.call(emit, lambda **kw: c.session.say(args, **kw))


def _regen(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """N replies to the current message, one after another, each a new branch; or, with
    `same`, one for each seed used for it that has no reply under the current settings.
    A cancel stops the reply being written and the rest, whenever it comes. A failure after
    the first reply stops the rest and is returned as `stopped`, with the replies already
    made; the head stays at the last."""
    if args == "same":
        conversation = c.session.conversation
        assert conversation is not None
        message = conversation.current_reply("regenerate").parent_id
        assert message is not None
        seeds = c.session.seeds_to_make(message)
        if not seeds:
            raise ConfigError(
                "Every seed used for this message already has a reply under the current "
                "settings. Change a setting first, or ask for another reply."
            )
        return {**regen_replies(c, emit, list(seeds)), "seeds": seeds}
    # ASCII digits only: str.isdigit() also accepts "²", which int() refuses.
    n = int(args) if NUMBER.fullmatch(args) else 0 if args else 1
    if n < 1:
        raise ConfigError(
            "Usage: /regen [N], where N is a whole number of replies, 1 or more; or /regen same."
        )
    return regen_replies(c, emit, [None] * n)


def _continue(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """The current reply with its answer replaced by your text, which the model goes on
    from: one reply, as a new branch, in /regen's result."""
    text = needs(args, "/continue TEXT")
    if not c.session.continuing():
        c.session.continue_prefill(text)  # refused before the reply starts
    emit({"event": "reply_start", "k": 1, "n": 1, "seed": c.session.regen_seed("continue")})
    if c.session.continuing():  # your part before the model's, then your text: an edit
        return {"replies": [c.call(emit, lambda **kw: c.session.continue_document(text, **kw))]}
    return {"replies": [c.call(emit, lambda **kw: c.session.continue_reply(text, **kw))]}


def regen_replies(c: Commands, emit: Emit, seeds: Sequence[int | None]) -> dict[str, Any]:
    """One reply per entry of `seeds`, each with that seed or, for None, the next one."""
    n = len(seeds)
    replies: list[dict[str, Any]] = []
    for k, given in enumerate(seeds, 1):
        if replies and c.cancel_event is not None and c.cancel_event.is_set():
            break
        try:
            seed = c.session.regen_seed() if given is None else given
            emit({"event": "reply_start", "k": k, "n": n, "seed": seed})
            replies.append(c.call(emit, lambda seed=seed, **kw: c.session.regen(seed=seed, **kw)))
        except CancelledBeforeReply:
            if not replies:
                raise
            break
        except (BackendError, ConfigError) as e:
            if not replies:
                raise
            server_stopped = isinstance(e, BackendError) and e.server_stopped
            if server_stopped:
                emit({"event": "status", "status": "stopped"})
            stopped = {"stopped": f"Reply {k} of {n}: {e}", "server_stopped": server_stopped}
            return {"replies": replies, **stopped}
        if replies[-1]["call"]["stop_type"] == "cancelled":
            break
    return {"replies": replies}


SWEEP_USAGE = "Usage: /sweep NAME [VALUE …]"


# A value as TOML reads it: a multi-line string (its closing quotes may follow one or two
# quotes of its own), a basic string with its escapes, a literal string, or a word.
TOML_VALUE = re.compile(
    r'"""[\s\S]*?"{3,5}(?!")|\'\'\'[\s\S]*?\'{3,5}(?!\')|"(?:[^"\\\n]|\\.)*"|\'[^\'\n]*\''
    r"|(?P<word>\S+)"
)


def quoted_values(typed: str) -> list[str]:
    """A text setting's values, split at spaces outside TOML strings. Each keeps its quotes,
    so /set's reading takes it: a quoted value is one TOML string, as in `"Sure.\\n"`. A
    quote left open, or text right after a closing quote, is refused: /set refuses both."""
    found = list(TOML_VALUE.finditer(typed))
    if any(m["word"] and m["word"][:1] in ("'", '"') for m in found):
        raise ConfigError(
            '/sweep: a quote in the values isn\'t closed. Close it, as in /sweep prefill "Well," '
            '"So,".'
        )
    for before, after in itertools.pairwise(found):
        if before.end() == after.start():
            raise ConfigError(
                f"/sweep: {typed[before.start() : after.end()]} has text right after its "
                'closing quote. Put a space between values, as in /sweep prefill "Well," "So,".'
            )
    return [m.group() for m in found]


def _sweep(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """Your last message answered again at each value of one setting: for each, /set
    then what /regen same makes, the same seeds at every value. Every value is checked
    before anything is made. It ends, after a cancel or a failure too, with the setting as
    it was, its origin too, and the head on the reply it started from. If a failed start
    leaves the session with no chat, it ends with that error once the chat's log has the
    head and the setting back."""
    typed = needs(args, SWEEP_USAGE.removeprefix("Usage: "))
    name, *texts = typed.split()
    if texts and SETTING_RANGES.get(name, ("",))[0] == "text":  # prefill: values hold spaces
        texts = quoted_values(typed.split(None, 1)[1])
    session, conversation = c.session, c.session.conversation
    assert conversation is not None
    if name == "seed":
        raise ConfigError("/sweep doesn't take seed: /regen N makes replies at new seeds.")
    if name == "ctx_size":  # it can change where a reply stops, but no reply is matched by it
        raise ConfigError(
            "/sweep doesn't take ctx_size: /regen same doesn't compare it, so no reply "
            "would be made."
        )
    if name in (*CHAT_KEYS, "label_set"):
        raise ConfigError(
            f"/sweep doesn't take {name}: a regenerated reply sends your message as it "
            f"stands, so {name} wouldn't change it."
        )
    if name not in SETTING_NAMES:
        known = [n for n in SETTING_NAMES if n != "seed"]
        raise ConfigError(f"/sweep: unknown setting {name!r}. Known: {joined(known)}.")
    start = conversation.current_reply("regenerate")
    message = start.parent_id or ""
    replies = conversation.replies_to(message)
    if not any(t.seed is not None and t.call_id in conversation.calls for t in replies):
        raise ConfigError("No reply to this message has a seed to start from.")
    values = [parse_setting(name, text, "/sweep") for text in texts]
    seen: set[Any] = set()
    for text, value in zip(texts, values, strict=True):
        key = tuple(value) if isinstance(value, list) else value  # samplers: a list
        if key in seen:
            raise ConfigError(f"{name} {text} is given twice. Give each value once.")
        seen.add(key)
    if not values:
        if name == "samplers":  # each sentence whole, so the page's check of them can read it
            raise ConfigError(
                "Only steering_scale has values to try by default: give the values after the "
                "name, as in /sweep samplers top_k,temperature min_p,temperature."
            )
        if name != "steering_scale":
            raise ConfigError(
                "Only steering_scale has values to try by default: give the values after the "
                "name, as in /sweep temperature 0.2 1.2."
            )
        if conversation.profile.steering is None:
            raise ConfigError(
                "This chat's profile has no [steering] vector, so it has no strength to try. "
                "Add a [steering] table to a profile in local/profiles/, then start a chat on it."
            )
        values = strengths(conversation)
        if not values:
            raise ConfigError(
                "The strength is 0 in this chat and its profile, so there's none to try values "
                "around. Give the values to try, as in /sweep steering_scale 2 4."
            )
        for value in values:  # as parse_setting checked each value typed
            check_setting(name, value, "/sweep")
    for value in values:
        session.checked_settings({**conversation.chat_settings, name: value}, "/sweep")
    # Refused before anything is set or made, as each call would be: at each max_tokens
    # swept, or at the chat's own for any other setting.
    fits = values if name == "max_tokens" else [conversation.settings["max_tokens"].value]
    prefills = [str(v) for v in values] if name == "prefill" else [None]  # None: the chat's
    session.check_fit([int(v) for v in fits], prefills)  # each checked as a whole number
    planned = sweep_plan(session, name, values)
    plan = [(v["value"], v["seeds"]) for v in planned["values"] if v["seeds"]]
    had = conversation.chat_settings.get(name)  # None: the profile's value
    out: dict[str, Any] = {"name": name, "values": [], "from_reply": start.turn_id}
    if not plan:
        return {**out, "setting": conversation.settings[name].to_json()}
    starts = planned["starts"]
    stopped: str | None = None  # a failure's sentence
    cancelled = False
    try:
        for k, (value, seeds) in enumerate(plan, 1):
            entry: dict[str, Any] = {"value": value, "seeds": seeds, "replies": []}
            out["values"].append(entry)  # the last value listed is where a sweep stopped
            place = {"name": name, "value": value, "k": k, "n": len(plan)}
            emit(
                {
                    "event": "sweep_value",
                    **place,
                    "from_reply": start.turn_id,
                    **({"starts": starts} if k == 1 and starts else {}),
                }
            )
            if c.cancel_event is not None and c.cancel_event.is_set():
                cancelled = True
                break
            try:
                set_said_as_a_start(c, name, setting_text(value), emit)
                made = regen_replies(c, emit, seeds)
            except CancelledBeforeReply:
                cancelled = True
                break
            except (BackendError, ConfigError, ContextError) as e:
                if session.conversation is not conversation:
                    raise  # the restart failed too: there's no chat to come back to
                stopped = str(e)
                break
            entry["replies"] = made["replies"]
            if "stopped" in made:
                stopped = made["stopped"]
                break
            cancel = c.cancel_event is not None and c.cancel_event.is_set()
            if cancel or made["replies"][-1]["call"]["stop_type"] == "cancelled":
                cancelled = True
                break
    finally:
        with c.progress:  # /state's place says it's going back: that start has no value
            if c.sweep_place is not None:
                c.sweep_place = {**c.sweep_place, "back": True}
        not_back = sweep_back(c, conversation, name, had, start.turn_id, emit)
    out["setting"] = conversation.settings[name].to_json()
    if not_back is not None:
        out["not_back"] = not_back
    if cancelled:
        out["cancelled"] = True
    elif stopped is not None:
        if not session.backend.stopped:  # the ending started it: true when it failed, not now
            stopped = stopped.removesuffix(f" {START_AGAIN}")
        out.update(stopped=stopped, server_stopped=session.backend.stopped)
    return out


def sweep_plan(session: Session, name: str, values: list[Any]) -> dict[str, Any]:
    """What /sweep would make at `values`: the seeds each value has no reply at yet (none:
    nothing is made there), and on llama.cpp the starts it takes, one for each new
    strength and one to come back."""
    conversation = session.conversation
    assert conversation is not None
    message = conversation.current_reply("regenerate").parent_id or ""
    listed = [{"value": v, "seeds": session.seeds_to_make(message, {name: v})} for v in values]
    starts = 0
    if name == "steering_scale" and conversation.profile.backend == "llama.cpp":
        now = conversation.settings[name].value
        starts = model_starts(now, [v["value"] for v in listed if v["seeds"]])
    return {"name": name, "values": listed, "starts": starts}


def model_starts(now: Any, values: list[Any]) -> int:
    """The model starts on llama.cpp for a sweep from strength `now` through `values`, in
    order: one for each new strength and one to come back."""
    path = [now, *values, now]
    return sum(a != b for a, b in zip(path, path[1:], strict=False))


def strength_sweep(session: Session) -> dict[str, Any] | None:
    """/settings' `sweep`: what /sweep steering_scale would make at its own values. None
    with no strength to sweep (0 in the chat and the profile), or no reply to start from."""
    conversation = session.conversation
    assert conversation is not None
    values = strengths(conversation)
    head = conversation.turns.get(conversation.head or "")
    if not values or head is None or head.role != "assistant":
        return None
    return sweep_plan(session, "steering_scale", values)


def strengths(conversation: Any) -> list[float]:
    """/sweep steering_scale's values: 0, half, the chat's strength and 1.5 times it; from
    the profile's when the chat's is 0. None when both are 0. The chat's own strength is
    kept exact, so it matches the replies made at it."""
    base = conversation.settings["steering_scale"].value
    if not base:
        profile = conversation.profile.settings.get("steering_scale")
        base = profile.value if profile is not None else 0.0
    if not base:
        return []
    return [0.0, float(f"{base * 0.5:.6g}"), base, float(f"{base * 1.5:.6g}")]


def setting_text(value: Any) -> str:
    """A setting's value as /set takes it: a list of names joined by commas, text as a TOML
    string, so its edge spaces, line breaks and quotes come back as they were, else as
    Python writes it, so 2.0 stays a float."""
    if isinstance(value, list):
        return ",".join(value)
    return written(value) if isinstance(value, str) else repr(value)


def sweep_back(
    c: Commands, conversation: Conversation, name: str, had: Any, start: str, emit: Emit
) -> dict[str, Any] | None:
    """A sweep's ending: the head back on `start` and the setting back to `had` (None: the
    profile's). If the setting can't go back (a strength that won't start), what it would
    have been and why. If the session has no chat left (a restart failed, here or before),
    the chat's log takes both with no start, so a resume opens on `start` at `had`; a
    failure here that drops the chat is raised then."""
    if conversation.head != start:
        conversation.move_head(start, "switch")
    if conversation.chat_settings.get(name) == had:
        return None

    def in_the_log() -> None:  # the session has no chat, so no server to start
        chat = {k: v for k, v in conversation.chat_settings.items() if k != name}
        conversation.chat_settings = chat if had is None else {**chat, name: had}
        log_setting(conversation, name)

    if c.session.conversation is not conversation:
        in_the_log()
        return None
    try:
        set_said_as_a_start(c, name, "" if had is None else setting_text(had), emit)
    except (BackendError, ConfigError) as e:
        if c.session.conversation is not conversation:
            in_the_log()
            raise
        profile = conversation.profile.settings[name].value
        return {
            "value": profile if had is None else had,
            "origin": "profile" if had is None else "chat",
            "reason": str(e),
        }
    return None


def _edit(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """The message again with new text, keeping its attachments but those `--drop N` names
    (N is its place in the message, from 1; Edit's × on the page sends it)."""
    drop, text = split_drops(args)
    if not c.session.continuing():  # with no text, the model continues from your part before
        text = needs(text, "/edit [--drop N]... [--] TEXT")
        if not text.strip():  # as /say refuses it
            raise ConfigError(SENTENCES["empty_message"])
    return c.call(emit, lambda **kw: c.session.edit(text, drop=drop, **kw))


# One space after N, then the text exactly as typed, or none (the terminal prefills).
DROP = re.compile(r"--drop ([0-9]{1,9})(?: |$)")


def split_drops(args: str) -> tuple[list[int], str]:
    """/edit's `--drop N`s and the text after them, or after `--`, which ends them. A --drop
    that isn't one (not a number, or a place given twice) is refused, never sent as your
    message."""
    drops: list[int] = []
    while (found := DROP.match(args)) is not None:
        if int(found[1]) in drops:
            raise ConfigError("Drop each attachment once.")
        drops.append(int(found[1]))
        args = args[found.end() :]
    if args == "--" or args.startswith("-- "):
        return drops, args[3:]
    if re.match(r"--drop\b", args):
        raise ConfigError("Usage: /edit [--drop N]... [--] TEXT")
    return drops, args


UPLOAD_ID = re.compile(r"upload-[0-9a-f]{12}")
NUMBER = re.compile(r"[0-9]{1,9}")  # int() refuses over 4,300 digits; 9 is plenty here


def attach_args(args: str) -> tuple[str, str | None, int, int, bool]:
    """The path (or upload ID), the range and `check`: the path is everything before an
    optional `pages A-B` or `lines A-B` and `check`. Split from the right, with no pattern
    that can backtrack, so a long run of spaces can't freeze every thread."""
    source, check = args, False
    parts = source.rsplit(None, 1)
    if len(parts) == 2 and parts[1] == "check":
        source, check = parts[0], True
    parts = source.rsplit(None, 2)
    if len(parts) == 3 and parts[1] in ("pages", "lines"):
        first, dash, last = parts[2].partition("-")
        digits = [n.isascii() and n.isdigit() for n in (first, last)]
        if dash and all(digits):
            if not (NUMBER.fullmatch(first) and NUMBER.fullmatch(last)):
                raise ConfigError("A range's numbers have at most 9 digits.")
            return parts[0], parts[1], int(first), int(last), check
    return source, None, 0, 0, check


# The sheet's sentences and range words, for the terminal: only these modules import the
# documents package.
SENTENCES, how_words, way_out = documents.SENTENCES, documents.how_words, documents.way_out


def _attach(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """A file, whole or a range of it, for your next message; `check` only counts it. With
    nothing, what's waiting."""
    conversation = c.session.conversation
    assert conversation is not None
    if not args:  # the page asks before its file picker opens: text mode refuses here
        c.session.attaching()
        return {"pending": summaries(conversation.pending)}
    if c.uploads is None and args in c.preread:  # --attach: exactly the file named, whole
        source, unit, first, last, check = args, None, 0, 0, False
    else:
        source, unit, first, last, check = attach_args(args)
    if check and c.cancelled_upload is not None and source == c.cancelled_upload:
        c.cancelled_upload = None  # cancelled before its read started: it never starts
        uploaded = (c.uploads or {}).get(source)
        name = uploaded[1] if uploaded else source
        raise documents.DocumentRefused(SENTENCES["stopped"].format(name=name))
    doc = read_document(c, source, emit)
    if check:
        try:
            new = new_profile(c)
        except ConfigError:  # no profile file to start: the check offers no new chat
            new = ""
        aside = c.session.aside()
        return {"check": c.session.check(doc, unit, first, last, c.cancel_event, new, aside)}
    already = c.session.already_in_chat(doc.sha256)  # a note, as the sheet's
    try:
        _, fit = c.session.attach(doc, unit, first, last, c.cancel_event, c.session.aside())
    except DoesntFit as e:
        if unit is not None:  # a start from 1 answers another question than lines 5-190
            raise
        raise DoesntFit(f"{e} {suggestion(c, e, doc, source)}", e.start, e.roomy) from None
    if c.uploads is not None:
        c.uploads.pop(source, None)  # used: Add drops it
    pending = summaries(conversation.pending)
    return {
        "attached": pending[-1],
        "pending": pending,
        "free": fit.free,
        "left": fit.left,
        "already_in_chat": already,
    }


def suggestion(c: Commands, e: DoesntFit, doc: documents.Document, source: str) -> str:
    """What a refusal of a whole file offers: the start that still leaves max_tokens for
    your message, as the sheet preselects it, and how far the start that fits goes. The
    terminal names the command; the page, which shows no terminal command, names the range."""
    conversation = c.session.conversation
    assert conversation is not None
    if e.start is None:
        return SENTENCES["none_fits"].format(unit=doc.unit)
    max_tokens = f"{conversation.settings['max_tokens'].value:,}"
    # Range ends in a sentence take separators; a command to copy stays bare.
    fits = SENTENCES["fits_up_to"].format(Units=f"{doc.unit}s".capitalize(), last=f"{e.start:,}")
    if e.roomy is None:
        return f"{SENTENCES['no_start'].format(unit=doc.unit, max_tokens=max_tokens)} {fits}"
    taken = (
        f"{doc.unit}s 1 to {e.roomy:,}"
        if c.uploads is not None
        else f"/attach {source} {doc.unit}s 1-{e.roomy}"
    )
    roomy = SENTENCES["preselected"].format(max_tokens=max_tokens).removesuffix(".")
    aside = c.session.aside()
    if aside:  # a searching chat's start leaves the budget free too
        origin = SENTENCES[f"budget_{c.session.budget()[1]}"]
        roomy = SENTENCES["preselected_search"].format(
            max_tokens=max_tokens, budget=f"{aside:,}", origin=origin
        )
    pages = f" {SENTENCES['pdf_pages']}" if doc.kind == "pdf" else ""
    return f"{roomy}: {taken}. {fits}{pages}"


def check_lines(check: dict[str, Any]) -> list[str]:
    """`check`'s numbers in the sheet's words, a line each, every sentence from SENTENCES:
    the terminal prints them, and the page's sheet shows them."""
    max_tokens = f"{check['max_tokens']:,}"  # the value its numbers were counted with
    unit, units = check["unit"], f"{check['unit']}s"
    facts = [check["kind"], documents.counted(check["total"], unit)]
    if check["empty_units"]:
        facts.append(SENTENCES["empty_units"].format(count=f"{check['empty_units']:,}"))
    if check["encrypted"]:
        facts.append(SENTENCES["encrypted"])
    lines = [f"{check['name']}: {', '.join(facts)}."]
    if check["kind"] == "pdf":  # before any range is typed
        lines.append(SENTENCES["pdf_pages"])
    lines.append(SENTENCES["free"].format(free=f"{check['free']:,}", max_tokens=max_tokens))
    left = SENTENCES["left_search" if check["aside"] else "left"]
    if check["fits"]:
        lines.append(
            SENTENCES["whole"].format(tokens=f"{check['tokens_whole']:,}")
            + " "
            + left.format(left=f"{check['left_whole']:,}")
        )
    else:
        needed = more_than(check["tokens_whole"], check["tokens_whole_at_least"])
        lines.append(SENTENCES["doesnt_fit"].format(tokens=needed, free=f"{check['free']:,}"))
        start, preselected = check["start_that_fits"], check["preselected"]
        if start is None:
            lines.append(SENTENCES["none_fits"].format(unit=unit))
        else:
            lines.append(
                SENTENCES["start_that_fits"].format(
                    units=units, last=f"{start['range'][1]:,}", tokens=f"{start['tokens']:,}"
                )
            )
            if preselected is None:
                lines.append(SENTENCES["no_start"].format(unit=unit, max_tokens=max_tokens))
            else:
                reason = SENTENCES["preselected"].format(max_tokens=max_tokens).removesuffix(".")
                if check["aside"]:  # the budget folded in
                    reason = SENTENCES["preselected_search"].format(
                        max_tokens=max_tokens,
                        budget=f"{check['aside']:,}",
                        origin=SENTENCES[f"budget_{check['aside_origin']}"],
                    )
                lines.append(f"{reason}: {units} 1 to {preselected['range'][1]:,}.")
        if check["fits_new_chat"]:
            lines.append(SENTENCES["new_chat"].format(free=f"{check['free_new_chat']:,}"))
    if chosen := check["chosen"]:
        first, last = chosen["range"]
        named = SENTENCES["chosen"].format(
            Units=units.capitalize(), first=f"{first:,}", last=f"{last:,}"
        )
        if chosen["left"] is not None and chosen["left"] >= 0:
            told = SENTENCES["left"].format(left=f"{chosen['left']:,}")
            lines.append(f"{named} {chosen['tokens']:,} tokens. {told}")
        else:
            needed = more_than(chosen["tokens"], chosen["tokens_at_least"])
            free = f"{check['free']:,}"
            lines.append(f"{named} {SENTENCES['doesnt_fit'].format(tokens=needed, free=free)}")
        if check["excerpt_marker_origin"] == "none":  # the profile's setting, not this range's
            lines.append(SENTENCES["no_marker"])
        else:
            lines.append(SENTENCES["excerpt"].format(units=units))
    if check["already_in_chat"]:
        lines.append(SENTENCES["already"])
    if check["control_tokens"]:
        lines.append(SENTENCES["control_tokens"].format(tokens=", ".join(check["control_tokens"])))
    if check["has_closing_tag"]:
        lines.append(SENTENCES["closing_tag"])
    origin = SENTENCES[f"origin_{check['framing_origin']}"]
    if check["framing"]:
        lines.append(SENTENCES["framing"].format(origin=origin, framing=check["framing"]))
    else:
        lines.append(SENTENCES["no_framing"].format(origin=origin))
    return lines


def read_document(c: Commands, source: str, emit: Emit) -> documents.Document:
    """The file `source` names, read and extracted (or read already, by --attach). Any error
    is a refusal with a sentence, never a stopped session."""
    if c.uploads is None and source in c.preread:
        return c.preread.pop(source)
    if c.uploads is not None:
        if not UPLOAD_ID.fullmatch(source):
            raise ConfigError("From the page, attach a file by choosing it.")
        uploaded = c.uploads.get(source)  # one read: another upload can replace it any time
        if uploaded is None:
            raise ConfigError("That file isn't uploaded any more. Choose it again.")
        data, name = uploaded
    else:  # `~` is your home folder, as a shell would read it
        data, name = documents.read_path(os.path.expanduser(source))

    def reading() -> None:  # only when a child starts: the cache answers without one
        with c.progress:
            c.reading = name
        emit({"event": "reading", "name": name})

    try:
        return extracted(data, name, c.cancel_event, reading)
    finally:
        with c.progress:
            c.reading = None


def extracted(
    data: bytes,
    name: str,
    cancel: threading.Event | None = None,
    on_read: Callable[[], None] | None = None,
) -> documents.Document:
    try:
        return documents.extract(data, name, cancel, on_read)
    except ConfigError:
        raise
    except Exception as e:  # a bug or a file nobody foresaw: say which
        raise DocumentRefused(f"Clarity couldn't read {name} ({type(e).__name__}: {e}).") from e


def document_add(
    root: Path,
    path: str,
    name: str | None = None,
    on_read: Callable[[], None] | None = None,
    on_write: Callable[[str, bool], None] | None = None,
) -> dict[str, Any]:
    """`clarity document add`: a file into the library. ~ is the home folder. A
    document of that name is replaced."""
    data, filename = documents.read_path(os.path.expanduser(path))
    if name is not None:
        name = documents.checked_library_name(name)
    return documents.library_add(root, data, filename, name, on_read=on_read, on_write=on_write)


def document_list(root: Path) -> dict[str, Any]:
    """The library, and its folder as an absolute path, for showing once:
    a result only, never written to a log."""
    folder = str((root / documents.LIBRARY).resolve())
    return {"documents": documents.library_documents(root), "folder": folder}


def _try(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/try TEXT: what a message with TEXT would find now, with no model call."""
    conversation = c.session.conversation
    if conversation is not None and conversation.profile.mode != "chat":  # no search in text mode
        raise ConfigError(searching_needs_chat(conversation.profile))
    found, problem = c.session.try_search(needs(args, "/try TEXT"))
    # The one result worded by the front end that asked: the page serves
    # uploads, so its Commands has them; the terminal and --json name their commands.
    terminal = c.uploads is None
    refused = SearchRefused([problem]).words(terminal) if problem else None
    # Nothing reached the minimum: how close the best part came (/try only).
    nothing = found["method"] == "meaning" and not found["matched"]
    return {
        "found": found,
        "refused": refused,
        "closest": c.session.last_closest if nothing else None,
    }


def document_try(root: Path, names: list[str], profile: str, text: str) -> dict[str, Any]:
    """`clarity document try`: what a first message would find in a new chat on `profile`."""
    session = Session(root)
    found, problem = session.try_documents(names, profile, text)
    refused = SearchRefused([problem], where="try").terminal if problem else None
    return {"found": found, "refused": refused}


def _search(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/search: the documents this chat searches, with their state; /search NAME …: these
    from now on; /search none: none."""
    conversation = c.session.conversation
    assert conversation is not None
    if args:
        names = [] if args == "none" else args.split()
        c.session.set_search(names)
    return {
        "searching": c.session.searching(),
        "origin": conversation.searching_origin,
        "method": conversation.search_method,
        "warnings": c.session.search_warnings(conversation),
    }


def _documents(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/documents: the library; /documents add PATH [NAME] (the page sends an upload ID for
    PATH), which replaces a document of that name."""
    root = c.session.root
    action, _, rest = args.partition(" ")
    rest = rest.strip()
    if not args:
        return document_list(root)
    if action == "add" and rest:
        # Said before and after: reading the file, then where it's written.
        def told(name: str) -> Callable[[], None]:
            return lambda: emit({"event": "reading", "name": name})

        def writing(folder: str, replacing: bool) -> None:
            emit({"event": "writing", "folder": folder, "replacing": replacing})

        source, name = rest, None
        if c.uploads is not None:  # the page: an upload ID, and the name it chose
            source, _, typed = rest.partition(" ")
            uploaded = c.uploads.get(source)
            if uploaded is None:
                raise documents.DocumentRefused(
                    "That file isn't uploaded any more. Choose it again."
                )
            data, filename = uploaded
            name = documents.checked_library_name(typed.strip()) if typed.strip() else None
            added = documents.library_add(
                root, data, filename, name, on_read=told(filename), on_write=writing
            )
            c.uploads.pop(source, None)  # used: dropped, as /attach drops one (a refusal keeps it)
            return added
        if not os.path.exists(os.path.expanduser(source)) and " " in rest:
            path, last = rest.rsplit(" ", 1)  # a path, then the name, when that path is one
            if os.path.exists(os.path.expanduser(path)):  # else the whole is named
                source, name = path, last
        filename = os.path.basename(source)
        try:
            return document_add(root, source, name, on_read=told(filename), on_write=writing)
        except documents.DocumentRefused as e:  # a chat's way to name it (the page: its box)
            if str(e).endswith(" Give it one."):
                said = str(e).removesuffix(".")
                raise documents.DocumentRefused(f"{said}: /documents add PATH NAME.") from None
            raise
    raise ConfigError("Usage: /documents [add PATH [NAME]]")


def read_files(
    paths: list[str], on_read: Callable[[str], None] | None = None
) -> dict[str, documents.Document]:
    """--attach's files, read and extracted before any model starts, so a file that
    can't be attached is refused before a long load. Only their count waits. `on_read`
    gets each file's name as it's read. A file named twice is refused: one copy of it
    would otherwise be dropped without a word."""
    for path in paths:
        if paths.count(path) > 1:
            raise ConfigError(f"--attach names {path} twice. Name each file once.")
    found = {}
    for path in paths:  # ~ is the home folder, as /attach reads it; the key stays as given
        data, name = documents.read_path(os.path.expanduser(path))
        told = (lambda name=name: on_read(name)) if on_read is not None else None
        found[path] = extracted(data, name, None, told)
    return found


def _detach(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """Remove waiting attachment N, or all of them."""
    conversation = c.session.conversation
    assert conversation is not None
    listed = summaries(conversation.pending)
    if not args:
        conversation.pending = []
        return {"detached": listed, "pending": []}
    if not NUMBER.fullmatch(args) or not 1 <= int(args) <= len(listed):
        shown = args if len(args) <= 10 else args[:10] + "…"
        raise ConfigError(f"No attachment {shown} is waiting.")
    del conversation.pending[int(args) - 1]
    return {"detached": [listed[int(args) - 1]], "pending": summaries(conversation.pending)}


def _cancel(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """Stop the running command if it can be stopped; say what was stopped, or why not.
    The page names an upload: its read stops if it runs, and is refused if it hasn't
    started yet."""
    if args:
        if c.uploads is None or not UPLOAD_ID.fullmatch(args):
            raise ConfigError("Usage: /cancel")
        # The mark first: a read that starts after it sees it, and one that started before
        # is running below.
        c.cancelled_upload = args
        with c.progress:
            event, running, running_args = c.cancel_event, c.running, c.running_args
        if event is not None and running == "attach" and running_args.split(" ")[0] == args:
            event.set()
        return {"cancelled": True, "upload": args}
    # A cancel stops a place in the queue, not a named command: the running command, else
    # the first one waiting. So a Stop from a second tab, or one that lands as a command
    # ends (its cancel cleared, its name not yet), stops the next command waiting.
    with c.progress:  # one read: a queued command leaves `waiting` as it starts running
        event, running = c.cancel_event, c.running
        # A file's read has its own Cancel, by its upload: with a message waiting behind it,
        # the Stop on screen is the message's.
        read = running == "attach" and bool(c.waiting)
        if event is not None and running is not None and COMMANDS[running].cancellable and not read:
            event.set()
            return {"cancelled": True, "command": running}
        if c.waiting:  # the page's command, shown with Stop, that waits its turn
            waiting, cancel = c.waiting[0]
            cancel.set()
            return {"cancelled": True, "command": waiting}
    if event is None or running is None:
        return {"cancelled": False, "reason": "Nothing is running."}
    return {"cancelled": False, "reason": f"/{running} can't be cancelled."}


def _undo(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    conversation = c.session.conversation
    assert conversation is not None
    reply = conversation.current_reply("undo")
    assert reply.parent_id is not None
    message = conversation.turns[reply.parent_id]  # its attachments go with it
    head = c.session.undo()
    return {
        "head": head.turn_id if head else None,
        "head_text": head.text if head else None,
        "attachments": summaries(message.attachments),
    }


def _set(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    name, _, value = needs(args, "/set NAME [VALUE]").partition(" ")
    if name == "ctx_size":
        return _set_ctx_size(c, value.strip(), emit)
    if name == "label_set":  # its own kind: no start, and the set's labels said
        record = c.session.set_setting(name, value.strip())
        assert c.session.conversation is not None
        in_force = c.session.conversation.label_set  # as taken: no second read
        labels = in_force.value["labels"] if in_force.value else []
        return {"record": record, "setting": _named(in_force), "labels": labels}
    record = set_said_as_a_start(c, name, value.strip(), emit)
    conversation = c.session.conversation
    assert conversation is not None
    values = conversation.search_values() if name in CHAT_KEYS else conversation.settings
    result = {"record": record, "setting": values[name].to_json()}
    if name == "search_method":  # meaning without bge-m3 is said as /search says it
        result["warnings"] = c.session.search_warnings(conversation)
    if name == "prefill":
        result["notices"] = prefill_notices(c.session, conversation)
    return result


# A text-mode reply follows "Name:", and models usually write a space first.
NO_LEADING_SPACE = "Text-mode replies usually start with a space. This prefill doesn't."
# A prefill the model's reply format reads as neither answer nor reasoning.
UNPLACED = (
    "This model's replies don't start this way: part of the prefill is outside its answer "
    "and reasoning."
)


def prefill_notices(session: Session, conversation: Conversation) -> list[str]:
    """What /set says of the prefill now in force: control-token text, sent as it is; in
    text mode a prefill with no leading space; and in chat mode a prefill the model's reply
    format can't place (`Session.prefill_parts`)."""
    prefill = conversation.settings["prefill"].value
    notices = []
    assert session.tokenizer is not None
    if tokens := session.tokenizer.flagged_in(prefill):
        notices.append(f"The prefill contains {joined(tokens)}: {READ_AS_ONE_TOKEN}.")
    if conversation.profile.mode == "text" and prefill and not prefill.startswith(" "):
        notices.append(NO_LEADING_SPACE)
    if any(part["kind"] == thinking.OTHER for part in session.prefill_parts()):
        notices.append(UNPLACED)
    return notices


def set_said_as_a_start(c: Commands, name: str, value: str, emit: Emit) -> dict[str, Any]:
    """set_setting, with a start said as one: "starting" once the value's checks pass, and
    "ready" after it, a refused start too, at the old value, unless that couldn't start
    either. A value refused before any start says none."""
    running = c.session.conversation
    assert running is not None
    starting = []

    def on_start() -> None:
        starting.append(True)
        emit({"event": "status", "status": "starting", "profile": running.profile.name})

    try:
        return c.session.set_setting(name, value, on_start)
    finally:
        if starting and (conversation := c.session.conversation) is not None:
            ready = {"status": "ready", "conversation_id": conversation.conversation_id}
            emit({"event": "status", **ready})


def _set_ctx_size(c: Commands, value: str, emit: Emit) -> dict[str, Any]:
    """A new size starts the model again, said as a start is."""
    record = set_said_as_a_start(c, "ctx_size", value, emit)
    conversation = c.session.conversation
    assert conversation is not None
    return {
        "record": record,
        "setting": conversation.ctx_size.to_json(),
        "memory": memory_view(c.session),
    }


def memory_view(session: Session) -> dict[str, Any] | None:
    """The memory the running model measured at its start, on Metal, and the sentence that
    says it; None without Metal's figures."""
    from clarity_chat.backends.llama_cpp import memory_sentence, metal_memory

    conversation = session.conversation
    memory = (session.backend.server_record or {}).get("memory") or []
    if conversation is None or (m := metal_memory(memory)) is None:
        return None
    return {**m, "text": memory_sentence(conversation.ctx_size.value, m)}


def _title(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    return {"record": c.session.set_title(needs(args, "/title TEXT"))}


def _chats(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    return {"chats": list_chats(c.session.logs_dir)}


PROFILES_USAGE = "Usage: /profiles [check NAME]"


def _profiles(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/profiles: every profile, by model. /profiles check NAME: one profile's row, its file
    and what it sends before your first message, read from the tokenizer in the Hugging Face
    cache. Neither changes a chat, a model or a file."""
    from clarity_chat.models import profiles_result

    words = args.split()
    if not words:
        return profiles_result(c.session.root)
    if words[0] != "check" or len(words) != 2:
        raise ConfigError(PROFILES_USAGE)
    return check_profile(c, words[1])


def check_profile(c: Commands, name: str) -> dict[str, Any]:
    from clarity_chat.files import read_text
    from clarity_chat.models import list_profiles
    from clarity_chat.profiles import load_profile
    from clarity_chat.render import NotCached, chat_template_source, first_prompt

    if not is_profile_name(name):
        raise ConfigError(
            "/profiles check takes a profile name from profiles/ or local/profiles/, not a path."
        )
    session = c.session
    path = Path(named_profile(c, name))
    row = next(r for r in list_profiles(session.root) if r["name"] == name)
    try:
        toml: str | None = read_text(path)
    except (OSError, UnicodeDecodeError):
        toml = None
    result = {"profile": row, "toml": toml, "problem": row["error"]}
    if row["error"] is not None:
        return {**result, "chat_template": None, "first_prompt": None}
    profile = load_profile(session.root, name, session.defaults)
    model = session.models[profile.model]
    repos = [(model.tokenizer_repo, model.tokenizer_revision)]
    if profile.template_repo and profile.template_revision:  # in every mode, for New profile
        repos.append((profile.template_repo, profile.template_revision))
    found: list[Any] = []  # each Tokenizer, or None when it isn't in the cache
    for repo, revision in repos:
        try:
            found.append(session.load_tokenizer(repo, revision))
        except NotCached:
            found.append(None)
    tokenizer, template = found[0], found[-1]
    has = None
    if template is not None:  # as a start would find it
        try:
            has = bool(chat_template_source(template, profile))
        except ConfigError:
            has = False
    in_chat = template if profile.mode == "chat" else tokenizer
    first = first_prompt(profile, tokenizer, in_chat)
    return {**result, "chat_template": has, "first_prompt": first}


def _pairs(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/pairs: the pairs files and the Transformers chat profiles a make can use; /pairs
    NAME: one file's check; /pairs NAME PROFILE: each prompt as that profile would send it.
    Each reads by name through no link, and changes no chat, model or file.
    /pairs save NAME: the lines after the first, saved exactly."""
    from clarity_chat import maker
    from clarity_chat.models import list_profiles

    first, _, text = args.partition("\n")
    root, words = c.session.root, first.split()
    if words[:1] == ["save"]:
        if len(words) != 2:
            raise ConfigError("Usage: /pairs save NAME, then the text on the next lines")
        return maker.save_named(root, words[1], text)
    if text.strip():  # only the save form reads lines after the first
        raise ConfigError("Usage: /pairs [NAME [PROFILE]]")
    if not words:
        rows = list_profiles(root)
        usable = [r["name"] for r in rows if (r["backend"], r["mode"]) == ("transformers", "chat")]
        return {"files": maker.pairs_names(root), "profiles": usable}
    if len(words) > 2:
        raise ConfigError("Usage: /pairs [NAME [PROFILE]]")
    path, data = maker.read_named(root, words[0])
    whole = len(data) <= maker.MAX_BYTES
    try:
        text = data.decode("utf-8") if whole else None
    except UnicodeDecodeError:
        text = None
    result: dict[str, Any] = {
        "name": words[0],
        "text": text,
        "sha256": hashlib.sha256(data).hexdigest() if whole else None,
        **dict.fromkeys(("form", "counts", "description", "author", "problem")),
    }
    prepared = None
    if len(words) == 2:  # a profile that can't be used is refused, as a make would be
        if not is_profile_name(words[1]):
            raise ConfigError(
                "/pairs takes a profile name from profiles/ or local/profiles/, not a path."
            )
        named_profile(c, words[1])  # "not found" as /profile says it
        prepared = maker.prepare(c.session, words[1])
        gguf = maker.vector_path(root, words[0], words[1])
        vector = {"file": gguf.relative_to(root).as_posix(), "exists": os.path.lexists(gguf)}
        result |= {"profile": words[1], "prompts": [], "vector": vector}
        result |= {"model": prepared.model.name, "device": prepared.profile.device}  # Make's line
    try:
        pairs = maker.parse_pairs(data, path)
        result |= {"form": pairs.form, "counts": pairs.counts, "description": pairs.description}
        result["author"] = pairs.author
        if prepared is not None:
            size = c.session.ctx_size_for(prepared.profile).value
            result["prompts"] = [
                {**dataclasses.asdict(p), "entries": pairs.pairs[p.pair - 1].entries}
                for p in maker.render_pairs(prepared, pairs, size)
            ]
    except ConfigError as e:  # the file's problem, or the profile's check of it
        result["problem"] = str(e)
    return result


def _vector(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/vector make NAME PROFILE: make a vector from local/pairs/NAME.toml, as `clarity
    vector make` does. Once its model starts, the open chat ends."""
    words = args.split()
    if len(words) != 3 or words[0] != "make":
        raise ConfigError("Usage: /vector make NAME PROFILE")
    return dataclasses.asdict(make_in_chat(c, words[1], words[2], emit))


def make_in_chat(c: Commands, name: str, profile: str, emit: Emit) -> Any:
    """Everything the pairs file or the profile can refuse is checked before the model
    starts, and a start that fails brings the chat's model back (Session._restore), so a
    refusal changes nothing. Once the model starts, the chat ends: Clarity keeps one model
    loaded. Its log is already whole, so /resume opens it as it was; waiting attachments
    are dropped. The make's model is freed when it ends, made or not."""
    from clarity_chat import maker

    session = c.session
    path, data = maker.read_named(session.root, name)
    pairs = maker.parse_pairs(data, path)
    if not is_profile_name(profile):
        raise ConfigError(
            "/vector make takes a profile name from profiles/ or local/profiles/, not a path."
        )
    named_profile(c, profile)  # "not found" as /profile says it
    started = False

    def end() -> dict[str, Any] | None:
        nonlocal started
        started = True
        return end_chat(c, "making a vector", emit)

    try:
        return maker.make_vector(
            session,
            path,
            profile,
            say=lambda text: emit({"event": "notice", "text": text}),
            on_progress=lambda k, n: emit({"event": "making", "done": k, "total": n}),
            cancel=c.cancel_event,
            pairs=pairs,
            on_started=end,
        )
    finally:
        if started:
            session.free_model()


def end_chat(c: Commands, doing: str, emit: Emit) -> dict[str, Any] | None:
    """End the open chat once a make or a try has loaded its model, since Clarity keeps one
    model loaded: its log is already whole, so /resume opens it as it was, and waiting
    attachments are dropped. What ended, or None with no chat open."""
    from clarity_chat.logs import chat_summary

    session = c.session
    chat = session.conversation
    if chat is None:
        return None
    log_id = chat.log.path.stem
    ended = {
        "log_id": log_id,
        "title": chat_summary(chat.log.path)["title"],
        "dropped": summaries(chat.pending),
    }
    session.end_conversation()
    model = shown(session.model.name) if session.model else ""
    lines = [
        f"This chat has ended: {doing} loads {model}, and Clarity keeps one model loaded. "
        f"It's saved; /resume {log_id} opens it again."
    ]
    if ended["dropped"]:  # named as a new chat names them
        names = ", ".join(shown(a["name"]) for a in ended["dropped"])
        lines.append(SENTENCES["not_kept"].format(names=names))
    for line in lines:
        emit({"event": "notice", "text": line})
    return ended


def _track(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/track: try a vector already made on new messages and open a tracked chat."""
    from clarity_chat import track

    return track.command(c, args, emit)


def _steer(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """/steer: one click, from a description to a steered chat."""
    from clarity_chat import steer

    return steer.click(c, args, emit)


def _history(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    conversation = c.session.conversation
    assert conversation is not None
    turns = c.session.history()
    return {
        "head": conversation.head,
        "mode": conversation.profile.mode,
        "track": tracked(conversation.profile),
        "turns": turns,
    }


def _branches(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """The forks on the path to head; with `all`, every branch end and every marked reply."""
    conversation = c.session.conversation
    assert conversation is not None
    if args == "all":
        return conversation.branch_ends(c.session.marks_and_notes())
    if args:
        raise ConfigError("Usage: /branches [all]")
    return {"head": conversation.head, "forks": conversation.forks()}


def _compare(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """The replies to the current message, or to the message the call named answers."""
    call, rest = target(c, args)
    if rest:
        raise ConfigError("Usage: /compare [CALL_ID]")
    conversation = c.session.conversation
    assert conversation is not None
    if call is None:
        return c.session.compare(conversation.current_reply("compare").turn_id)
    if not call.get("turn_id"):
        raise ConfigError(f"Call {call['call_id']} failed, so it has no reply to compare.")
    return c.session.compare(call["turn_id"])


def _switch(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    head, render = c.session.switch(needs(args, "/switch TURN_ID"))
    return {"head": head.turn_id, "head_text": head.text, "render": render}


def _resume(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    log = needs(args, "/resume ID")
    if not c.paths and not LOG_NAME.fullmatch(log):
        raise ConfigError("/resume takes a conversation ID from /chats, not a path.")
    # An ID means logs/ID.jsonl only, never a file of that name in the working folder.
    path = c.session.log_for(log) if c.paths else c.session.logs_dir / f"{log}.jsonl"
    before = waiting(c)
    emit({"event": "status", "status": "starting", "log": log})
    record = c.session.resume(path)
    conversation = c.session.conversation
    assert conversation is not None
    emit({"event": "status", "status": "ready", "conversation_id": conversation.conversation_id})
    head = conversation.turns.get(record["head"]) if record["head"] else None
    return {
        "resume": record,
        "differ": conversation.resume_differ,
        "conversation_id": conversation.conversation_id,
        "profile": conversation.profile.name,
        "model": conversation.profile.model,
        "mode": conversation.profile.mode,
        "head_text": head.text if head else None,
        "warnings": [
            *(conversation.started_server or {}).get("warnings", []),
            *conversation.warnings,
        ],
        **dropped(c, before),
    }


def _annotate(kind: str) -> Callable[[Commands, str, Emit], dict[str, Any]]:
    """mark and unmark take an optional label; note needs its text. Each can name a call."""

    def run(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
        call, text = target(c, args)
        if kind == "note":
            needs(text, "/note [CALL_ID] TEXT")
        records = c.session.annotate(kind, text, call)
        conversation = c.session.conversation
        in_force = conversation.label_set.value if conversation else None
        warning = label_warning(in_force, records)  # the mark is made either way
        return {"records": records, **({"warnings": [warning]} if warning else {})}

    return run


def _prompt(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """The latest call's record, or the call named. `repr` is the terminal's way to show it."""
    call, rest = target(c, args)
    if rest not in ("", "repr"):
        raise ConfigError("Usage: /prompt [CALL_ID]")
    conversation = c.session.conversation
    assert conversation is not None
    call = call or conversation.last_call
    # What search found for the message the call answered, as its turn logged it, and where
    # its block went (Details' Documents section); None when it wasn't searched.
    turn = conversation.turns.get(call.get("parent_id")) if call else None
    found = turn.found if turn is not None else None
    return {
        "call": call,
        "replays": replays_of(conversation.log.path, call) if call else [],
        "prompt_attachments": prompt_attachments(conversation, call) if call else [],
        "found": found,
        "placement": turn.placement if turn is not None and found is not None else None,
        # A reply with no format that wrote control tokens, in runs: Details highlights them.
        "control_runs": thinking.control_runs(c.session.tokenizer, call["output_ids"])
        if call and "control_tokens_in_output" in (call.get("flags") or [])
        else None,
    }


def prompt_attachments(conversation: Any, call: dict[str, Any]) -> list[dict[str, Any]]:
    """The messages in a call's prompt that had attachments, each with its text and
    SUMMARYs, from every branch: a failed send's message, or one left by Edit or Undo,
    isn't on today's path."""
    parent = call.get("parent_id")
    if parent not in conversation.turns:
        return []
    return [
        {"turn_id": t.turn_id, "text": t.text, "attachments": summaries(t.attachments)}
        for t in conversation.path_to(parent)
        if t.attachments
    ]


def replays_of(log: Path, call: dict[str, Any]) -> list[dict[str, Any]]:
    """A call's `replay` records, oldest first, read from the log as /history reads marks."""
    from clarity_chat.logs import read_records

    wanted = f'"call_id": "{call["call_id"]}"'.encode()

    def parse(raw: bytes) -> bool:
        return b'"type": "replay"' in raw and wanted in raw

    return [
        r
        for r in read_records(log, parse)
        if r.get("type") == "replay" and r.get("call_id") == call["call_id"]
    ]


LEAST_LIKELY = 10  # how many of a reply's least likely chosen tokens /probs lists


def _probs(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """A reply's token probabilities: the full record; every token with its text, its place
    in the reply and the alternatives; and its least likely chosen tokens. The current reply,
    or the call named. Without probabilities, `reason` is a code and `unavailable` says why."""
    named, rest = target(c, args)
    if rest:
        raise ConfigError("Usage: /probs [CALL_ID]")
    conversation = c.session.conversation
    assert conversation is not None
    if named is not None:
        call = named
    else:  # the reply at head, which is on screen; last_call can be a failed call (/prompt)
        head = conversation.turns.get(conversation.head or "")
        call = conversation.calls.get(head.call_id or "") if head else None

    def unavailable(reason: str, why: str) -> dict[str, Any]:
        return {
            "call_id": call["call_id"] if call else None,
            "logprobs": call.get("logprobs") if call else None,
            "tokens": [],
            "least_likely": [],
            "reason": reason,
            "unavailable": why,
        }

    if call is None:
        return unavailable("no_reply", "no reply yet")
    if call.get("turn_id") is None:  # no reply: cancelled before it started, or failed
        if call.get("stop_type") == "cancelled":
            return unavailable("cancelled", "the reply was stopped, so none were recorded")
        return unavailable("failed", "the call failed, so there is no reply")
    logprobs = call.get("logprobs")
    if logprobs is None:
        why = (
            "they weren't switched on when it was written, and replaying it won't add them. "
            "Turn on logprobs for your next message"
        )
        return unavailable("off", why)
    if "unavailable" in logprobs:
        if logprobs["unavailable"] == "cancelled":
            return unavailable("cancelled", "the reply was stopped, so none were recorded")
        return unavailable("other", logprobs["unavailable"])
    from clarity_chat.backends.llama_cpp import is_id, is_logprob

    for t in logprobs["tokens"]:
        numbers = [t["logprob"], *(lp for _, lp in t["top"])]
        ids = [t["id"], *(o for o, _ in t["top"])]
        if not (all(is_id(i) for i in ids) and all(is_logprob(n) for n in numbers)):
            raise ValueError(f"a token ID or log-probability out of range: {t['id']!r}")
    tokenizer = c.session.tokenizer
    assert tokenizer is not None
    reply = call["output_text"]
    ids = [t["id"] for t in logprobs["tokens"]]
    spans = reply_spans(tokenizer, ids, reply)
    tokens = []
    texts = token_texts(tokenizer, ids)
    for i, (t, text) in enumerate(zip(logprobs["tokens"], texts, strict=True)):
        tokens.append(
            {
                "index": i,
                "id": t["id"],
                "text": text,
                "start": spans[i][0] if spans else None,
                "end": spans[i][1] if spans else None,
                "logprob": t["logprob"],
                "top": [
                    {"id": o, "text": tokenizer.decode([o]), "logprob": lp} for o, lp in t["top"]
                ],
            }
        )
    ranked = sorted(range(len(tokens)), key=lambda i: tokens[i]["logprob"])[:LEAST_LIKELY]
    least = [tokens[i] for i in sorted(ranked)]
    return {
        "call_id": call["call_id"],
        "logprobs": logprobs,
        "tokens": tokens,
        "least_likely": least,
    }


def token_texts(tokenizer: Any, ids: list[int]) -> list[str]:
    """Each token's own text, special tokens included (an end token reads "</s>"). A
    character split across tokens (é in a byte-level vocabulary) belongs to the token that
    completes it, so the texts join up."""
    return [text for text, _ in _pieces(lambda i: tokenizer.decode(ids[: i + 1]), len(ids))]


def reply_spans(tokenizer: Any, ids: list[int], reply: str) -> list[tuple[int, int]] | None:
    """Each token's characters in the reply. The reply was decoded without special tokens
    (Transformers' output_text), so they're left out here too, and a token past the
    reply's end (a stop string) gets an empty span at its end. None when the decoder
    doesn't build the text up token by token, rather than wrong offsets."""

    def prefix(i: int) -> str:
        return tokenizer.tok.decode(
            ids[: i + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    pieces = _pieces(prefix, len(ids))
    if any(not stable for _, stable in pieces):
        return None
    spans, at = [], 0
    for text, _ in pieces:
        start = min(at, len(reply))
        at += len(text)
        spans.append((start, min(at, len(reply))))
    if "".join(text for text, _ in pieces)[: len(reply)] != reply:
        return None
    return spans


def _pieces(decode_prefix: Callable[[int], str], n: int) -> list[tuple[str, bool]]:
    """What each of n tokens adds to the decoded text, and whether the earlier text stayed
    as it was (a decoder can rewrite it, as some do with spaces)."""
    out, shown = [], ""
    for i in range(n):
        text = decode_prefix(i)
        if i < n - 1:
            text = text.rstrip("\ufffd")  # a character still incomplete
        if not text.startswith(shown):
            out.append(("", False))
            continue
        out.append((text[len(shown) :], True))
        shown = text
    return out


def _export(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    from clarity_chat.export import export_log

    if args not in ("", "inspect"):  # commands also come from the browser: no path
        raise ConfigError(
            "/export takes no path. /export inspect writes the conversation for Inspect, to "
            "logs/exports/ID.eval."
        )
    conversation = c.session.conversation
    assert conversation is not None
    if args == "inspect":  # in-process: inspect_ai leaves env, SIGINT and logging as they were
        from clarity_chat.export_inspect import export_chat

        return export_chat(c.session, conversation.log.path)
    return export_log(c.session, conversation.log.path)


def _settings(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    return {**settings_view(c.session), "sweep": strength_sweep(c.session)}


def _keep(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """This chat's strength written into its profile file; `check` writes nothing."""
    words = args.split()
    if words not in (["steering_scale"], ["steering_scale", "check"]):
        raise ConfigError(KEEP_USAGE)
    session = c.session
    conversation = session.conversation
    assert conversation is not None
    value = session.current_values()["steering_scale"]
    return keep(session.root, conversation.profile, session.defaults, value, write=len(words) == 1)


def _replay(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    call, rest = target(c, args)
    if rest:
        raise ConfigError("Usage: /replay [CALL_ID]")
    return {"replay": c.session.replay_current(c.cancel_event, call)}


def _new(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    return _start(c, new_profile(c), emit)


def new_profile(c: Commands) -> str:
    """The profile /new starts: this chat's profile file as it is today. The check's
    new-chat numbers count with it too."""
    conversation = c.session.conversation
    assert conversation is not None
    profile = conversation.profile
    if not conversation.resumed and profile.path.is_file():  # a file you named: a path works
        return str(profile.path)
    # A resumed conversation's profile path comes from its log, which is untrusted: reuse it
    # only inside the project, else start the logged name from profiles/ or local/profiles/.
    root = c.session.root.resolve()
    if profile.path.is_file() and profile.path.resolve().is_relative_to(root):
        return str(profile.path)
    return named_profile(c, profile.name)


def _profile(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    name = needs(args, "/profile NAME")
    return _start(c, name if c.paths else named_profile(c, name), emit)


def is_profile_name(name: str) -> bool:
    """A name, not a path: no folder, no leading dot, no `.toml`."""
    return not (
        Path(name).name != name or name.startswith(".") or name.endswith(".toml") or "\\" in name
    )


def named_profile(c: Commands, name: str) -> str:
    """A profile name's file in profiles/ or local/profiles/: never a path, and never a file
    in the working folder."""
    if not is_profile_name(name):
        raise ConfigError(
            "/profile takes a profile name from profiles/ or local/profiles/, not a path."
        )
    path = profile_path(c.session.root, name)
    if not path.is_file():
        raise ConfigError(f"Profile {name!r} not found in profiles/ or local/profiles/.")
    return str(path)


def _start(c: Commands, profile: str, emit: Emit) -> dict[str, Any]:
    before = waiting(c)
    old = c.session.conversation
    chosen = list(old.searching) if old is not None and old.searching_origin == "chat" else None
    emit({"event": "status", "status": "starting", "profile": Path(profile).stem})
    new = c.session.new_conversation(profile)
    emit({"event": "status", "status": "ready", "conversation_id": new.conversation_id})
    return {
        "conversation_id": new.conversation_id,
        "profile": new.profile.name,
        "model": new.profile.model,
        "mode": new.profile.mode,
        "warnings": [*(new.started_server or {}).get("warnings", []), *new.warnings],
        **dropped(c, before),
        **search_not_kept(chosen, new.searching),
    }


def search_not_kept(chosen: list[str] | None, now: list[str]) -> dict[str, str]:
    """The search list a chat chose with /search, when a new chat doesn't keep it, said as
    a dropped attachment is."""
    if chosen is None or chosen == now:
        return {}
    names = joined(chosen) if chosen else "none"
    searched = joined(now) if now else "no documents"
    return {"search_not_kept": SENTENCES["search_not_kept"].format(names=names, searched=searched)}


def waiting(c: Commands) -> list[dict[str, Any]]:
    return list(c.session.conversation.pending) if c.session.conversation else []


def dropped(c: Commands, before: list[dict[str, Any]]) -> dict[str, Any]:
    """For a start's result: the attachments waiting `before` it that aren't waiting now.
    A resume brings back a failed message's own, which aren't dropped."""
    now = c.session.conversation.pending if c.session.conversation else []
    gone = [a for a in before if a not in now]
    return {"dropped": summaries(gone)} if gone else {}


def model_state(c: Commands) -> str:
    """none, starting, ready or stopped: read from the backend when asked, so a restart by
    a replay, or a start that failed, can't leave it out of date."""
    if c.starting:
        return "starting"
    if c.session.conversation is None:  # a refused first start leaves a server object
        return "none"
    return "stopped" if c.session.backend.stopped else "ready"


def _state(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """Everything a page needs to draw itself, at any moment, mid-reply included: the
    conversation, the command running and the reply so far, and what's loaded."""
    from importlib.metadata import version

    from clarity_chat.logs import chat_summary, client_git

    session, conversation = c.session, c.session.conversation
    with c.progress:  # one consistent snapshot of what's running and how far it got
        running = (
            None
            if c.running is None
            else {
                "command": c.running,
                "args": c.running_args,
                **c.reply_k_of_n,
                **({"step": c.step} if c.running in ("steer", "track") else {}),
                **({"sweep": dict(c.sweep_place)} if c.sweep_place is not None else {}),
            }
        )
        reply_so_far, reply_end = "".join(c.streamed), c.streamed_end
        reply_parts = dict(c.streamed_parts) if c.streamed_parts is not None else None
        written = c.written  # the reply's turn, once logged (it joins the turns soon after)
        from_reply = c.sweep_place["from_reply"] if c.sweep_place is not None else None
        model = model_state(c)
        reading = {"name": c.reading} if c.reading is not None else None
    out: dict[str, Any] = {
        "running": running,
        "reply_so_far": reply_so_far,
        "reply_end": reply_end,
        "reply_parts": reply_parts,
        "model": model,
        "start": c.start,
        "clarity": {"version": version("clarity-chat"), **client_git()},
        "llama_cpp_commit": session.server_config.llama_cpp_commit,
        "model_name": session.model.display_name if session.model else None,
        "conversation_id": None,
        "mode": None,
        "priming": "",
        "log_id": None,
        "title": None,
        "profile": None,
        "head": None,
        "turns": [],
        "unanswered": None,
        "warnings": [],
        "resume_differ": None,
        "pending": [],
        "reading": reading,
        "searching": [],
        "searching_origin": None,
        "search_method": None,
        "budget": None,
        "min_similarity": None,
        "keep": None,
        "prefill": None,
    }
    if conversation is None:
        return out
    # While /sweep runs, the head moves to each reply it makes; the thread stays on the
    # reply it started from, as the chat will be when it ends.
    turns = session.history(conversation, at=from_reply)
    if written is not None and turns and turns[-1]["turn_id"] == written:
        # The reply is in the turns now (read after the snapshot, so it can't be in neither):
        # not also as the reply being written.
        out["reply_so_far"], out["reply_end"] = "", 0
    profile = conversation.profile
    return {
        **out,
        "conversation_id": conversation.conversation_id,
        "log_id": conversation.log.path.stem,  # what /resume takes
        "title": chat_summary(conversation.log.path)["title"],
        "profile": conversation.profile.name,
        "mode": conversation.profile.mode,  # the paperclip opens the picker in the press
        # The document's first piece, the profile's own (continuation mode only).
        "priming": profile.priming_text if profile.mode == "continuation" else "",
        "searching": session.searching(conversation),
        "searching_origin": conversation.searching_origin,
        "search_method": conversation.search_method,
        # One conversation for every field.
        "budget": dict(zip(("tokens", "origin"), session.budget(conversation), strict=True)),
        # Meaning search's minimum, as Search it says it.
        "min_similarity": conversation.search_values()["min_similarity"].to_json(),
        "head": conversation.head,
        "turns": turns,
        "unanswered": conversation.unanswered,
        "warnings": [
            *(conversation.started_server or {}).get("warnings", []),
            *conversation.warnings,
        ],
        "resume_differ": conversation.resume_differ,
        "pending": summaries(conversation.pending),
        "keep": kept(session.root, conversation.profile, session.defaults),  # for Save
        # The line above the message box, and its Clear: as /settings gives a setting.
        "prefill": setting_view(conversation, "prefill"),
    }


PAIRS_SAVE_HELP = "save the text on the next lines (Alt+Enter) as local/pairs/NAME.toml"
STEER_FROM_HELP = "the same from local/pairs/NAME.toml, or, if there's none, from this chat's reply"


def _help(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    rows = []
    for name, cmd in COMMANDS.items():
        rows.append({"usage": cmd.usage, "help": cmd.help})
        if name == "pairs":  # its save form takes text, so it has a line of its own
            rows.append({"usage": "/pairs save NAME", "help": PAIRS_SAVE_HELP})
        if name == "steer":  # its second form takes no description
            rows.append({"usage": "/steer NAME TARGET", "help": STEER_FROM_HELP})
    return {"commands": rows}


def _quit(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    pending = c.session.conversation.pending if c.session.conversation else []
    return {"quit": True, **({"dropped": summaries(pending)} if pending else {})}


def not_applied_now(backend: str, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """What the backend can't apply as the settings stand now, as the next call will report."""
    if backend != "transformers":
        return []
    from clarity_chat.backends.transformers_hf import not_applied

    return not_applied({name: s.value for name, s in settings.items()})


def _named(setting: Setting) -> dict[str, Any]:
    """A label set as /settings names it: its name, not its labels, and its origin."""
    return {"value": setting.value and setting.value["name"], "origin": setting.origin}


def label_set_view(session: Session) -> dict[str, Any]:
    """The chat's label set as /settings has it, from its own state, and the sets
    the file has now, or why it can't be read, for the page's buttons."""
    conversation = session.conversation
    assert conversation is not None
    in_force = conversation.label_set
    sets, problem = [], None
    if labels_file_present(session.root):  # no file is no problem: there's just no set
        try:
            sets = list(label_sets(session.root, "label_set"))
        except ConfigError as e:
            problem = str(e)
    return {
        **_named(in_force),
        "base": _named(conversation.label_base),
        "labels": in_force.value["labels"] if in_force.value else [],
        "sets": sets,
        "problem": problem,
    }


def earlier_reasoning_line(seen: str | dict[str, str], apostrophe: str = "'") -> str:
    """/settings' and Details' line for what the chat template does with earlier reasoning.
    The page passes "’" for Clarity's own words; a reason stays as the template wrote it."""
    a = apostrophe
    if isinstance(seen, dict):
        said = f"Clarity couldn{a}t tell ({seen['unknown']})"
    else:
        done = {"kept": "kept in", "dropped": "left out of"}[seen]
        said = f"{done} the prompt by this model{a}s chat template, in a plain chat"
    return f"Earlier replies{a} reasoning: {said}."


def setting_view(conversation: Conversation, name: str) -> dict[str, Any]:
    """A setting's value and origin, and a changed one's own value from the profile, to go
    back to."""
    s = conversation.settings[name]
    profile = conversation.profile.settings[name]
    return {**s.to_json(), **({"profile": profile.to_json()} if s.origin == "chat" else {})}


def settings_view(session: Session) -> dict[str, Any]:
    """Everything /settings shows, as data: each value with its origin."""
    conversation = session.conversation
    assert conversation is not None
    profile = conversation.profile
    last = conversation.last_call or {}
    started = session.backend.server_record or {}  # {} before a model runs
    backend_settings = last.get("backend_settings")
    if backend_settings is None:
        if session.backend.name == "transformers":
            from clarity_chat.backends.transformers_hf import NEUTRAL_CONFIG as neutral
        else:
            from clarity_chat.backends.llama_cpp import NEUTRAL_REQUEST as neutral

        backend_settings = {k: {"value": v, "origin": "backend"} for k, v in neutral.items()}
        if "eos_token_id" in started:  # Transformers: the end tokens, and where they came from
            backend_settings["eos_token_id"] = {
                "value": started["eos_token_id"],
                "origin": started.get("eos_token_id_from", "model"),
            }
    elif session.backend.name == "llama.cpp":  # an old log's fixed settings held n_probs
        backend_settings = {k: v for k, v in backend_settings.items() if k != "n_probs"}
    recommended = session.model_lock.get("recommended")
    model_file = (session.backend.server_record or {}).get("model_file") or {}
    banned = model_file.get("suppress_tokens")
    if banned:  # the running server's file bans these on every reply, whatever the last call holds
        ban = {"value": banned, "origin": "model file"}
        backend_settings = {**backend_settings, "suppress_tokens": ban}
        if recommended:  # so the model's suppress_tokens is applied, not "not applied"
            not_applied = recommended["not_applied"]
            not_applied = {k: v for k, v in not_applied.items() if k != "suppress_tokens"}
            recommended = {**recommended, "not_applied": not_applied}
    return {
        "profile": {"name": profile.name, "mode": profile.mode, "model": profile.model},
        "settings": {name: setting_view(conversation, name) for name in conversation.settings},
        "model_name": session.model.display_name if session.model else None,
        "backend": session.backend.name,
        "backend_settings": backend_settings,
        "eog_tokens": model_file.get("eog_tokens"),
        "recommended": recommended and {**recommended, "used": profile.use_recommended},
        "not_applied": not_applied_now(profile.backend, conversation.settings),
        # The search keys a chat can /set, each with the base it goes back to.
        "documents": {
            name: {**value.to_json(), "base": conversation.search_bases()[name].to_json()}
            for name, value in conversation.search_values().items()
        }
        if profile.mode == "chat"
        else None,
        # The size in use, the base its row's Back to returns to, and the size the running
        # model was trained on, as its start recorded it, which its row's presets stop at.
        "ctx_size": {
            **conversation.ctx_size.to_json(),
            "base": conversation.ctx_base.to_json(),
            "trained": started.get("n_ctx_train", started.get("max_position_embeddings")),
        },
        "label_set": label_set_view(session),
        "memory": memory_view(session),
        "stop": profile.stop,
        "stop_origin": profile.stop_origin,
        # The date a dated chat template writes, and whether the profile or the chat's start set it.
        "template_date": {
            "value": profile.date,
            "origin": "today" if profile.template_date == "today" else "profile",
        }
        if profile.writes_date and profile.date
        else None,
        # What the template does with an earlier reply's reasoning, on a thinking model.
        "earlier_reasoning": profile.earlier_reasoning,
        "steering": {
            "file": profile.steering.file,
            "sha256": profile.vector.sha256,
            "layers": profile.layers,
        }
        if profile.steering is not None and profile.vector is not None
        else None,
        "track": tracked(profile),
    }


def tracked(profile: Profile) -> list[dict[str, Any]] | None:
    """Each [[track]] vector, its blocks, and whether it was tried on new messages."""
    return [
        {"file": table.file, "sha256": vector.sha256, "layers": layers, "held_out": held}
        for table, (vector, layers), held in zip(
            profile.track, profile.tracked, profile.held_out, strict=True
        )
    ] or None


COMMANDS: dict[str, Command] = {
    "say": Command(
        "/say TEXT",
        "send a message (plain text without / does the same)",
        _say,
        cancellable=True,
    ),
    "prompt": Command(
        "/prompt [CALL_ID]",
        (
            "the exact prompt text of the last call (or the call named), its token IDs and "
            "count; a control character shows as ⟨U+001B⟩"
        ),
        _prompt,
        during_reply=True,  # reads last_call (set in one assignment) and calls by key
    ),
    "probs": Command(
        "/probs [CALL_ID]",
        "a reply's least likely tokens and the alternatives (needs logprobs on)",
        _probs,
    ),
    "settings": Command(
        "/settings",
        "every setting, its value and where it came from",
        _settings,
        during_reply=True,
    ),
    "set": Command(
        "/set NAME [VALUE]",
        "change a setting for this chat (no value: back to the profile's), or its label set "
        "with label_set NAME",
        _set,
    ),
    "regen": Command(
        "/regen [N | same]",
        "N more replies to your last message, each a new branch. N is 1 if left out, and the "
        "replies take the next seeds up. With same, your last message again, with the seeds "
        "its replies already used, under the current settings",
        _regen,
        cancellable=True,
    ),
    "sweep": Command(
        "/sweep NAME [VALUE …]",
        "your last message again at each value of one setting, with the same seeds, then "
        "back where you were. With no values, steering_scale tries 0, half the current "
        "strength, the current strength and 1.5 times it",
        _sweep,
        cancellable=True,
    ),
    "keep": Command(
        "/keep steering_scale [check]",
        "write this chat's strength into its profile in local/profiles/. The terminal shows "
        "the line that changes and asks first. With check, show it and write nothing",
        _keep,
    ),
    "edit": Command(
        "/edit [TEXT]",
        "replace your last message (prefilled to edit) and get a new reply",
        _edit,
        cancellable=True,
    ),
    "continue": Command(
        "/continue TEXT",
        "replace the current reply's answer with TEXT and let the model go on from it, as a "
        "new branch. In the terminal, /continue alone fills in the answer to edit",
        _continue,
        cancellable=True,
    ),
    "attach": Command(
        "/attach [PATH [pages|lines A-B] [check]]",
        "attach a file to your next message, whole or a range. With check, count it and "
        "attach nothing. With no arguments, list what's waiting",
        _attach,
        cancellable=True,  # /cancel stops the reading
    ),
    "detach": Command("/detach [N]", "remove waiting attachment N, or all of them", _detach),
    "search": Command(
        "/search [NAME … | none]",
        "the documents this chat searches for each message. With NAME …, search those from "
        "now on. With none, search nothing",
        _search,
    ),
    "try": Command(
        "/try TEXT",
        "what a message with TEXT would find in this chat's documents now, with no model call",
        _try,
    ),
    "documents": Command(
        "/documents [add PATH [NAME]]",
        "the documents Clarity can search. With add, add a file, replacing one of that name. "
        "The last word is NAME only when the whole isn't a file and the rest is",
        _documents,
        needs_conversation=False,
    ),
    "undo": Command(
        "/undo", "go back past the last exchange; your next message starts a branch", _undo
    ),
    "history": Command(
        "/history",
        "the conversation so far, on the current branch, with marks and notes",
        _history,
    ),
    "branches": Command(
        "/branches [all]",
        "where this conversation branches, with the turn IDs to /switch to (all: every end)",
        _branches,
    ),
    "compare": Command(
        "/compare [CALL_ID]",
        "the replies to your last message (or the call named's): what differs, where they part",
        _compare,
    ),
    "switch": Command(
        "/switch TURN_ID", "go to another branch: its newest reply (nothing is sent)", _switch
    ),
    "mark": Command(
        "/mark [CALL_ID] [LABEL]",
        "label the current reply, or the call named, with a word such as landed. With no "
        "label, it's marked interesting. A label outside the label set is still marked, with "
        "a warning",
        _annotate("mark"),
    ),
    "unmark": Command(
        "/unmark [CALL_ID] [LABEL]",
        "remove a reply's mark (name the label if it has several)",
        _annotate("unmark"),
    ),
    "note": Command(
        "/note [CALL_ID] TEXT",
        "add a note to the current reply or the call named (replaces its note)",
        _annotate("note"),
    ),
    "replay": Command(
        "/replay [CALL_ID]",
        "re-send the current reply's call (or the call named) and compare the output",
        _replay,
        cancellable=True,
    ),
    "export": Command(
        "/export [inspect]",
        "write this conversation for a notebook, to logs/exports/ID.jsonl, or with inspect "
        "for Inspect's viewer, to logs/exports/ID.eval",
        _export,
    ),
    "title": Command("/title TEXT", "name this conversation in the chat list", _title),
    "chats": Command(
        "/chats",
        "your conversations in logs/, newest first, with their titles",
        _chats,
        during_call=True,
        needs_conversation=False,
    ),
    "profiles": Command(
        "/profiles [check NAME]",
        "every profile you can start, its model and backend, and whether the model is fetched. "
        "With check NAME, what that profile sends before your first message",
        _profiles,
        during_call=True,
        during_reply=True,  # reads files and a tokenizer; changes no chat state
        needs_conversation=False,
    ),
    "pairs": Command(
        "/pairs [NAME [PROFILE]]",
        "the pairs files in local/pairs/. With NAME, check one. With PROFILE too, each prompt "
        "as that profile would send it",
        _pairs,
        needs_conversation=False,
        during_reply=True,  # reads files and a tokenizer; save writes one file, no chat state
    ),
    "vector": Command(
        "/vector make NAME PROFILE",
        "make a steering vector from a pairs file with a Transformers chat profile; it ends "
        "the open chat",
        _vector,
        needs_conversation=False,
        cancellable=True,
    ),
    "steer": Command(
        "/steer NAME DRAFTER TARGET",
        "then a description on the next lines. A model writes pairs, Clarity makes a vector "
        "and opens a steered chat",
        _steer,
        needs_conversation=False,
        cancellable=True,
    ),
    "track": Command(
        "/track NAME TARGET",
        "try the vector made from pairs NAME on new messages and open a chat that tracks it; "
        "it ends the open chat",
        _track,
        needs_conversation=False,
        cancellable=True,
    ),
    "resume": Command(
        "/resume ID",
        "continue a logged conversation (its ID from /chats) as it was logged; says what differs",
        _resume,
        needs_conversation=False,
    ),
    "new": Command("/new", "start a new conversation with the same profile", _new),
    "profile": Command(
        "/profile NAME",
        "start a new conversation with another profile",
        _profile,
        needs_conversation=False,
    ),
    "cancel": Command(
        "/cancel",
        "stop the reply being written, a /replay, a /sweep, an /attach's read, a /vector make, "
        "a /steer or a /track (Ctrl-C does this in the terminal)",
        _cancel,
        during_call=True,
        needs_conversation=False,
    ),
    "state": Command(
        "/state",
        "where things are: the conversation, the command running and its reply so far",
        _state,
        during_call=True,
        needs_conversation=False,
    ),
    "help": Command("/help", "this list", _help, needs_conversation=False),
    "quit": Command(
        "/quit", "stop the server and exit (also Ctrl-D)", _quit, needs_conversation=False
    ),
}


def format_added(result: dict[str, Any]) -> str:
    manifest = result["added"]
    folder = result["written"][0].rsplit("/", 1)[0]
    *rest, last = (path.rsplit("/", 1)[1] for path in result["written"])
    done = "replaced" if result["replaced"] else "wrote"
    return (  # the point first
        f"Clarity {done} {folder}/: {', '.join(rest)} and {last} "
        f"({counted(manifest['parts'], 'part')}, {manifest['titled']:,} with a title)."
    )
