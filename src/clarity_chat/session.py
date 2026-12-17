"""Conversations, turns and calls.

A conversation is a tree of turns (each turn records its parent and origin); `head` is
the turn the next message continues from, so regenerating or editing adds a branch and
never overwrites. A call renders the path from the root to a user turn, tokenizes it,
checks it fits the context, sends the token IDs to the backend, and writes one `call`
record, whether it succeeded, failed or was cancelled.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import jinja2

from clarity_chat import steering, thinking
from clarity_chat import track as tracking
from clarity_chat.backends import (
    MODEL_ERRORS,
    READS_THE_FILE,
    Backend,
    BackendError,
    Result,
    changed_under_server,
    start_args,
    typed,
)
from clarity_chat.documents import (
    EMBEDDER_MODEL,
    SENTENCES,
    TURN_FIELDS,
    Attached,
    Document,
    DocumentRefused,
    Embedder,
    EmbedderFailed,
    Fit,
    Loaded,
    PartTooLong,
    Room,
    SearchRefused,
    Stale,
    TooLong,
    Unreadable,
    added_ranges,
    attached_in,
    checked_attachments,
    checked_library_name,
    content,
    control_token_problem,
    counted,
    covers_whole,
    fill,
    fit,
    found_in,
    framing_of,
    library_manifest,
    library_parts,
    library_parts_stamp,
    library_state,
    load_document,
    meaning_search,
    message_content,
    more_than,
    piece,
    scan,
    search_documents,
    start_that_fits,
    summaries,
    vectors_for,
    with_text,
)
from clarity_chat.logs import LogFile, client_git, machine, new_id, read_records, unreadable
from clarity_chat.models import (
    GENERATION_CONFIG_SETTINGS,
    check_weights_quick,
    lock_entry,
    no_bf16_weights,
    no_llama_cpp,
    on_earlier_file,
    read_lock,
    recheck_weights,
    source_weights,
)
from clarity_chat.profiles import (
    BUDGET,
    CHAT_KEYS,
    MIN_SIMILARITY,
    SAFETENSORS_ROUTE,
    SEARCH_METHOD,
    SEED_MAX,
    SETTING_NAMES,
    ConfigError,
    ModelEntry,
    NotFetched,
    Profile,
    ServerConfig,
    Setting,
    _track,
    as_listed,
    check_backend_settings,
    check_chat_setting,
    check_ctx_size,
    check_label_snapshot,
    check_prefill,
    check_prefill_stop,
    check_samplers,
    check_server_flags,
    check_setting,
    fetch_hint,
    is_date,
    joined,
    label_in_set,
    label_set_snapshot,
    library_name_problem,
    load_defaults,
    load_models,
    load_profile,
    load_server_config,
    model_files,
    named_twice,
    parse_setting,
    profile_path,
    resolve_settings,
    shown,
    steering_path,
    written,
)
from clarity_chat.render import (
    Prompt,
    TemplateClock,
    Tokenizer,
    bos_decision,
    build_prompt,
    chat_template_source,
    earlier_reasoning,
    library_versions,
    message_spans,
    prompt_text,
    render_chat,
    undated,
    unread_kwargs,
)
from clarity_chat.replay import (
    REPLAY_NEEDS,
    REPLAY_STOPPED,
    compare_output,
    deep_diff,
    environment_diff,
    facts_from_call,
    find_call,
    first_difference,
    model_for_call,
    no_model_for_call,
    not_recorded,
    unexplained,
)
from clarity_chat.resume import label_set_file, rebuild, settings_diff, what_differs

CONTEXT_WARN_FRACTION = 0.8
# The send's sentence for control tokens in your message or an attachment, which names them:
# the facts line and the terminal then leave out the flag's shorter words for the same thing.
READ_AS_ONE_TOKEN = "the tokenizer reads each of these as a single token, not as text"
NOTHING_TO_CONTINUE = "There's nothing to continue yet. Type the start of the document."
# A reply with reasoning and no answer: why there's none, by whether it hit the token limit.
NO_ANSWER = (
    "The reply ended without an answer.",
    "The reply stopped at the token limit before its answer began. Raise max_tokens to leave "
    "room for one.",
)
# Each piece of a reply as it streams, and its part: `reasoning` or `answer` on a model with
# a thinking format, else None.
OnText = Callable[[str, str | None], None]


def reasoning_fields(turn: Turn, call: dict[str, Any]) -> dict[str, Any]:
    """A reply's reasoning, if it has some, with its own token count (not the markers'), and
    its call's stop type, which says why a reply with reasoning has no answer."""
    if turn.reasoning is None:
        return {}
    spans = [s["tokens"] for s in call.get("output_spans") or [] if s["kind"] == thinking.REASONING]
    tokens = sum(end - start for start, end in spans)
    return {
        "reasoning": turn.reasoning,
        "reasoning_tokens": tokens,
        "stop_type": call.get("stop_type"),
    }


def prefilled_fields(call: dict[str, Any]) -> dict[str, Any]:
    """How many of a prefilled reply's characters you supplied, in its answer and in its
    reasoning (`prefill_parts`), so a page can set them apart: counted as the turn joins
    them (`thinking.parts`), a blank line between two reasoning messages. {} with no
    prefill."""
    given = call.get("prefill_parts")
    if not given:
        return {}
    answer, reasoning = thinking.parts(given, call.get("thinking_format", ""))
    return {"prefilled": {"answer": len(answer), "reasoning": len(reasoning or "")}}


def prefill_ids(call: dict[str, Any], tokenizer: Tokenizer | None) -> list[int]:
    """The prompt IDs a call's prefill became, from its last `prefill` message span; where the
    messages couldn't be placed, the prefill tokenized alone. [] with no prefill."""
    prefill = thinking.prefill_of(call)
    if not prefill:
        return []
    spans = call.get("message_spans")
    places = (
        [s["tokens"] for s in spans if s.get("kind") == "prefill"]
        if isinstance(spans, list)
        else []
    )
    if places:
        return call["prompt_ids"][slice(*places[-1])]
    assert tokenizer is not None
    return thinking.prefill_tokens(tokenizer, prefill)[0]


def tracked_reading(conversation: Conversation, turn: Turn) -> Any:
    """A reply's reading, if its call tracked a vector (`track.summary`)."""
    call = conversation.calls.get(turn.call_id or "")
    return tracking.summary(call) if call and turn.role == "assistant" else None


def reply_format(tokenizer: Tokenizer, chat: bool, call: dict[str, Any]) -> thinking.Format | None:
    """The reply's thinking format, in chat mode only: the tokenizer's, and for think tags
    whether this call's prompt left a block open (`thinking.call_format`). A text-mode reply
    continues the document, so it stays whole, and the control-token check flags markers."""
    return thinking.call_format(tokenizer, call) if chat else None


def streamer(
    on_text: OnText, tokenizer: Tokenizer, backend: Backend, chat: bool, call: dict[str, Any]
) -> tuple[Callable[[str, list[int]], None], Callable[[], None]]:
    """What the backend streams to, and what to call when it's done: with a thinking format
    (`reply_format`), each piece goes to `on_text` by its IDs' part (`thinking.Stream`). A
    prefill is the reply's start, so it goes first, with the first piece."""
    fmt, prefill = reply_format(tokenizer, chat, call), thinking.prefill_of(call)
    kind = thinking.TagStream if fmt and fmt.name == thinking.THINK_TAGS else thinking.Stream
    stream = kind(fmt, tokenizer, backend.texts_by_id, prefill) if fmt else None
    lead = [(None, prefill)] if prefill and not stream else []

    def show(pairs: Iterable[tuple[str | None, str]]) -> None:
        for part, text in pairs:
            if text:
                on_text(text, part)

    def feed(text: str, ids: list[int]) -> None:
        show(stream.feed(text, ids) if stream else [*lead, (None, text)])
        lead.clear()

    def finish() -> None:
        show(stream.finish() if stream else lead)
        lead.clear()

    return feed, finish


class ContextError(Exception):
    """The prompt plus max_tokens doesn't fit the context; nothing was sent."""


class DoesntFit(DocumentRefused):
    """An attachment that doesn't fit the free context. `start`: for a whole file, the
    largest k whose units 1 to k fit, or None if not even the first does."""

    def __init__(self, sentence: str, start: int | None = None, roomy: int | None = None) -> None:
        super().__init__(sentence)
        self.start = start
        self.roomy = roomy  # the largest start that still leaves max_tokens: the sheet's


class HEAD:
    """Room's default: count after the conversation's head."""


class CancelledBeforeReply(BackendError):
    """The call was cancelled before its first token: logged like a failed call, no reply."""


def model_config(weights: Path) -> dict[str, Any]:
    """A Transformers model's config.json, from its weights folder."""
    try:
        config = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        raise ConfigError(f"Can't read {weights / 'config.json'}: {e}") from e
    if not isinstance(config, dict):
        raise ConfigError(f"{weights / 'config.json'} isn't a JSON object.")
    return config


def room_left(n_ctx: int, n_prompt: int, max_tokens: int) -> int:
    """How many more prompt tokens fit; a call is allowed only at 0 or more.

    With context shift off, llama-server returns at most n_ctx - n_prompt tokens and marks
    the reply truncated once prompt + generated reaches n_ctx, even when that last token was
    also the max_tokens-th. So a call needs n_prompt + max_tokens < n_ctx; then the server
    never marks it truncated. A live test checks both sides of the boundary."""
    return n_ctx - n_prompt - max_tokens - 1


@dataclass
class Turn:
    turn_id: str
    parent_id: str | None
    role: str  # user | assistant
    origin: str  # user | model | edit | priming
    text: str
    call_id: str | None = None
    seed: int | None = None
    regen_of: str | None = None  # a regenerated reply: the call ID of the first reply
    edit_of: str | None = None  # an edited message: the user turn it replaces
    attachments: list[dict[str, Any]] = field(default_factory=list)  # a user turn's
    framing: str | None = None
    framing_origin: str | None = None
    placement: str | None = None
    found: dict[str, Any] | None = None  # a searched message's
    reasoning: str | None = None  # a reply's reasoning, on a model with a thinking format
    continues: str | None = None  # a reply /continue made: the reply whose answer it edits

    @property
    def content(self) -> str:
        """The message as the model gets it: with its block, if any."""
        return message_content(self.text, self.attached_fields())

    def attached_fields(self) -> dict[str, Any]:
        """The turn record's block fields: only for a turn with attachments or a search."""
        if not self.attachments and self.found is None:
            return {}
        fields = {name: getattr(self, name) for name in TURN_FIELDS}
        return {**fields, "found": self.found} if self.found is not None else fields


@dataclass(frozen=True)
class NewChat:
    """What /new would start on, for the check's new-chat numbers:
    today's profile file, its tokenizers, and the context the new chat gets."""

    profile: Profile
    tokenizer: Tokenizer
    template: Tokenizer
    n_ctx: int
    key: str  # what the counts depend on, for the check's cache


@dataclass(frozen=True)
class Counts:
    """A check's counts that don't depend on the range asked for, kept for the next check."""

    before: int  # the prompt's tokens with what's waiting
    whole: Fit
    new_chat: Fit | None  # None: the profile /new would start can't be read
    start: tuple[int, Fit] | None  # the start that fits
    roomy: tuple[int, Fit] | None  # the start that still leaves max_tokens


@dataclass
class Prepared:
    """A profile with everything it needs, checked, before the model starts."""

    profile: Profile
    model: ModelEntry
    lock: dict[str, Any]
    weights: Path
    tokenizer: Tokenizer
    template_tokenizer: Tokenizer
    template: dict[str, Any] | None
    unread_kwargs: list[str] = field(default_factory=list)  # template_kwargs it never reads
    rechecked: str | None = None  # the weights' changed time, checked again
    label_set: Setting | None = None  # a batch run's, read once before any model loads


@dataclass
class CallOutcome:
    record: dict[str, Any]
    result: Result | None
    turn: Turn | None
    warnings: list[str] = field(default_factory=list)


NO_SET = Setting(None, "default")  # a chat with no label set


@dataclass
class Conversation:
    conversation_id: str
    profile: Profile
    log: LogFile
    ctx_size: Setting  # the context size it runs at
    ctx_base: Setting  # what `/set ctx_size` goes back to
    # The label set in force, a snapshot as logged or None, and what `/set label_set` goes
    # back to: the set the chat started with
    label_set: Setting = NO_SET
    label_base: Setting = NO_SET
    turns: dict[str, Turn] = field(default_factory=dict)
    head: str | None = None
    run: dict[str, Any] | None = None  # set for a batch run's conversations
    started_server: dict[str, Any] | None = None  # the server_start, if this one started it
    last_call: dict[str, Any] | None = None  # the call of the reply at head (for /prompt)
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)  # call records by ID
    warnings: list[str] = field(default_factory=list)  # shown when it starts, and logged
    # A restart's (a new size or strength), shown with the next reply and logged in its call
    start_warnings: list[str] = field(default_factory=list)
    chat_settings: dict[str, Any] = field(default_factory=dict)  # set with /set
    resumed: bool = False  # rebuilt from its log: /switch checks the prompt renders the same
    # What differs today, from the resume record (what_differs), until the next call.
    resume_differ: dict[str, Any] | None = None
    unanswered: dict[str, Any] | None = None  # your last message, if its call failed
    # The model's recommended values the settings came from, as logged; None for a new
    # conversation, whose calls log today's models.lock.
    logged_recommended: dict[str, Any] | None = None
    pending: list[dict[str, Any]] = field(default_factory=list)  # attachments waiting
    # The documents a message's search reads: the profile's list until /search
    # changes it ("chat"), logged as `search` records and resumed.
    searching: list[str] = field(default_factory=list)
    searching_origin: str = "profile"
    # A resumed chat's last searched message's method: its base when the
    # logged profile names none and the chat never set one.
    searched_method: str | None = None

    @property
    def settings(self) -> dict[str, Setting]:
        """The profile's settings, with this conversation's /set values over them. The
        search keys and ctx_size aren't settings of a call: search_values and ctx_size have
        them."""
        chat = {n: Setting(v, "chat") for n, v in self.chat_settings.items() if n in SETTING_NAMES}
        return {**self.profile.settings, **chat}

    def search_bases(self) -> dict[str, Setting]:
        """What each search key goes back to with `/set NAME`."""
        return search_bases(self.profile, self.searched_method)

    def search_values(self) -> dict[str, Setting]:
        """Each search key's value for this chat's next message: its /set value, else its
        base."""
        chat = {n: Setting(v, "chat") for n, v in self.chat_settings.items() if n in CHAT_KEYS}
        return {**self.search_bases(), **chat}

    @property
    def search_method(self) -> str:
        return self.search_values()["search_method"].value

    def path_to(self, turn_id: str | None) -> list[Turn]:
        """Turns from the root to `turn_id`, in order."""
        path = []
        while turn_id is not None:
            turn = self.turns[turn_id]
            path.append(turn)
            turn_id = turn.parent_id
        return path[::-1]

    def add_turn(
        self,
        role: str,
        origin: str,
        text: str,
        parent_id: str | None,
        turn_id: str | None = None,
        **extra: Any,
    ) -> Turn:
        turn = Turn(turn_id or new_id("turn"), parent_id, role, origin, text, **extra)
        self.turns[turn.turn_id] = turn
        self.log.append(
            {
                "type": "turn",
                "conversation_id": self.conversation_id,
                "turn_id": turn.turn_id,
                "parent_id": parent_id,
                "role": role,
                "origin": origin,
                "text": text,
                **({"reasoning": turn.reasoning} if turn.reasoning is not None else {}),
                "call_id": turn.call_id,
                **{
                    k: v
                    for k, v in extra.items()
                    if k in ("regen_of", "edit_of", "continues") and v
                },
                **turn.attached_fields(),
            }
        )
        return turn

    def replies_to(self, user_turn_id: str) -> list[Turn]:
        """The model's replies to a user turn, oldest first: the first, then regenerations."""
        # A copy: /settings reads this during a reply, while the worker thread adds turns.
        turns = list(self.turns.values())
        return [t for t in turns if t.parent_id == user_turn_id and t.role == "assistant"]

    def move_head(self, turn_id: str | None, reason: str, **extra: Any) -> Turn | None:
        """Move `head` where a new reply doesn't: `undo`, `switch` or a `failed` call. Logged
        as a `head` record (with `extra` fields), so a resumed conversation continues from
        the same place."""
        self.head = turn_id
        head = self.turns.get(turn_id) if turn_id else None
        self.last_call = self.calls.get(head.call_id or "") if head else None
        self.log.append(
            {
                "type": "head",
                "conversation_id": self.conversation_id,
                "turn_id": turn_id,
                "reason": reason,
                **extra,
            }
        )
        return head

    def newest_replies(self) -> dict[str, Turn]:
        """For each turn, the most recent reply on the branch that starts there (itself
        included). One pass over the replies, oldest first, so newer ones win."""
        newest: dict[str, Turn] = {}
        for turn in self.turns.values():
            if turn.role == "assistant":
                for on_path in self.path_to(turn.turn_id):
                    newest[on_path.turn_id] = turn
        return newest

    def forks(self) -> list[dict[str, Any]]:
        """Each place on the path to `head` where the conversation branches (or, at `head`
        itself, continues: a branch you went back from with /undo). Options without a
        reply (a message whose call failed) are left out."""
        on_path = [t.turn_id for t in self.path_to(self.head)]
        newest = self.newest_replies()
        out = []
        for at in [None, *on_path]:
            options = [
                {
                    "turn_id": t.turn_id,
                    "role": t.role,
                    "text": t.text,
                    "current": t.turn_id in on_path,
                    "goes_to": newest[t.turn_id].turn_id,
                }
                for t in self.turns.values()
                if t.parent_id == at and t.turn_id in newest
            ]
            if len(options) > 1 or (options and at == self.head):
                turn = self.turns[at] if at else None
                out.append(
                    {
                        "at": at,
                        "at_role": turn.role if turn else None,
                        "at_text": turn.text if turn else None,
                        "options": options,
                    }
                )
        return out

    def branch_ends(self, notes: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
        """Every branch end (a reply with no newer reply after it), newest first, and every
        marked reply, newest mark first. `notes`: marks_and_notes of the log. Each says
        where its branch left the rest: `from`, the deepest fork on its path."""
        newest = self.newest_replies()
        order = {turn_id: i for i, turn_id in enumerate(self.turns)}
        current_end = newest.get(self.head) if self.head else None
        on_head_path = {t.turn_id for t in self.path_to(self.head)}
        children: dict[str | None, list[Turn]] = {}  # built once: forks are looked up often
        for t in self.turns.values():
            if t.turn_id in newest:  # as forks() does: a message with no reply isn't a branch
                children.setdefault(t.parent_id, []).append(t)

        def came_from(turn: Turn) -> tuple[dict[str, Any] | None, Turn | None]:
            """The deepest fork above `turn` (or at it), and the reply that fork made."""
            path = self.path_to(turn.turn_id)
            for i in range(len(path) - 1, -1, -1):
                here = path[i]
                siblings = children.get(here.parent_id, [])
                if len(siblings) > 1:
                    reply = here if here.role == "assistant" else path[i + 1]
                    return {
                        "kind": "reply" if here.role == "assistant" else "edit",
                        "k": siblings.index(here) + 1,
                        "n": len(siblings),
                        "seed": reply.seed,
                    }, reply
            return None, None

        def marks(turn_id: str) -> list[dict[str, Any]]:
            found = notes.get(turn_id, {}).get("marks", [])
            return [{"mark_id": m.get("mark_id"), "label": m["label"]} for m in found]

        ends = []
        for turn in sorted(self.turns.values(), key=lambda t: -order[t.turn_id]):
            if turn.role != "assistant" or newest.get(turn.turn_id) is not turn:
                continue
            path = [t for t in self.path_to(turn.turn_id) if t.origin != "priming"]
            source, reply = came_from(turn)
            settings = (self.calls.get(turn.call_id or "") or {}).get("settings", {})
            ends.append(
                {
                    "turn_id": turn.turn_id,
                    "call_id": turn.call_id,
                    "text": turn.text,
                    "turns": len(path),
                    "marked": sum(bool(marks(t.turn_id)) for t in path),
                    "seed": turn.seed,
                    "steering_scale": settings.get("steering_scale", {}).get("value"),
                    "from": source,
                    "continued": source is not None and reply is not turn,
                    "current": turn is current_end,
                }
            )
        marked = []
        newest_mark = {  # the time of each reply's newest current mark, as logged
            t: max(m.get("time", "") for m in n["marks"]) for t, n in notes.items() if n["marks"]
        }
        for turn_id in sorted(newest_mark, key=newest_mark.__getitem__, reverse=True):
            if turn_id not in self.turns:
                continue
            turn = self.turns[turn_id]
            marked.append(
                {
                    "turn_id": turn_id,
                    "call_id": turn.call_id,
                    "text": turn.text,
                    "marks": marks(turn_id),
                    "notes": [  # as /history gives them: older logs can hold several
                        {"note_id": n.get("note_id"), "text": n["text"]}
                        for n in notes[turn_id].get("notes", [])
                    ],
                    "from": came_from(turn)[0],
                    "current": turn_id in on_head_path,
                }
            )
        return {"head": self.head, "ends": ends, "marked": marked}

    def current_reply(self, action: str) -> Turn:
        """The reply at `head`; an error naming `action` if there isn't one."""
        turn = self.turns.get(self.head) if self.head else None
        if turn is None or turn.role != "assistant":
            raise ConfigError(f"No reply to {action} yet.")
        return turn


def gone_vector(profile: Profile, table: str, file: str, resumed: bool) -> str:
    """The refusal for a [steering] or [[track]] vector that isn't there, with the way on: a
    resumed chat needs it back, and a new one can also drop its table. A [steering] table
    goes with its steering_scale, which a profile without one refuses."""
    if resumed:
        return (
            f"This chat's {table} table reads {file}, which doesn't exist. Put the file back "
            "to resume the chat."
        )
    if table == "[steering]":
        drop, without = "the [steering] table and its steering_scale", "unsteered"
    else:
        drop, without = "the table", "without tracking it"
    return (
        f"{profile.name}'s {table} table reads {file}, which doesn't exist. Put the file back, "
        f"or take {drop} out of {profile.path} to chat {without}."
    )


def start_key(backend: str, steer: steering.Steering | None) -> tuple | None:
    """The steering a start is made with: llama.cpp's start carries the vector and its
    strength; Transformers applies them per call, so its start has none."""
    return steering.start_key(steer) if backend == "llama.cpp" else None


def log_setting(conversation: Conversation, name: str) -> dict[str, Any]:
    """A /set's `settings` record: the setting's chat value now (None: the profile's) and
    every /set value, which a resume takes."""
    chat = conversation.chat_settings
    return conversation.log.append(
        {
            "type": "settings",
            "conversation_id": conversation.conversation_id,
            "name": name,
            "value": chat.get(name),
            "chat_settings": chat,
        }
    )


# The made-up chats the start renders to see whether the template writes the date: one
# message, and a longer chat, for a template that asks only once a chat has gone on.
DATE_PROBES = [[("user", "Hi")], [("user", "Hi"), ("assistant", "Hello.")] * 2 + [("user", "Hi")]]


class Session:
    """The client's state: config, the backend, and the current conversation."""

    def __init__(
        self,
        root: Path,
        backend: Backend | None = None,
        logs_dir: Path | None = None,
        tokenizer_loader: Callable[[str, str], Tokenizer] = Tokenizer.from_hub,
        on_server: Callable[..., None] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        """`on_server` hears each llama-server's port, PID and key when it starts, and None
        when it stops (the instance lock keeps them, to clean up after a crash); the
        embedder's come with a second argument, "embedder"."""
        self.root = root
        self.on_server = on_server
        self.on_record: Callable[[dict[str, Any]], None] | None = None  # every record logged
        self.defaults = load_defaults(root)
        self.models = load_models(root)
        self.server_config: ServerConfig = load_server_config(root)
        self.logs_dir = logs_dir or root / "logs"
        self.tokenizer_loader = tokenizer_loader
        # An injected backend (tests) serves every profile; otherwise one per backend name
        # and device, made when a profile first needs it. Only one chat model is ever loaded
        # (meaning search's embedder runs beside it: Session.embedder).
        self.fixed_backend = backend
        self.backends: dict[tuple[str, str | None], Backend] = {}
        self.backend = backend or self.backend_for("llama.cpp", None)
        self.conversation: Conversation | None = None
        self._checked: tuple[tuple, Counts] | None = None  # the last check's counts
        # /state's parts reads, by build ID and parts.jsonl's size and time
        self._parts_checked: dict[tuple, DocumentRefused | None] = {}
        self.model: ModelEntry | None = None
        self.model_lock: dict[str, Any] = {}
        self.tokenizer: Tokenizer | None = None
        self.template_tokenizer: Tokenizer | None = None
        self.template: dict[str, Any] | None = None
        self.weights: Path | None = None  # what the current model was started from
        self._tokenizers: dict[tuple[str, str], Tokenizer] = {}
        self._embedder = embedder
        self.on_building: Callable[[str, int, int], None] | None = None
        self.on_notice: Callable[[str], None] | None = None  # the embedder's changed-time line
        self.last_closest: float | None = None  # the last meaning search's best similarity

    # --- setup ----------------------------------------------------------------------------

    def load_profile(self, name: str) -> Profile:
        return load_profile(self.root, name, self.defaults)

    def backend_for(self, name: str, device: str | None) -> Backend:
        if self.fixed_backend is not None:
            return self.fixed_backend
        if (name, device) not in self.backends:
            if name == "transformers":
                from clarity_chat.backends.transformers_hf import TransformersBackend

                assert device is not None
                backend: Backend = TransformersBackend(device, self.server_config.ctx_size)
            else:
                from clarity_chat.backends.llama_cpp import LlamaCppBackend

                backend = LlamaCppBackend(self.server_config, self.logs_dir, self.on_server)
            self.backends[name, device] = backend
        return self.backends[name, device]

    def use_server_flags(self, flags: dict[str, Any]) -> None:
        """Start llama-server with these flags instead of server.toml's (replay --logged-flags)."""
        import dataclasses

        from clarity_chat.backends.llama_cpp import LlamaCppBackend

        check_server_flags(flags, "the logged server_start's flags")
        self.close()
        self.server_config = dataclasses.replace(self.server_config, flags=flags)
        backend = LlamaCppBackend(self.server_config, self.logs_dir, self.on_server)
        self.backends["llama.cpp", None] = self.backend = backend

    def use_backend(self, name: str, device: str | None) -> Backend:
        """Make a backend the active one, closing the other first (one chat model in memory)."""
        backend = self.backend_for(name, device)
        if backend is not self.backend:
            self.backend.close()
            self.backend = backend
        return backend

    def embedder(self) -> Embedder:
        """bge-m3's server, made on a meaning search's first need, stopped when a chat that
        doesn't search by meaning starts, and at close; its first vector starts it."""
        if self._embedder is None:
            on_server = self.on_server  # recorded as "embedder", beside the chat's server
            self._embedder = Embedder(
                self.root,
                self.server_config,
                self.logs_dir,
                self.load_tokenizer,
                (lambda info: on_server(info, "embedder")) if on_server else None,
            )
        return self._embedder

    def _free_embedder(self, method: str) -> None:
        """Before a chat that doesn't search by meaning starts its model (a new chat or a
        resume), stop the embedder, so its memory is free for the chat server: the memory
        refusal's way out works in a running session. Its next need
        starts it again, and the vectors are cached."""
        if method != "meaning" and self._embedder is not None:
            self._embedder.close()

    def load_tokenizer(self, repo: str, revision: str) -> Tokenizer:
        if (repo, revision) not in self._tokenizers:
            self._tokenizers[repo, revision] = self.tokenizer_loader(repo, revision)
        return self._tokenizers[repo, revision]

    def tokenizers_for(self, profile: Profile, model: ModelEntry) -> tuple[Tokenizer, Tokenizer]:
        """The model's tokenizer, which always tokenizes, and the tokenizer whose chat
        template renders chat mode (the profile's template_repo, else the model's)."""
        tokenizer = self.load_tokenizer(model.tokenizer_repo, model.tokenizer_revision)
        if profile.mode == "chat" and profile.template_repo and profile.template_revision:
            return tokenizer, self.load_tokenizer(profile.template_repo, profile.template_revision)
        return tokenizer, tokenizer

    def profile_for(
        self,
        profile_name: str,
        logged: dict[str, Any] | None = None,
        loads: bool = True,
        logged_settings: Collection[str] | None = None,
    ) -> tuple[Profile, ModelEntry, dict[str, Any]]:
        """A profile with its settings resolved, its model entry and lock entry: what a new
        chat's numbers need, short of the weights. `loads=False` skips the memory check a
        start makes, for a caller that neither loads a model nor stands for one that would
        (`document try`). new_chat and /pairs keep the check: /new and a make would refuse.
        `logged_settings` (a resume whose calls logged the recommended values): the settings
        its log holds. A use_recommended profile then needs the lock's recommended values
        only for a setting the log lacks."""
        profile = load_profile(self.root, profile_name, self.defaults, logged)
        if profile.model not in self.models:
            raise ConfigError(
                f"Profile {profile.name}: model {profile.model!r} isn't in models.toml or "
                "local/models.toml."
            )
        if profile.model == EMBEDDER_MODEL:  # its pickle would load unhashed
            raise ConfigError("bge-m3 is meaning search's model; a profile can't chat with it.")
        model = self.models[profile.model]
        if model.route == SAFETENSORS_ROUTE and profile.backend != "transformers":
            raise ConfigError(no_llama_cpp(profile.name, model.name))  # before "not fetched"
        if profile.backend == "transformers" and (why := no_bf16_weights(model)):
            raise ConfigError(f"Profile {profile.name}: {why}")  # as /profiles says it
        from clarity_chat.steer import memory_refusal_for

        if loads and (refusal := memory_refusal_for(self.root, profile)):
            raise ConfigError(refusal)  # before "not fetched": nobody fetches to be refused
        entry = lock_entry(self.root, model)
        if profile.use_recommended:
            recommended = entry.get("recommended")
            # A setting the profile doesn't set and the log (if any) lacks: the recommended
            # values may give it, so it can't be known without them. They give only the
            # settings generation_config.json has; the rest come from the defaults either way.
            known = set(profile.raw_settings) | set(logged_settings or ())
            recommends = set(GENERATION_CONFIG_SETTINGS.values())
            unknown = [n for n in SETTING_NAMES if n in recommends and n not in known]
            if recommended is None and (logged_settings is None or unknown):
                lacks = (
                    f", and this chat's log has no value for {joined(unknown)}"
                    if logged_settings is not None
                    else ""
                )
                raise ConfigError(
                    f"{model_files(self.root, model.name)[1]} has no recommended settings for "
                    f"{model.name}{lacks}. {fetch_hint(model.name)}"
                )
            profile.settings = resolve_settings(
                profile.raw_settings,
                self.defaults,
                str(profile.path),
                recommended["values"] if recommended else None,
            )
        return profile, model, entry

    def prepare(
        self,
        profile_name: str,
        logged: dict[str, Any] | None = None,
        recheck: bool = False,
        steered: bool = True,
        refuse_undated: bool = True,
        logged_settings: Collection[str] | None = None,
    ) -> Prepared:
        """Load a profile and everything it needs short of starting the model: its model
        entry and lock, the weights (size and time only), tokenizers and chat template.
        `logged`: a log's `profile` field, to use the profile as it was logged. `recheck`
        (a new chat, a resume): a GGUF whose time alone changed is hashed.
        `steered=False` (vector make) leaves its [steering] vector unread and unapplied, and
        its [[track]] vectors unread.
        A chat template that writes the date with no template_date to give it is refused,
        unless `refuse_undated` is False (a log's profile, which may predate the key).
        `logged_settings`: as profile_for's."""
        profile, model, entry = self.profile_for(
            profile_name, logged, logged_settings=logged_settings
        )
        rechecked = None
        if recheck and profile.backend != "transformers":
            weights, rechecked = recheck_weights(self.root, entry, "The model file's")
        else:
            weights = self.weights_for(profile.backend, entry)
        if steered and profile.steering is not None:
            file = profile.steering.file
            if not (self.root / file).exists():
                raise ConfigError(gone_vector(profile, "[steering]", file, logged is not None))
            vector, profile.layers = self.load_vector(
                file, profile.steering.sha256, profile.steering.layers, weights, profile.backend
            )
            made_on = steering.made_on(self.root, file, vector.sha256)  # for the call records
            profile.vector = replace(vector, made_on=made_on)
            if profile.backend == "llama.cpp":
                scale = profile.settings["steering_scale"].value
                steering.check_float32(profile.vector, profile.layers, scale)
        if steered:  # each [[track]] vector, checked as a steering vector is
            for t in profile.track:
                if not (self.root / t.file).exists():
                    raise ConfigError(gone_vector(profile, "[[track]]", t.file, logged is not None))
            profile.tracked = [
                self.load_vector(t.file, t.sha256, t.layers, weights, profile.backend)
                for t in profile.track
            ]
            for t, (vector, layers) in zip(profile.track, profile.tracked, strict=True):
                tracking.refuse_zeros(t.file, vector, layers)
            profile.held_out = [
                tracking.held_out(self.root, t.file, vector.sha256, layers, model)
                for t, (vector, layers) in zip(profile.track, profile.tracked, strict=True)
            ]
        tokenizer, template_tokenizer = self.tokenizers_for(profile, model)
        if profile.mode == "chat":
            template = chat_template_source(template_tokenizer, profile)
            text = template_tokenizer.tok.chat_template
            try:  # parses the template: refused here, as the first message's would be
                unread = unread_kwargs(text, profile.template_kwargs)
            except jinja2.TemplateError as e:
                raise ConfigError(
                    f"Profile {profile.name}: the chat template failed: {type(e).__name__}: {e}"
                ) from e
            probe = TemplateClock(replace(profile, date="2000-01-01"))  # does it ask?
            for turns in DATE_PROBES:
                render_chat(template_tokenizer, profile, turns, probe)
            profile.writes_date = probe.called
            if thinking.format_of(tokenizer) is not None:
                profile.earlier_reasoning = earlier_reasoning(template_tokenizer, profile)
            if profile.writes_date and profile.date is None and refuse_undated:
                raise ConfigError(undated(profile.name))
        else:
            template, unread = None, []
        return Prepared(
            profile,
            model,
            entry,
            weights,
            tokenizer,
            template_tokenizer,
            template,
            unread,
            rechecked,
        )

    def load_vector(
        self, file: str, sha256: str | None, layers: object, weights: Path, backend: str
    ) -> tuple[steering.Vector, list[int]]:
        """Load a steering vector and check it against the model: its config.json on
        Transformers, the GGUF's three facts and llama-server's rules on llama.cpp. Returns
        it and the blocks it steers. The caller has checked `file` is inside the project."""
        vector = steering.load(self.root / file, sha256)
        if backend == "transformers":
            return vector, steering.check(vector, model_config(weights), layers)
        config = steering.file_config(steering.model_file(weights), vector.model_hint)
        blocks = steering.check(vector, config, layers)
        steering.check_for_llama_server(vector, file, blocks)
        return vector, blocks

    @staticmethod
    def steering_for(profile: Profile, values: dict[str, Any]) -> steering.Steering | None:
        """What steers a call on this profile with these settings: nothing at scale 0."""
        if values["steering_scale"] == 0:
            return None
        # Every path refuses a non-zero scale without a vector (check_backend_settings); if
        # one ever slips through, fail rather than send an unsteered call.
        assert profile.vector is not None, "a non-zero steering_scale with no vector"
        assert profile.steering is not None and profile.layers is not None
        return steering.Steering(
            profile.steering.file, profile.vector, values["steering_scale"], profile.layers
        )

    @classmethod
    def start_steering(
        cls, profile: Profile, settings: dict[str, Setting]
    ) -> steering.Steering | None:
        """What a model starts with for these settings: none without a vector
        or at scale 0. Transformers takes it per call; llama.cpp only at its start."""
        if profile.vector is None:
            return None
        return cls.steering_for(profile, {name: s.value for name, s in settings.items()})

    def logged_steering(
        self, call: dict[str, Any], backend: str, weights: Path
    ) -> steering.Steering | None:
        """The steering a logged call was made with, checked like a profile's: a log is
        untrusted input. A call logged before v0.2.2 has none. A vector that's gone or
        changed is refused, never replayed unsteered."""
        request = call.get("request")
        logged = request.get("steering") if isinstance(request, dict) else None
        if logged is None:
            return None
        where = f"Call {call['call_id']}'s logged steering"
        if (
            not isinstance(logged, dict)
            or set(logged) != {"file", "sha256", "scale", "layers"}
            or not isinstance(logged["file"], str)
            or not isinstance(logged["sha256"], str)
        ):
            raise ConfigError(f"{where} isn't one Clarity writes: {written(logged)}.")
        scale = check_setting("steering_scale", logged["scale"], where)
        if scale == 0:  # Clarity logs no steering at scale 0
            raise ConfigError(f"{where} isn't one Clarity writes: its scale is 0.")
        file = logged["file"]
        steering_path(self.root, file, where)
        try:
            vector, layers = self.load_vector(
                file, logged["sha256"], logged["layers"], weights, backend
            )
        except ConfigError as e:
            raise ConfigError(
                f"Call {call['call_id']} was steered with {file} (sha256 {logged['sha256']}), "
                f"and it can't be used now: {e}"
            ) from e
        return steering.Steering(file, vector, scale, layers)

    def logged_track(
        self, call: dict[str, Any], backend: str, weights: Path
    ) -> tuple[list[tracking.Tracked] | None, list[str]]:
        """The vectors a logged call read along, checked like a profile's [[track]] tables,
        and the files that are gone. A vector that's gone never changed the reply, so the call
        replays untracked; one that changed or doesn't fit is refused, as steering's is, even
        when another is gone."""
        request = call.get("request")
        logged = request.get("track") if isinstance(request, dict) else None
        if logged is None:
            return None, []
        call_id = call["call_id"]
        where = f"Call {call_id}'s logged request.track"
        if (
            backend != "transformers"
            or not isinstance(logged, list)
            or not logged
            or not all(isinstance(t, dict) and isinstance(t.get("sha256"), str) for t in logged)
        ):
            raise ConfigError(f"{where} isn't one Clarity writes: {written(logged)}.")
        tables = _track(tracking.unlabelled(logged), self.root, where)
        if not all(tracking.written_label(t.get("held_out"), t["layers"]) for t in logged):
            raise ConfigError(f"{where} isn't one Clarity writes: {written(logged)}.")
        gone = [t.file for t in tables if not (self.root / t.file).is_file()]
        tracked = []
        for t in tables:
            if t.file in gone:
                continue
            try:
                vector, layers = self.load_vector(t.file, t.sha256, t.layers, weights, backend)
                tracking.refuse_zeros(t.file, vector, layers)
            except ConfigError as e:
                raise ConfigError(
                    f"Call {call_id} tracked {t.file} (sha256 {t.sha256}), and it can't be "
                    f"used now: {e}"
                ) from e
            tracked.append(tracking.Tracked(t.file, vector, layers))
        if gone:
            return None, gone
        if not tracking.written_readings(call.get("track"), [t.layers for t in tracked]):
            raise ConfigError(
                f"Call {call_id}'s logged track isn't one Clarity writes: "
                f"{written(call.get('track'))}."
            )
        return tracked, []

    def held_out_changes(
        self, call: dict[str, Any], gone: list[str], model: ModelEntry
    ) -> list[dict[str, Any]]:
        """How each tracked vector's label now differs from the call's, as a replay lists
        it: in the label's words when they differ, else the numbers that do. Its try record
        was made again, edited or taken away since. Called after logged_track's checks."""
        changes = []
        for t in call["request"].get("track") or []:
            if t["file"] in gone:  # the replay ran untracked, and says so
                continue
            was = t["held_out"]
            now = tracking.held_out(self.root, t["file"], t["sha256"], t["layers"], model)
            if tracking.label(was) != tracking.label(now):
                changes.append(
                    {"path": t["file"], "logged": tracking.label(was), "now": tracking.label(now)}
                )
            else:
                changes += [{**d, "path": f"{t['file']} {d['path']}"} for d in deep_diff(was, now)]
        return changes

    def ctx_size_for(self, profile: Profile) -> Setting:
        """The profile's context size, else server.toml's ctx-size."""
        if profile.ctx_size is not None:
            return Setting(profile.ctx_size, "profile")
        return Setting(self.server_config.ctx_size, "server.toml")

    def weights_for(self, backend: str, entry: dict[str, Any]) -> Path:
        """llama.cpp loads the GGUF; Transformers loads the official weights."""
        if backend == "transformers":
            return source_weights(self.root, entry)
        return check_weights_quick(self.root, entry)

    def new_conversation(
        self,
        profile: str | Prepared,
        log: LogFile | None = None,
        run: dict[str, Any] | None = None,
    ) -> Conversation:
        """Start a conversation with a profile (a name, a path, or one already prepared),
        starting or switching the model as needed.

        `log`: a log file to share (a batch run writes all its conversations to one file);
        by default each conversation gets its own file in `logs_dir`. `run` is copied into
        the conversation's records and calls."""
        # Everything that can fail on the profile alone is checked before the server or the
        # session changes, so a bad /new leaves the current conversation usable.
        prepared = profile if isinstance(profile, Prepared) else self.prepare(profile, recheck=True)
        self._profile_documents(prepared.profile)
        label_set = prepared.label_set or self.profile_label_set(prepared.profile)
        model = prepared.model
        ctx_size = self.ctx_size_for(prepared.profile)
        conversation_id = new_id("conversation")
        log = log or LogFile(self.logs_dir / f"{conversation_id}.jsonl")
        writable(log.path)  # before the model starts, as resume checks
        self._free_embedder(prepared.profile.search_method or SEARCH_METHOD)
        started = self.start_model(prepared, ctx_size)
        log.on_append = self._appended
        conversation = Conversation(
            conversation_id,
            prepared.profile,
            log,
            run=run,
            started_server=started,
            ctx_size=ctx_size,
            ctx_base=ctx_size,
            label_set=label_set,
            label_base=label_set,
            searching=list(prepared.profile.search),
        )
        conversation.warnings += self._profile_warnings(prepared)
        log.append(
            {
                "type": "conversation",
                "conversation_id": conversation_id,
                **({"run": run} if run else {}),
                "profile": prepared.profile.to_json(),
                **({"template_date": date} if (date := prepared.profile.date) else {}),
                **(
                    {"earlier_reasoning": seen}
                    if (seen := prepared.profile.earlier_reasoning)
                    else {}
                ),
                "settings": {k: s.to_json() for k, s in prepared.profile.settings.items()},
                "ctx_size": ctx_size.to_json(),
                "label_set": label_set.value,
                "model": model.to_json(),
                "client": client_git(),
                "machine": machine(),
                "warnings": conversation.warnings,
            }
        )
        self.conversation = conversation
        self._log_server_start()
        return conversation

    def profile_label_set(self, profile: Profile) -> Setting:
        """A new chat's label set: the profile's, read from local/labels.toml now, or none."""
        if profile.label_set is None:
            return NO_SET
        snapshot = label_set_snapshot(self.root, profile.label_set, str(profile.path))
        return Setting(snapshot, "profile")

    @staticmethod
    def _profile_warnings(prepared: Prepared) -> list[str]:
        """Warnings shown when a conversation starts or resumes, and logged."""
        warnings = [prepared.rechecked] if prepared.rechecked else []
        if prepared.unread_kwargs:
            warnings.append(
                "The chat template never reads template_kwargs "
                f"{joined(prepared.unread_kwargs)}, so they change nothing. Check their names "
                "against the template: the prompt shows its output."
            )
        profile = prepared.profile
        if profile.template_date is not None and not profile.writes_date:
            warnings.append("The chat template writes no date, so template_date changes nothing.")
        return warnings

    def start_model(
        self,
        prepared: Prepared,
        ctx_size: Setting,
        settings: dict[str, Setting] | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Start (or keep) the model a prepared profile needs, at `ctx_size`, steered as
        `settings` say (by default the profile's; a chat's own after its /set). Returns the
        server_start record if a server started. On failure the current conversation's
        model is restarted, so it stays usable (see _restore). `on_start`: the backend's."""
        profile = prepared.profile
        steer = self.start_steering(profile, settings or profile.settings)
        started = self._start(
            (profile.backend, profile.device),
            prepared.model,
            prepared.weights,
            ctx_size.value,
            steer,
            on_start,
        )
        self.model, self.model_lock, self.weights = prepared.model, prepared.lock, prepared.weights
        self.tokenizer = prepared.tokenizer
        self.template_tokenizer = prepared.template_tokenizer
        self.template = prepared.template
        return started

    def _start(
        self,
        where: tuple[str, str | None],
        model: ModelEntry,
        weights: Path,
        size: int,
        steer: steering.Steering | None,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Start `model` on a backend and device (`where`), for a chat, a make or a replay.
        On failure the current conversation's model is restarted (see _restore), and an
        error that isn't Clarity's own, as MPS running out of memory, says the model didn't
        start."""
        previous = self.backend
        try:
            backend = self.use_backend(*where)
            return backend.start(model, weights, size, **start_args(steer, on_start))
        except (ConfigError, BackendError, *MODEL_ERRORS) as e:
            error = e
            if not isinstance(e, (ConfigError, BackendError)):
                error = BackendError(f"{model.name} didn't start ({typed(e)}).")
            self._restore(previous, error, (model, weights, size, start_key(where[0], steer)))
            if error is e:
                raise
            raise error from e

    def _restore(self, previous: Backend, error: Exception, tried: tuple) -> None:
        """After a failed start, start the current conversation's model again, so a bad /new
        or /profile leaves that conversation usable. If that start fails too, no conversation
        runs.

        It doesn't restart when the restart would fail the same way:
        - The start that failed was the conversation's own (`tried`: model, weights, context
          size and steering, on the same backend). "Start the model again", a Replay, or /new
          on the same profile after a crash make such a start. The conversation stays, to be
          tried again. On llama.cpp its server has stopped.
        - The chat's own weights file is gone, on the same backend. The file is checked
          before the old server stops, so that server runs on, unchanged.

        On llama.cpp a new strength that fails was a start of its own, so the old strength's
        server starts again. On Transformers the strength isn't part of the start."""
        conversation = self.conversation
        if conversation is None or self.model is None or self.weights is None:
            return
        gone = isinstance(error, NotFetched) and error.missing == self.weights
        if gone and self.backend is previous:
            return
        steer = self.start_steering(conversation.profile, conversation.settings)
        size = conversation.ctx_size.value
        key = start_key(conversation.profile.backend, steer)
        if self.backend is previous and tried == (self.model, self.weights, size, key):
            return
        if self.backend is not previous:
            self.backend.close()
            self.backend = previous
        try:
            weights, rechecked = self.weights, None
            if conversation.profile.backend == "llama.cpp":
                self.model_lock, weights, rechecked = self.rechecked_lock(self.model)
            previous.start(self.model, weights, size, **start_args(steer))
            if rechecked:
                conversation.start_warnings.append(rechecked)
        except (ConfigError, BackendError, *MODEL_ERRORS) as again:
            self.conversation = None
            said = again if isinstance(again, (ConfigError, BackendError)) else typed(again)
            raise BackendError(
                f"{error} Restarting {self.model.name} for the current conversation failed "
                f"too ({said}). Start a conversation with a profile to go on."
            ) from error

    def _log_server_start(self) -> None:
        """A log file has the record of each server its calls use, before the first call."""
        conversation = self.conversation
        record = self.backend.server_record
        if conversation is None or record is None:
            return
        if record["server_id"] not in conversation.log.servers_logged:
            conversation.log.append({**record, "conversation_id": conversation.conversation_id})
            conversation.log.servers_logged.add(record["server_id"])

    def end_conversation(self) -> None:
        """End the chat without starting another, for a make from inside it. Its
        log is whole already, so /resume opens it as it was. Meaning search's embedder stops
        with it."""
        self.conversation = None
        if self._embedder is not None:
            self._embedder.close()

    def free_model(self) -> None:
        """Stop the loaded model and forget it, so the next start is a fresh one (a make
        from inside a chat). No conversation may be running on it."""
        self.backend.close()
        self.model, self.model_lock, self.weights = None, {}, None
        self.tokenizer = self.template_tokenizer = self.template = None

    def close(self) -> None:
        self.backend.close()
        for backend in self.backends.values():
            backend.close()
        if self._embedder is not None:
            self._embedder.close()

    # --- calls ----------------------------------------------------------------------------

    def say(
        self,
        text: str,
        on_text: OnText | None = None,
        seed: Setting | None = None,
        cancel: threading.Event | None = None,
        block: dict[str, Any] | None = None,
    ) -> CallOutcome:
        """Add a user turn after `head` and get the model's reply. `seed` replaces the
        profile's seed for this call (a batch run's seeds). `cancel`: an event the caller
        makes for this call and may set from any thread to stop it. `block`: the message's
        block fields, already found (a batch run searches once per opening and profile)."""
        conversation = self._require_conversation()
        self._check_weights()
        if not text and conversation.profile.mode == "continuation":
            self._check_something_to_continue(conversation, conversation.head)
        if block is None:
            attached, refused = self._block(text, conversation.pending, conversation.head, True)
        else:
            attached, refused = block, None
        user = conversation.add_turn("user", "user", text, conversation.head, **attached)
        conversation.head, conversation.pending = user.turn_id, []
        return self.call(user, seed=seed, on_text=on_text, cancel=cancel, refused=refused)

    def _check_something_to_continue(self, conversation: Conversation, head: str | None) -> None:
        """Refuse an empty part after `head` with nothing before it: no priming, no part and
        no BOS token. The server would refuse the empty prompt; Clarity says why first."""
        assert self.tokenizer is not None
        path = conversation.path_to(head) if head else []
        if conversation.profile.priming_text or any(t.text for t in path):
            return
        if not bos_decision(self.tokenizer, "continuation")["add"]:
            raise ConfigError(NOTHING_TO_CONTINUE)

    def _block(
        self,
        text: str,
        attachments: list[dict[str, Any]],
        parent: str | None,
        at_send: bool = False,
        where: str = "chat",
    ) -> tuple[dict[str, Any], SearchRefused | None]:
        """A new message's block fields: its attachments and, when the chat searches, what
        its text found in the chat's documents, counted after the turns
        to `parent`. A stale document is a refusal the call logs as failed,
        returned rather than raised so the message is logged first; `at_send` heads it
        "Nothing was sent." (a message or an edit, not /try or a run)."""
        conversation = self._require_conversation()
        profile = conversation.profile
        if not attachments and not conversation.searching:
            return {}, None
        framing, origin = framing_of(profile)
        fields: dict[str, Any] = {
            "attachments": attachments,
            "framing": framing,
            "framing_origin": origin,
            "placement": profile.placement,
        }
        if not conversation.searching:
            return fields, None
        already = frozenset(
            p["sha256"] for t in conversation.path_to(parent) for p in found_in(t.attached_fields())
        )
        try:
            room = self.room(after=parent)
            found = self._found(
                text,
                conversation.searching,
                room,
                profile,
                fields,
                already,
                at_send,
                where,
                search=conversation.search_values(),
            )
        except SearchRefused as e:
            return fields, e
        return {**fields, "found": found}, None

    def _found(
        self,
        text: str,
        names: list[str],
        room: Room,
        profile: Profile,
        fields: dict[str, Any],
        already: frozenset[str] = frozenset(),
        at_send: bool = False,
        where: str = "chat",
        *,
        search: dict[str, Setting],
    ) -> dict[str, Any]:
        """What `text` finds in the documents `names`, searched with `search`'s method,
        minimum and budget, filled into a block holding `fields`' attachments: one function
        for a message, /try and a batch run. Every document a search can't read is named in
        one refusal, each with its way out; `at_send` heads it
        "Nothing was sent."; `where` (a chat, a run, `document try`) says how the
        terminal stops searching."""
        problems: list[dict[str, Any]] = []
        docs = []
        for name in names:
            problem = self._unsearchable(name)
            if problem is None:
                try:
                    docs.append(load_document(self.root, name))
                    continue
                except Stale as e:  # gone since the check just now
                    problem = {"document": name, "state": e.state}
                except DocumentRefused as e:  # parts.jsonl isn't the one built
                    problem = unreadable_problem(name, e)
            problems.append(problem)
        if problems:
            raise SearchRefused(problems, at_send, where)
        budget = search["budget"]
        if search["search_method"].value == "meaning":
            found = self._meaning(docs, text, search["min_similarity"], at_send, where)
        else:
            try:
                found = search_documents(docs, text)
            except DocumentRefused:  # no FTS5 in this Python: how to send without it
                raise SearchRefused([{"state": "no_fts5"}], at_send, where) from None
        return fill(
            room,
            text,
            attached_in(fields),
            fields["framing"],
            found,
            budget.value,
            budget.origin,
            fields["placement"],
            already,
        )

    def _meaning(
        self, docs: list[Loaded], text: str, minimum: Setting, at_send: bool, where: str
    ) -> dict[str, Any]:
        """What `text` finds in `docs` by meaning, unfilled: the
        embedder started, each document's vectors read or built, the message's vector,
        and the parts at or above the minimum. A missing or failed embedder, or a message or part
        too long, is refused as a problem; a vectors file Clarity can't write is said as it is."""

        def refused(problem: dict[str, Any]) -> SearchRefused:
            return SearchRefused([problem], at_send, where)

        embedder = self.embedder()
        if not embedder.fetched():  # a file check: before any process
            raise refused({"state": "no_embedder"})
        embedder.on_notice = self.on_notice
        try:
            engine = embedder.start()
            ids = embedder.ids(text)
        except TooLong as e:
            raise refused({"state": "too_long", "tokens": e.tokens}) from None
        except EmbedderFailed as e:
            raise refused({"state": "embedder", "why": str(e)}) from None
        except ConfigError as e:  # its file changed since the check, or no tokenizer
            raise refused({"state": "embedder", "why": f"The embedder didn't start: {e}"}) from None
        try:
            vectors = {
                d.name: vectors_for(self.root, d, embedder, engine["setup"], self.on_building)
                for d in docs
            }
            query = embedder.vector(ids)
        except PartTooLong as e:
            keys = ("ordinal", "title", "page")
            raise refused(
                {
                    "document": e.document,
                    "state": "too_long",
                    "tokens": e.tokens,
                    **{k: e.part[k] for k in keys},
                }  # fmt: skip
            ) from None
        except EmbedderFailed as e:
            raise refused({"state": "embedder", "why": str(e)}) from None
        # Every part scored once: the best is /try's closest when none reaches the minimum.
        query_vector = memoryview(query).cast("f")
        found_vectors = {name: v for name, (v, _) in vectors.items()}
        scored = meaning_search(docs, found_vectors, query_vector)
        self.last_closest = scored[0]["score"] if scored else None
        return {
            "method": "meaning",
            "searched_for": text,
            "documents": [
                {
                    "name": d.name,
                    "build_id": d.build_id,
                    "original_sha256": d.original_sha256,
                    "vectors_sha256": vectors[d.name][1],
                }  # fmt: skip
                for d in docs
            ],
            "engine": engine,
            "query": {"tokens": len(ids), "sha256": hashlib.sha256(query).hexdigest()},
            "min_similarity": minimum.value,
            "min_similarity_origin": minimum.origin,
            "matches": [m for m in scored if m["score"] >= minimum.value],
        }

    def _unsearchable(self, name: str) -> dict[str, Any] | None:
        """Why a search can't read `name`, as a problem, or None."""
        state = library_state(self.root, name)
        if state == "ready":
            return None
        if state == "missing":
            return {"document": name, "state": "missing"}
        try:
            library_manifest(self.root, name)
        except DocumentRefused as e:  # unreadable: the reason; each front end its way out
            return unreadable_problem(name, e)
        return None  # ready since the check just now: the search reads it

    def document_builds(self, names: list[str]) -> dict[str, str]:
        """Each document's build ID, as a search now would read it (a stale one refused)."""
        try:
            return {name: load_document(self.root, name).build_id for name in names}
        except Stale as e:
            raise SearchRefused([{"document": e.name, "state": e.state}], where="run") from None
        except Unreadable as e:  # its parts aren't the ones built: add it again
            raise SearchRefused([unreadable_problem(e.name, e)], where="run") from None

    def block(self, text: str, where: str = "chat") -> dict[str, Any]:
        """A next message's block fields, searched now, a refusal raised (/try, and a batch
        run with `where` "run")."""
        conversation = self._require_conversation()
        fields, refused = self._block(text, conversation.pending, conversation.head, where=where)
        if refused is not None:
            raise refused
        return fields

    def try_search(self, text: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """/try: what a message with `text` would find now, with no model call and nothing
        logged: the same object a message's turn would hold, and the problem
        Send would refuse it for, a found part's control token, or None."""
        conversation = self._require_conversation()
        if not conversation.searching:
            raise ConfigError("This chat searches no documents yet.")
        found = self.block(text)["found"]
        return found, self._control_token_problem(found, self.tokenizer)

    @staticmethod
    def _control_token_problem(found: dict[str, Any], tokenizer: Any) -> dict[str, Any] | None:
        """The first added part holding the tokenizer's control tokens, as Send's check
        finds it, or None."""
        problems = (control_token_problem(part, tokenizer) for part in found["parts"])
        return next((p for p in problems if p is not None), None)

    def try_documents(
        self, names: list[str], profile_name: str, text: str, where: str = "try"
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """`clarity document try`: what a first message with `text` would find in `names` in
        a new chat on `profile_name`, counted with its tokenizer, with no model, and the
        problem Send would refuse it for. A run's pre-check says `where` "run": its names are
        the profile's list."""
        for name in names:
            checked_library_name(name)
        if named_twice(names) is not None:
            raise ConfigError("Name each document once.")
        profile, model, _ = self.profile_for(profile_name, loads=False)
        if profile.mode != "chat":  # no search in text mode, as /search says it
            raise ConfigError(searching_needs_chat(profile))
        search = search_bases(profile)  # a new chat's values, not this chat's /set ones
        method = search["search_method"].value
        if where == "try" and method == "meaning":  # no embedder, no lock
            raise ConfigError(
                "clarity document try searches by words only; /try in a chat searches by meaning."
            )
        self._profile_documents(profile, where)
        tokenizer, template = self.tokenizers_for(profile, model)
        new = NewChat(profile, tokenizer, template, self.ctx_size_for(profile).value, "")
        framing, origin = framing_of(profile)
        fields = {"attachments": [], "framing": framing, "framing_origin": origin}
        found = self._found(
            text,
            names,
            self.room(new),
            profile,
            {**fields, "placement": profile.placement},
            where=where,
            search=search,  # a run's pre-check searches as its messages will
        )
        return found, self._control_token_problem(found, tokenizer)

    def room(
        self,
        new: NewChat | None = None,
        cancel: threading.Event | None = None,
        name: str = "",
        after: str | None | type[HEAD] = HEAD,
    ) -> Room:
        """How to count for the next message: its prompt's tokens for a given content, after
        the chat so far (to `after`, default the head: an edit counts from before the
        message it replaces; or, with `new`, in the chat /new would start), and the free
        context a prompt of that many tokens leaves. With `cancel`, each count first checks
        it, and a set one stops counting `name`."""
        if new is None:
            conversation = self._require_conversation()
            assert self.tokenizer is not None
            tokenizer, template = self.tokenizer, self.template_tokenizer
            parent = conversation.head if after is HEAD else cast("str | None", after)
            profile, turns = conversation.profile, conversation.path_to(parent)
            settings, n_ctx = conversation.settings, self.backend.n_ctx
        else:  # a new chat starts from its profile's settings, not this chat's /set values
            tokenizer, template, profile, turns = new.tokenizer, new.template, new.profile, []
            settings, n_ctx = new.profile.settings, new.n_ctx
        turns = [t for t in turns if t.origin != "priming"]
        path, reasoning = [(t.role, t.content) for t in turns], [t.reasoning for t in turns]
        max_tokens, prefill = settings["max_tokens"].value, settings["prefill"].value

        def tokens(next_content: str) -> int:
            if cancel is not None and cancel.is_set():
                raise DocumentRefused(SENTENCES["stopped_counting"].format(name=name))
            next_turns = [*path, ("user", next_content)]
            prompt = build_prompt(
                tokenizer, profile, next_turns, template, [*reasoning, None], prefill
            )
            return len(prompt.ids)

        frame = prompt_text(
            profile, [*path, ("user", "")], template or tokenizer, [*reasoning, None], prefill
        )
        return Room(
            tokens,
            lambda n: room_left(n_ctx, n, max_tokens),
            max_tokens,
            frame_bytes=len(frame.encode("utf-8")),
            token_bytes=tokenizer.max_token_bytes,
        )

    def prefill_parts(self) -> list[dict[str, Any]]:
        """How the next reply's split would read the chat's prefill: its parts
        (`thinking.split_reply`), from the next prompt with an empty message, its messages
        placed as the call's are, so a think block the template opens is seen. [] with no
        prefill, in text mode, on a model with no thinking format, or while the prefill
        ends inside a block's label, which the reply decides (`thinking.in_a_label`)."""
        conversation = self._require_conversation()
        prefill, profile = conversation.settings["prefill"].value, conversation.profile
        if not prefill or profile.mode != "chat":
            return []
        assert self.tokenizer is not None
        tokenizer, template = self.tokenizer, self.template_tokenizer
        turns = [t for t in conversation.path_to(conversation.head) if t.origin != "priming"]
        path = [*((t.role, t.content) for t in turns), ("user", "")]
        reasoning = [*(t.reasoning for t in turns), None]
        prompt = build_prompt(tokenizer, profile, path, template, reasoning, prefill)
        ids = [*(t.turn_id for t in turns), None]
        added = [*(added_ranges(t.text, t.attached_fields()) for t in turns), []]
        spans = message_spans(tokenizer, profile, path, ids, prompt, template, added, reasoning)
        call = {
            "prompt_text": prompt.text,
            "message_spans": spans,
            "settings": {"prefill": {"value": prefill}},
        }
        fmt = reply_format(tokenizer, True, call)
        if fmt is None or thinking.in_a_label(fmt, tokenizer, prefill):
            return []
        return thinking.split_reply(fmt, tokenizer, [], [], prefill)[0]

    def new_chat(self, profile_name: str) -> NewChat | None:
        """What /new on `profile_name` would start on, read from today's files; None when
        they can't start a chat (/new would refuse, and says why when pressed). "" names none."""
        conversation = self._require_conversation()
        if not profile_name:
            return None
        try:
            profile, model, _ = self.profile_for(profile_name)
            tokenizer, template = self.tokenizers_for(profile, model)
        except ConfigError:
            return None
        if profile.mode != "chat":  # a text-mode chat can't take the file
            return None
        ctx = self.ctx_size_for(profile).value
        same = model == self.model and ctx == conversation.ctx_size.value  # the server stays
        n_ctx = self.backend.n_ctx if same else ctx
        settings = {k: v.to_json() for k, v in profile.settings.items()}
        key = json.dumps([profile.to_json(), settings, n_ctx], sort_keys=True, default=str)
        return NewChat(profile, tokenizer, template, n_ctx, key)

    def attaching(self) -> tuple[Conversation, Profile, str]:
        """The conversation, its profile and framing line, refusing a text-mode profile."""
        conversation = self._require_conversation()
        profile = conversation.profile
        if profile.mode != "chat":
            raise ConfigError(
                f"Attaching needs a chat-mode profile; {profile.name} is in {profile.mode} mode."
            )
        return conversation, profile, framing_of(profile)[0]

    def attach(
        self,
        doc: Document,
        unit: str | None = None,
        first: int = 0,
        last: int = 0,
        cancel: threading.Event | None = None,
        aside: int = 0,
    ) -> tuple[dict[str, Any], Fit]:
        """Add `doc`, whole or units `first` to `last`, to the attachments waiting for your
        next message, if it fits. Returns its record, as the turn will log it, and its fit:
        the free context before it and what it leaves. A refusal's suggested start leaves
        max_tokens and `aside` (a searching chat's budget)."""
        conversation, profile, framing = self.attaching()
        assert self.tokenizer is not None
        new = with_text(doc, piece(doc, profile, unit, first, last), unit, first, last)
        pending = attached_in({"attachments": conversation.pending})
        room = self.room(cancel=cancel, name=doc.name)
        before = self._room_for_a_file(room, pending, framing)
        result = fit(room, pending, new, framing, before)
        if not result.fits:
            start = roomy = None
            if covers_whole(doc, unit, first, last):
                checked: dict[int, Fit] = {}
                found = start_that_fits(room, pending, framing, doc, profile, checked=checked)
                start = found[0] if found else None
                found = start_that_fits(
                    room, pending, framing, doc, profile, room.max_tokens + aside, checked
                )
                roomy = found[0] if found else None
            raise DoesntFit(
                f"{doc.name} doesn't fit: it needs {more_than(result.tokens, result.at_least)} "
                "tokens and "
                f"{result.free:,} are free in this chat.",
                start,
                roomy,
            )
        assert result.tokens is not None  # it fits: counted
        whole = covers_whole(doc, unit, first, last)
        record = {
            "name": doc.name,
            "kind": doc.kind,
            "bytes": doc.bytes,
            "sha256": doc.sha256,
            "extractor": doc.extractor,
            "unit": doc.unit,
            "total": doc.total,
            "how": "whole" if whole else "excerpt",
            "range": [1, doc.total] if whole else [first, last],
            "marker": new.marker,
            "text": new.text,
            "extracted_sha256": doc.extracted_sha256,
            "empty_units": doc.empty_units,
            **scan(new.text, self.tokenizer.flagged_in),
            "tokens": result.tokens,
        }
        conversation.pending.append(record)
        return record, result

    def check(
        self,
        doc: Document,
        unit: str | None = None,
        first: int = 0,
        last: int = 0,
        cancel: threading.Event | None = None,
        new_profile: str | None = None,
        aside: int = 0,
    ) -> dict[str, Any]:
        """What attaching `doc` would cost and leave, attaching nothing: the whole, the start
        that fits, the preselected start (leaving max_tokens and `aside` more), the range given, and
        the whole in the chat /new would start (`new_profile`, the profile it starts, "" for
        none; by default this chat's profile file)."""
        conversation, profile, framing = self.attaching()
        assert self.tokenizer is not None
        pending = attached_in({"attachments": conversation.pending})
        room = self.room(cancel=cancel, name=doc.name)
        new = self.new_chat(str(conversation.profile.path) if new_profile is None else new_profile)
        # The whole, the new chat and the two starts are kept for the last document and chat
        # state, so a range change in the sheet renders only the range, since at
        # a 128K context one whole render takes seconds and gigabytes. A name
        # is inside its block, so it changes every count.
        key = (
            doc.sha256, doc.kind, doc.name, profile.name, conversation.conversation_id,
            conversation.head,
            tuple((a["sha256"], a["name"], tuple(a["range"])) for a in conversation.pending),
            room.max_tokens, self.backend.n_ctx, new.key if new else None, aside,
        )  # fmt: skip
        if self._checked is None or self._checked[0] != key:
            before = self._room_for_a_file(room, pending, framing)
            checked: dict[int, Fit] = {}
            self._checked = (
                key,
                Counts(
                    before,
                    fit(room, pending, piece(doc, profile), framing, before),
                    None
                    if new is None
                    else fit(
                        self.room(new, cancel, doc.name),
                        [],
                        piece(doc, new.profile),
                        framing_of(new.profile)[0],
                    ),
                    start_that_fits(room, pending, framing, doc, profile, checked=checked),
                    start_that_fits(
                        room, pending, framing, doc, profile, room.max_tokens + aside, checked
                    ),
                ),
            )
        counts = self._checked[1]
        whole, new_chat = counts.whole, counts.new_chat
        units = doc.unit + "s"

        def shown(k_fit: tuple[int, Fit] | None, first: int = 1) -> dict[str, Any] | None:
            if k_fit is None:
                return None
            k, found = k_fit
            return {
                "unit": units,
                "range": [first, k],
                "tokens": found.tokens,
                "tokens_at_least": found.at_least,
                "left": found.left,
                "marker": piece(doc, profile, units, first, k).marker,
            }

        chosen = None
        if unit is not None:
            excerpt = with_text(doc, piece(doc, profile, unit, first, last), unit, first, last)
            chosen = shown((last, fit(room, pending, excerpt, framing, counts.before)), first)
            assert chosen is not None
            chosen["text"] = excerpt.text  # for the sheet's extracted text
        return {
            "name": doc.name,
            "kind": doc.kind,
            "bytes": doc.bytes,
            "unit": doc.unit,
            "total": doc.total,
            "empty_units": doc.empty_units,
            "encrypted": bool(doc.extractor.get("encrypted")),
            "tokens_whole": whole.tokens,  # null when not counted: then at least this many
            "tokens_whole_at_least": whole.at_least,
            "free": whole.free,
            "fits": whole.fits,
            "left_whole": whole.left,
            "start_that_fits": shown(counts.start),
            "preselected": shown(counts.roomy),
            "max_tokens": room.max_tokens,  # what the numbers were counted with
            "aside": aside,  # a searching chat's budget, which the preselected start leaves too
            "aside_origin": self.budget(conversation)[1] if aside else None,
            "chosen": chosen,
            # null and false when today's profile file can't start a chat: /new would refuse
            "free_new_chat": new_chat and new_chat.free,
            "fits_new_chat": bool(new_chat and new_chat.fits),
            "tokens_new_chat": new_chat and new_chat.tokens,
            "left_new_chat": new_chat and new_chat.left,
            "already_in_chat": self.already_in_chat(doc.sha256),
            **scan(doc.text, self.tokenizer.flagged_in),
            "framing": framing,
            "framing_origin": framing_of(profile)[1],
            # The sheet's excerpt sentence follows the profile's setting, not one range's
            # marker: a range that covers the whole file has none.
            "excerpt_marker_origin": "default"
            if profile.excerpt_marker is None
            else "profile"
            if profile.excerpt_marker
            else "none",
            "text": doc.text,
        }

    @staticmethod
    def _room_for_a_file(room: Room, pending: list[Attached], framing: str) -> int:
        """The prompt's tokens with what's waiting, refusing first when the chat has no room
        left at all: no count then, and no negative number."""
        before = room.tokens(content("", pending, framing))
        if room.room_left(before) < 1:
            raise DocumentRefused(SENTENCES["no_room"])
        return before

    def already_in_chat(self, sha256: str) -> bool:
        """Whether a file with these bytes is waiting, or attached on this branch."""
        conversation = self._require_conversation()
        turns = conversation.path_to(conversation.head)
        attached = [*conversation.pending, *(a for t in turns for a in t.attachments)]
        return any(a["sha256"] == sha256 for a in attached)

    def regen_seed(self, action: str = "regenerate") -> int:
        """The next regeneration's seed: the highest seed used for the current message, plus
        1. For replies made only by /regen, that's the first reply's seed plus k. `action`:
        what the refusal with no reply names."""
        return self._regen_start(action)[3]

    def _regen_start(self, action: str = "regenerate") -> tuple[Turn, Turn, Turn, int]:
        """The current reply, its message, that message's first reply, and the next seed."""
        conversation = self._require_conversation()
        reply = conversation.current_reply(action)
        assert reply.parent_id is not None
        replies = conversation.replies_to(reply.parent_id)
        first = next((t for t in replies if t.regen_of is None), replies[0])
        seeds = [t.seed for t in replies if t.seed is not None]
        if not seeds or first.call_id is None:
            raise ConfigError("No reply to this message has a seed to start from.")
        seed = max(seeds) + 1
        if seed > SEED_MAX:
            raise ConfigError(
                f"The next regeneration seed, {seed}, is above {SEED_MAX}. Edit the message or "
                "start a new conversation instead."
            )
        return reply, conversation.turns[reply.parent_id], first, seed

    def current_values(self) -> dict[str, Any]:
        """The values the next call would use, by name, without the seed."""
        conversation = self._require_conversation()
        return {k: s.value for k, s in conversation.settings.items() if k != "seed"}

    def seeds_to_make(self, message_id: str, values: dict[str, Any] | None = None) -> list[int]:
        """The seeds used for a message's replies that have no reply under the current
        settings, in the order they were first used: what /regen same makes. `values`
        stands in for some of the current values: what it would make at those."""
        conversation = self._require_conversation()
        now = {**self.current_values(), **(values or {})}
        seeds: dict[int, bool] = {}  # seed -> it has a reply under the current settings
        for turn in conversation.replies_to(message_id):
            call = conversation.calls.get(turn.call_id or "")
            if call is None or turn.seed is None:
                continue
            same = setting_values(call) == now
            seeds[turn.seed] = seeds.get(turn.seed, False) or same
        return [seed for seed, made in seeds.items() if not made]

    def compare(self, reply_id: str) -> dict[str, Any]:
        """The replies to the message `reply_id` answers, on every branch, oldest first:
        grouped by their settings (all but the seed), what's the same in all, where two
        replies with the same seed in different groups part, and, for the current message,
        what /regen same would make. Reads only; the head stays."""
        conversation = self._require_conversation()
        message = conversation.turns[conversation.turns[reply_id].parent_id or ""]
        replies = [
            t for t in conversation.replies_to(message.turn_id) if t.call_id in conversation.calls
        ]
        calls = [conversation.calls[t.call_id or ""] for t in replies]
        values = [setting_values(call) for call in calls]
        names = sorted(set().union(*values))
        differ = [n for n in names if any(v.get(n) != values[0].get(n) for v in values)]
        groups: list[dict[str, Any]] = []
        group_of = []
        for v in values:
            key = {n: v.get(n) for n in differ}
            if key not in groups:
                groups.append(key)
            group_of.append(groups.index(key))
        notes = self.marks_and_notes()
        newest = conversation.newest_replies()
        on_head_path = {t.turn_id for t in conversation.path_to(conversation.head)}
        out_replies = []
        for k, (turn, call) in enumerate(zip(replies, calls, strict=True), 1):
            annotations = notes.get(turn.turn_id, {})
            out_replies.append(
                {
                    "k": k,
                    "call_id": turn.call_id,
                    "turn_id": turn.turn_id,
                    "text": turn.text,
                    "seed": turn.seed,
                    "steering_scale": call["settings"].get("steering_scale", {}).get("value"),
                    "stop_type": call.get("stop_type"),
                    # What the status line counts: the output IDs, as the record has them.
                    "output_tokens": len(call["output_ids"]),
                    "group": group_of[k - 1],
                    "marks": [
                        {"mark_id": m.get("mark_id"), "label": m["label"]}
                        for m in annotations.get("marks", [])
                    ],
                    "notes": [
                        {"note_id": n.get("note_id"), "text": n["text"]}
                        for n in annotations.get("notes", [])
                    ],
                    "current": turn.turn_id in on_head_path,
                    "later_turns": len(conversation.path_to(newest[turn.turn_id].turn_id))
                    - len(conversation.path_to(turn.turn_id)),
                    **reasoning_fields(turn, call),
                    **prefilled_fields(call),
                    **({"continues": turn.continues} if turn.continues else {}),
                }
            )
        # A prefilled reply starts with its prefill, so its IDs and text are compared from
        # there: a place counts the prefill's tokens and characters.
        given = [thinking.prefill_of(call) for call in calls]
        ids = [prefill_ids(call, self.tokenizer) + call["output_ids"] for call in calls]
        pairs = []
        for i, a in enumerate(calls):
            for j in range(i + 1, len(calls)):
                b = calls[j]
                if group_of[i] == group_of[j] or replies[i].seed != replies[j].seed:
                    continue
                same = ids[i] == ids[j]
                token = None if same else first_difference(ids[i], ids[j])
                texts = (given[i] + a["output_text"], given[j] + b["output_text"])
                shorter = min(len(ids[i]), len(ids[j]))
                # A thinking reply is cut in its answer, and not when the reasoning differs.
                thinking_pair = "thinking_format" in a or "thinking_format" in b
                differs = replies[i].reasoning != replies[j].reasoning
                answers = (replies[i].text, replies[j].text)
                if token is None or thinking_pair and (differs or answers[0] == answers[1]):
                    cut = None
                elif thinking_pair:
                    cut = first_difference(*answers)
                elif given[i] != given[j]:
                    cut = first_difference(*texts)
                else:
                    n = len(ids[j]) - len(b["output_ids"])
                    cut = (
                        len(given[j]) + self._chars_before(b, token - n)
                        if token >= n
                        else first_difference(*texts)
                    )
                pairs.append(
                    {
                        "seed": replies[i].seed,
                        "a": a["call_id"],
                        "b": b["call_id"],
                        "first_different_token": token,
                        # One stops where the other goes on: its text begins the other's.
                        # (its end token, if any, is where the IDs part).
                        "prefix": token is not None
                        and token >= shorter - 1
                        and (texts[1].startswith(texts[0]) or texts[0].startswith(texts[1])),
                        "first_different_char": cut,
                    }
                )
                if thinking_pair:
                    pairs[-1]["reasoning_differs"] = differs
        head = conversation.turns.get(conversation.head or "")
        again = None
        if head is not None and head.role == "assistant" and head.parent_id == message.turn_id:
            seeds = self.seeds_to_make(message.turn_id)
            now = self.current_values()
            changed = {n: now[n] for n in sorted(now) if any(v.get(n) != now[n] for v in values)}
            again = {"seeds": seeds, "now": changed} if seeds else None
        return {
            "message": {"turn_id": message.turn_id, "text": message.text},
            "replies": out_replies,
            "groups": [{"settings": key} for key in groups],
            "same": {n: values[0].get(n) for n in names if n not in differ},
            "same_prompt": all(c["prompt_ids"] == calls[0]["prompt_ids"] for c in calls),
            "pairs": pairs,
            "again": again,
        }

    def _chars_before(self, call: dict[str, Any], token: int) -> int:
        """How many characters of a reply's text its first `token` output tokens make."""
        assert self.tokenizer is not None
        text = self.tokenizer.decode(call["output_ids"][:token]).rstrip("\ufffd")
        return min(len(text), len(call["output_text"]))

    def regen(
        self,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
        seed: int | None = None,
    ) -> CallOutcome:
        """Another reply to the current message, as a new branch, with `seed` (default
        `regen_seed()`)."""
        self._check_weights()
        reply, user, first, next_seed = self._regen_start()
        seed = next_seed if seed is None else seed
        return self.call(
            user,
            seed=Setting(seed, "regen"),
            regen_of=first.call_id,
            on_text=on_text,
            cancel=cancel,
            back_to=reply.turn_id,  # a failed regeneration leaves you where you were
        )

    def continue_reply(
        self,
        text: str,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> CallOutcome:
        """The current reply with its answer replaced by `text`, which the model goes on
        from, as a new branch with the next seed, as /regen's: the call's prefill is
        `continue_prefill`'s. The chat's own prefill doesn't change."""
        self._check_weights()
        prefill = self.continue_prefill(text)
        reply, user, first, seed = self._regen_start("continue")
        return self.call(
            user,
            seed=Setting(seed, "regen"),
            regen_of=first.call_id,
            on_text=on_text,
            cancel=cancel,
            back_to=reply.turn_id,  # a failed one leaves you on the reply you edited
            prefill=Setting(prefill, "continue"),
            continues=reply.turn_id,
        )

    def continue_document(
        self,
        text: str,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
    ) -> CallOutcome:
        """/continue in continuation mode: the current model part replaced by `text`, which
        joins your part before it as an edit, and the model goes on from there with the next
        seed, as /regen's."""
        _reply, original, _first, seed = self._regen_start("continue")
        return self.edit(original.text + text, on_text, cancel, seed=Setting(seed, "regen"))

    def continue_prefill(self, text: str) -> str:
        """/continue's prefill: the current reply's text before its answer, then `text`.
        A ConfigError when there's no reply, no answer, or no telling where it starts, or
        when the prefill ends with the start of a stop string."""
        conversation = self._require_conversation()
        reply = self._regen_start("continue")[0]
        call = conversation.calls[reply.call_id or ""]
        if "thinking_format" in call and "incomplete_output_ids" in call["flags"]:
            raise ConfigError(
                "Some of this reply's output token IDs are missing, so where its answer starts "
                "isn't known. Set a prefill to start the reply another way."
            )
        before = thinking.before_answer(call)
        if before is None:
            raise ConfigError(
                "This reply has no answer to edit. Set a prefill to start its reasoning "
                "another way."
            )
        check_prefill_stop(before + text, conversation.profile.stop, "/continue")
        return before + text

    def edit(
        self,
        text: str,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
        drop: Sequence[int] = (),
        seed: Setting | None = None,
    ) -> CallOutcome:
        """Replace the current message with `text`, as a new branch, and get a reply. `drop`:
        the attachments to leave out, by their place in the message, from 1. `seed`
        replaces the profile's seed for this call, as `say`'s does."""
        conversation = self._require_conversation()
        self._check_weights()
        reply = conversation.current_reply("edit the message of")
        assert reply.parent_id is not None
        original = conversation.turns[reply.parent_id]
        if not text and conversation.profile.mode == "continuation":
            self._check_something_to_continue(conversation, original.parent_id)
        n = len(original.attachments)
        for i in drop:
            if not n:
                raise ConfigError(f"--drop {i}: this message has no attachments.")
            if not 1 <= i <= n:
                raise ConfigError(
                    f"--drop {i}: this message has {counted(n, 'attachment')}. "
                    f"Use a number from 1 to {n}."
                )
        kept = [a for i, a in enumerate(original.attachments, 1) if i not in drop]
        # The attachments are kept, but those dropped; the new text is searched again.
        attached, refused = self._block(text, kept, original.parent_id, True)
        user = conversation.add_turn(
            "user", "edit", text, original.parent_id, edit_of=original.turn_id, **attached
        )
        conversation.head = user.turn_id
        # A failed edit leaves you where you were.
        return self.call(
            user, seed=seed, on_text=on_text, cancel=cancel, back_to=reply.turn_id, refused=refused
        )

    def undo(self) -> Turn | None:
        """Move back past the last exchange. Returns the new head (None at the start). The
        undone turns stay in the log; the next message branches from the new head."""
        conversation = self._require_conversation()
        reply = conversation.current_reply("undo")
        assert reply.parent_id is not None
        return conversation.move_head(conversation.turns[reply.parent_id].parent_id, "undo")

    def _profile_documents(self, profile: Profile, where: str = "chat") -> None:
        """A profile's `search` list names documents in the library: one that isn't there
        is refused when a chat starts, naming the key."""
        for name in profile.search:
            state = library_state(self.root, name)
            if state == "missing":  # each front end its way to add it
                problem = {"document": name, "state": "profile_missing", "profile": profile.name}
                raise SearchRefused([problem], where=where)
            if state == "unreadable":  # a link, or a manifest Clarity can't read: why
                try:
                    library_manifest(self.root, name)
                except Unreadable as e:  # each front end its way out, and the profile's key
                    problem = {**unreadable_problem(name, e), "profile": profile.name}
                    raise SearchRefused([problem], where=where) from None
                except DocumentRefused as e:  # a linked folder: its own way out
                    raise ConfigError(f"Profile {profile.name} searches {name}. {e}") from None

    def set_search(self, names: list[str]) -> dict[str, Any]:
        """The documents this chat searches, from now on; logged as a `search` record with
        the whole list. A document being added must be in the library and readable; one
        already in the list stays whatever its state, and Send refuses until it's stopped
        (so "Search it" can never write a copy and be refused for another
        document)."""
        conversation = self._require_conversation()
        profile = conversation.profile
        if profile.mode != "chat":  # no search in text mode
            raise ConfigError(searching_needs_chat(profile))
        for name in names:
            checked_library_name(name)
            if name in conversation.searching:
                continue
            state = library_state(self.root, name)
            if state == "missing":
                raise DocumentRefused(f"{name} isn't in your documents.")
            if state == "unreadable":  # refused, saying why, and each front end its way out
                try:
                    library_manifest(self.root, name)  # a linked folder: its own refusal
                except Unreadable as e:
                    raise SearchRefused([unreadable_problem(name, e)]) from None
            if state == "ready":
                try:
                    library_parts(self.root, name)  # read as untrusted
                except Stale as e:  # gone under the quick check
                    raise SearchRefused([{"document": name, "state": e.state}]) from None
                except Unreadable as e:  # not the parts it built: add it again
                    raise SearchRefused([unreadable_problem(name, e)]) from None
        if named_twice(names) is not None:
            raise ConfigError("Name each document once.")
        conversation.searching, conversation.searching_origin = list(names), "chat"
        return conversation.log.append(
            {
                "type": "search",
                "conversation_id": conversation.conversation_id,
                "documents": list(names),
            }
        )

    def budget(self, conversation: Conversation | None = None) -> tuple[int, str]:
        """Search's budget for this chat's next message, and where it comes from: the chat,
        the profile, or Clarity's default."""
        budget = (conversation or self._require_conversation()).search_values()["budget"]
        return budget.value, budget.origin

    def aside(self) -> int:
        """What a suggested start leaves free for search: the budget, when this chat searches
        any document; else 0."""
        conversation = self.conversation
        return self.budget()[0] if conversation is not None and conversation.searching else 0

    def search_warnings(self, conversation: Conversation) -> list[dict[str, Any]]:
        """What /search says before a message is sent: bge-m3 not fetched, for a chat
        that searches by meaning. A file check: nothing starts."""
        meaning = conversation.searching and conversation.search_method == "meaning"
        return [{"state": "no_embedder"}] if meaning and not self.embedder().fetched() else []

    def searching(self, conversation: Conversation | None = None) -> list[dict[str, Any]]:
        """The documents this chat searches, each with its state: ready, missing or
        unreadable (with why). A control token is said when a message finds its part."""
        conversation = conversation or self.conversation
        if conversation is None:
            return []
        found = []
        for name in conversation.searching:
            state = library_state(self.root, name)
            entry: dict[str, Any] = {"name": name, "state": state}
            try:
                if state == "ready":
                    self._parts_read(name)
                elif state == "unreadable":  # why, as /documents says it
                    library_manifest(self.root, name)
            except Stale as e:  # gone under the quick check: its state
                entry["state"] = e.state
            except DocumentRefused as e:  # a manifest or parts Clarity can't read: the reason
                problem = unreadable_problem(name, e)
                entry.update(state="unreadable", why=problem["why"], add_again=problem["add_again"])
            found.append(entry)
        return found

    def _parts_read(self, name: str) -> None:
        """A ready document's parts read and checked, kept by build ID and parts.jsonl's
        size and time: /state asks often, and parts that changed are read (and refused)."""
        manifest = library_manifest(self.root, name)
        stamp = library_parts_stamp(self.root, name)  # None: the read below says why
        key = (manifest["build_id"], stamp)
        if stamp is None or key not in self._parts_checked:
            try:
                library_parts(self.root, name, manifest)
                self._parts_checked[key] = None
            except DocumentRefused as e:
                self._parts_checked[key] = e
        if (refused := self._parts_checked[key]) is not None:
            raise refused

    def set_setting(
        self, name: str, text: str, on_start: Callable[[], None] | None = None
    ) -> dict[str, Any]:
        """Change a setting for this conversation (`text` empty: back to its base). It's
        checked like a profile, and logged as a `settings` record with every /set value.
        What else happens depends on the setting:
        - A search key applies from the next message. search_method words stops the embedder.
        - A new ctx_size starts the model again. It becomes the chat's only once that start
          works: a refused start leaves the old size running.
        - A new strength starts the model again on llama.cpp. Transformers steers each call,
          so it starts nothing.

        `on_start` says a start is under way. On llama.cpp the backend calls it once the
        weights file is found and the vector passes its checks, just before the old server
        stops; a file whose modified time changed calls it before its hash instead, since
        that takes a while, even if the file then fails its check. On Transformers it calls
        it once a new ctx_size passes the positions check, though nothing reloads. It isn't
        called for a value refused before any start, or on llama.cpp when the same server
        runs on at the same size and steering, unless the file was hashed first."""
        conversation = self._require_conversation()
        if name not in (*SETTING_NAMES, *CHAT_KEYS, "ctx_size", "label_set"):
            known = [*SETTING_NAMES, *CHAT_KEYS, "ctx_size", "label_set"]
            raise ConfigError(f"/set: unknown setting {name!r}. Known: {joined(known)}.")
        if name in CHAT_KEYS and conversation.profile.mode != "chat":  # no search in text mode
            raise ConfigError(searching_needs_chat(conversation.profile))
        chat = dict(conversation.chat_settings)
        if name == "label_set" and len(text.split(maxsplit=1)) > 1:  # /set label_set takes one name
            rest = text.split(maxsplit=1)[1]
            raise ConfigError(
                f"/set: label_set takes one name, so {rest!r} is left over. "
                "Usage: /set label_set [NAME]"
            )
        if text:  # a set's name as typed: no TOML read
            chat[name] = text if name == "label_set" else parse_setting(name, text, "/set")
        elif name in chat:
            del chat[name]
        else:
            raise ConfigError(f"{name} isn't set in this chat. Usage: /set NAME VALUE")
        if name == "label_set":
            return self._set_label_set(conversation, chat)
        trial = self.checked_settings(chat, "/set")
        if name == "ctx_size":
            size = Setting(chat[name], "chat") if text else None
            self._resize(conversation, size, on_start)
        elif name == "steering_scale" and self.restarts_for(conversation, trial):
            self._restart(conversation, conversation.ctx_size, trial, on_start)
        conversation.chat_settings = chat
        if name == "search_method":
            self._free_embedder(conversation.search_method)
        return log_setting(conversation, name)

    def checked_settings(self, chat: dict[str, Any], where: str) -> dict[str, Setting]:
        """The settings this chat would run with if its /set values were `chat`, checked as
        a profile's are: the samplers together, and what the backend and the profile's
        steering take."""
        conversation = self._require_conversation()
        trial = {**conversation.profile.settings}
        trial.update({k: Setting(v, "chat") for k, v in chat.items() if k in SETTING_NAMES})
        check_samplers(trial, where)
        steered = conversation.profile.steering is not None
        check_backend_settings(trial, where, steered)
        check_prefill(
            trial["prefill"].value, conversation.profile.mode, conversation.profile.stop, where
        )
        return trial

    def _set_label_set(self, conversation: Conversation, chat: dict[str, Any]) -> dict[str, Any]:
        """`/set label_set NAME`: the set as the file has it now. With no name, back to the
        set the chat started with, as logged. The record carries the set now in
        force."""
        if "label_set" in chat:
            label_set = Setting(label_set_snapshot(self.root, chat["label_set"], "/set"), "chat")
        else:
            label_set = conversation.label_base
        conversation.label_set, conversation.chat_settings = label_set, chat
        return conversation.log.append(
            {
                "type": "settings",
                "conversation_id": conversation.conversation_id,
                "name": "label_set",
                "value": chat.get("label_set"),
                "chat_settings": chat,
                "label_set": label_set.value,
            }
        )

    def restarts_for(self, conversation: Conversation, settings: dict[str, Setting]) -> bool:
        """Whether `settings` need the chat's model started again: on llama.cpp, a strength
        that isn't the one in force. Transformers steers each call."""
        return conversation.profile.backend == "llama.cpp" and steering.start_key(
            self.start_steering(conversation.profile, settings)
        ) != steering.start_key(self.start_steering(conversation.profile, conversation.settings))

    def _resize(
        self,
        conversation: Conversation,
        size: Setting | None,
        on_start: Callable[[], None] | None = None,
    ) -> None:
        """Run the chat's model at `size` (None: the base), starting it again if the size
        is new. `conversation.ctx_size` changes only after the start worked: on a failure
        start_model's restore runs the old size again, or says it couldn't."""
        size = size or conversation.ctx_base
        self._restart(conversation, size, conversation.settings, on_start)
        conversation.ctx_size = size

    def _restart(
        self,
        conversation: Conversation,
        size: Setting,
        settings: dict[str, Setting],
        on_start: Callable[[], None] | None = None,
    ) -> None:
        """Run the chat's model at `size`, steered as `settings` say, starting it again if
        either is new. On llama.cpp the model file and its lock entry are checked first, as
        for a new chat (see rechecked_lock). A refusal leaves the server running as it was,
        unless the file it runs on changed in place (see weights_changed): then it stops.
        `on_start` is called once: before a hash of the file, which takes a while, or else as
        the backend starts the model."""
        model, entry, weights = self.model, self.model_lock, self.weights
        tokenizer, template_tokenizer = self.tokenizer, self.template_tokenizer
        assert model and weights and tokenizer and template_tokenizer  # a chat runs
        said_start: list[bool] = []

        def starting() -> None:
            if on_start and not said_start:
                said_start.append(True)
                on_start()

        if conversation.profile.backend == "llama.cpp":
            try:
                entry, weights, rechecked = self.rechecked_lock(model, starting)
            except ConfigError as e:
                if said := self.backend.weights_changed():  # a moved pin's refusal won't say
                    raise BackendError(f"{e} {said} {READS_THE_FILE}", server_stopped=True) from e
                raise
            if rechecked:
                conversation.start_warnings.append(rechecked)
        running = Prepared(
            conversation.profile, model, entry, weights,
            tokenizer, template_tokenizer, self.template,
        )  # fmt: skip
        # None at the same size: the server runs on, and so do its warnings.
        started = self.start_model(running, size, settings, starting)
        conversation.started_server = started or conversation.started_server

    def _check_weights(self) -> None:
        """Before a call in a chat begins its turn or record: refuse it, and stop the model,
        if the running model's file changed in place (see weights_changed). The backend
        checks again as it sends, for any caller that doesn't come through here."""
        if said := self.backend.weights_changed():
            raise changed_under_server(said)

    def rechecked_lock(
        self, model: ModelEntry, before_hash: Callable[[], None] | None = None
    ) -> tuple[dict[str, Any], Path, str | None]:
        """For a llama.cpp start inside a chat: the model's lock entry read again, refused
        if its pins moved, and its GGUF checked as a new chat checks it (recheck_weights).
        The GGUF can change while a chat runs (a fetch in another terminal, a copy over it),
        and the next call must not log the old file's sha256 for it. Returns the entry, the
        GGUF and recheck_weights' line, or None. `before_hash`: recheck_weights'."""
        entry = lock_entry(self.root, model)
        weights, rechecked = recheck_weights(self.root, entry, "The model file's", before_hash)
        return entry, weights, rechecked

    def history(
        self, conversation: Conversation | None = None, at: str | None = None
    ) -> list[dict[str, Any]]:
        """The conversation from its start to `head` (or to the turn `at`): each turn with
        its current marks and notes. What a front end needs to draw the chat, without reading
        the log. /state passes the conversation it holds: another thread can be switching it."""
        conversation = conversation or self._require_conversation()
        notes = marks_and_notes(read_records(conversation.log.path, annotation_line))
        return [
            {
                "turn_id": t.turn_id,
                "role": t.role,
                "origin": t.origin,
                "text": t.text,
                **reasoning_fields(t, conversation.calls.get(t.call_id or "") or {}),
                **prefilled_fields(conversation.calls.get(t.call_id or "") or {}),
                "call_id": t.call_id,
                "regen_of": t.regen_of,
                "edit_of": t.edit_of,
                **({"continues": t.continues} if t.continues else {}),
                **({"attachments": summaries(t.attachments)} if t.attachments else {}),
                **({"found": found_summary(t.found)} if t.found is not None else {}),
                **({"track": read} if (read := tracked_reading(conversation, t)) else {}),
                "marks": [
                    {"mark_id": m.get("mark_id"), "label": m["label"]}
                    for m in notes.get(t.turn_id, {}).get("marks", [])
                ],
                "notes": [
                    {"note_id": n.get("note_id"), "text": n["text"]}
                    for n in notes.get(t.turn_id, {}).get("notes", [])
                ],
            }
            for t in conversation.path_to(at or conversation.head)
        ]

    def marks_and_notes(self) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Each reply's current marks and notes, read from this conversation's log."""
        conversation = self._require_conversation()
        return marks_and_notes(read_records(conversation.log.path, annotation_line))

    def set_title(self, title: str) -> dict[str, Any]:
        """Name this conversation in the chat list. Without one, the list shows the first
        words of the first message; no model is ever asked for a title."""
        conversation = self._require_conversation()
        return conversation.log.append(
            {"type": "title", "conversation_id": conversation.conversation_id, "title": title}
        )

    def switch(self, turn_id: str) -> tuple[Turn, dict[str, Any] | None]:
        """Go to another branch: the newest reply on the branch that starts at `turn_id`
        (a turn ID from /branches). Nothing is sent. In a resumed conversation, also
        returns (and logs in the `head` record) whether that reply's prompt renders to the
        same token IDs today."""
        conversation = self._require_conversation()
        if turn_id not in conversation.turns:
            raise ConfigError(f"This conversation has no turn {turn_id}. /branches lists them.")
        reply = conversation.newest_replies().get(turn_id)
        if reply is None:
            raise ConfigError(f"Turn {turn_id} has no reply to go to.")
        render = self.check_render(conversation, reply) if conversation.resumed else None
        extra = {"render": render} if render else {}
        head = conversation.move_head(reply.turn_id, "switch", **extra)
        assert head is not None
        return head, render

    def annotate(
        self, kind: str, text: str, call: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """A `mark`, `unmark` or `note` on the current reply, or on `call`'s reply. See
        `annotate_call`."""
        conversation = self._require_conversation()
        if call is None:
            reply = conversation.current_reply(kind)
            call_id, turn_id = reply.call_id, reply.turn_id
        elif not call.get("turn_id"):
            raise ConfigError(f"Call {call['call_id']} failed, so it has no reply to {kind}.")
        else:
            call_id, turn_id = call["call_id"], call["turn_id"]
        about = {
            "conversation_id": conversation.conversation_id,
            "call_id": call_id,
            "turn_id": turn_id,
        }
        return annotate_call(conversation.log, about, kind, text, "live")

    def build_prompt(
        self,
        user_turn: Turn,
        conversation: Conversation | None = None,
        prepared: Prepared | None = None,
        prefill: str | None = None,
    ) -> Prompt:
        """The prompt for `user_turn`, ending with `prefill` or else the chat's, with the
        running model's tokenizers, or `prepared`'s (to check a conversation before its model
        starts)."""
        conversation = conversation or self._require_conversation()
        tokenizer = prepared.tokenizer if prepared else self.tokenizer
        template_tokenizer = prepared.template_tokenizer if prepared else self.template_tokenizer
        assert tokenizer is not None
        path = prompt_turns(conversation, user_turn)
        turns = [(t.role, t.content) for t in path]
        reasoning = [t.reasoning for t in path]
        if prefill is None:
            prefill = conversation.settings["prefill"].value
        profile = conversation.profile
        prompt = build_prompt(tokenizer, profile, turns, template_tokenizer, reasoning, prefill)
        for i, t in enumerate(path):  # control tokens in an attachment: name it
            found = [
                {"index": n, "name": a["name"], "tokens": tokenizer.flagged_in(a["text"])}
                for n, a in enumerate(t.attachments)
            ]
            found = [f for f in found if f["tokens"]]
            for entry in prompt.special_in_content:
                if found and entry["in"] == f"turn {i + 1} ({t.role})":
                    entry["attachments"] = found
        return prompt

    def misfit(
        self, user_turn: Turn, prompt: Prompt, spans: Any, max_tokens: int, waiting: bool
    ) -> ContextError | None:
        """The call's refusal when `prompt` and `max_tokens` don't fit the context, or None.
        `waiting`: the message's attachments wait as chips, so removing one is the advice."""
        conversation = self._require_conversation()
        n_ctx = self.backend.n_ctx
        over = -room_left(n_ctx, len(prompt.ids), max_tokens)
        if over <= 0:
            return None
        of_them = attached_tokens(spans, conversation, user_turn)
        advice = SENTENCES["remove_waiting" if waiting else "stop_advice"]
        # max_tokens as typed, a setting; the counts with separators.
        return ContextError(
            f"The prompt is {len(prompt.ids):,} tokens{of_them}; with max_tokens "
            f"{max_tokens} it doesn't fit in the context of {n_ctx:,} tokens. Nothing "
            f"was sent. {SENTENCES['too_long'].format(over=f'{over:,}')} {advice}"
        )

    def check_fit(
        self, max_tokens: Sequence[int], prefills: Sequence[str | None] = (None,)
    ) -> None:
        """Refuse, as the call would, the first of `max_tokens` with which a reply to the
        current message wouldn't fit, at each of `prefills` (None: the chat's): so /sweep
        refuses before it makes anything."""
        conversation = self._require_conversation()
        message = conversation.current_reply("regenerate").parent_id
        assert message is not None
        user = conversation.turns[message]
        for prefill in prefills:
            prompt = self.build_prompt(user, prefill=prefill)
            spans = self.message_spans(user, prompt)
            for value in max_tokens:
                if error := self.misfit(user, prompt, spans, value, waiting=False):
                    raise error

    def message_spans(
        self, user_turn: Turn, prompt: Prompt, failures: list[str] | None = None
    ) -> list[dict] | dict[str, str]:
        """Where each message sits in `prompt` (render.message_spans), with turn IDs."""
        conversation = self._require_conversation()
        assert self.tokenizer is not None
        path = prompt_turns(conversation, user_turn)
        written = None
        if conversation.profile.mode == "continuation":
            written = [written_facts(conversation.calls.get(t.call_id or "")) for t in path]
        return message_spans(
            self.tokenizer,
            conversation.profile,
            [(t.role, t.content) for t in path],
            [t.turn_id for t in path],
            prompt,
            self.template_tokenizer,
            [added_ranges(t.text, t.attached_fields()) for t in path],
            [t.reasoning for t in path],
            failures,
            written,
        )

    @staticmethod
    def resolve_settings(
        settings: dict[str, Setting], seed: Setting | None = None
    ) -> tuple[dict[str, Setting], bool]:
        """Settings for one call with a concrete seed, and whether it was drawn."""
        settings = dict(settings)
        if seed is not None:
            settings["seed"] = seed
            return settings, False
        if settings["seed"].value == "random":
            settings["seed"] = Setting(secrets.randbelow(SEED_MAX + 1), settings["seed"].origin)
            return settings, True
        return settings, False

    def _check_yours(self, prompt: Prompt, edited: Turn) -> None:
        """A /continue prompt's control-token check reads the prefill's text but not its
        markers: the edited reply's markers before its answer are the model's own. The
        reasoning it keeps goes back as text, where control-token text would read as a
        control token, so it's checked as your text is."""
        assert self.tokenizer is not None and self.conversation is not None
        call = self.conversation.calls[edited.call_id or ""]
        parts = thinking.parts_before_answer(call) or []
        before = "".join(part["text"] for part in parts)
        texts = [p["text"] for p in parts if p["kind"] != thinking.MARKER]
        texts.append(prompt.prefill[len(before) :])
        tokens = list(dict.fromkeys(t for text in texts for t in self.tokenizer.flagged_in(text)))
        found = [e for e in prompt.special_in_content if e["in"] != "prefill"]
        if tokens:
            found.append({"in": "prefill", "tokens": tokens})
        prompt.special_in_content[:] = found

    def call(
        self,
        user_turn: Turn,
        seed: Setting | None = None,
        regen_of: str | None = None,
        on_text: OnText | None = None,
        cancel: threading.Event | None = None,
        back_to: str | None = None,
        refused: SearchRefused | None = None,
        prefill: Setting | None = None,
        continues: str | None = None,
    ) -> CallOutcome:
        """Get the reply to `user_turn`. If the call fails, `head` goes to `back_to`
        (default: before the message, which becomes a dead branch). `refused`: a search's
        refusal, logged as this call's failure. `prefill`: this call's, not the chat's;
        `continues`: the reply /continue edits."""
        conversation = self._require_conversation()
        profile = conversation.profile
        assert self.model is not None and self.tokenizer is not None
        self._log_server_start()
        call_id = new_id("call")
        settings, seed_drawn = self.resolve_settings(conversation.settings, seed)
        if prefill is not None:
            settings["prefill"] = prefill
        values = {name: s.value for name, s in settings.items()}
        steer = self.steering_for(profile, values)
        tracked = [
            tracking.Tracked(t.file, vector, layers)
            for t, (vector, layers) in zip(profile.track, profile.tracked, strict=True)
        ]
        record: dict[str, Any] = {
            "type": "call",
            "conversation_id": conversation.conversation_id,
            "call_id": call_id,
            "parent_id": user_turn.turn_id,
            "regen_of": regen_of,
            **({"run": conversation.run} if conversation.run else {}),
            "profile": profile.to_json(),
            "settings": {k: s.to_json() for k, s in settings.items()},
            "seed_drawn": seed_drawn,
            "backend": self.backend.describe(),
            "model": {
                **self.model.to_json(),
                # a safetensors-route model has none
                **(
                    {
                        "gguf_sha256": self.model_lock["gguf"]["sha256"],
                        "gguf_path": self.model_lock["gguf"]["path"],
                    }
                    if "gguf" in self.model_lock
                    else {}
                ),
                "converted_with": {
                    "llama_cpp": self.model_lock.get("llama_cpp"),
                    "converter": {
                        k: v
                        for k, v in self.model_lock.get("converter", {}).items()
                        if k != "packages"
                    },
                },
            },
            "recommended": (
                (conversation.logged_recommended or self.model_lock.get("recommended"))
                if profile.use_recommended
                else None
            ),
            "template": self.template,
            "libraries": library_versions(),
            "client": client_git(),
            "n_ctx": self.backend.n_ctx,
            "stop": profile.stop,
            # Outside `request`, which replay compares: older steered calls replay as before.
            **({"vector_made_on": steer.vector.made_on} if steer is not None else {}),
        }
        restarted, conversation.start_warnings = conversation.start_warnings, []
        warnings = list(restarted)
        spans_failed: list[str] = []  # an error, not a known limit: flagged
        try:
            prompt = self.build_prompt(user_turn, prefill=values["prefill"])
            if profile.mode == "continuation":
                check_prefill_stop(prompt.text, profile.stop, "This chat", "document")
            if continues is not None:
                self._check_yours(prompt, conversation.turns[continues])
            record.update(
                template=prompt.template,  # with the date the template wrote, if it wrote one
                bos=prompt.bos,
                prompt_text=prompt.text,
                prompt_ids=prompt.ids,
                n_prompt_client=len(prompt.ids),
                special_tokens_in_content=prompt.special_in_content,
                message_spans=self.message_spans(user_turn, prompt, spans_failed),
            )
            # Refused with the prompt recorded, as a ContextError is: nothing is sent.
            if refused is not None:
                raise refused
            self._control_tokens_in_found(user_turn)
            new_message = self.tokenizer.flagged_in(user_turn.text)
            if new_message:
                warnings.append(
                    f"Your message contains {joined(new_message)}: {READ_AS_ONE_TOKEN}. The "
                    "prompt's token IDs, in the call's details, show them."
                )
            for a in user_turn.attachments:
                if a["control_tokens"]:
                    warnings.append(
                        f"{a['name']} contains {joined(a['control_tokens'])}: "
                        f"{READ_AS_ONE_TOKEN}. It's sent as it is."
                    )
            n_ctx = self.backend.n_ctx
            # Only a failed send puts its attachments back as chips, so removing one is
            # advice you can follow only then: not after /regen or /edit.
            waiting = back_to is None and bool(user_turn.attachments)
            spans = record["message_spans"]
            if error := self.misfit(user_turn, prompt, spans, values["max_tokens"], waiting):
                raise error
            if len(prompt.ids) > CONTEXT_WARN_FRACTION * n_ctx:
                warnings.append(
                    f"The prompt uses {len(prompt.ids):,} of {n_ctx:,} context tokens "
                    f"({len(prompt.ids) / n_ctx:.0%})."
                )
            if cancel is not None and cancel.is_set():  # cancelled while the prompt was built
                result = Result(
                    text="",
                    token_ids=[],
                    stop_type="cancelled",
                    cancelled_during="prompt",
                    flags=["cancelled"],
                )  # never sent, so it tracked nothing
            else:
                chat = profile.mode == "chat"  # text mode: the reply stays whole
                pieces = (
                    streamer(on_text, self.tokenizer, self.backend, chat, record)
                    if on_text
                    else None
                )
                result = self.backend.complete(
                    prompt.ids,
                    values,
                    profile.stop,
                    on_text=pieces[0] if pieces else None,
                    cancel=cancel,
                    steering=steer,
                    track=tracked or None,
                    seam=bool(values["prefill"]) or profile.mode == "continuation",
                )
                # A cancel before the first token shows nothing: not even the prefill.
                if pieces and (result.stop_type != "cancelled" or result.token_ids):
                    pieces[1]()
            if result.stop_type == "cancelled" and not result.token_ids:
                raise CancelledBeforeReply("Stopped before the reply started.", result)
        except (ContextError, BackendError, ConfigError) as e:
            partial = e.partial if isinstance(e, BackendError) else None
            if partial is not None:
                record.update(result_fields(partial)[0])
                labelled(record, profile)
            record["error"] = f"{type(e).__name__}: {e}"
            record["warnings"] = warnings
            # A failed call shows only its error: a restart's lines wait for the next reply.
            conversation.start_warnings = [*restarted, *conversation.start_warnings]
            # As logged (with its time), so it reads the same live and after a resume.
            record = conversation.log.append(record)
            # A failed message names its call, so a resume shows it in /prompt as the chat did.
            conversation.calls[call_id] = record  # readable by its ID (/prompt CALL_ID)
            failed = {"call_id": call_id} if back_to is None else {}
            conversation.move_head(back_to or user_turn.parent_id, "failed", **failed)
            if back_to is None:  # a message, sent and failed
                conversation.last_call = record  # /prompt shows the failed message's call
                conversation.unanswered = {"turn_id": user_turn.turn_id, "text": user_turn.text}
                conversation.pending = list(user_turn.attachments)  # waiting again
                conversation.resume_differ = None  # it used the resumed one up
            elif regen_of is None:  # a failed edit: as a resume reads it, the last turn
                conversation.unanswered = None
            raise
        fields, server_prompt = result_fields(result)
        record.update(fields)
        labelled(record, profile)
        ignored = [e["name"] for e in result.not_applied if e.get("affects_output")]
        if ignored:
            record["flags"].append("not_applied")
            name = "Transformers" if self.backend.name == "transformers" else self.backend.name
            warnings.append(
                f"{name} can't apply {joined(ignored)} as set, so they had no "
                "effect or ran differently. The settings list has the reasons."
            )
        if prompt.special_in_content:
            record["flags"].append("special_tokens_in_content")
        if spans_failed:
            record["flags"].append("message_spans_failed")
        chat = profile.mode == "chat"
        answer, reasoning = self._check_output(prompt.ids, result, server_prompt, record, chat)
        if reasoning is not None and not answer.strip() and result.stop_type != "cancelled":
            warnings.append(NO_ANSWER[result.stop_type == "limit"])
        record["warnings"] = warnings
        # The call record names the reply's turn, and is written before the turn record.
        reply_id = new_id("turn")
        record["turn_id"] = reply_id
        record = conversation.log.append(record)  # as logged, as after a resume
        reply = conversation.add_turn(
            "assistant",
            "model",
            answer,
            user_turn.turn_id,
            turn_id=reply_id,
            call_id=call_id,
            seed=values["seed"],
            regen_of=regen_of,
            reasoning=reasoning,
            continues=continues,
        )
        conversation.head = reply.turn_id
        conversation.unanswered = conversation.resume_differ = None
        conversation.last_call = conversation.calls[call_id] = record
        return CallOutcome(record, result, reply, warnings)

    def _control_tokens_in_found(self, user_turn: Turn) -> None:
        """A found part holding this model's control token stops the call: you
        didn't choose that text for this message, and a stray end-of-turn token ends your
        turn early. The refusal names the part and the way out."""
        assert self.tokenizer is not None
        problem = self._control_token_problem({"parts": found_in(user_turn.attached_fields())},
                                              self.tokenizer)  # fmt: skip
        if problem is not None:  # a found part holding the model's control token
            raise SearchRefused([problem], at_send=True)

    def _check_output(
        self,
        prompt_ids: list[int],
        result: Result,
        server_prompt: str | None,
        record: dict[str, Any],
        chat: bool,
        tokenizer: Tokenizer | None = None,
        call: dict[str, Any] | None = None,
    ) -> tuple[str, str | None]:
        """Checks that need the tokenizer: the server's decoding of the prompt, and whether
        the text matches the output IDs. On a model with a thinking format, the reply is
        split first, and its answer and reasoning (or None) returned; else its text. `call`:
        the call whose prompt is checked for an open think block; by default, `record`."""
        tokenizer, call = tokenizer or self.tokenizer, call if call is not None else record
        assert tokenizer is not None
        flags, checks = record["flags"], record["checks"]
        if server_prompt is not None:
            expected = tokenizer.decode(prompt_ids)
            ok = server_prompt == expected
            checks["prompt_echo"] = {"ok": ok}
            if not ok:
                checks["prompt_echo"].update(server=server_prompt, client=expected)
                flags.append("check_failed:prompt_echo")
        fmt, ids, prefill = (
            reply_format(tokenizer, chat, call),
            result.token_ids,
            thinking.prefill_of(call),
        )
        given: list[dict[str, Any]] = []  # the prefill's parts: the reply's start
        if fmt is None:
            answer, reasoning, spans = prefill + result.text, None, []
            if prefill:
                given = [{"kind": thinking.ANSWER, "chars": [0, len(prefill)], "text": prefill}]
            end = ids[-1:] if result.stop_type == "eos" else []  # the end token isn't one
            if thinking.control_ids(tokenizer) & set(ids[: len(ids) - len(end)]):
                flags.append("control_tokens_in_output")
            if chat and thinking.not_split(tokenizer, call):
                flags.append("reply_not_split")
        else:
            given, spans = thinking.split_reply(fmt, tokenizer, ids, result.token_texts, prefill)
            answer, reasoning = thinking.reply_parts(given, spans, fmt.name)
            record["thinking_format"], record["output_spans"] = fmt.name, spans
            if any(span["kind"] == thinking.OTHER for span in spans):
                flags.append("unplaced_output")
        if prefill:
            record["prefill_parts"] = given
            placed = all(part["kind"] != thinking.OTHER for part in given)
            checks["prefill_placed"] = {"ok": placed}
            if not placed:
                flags.append("check_failed:prefill_placed")
        # In a document, spaces and line breaks are text the next call sends.
        whole = (call.get("bos") or {}).get("mode") == "continuation"
        if not (answer if whole else answer.strip()):
            flags.append("empty_reply")
        compared = result.stop_type in ("eos", "limit") and "incomplete_output_ids" not in flags
        if result.stop_type in ("eos", "limit") and fmt is None:
            decoded = thinking.decoded(tokenizer, ids)
            if decoded != result.text:
                # e.g. text llama-server held back as a possible stop string when the limit hit
                flags.append("text_differs_from_ids")
                record["decoded_output_text"] = decoded
        elif compared and fmt is not None and fmt.name == thinking.THINK_TAGS:
            # Its spans are cut by character, so the reply's text is compared whole.
            decoded = tokenizer.decode(ids)
            if decoded != "".join(span["text"] for span in spans):
                flags.append("text_differs_from_ids")
                record["decoded_output_text"] = decoded
        elif compared:
            # Span by span: a marker's text and an `other` span's are the backend's own
            # rendering of special tokens, so only reasoning and the answer are compared.
            words = (thinking.REASONING, thinking.ANSWER)
            texts = [
                thinking.decoded(tokenizer, ids[slice(*span["tokens"])])
                if span["kind"] in words
                else span["text"]
                for span in spans
            ]
            if texts != [span["text"] for span in spans]:
                flags.append("text_differs_from_ids")
                record["decoded_output_text"] = "".join(texts)
        return answer, reasoning

    # --- replay ---------------------------------------------------------------------------

    def replay_current(
        self, cancel: threading.Event | None = None, call: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Replay the current reply's call, or `call`, on the running server."""
        conversation = self._require_conversation()
        if call is None:
            call_id = conversation.current_reply("replay").call_id
            assert call_id is not None
        else:
            call_id = call["call_id"]
        return self.replay(conversation.log.path, call_id, conversation.log, cancel=cancel)

    def _check_chat_steering(
        self, call_id: str, steer: steering.Steering | None, conversation: Conversation
    ) -> None:
        """Refuse a llama.cpp replay whose steering isn't the chat's server's:
        a strength the chat can set, or a vector or blocks it can't."""
        profile = conversation.profile
        running = self.start_steering(profile, conversation.settings)
        if steering.start_key(steer) == steering.start_key(running):
            return
        if steer is not None and (
            profile.vector is None
            or (steer.vector.sha256, steer.layers) != (profile.vector.sha256, profile.layers)
        ):
            raise ConfigError(
                f"Call {call_id} was steered with {steer.file}, blocks {joined(steer.layers)}, "
                "which this chat's model can't run. Resume its conversation to replay it there."
            )
        was = f"was steered ×{steer.scale}" if steer else "wasn't steered"
        runs = f"runs at ×{running.scale}" if running else "runs unsteered"
        raise ConfigError(
            f"Call {call_id} {was}, but this chat's model {runs}: llama.cpp applies a vector "
            f"when the model starts. Set steering_scale to {steer.scale if steer else 0} to "
            "replay it here."
        )

    def replay(
        self,
        log_path: Path,
        call_id: str,
        log: LogFile | None = None,
        flags_from: str = "",
        found: tuple[dict[str, Any], dict[str, Any] | None] | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Re-send a logged call's token IDs and request, compare the output, list what
        differs from the logged facts, and append a `replay` record to the same log.
        `found`: the call and server records, if the caller already read them. A cancelled
        replay compares and logs nothing."""
        if cancel is not None and cancel.is_set():  # a Stop kept while it waited its turn
            raise ConfigError(REPLAY_STOPPED)
        if self.conversation is not None:  # the chat's model, which the replay may run on
            self._check_weights()
        call, server = found or find_call(log_path, call_id)
        # Checked before anything starts: a log another program wrote can leave one out.
        missing = [field for field in REPLAY_NEEDS if field not in call]
        if missing:
            raise ConfigError(
                f"Call {call_id} can't be replayed: its record has no {', '.join(missing)}."
            )
        n_ctx = check_ctx_size(call["n_ctx"], f"{log_path}: call {call_id}'s context size")
        try:
            thinking.open_block(call)  # read again once the reply is in
        except ValueError as e:
            raise ConfigError(
                f"Call {call_id} can't be replayed: its {e} isn't one Clarity writes."
            ) from None
        bos = call.get("bos", {})  # a call logged before the record existed reads as text
        unwritten = None
        if not isinstance(bos, dict):
            unwritten = "bos"
        elif bos.get("mode") == "chat" and call["stop"] != []:
            # Chat mode sends no stop strings: llama-server would hold text back on one,
            # which the split of the reply doesn't undo.
            unwritten = "stop"
        if unwritten:
            raise ConfigError(
                f"Call {call_id} can't be replayed: its {unwritten} isn't one Clarity writes."
            )
        name = call["model"]["name"]
        described = call.get("backend") or {}
        backend_name = described.get("backend", "llama.cpp")
        if self.conversation is None:  # clarity replay: the call's file, under any name
            lock = read_lock(self.root)["models"]
            lock = {n: lock.get(n, {}) for n in self.models}
            used = model_for_call(call["model"], backend_name, lock)
            if used is None:
                raise ConfigError(no_model_for_call(call_id, call["model"]))
            name = used
        if name not in self.models:
            raise ConfigError(
                f"Call {call_id} used model {name!r}, which isn't in models.toml or "
                "local/models.toml."
            )
        model = self.models[name]
        entry, earlier = lock_entry(self.root, model), None
        if self.conversation is None and backend_name != "transformers":  # the call's GGUF
            sha256 = call["model"].get("gguf_sha256")
            entry, earlier, left = on_earlier_file(self.root, entry, sha256)
            if left and self.on_notice:  # the differences list the file; this says why
                self.on_notice(
                    f"Replayed on {name}'s current file: the earlier file this call was made "
                    f"with, {left[0]}, {left[1]}."
                )
        if self.conversation is not None and self.model is not None and self.model.name != name:
            raise ConfigError(
                f"Call {call_id} used {name}, but this conversation uses {self.model.name}. "
                "Resume the conversation it's from to replay it there."
            )
        if self.conversation is not None and n_ctx != self.backend.n_ctx:
            raise ConfigError(  # the size is a condition the chat can meet
                f"Call {call_id} ran with a context of {n_ctx:,} tokens, but this chat "
                f"uses {self.backend.n_ctx:,}. Set ctx_size to {n_ctx} to replay it here."
            )
        device = described.get("device") if backend_name == "transformers" else None
        weights = self.weights_for(backend_name, entry)
        steer = self.logged_steering(call, backend_name, weights)
        tracked, gone = self.logged_track(call, backend_name, weights)
        request = call["request"]
        if gone:  # replayed untracked
            request = {k: v for k, v in request.items() if k != "track"}
        if self.conversation is not None and backend_name == "llama.cpp":
            self._check_chat_steering(call_id, steer, self.conversation)
        # Read before the model starts, so a log missing them is refused first.
        tokenizer_pin = call["model"]["tokenizer_repo"], call["model"]["tokenizer_revision"]
        values = {k: v["value"] for k, v in call["settings"].items()}
        # the call's own size and steering, as logged
        self._start((backend_name, device), model, weights, n_ctx, steer)
        self.model, self.model_lock, self.weights = model, entry, weights
        tokenizer = self.load_tokenizer(*tokenizer_pin)
        result = self.backend.complete(
            call["prompt_ids"],
            values,
            call["stop"],
            request=request,
            cancel=cancel,
            steering=steer,
            track=tracked,
            seam=bool(values.get("prefill")) or bos.get("mode") == "continuation",
        )
        if result.stop_type == "cancelled":
            raise ConfigError(REPLAY_STOPPED)
        fields, server_prompt = result_fields(result)
        chat = bos.get("mode") == "chat"
        self._check_output(call["prompt_ids"], result, server_prompt, fields, chat, tokenizer, call)
        now_server = self.backend.server_record
        logged_facts = facts_from_call(call, server)
        now_facts = self._facts_now(model, entry)
        diffs = environment_diff(logged_facts, now_facts)
        if held := self.held_out_changes(call, gone, model):
            diffs["held_out"] = held
        missing = not_recorded(logged_facts, now_facts)
        comparison = compare_output(call, fields)
        # The open-block test reads the logged prompt_text, which nothing checks against the
        # prompt IDs sent: the same output IDs should split as the call's did.
        same_ids = call["output_ids"] == fields["output_ids"]
        if (
            same_ids
            and "output_spans" in call
            and call["output_spans"] != fields.get("output_spans")
        ):
            fields["flags"].append("split_differs")
        record: dict[str, Any] = {
            "type": "replay",
            "conversation_id": call["conversation_id"],
            "replay_id": new_id("replay"),
            "call_id": call_id,
            "model_used": model.name,  # the models.toml entry it ran on
            **({"earlier_gguf": {k: earlier[k] for k in ("path", "sha256")}} if earlier else {}),
            "server_id": (now_server or {}).get("server_id"),
            "flags_from": flags_from or "server.toml",
            "n_ctx_from": "the call's log",
            "logged_server_found": server is not None,
            **comparison,
            "unexplained_difference": unexplained(comparison["identical"], diffs),
            "differences": diffs,
            **({"not_recorded": missing} if missing else {}),
            "backend": self.backend.describe(),
            **{
                k: fields[k]
                for k in (
                    "output_text",
                    "output_ids",
                    "stop_type",
                    "stopping_word",
                    "flags",
                    "checks",
                    "request",
                    "backend_settings",
                    "not_applied",
                    "tokens_evaluated",
                    "tokens_predicted",
                    "timings",
                )
            },
            **{
                k: fields[k]
                for k in (
                    "decoded_output_text",
                    "logprobs",
                    "thinking_format",
                    "output_spans",
                    "prefill_parts",
                    "track",
                )
                if k in fields
            },
            **({"track_missing": gone} if gone else {}),
        }
        if tracked and comparison["identical"] and isinstance(fields.get("track"), list):
            record.update(tracking.compared(call["track"], fields["track"]))
        if not comparison["identical"]:
            record["logged_output_text"] = call["output_text"]
        log = log or LogFile(log_path)
        log.on_append = self._appended
        if now_server and now_server["server_id"] not in log.servers_logged:
            log.append({**now_server, "conversation_id": call["conversation_id"]})
            log.servers_logged.add(now_server["server_id"])
        return log.append(record)

    def _facts_now(self, model: ModelEntry, entry: dict[str, Any]) -> dict[str, Any]:
        """The facts a replay or resume compares, as they are now."""
        return facts_from_call(
            {
                "model": {
                    **({"gguf_sha256": entry["gguf"]["sha256"]} if "gguf" in entry else {}),
                    "repo": model.repo,
                    "revision": model.revision,
                },
                "client": client_git(),
                "libraries": library_versions(),
            },
            self.backend.server_record,
        )

    # --- resume ---------------------------------------------------------------------------

    def log_for(self, conversation: str) -> Path:
        """A conversation's log: a path to a file, or its ID (from /chats) in logs/."""
        path = Path(conversation)
        by_id = self.logs_dir / f"{conversation}.jsonl"
        return by_id if not path.is_file() and by_id.is_file() else path

    def resume(self, path: Path) -> dict[str, Any]:
        """Continue a logged conversation, appending to its log. It uses the profile, the
        resolved settings and the context size as logged, not today's files, and starts
        where the log says it was. Returns the `resume` record, which says what differs
        now: the profile file, settings today's files would give, the machine and
        libraries, and whether the current reply's prompt still renders to the same IDs."""
        if not path.is_file():
            raise ConfigError(f"No conversation or log file {path}. The chat list has them.")
        try:
            start_it = self._resume(path)
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            # A log Clarity didn't write, or a bug. ValueError: a field that won't unpack.
            raise ConfigError(unreadable(e, f"the records of {path}")) from e
        # Past here the log is read: an error is Clarity's own, not the log's.
        return start_it()

    def _resume(self, path: Path) -> Callable[[], dict[str, Any]]:
        """Reads and checks the log, changing nothing; returns the step that starts the
        model, switches to the chat and logs its `resume` record."""
        records = list(read_records(path))
        state = rebuild(records, str(path))
        start = state.start
        logged_profile = start["profile"]
        # The recommended values the chat's settings came from, as its calls logged them.
        # Failed calls too: a chat whose only call failed still logged them. A chat with no
        # call logged none, so a use_recommended profile needs the lock's, as a new chat does.
        logged_recommended = next(
            (
                r["recommended"]
                for r in reversed(records)
                if r.get("type") == "call" and r.get("recommended")
            ),
            None,
        )
        prepared = self.prepare(
            logged_profile["name"],
            logged=logged_profile,
            recheck=True,
            refuse_undated=False,
            logged_settings=start["settings"] if logged_recommended else None,
        )
        date = start.get("template_date")  # "today" as the chat took it; untrusted
        if date is not None and not is_date(date):
            raise ConfigError(f"{path}: the conversation record's template_date isn't a date.")
        prepared.profile.date = date
        # A chat logged before the date was pinned: it reads, replays and exports. A template
        # the start's probe saw write no date may still ask in a longer chat: refused the same.
        undated_log = prepared.profile.writes_date and date is None
        prepared.profile.date_not_logged = date is None
        profile_file, now = self._profile_now(logged_profile)
        today = {k: s.to_json() for k, s in (now or prepared).profile.settings.items()}
        # A setting the log doesn't have (one added since) comes from the logged profile
        # resolved today, and is listed.
        filled = {k: s.to_json() for k, s in prepared.profile.settings.items()}
        filled = {k: v for k, v in filled.items() if k not in start["settings"]}
        for name, setting in start["settings"].items():  # untrusted, checked as a profile's
            check_setting(name, setting["value"], f"{path}: the conversation record's settings")
        logged = {**filled, **start["settings"]}
        prepared.profile.settings = {k: Setting(v["value"], v["origin"]) for k, v in logged.items()}
        last = state.last_call
        # The chat's /set size, else the conversation record's, else (a log
        # from before that field) the last call's, else the profile's today. The base, what
        # a reset goes back to, is the logged one.
        # Any value logged is checked, 0 and false too; only a missing one falls through.
        n_ctx = (start.get("ctx_size") or {}).get("value", last and last["n_ctx"])
        if n_ctx is not None:  # the server's flag, so checked as a /set ctx_size is
            n_ctx = check_ctx_size(n_ctx, f"{path}: the logged context size")
        base = Setting(n_ctx, "log") if n_ctx is not None else self.ctx_size_for(prepared.profile)
        where = f"{path}: a setting changed in the chat"
        chat = {k: check_chat_setting(k, v, where) for k, v in state.chat_settings.items()}
        if prepared.profile.mode != "chat" and set(chat) & set(CHAT_KEYS):  # no search in text mode
            raise TypeError("a text-mode chat's search setting isn't one Clarity writes")
        # The sets as logged (rebuild checked their shape), never
        # today's file. chat_settings' name must be the set in force's.
        start_set = start.get("label_set")
        label_base = Setting(start_set, "log") if start_set is not None else NO_SET
        chosen = chat.get("label_set", start_set and start_set["name"])
        if chosen != (state.label_set and state.label_set["name"]):
            raise TypeError("chat_settings' label_set isn't the set its records hold")
        origin = "chat" if "label_set" in chat else label_base.origin
        label_set = Setting(state.label_set, origin)
        ctx_size = Setting(chat["ctx_size"], "chat") if "ctx_size" in chat else base
        sampling = {k: Setting(v, "chat") for k, v in chat.items() if k in SETTING_NAMES}
        merged = {**prepared.profile.settings, **sampling}
        check_samplers(merged, f"{path}: a setting changed in the chat")
        steered = prepared.profile.steering is not None
        check_backend_settings(merged, f"{path}: a setting changed in the chat", steered)
        check_prefill(merged["prefill"].value, prepared.profile.mode, prepared.profile.stop, where)
        # Everything from the log is built before the model starts, so a log that can't be
        # read leaves the current conversation and its model as they were.
        log = LogFile(path)
        conversation = Conversation(
            start["conversation_id"],
            prepared.profile,
            log,
            calls=state.calls,
            chat_settings=chat,
            ctx_size=ctx_size,
            ctx_base=base,
            label_set=label_set,
            label_base=label_base,
            resumed=True,
            logged_recommended=logged_recommended,  # the logged settings' source
        )
        text_mode = prepared.profile.mode != "chat"  # no documents
        if text_mode and state.searching:
            raise TypeError("a text-mode chat's search record isn't one Clarity writes")
        for t in state.turns:
            call = state.calls.get(t.get("call_id") or "")
            seed = call["settings"]["seed"]["value"] if call else None
            attached = checked_attachments(t)  # a missing field: KeyError, refused
            if "reasoning" in t:  # checked by rebuild
                attached["reasoning"] = t["reasoning"]
            if text_mode and attached:
                raise TypeError("a text-mode chat's turn with documents isn't one Clarity writes")
            conversation.turns[t["turn_id"]] = Turn(
                t["turn_id"], t["parent_id"], t["role"], t["origin"], t["text"],
                t.get("call_id"), seed, t.get("regen_of"), t.get("edit_of"), **attached,
                continues=t.get("continues"),
            )  # fmt: skip
        conversation.head = state.head
        # The chat's /set, else the logged profile's method, else the
        # last searched message's if the chat never set one (a log from before meaning
        # search), else the default today (search_values).
        searched = [t["found"]["method"] for t in state.turns if "found" in t]
        chosen = any(
            "search_method" in r["chat_settings"] for r in records if r.get("type") == "settings"
        )
        conversation.searched_method = searched[-1] if searched and not chosen else None
        if state.searching is not None:  # a `search` record: this chat's own list
            for name in state.searching:  # refused before it's ever a path, said
                if (problem := library_name_problem(name)) is not None:  # with its record
                    raise DocumentRefused(
                        f"{path}: its search record names {shown(name)}, which can't name a "
                        f"document. {problem}"
                    )
            if (twice := named_twice(state.searching)) is not None:
                raise DocumentRefused(
                    f"{path}: its search record names {twice} twice. Name each document once."
                )
            conversation.searching = list(state.searching)
            conversation.searching_origin = "chat"
        else:
            conversation.searching = list(prepared.profile.search)
        conversation.warnings += self._profile_warnings(prepared)
        head = conversation.turns.get(state.head) if state.head else None
        conversation.last_call = state.failed_call or (
            state.calls.get(head.call_id or "") if head else None
        )
        # Checks that read the log or the disk run before the model starts: a failure
        # after it would leave the running conversation on another model or size.
        render = None if undated_log else self.check_render(conversation, head, prepared)
        if not os.access(path, os.W_OK):
            raise ConfigError(f"Clarity can't write to {path}, so it can't continue it there.")
        then = None
        if last:
            server = state.servers.get((last.get("backend") or {}).get("server_id", ""))
            then = facts_from_call(last, server)
        model_entry = deep_diff(start["model"], prepared.model.to_json())
        settings_differ_today = [
            *settings_diff(start["settings"], today),
            *({"name": k, "logged": None, "today": v} for k, v in filled.items()),
        ]
        # Before this release, Clarity put a framing line of its own before documents; a
        # logged message keeps it, and a new one goes without (resume says so).
        old_framing = any(
            t.get("framing_origin") == "default" and t.get("framing") for t in state.turns
        )
        pending = None
        if state.unanswered:  # its attachments wait again, as they did live
            pending = list(conversation.turns[state.unanswered["turn_id"]].attachments)

        def start_it() -> dict[str, Any]:
            self._free_embedder(conversation.search_method)
            conversation.started_server = self.start_model(prepared, ctx_size, merged)
            environment = missing = None
            if then is not None:
                now = self._facts_now(prepared.model, prepared.lock)
                environment, missing = environment_diff(then, now), not_recorded(then, now)
            log.on_append = self._appended
            log.servers_logged = set(state.servers)
            self.conversation = conversation
            record = log.append(
                {
                    "type": "resume",
                    "conversation_id": conversation.conversation_id,
                    "head": state.head,
                    "head_guessed": state.head_guessed,
                    "warnings": conversation.warnings,
                    "unanswered": state.unanswered,
                    "ctx_size": ctx_size.to_json(),
                    "profile_file": profile_file,
                    "model_entry": model_entry,
                    "settings_differ_today": settings_differ_today,
                    "chat_settings": chat,
                    "compared_with_call": last["call_id"] if last else None,
                    "differences": environment,
                    "not_recorded": missing,
                    "render": render,
                    **({"date_not_logged": True} if undated_log else {}),
                    **({"default_framing_logged": True} if old_framing else {}),
                    "label_set_file": label_set_file(self.root, state.label_set),
                }
            )
            differ = what_differs(record, state.label_set["name"] if state.label_set else None)
            conversation.resume_differ = {"count": sum(i["count"] for i in differ), "items": differ}
            conversation.unanswered = state.unanswered
            if pending is not None:
                conversation.pending = pending
            self._log_server_start()
            return record

        return start_it

    def _profile_now(self, logged: dict[str, Any]) -> tuple[str, Prepared | None]:
        """The profile's file today (at its logged path, else by name in this project),
        prepared, and whether it matches the logged text: same, changed or missing. A log is
        untrusted, so a path or name that leads outside the project folder isn't read."""
        path = Path(logged["path"])
        name = str(path) if path.is_file() else logged["name"]
        found = path if path.is_file() else profile_path(self.root, name)
        if not found.resolve().is_relative_to(self.root.resolve()):
            return "outside the project folder", None
        try:
            now = self.prepare(name, refuse_undated=False)
        except ConfigError:  # gone, or no longer loads
            return ("changed" if profile_path(self.root, name).is_file() else "missing"), None
        same = (now.profile.toml_text, now.profile.files) == (logged["toml"], logged["files"])
        return "same" if same else "changed", now

    def check_render(
        self, conversation: Conversation, reply: Turn | None, prepared: Prepared | None = None
    ) -> dict[str, Any] | None:
        """Render the prompt of `reply`'s call again, with today's template and libraries and
        the call's own prefill, and compare the token IDs with the logged ones. None if
        there's no reply."""
        call = conversation.calls.get(reply.call_id or "") if reply else None
        if reply is None or call is None:
            return None
        assert reply.parent_id is not None
        try:
            user_turn = conversation.turns[reply.parent_id]
            prefill = thinking.prefill_of(call)  # resume refused one Clarity doesn't write
            ids = self.build_prompt(user_turn, conversation, prepared, prefill).ids
        except ConfigError as e:
            return {"call_id": call["call_id"], "identical": False, "error": str(e)}
        logged = call["prompt_ids"]
        result: dict[str, Any] = {"call_id": call["call_id"], "identical": ids == logged}
        if ids != logged:
            result.update(
                n_ids={"logged": len(logged), "now": len(ids)},
                first_different_token=first_difference(logged, ids),
            )
        return result

    def _appended(self, record: dict[str, Any]) -> None:
        if self.on_record:
            self.on_record(record)

    def continuing(self) -> bool:
        """Whether the chat is in continuation mode, where what you send is sent as it is
        and an empty send continues the document."""
        return self.conversation is not None and self.conversation.profile.mode == "continuation"

    def _require_conversation(self) -> Conversation:
        if self.conversation is None:
            raise ConfigError("No conversation is running. Start one with a profile first.")
        return self.conversation


MARK_DEFAULT = "interesting"


ANNOTATION_TYPES = ("mark", "unmark", "note", "torn_line")
# What annotate_log reads besides the call: where a conversation's label set is logged.
SET_RECORDS = (b'"type": "conversation"', b'"type": "settings"', b'"type": "torn_line"')


def annotation_line(raw: bytes) -> bool:
    """A `read_records` filter for the records `marks_and_notes` reads. Call records, the
    bulk of a long log, are passed over unread. A damaged line that isn't one of these
    is passed over too, as the chat list does; resume and replay still read every line."""
    return any(f'"type": "{kind}"'.encode() in raw for kind in ANNOTATION_TYPES)


def marks_and_notes(
    records: Iterable[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Each reply's current marks and notes, by turn ID: {"marks": [...], "notes": [...]}.
    An `unmark` removes the mark it names (or, for a mark from before mark IDs, the ID-less
    marks with its label on that reply). A note hides only the note it `replaces`, so notes
    from before note IDs all show."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for record in records:
        kind = record.get("type")
        if kind not in ("mark", "unmark", "note"):
            continue
        current = out.setdefault(record["turn_id"], {"marks": [], "notes": []})
        if kind == "mark":
            current["marks"].append(record)
        elif kind == "unmark":
            current["marks"] = [m for m in current["marks"] if not _unmarks(record, m)]
        else:
            replaced = record.get("replaces")
            notes = [n for n in current["notes"] if not replaced or n.get("note_id") != replaced]
            current["notes"] = [*notes, record]
    return out


def _unmarks(unmark: dict[str, Any], mark: dict[str, Any]) -> bool:
    if unmark.get("mark_id"):
        return mark.get("mark_id") == unmark["mark_id"]
    return not mark.get("mark_id") and mark.get("label") == unmark.get("label")


def annotate_call(
    log: LogFile, about: dict[str, Any], kind: str, text: str, origin: str
) -> list[dict[str, Any]]:
    """Append a `mark` (label, default "interesting"), `unmark` (one per mark removed: those
    with the label, or the only label there is) or `note` (replacing the reply's current
    note) about one reply. `about` has its conversation_id, call_id and turn_id. `origin`
    is "live" (in a chat) or "review" (`clarity mark`, `clarity note` afterwards)."""
    current = marks_and_notes(read_records(log.path, annotation_line)).get(about["turn_id"], {})
    base = {"type": kind, **about, "origin": origin}
    if kind == "mark":
        return [log.append({**base, "mark_id": new_id("mark"), "label": text or MARK_DEFAULT})]
    if kind == "note":
        if not text:
            raise ConfigError("A note needs text.")
        notes = [n for n in current.get("notes", []) if n.get("note_id")]
        replaces = notes[-1]["note_id"] if notes else None
        note = {**base, "note_id": new_id("note"), "text": text, "replaces": replaces}
        return [log.append(note)]
    marks = current.get("marks", [])
    labels = sorted({m["label"] for m in marks})
    if text:
        marks = [m for m in marks if m["label"] == text]
    elif len(labels) > 1:
        listed = ", ".join(as_listed(label) for label in labels)
        raise ConfigError(f"This reply has marks {listed}. Name the one to remove.")
    if not marks:
        raise ConfigError(f"This reply has no mark {text}." if text else "This reply has no mark.")
    # One unmark per mark; for marks from before mark IDs, one per label covers them all.
    removals = {m.get("mark_id") or f"label:{m['label']}": m for m in marks}.values()
    return [
        log.append({**base, "mark_id": m.get("mark_id"), "label": m["label"]}) for m in removals
    ]


def label_warning(label_set: dict[str, Any] | None, records: list[dict[str, Any]]) -> str | None:
    """A mark whose label isn't in the set in force is made, with this
    warning. Its label is quoted as on the Marked line (as_listed), not escaped: the
    terminal's writers show a control character in it as ⟨U+001B⟩ (`visible_controls`).
    A set's labels follow the label rule, so they never need quoting."""
    if label_set is None or records[0]["type"] != "mark":
        return None
    label = records[0]["label"]
    if label_in_set(label_set["labels"], label):
        return None
    labels = ", ".join(entry["label"] for entry in label_set["labels"])
    name = label_set["name"]
    return f"{as_listed(label)} isn't in the label set {name} ({labels}). The mark is made."


def annotate_log(
    path: Path,
    kind: str,
    call_id: str,
    text: str,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """A review-time mark, unmark or note on a logged call. Starts no server, reads no
    model, and only appends to the log. `on_record` sees each record appended, and
    `on_warning` a mark's label_warning, by the set the log has in force for the call's
    conversation: it reads no labels.toml."""
    if not path.is_file():
        raise ConfigError(f"Log file {path} not found.")
    call = None
    sets: dict[str, dict[str, Any] | None] = {}  # each conversation's set in force
    wanted = json.dumps({"call_id": call_id}, ensure_ascii=False)[1:-1].encode()  # as logged

    def parse(raw: bytes) -> bool:
        return wanted in raw and b'"type": "call"' in raw or any(t in raw for t in SET_RECORDS)

    try:
        for record in read_records(path, parse):
            type_ = record.get("type")
            if type_ == "call" and record.get("call_id") == call_id:
                call = record
            elif (type_ == "conversation" and "label_set" in record) or (  # none before v0.4.8
                type_ == "settings" and record["name"] == "label_set"  # a KeyError without it
            ):
                sets[record["conversation_id"]] = check_label_snapshot(
                    record["label_set"], str(path)
                )
    except (KeyError, TypeError) as e:  # a set that isn't as Clarity writes it: nothing appended
        raise ConfigError(unreadable(e, f"the records of {path}")) from e
    if call is None:
        raise ConfigError(f"{path} has no call {call_id}.")
    if not call.get("turn_id"):
        raise ConfigError(f"Call {call_id} failed, so it has no reply to {kind}.")
    about = {k: call[k] for k in ("conversation_id", "call_id", "turn_id")}
    log = LogFile(path)
    log.on_append = on_record
    records = annotate_call(log, about, kind, text, "review")
    warning = label_warning(sets.get(call["conversation_id"]), records)
    if warning is not None and on_warning is not None:
        on_warning(warning)
    return records


def attached_tokens(spans: Any, conversation: Conversation, user_turn: Turn) -> str:
    """For the stop's sentence: how many of the prompt's tokens attachments take. Exact from
    the call's spans (each document's block and the framing line); without them, each
    attachment's cost when it was attached, said as such."""
    if isinstance(spans, list):
        added = [a for e in spans for a in e.get("added", [])]
        n = sum(a["tokens"][1] - a["tokens"][0] for a in added)
        kinds = {a["what"] for a in added}
        what = ", ".join(
            [*(["attached documents"] if "attachment" in kinds else []),
             *(["parts found in your documents"] if "part" in kinds else [])]
        )  # fmt: skip
        return f", {n:,} of them in {what} and their framing lines" if n else ""
    path = prompt_turns(conversation, user_turn)  # found parts too
    attached = sum(a["tokens"] for t in path for a in t.attachments)
    found = sum(t.found["tokens"] for t in path if t.found is not None)
    n, what, when = attached + found, [], []
    if attached:
        what, when = ["attached documents"], ["attached"]
    if found:
        what, when = [*what, "parts found in your documents"], [*when, "found"]
    return (
        f", {n:,} of them for {' and '.join(what)}, counted when {' or '.join(when)}" if n else ""
    )


def search_bases(profile: Profile, searched: str | None = None) -> dict[str, Setting]:
    """What each search key goes back to: the profile's value, else, for the
    method, the last searched message's in a resumed chat that never set one,
    else Clarity's default."""
    if profile.search_method is not None:
        method = Setting(profile.search_method, "profile")
    else:
        method = Setting(searched, "log") if searched else Setting(SEARCH_METHOD, "default")
    return {
        "search_method": method,
        "min_similarity": Setting(*minimum_of(profile)),
        "budget": Setting(*budget_of(profile)),
    }


def budget_of(profile: Profile) -> tuple[int, str]:
    """Search's budget for a message on `profile`, and where it comes from."""
    return (BUDGET, "default") if profile.budget is None else (profile.budget, "profile")


PREPARING = "Preparing {name} for meaning search: {parts}, saved in local/documents/{name}/."


def preparing_line(name: str, total: int) -> str:
    """Said once before a document's vectors are built, by the terminal and a run; the page
    fills PREPARING the same way."""
    parts = f"{total:,} part" + ("" if total == 1 else "s")
    return PREPARING.format(name=name, parts=parts)


def minimum_of(profile: Profile) -> tuple[float, str]:
    """Meaning search's minimum similarity on `profile`, and where it comes from."""
    if profile.min_similarity is None:
        return MIN_SIMILARITY, "default"
    return profile.min_similarity, "profile"


def left_out_counts(found: dict[str, Any]) -> dict[str, int]:
    """How many matches were left out, by why: every one, not only the 50 listed.
    The considered ones are all listed; the rest weren't considered."""
    counts = Counter(o["why"] for o in found["left_out"] if o["why"] != "not considered")
    unconsidered = found["matched"] - min(found["matched"], found["considered"])
    return {**counts, **({"not considered": unconsidered} if unconsidered else {})}


def unreadable_problem(name: str, refused: DocumentRefused) -> dict[str, Any]:
    """A document search can't read, as a problem: its reason, and whether adding the file
    again is the way out (`add_again`), which each front end words. A linked
    folder's sentence holds its own."""
    return {
        "document": name,
        "state": "unreadable",
        "why": reason(refused),
        "add_again": isinstance(refused, Unreadable),
    }


def reason(refused: DocumentRefused) -> str:
    """What a library refusal says is wrong, without a way out: each front end adds its own."""
    return refused.said if isinstance(refused, Unreadable) else str(refused)


def found_summary(found: dict[str, Any]) -> dict[str, Any]:
    """/history's view of a turn's `found`, which /state's turns repeat: counts, tokens,
    words, the budget, what was left out by why, and each part's ID, title, page, tokens and
    why it matched, with no text (docs/reference.md's `history` row).
    By meaning: the minimum, and each part's ID, title, rank and similarity."""
    if found["method"] == "meaning":
        keys = ("id", "title", "page", "rank", "score")
        return {
            "method": "meaning",
            "documents": [d["name"] for d in found["documents"]],
            **{k: found[k] for k in ("matched", "tokens", "budget", "considered")},
            "min_similarity": found["min_similarity"],
            "parts": [{k: p[k] for k in keys} for p in found["parts"]],
        }
    keys = ("id", "title", "page", "rank", "title_words", "words", "tokens")
    return {
        "method": "words",
        "words": found["words"],
        "ignored": found["ignored"],
        "documents": [d["name"] for d in found["documents"]],
        "matched": found["matched"],
        "tokens": found["tokens"],
        "budget": found["budget"],
        "parts": [{k: p[k] for k in keys} for p in found["parts"]],
        "left_out": left_out_counts(found),
        "considered": found["considered"],
    }


def written_facts(call: dict[str, Any] | None) -> dict[str, Any] | None:
    """What render's `as_written` compares a model part with: the output IDs of the call
    that wrote it, how it stopped, and whether its IDs were all there."""
    if call is None or "output_ids" not in call:
        return None
    return {
        "output_ids": call["output_ids"],
        "stop_type": call.get("stop_type"),
        "incomplete": "incomplete_output_ids" in call.get("flags", []),
    }


def searching_needs_chat(profile: Profile) -> str:
    return SENTENCES["text_mode_search"].format(profile=profile.name, mode=profile.mode)


def prompt_turns(conversation: Conversation, user_turn: Turn) -> list[Turn]:
    """The turns a prompt for `user_turn` holds: its path, without the profile's priming
    (which the profile renders itself)."""
    return [t for t in conversation.path_to(user_turn.turn_id) if t.origin != "priming"]


# Settings added after v0.1.0, with the value a call made before them ran with: neither
# feature existed, so it was off.
BEFORE_THEY_EXISTED = {"logprobs": 0, "steering_scale": 0.0, "prefill": ""}


def setting_values(call: dict[str, Any]) -> dict[str, Any]:
    """A call's setting values by name, without the seed: what /compare groups replies by,
    and /regen same matches. A setting from before its time reads as off."""
    values = {k: v["value"] for k, v in call["settings"].items() if k != "seed"}
    return {**BEFORE_THEY_EXISTED, **values}


def result_fields(result: Result) -> tuple[dict[str, Any], str | None]:
    """A Result as call-record fields, plus the server's decoding of the prompt (if any)."""
    response = dict(result.response)
    server_prompt = response.pop("prompt", None)
    fields = {
        "backend_settings": result.backend_settings,
        "not_applied": result.not_applied,
        "request": result.request,
        "output_text": result.text,
        "output_ids": result.token_ids,
        "stop_type": result.stop_type,
        **({"cancelled_during": result.cancelled_during} if result.cancelled_during else {}),
        "stopping_word": result.stopping_word,
        "tokens_evaluated": result.n_prompt,
        "tokens_predicted": result.n_predicted,
        "tokens_cached": response.get("tokens_cached"),
        "truncated": response.get("truncated"),
        "generation_settings": response.get("generation_settings"),
        "timings": result.timings,
        "response": {k: v for k, v in response.items() if k != "generation_settings"},
        "flags": list(result.flags),
        "checks": dict(result.checks),
        **({"logprobs": result.logprobs} if result.logprobs is not None else {}),
        **({"track": result.track} if result.track is not None else {}),
    }
    return fields, server_prompt


def labelled(record: dict[str, Any], profile: Profile) -> None:
    """Label each of a call's tables with how its vector did when tried on new messages."""
    request = record.get("request")
    if isinstance(request, dict) and request.get("track"):
        track = tracking.labelled(request["track"], profile.held_out)
        record["request"] = {**request, "track": track}


def writable(path: Path) -> None:
    """Refuse a new chat's log that Clarity can't create or write, before anything changes:
    a failed first write after the model started would leave the open chat on that model."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ConfigError(
            f"Clarity can't write to {path} ({e.strerror or e}), so it can't start a chat there."
        ) from None
    if not os.access(path.parent, os.W_OK) or (path.exists() and not os.access(path, os.W_OK)):
        raise ConfigError(f"Clarity can't write to {path}, so it can't start a chat there.")
