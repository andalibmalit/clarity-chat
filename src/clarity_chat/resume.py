"""Resume: rebuild a conversation from its log, to continue it.

The log says everything needed: the profile as logged (its TOML and files), the resolved
settings, every turn and call, the /set values, and where the conversation was. A
resumed conversation uses those, not today's files, and Clarity shows what differs now.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clarity_chat import thinking
from clarity_chat import track as tracking
from clarity_chat.profiles import (
    ConfigError,
    check_label_snapshot,
    label_sets,
    labels_file_present,
    written,
)
from clarity_chat.render import NOT_PINNED

# A chat whose logged messages hold the framing line Clarity used to add before documents.
OLD_FRAMING = (
    "Clarity no longer adds a framing line before documents: new messages here go without the "
    "one earlier messages had."
)
KINDS = (thinking.MARKER, thinking.REASONING, thinking.ANSWER, thinking.OTHER)


@dataclass
class Rebuilt:
    """What a log says about a conversation, before any model starts."""

    start: dict[str, Any]  # the `conversation` record
    turns: list[dict[str, Any]] = field(default_factory=list)  # `turn` records, in order
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)  # every call, by ID
    head: str | None = None
    head_guessed: bool = False  # a log from before head records (v0.1.0)
    chat_settings: dict[str, Any] = field(default_factory=dict)
    searching: list[str] | None = None  # the last `search` record's list (v0.3.2)
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)  # server_start by ID
    last_call: dict[str, Any] | None = None  # the last call that has a reply
    unanswered: dict[str, Any] | None = None  # the last message, if it got no reply
    failed_call: dict[str, Any] | None = None  # that message's failed call, if logged
    label_set: dict[str, Any] | None = None  # the set in force at the end


def rebuild(records: list[dict[str, Any]], where: str) -> Rebuilt:
    """Read a chat log's records into a Rebuilt. The head is the turn the latest `turn` or
    `head` record names; a message with no reply (Clarity stopped during its call) means
    the turn before it."""
    if not records or records[0].get("type") != "conversation":
        first = records[0].get("type") if records else "nothing"
        hint = (
            " A batch run's calls.jsonl can't be resumed, or exported as a chat."
            if first == "run"
            else ""
        )
        raise ConfigError(f"{where} starts with {first}, not a conversation record.{hint}")
    out = Rebuilt(records[0])
    out.label_set = check_label_snapshot(out.start.get("label_set"), where)
    roles: dict[str, dict[str, Any]] = {}
    failed: dict[str, dict[str, Any]] = {}  # calls with no reply, by ID
    resumed = moved_after_resume = False
    for record in records:
        kind = record.get("type")
        if kind == "resume":
            resumed = True
        elif kind in ("turn", "head") and resumed:
            moved_after_resume = True  # a newer Clarity logged where the head went
        if kind == "conversation" and record is not records[0]:
            raise ConfigError(f"{where} holds more than one conversation.")
        if kind == "turn":
            parent = record.get("parent_id")
            if parent is not None and parent not in roles:  # an edited log: a cycle loops
                raise ConfigError(
                    f"{where}: turn {record['turn_id']}'s parent {parent} isn't an earlier turn."
                )
            if "reasoning" in record:  # text, on a reply whose call had a thinking format
                call = out.calls.get(record.get("call_id") or "", {})
                reply = record["role"] == "assistant" and "thinking_format" in call
                if not isinstance(record["reasoning"], str) or not reply:
                    raise TypeError(
                        f"turn {record['turn_id']}'s reasoning isn't one Clarity writes"
                    )
            edited = record.get("continues")  # the reply /continue edited: a sibling
            if edited is not None and not (
                isinstance(edited, str)
                and roles.get(edited, {}).get("role") == record["role"] == "assistant"
                and roles[edited].get("parent_id") == parent
            ):
                raise TypeError(f"turn {record['turn_id']}'s continues isn't one Clarity writes")
            out.turns.append(record)
            roles[record["turn_id"]] = record
            out.head, out.failed_call = record["turn_id"], None
        elif kind == "head":
            out.head = record["turn_id"]
            out.failed_call = failed.get(record.get("call_id") or "")
        elif kind == "call":
            check_split(record)
            check_prefill(record)
            if not tracking.written_tracking(record):
                raise TypeError(f"call {record['call_id']}'s track isn't one Clarity writes")
            if record.get("turn_id"):
                out.calls[record["call_id"]] = out.last_call = record
            else:
                failed[record["call_id"]] = out.calls[record["call_id"]] = record
        elif kind == "settings":
            out.chat_settings = record["chat_settings"]
            if record["name"] == "label_set":  # a KeyError without its set: refused
                out.label_set = check_label_snapshot(record["label_set"], where)
        elif kind == "search":
            names = record["documents"]
            if not isinstance(names, list):
                raise TypeError(f"{where}: a search record's documents isn't a list")
            out.searching = names
        elif kind == "server_start":
            out.servers.setdefault(record["server_id"], record)
        elif kind == "framing":  # /framing, cut before v0.3.2 shipped
            raise TypeError(f"{where}: a framing record, from a development build of v0.3.2")
    last = out.turns[-1] if out.turns else None
    # Your last message, if its call failed or Clarity stopped during it. Not an edit: a
    # failed edit leaves you on the reply it would have replaced, as it does live.
    if last and last["role"] == "user" and last.get("origin") != "edit":
        out.unanswered = {"turn_id": last["turn_id"], "text": last["text"]}
    if out.head is not None and roles[out.head]["role"] == "user":
        out.head = roles[out.head]["parent_id"]
    # v0.1.0 logged neither /undo nor a failed call's move back: the head is a guess, until
    # a later Clarity resumed the log and logged a turn or a head move.
    out.head_guessed = "ctx_size" not in out.start and not moved_after_resume
    return out


def check_split(call: dict[str, Any]) -> None:
    """A call's thinking_format and output_spans as Clarity writes them, covering its output
    IDs in order, or a TypeError: every reader of the chat (history, /state, the facts line,
    Details) indexes the spans and counts their IDs."""
    if "thinking_format" in call or "output_spans" in call:
        spans = call.get("output_spans")
        if call.get("thinking_format") not in thinking.FORMATS:
            raise TypeError(f"call {call['call_id']}'s thinking_format isn't one Clarity writes")
        n = len(call.get("output_ids") or [])
        if not (isinstance(spans, list) and all(map(is_span, spans)) and thinking.covers(spans, n)):
            raise TypeError(f"call {call['call_id']}'s output_spans isn't one Clarity writes")


def check_prefill(call: dict[str, Any]) -> None:
    """A call's prefill and its `prefill_parts` as Clarity writes them, or a TypeError: the
    parts are the prefill's characters in order, which the page sets apart in the reply."""
    try:
        prefill = thinking.prefill_of(call)
    except ValueError:
        raise TypeError(f"call {call['call_id']}'s prefill isn't one Clarity writes") from None
    if "prefill_parts" not in call:  # none on a failed call, and none for no prefill
        if prefill and call.get("turn_id"):
            raise TypeError(f"call {call['call_id']}'s prefill_parts isn't one Clarity writes")
        return
    parts, at = call["prefill_parts"], 0
    for part in parts if isinstance(parts, list) and prefill else [{}]:
        chars = part.get("chars") if isinstance(part, dict) else None
        if not (
            isinstance(chars, list)
            and len(chars) == 2
            and all(type(end) is int for end in chars)
            and chars[0] == at <= chars[1]
            and part.get("kind") in KINDS
            and part.get("text") == prefill[at : chars[1]]
        ):
            break
        at = chars[1]
    else:
        if at == len(prefill):
            return
    raise TypeError(f"call {call['call_id']}'s prefill_parts isn't one Clarity writes")


def is_span(span: Any) -> bool:
    """`{"kind", "tokens": [start, end], "text"}`, as `thinking.split` writes it."""
    ends = span.get("tokens") if isinstance(span, dict) else None
    return (
        isinstance(ends, list)
        and len(ends) == 2
        and all(type(end) is int for end in ends)
        and span.get("kind") in KINDS
        and isinstance(span.get("text"), str)
    )


def settings_diff(logged: dict[str, Any], today: dict[str, Any]) -> list[dict[str, Any]]:
    """Settings whose value today's files would resolve differently: [{name, logged, today}]."""
    return [
        {"name": name, "logged": logged[name], "today": today.get(name)}
        for name in logged
        if today.get(name, {}).get("value") != logged[name]["value"]
    ]


def render_line(render: dict[str, Any]) -> str:  # a check of a reply (not None)
    """The re-render check of a resumed conversation's current reply, in one line."""
    if render["identical"]:
        return "The current reply's prompt renders to the same token IDs today."
    if "error" in render:
        return f"The current reply's prompt no longer renders: {render['error']}"
    n = render["n_ids"]
    return (
        f"The current reply's prompt renders differently today ({n['logged']} token IDs "
        f"logged, {n['now']} now; first difference at token {render['first_different_token']}). "
        "Your next message is rendered today's way."
    )


def label_set_file(root: Path, logged: dict[str, Any] | None) -> str | None:
    """The resume record's `label_set_file`: the logged set in force against the file's set
    of that name. A file that can't be read is said, never a refusal."""
    if logged is None:
        return None
    if not labels_file_present(root):
        return "missing"
    try:
        sets = label_sets(root, "resume")
    except ConfigError:
        return "unreadable"
    if logged["name"] not in sets:
        return "missing"
    return "same" if sets[logged["name"]] == logged["labels"] else "changed"


def what_differs(record: dict[str, Any], label_set: str | None = None) -> list[dict[str, Any]]:
    """What differs today from when a resumed chat was written, from its `resume` record:
    each sentence, and how many things it covers. The terminal prints these and the web UI
    counts them, so both agree. Left out, because none says something changed: an
    unanswered message, a guessed head, restored /set values and facts not recorded.
    `label_set`: the name of the set in force, which the record's `label_set_file` is about."""
    items: list[tuple[str, int] | tuple[str, int, dict[str, Any]]] = []
    if record["profile_file"] != "same":
        state = {"changed": "has changed since", "missing": "is gone"}.get(
            record["profile_file"], "is outside the project folder, so it wasn't read"
        )
        items.append((f"The profile's file {state}; this chat uses the profile as logged.", 1))
    if record.get("date_not_logged"):
        items.append((NOT_PINNED, 1))
    if record.get("default_framing_logged"):
        items.append((OLD_FRAMING, 1))
    if record["ctx_size"]["origin"] not in ("log", "chat"):  # a /set size is in the log too
        items.append(
            (
                f"The log doesn't say its context size: using {record['ctx_size']['value']} "
                f"({record['ctx_size']['origin']}).",
                1,
            )
        )
    if record["model_entry"]:
        changed = ", ".join(d["path"] for d in record["model_entry"])
        items.append(
            (
                f"The model's entry in models.toml (or local/models.toml) has changed since: "
                f"{changed}.",
                len(record["model_entry"]),
            )
        )
    for d in record["settings_differ_today"]:
        if d["logged"] is None:
            text = (
                f"The log has no {d['name']}: this chat uses {written(d['today']['value'])} "
                f"({d['today']['origin']})."
            )
        elif d["today"] is None:
            text = (
                f"Today's files don't set {d['name']}; this chat keeps "
                f"{written(d['logged']['value'])} ({d['logged']['origin']})."
            )
        else:
            today = d["today"]
            text = (
                f"Today's files would set {d['name']} = {written(today['value'])} "
                f"({today['origin']}); this chat keeps {written(d['logged']['value'])} "
                f"({d['logged']['origin']})."
            )
        items.append((text, 1))
    if record["differences"]:
        items.append(
            (
                f"Changed since its last call ({record['compared_with_call']}): "
                + ", ".join(record["differences"])
                + ". The resume record lists each difference.",
                len(record["differences"]),
                {"call": record["compared_with_call"], "changes": record["differences"]},
            )
        )
    file = record.get("label_set_file")  # a record from before v0.4.8 has none
    if file in ("changed", "missing", "unreadable"):
        assert label_set is not None, "label_set_file is about the set in force"
        if file == "changed":
            text = (
                f"The label set {label_set} has changed in local/labels.toml since this chat "
                f"took it. The chat keeps the labels it logged; set label_set to {label_set} "
                "again to use the file's."
            )
        else:
            text = (
                f"local/labels.toml has no set {label_set} that Clarity can read today. The "
                "chat keeps the labels it logged."
            )
        items.append((text, 1))
    render = record["render"]
    if render is not None and not render["identical"]:
        items.append((render_line(render), 1))
    # The facts changed since the last call also come as data (`call`, `changes`), so the
    # web interface can list each change as Details does.
    return [
        {"text": item[0], "count": item[1], **(item[2] if len(item) > 2 else {})} for item in items
    ]
