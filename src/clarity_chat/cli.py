"""The `clarity` command and each subcommand (`clarity --help` lists them)."""

from __future__ import annotations

import argparse
import atexit
import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from clarity_chat import track as tracking
from clarity_chat.backends import BackendError
from clarity_chat.commands import (
    SENTENCES,
    Commands,
    check_lines,
    counted,
    document_add,
    document_list,
    document_try,
    earlier_reasoning_line,
    format_added,
    how_words,
    problem_words,
    read_files,
    setting_text,
    shown_score,
    split_drops,
    summaries,
    way_out,
)
from clarity_chat.logs import logged_mode, torn_message, unreadable
from clarity_chat.models import NO_GENERATION_CONFIG, gb, mark_words, marked
from clarity_chat.profiles import (
    NAME_RULE,
    ConfigError,
    as_listed,
    find_root,
    joined,
    load_models,
    load_server_config,
    model_files,
    set_hint_folder,
    shown,
    written,
)
from clarity_chat.replay import compared_all, gone_note, replay_notes
from clarity_chat.resume import render_line
from clarity_chat.session import (
    NO_ANSWER,
    READ_AS_ONE_TOKEN,
    CancelledBeforeReply,
    ContextError,
    SearchRefused,
    Session,
    found_summary,
    preparing_line,
)
from clarity_chat.thinking import REASONING

OnServer = Callable[[dict[str, Any] | None], None]  # told each llama-server's port, PID, key

HELP_HEAD = (
    "Enter sends; Alt+Enter (or Esc then Enter) starts a new line. Pasted text keeps its "
    "newlines.\nCommands:"
)
HELP_TAIL = """\
  /prompt repr    the same as /prompt, with whitespace and newlines made visible
  //text          send a message that starts with "/"
Ctrl-C while the model works cancels the call; any partial reply is kept and logged."""


def kept_line(result: dict[str, Any]) -> str:
    """/keep's result: what the file already says, what it wrote, or the line that would
    change."""
    from clarity_chat.keep import number_in

    if "already" in result:
        return result["already"]
    before, after, path = result["before"], result["after"], result["path"]
    if result["wrote"]:
        return (
            f"Wrote {path}: steering_scale = {number_in(after)} (it was {number_in(before)}). "
            f"New chats on {Path(path).stem} start there. Chats already logged keep the "
            "profile they started with."
        )
    return f"{path}, line {result['line']}: {before} becomes {after}."


def steered_line(result: dict[str, Any]) -> str:
    """/steer's done line. It says Read for a pairs file that was there before the run."""
    pairs = result["pairs"]
    made = (
        f"{result['vector']} (its record: {result['record']}) and "
        f"local/profiles/{result['profile']}.toml."
    )
    if result["draft"] is None:
        return (
            f"Steered chat open on {result['profile']}. Read {pairs['path']} "
            f"({pairs['count']} pairs); made {made}"
        )
    return (
        f"Steered chat open on {result['profile']}. Made {pairs['path']} ({pairs['count']} "
        f"pairs), {made}"
    )


def format_help(result: dict[str, Any]) -> str:
    lines = [f"  {c['usage']:<15} {c['help']}" for c in result["commands"]]
    return "\n".join([HELP_HEAD, *lines, HELP_TAIL])


def split_command(line: str) -> tuple[str, str]:
    """ "/name rest" -> ("name", "rest"): the name ends at the first space or newline, and
    one separator is dropped, so the rest stays as typed."""
    body = line[1:]
    for i, char in enumerate(body):
        if char in " \n\t":
            return body[:i], body[i + 1 :]
    return body, ""


# Control characters (Unicode's Cc: U+0000 to U+001F and U+007F to U+009F) but newline and
# tab, the line and paragraph separators (U+2028, U+2029: some tools treat them as line breaks), and
# the text-direction controls (documents' BIDI, which cli can't import: a test holds the two
# lists together).
SHOWN_CONTROLS = {
    i: f"⟨U+{i:04X}⟩"
    for i in [
        *range(0x20),
        *range(0x7F, 0xA0),
        0x2028,
        0x2029,
        *(0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)),
    ]
    if chr(i) not in "\n\t"
}


def visible_controls(text: str) -> str:
    """Text as the terminal shows it in every line of a chat, `clarity chats`, `clarity mark`
    and `clarity replay`, in a refusal and in `clarity run`'s stop line, in the page's
    notation: each of SHOWN_CONTROLS as ⟨U+001B⟩, so text from a prompt, a model, a log (a
    mark's label) or a server's reply can't rewrite the terminal. The text sent, logged and
    given by --json stays exact."""
    return text.translate(SHOWN_CONTROLS)


def visible_lines(text: str) -> list[str]:
    """`repr` of each line, split only on "\\n", so spaces, tabs and newlines show."""
    parts = text.split("\n")
    lines = [repr(part + "\n") for part in parts[:-1]]
    if parts[-1]:
        lines.append(repr(parts[-1]))
    return lines


def format_probs(result: dict[str, Any]) -> str:
    """A summary of a reply's token probabilities; --json gets every token."""
    import math

    if "unavailable" in result:
        return f"No token probabilities for this reply: {shown(result['unavailable'])}."
    tokens = result["logprobs"]["tokens"]
    lines = [
        f"{len(tokens)} tokens in {result['call_id']} ({result['logprobs']['view']}). "
        f"The {len(result['least_likely'])} least likely chosen, in reply order:"
    ]
    for t in result["least_likely"]:
        others = ", ".join(
            f"{o['text']!r} {math.exp(o['logprob']):.1%}" for o in t["top"] if o["id"] != t["id"]
        )
        lines.append(
            f"  #{t['index']} {t['text']!r} {math.exp(t['logprob']):.1%}"
            + (f"   model's likeliest others: {others}" if others else "")
        )
    return "\n".join(lines)


def format_prompt(record: dict[str, Any] | None, as_repr: bool) -> str:
    if record is None:
        return "No call yet."
    if "prompt_text" not in record:  # it failed before its prompt was built
        call_id, error = record.get("call_id"), record.get("error")
        return f"Call {call_id} failed before its prompt was built: {error}"
    bos = record.get("bos", {})
    # Read from the token IDs: a chat template can write its own BOS (Llama 3.1's does).
    starts = bos.get("bos_token_id") is not None and record["prompt_ids"][:1] == [
        bos["bos_token_id"]
    ]
    bos_note = "starts with the start token (BOS)" if starts else "no start token (BOS)"
    added = "Clarity added it" if bos.get("prepended") else "Clarity added none"
    lines = [
        f"--- prompt: {record['n_prompt_client']} tokens; {bos_note}; {added} "
        f"({bos.get('reason')}) ---"
    ]
    if as_repr:
        lines += visible_lines(record["prompt_text"])
    else:
        lines.append(visible_controls(record["prompt_text"]))
    lines.append(f"--- token IDs ({len(record['prompt_ids'])}) ---")
    lines.append(str(record["prompt_ids"]))
    spans = record.get("message_spans")
    if logged_mode(record.get("profile") or {}) == "continuation" and isinstance(spans, list):
        text = record["prompt_text"]
        parts = [s for s in spans if s.get("kind") != "bos"]  # the header says BOS already
        lines += ["--- parts ---", *(part_line(s, text[slice(*s["chars"])]) for s in parts)]
    return "\n".join(lines)


RETOKENIZED = "tokenized differently from the tokens the model wrote"


def part_line(span: dict[str, Any], text: str) -> str:
    """A continuation-mode prompt's part, for /prompt: whose it is, its text, and whether
    the model's own part came back as other tokens."""
    who = {"user": "you", "assistant": "model"}.get(span.get("role") or "", "priming")
    note = f" ({RETOKENIZED})" if span.get("as_written") == "retokenized" else ""
    return f"  {who}: {repr(text) if text else NOTHING_ADDED}{note}"


NOTHING_ADDED = "(nothing added)"  # an empty part of a continuation-mode document


def label_lines(labels: list[dict[str, str]]) -> list[str]:
    """A label set's labels, each with its definition, as /set and /settings print them."""
    width = max((len(shown(entry["label"])) for entry in labels), default=0)
    return [
        f"  {shown(entry['label']):<{width}}  {shown(entry['definition'])}".rstrip()
        for entry in labels
    ]


def format_settings(view: dict[str, Any]) -> str:
    profile = view["profile"]
    lines = [f"profile {profile['name']} ({profile['mode']} mode, model {profile['model']})"]
    search = view.get("documents") or {}
    width = max(len(name) for name in [*view["settings"], *search])
    for name, setting in view["settings"].items():
        value = setting["value"]
        note = "  (a new seed is drawn and logged for every call)" if value == "random" else ""
        lines.append(f"  {name:<{width}}  {written(value):<44} {setting['origin']}{note}")
    if search:  # what a message's search adds, not a setting of the call
        lines.append("search, for each message you send:")
        for name, setting in search.items():
            lines.append(f"  {name:<{width}}  {written(setting['value']):<44} {setting['origin']}")
    if view["steering"]:
        steering = view["steering"]
        blocks = ", ".join(str(n) for n in steering["layers"])
        off = view["settings"]["steering_scale"]["value"] == 0
        lines.append(
            f"steering vector {steering['file']} (sha256 {steering['sha256'][:12]}…, "
            f"blocks {blocks})" + ("  (off: steering_scale 0)" if off else "")
        )
    lines += [track_line(track) for track in view.get("track") or []]
    if date := view.get("template_date"):
        origin = (
            "today, when this chat started" if date["origin"] == "today" else "from the profile"
        )
        lines.append(f"The template's date: {date['value']} ({origin})")
    if seen := view.get("earlier_reasoning"):
        lines.append(earlier_reasoning_line(seen))
    lines.append(f"backend {view['backend']}: fixed values for its other sampling fields")
    for name, entry in view["backend_settings"].items():
        origin = "" if entry["origin"] == "backend" else f"  {entry['origin']}"
        lines.append(f"  {name} = {written(entry['value'])}{origin}")
    if view["eog_tokens"]:
        listed = ", ".join(f"{t['id']} {written(t['text'])}" for t in view["eog_tokens"])
        lines.append(f"end-of-reply tokens (from the model file): {listed}")
    elif view["backend"] == "llama.cpp":
        lines.append("end-of-reply tokens: not found in llama-server's startup log")
    recommended = view["recommended"]
    notes = recommended.get("notes", []) if recommended else []
    if recommended and NO_GENERATION_CONFIG in notes:
        source = recommended["source"]
        lines.append(
            f"model recommends nothing: there's no {source['file']} at {source['revision'][:7]}"
            + (", so use_recommended = true changes no setting" if recommended["used"] else "")
        )
    elif recommended:
        source = recommended["source"]
        used = "used" if recommended["used"] else "not used: set use_recommended = true"
        values = ", ".join(f"{k} {written(v)}" for k, v in recommended["values"].items()) or "none"
        lines.append(
            f"model recommends ({source['file']}@{source['revision'][:7]}; {used}): {values}"
        )
        if recommended["not_applied"]:
            ignored = recommended["not_applied"].items()
            lines.append(f"  not applied: {joined(f'{k} = {written(v)}' for k, v in ignored)}")
        lines += [f"  note: {note}" for note in notes]
    not_applied = view["not_applied"]
    lines.append("not applied:" + ("" if not_applied else " none"))
    lines += [f"  {n['name']}: {n.get('reason', 'no reason given')}" for n in not_applied]
    ctx = view["ctx_size"]
    stop = f"{written(view['stop'])} ({view['stop_origin']})"
    lines.append(f"context {ctx['value']} tokens ({ctx['origin']}); stop {stop}")
    if memory := view.get("memory"):  # measured at the start, on Metal
        lines.append(f"  {memory['text']}")
    label_set = view["label_set"]
    name = written(label_set["value"])
    lines.append(f"label_set {name} ({label_set['origin']})")
    lines += label_lines(label_set["labels"])
    return "\n".join(lines)


def format_pending(pending: list[dict[str, Any]]) -> str:
    """The attachments waiting for your next message, one line."""
    if not pending:
        return "Nothing is waiting for your next message."
    return "Waiting for your next message: " + "; ".join(map(attachment_line, pending)) + "."


def attachment_line(a: dict[str, Any]) -> str:
    """1. trail-notes.md, whole, 2,104 tokens (the number is /detach's)"""
    return f"{a['n']}. {shown(a['name'])}, {how_words(a)}, {a['tokens']:,} tokens"


def format_attached(result: dict[str, Any]) -> str:
    a = result["attached"]
    return f"Attached {shown(a['name'])}, {how_words(a)}, {a['tokens']:,} tokens. " + SENTENCES[
        "left"
    ].format(left=f"{result['left']:,}")


def format_check(check: dict[str, Any]) -> str:
    """/attach PATH check: the sheet's numbers and sentences, a line each, names shown
    safely, and the command a new chat takes."""
    lines = check_lines({**check, "name": shown(check["name"])})
    if not check["fits"] and check["fits_new_chat"]:
        lines.append("/new, then attach it there.")
    return "\n".join(lines)


def not_kept(pending: list[dict[str, Any]]) -> str:
    return SENTENCES["not_kept"].format(names=names(pending))


def names(attachments: list[dict[str, Any]]) -> str:
    return ", ".join(shown(a["name"]) for a in attachments)


def attached_lines(attachments: list[dict[str, Any]]) -> list[str]:
    """Your message's line for each attachment, as the page's thread says it."""
    return [
        "  "
        + SENTENCES["attached_line"].format(
            name=shown(a["name"]), how=how_words(a), tokens=f"{a['tokens']:,}"
        )
        for a in attachments
    ]


def track_line(track: dict[str, Any]) -> str:
    """A tracked vector, its blocks and its label, as /settings and /history give them."""
    return (
        f"track: {PurePosixPath(track['file']).stem} (sha256 {track['sha256'][:12]}…), "
        f"{tracking.table_words(track)}"
    )


def format_history(result: dict[str, Any]) -> str:
    """The conversation on the current branch, one block per turn, marks and notes under
    each reply. A tracked chat says what it tracks first, and each reply its reading."""
    lines = [track_line(track) for track in result.get("track") or []]
    if not result["turns"]:
        return "\n".join([*lines, "Nothing yet: this conversation starts with your next message."])
    for turn in result["turns"]:
        who = "you" if turn["role"] == "user" else "model"
        if reasoning := turn.get("reasoning"):  # headed as the reply streamed
            answer = turn["text"].strip()
            lines += ["model:", "— reasoning —", reasoning.strip()]
            lines += ["— answer —", answer] if answer else []
        elif result.get("mode") == "continuation":  # each part as sent, spaces and all
            lines.append(f"{who}: {repr(turn['text']) if turn['text'] else NOTHING_ADDED}")
        else:
            lines.append(f"{who}: {turn['text'].strip()}")
        lines += attached_lines(turn.get("attachments") or [])
        if found := turn.get("found"):
            lines.append(searched_line(found))
        if turn["marks"]:
            lines.append("  marked: " + ", ".join(as_listed(m["label"]) for m in turn["marks"]))
        lines += [f"  {line}" for line in tracking.reading_lines(turn.get("track") or [])]
        lines += [f"  note: {n['text']}" for n in turn["notes"]]
    return visible_controls("\n".join(lines))


def searched_line(found: dict[str, Any]) -> str:
    """/history's line under a searched message: the words and what search added, or which
    empty state it was."""
    # By meaning: nothing matched, matched but none added, or each part added with its similarity.
    if found.get("method") == "meaning":
        if not found["matched"]:
            return "  searched by meaning: nothing matched"
        if not found["parts"]:
            return f"  searched by meaning: {found['matched']:,} matched, none added"
        added = ", ".join(
            p["id"] + (f' "{shown(p["title"])}"' if p["title"] else "")
            + f" (similar in meaning: {shown_score(p['score'], found['min_similarity'])})"
            for p in found["parts"]
        )  # fmt: skip
        return f"  searched by meaning: added {added} ({found['tokens']:,} tokens)"
    if not found["words"]:
        return "  searched: nothing to search for, only common words and single letters or digits"
    words = f"  searched for {', '.join(found['words'])}"
    if not found["matched"]:
        return f"{words}: nothing matched"
    if not found["parts"]:  # why, from what was left out
        said = {"already in the chat": "already in the chat", "budget": "didn't fit the budget"}
        reason = ", or ".join(s for why, s in said.items() if found["left_out"].get(why))
        return f"{words}: {found['matched']:,} matched, none added ({reason})"
    added = ", ".join(
        p["id"] + (f' "{shown(p["title"])}"' if p["title"] else "") for p in found["parts"]
    )
    return f"{words}: added {added} ({found['tokens']:,} tokens)"


def format_branches(result: dict[str, Any]) -> str:
    """Each fork on the current path, its options numbered "2 of 3", the current one starred."""
    if not result["forks"]:
        return "This conversation has no branches yet. /regen, /edit and /undo make them."
    lines = ["/switch TURN_ID goes to the newest reply on a branch."]
    for fork in result["forks"]:
        options = fork["options"]
        if fork["at"] is None:
            where = "At the start"
        elif fork["at_role"] == "user":
            where = f"Your message {branch_text(fork['at_text'])}"
        else:
            where = f"After the reply {short(fork['at_text'], 50)}"
        if fork["at"] == result["head"]:
            where += ", where you are now (branches you went back from)"
        lines.append(f"{where}:")
        for i, option in enumerate(options, 1):
            star = "*" if option["current"] else " "
            who = "reply" if option["role"] == "assistant" else "message"
            text = branch_text(option["text"])
            lines.append(f" {star} {option['turn_id']}  {who} {i} of {len(options)}: {text}")
    return "\n".join(lines)


def format_branch_ends(result: dict[str, Any]) -> str:
    """Every branch end, newest first, with where it came from; then the marked replies."""

    def source(start: dict[str, Any] | None) -> str:
        if start is None:
            return "the only branch"
        what = "reply" if start["kind"] == "reply" else "message"
        return f"from {what} {start['k']} of {start['n']} (seed {start['seed']})"

    n = len(result["ends"])
    lines = [f"{n} branch end{'' if n == 1 else 's'}, newest first. /switch TURN_ID goes to one."]
    for end in result["ends"]:
        star = "*" if end["current"] else " "
        went_on = "" if end["continued"] or end["from"] is None else ", not continued"
        marked = f", {end['marked']} marked" if end["marked"] else ""
        lines.append(
            f" {star} {end['turn_id']}  {source(end['from'])}{went_on}: {end['turns']} turns"
            f"{marked}, seed {end['seed']}: {short(end['text'], 50)}"
        )
    if result["marked"]:
        lines.append("Marked replies, newest mark first:")
    for reply in result["marked"]:
        labels = ", ".join(as_listed(m["label"]) for m in reply["marks"])
        texts = "; ".join(n["text"] for n in reply["notes"])
        note = f" (note: {short(texts, 40)})" if texts else ""
        lines.append(f"   {reply['turn_id']}  {labels}{note}: {short(reply['text'], 50)}")
    return "\n".join(lines)


def compare_order(result: dict[str, Any]) -> list[int]:
    """Compare's groups in the order they're shown: by value, ascending (so strength 0
    comes first), when they differ in one setting and every value is a number; otherwise
    in the order they were made."""
    groups = result["groups"]
    values = [
        next(iter(g["settings"].values())) if len(g["settings"]) == 1 else None for g in groups
    ]
    made = list(range(len(groups)))
    if all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
        return sorted(made, key=lambda g: values[g])
    return made


def format_compare(result: dict[str, Any]) -> str:
    """The replies to one message, by group, what's the same in all, and where they part."""
    groups = result["groups"]
    order = compare_order(result)
    shown = {g: i for i, g in enumerate(order, 1)}  # a group's number is its place
    n = len(result["replies"])
    lines = [f"{n} repl{'y' if n == 1 else 'ies'} to {short(result['message']['text'], 50)}:"]
    for r in result["replies"]:
        star = "*" if r["current"] else " "
        group = f", group {shown[r['group']]}" if len(groups) > 1 else ""
        labels = ", ".join(as_listed(m["label"]) for m in r["marks"])
        count = r["output_tokens"]
        lines.append(
            f" {star} {r['k']}. {r['call_id']}  seed {r['seed']}{group}, stop {r['stop_type']}, "
            f"{count} token{'' if count == 1 else 's'}"
            f"{f', marked {labels}' if labels else ''}: {short(r['text'], 50)}"
        )
    for i, g in enumerate(order, 1):
        if len(groups) > 1:
            values = ", ".join(f"{k} {ending(v)}" for k, v in groups[g]["settings"].items())
            lines.append(f"Group {i}: {values}")
    lines.append(
        f"The same in all: {len(result['same'])} settings, "
        + ("the same prompt." if result["same_prompt"] else "but not the same prompt.")
    )
    for pair in result["pairs"]:
        if pair["first_different_token"] is None:
            where = "identical"
        elif pair.get("reasoning_differs"):
            where = (
                f"part at token {pair['first_different_token']}. These replies' reasoning differs"
            )
        elif pair["prefix"]:
            where = f"agree until one stops, at token {pair['first_different_token']}"
        elif pair["first_different_char"] is None:  # equal answers on a thinking model
            where = (
                f"part at token {pair['first_different_token']}, "
                "outside the reasoning and the answer"
            )
        else:
            of = " of the answer" if "reasoning_differs" in pair else ""  # a thinking model's
            where = (
                f"part at token {pair['first_different_token']} "
                f"(character {pair['first_different_char']}{of})"
            )
        lines.append(f"Seed {pair['seed']}: {pair['a']} and {pair['b']} {where}.")
    again = result["again"]
    if again:
        now = ", ".join(f"{k} {written(v)}" for k, v in again["now"].items())
        noun = "seed" if len(again["seeds"]) == 1 else "seeds"
        seeds = ", ".join(str(seed) for seed in again["seeds"])
        lines.append(f"/regen same makes {noun} {seeds} again{f' at {now}' if now else ''}.")
    return "\n".join(lines)


def format_state(result: dict[str, Any]) -> str:
    """Where things are, in a line or two."""
    model = {"none": "no model loaded", "starting": "the model is starting"}.get(
        result["model"], f"the model is {result['model']}"
    )
    if result["conversation_id"] is None:
        return f"No conversation; {model}."
    line = (
        f"Conversation {result['conversation_id']} (profile {result['profile']}): "
        f"{len(result['turns'])} turns on this branch; {model}."
    )
    if result["unanswered"]:
        line += f" Your last message got no reply: {short(result['unanswered']['text'], 40)}"
    return line


def format_pairs(result: dict[str, Any]) -> str:
    """/pairs: the files by name; or one file's counts and description, the first pair as the
    profile would send it, and the problem, if there is one, as a refusal is printed."""
    from clarity_chat.maker import about, escaped

    if "saved" in result:
        return (
            f"Replaced {result['saved']}.\n"
            if result["replaced"]
            else f"Saved as {result['saved']}.\n"
        )
    if "files" in result:
        files = "".join(f"  {name}\n" for name in result["files"])
        usable = ", ".join(result["profiles"]) or "none"
        files = files or "No pairs files in local/pairs/ yet.\n"
        return f"{files}Profiles a make can use: {usable}.\n"
    lines = []
    if result["counts"] is not None:
        lines += about(result["counts"], result["description"], result["author"])
    if first := result.get("prompts", [])[:2]:
        lines.append(
            f"The first pair, as {result['profile']} would send it (each prompt is read at its "
            "last token):"
        )
        for prompt in first:
            lines += [f"--- {prompt['side']} ---", escaped(prompt["text"])]
    if result["problem"] is not None:
        lines.append(f"! {result['problem']}")
    return "".join(f"{line}\n" for line in lines)


PROFILE_CAVEAT = (
    "A row without the mark can still be refused when it starts, since the GPU can use only "
    "part of it."
)


SHOWN_PIECE = {"message": "[your first message]", "reply": "[the reply]"}


def format_profile_check(result: dict[str, Any]) -> str:
    """`/profiles check`: the plain line, then the first prompt with your message and the
    reply as placeholders, then any text read as a single token. When the prompt can't be
    shown, why, and the system message as you wrote it."""
    if result["problem"] is not None:
        return result["problem"]
    first = result["first_prompt"]
    pieces = first["pieces"]
    if first["unavailable"] is not None:
        lines = [first["unavailable"]]
        system = [p["text"] for p in pieces if p["kind"] == "system"]
        lines += ["--- your system message ---", *map(visible_controls, system)] if system else []
    else:
        bos = {
            None: "",
            True: "; starts with the start token (BOS)",
            False: "; no start token (BOS)",
        }
        text = "".join(SHOWN_PIECE.get(p["kind"], p["text"]) for p in pieces)
        lines = [first["line"], f"--- first prompt{bos[first['bos']]} ---", visible_controls(text)]
    for flag in first["flags"] or []:
        lines.append(
            f"{FLAG_WARNINGS['special_tokens_in_content']} ({flag['in']}): "
            + visible_controls(", ".join(flag["tokens"]))
        )
    return "\n".join(lines)


def format_profiles(result: dict[str, Any]) -> str:
    """Each model with its why line and the values all its profiles share, a heading per
    checkpoint when it has several, then each profile with the values that differ, its size
    and its description. Your models and the test model follow; then the profiles that don't
    load, this computer's memory and what the list doesn't check."""
    rows, families = result["profiles"], result["families"]
    if not rows:
        return "No profiles in profiles/ or local/profiles/."
    owner = {e["model"]: n for n, m in enumerate(families) for e in m["entries"]}
    groups: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        if row["error"] is None:
            groups.setdefault(owner[row["model"]], []).append(row)
    lines = []
    for n, family in enumerate(families):
        if n not in groups:
            continue
        if family["family"] is None and "Your models" not in lines:
            lines.append("Your models")
        elif family["family"] is not None and not family["shortlisted"]:
            lines.append("Test model")
        lines += model_section(family, groups[n], result)
    if broken := [row for row in rows if row["error"] is not None]:
        lines.append("Profiles that don't load")
        lines += [f"    {row['name']}: {row['error']}" for row in broken]
    lines.append(
        memory_line(result["memory_bytes"], result["gpu_limit_bytes"], result["torch_error"])
    )
    return "\n".join([*lines, result["not_checked"]])


def memory_line(memory: int | None, gpu_limit: int | None, torch_error: str | None) -> str:
    """/profiles' last line before what isn't checked: the memory the computer is sold as
    (binary GB, as Apple and setup give it), then the figure the mark compares with in the
    decimal GB the sizes use: Metal's recommended maximum where Clarity read it, else memory, so a
    16.1 GB row beside "16 GB" isn't read as wrongly unmarked. A torch that won't import is
    named first, since it's why the limit wasn't read."""
    torch = f"Clarity couldn't import torch ({torch_error})" if torch_error else None
    words = None
    if memory is not None:
        sold = memory / 1024**3
        words = f"{sold:.0f}" if sold.is_integer() else f"{sold:.1f}"
    if gpu_limit is not None:
        return (
            f"This computer: {f'{words} GB of memory. ' if words else ''}Metal recommends at "
            f"most {gb(gpu_limit)} GB for its GPU, as the sizes above count it. A larger row "
            "is marked, since a start on the GPU refuses it. A row without the mark can still "
            "be refused: a start also needs memory for the context."
        )
    if memory is None:
        if torch:
            return f"{torch} and can't read this computer's memory, so no row is marked."
        return "Clarity can't read this computer's memory, so no row is marked."
    line = (
        f"This computer: {words} GB of memory ({gb(memory)} GB as the sizes above count it). "
        f"{PROFILE_CAVEAT}"
    )
    if torch:
        return (
            f"{torch}, so Clarity can't read Metal's recommended maximum for this Mac's GPU. "
            f"The marks compare with this computer's memory instead. {line}"
        )
    return line


def model_section(
    model: dict[str, Any], rows: list[dict[str, Any]], result: dict[str, Any]
) -> list[str]:
    """One model's lines in /profiles: its name and why, the shared values, then its rows
    under their checkpoints' headings and yours under "Yours"."""
    shipped = [row for row in rows if not row["local"]]
    headed = len({row["checkpoint"] for row in shipped}) > 1
    name = model["name"] if headed else model["name"] + on_ndif(model["entries"])
    lines = [f"{name}: {model['why']}" if model["why"] else name]
    tags = [profile_tags(row, headed) for row in rows]
    shared = [t for t in tags[0] if len(rows) > 1 and all(t in other for other in tags)]
    if shared:
        lines.append(f"  All of these: {' · '.join(v for _, v in shared)}")  # a value has commas
    checkpoint = None
    for row, own in zip(rows, tags, strict=True):
        if row["local"] and shipped and checkpoint != "Yours":
            checkpoint = "Yours"
            lines.append("  Yours")
        elif headed and not row["local"] and row["checkpoint"] != checkpoint:
            checkpoint = row["checkpoint"]
            lines.append(checkpoint_heading(model, checkpoint))
        words = [value for field, value in own if (field, value) not in shared]
        if row["size_bytes"] is not None:
            mark = f", {mark_words(result)}" if marked(row["size_bytes"], result) else ""
            words.append(f"{gb(row['size_bytes'])} GB{mark}")
        line = f"    {row['name']}" + (f" ({' · '.join(words)})" if words else "")
        line += "" if row["fetched"] else f" (not fetched: clarity fetch {row['model']})"
        lines.append(line + (f": {row['description']}" if row["description"] else ""))
    return lines


def checkpoint_heading(model: dict[str, Any], checkpoint: str) -> str:
    """A checkpoint's heading from the model's entries, such as "  Instruct (on NDIF, checked
    DATE): tuned to follow instructions in a chat"."""
    entries = [e for e in model["entries"] if e["checkpoint"] == checkpoint]
    line = next((e["line"] for e in entries if e["line"]), None)
    heading = f"  {checkpoint}{on_ndif(entries)}"
    return heading + (f": {line[0].lower()}{line[1:].removesuffix('.')}" if line else "")


def on_ndif(entries: list[dict[str, Any]]) -> str:
    """The words "(on NDIF, checked DATE)", with the latest date among `entries` (those a
    heading or a model's line covers), after a space; empty when none has a date."""
    dates = [e["ndif_checked"] for e in entries if e["ndif_checked"]]
    return f" (on NDIF, checked {max(dates)})" if dates else ""


# A profile's mode as its tag reads; chat and continuation read as named.
MODE_WORDS = {"text": "transcript"}


def profile_tags(row: dict[str, Any], headed: bool) -> list[tuple[str, str]]:
    """A row's values in words, in /profiles' order, each with the field it comes from:
    checkpoint (unless it's a heading), steered, backend, weights, mode, thinking."""
    tags = []
    if row["checkpoint"] and (row["local"] or not headed):
        tags.append(("checkpoint", row["checkpoint"]))
    if row["steered"]:
        tags.append(("steered", "steered"))
    tags.append(("backend", "Transformers" if row["backend"] == "transformers" else row["backend"]))
    if row["weights"]:
        tags.append(("weights", row["weights"]))
    tags.append(("mode", MODE_WORDS.get(row["mode"], row["mode"])))
    if (thinking := thinking_words(row)) is not None:
        tags.append(("thinking", thinking))
    return tags


def thinking_words(row: dict[str, Any]) -> str | None:
    """A shortlisted model's thinking switch as set, or a model of your own's template_kwargs."""
    thinking = row["thinking"]
    if not thinking:
        return None
    if row["family"] is None:
        return ", ".join(f"{k} = {json.dumps(v)}" for k, v in thinking.items())
    value = thinking["value"]
    if value == "always":
        return "thinks, always"
    if isinstance(value, bool):
        return "thinking on" if value else "thinking off"
    return f"{thinking['key']} = {json.dumps(value)}"


def format_chats(chats: list[dict[str, Any]]) -> str:
    """One line per conversation: ID (it starts with the local start time), profile and its
    description, title."""
    if not chats:
        return "No conversations in logs/ yet."
    lines = []
    for chat in chats:
        if chat["error"]:
            lines.append(f"{chat['log_id']}  can't be read: {chat['error']}")
            continue
        title = chat["title"] if chat["title"] is not None else "(no messages)"
        profile = chat["profile"] + (f": {chat['description']}" if chat["description"] else "")
        lines.append(f"{chat['log_id']}  {profile}  {title}")
    return "\n".join(lines)


FLAG_WARNINGS = {  # a reply's flags in words, page and terminal
    "special_tokens_in_content": "! text read as a single token",
    "incomplete_output_ids": "! some output token IDs are missing, so replay compares text",
    "text_differs_from_ids": "! the text differs from its token IDs",
    "reply_not_split": (
        "! Clarity couldn't tell where this prompt's messages end, so this reply isn't split "
        "into reasoning and answer."
    ),
    "split_differs": (  # a replay's only
        "! The output IDs match, but the replay splits them into reasoning and answer "
        "differently from the call. Its prompt_text or message_spans may have been edited."
    ),
}
FLAG_DETAILS = {  # the page links each to Details, which shows the reply as written
    "unplaced_output": "! part of this reply is neither reasoning nor answer",
    "control_tokens_in_output": (
        "! this reply holds a control token before its end, which its text doesn't show"
    ),
    "message_spans_failed": "! working out where this prompt's messages sit failed with an error",
}
CHECK = "check_failed:"
STOP_CUT = "cut at a stop string"
CONTEXT_FULL = "stopped: the context is full"
# The box under a reply with no answer says why, in its first sentence: the facts line has
# max_tokens and Settings' link.
NO_ANSWER_BOX = tuple(s.split(". ")[0].removesuffix(".") + "." for s in NO_ANSWER)
CANCELLED = {"prompt": " before the reply started", "reply": " during the reply", None: ""}


def trimmed_messages(call: dict[str, Any]) -> int:
    """How many of the prompt's messages the chat template stripped of edge whitespace, as
    the call's message spans mark them. A log is untrusted: a span it breaks counts none."""
    spans = call.get("message_spans")
    if not isinstance(spans, list):  # None before v0.2.1, or {"unavailable": REASON}
        return 0
    return sum(1 for s in spans if isinstance(s, dict) and s.get("trimmed") is True)


def flag_words(call: dict[str, Any], settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """A call's flags in the words the page's facts line and the terminal share: `plain`
    facts, first any messages the chat template trimmed (from the message spans), then the
    stop string that cut the reply; `context_full`, which each surface says with its next
    step; `warn` items, each "!" and whether Details explains it (`no_answer`: the box under
    a reply with reasoning and no answer says it); and `named`, flags with no words, such as
    a later version's.
    `settings`: a replay's, which are its call's."""
    flags = call.get("flags") or []
    plain, warn, said = [], [], {"context_full", *FLAG_WARNINGS, *FLAG_DETAILS}
    if trimmed := trimmed_messages(call):
        noun = "message" if trimmed == 1 else "messages"
        plain.append(
            f"the chat template removed spaces and line breaks from the ends of {trimmed} {noun}"
        )
    if call.get("stop_type") == "word":  # a hand-edited log may lack the word
        word = call.get("stopping_word")
        plain.append(f"cut at {written(word)}" if isinstance(word, str) and word else STOP_CUT)
    if "empty_reply" in flags:
        if any(s["kind"] == REASONING for s in call.get("output_spans") or []):
            if "cancelled" not in flags:  # you stopped it: the page has no box then either
                box = NO_ANSWER_BOX["length" in flags]
                warn.append({"text": f"! {box}", "details": False, "no_answer": True})
        else:
            plain.append("empty reply (nothing, or only blank space)")
        said.add("empty_reply")
    if "length" in flags:  # last, so its next step follows it (the template's link)
        limit = (call["settings"] if settings is None else settings)["max_tokens"]["value"]
        plain.append(f"stopped at the token limit (max_tokens {limit})")
        said.add("length")
    if "cancelled" in flags:
        during = call.get("cancelled_during")  # another version's point reads as no point
        plain.append(
            "stopped by you" + (CANCELLED.get(during, "") if isinstance(during, str) else "")
        )
        said.add("cancelled")
    ignored = sum(1 for e in call.get("not_applied") or [] if e.get("affects_output"))
    if ignored:
        noun = "setting" if ignored == 1 else "settings"
        warn.append({"text": f"! {ignored} {noun} not applied", "details": True})
        said.add("not_applied")
    if any(isinstance(w, str) and READ_AS_ONE_TOKEN in w for w in call.get("warnings") or []):
        flags = [f for f in flags if f != "special_tokens_in_content"]  # the sentence says it
    warn += [{"text": text, "details": False} for f, text in FLAG_WARNINGS.items() if f in flags]
    warn += [{"text": text, "details": True} for f, text in FLAG_DETAILS.items() if f in flags]
    checks = [f.removeprefix(CHECK) for f in flags if f.startswith(CHECK)]
    if checks:
        noun = "check" if len(checks) == 1 else "checks"
        warn.append(
            {"text": f"! {len(checks)} {noun} failed: {', '.join(checks)}", "details": True}
        )
    return {
        "plain": plain,
        "context_full": "context_full" in flags,
        "warn": warn,
        "named": [f for f in flags if f not in said and not f.startswith(CHECK)],
    }


def flag_lines(call: dict[str, Any], settings: dict[str, Any] | None = None) -> list[str]:
    """A reply's flags on the terminal, in the page's words, each on its own line; a flag
    with no words by name. `settings`: a replay's, which are its call's."""
    words = flag_words(call, settings)
    lines = [f"! {fact}" for fact in words["plain"]]
    lines += [f"! {CONTEXT_FULL}"] if words["context_full"] else []
    other = [quoted(s["text"]) for s in call.get("output_spans") or [] if s["kind"] == "other"]
    warned = set(NO_ANSWER) & set(call.get("warnings") or [])  # a live call's, in full
    for item in words["warn"]:
        if item.get("no_answer") and warned:
            continue
        if other and item["text"] == FLAG_DETAILS["unplaced_output"]:  # the page's Details
            lines.append(f"{item['text']}: {', '.join(other)}")  # shows it; here, the text
        elif item["text"] == FLAG_DETAILS["message_spans_failed"] and isinstance(
            spans := call.get("message_spans"), dict
        ):  # Details says the error; here, the line does
            lines.append(f"{item['text']}: {shown(str(spans.get('unavailable')))}")
        else:
            lines.append(item["text"])
    return lines + ["! flags: " + ", ".join(words["named"])] if words["named"] else lines


def quoted(text: str) -> str:
    """A model's or your text in a sentence: its first 60 characters, controls shown."""
    return repr(visible_controls(text[:60]))


def continues(head_text: str | None) -> str:
    """Where the next message goes: after the reply it follows, or at the start."""
    if head_text is None:
        return "at the start"
    return f"after: {quoted(head_text)}" if head_text else "after a reply with no answer"


def format_resume(result: dict[str, Any]) -> str:
    """What a resume restored and what differs today."""
    record = result["resume"]
    where = continues(result["head_text"])
    lines = [
        f"Resumed {record['conversation_id']} with profile {result['profile']} "
        f"({result['model']}, {result['mode']} mode), as logged. It continues {where}. "
        "/history shows the conversation so far."
    ]
    lines += [f"! {warning}" for warning in result["warnings"]]
    if record["unanswered"]:
        lines.append(
            f"! Your last message got no reply (its call failed or was cut off): "
            f"{record['unanswered']['text'][:60]!r}. Send it again to get one."
        )
    if record["head_guessed"]:
        lines.append(
            "! This log is from v0.1.0, which didn't record /undo or failed calls, so it "
            "continues after the last reply. /branches shows the others."
        )
    differ = result["differ"]["items"]  # the session's, which the page counts too
    lines += [f"! {item['text']}" for item in differ]
    if not differ:
        lines.append("Nothing Clarity checks differs from when this chat was written.")
    if record["chat_settings"]:
        values = ", ".join(f"{k} = {written(v)}" for k, v in record["chat_settings"].items())
        lines.append(f"Restored /set values: {values}.")
    if record["not_recorded"]:
        lines.append(
            "Not compared, because the log doesn't record them: "
            + ", ".join(record["not_recorded"])
            + "."
        )
    if record["render"] is not None and record["render"]["identical"]:
        lines.append(render_line(record["render"]))
    return "\n".join(lines)


def format_status(record: dict[str, Any], steerable: bool) -> str:
    """The status line after a reply. `steerable`: the profile has a steering vector, so an
    unsteered reply says "not steered", as the page's facts line does."""
    timings = record.get("timings") or {}
    # llama.cpp writes no timings for a reply cancelled mid-stream: unknown, not zero.
    known = "prompt_ms" in timings or "predicted_ms" in timings
    seconds = (timings.get("prompt_ms", 0) + timings.get("predicted_ms", 0)) / 1000
    seed = record["settings"]["seed"]
    parts = [
        f"stop {record.get('stop_type')}",
        f"{len(record.get('output_ids', []))} tokens",
        f"{seconds:.1f} s" if known else "time unknown",
        f"seed {seed['value']}" + (f" ({seed['origin']})" if seed["origin"] != "profile" else ""),
        f"context {record['n_prompt_client'] + len(record.get('output_ids', [])):,} of "
        f"{record['n_ctx']:,}",
        record["call_id"],
    ]
    if record.get("prefill_parts"):
        parts.append("starts with your text")
    # What steered this reply, from its record: not the current setting.
    steering = (record.get("request") or {}).get("steering")
    if steering:
        parts.append(f"steered ×{steering['scale']}")
    elif steerable:
        parts.append("not steered")
    return "[" + " · ".join(parts) + "]"


def made_elsewhere(call: dict[str, Any]) -> str | None:
    """The line under a steered reply whose vector was made on another model entry than the
    one that answered, from the call's record. None when they match or the maker is unknown."""
    made = call.get("vector_made_on")
    maker = made.get("model") if isinstance(made, dict) else None
    if not isinstance(maker, str) or maker == (call.get("model") or {}).get("name"):
        return None
    return f"steered with a vector made on {visible_controls(maker)}, not on this model's weights"


def ending(value: Any, width: int = 50) -> str:
    """A value as a profile writes it, a long one cut to its end: a prefill /continue made
    differs at the end, where your text is."""
    text = written(value)
    return text if len(text) <= width else "…" + text[1 - width :]


def branch_text(text: str) -> str:
    """A message or part in /branches: its start, quoted, or that it's empty."""
    return short(text, 50) if text else NOTHING_ADDED


def short(value: Any, width: int = 70) -> str:
    text = repr(value)
    return text if len(text) <= width else text[: width - 1] + "…"


def format_replay(record: dict[str, Any], settings: dict[str, Any]) -> str:
    """A replay's result: identical or not, and every recorded fact that differs.
    `settings`: its call's, which the replay ran with."""
    if record["identical"]:
        lines = [f"Identical: same {record['compared']}. ({record['replay_id']})"]
    else:
        stop, n = record["stop_types"], record["n_output_ids"]
        where = (
            f"output token {record['first_different_token']}"
            if "first_different_token" in record
            else f"character {record['first_different_char']} of the text"
        )
        lines = [
            f"Different {record['compared']}: from {where};"
            f" stop {stop['logged']} -> {stop['now']}; {n['logged']} -> {n['now']} tokens."
            f" ({record['replay_id']})",
            f"  logged: {short(record['logged_output_text'], 200)}",
            f"  now:    {short(record['output_text'], 200)}",
        ]
    diffs = record["differences"]
    notes = replay_notes(record)  # what wasn't compared, and how the readings compared
    if diffs:
        lines.append("Differs from the logged call:")
        for fact, entries in diffs.items():
            for entry in entries[:5]:
                lines.append(
                    f"  {fact}: {entry['path']}: {short(entry['logged'])} -> {short(entry['now'])}"
                )
            if len(entries) > 5:
                lines.append(f"  {fact}: {len(entries) - 5} more (see the replay record)")
    else:
        # A gone vector is a difference too: it comes first, so the two lines don't read as
        # opposite.
        if gone := gone_note(record):
            lines.append(gone)
            notes.remove(gone)
        lines.append(
            f"Nothing {'else ' if gone else ''}recorded differs: build, flags, /props, "
            "environment, machine, model file, client."
        )
    lines += notes
    if record["unexplained_difference"] and compared_all(record):
        lines.append(
            "! The output differs, but nothing that could change it does. That is the "
            "nondeterminism replay exists to catch: keep this log."
        )
    elif record["unexplained_difference"]:  # the notes above say what wasn't compared
        lines.append(
            "! The output differs, but nothing compared that could change it does. It may be "
            "the nondeterminism replay exists to catch: keep this log."
        )
    lines += flag_lines(record, settings)
    return "\n".join(lines)


class ChatLoop:
    """Reads lines, runs commands, sends messages. Input and output are injectable for tests."""

    def __init__(
        self,
        session: Session,
        profile_name: str,
        read: Callable[[str], str],
        write: Callable[[str], None],
        resume: str | None = None,
        attach: dict[str, Any] | None = None,
    ) -> None:
        """`read(default)` returns one input, prefilled with `default` (for /edit).
        `resume`: a log to continue instead of starting with `profile_name`. Everything
        written goes through visible_controls, so no line (a label from a resumed log, say)
        sends the terminal a control character."""
        self.session = session
        self.profile_name = profile_name
        self.resume = resume
        self.read = read
        self.write: Callable[[str], None] = lambda text: write(visible_controls(text))
        self.draft = ""  # prefilled in the next input
        self.listed = False  # the waiting line was just printed: not again before the prompt
        self.mid_line = False  # streamed text ended without a newline (/steer's draft)
        self.part: str | None = None  # the part of the reply streaming, once one has one
        # The values a running /sweep makes replies at, from its events; 0: none runs.
        self.sweep_n = 0
        self.commands = Commands(session)
        self.attach = attach or {}  # --attach's files, read before the start

    def start(self) -> None:
        if self.resume is not None:
            self.write(f"Resuming {self.resume} …\n")
            result = self.commands.run("resume", self.resume, self.on_event, paths=True)
            self.write(format_resume(result) + "\n")
        else:
            self.write(f"Starting profile {self.profile_name} …\n")
            result = self.commands.run("profile", self.profile_name, self.on_event, paths=True)
            for warning in result["warnings"]:
                self.write(f"! {warning}\n")
            self.write(
                f"Ready: {result['model']} ({result['mode']} mode), "
                f"conversation {result['conversation_id']}. /help for commands.\n"
            )
        self.commands.preread = dict(self.attach)  # each is used once
        for path in self.attach:  # only the count waited for the model; a refusal goes on
            self.command("attach", path)

    def run(self) -> None:
        self.start()
        while True:
            draft, self.draft = self.draft, ""
            conversation = self.session.conversation
            listed, self.listed = self.listed, False  # the command just printed it
            if conversation is not None and conversation.pending and not listed:
                self.write(format_pending(summaries(conversation.pending)) + "\n")
            try:
                line = self.read(draft)
            except KeyboardInterrupt:
                continue
            except EOFError:
                if conversation is not None and conversation.pending:
                    self.write(not_kept(conversation.pending) + "\n")
                return
            if not self.handle(line):
                return

    def handle(self, line: str) -> bool:
        """Run one input. Returns False to quit."""
        if line.startswith("//"):
            return self.command("say", line[1:])
        if line.startswith("/"):
            name, raw = split_command(line)
            name = {"exit": "quit", "q": "quit"}.get(name, name)
            if name == "edit":
                return self.edit(raw)  # the new message exactly as typed
            if name == "continue":
                return self.continue_(raw)  # the new start exactly as typed
            if name == "keep" and raw.strip() == "steering_scale":
                return self.keep()
            # A message goes as typed, like a plain line, and so does /pairs save's text;
            # other commands parse their args.
            return self.command(name, raw if name in ("say", "pairs") else raw.strip())
        if not line and not self.session.continuing():  # an empty Enter; spaces get /say's refusal
            return True
        return self.command("say", line)

    def resume_hint(self, server_stopped: bool) -> None:
        conversation = self.session.conversation
        if server_stopped and conversation is not None:
            # The log file's name, which /resume takes (a copied log's differs from its ID).
            self.write(f"/resume {conversation.log.path.stem} starts it again.\n")

    def give_back(self, name: str, args: str) -> str:
        """A message that wasn't answered (stopped, too long, or a failed call) goes back in
        the input, and the sentence says so; the page puts it back in its box. One that
        starts with "/" comes back escaped, so sending the draft sends the message again,
        never a command ("//quit", not "/quit")."""
        if name not in ("say", "edit", "continue"):
            return ""
        # An edit comes back as the edit, so Enter edits again, with its attachments;
        # "/edit /…" needs no escape. So does a /continue.
        if name in ("edit", "continue"):
            self.draft = f"/{name} {args}"
        else:
            self.draft = "/" + args if args.startswith("/") else args
        return " Your message is back in the input to edit or send again."

    def searched(self, call: dict[str, Any]) -> None:
        """After a searched message's status line, what search added, as /history says it
        (the page's "From documents")."""
        conversation = self.session.conversation
        turn = conversation.turns.get(call.get("parent_id")) if conversation else None
        if turn is not None and turn.found is not None:
            self.write(searched_line(found_summary(turn.found)) + "\n")

    def keeps(self) -> None:
        """After /edit: the attachments the edited message keeps, as the page's Edit says."""
        conversation = self.session.conversation
        assert conversation is not None
        users = [t for t in conversation.path_to(conversation.head) if t.role == "user"]
        if users and users[-1].attachments:
            self.write(SENTENCES["keeps"].format(names=names(users[-1].attachments)) + "\n")

    def command(self, name: str, args: str) -> bool:
        """Run a registry command and show its result. Returns False to quit."""
        self.mid_line, self.part, self.sweep_n = False, None, 0
        try:
            result = self.run_cancellable(name, args)
        except CancelledBeforeReply as e:
            self.write(f"\n! {e} No reply was added.{self.give_back(name, args)}\n")
            return True
        except BackendError as e:
            calling = name in ("say", "regen", "edit", "continue")
            told = f"\n! Call failed: {e}" if calling else f"! {e}"
            self.write(f"{told}{self.give_back(name, args)}\n")
            self.resume_hint(e.server_stopped)
            return True
        except (ContextError, SearchRefused) as e:  # too long, or refused: nothing was sent
            said = e.terminal if isinstance(e, SearchRefused) else e  # the terminal's commands
            self.write(f"! {said}{self.give_back(name, args)}\n")
            return True
        except ConfigError as e:
            self.line_end()  # a draft that was stopped or failed its check
            self.write(f"! {e}\n")
            return True
        if name in ("say", "edit"):
            self.write("\n")
            self.show_call(result)
            self.searched(result["call"])
            if name == "edit":
                self.keeps()
        elif name in ("regen", "continue"):
            self.write("\n")
            replies = result["replies"]
            for k, reply in enumerate(replies, 1):
                if len(replies) > 1:
                    self.write(f"reply {k}: ")
                self.show_call(reply)
            if result.get("stopped"):
                self.write(f"! Stopped. {result['stopped']}\n")
                self.resume_hint(result.get("server_stopped", False))
            if len(replies) > 1:
                self.write("/branches lists them.\n")
        elif name == "sweep":
            self.show_sweep(result)
        elif name == "quit":
            if result.get("dropped"):
                self.write(not_kept(result["dropped"]) + "\n")
            return False
        elif name == "help":
            self.write(format_help(result) + "\n")
        elif name == "prompt":
            as_repr = args.split()[-1:] == ["repr"]
            self.write(format_prompt(result["call"], as_repr=as_repr) + "\n")
        elif name == "settings":
            self.write(format_settings(result) + "\n")
        elif name == "probs":
            self.write(format_probs(result) + "\n")
        elif name in ("new", "profile"):
            self.write(
                f"New conversation {result['conversation_id']} with profile "
                f"{result['profile']} ({result['model']}, {result['mode']} mode).\n"
            )
            for warning in result["warnings"]:
                self.write(f"! {warning}\n")
            if result.get("dropped"):
                self.write(not_kept(result["dropped"]) + "\n")
            if result.get("search_not_kept"):
                self.write(result["search_not_kept"] + "\n")
        elif name == "undo":
            where = continues(result["head_text"])
            went = result["attachments"]
            gone = f" {SENTENCES['undone_attachments'].format(names=names(went))}" if went else ""
            self.write(f"Undone. The next message continues {where}.{gone}\n")
        elif name == "set":
            record = result["record"]
            now = result["setting"]
            if record["name"] == "label_set" and now["value"] is None:  # no set in force
                self.write("label_set is back to none: this chat has no label set.\n")
            elif record["value"] is None:
                self.write(
                    f"{record['name']} is back to {written(now['value'])} ({now['origin']}).\n"
                )
            else:
                self.write(f"{record['name']} = {written(record['value'])} for this chat.\n")
            for line in label_lines(result.get("labels", [])):  # the set's labels and definitions
                self.write(line + "\n")
            for w in result.get("warnings", []):  # meaning without bge-m3
                self.write(f"! {problem_words(w, True, 'chat', False)}\n")
            for notice in result.get("notices", []):  # the prefill's
                self.write(f"! {notice}\n")
            if memory := result.get("memory"):  # what the new size uses
                self.write(memory["text"] + "\n")
        elif name == "title":
            self.write(f"Titled {result['record']['title']!r}.\n")
        elif name == "compare":
            self.write(format_compare(result) + "\n")
        elif name == "state":
            self.write(format_state(result) + "\n")
        elif name == "profiles" and "first_prompt" in result:
            self.write(format_profile_check(result) + "\n")
        elif name == "profiles":
            self.write(format_profiles(result) + "\n")
        elif name == "pairs":
            self.write(format_pairs(result))
        elif name == "vector":
            from clarity_chat.maker import Made, readout

            self.write("\n".join(readout(Made(**result))) + "\n")
        elif name == "steer":
            self.write(steered_line(result) + "\n")
            for warning in result["warnings"]:
                self.write(f"! {warning}\n")
            if result["weights_note"]:  # a fact, not a warning
                self.write(f"{result['weights_note']}\n")
        elif name == "track":
            self.write(f"Tracked chat open on {result['profile']}.\n")
            for warning in result["warnings"]:
                self.write(f"! {warning}\n")
        elif name == "chats":
            self.write(format_chats(result["chats"]) + "\n")
        elif name == "history":
            self.write(format_history(result) + "\n")
        elif name == "attach" and "check" in result:
            self.write(format_check(result["check"]) + "\n")
        elif name == "attach" and "attached" in result:
            self.write(format_attached(result) + "\n")
            if result["already_in_chat"]:  # a note, as the sheet's: it's attached
                self.write(SENTENCES["already"] + "\n")
        elif name == "attach":
            self.write(format_pending(result["pending"]) + "\n")
            self.listed = True
        elif name == "search":
            self.write(format_searching(result) + "\n")
        elif name == "try":
            self.write(format_tried(result) + "\n")
        elif name == "documents" and "added" in result:
            self.write(format_added(result) + "\n")
        elif name == "documents":
            self.write(format_documents(result["documents"], "chat") + "\n")
        elif name == "detach":
            detached = names(result["detached"]) or "nothing"
            self.write(f"Detached {detached}. {format_pending(result['pending'])}\n")
            self.listed = True
        elif name == "branches":
            show = format_branch_ends if "ends" in result else format_branches
            self.write(show(result) + "\n")
        elif name == "switch":
            self.write(f"Switched. The next message continues {continues(result['head_text'])}.\n")
            if result["render"] and not result["render"].get("identical", True):
                self.write(f"! {render_line(result['render'])}\n")
        elif name == "resume":
            self.write(format_resume(result) + "\n")
            if result.get("dropped"):
                self.write(not_kept(result["dropped"]) + "\n")
        elif name in ("mark", "unmark", "note"):
            self.write(annotated(result["records"]) + ".\n")
            for warning in result.get("warnings", []):
                self.write(f"! {warning}\n")
        elif name == "replay":
            replay = result["replay"]
            assert self.session.conversation is not None  # a replay reads its calls
            call = self.session.conversation.calls[replay["call_id"]]
            self.write(format_replay(replay, call["settings"]) + "\n")
        elif name == "export":
            self.write(f"{format_export(result)}\n")
        elif name == "cancel":  # in the terminal, Ctrl-C cancels; between calls, nothing runs
            self.write("Cancelled.\n" if result["cancelled"] else "Nothing to cancel.\n")
        elif name == "keep":
            self.write(kept_line(result) + "\n")
        return True

    def keep(self) -> bool:
        """/keep steering_scale shows the line that changes and asks before it writes."""
        try:
            look = self.commands.run("keep", "steering_scale check", lambda e: None)
        except ConfigError as e:
            self.write(f"! {e}\n")
            return True
        self.write(kept_line(look) + "\n")
        if "already" in look:
            return True
        self.write("Write it? [y/N]\n")
        try:
            answer = self.read("")
        except (KeyboardInterrupt, EOFError):
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            self.write("Nothing was written.\n")
            return True
        return self.command("keep", "steering_scale")

    def show_sweep(self, result: dict[str, Any]) -> None:
        """Where the sweep stopped, and where the chat is now. Each reply's status line
        was printed under its value's heading as the reply ended."""
        self.line_end()
        name = result["name"]
        if not result["values"]:  # a sweep that stops has said where
            self.write(
                "Every seed already has a reply at each of these values. /compare shows them.\n"
            )
            return
        self.write("\n")
        if "stopped" in result or "cancelled" in result:
            last = result["values"][-1]  # where it stopped
            k = len(result["values"])  # each value listed was announced by its event
            where = f"{name} {setting_text(last['value'])} ({k} of {self.sweep_n})"
            if result.get("cancelled"):
                self.write(f"Cancelled at {where}.\n")
            else:
                self.write(f"! Stopped. At {where}: {result['stopped']}\n")
                self.resume_hint(result.get("server_stopped", False))
        now = setting_text(result["setting"]["value"])
        if (back := result.get("not_back")) is not None:
            to = setting_text(back["value"]) if back["origin"] == "chat" else ""
            self.write(
                f"! The model didn't start again at strength {setting_text(back['value'])} "
                f"({back['reason'].rstrip('.')}). This chat is at strength {now} now. "
                f"To go back: /set steering_scale {to}".rstrip()
                + "\n"
            )
            return
        self.write(
            f"Back at {name} {now}, on the reply you started from. "
            "/compare shows the replies side by side.\n"
        )

    def show_call(self, result: dict[str, Any]) -> None:
        """A finished call's warnings, flags and status line."""
        for warning in result["warnings"]:
            self.write(f"! {warning}\n")
        for line in flag_lines(result["call"]):
            self.write(line + "\n")
        if line := made_elsewhere(result["call"]):
            self.write(f"! {line}\n")
        conversation = self.session.conversation
        steerable = conversation is not None and conversation.profile.steering is not None
        self.write(format_status(result["call"], steerable) + "\n")

    def run_cancellable(self, name: str, args: str) -> dict[str, Any]:
        """Run a command with Ctrl-C mapped to /cancel, so a call is cancelled wherever it
        is, not only while the stream is read. When nothing can be cancelled (a model start,
        /documents add, /try, /pairs, /export), Ctrl-C ends Clarity as usual."""
        import signal

        def cancel(signum: int, frame: Any) -> None:
            if not self.commands.run("cancel", "", lambda e: None)["cancelled"]:
                raise KeyboardInterrupt

        try:
            previous = signal.signal(signal.SIGINT, cancel)
        except ValueError:  # not the main thread: leave Ctrl-C as it is
            return self.commands.run(name, args, self.on_event)
        try:
            return self.commands.run(name, args, self.on_event)
        finally:
            signal.signal(signal.SIGINT, previous)

    def line_end(self) -> None:
        """A newline after streamed text that didn't end with one."""
        if self.mid_line:
            self.write("\n")
            self.mid_line = False

    def on_event(self, event: dict[str, Any]) -> None:
        if event["event"] == "text":
            part = event.get("part")
            if part != self.part and (part == "reasoning" or self.part == "reasoning"):
                self.line_end()  # a reply's reasoning, and the answer after it, get a heading
                self.write(f"— {part} —\n")
            self.part = part
            self.write(event["text"])
            if event["text"]:
                self.mid_line = not event["text"].endswith("\n")
        elif event["event"] == "steer":  # the draft's reply ends mid-line, as a reply does
            self.line_end()
        elif event["event"] == "sweep_value":
            self.line_end()
            self.part, self.sweep_n = None, event["n"]
            if "starts" in event:
                starts = event["starts"]
                self.write(
                    "On llama.cpp the model starts again for each new strength and once to "
                    "come back: "
                    f"{starts} starts.\n"
                )
            gap = "\n" if event["k"] > 1 else ""
            value = setting_text(event["value"])
            self.write(f"{gap}— {event['name']} {value} ({event['k']} of {event['n']}) —\n")
        elif event["event"] == "reply_start" and event["n"] > 1:
            self.line_end()
            self.part = None
            gap = "\n" if event["k"] > 1 else ""
            self.write(f"{gap}— reply {event['k']} of {event['n']}, seed {event['seed']} —\n")
        elif event["event"] == "building" and event["done"] == 0:  # said once
            self.write(preparing_line(event["name"], event["total"]) + "\n")
        elif event["event"] == "notice":  # a line to print as it is
            self.write(event["text"] + "\n")
        elif event["event"] == "reading":
            self.write(f"Reading {shown(event['name'])}…\n")
        elif event["event"] == "making":  # /vector make's steps, as `clarity vector make`'s
            self.write(f"{event['done']} of {event['total']}\n")
        elif event["event"] == "writing":
            self.write(writing_words(event["folder"], event["replacing"]) + "\n")
        elif (
            event["event"] == "record"
            and event["record"]["type"] == "call"
            and "error" not in event["record"]
            and self.sweep_n
        ):  # a sweep's reply: its status line under its value's heading, not at the end
            self.line_end()
            record = event["record"]
            self.show_call({"call": record, "warnings": record["warnings"]})
        elif event["event"] == "record" and event["record"]["type"] == "torn_line":
            self.write(f"\n! {torn_message(event['record'], "this conversation's log")}\n")

    def edit(self, arg: str) -> bool:
        """/edit with no text prefills your last message to edit, then runs the command;
        `--drop N` before it is kept."""
        conversation = self.session.conversation
        try:
            numbers, arg = split_drops(arg)
        except ConfigError as e:
            self.write(f"! {e}\n")
            return True
        drops = "".join(f"--drop {n} " for n in numbers)
        if not arg and conversation is not None:
            try:
                reply = conversation.current_reply("edit the message of")
            except ConfigError as e:
                self.write(f"! {e}\n")
                return True
            assert reply.parent_id is not None
            try:
                arg = self.read(conversation.turns[reply.parent_id].text)
            except (KeyboardInterrupt, EOFError):
                arg = ""
        if conversation is not None and not arg:  # the prefill cleared
            self.write("Edit cancelled.\n")
            return True
        end = "-- " if arg.startswith("--") else ""  # your text, never another drop
        return self.command("edit", drops + end + arg)

    def continue_(self, arg: str) -> bool:
        """/continue with no text prefills the current reply's answer to edit, then runs
        the command."""
        conversation = self.session.conversation
        if not arg and conversation is not None:
            try:
                reply = conversation.current_reply("continue")
            except ConfigError as e:
                self.write(f"! {e}\n")
                return True
            try:
                arg = self.read(reply.text)
            except (KeyboardInterrupt, EOFError):
                arg = ""
            if not arg:  # the prefill cleared
                self.write("Continue cancelled.\n")
                return True
        return self.command("continue", arg)


def prompt_reader() -> Callable[[str], str]:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("enter")
    def _send(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    @bindings.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    prompt_session: PromptSession[str] = PromptSession(multiline=True, key_bindings=bindings)
    return lambda default: prompt_session.prompt("> ", default=default)


def write_stdout(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def cmd_chat(
    root: Path, profile: str, on_server: OnServer, resume: str | None, attach: dict[str, Any]
) -> int:
    session = Session(root, on_server=on_server)
    atexit.register(session.close)  # also covers exits the finally below doesn't see
    try:
        ChatLoop(session, profile, prompt_reader(), write_stdout, resume, attach).run()
    finally:
        session.close()
    return 0


def cmd_chat_json(
    root: Path,
    profile: str | None,
    resume: str | None,
    on_server: OnServer,
    attach: dict[str, Any],
) -> int:
    from clarity_chat.json_chat import JsonChat

    session = Session(root, on_server=on_server)
    atexit.register(session.close)
    first = [{"command": "profile", "args": profile}] if profile else []
    first += [{"command": "resume", "args": resume}] if resume else []
    # The raw stream, not the buffered one: the reader thread is still blocked reading when
    # a script keeps the input open, and holding the buffered stream's lock there makes
    # Python's shutdown abort ("Fatal Python error", status -6).
    stdin = getattr(sys.stdin.buffer, "raw", sys.stdin.buffer)
    chat = JsonChat(session, stdin, sys.stdout)
    chat.commands.preread = dict(attach)  # each is used once
    try:
        chat.run(first, [{"command": "attach", "args": path} for path in attach])
    finally:
        session.close()
    return 1 if chat.failed else 0


def cmd_run(
    root: Path,
    openings: Path,
    profiles: list[str],
    seeds: int,
    on_server: OnServer,
    scales: list[float] | None = None,
) -> int:
    from clarity_chat.batch import RunError, run_batch
    from clarity_chat.logs import new_id

    run_id = new_id("run")
    run_dir = root / "runs" / run_id
    # The server's output log stays with the run.
    session = Session(root, logs_dir=run_dir, on_server=on_server)
    atexit.register(session.close)
    try:
        blind = run_batch(session, run_id, run_dir, openings, profiles, seeds, write_stdout, scales)
    except RunError as e:
        print(visible_controls(f"\nclarity: run stopped. {e}"), file=sys.stderr)  # a server's text
        print(f"No blind.md was written. The calls so far are in {run_dir}.", file=sys.stderr)
        return 1
    finally:
        session.close()
    print(f"Done. Share {blind}.\nKeep {run_dir / 'key.json'} closed until rating is done.")
    return 0


def format_export(result: dict[str, Any]) -> str:
    """Where a conversation's export went, and what it holds. The recompute check reads only
    a plain export, so an Inspect log's line ends with whose calls they are instead."""
    replaced = " (replaced the earlier export)" if result["replaced"] else ""
    left_out = result["failed_calls_left_out"]
    failed = f"; {left_out} failed call(s) left out" if left_out else ""
    if torn := result["calls_without_a_turn_left_out"]:
        failed += f"; {torn} call(s) left out: the log has no record of their reply"
    from clarity_chat.export import gaps, holds  # as export_log is: when it's used

    attached = f" {said}" if (said := holds(result)) else ""
    line = f"Wrote {result['path']}{replaced}: {result['calls']} call(s){failed}."
    # What the export sheet says too: whose facts the file holds, and the vectors to send.
    vectors = [
        v["file"] if v["file"].isprintable() else repr(v["file"])[1:-1] for v in result["steered"]
    ]
    after = [MACHINE_FACTS, *([f"{SEND_VECTOR} {', '.join(vectors)}."] if vectors else [])]
    if result["format"] == "inspect":
        return "\n".join([f"{line}{attached}", NOT_INSPECTS, *gaps(result), *after])
    return "\n".join(
        [
            f"{line} Before recomputing it in a notebook, run clarity_chat.recompute.check "
            f"(docs/guides.md).{attached}",
            *([APPLY_VECTOR] if result["steered_on_transformers"] else []),
            *gaps(result),
            *after,
        ]
    )


NOT_INSPECTS = (
    "Inspect didn't make these calls: running them again in Inspect won't send the same "
    "prompts. Each sample's metadata holds what the model got."
)
# The export's other sentences, said by the terminal and the page's sheet.
MACHINE_FACTS = (
    "It also records facts about this computer, such as its model and OS, and the model "
    "file's path, which can include your user name."
)
SEND_VECTOR = "The file names the steering vector but doesn't contain it, so send the vector too:"
APPLY_VECTOR = "Some replies were steered: apply the same vector before recomputing them."


def format_inspect(result: dict[str, Any]) -> str:
    """Where a run's Inspect logs went, and what they hold."""

    def counted(n: int, thing: str) -> str:
        return f"{n} {thing}{'s' * (n != 1)}"

    files = [Path(f["path"]) for f in result["files"]]
    replaced = {True: "; replaced the earlier export", False: ""}
    each = ", ".join(
        f"{path.name} ({counted(f['calls'], 'call')}{replaced[f['replaced']]})"
        for path, f in zip(files, result["files"], strict=True)
    )
    folder = files[0].parent.resolve()
    from clarity_chat.export import gaps, holds

    return "\n".join(
        [
            f"Wrote {counted(len(files), 'Inspect log')} to {folder}{os.sep}: {each}.",
            NOT_INSPECTS,
            *([said] if (said := holds(result)) else []),
            *gaps(result),
        ]
    )


def export_target(root: Path, given: str) -> tuple[str, Path]:
    """What `clarity export` was given: ("run", its folder) or ("chat", its log). A run is
    named by its folder, which holds calls.jsonl, or by that file, so an ID is always a
    conversation's: a file is used as it is, else logs/ID.jsonl if there is one (so a
    folder named like a conversation doesn't hide its log)."""
    path = Path(given)
    if path.is_dir() and (path / "calls.jsonl").is_file():
        return ("run", path)
    if path.is_file() and path.name == "calls.jsonl":
        return ("run", path.parent)
    log = root / "logs" / f"{given}.jsonl"
    return ("chat", log if not path.is_file() and log.is_file() else path)


def cmd_export(root: Path, given: str, form: str, out: Path | None) -> int:
    if form == "inspect" and out is not None:
        raise ConfigError(
            "--format inspect takes no --out: a run's logs go in runs/RUN_ID/inspect/, and a "
            "chat's in logs/exports/."
        )
    kind, path = export_target(root, given)
    if kind == "run" and form == "jsonl":
        raise ConfigError(
            f"{given} is a batch run, and the plain export takes one conversation. Export a "
            "run for Inspect with --format inspect."
        )
    session = Session(root)
    if kind == "run":
        from clarity_chat.export_inspect import export_run  # imports inspect_ai: only here

        print(format_inspect(export_run(session, path)))
    elif form == "inspect":
        from clarity_chat.export_inspect import export_chat

        print(format_export(export_chat(session, path)))
    else:
        from clarity_chat.export import export_log

        print(format_export(export_log(session, path, out)))
    return 0


def say_if_torn(log_path: Path) -> Callable[[dict[str, Any]], None]:
    """An on_record callback: says so when an append ends a cut-off line of `log_path`."""

    def check(record: dict[str, Any]) -> None:
        if record["type"] == "torn_line":
            print(f"clarity: {torn_message(record, str(log_path))}", file=sys.stderr)

    return check


def cmd_replay(
    root: Path, log_path: Path, call_id: str, logged_flags: bool, on_server: OnServer
) -> int:
    """Exit status 0 if the output is identical, 1 if it differs (or on an error)."""
    from clarity_chat.replay import find_call

    # The server's output log goes alongside.
    session = Session(root, logs_dir=log_path.parent, on_server=on_server)
    atexit.register(session.close)
    flags_from = ""
    session.on_record = say_if_torn(log_path)
    notices: list[str] = []  # why replay left a kept earlier file
    session.on_notice = notices.append
    try:
        found = find_call(log_path, call_id)
        if logged_flags:
            server = found[1]
            if server is not None and server.get("backend", "llama.cpp") != "llama.cpp":
                raise ConfigError("--logged-flags applies only to calls made with llama-server.")
            if server is None:
                raise ConfigError(f"{log_path} has no server record for {call_id}'s server.")
            session.use_server_flags(server["flags"])
            flags_from = f"logged ({server['server_id']})"
        record = session.replay(log_path, call_id, flags_from=flags_from, found=found)
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        # A log Clarity didn't write, or a bug. ValueError: a field that won't unpack.
        raise ConfigError(unreadable(e, f"the records of {log_path}")) from e
    finally:
        session.close()
    print(visible_controls(format_replay(record, found[0]["settings"])))
    if earlier := record.get("earlier_gguf"):
        print(
            visible_controls(
                f"Replayed on {record['model_used']}'s earlier file, {earlier['path']}, the one "
                "this call was made with."
            )
        )
    for notice in notices:
        print(visible_controls(notice))
    if record["model_used"] != found[0]["model"]["name"]:  # the call's name is the log's
        print(
            visible_controls(
                f"Replayed on {record['model_used']}, the "
                f"{model_files(root, record['model_used'])[0]} entry with this call's file "
                f"(the call used {found[0]['model']['name']})."
            )
        )
    return 0 if record["identical"] else 1


def annotated(records: list[dict[str, Any]]) -> str:
    """What a mark, unmark or note did: "Marked call-… landed", "Replaced the note on call-…"."""
    first = records[0]
    if first["type"] == "note":
        done = "Replaced the note on" if first.get("replaces") else "Noted"
        return f"{done} {first['call_id']}"
    labels = ", ".join(dict.fromkeys(as_listed(r["label"]) for r in records))
    return f"{'Marked' if first['type'] == 'mark' else 'Unmarked'} {first['call_id']} {labels}"


def cmd_annotate(log_path: Path, kind: str, call_id: str, text: str) -> int:
    """A review-time mark, unmark or note: appends to the log, starts nothing."""
    from clarity_chat.session import annotate_log

    warnings: list[str] = []
    records = annotate_log(log_path, kind, call_id, text, say_if_torn(log_path), warnings.append)
    print(visible_controls(f"{annotated(records)} ({records[0]['turn_id']}) in {log_path}."))
    for warning in warnings:  # after the mark is made: a warning, not a refusal
        print(visible_controls(f"! {warning}"))
    return 0


def cmd_fetch(root: Path, name: str) -> int:
    from clarity_chat.models import fetch

    models = load_models(root)
    if name not in models:
        raise ConfigError(
            f"{name!r} isn't in models.toml or local/models.toml. Known: {joined(sorted(models))}."
        )
    entry = fetch(root, models[name], load_server_config(root))
    if "gguf" not in entry:  # the safetensors route
        print(
            f"Fetched {name}: the official weights, {len(entry['source_files'])} files in "
            f"{entry['source_dir']}. No GGUF: it runs on the Transformers backend only."
        )
        return 0
    print(f"Fetched {name}: {entry['gguf']['path']} (sha256 {entry['gguf']['sha256'][:16]}…)")
    return 0


def cmd_verify(root: Path, names: list[str]) -> int:
    from clarity_chat.models import read_lock, verify, verify_earlier

    names = names or sorted(read_lock(root)["models"])
    ok_all = True
    for name in names:
        try:
            ok, message = verify(root, name)
        except ConfigError as e:  # a hand-edited entry fails alone; the next is still checked
            ok, message = False, f"{name}: {e}"
        for each_ok, each in [(ok, message), *verify_earlier(root, name)]:
            ok_all &= each_ok
            print(("ok    " if each_ok else "FAIL  ") + each)
    return 0 if ok_all else 1


def cmd_document(root: Path, args: argparse.Namespace) -> int:
    """`clarity document add|list|try`: the library, with no model."""
    if args.action == "add":
        try:
            result = document_add(
                root,
                args.file,
                args.name,
                on_read=lambda: print(f"Reading {shown(Path(args.file).name)}…", flush=True),
                on_write=lambda folder, replacing: print(
                    writing_words(folder, replacing), flush=True
                ),
            )
        except ConfigError as e:  # the page shows the rule by its box; here, with --name
            if str(e).endswith(" Give it one."):
                said = str(e).removesuffix(" Give it one.")
                raise ConfigError(f"{said} Give it one with `--name NAME`. {NAME_RULE}") from None
            raise
        print(format_added(result))
        return 0
    if args.action == "list":
        listed = document_list(root)
        if args.json:
            print(json.dumps(listed))
        else:  # the folder once, for finding it
            print(f"Your documents, in {listed['folder']}:")
            print(format_documents(listed["documents"], "cli"))
        return 0
    if args.action == "try":
        if len(args.words) < 2:
            raise ConfigError("Name at least one document, then the message.")
        *names, text = args.words
        tried = document_try(root, names, args.profile, text)
        print(json.dumps(tried) if args.json else format_tried(tried))
        return 0
    raise AssertionError(f"unknown document action {args.action}")  # argparse refuses it


def writing_words(folder: str, replacing: bool) -> str:
    """Said before a document is written (before and after)."""
    if replacing:
        name = folder.rsplit("/", 1)[1]
        return (
            f"Replacing {name} in {folder}/: a copy of the file, its text and its parts, in "
            "place of the ones there."
        )
    return f"Writing {folder}/: a copy of the file, its text and its parts."


def format_documents(listed: list[dict[str, Any]], front: str) -> str:
    """The library's rows; an unreadable one's reason ends with `front`'s way out (`chat`
    or `cli`) when adding the file again is it."""
    if not listed:
        add = "`/documents add PATH`" if front == "chat" else "`clarity document add FILE`"
        return f"No documents yet. {add} adds one."
    lines = []
    for d in listed:
        if d["state"] == "unreadable":
            way = f" {way_out(d['name'], front)}" if d.get("add_again") else ""
            lines.append(f"{d['name']}: {d['why']}{way}")
            continue
        lines.append(
            f"{d['name']}  {d['kind']}  {d['bytes']:,} bytes  {counted(d['parts'], 'part')}, "
            f"{d['titled']:,} titled  {d['state']}"
        )
    return "\n".join(lines)


def format_tried(result: dict[str, Any]) -> str:
    """/try's and `document try`'s answer: what was found, then the refusal a message that
    found it would meet, if any."""
    refused = f"\n! {result['refused']}" if result["refused"] else ""
    return format_found(result["found"], result.get("closest")) + refused


def format_found(found: dict[str, Any], closest: float | None = None) -> str:
    """A search's result in lines, without the parts' text: the words, what was added and
    why, and what was left out."""
    if found.get("method") == "meaning":
        lines = [f"Searched by meaning (minimum {found['min_similarity']:g})."]
    elif not found["words"]:  # no words at all (an emoji, say): no empty parenthesis
        listed = f" ({', '.join(found['ignored'])})" if found["ignored"] else ""
        return (
            "Nothing to search for: your message holds only common words and single letters or "
            f"digits{listed}."
        )
    else:
        ignored = f" (ignored: {', '.join(found['ignored'])})" if found["ignored"] else ""
        lines = [f"Searched for: {', '.join(found['words'])}{ignored}."]
    if not found["matched"]:
        lines.append(
            "Nothing matched."
            if closest is None
            # Rounded down, so the closest never reads as the minimum (0.4987 is "0.49").
            else f"Nothing matched; the closest was "
            f"{shown_score(closest, found['min_similarity'])}, and the minimum is "
            f"{found['min_similarity']:g}."
        )
        return "\n".join(lines)
    lines.append(
        f"{found['matched']:,} matched; {counted(len(found['parts']), 'part')} added, "
        f"{found['tokens']:,} tokens of the budget of {found['budget']:,}."
    )
    for p in found["parts"]:
        title = f' "{shown(p["title"])}"' if p["title"] else ""  # a heading can hold ESC
        # As the page says it: "title matches" read as the whole title matching.
        if found.get("method") == "meaning":
            reasons = [f"similar in meaning: {shown_score(p['score'], found['min_similarity'])}"]
        else:
            reasons = [f"in its title: {', '.join(p['title_words'])}"] if p["title_words"] else []
            reasons += [f"in its text: {', '.join(p['words'])}"] if p["words"] else []
        lines.append(
            f"  {p['rank']}. {p['id']}{title}: {'; '.join(reasons)} ({p['tokens']:,} tokens)"
        )
    unconsidered = [o["id"] for o in found["left_out"] if o["why"] == "not considered"]
    more = found["matched"] - min(found["matched"], found["considered"])  # all, not the 50
    for o in found["left_out"]:  # by rank; those not considered in one line
        if o["why"] != "not considered":
            lines.append(f"  {o['rank']}. {o['id']}: left out ({o['why']})")
    unlisted = f", and {more - len(unconsidered):,} more" if more > len(unconsidered) else ""
    if more == 1:
        lines.append(f"  1 more matched and wasn't considered: {unconsidered[0]}.")
    elif unconsidered:
        lines.append(
            f"  {more:,} more matched and weren't considered: {unconsidered[0]} to "
            f"{unconsidered[-1]}{unlisted}."
        )
    return "\n".join(lines)


def format_searching(result: dict[str, Any]) -> str:
    """/search's answer: each document this chat searches, with its state and its way out."""
    if not result["searching"]:
        return "This chat searches no documents. /search NAME searches one from /documents."
    origin = "the profile's list" if result["origin"] == "profile" else "set in this chat"
    shown_ = []
    for d in result["searching"]:
        if d["state"] == "ready":
            shown_.append(d["name"])
        elif d["state"] == "unreadable":
            shown_.append(f"{d['name']} (unreadable: `/documents` says why)")
        else:
            shown_.append(f"{d['name']} (missing: /search without it)")
    said = f"Searching by {result.get('method', 'words')} ({origin}): {', '.join(shown_)}."
    warned = [f"! {problem_words(w, True, 'chat', False)}" for w in result.get("warnings", [])]
    return "\n".join([said, *warned])  # bge-m3 not fetched, said before a Send


def main(argv: list[str] | None = None) -> int:
    # Windows writes pipes and files in its ANSI code page, which can't hold every title or
    # reply; consoles are UTF-8 already. PowerShell 5.1 may still show the bytes wrongly.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    parser, chat = build_parser()
    args = parse_args(parser, argv)
    if args.command == "chat" and not (args.json or args.profile or args.resume):
        chat.error("one of --profile or --resume is required (or --json, to start by command)")
    if args.command == "chat" and args.attach and not (args.profile or args.resume):
        chat.error("--attach needs --profile or --resume")
    return run_command(args)


def outside_chat(refused: SearchRefused) -> SearchRefused:
    """A refusal said at the shell (a `clarity chat` that didn't start): the command line's
    ways out, as a run says them, since no chat is open for a chat command."""
    if refused.where != "chat":
        return refused
    return SearchRefused(refused.problems, refused.at_send, "run")


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """The command line, parsed. `document try NAME … --profile P TEXT` takes the words on
    both sides of --profile, which argparse alone won't."""
    args, extra = parser.parse_known_args(argv)
    trying = getattr(args, "command", None) == "document" and args.action == "try"
    if extra and (not trying or any(word.startswith("-") for word in extra)):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if trying:
        args.words += extra
    return args


def build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Clarity's command line, and its `chat` subcommand's parser. scripts/qa_session.py
    parses with it too, so it checks the arguments exactly as Clarity will read them."""
    parser = argparse.ArgumentParser(
        prog="clarity",
        description="Clarity: what you see is exactly what the model got.",
    )
    parser.add_argument("--root", type=Path, help="project folder (default: found from here)")
    commands = parser.add_subparsers(dest="command", required=True)
    chat = commands.add_parser("chat", help="chat with a profile")
    start = chat.add_mutually_exclusive_group()
    start.add_argument("--profile", help="a profile name from profiles/ or local/profiles/")
    start.add_argument(
        "--resume", help="a conversation to continue: its ID (from `clarity chats`) or log file"
    )
    chat.add_argument(
        "--attach",
        action="append",
        metavar="FILE",
        help="attach a file to your first message, once the model is ready (repeatable)",
    )
    chat.add_argument(
        "--json",
        action="store_true",
        help="read commands as JSON lines on stdin, write events as JSON lines (for scripts)",
    )
    commands.add_parser(
        "ui", help="the web interface: a page on this computer, opened in your browser"
    )
    run = commands.add_parser(
        "run", help="collect replies for a blind test (writes runs/<run-id>/blind.md)"
    )
    run.add_argument("--openings", type=Path, required=True, help="openings separated by ---")
    run.add_argument("--profiles", nargs="+", required=True, help="profile names or paths")
    run.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="replies per opening and profile; their seeds are 42, 43, … (default 1)",
    )
    run.add_argument(
        "--scales",
        nargs="+",
        type=float,
        help="run each steered profile at each of these strengths (steering_scale)",
    )
    replay = commands.add_parser(
        "replay", help="re-send a logged call and compare (exit 1 if the output differs)"
    )
    replay.add_argument("log", type=Path, help="a log file (logs/… or runs/<id>/calls.jsonl)")
    replay.add_argument("call_id")
    replay.add_argument(
        "--logged-flags",
        action="store_true",
        help="start llama-server with the call's logged flags instead of server.toml's",
    )
    for kind, what in (
        ("mark", "label a logged call's reply while reviewing (appends to the log)"),
        ("note", "add a note to a logged call's reply, replacing its note (appends to the log)"),
    ):
        annotate = commands.add_parser(kind, help=what)
        annotate.add_argument("log", type=Path, help="a log file (logs/… or runs/<id>/calls.jsonl)")
        annotate.add_argument("call_id")
        if kind == "mark":
            annotate.add_argument("label", nargs="?", default="", help="default: interesting")
            annotate.add_argument(
                "--remove", action="store_true", help="remove the mark (name it if several)"
            )
        else:
            annotate.add_argument("text", help="one argument: quote it if it has spaces")
    commands.add_parser("chats", help="list your conversations in logs/, newest first")
    export = commands.add_parser(
        "export",
        help="write a conversation for a notebook (logs/exports/ID.jsonl), or a conversation "
        "or a run for Inspect (logs/exports/ID.eval, runs/RUN_ID/inspect/)",
    )
    export.add_argument(
        "conversation",
        help="a conversation's ID (from `clarity chats`) or log file, or a run's folder or "
        "calls.jsonl",
    )
    export.add_argument("--out", type=Path, help="where to write it instead (jsonl only)")
    export.add_argument(
        "--format",
        choices=("jsonl", "inspect"),
        default="jsonl",
        help="jsonl (the default) for a notebook; inspect for Inspect's log viewer",
    )
    fetch = commands.add_parser(
        "fetch", help="download (and convert) a model from models.toml or local/models.toml"
    )
    fetch.add_argument("name")
    setup = commands.add_parser(
        "setup", help="set up this Mac: llama.cpp, the first model, torch, a launcher"
    )
    setup.add_argument(
        "--steering",
        action="store_true",
        help="also fetch the weights that one click makes Gemma's steering vector on",
    )
    verify = commands.add_parser(
        "verify", help="re-hash fetched models against models.lock and local/models.lock"
    )
    verify.add_argument("names", nargs="*")
    document = commands.add_parser(
        "document", help="the documents Clarity searches (local/documents/)"
    ).add_subparsers(dest="action", required=True)
    add = document.add_parser("add", help="add a file: its copy, text and parts")
    add.add_argument("file")
    add.add_argument(
        "--name", help="the document's name (default: from the file's name); a document of "
        "that name is replaced"
    )  # fmt: skip
    listed = document.add_parser("list", help="the documents, with their state")
    listed.add_argument("--json", action="store_true", help="as JSON, for scripts")
    tried = document.add_parser(
        "try", help="what a message would find in these documents, with no model"
    )
    tried.add_argument(
        "words", nargs="+", metavar="NAME … TEXT",
        help="the documents, then the message: quote it if it has spaces",
    )  # fmt: skip
    tried.add_argument("--profile", required=True, help="whose tokenizer counts the budget")
    tried.add_argument("--json", action="store_true", help="the whole found object, for scripts")
    vector = commands.add_parser("vector", help="steering vectors").add_subparsers(
        dest="action", required=True
    )
    made = vector.add_parser(
        "make",
        help="make a steering vector from a file of contrasting prompt pairs (Transformers "
        "profiles)",
    )
    made.add_argument(
        "pairs",
        type=Path,
        metavar="PAIRS",
        help="the pairs file; docs/pairs-prompt.md is a prompt that writes one",
    )
    made.add_argument(
        "--profile",
        required=True,
        help="a Transformers chat profile: its model, chat template and device are used",
    )
    return parser, chat


def run_command(args: argparse.Namespace) -> int:
    try:
        if args.command == "mark":  # a log file is all these need: no project root
            kind = "unmark" if args.remove else "mark"
            return cmd_annotate(args.log, kind, args.call_id, args.label)
        if args.command == "note":
            return cmd_annotate(args.log, "note", args.call_id, args.text)
        root = args.root.resolve() if args.root else find_root()
        set_hint_folder(root)  # cleared in the finally below: per run
        # Read before any model starts: a file that can't be attached stops here.
        attach = {}
        if args.command == "chat" and args.attach:

            def reading(name: str) -> None:  # --json's stdout carries events, so an event
                said = json.dumps({"event": "reading", "name": name})
                print(said if args.json else f"Reading {name}…", flush=True)

            attach = read_files(args.attach, reading)
        if args.command in ("chat", "ui", "run", "replay", "vector"):
            from clarity_chat import instance

            command = "vector make" if args.command == "vector" else args.command
            with instance.hold(root, command) as held:  # these start a model: one at a time
                if held.orphan:
                    print(f"clarity: {held.orphan}", file=sys.stderr)
                if args.command == "ui":
                    from clarity_chat import web

                    on_server = held.record_server
                    return web.serve(
                        root, session_factory=lambda: Session(root, on_server=on_server)
                    )
                if args.command == "chat" and args.json:
                    return cmd_chat_json(
                        root, args.profile, args.resume, held.record_server, attach
                    )
                if args.command == "chat":
                    return cmd_chat(root, args.profile, held.record_server, args.resume, attach)
                if args.command == "vector":  # make, the only action
                    from clarity_chat.maker import make

                    session = Session(root, on_server=held.record_server)
                    try:
                        return make(session, args.pairs, args.profile)
                    finally:
                        session.close()
                if args.command == "run":
                    return cmd_run(
                        root,
                        args.openings,
                        args.profiles,
                        args.seeds,
                        held.record_server,
                        args.scales,
                    )
                return cmd_replay(
                    root, args.log, args.call_id, args.logged_flags, held.record_server
                )
        if args.command == "chats":
            from clarity_chat.logs import list_chats

            print(visible_controls(format_chats(list_chats(root / "logs"))))
            return 0
        if args.command == "export":  # reads a log and tokenizers; starts no model
            return cmd_export(root, args.conversation, args.format, args.out)
        if args.command == "fetch":
            return cmd_fetch(root, args.name)
        if args.command == "verify":
            return cmd_verify(root, args.names)
        if args.command == "setup":  # one at a time, and never under a running Clarity
            from clarity_chat import instance
            from clarity_chat.setup import cmd_setup

            with instance.hold(root, "setup") as held:
                if held.orphan:
                    print(f"clarity: {held.orphan}", file=sys.stderr)
                return cmd_setup(root, args.steering)
        if args.command == "document":
            return cmd_document(root, args)
    except (ConfigError, BackendError) as e:
        said = outside_chat(e).terminal if isinstance(e, SearchRefused) else e
        print(visible_controls(f"clarity: {said}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nclarity: interrupted", file=sys.stderr)
        return 130
    finally:
        set_hint_folder(None)
    raise AssertionError(f"unknown command {args.command}")  # argparse refuses it first


if __name__ == "__main__":
    sys.exit(main())
