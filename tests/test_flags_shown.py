"""Every flag Clarity puts on a record is said in words, the same on the page and the
terminal.

The page's facts line (and a replay's result) and the terminal's lines after a reply both
read a flag's words from FLAG_WARNINGS, FLAG_DETAILS, or a fact that reads the flag by name.
So a new flag in `src/` must be in one of the tables or in HANDLED below, with the words
both surfaces say for it. The terminal names a flag it has no words for ("! flags: NAME"):
one from a later version, say.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from tests.test_meaning import raised

SRC = Path(__file__).resolve().parents[1] / "src"
SETTINGS = {"max_tokens": {"value": 16, "origin": "profile"}}
REASONED = [{"kind": "reasoning", "tokens": [0, 3], "text": "Hm."}]

HANDLED = {  # a flag (or a prefix ending in ":"), as on a record: the words for it
    "length": ({}, "stopped at the token limit (max_tokens 16)"),
    "context_full": ({}, "stopped: the context is full"),
    "cancelled": ({"cancelled_during": "reply"}, "stopped by you during the reply"),
    "empty_reply": ({}, "empty reply (nothing, or only blank space)"),
    "not_applied": (
        {"not_applied": [{"name": "presence_penalty", "affects_output": True}]},
        "! 1 setting not applied",
    ),
    "check_failed:": ({}, "! 1 check failed: prompt_echo"),
}
MORE = {  # the same flags in their other forms
    "cancelled before the reply started": (
        "cancelled",
        {"cancelled_during": "prompt"},
        "stopped by you before the reply started",
    ),
    "a cancel in a log from before cancelled_during": ("cancelled", {}, "stopped by you"),
    "a reply stopped during its reasoning": (
        "cancelled",
        {"cancelled_during": "reply", "flags": ["cancelled", "empty_reply"]},
        "stopped by you during the reply",
    ),
    "a replay that splits the reply differently": (
        "split_differs",
        {},
        "! The output IDs match, but the replay splits them into reasoning and answer "
        "differently from the call. Its prompt_text or message_spans may have been edited.",
    ),
    "an empty reply with reasoning, at its end": (
        "empty_reply",
        {"output_spans": REASONED},
        "! The reply ended without an answer.",
    ),
    "an empty reply with reasoning, at the limit": (
        "empty_reply",
        {"output_spans": REASONED, "flags": ["length", "empty_reply"]},
        "! The reply stopped at the token limit before its answer began.",
    ),
}


def worded() -> dict[str, tuple[dict[str, Any], str]]:
    """Each flag's case: a call record that has it, and the words it should get."""
    from clarity_chat.cli import FLAG_DETAILS, FLAG_WARNINGS

    cases: dict[str, tuple[dict[str, Any], str]] = {
        flag: ({"flags": [flag]}, text) for flag, text in FLAG_WARNINGS.items()
    }
    cases |= {flag: ({"flags": [flag]}, text) for flag, text in FLAG_DETAILS.items()}
    for flag, (fields, text) in HANDLED.items():
        name = flag + "prompt_echo" if flag.endswith(":") else flag
        cases[flag] = ({"flags": [name], **fields}, text)
    for case, (flag, fields, text) in MORE.items():
        cases[case] = ({"flags": [flag], **fields}, text)
    return cases


@pytest.mark.parametrize("case", sorted(worded()))
def test_the_page_and_the_terminal_say_each_flag_in_the_same_words(case):
    """In a replay's result on the page, and on the terminal after a reply or in a
    replay's result: the facts line's words, never "! flags: NAME"."""
    from clarity_chat import web
    from clarity_chat.cli import flag_lines

    call, text = worded()[case]
    page = web.replay_facts(call, {"settings": SETTINGS})
    shown = page["plain"].split(" · ") + page["warn"]
    assert text in shown, f"the page said {shown}"
    lines = flag_lines({**call, "settings": SETTINGS})
    said = text if text.startswith("! ") else f"! {text}"
    assert said in lines, f"the terminal said {lines}"
    assert not [line for line in lines if line.startswith("! flags:")], lines


def test_a_reply_with_reasoning_is_never_called_an_empty_reply():
    """The live facts line leaves it to the box under the reply; a replay's result on
    either surface says the box's sentence instead."""
    from clarity_chat import web
    from clarity_chat.cli import flag_lines

    call = {"flags": ["empty_reply"], "output_spans": REASONED}
    empty = "empty reply (nothing, or only blank space)"
    assert empty not in web.replay_facts(call, {"settings": SETTINGS})["plain"]
    assert f"! {empty}" not in flag_lines(call)


def test_a_live_reply_with_reasoning_says_why_it_has_no_answer_once():
    """The call's warning says it in full on the terminal; its flag adds nothing."""
    from clarity_chat.cli import flag_lines
    from clarity_chat.session import NO_ANSWER

    for sentence in NO_ANSWER:
        call = {"flags": ["empty_reply"], "output_spans": REASONED, "warnings": [sentence]}
        assert flag_lines(call) == []


def test_a_reply_stopped_during_its_reasoning_isn_t_said_to_have_ended():
    """You stopped it: the page's box is off for a cancel, and the terminal says only that."""
    from clarity_chat import web
    from clarity_chat.cli import flag_lines

    call = {
        "flags": ["cancelled", "empty_reply"],
        "cancelled_during": "reply",
        "output_spans": REASONED,
        "settings": SETTINGS,
    }
    assert flag_lines(call) == ["! stopped by you during the reply"]
    assert web.replay_facts(call, {"settings": SETTINGS})["warn"] == []


@pytest.mark.parametrize("during", ["made up", ["reply"]])
def test_a_cancel_at_a_point_this_version_doesn_t_know_reads_as_an_old_log_s(during):
    """A later version's cancelled_during, or a hand edit (logs are untrusted): the flag is
    still said, and the page draws the chat."""
    from clarity_chat import web
    from clarity_chat.cli import flag_lines

    call = {"flags": ["cancelled"], "cancelled_during": during, "settings": SETTINGS}
    assert raised(lambda: flag_lines(call)) is None
    assert flag_lines(call) == ["! stopped by you"]
    assert raised(lambda: web.facts_line(call, False)) is None
    assert web.facts_line(call, False)["plain"] == ["stopped by you"]


def test_a_flag_with_no_words_is_named():
    from clarity_chat.cli import flag_lines

    assert flag_lines({"flags": ["made_up"]}) == ["! flags: made_up"]


def flag_literals(node: ast.AST) -> list[str]:
    """The flag names an expression adds: a string, an f-string's fixed start, or those
    in a list, a conditional or a comprehension."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return [first.value]
        return ["<f-string>"]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [name for elt in node.elts for name in flag_literals(elt)]
    if isinstance(node, ast.IfExp):
        return flag_literals(node.body) + flag_literals(node.orelse)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return flag_literals(node.elt)
    if isinstance(node, ast.BinOp):
        return flag_literals(node.left) + flag_literals(node.right)
    return []


def is_flags(node: ast.AST) -> bool:
    """`flags`, or `x["flags"]`."""
    if isinstance(node, ast.Name):
        return node.id == "flags"
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "flags"
    )


def flags_added(source: str) -> list[str]:
    """Every flag name a file adds: `flags.append(...)`, `flags.extend(...)`,
    `flags += ...`, `flags = ...` and a `flags=...` keyword, with `flags` a name or a
    `["flags"]` item."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in ("append", "extend"):
                if is_flags(func.value) and node.args:
                    found += flag_literals(node.args[0])
            found += [n for k in node.keywords if k.arg == "flags" for n in flag_literals(k.value)]
        elif isinstance(node, ast.AugAssign) and is_flags(node.target):
            found += flag_literals(node.value)
        elif isinstance(node, ast.Assign) and any(is_flags(t) for t in node.targets):
            found += flag_literals(node.value)
    return found


def unshown(names: list[str]) -> list[str]:
    from clarity_chat.cli import FLAG_DETAILS, FLAG_WARNINGS

    said = set(FLAG_WARNINGS) | set(FLAG_DETAILS) | set(HANDLED)
    prefixes = tuple(name for name in HANDLED if name.endswith(":"))
    return sorted({n for n in names if n not in said and not n.startswith(prefixes)})


def test_every_flag_src_adds_is_shown_on_the_page():
    files = sorted(SRC.rglob("*.py"))
    added = [name for f in files for name in flags_added(f.read_text(encoding="utf-8"))]
    assert {"length", "cancelled", "text_differs_from_ids", "split_differs"} <= set(added)
    assert unshown(added) == []


def test_each_handled_flag_is_still_added_somewhere():
    files = sorted(SRC.rglob("*.py"))
    added = {name for f in files for name in flags_added(f.read_text(encoding="utf-8"))}
    assert [name for name in HANDLED if name not in added] == []


def test_a_planted_flag_in_each_form_is_found():
    planted = (
        'flags.append("one")\n'
        'record["flags"].append("two")\n'
        'flags += [f"three:{name}" for name in checks]\n'
        'flags = ["four"] if cancelled else []\n'
        'flags.extend(("five",))\n'
        'Result(flags=["six"])\n'
        'flags.append("length")\n'
    )
    assert unshown(flags_added(planted)) == ["five", "four", "one", "six", "three:", "two"]


def test_spans_that_fail_with_an_error_flag_the_call(fetched_root, chat_tokenizer, monkeypatch):
    """The call goes on without its spans, as it must, and its reason is on the record; the
    flag lets a search on flags find it, and both surfaces say so after the reply."""
    from clarity_chat import render, web
    from clarity_chat.cli import FLAG_DETAILS, flag_lines
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    session = Session(
        fetched_root,
        backend=FakeBackend([" Hello!"], tokenizer=chat_tokenizer),
        tokenizer_loader=lambda r, v: chat_tokenizer,
    )
    session.new_conversation("chat")

    def made_up_bug(*args, **kwargs):
        raise RuntimeError("made-up span bug")

    monkeypatch.setattr(render, "_chat_parts", made_up_bug)
    record = session.say("Hi").record
    assert record["message_spans"] == {"unavailable": "RuntimeError: made-up span bug"}
    assert record["flags"] == ["message_spans_failed"]
    words = FLAG_DETAILS.get("message_spans_failed")
    assert {"text": words, "details": True} in web.facts_line(record, False)["warn"]
    assert flag_lines(record) == [f"{words}: RuntimeError: made-up span bug"]


def test_spans_unavailable_for_a_known_reason_aren_t_flagged(
    fetched_root, chat_tokenizer, monkeypatch
):
    """A tokenizer whose offsets leave gaps is a known limit, said in Details: not a failure."""
    from clarity_chat import render
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    session = Session(
        fetched_root,
        backend=FakeBackend([" Hello!"], tokenizer=chat_tokenizer),
        tokenizer_loader=lambda r, v: chat_tokenizer,
    )
    session.new_conversation("chat")
    monkeypatch.setattr(render, "_chat_parts", lambda *a, **k: "made-up known reason")
    record = session.say("Hi").record
    assert record["message_spans"] == {"unavailable": "made-up known reason"}
    assert record["flags"] == []


def test_the_terminal_says_when_the_chat_template_trimmed_a_message():
    """A prompt fact in the facts line's words: the record marks each message the chat
    template stripped of its edge whitespace."""
    from clarity_chat.cli import flag_lines

    spans = [{"kind": "message", "role": "user", "trimmed": True}, {"kind": "template"}]
    assert flag_lines({"flags": [], "message_spans": spans}) == [
        "! the chat template removed spaces and line breaks from the ends of 1 message"
    ]


@pytest.mark.parametrize("spans", [["made up", 3], {"unavailable": 3}, "made up", None])
def test_message_spans_a_hand_edit_broke_read_as_nothing_trimmed(spans):
    """Logs are untrusted: the facts line still draws, and says nothing was trimmed."""
    from clarity_chat import web
    from clarity_chat.cli import flag_lines

    call = {"flags": [], "message_spans": spans}
    assert raised(lambda: flag_lines(call)) is None
    assert flag_lines(call) == []
    assert web.facts_line(call, False)["plain"] == []


def test_the_terminal_says_where_a_stop_string_cut_the_reply():
    from clarity_chat.cli import flag_lines

    call = {"flags": [], "stop_type": "word", "stopping_word": "\nUser:"}
    assert flag_lines(call) == ['! cut at "\\nUser:"']
