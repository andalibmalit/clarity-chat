"""A thinking model's reply as it streams: each `text` event says which part its text is,
`reasoning` or `answer`, and no event carries a marker's or a header's text. Joined by part,
the events are the turn's reasoning and answer, and `/state` gives the text so far by part.

The fake backend streams each ID with its text as llama-server does (tests/fakes.py), on
made-up tokenizers that hold each format's markers (tests/conftest.py); the words are made up.
"""

from __future__ import annotations

from typing import Any

import pytest

from clarity_chat import thinking
from clarity_chat.backends.llama_cpp import LlamaCppBackend
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import Commands
from clarity_chat.profiles import load_server_config
from tests.conftest import GEMMA_MARKERS, HARMONY_MARKERS
from tests.fake_llama import fake_llama, startup
from tests.fakes import FakeBackend
from tests.test_thinking_call import GEMMA_REPLY, HARMONY_REPLY, chat, chunked, records
from tests.test_thinking_labels import GEMMA, HARMONY, made_up

# Each reply's shape that the thinking labels cover; the fake adds the end token.
HARMONY_SHAPES = {
    "reasoning then the answer": HARMONY_REPLY,
    "two reasoning messages": (
        "<|channel|>analysis<|message|>First.<|end|><|start|>assistant<|channel|>analysis"
        "<|message|>Second.<|end|><|start|>assistant<|channel|>final<|message|>Done."
    ),
    "reasoning to a recipient": (
        "<|channel|>analysis to=functions.zap<|message|>{}<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Made-up answer."
    ),
    "text before any channel": "Zip.<|channel|>final<|message|>Zap.",
    "cut in a header": "<|channel|>analy",
    "cut in the reasoning": "<|channel|>analysis<|message|>Made-up reas",
    "cut in the answer": (
        "<|channel|>analysis<|message|>Blip.<|end|><|start|>assistant<|channel|>final"
        "<|message|>Made-up ans"
    ),
    "no markers at all": "Made-up answer.",
    "a tool call, ended by <|call|>": (
        "<|channel|>analysis<|message|>Blip.<|end|><|start|>assistant<|channel|>commentary"
        " to=functions.zap <|constrain|>json<|message|>{}"
    ),
}
GEMMA_SHAPES = {
    "a thought block then the answer": GEMMA_REPLY,
    "no block": "Made-up answer.",
    "a block that isn't a thought": "<|channel>notes\nZorp.<channel|>Teal.",
    "two blocks": "<|channel>thought\nOne.<channel|>Two.<|channel>thought\nThree.<channel|>Four.",
    "a block never closed": "<|channel>thought\nMade-up reas",
    "a tool call after the answer": "Teal.<|tool_call>call:zap{}<tool_call|>",
    "a newline in one token with the reasoning": "<|channel>thought\nBlorp café.<channel|>Teal.",
    "ended by <eos>": "<|channel>thought\nOne.<channel|>Two.",
}
# The token a reply ends with, where it isn't the tokenizer's own end token.
ENDS = {
    HARMONY_SHAPES["a tool call, ended by <|call|>"]: "<|call|>",
    GEMMA_SHAPES["ended by <eos>"]: "<eos>",
}
# Text no event may hold: each marker's, the header words around them, and Gemma's label.
NEVER = (*HARMONY_MARKERS, *GEMMA_MARKERS, "analysis", "final", "assistant", "thought", "to=")
NEVER += ("commentary", "json")


def texts(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["event"] == "text"]


def by_part(events: list[dict[str, Any]], part: str) -> str:
    return "".join(e["text"] for e in texts(events) if e.get("part") == part)


def last_turn(session) -> tuple[str, str]:
    """The last reply's answer and reasoning ("" for none), as its turn logged them."""
    turn = records(session, "turn")[-1]
    return turn["text"], turn.get("reasoning") or ""


@pytest.mark.parametrize(
    ("tokenizer", "reply"),
    [("harmony_tokenizer", r) for r in HARMONY_SHAPES.values()]
    + [("gemma_tokenizer", r) for r in GEMMA_SHAPES.values()],
    ids=[*HARMONY_SHAPES, *GEMMA_SHAPES],
)
def test_the_events_by_part_are_the_turn_s_reasoning_and_answer(
    fetched_root, request, tokenizer, reply
):
    backend = FakeBackend([reply], tokenizer=request.getfixturevalue(tokenizer))
    backend.end = ENDS.get(reply)
    session, _ = chat(fetched_root, backend.tokenizer, [reply], backend)
    events: list[dict[str, Any]] = []
    Commands(session).run("say", "Hello", events.append)
    answer, reasoning = last_turn(session)
    assert (by_part(events, "answer"), by_part(events, "reasoning")) == (answer, reasoning)
    said = [e["text"] for e in texts(events)]
    assert {e.get("part") for e in texts(events)} <= {"reasoning", "answer"}
    assert [t for t in said if any(word in t for word in NEVER)] == []
    assert all(t for t in said)  # no empty event


def test_a_model_with_no_format_sends_today_s_text_events(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" Made-up answer."])
    events: list[dict[str, Any]] = []
    Commands(session).run("say", "Hello", events.append)
    assert {tuple(sorted(e)) for e in texts(events)} == {("at", "end", "event", "text")}
    assert "".join(e["text"] for e in texts(events)) == " Made-up answer."


def test_state_mid_reasoning_has_the_reasoning_so_far(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    c = Commands(session)
    seen: list[dict[str, Any]] = []

    def on_event(event):
        if event["event"] == "text" and not seen:
            seen.append({"event": event, "state": c.run("state", "", lambda e: None)})

    c.run("say", "Hello", on_event)
    first, state = seen[0]["event"], seen[0]["state"]
    assert first.get("part") == "reasoning" and first["text"] == "M"
    assert state.get("reply_parts") == {"reasoning": "M", "answer": ""}
    assert state["reply_end"] == first["end"]


@pytest.mark.parametrize("command", ["say Hi", "regen 2"])
def test_a_page_that_reads_state_mid_reply_joins_each_part_exactly(
    fetched_root, gemma_tokenizer, command
):
    """Wherever the page reads /state, it draws the last reply's two parts exactly: each from
    the snapshot's part plus that part's events at or past reply_end, or from the reply's own
    events if it began after the snapshot."""
    reply = "<|channel>thought\nOne two.<channel|>Three four."
    session, backend = chat(fetched_root, gemma_tokenizer, [])
    c = Commands(session)
    if command.startswith("regen"):
        backend.replies = [reply]
        c.run("say", "Hi", lambda e: None)
    joined_some = False
    for moment in range(1, 40):
        backend.replies = [reply, reply]
        events: list[dict[str, Any]] = []
        seen: dict[str, Any] = {}

        def on_event(event, moment=moment, events=events, seen=seen):
            events.append(event)
            if event["event"] == "text" and len(texts(events)) == moment and not seen:
                seen.update(state=c.run("state", "", lambda e: None), index=len(events))

        name, _, args = command.partition(" ")
        c.run(name, args, on_event)
        if not seen:
            continue  # the reply had fewer pieces than this moment
        snapshot, after = seen["state"], events[seen["index"] :]
        starts = [i for i, e in enumerate(after) if e["event"] == "reply_start"]
        if starts:  # the last reply began after the snapshot
            parts = {"reasoning": by_part(after[starts[-1] :], "reasoning")}
            parts["answer"] = by_part(after[starts[-1] :], "answer")
        else:
            end = snapshot["reply_end"]
            tail = [e for e in texts(after) if e["at"] >= end]
            so_far = snapshot.get("reply_parts") or {}
            parts = {p: so_far.get(p, "") + by_part(tail, p) for p in ("reasoning", "answer")}
        assert (parts["answer"], parts["reasoning"]) == last_turn(session), (command, moment)
        joined_some = True
    assert joined_some


def test_a_cancel_mid_reasoning_keeps_what_streamed(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    c = Commands(session)
    events: list[dict[str, Any]] = []

    def on_event(event):
        events.append(event)
        if by_part(events, "reasoning") == "Made":
            c.run("cancel", "", lambda e: None)

    result = c.run("say", "Hello", on_event)
    assert result["call"]["stop_type"] == "cancelled"
    assert last_turn(session) == ("", by_part(events, "reasoning"))
    assert by_part(events, "reasoning").startswith("Made") and by_part(events, "answer") == ""


def test_the_terminal_heads_the_reasoning_and_the_answer(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY, "Plain answer."])
    output: list[str] = []
    loop = ChatLoop(session, "chat", read=lambda default: "", write=output.append)
    loop.handle("Hello")
    shown = "".join(output)
    assert "— reasoning —\nMade-up reasoning.\n— answer —\nMade-up answer.\n" in shown
    output.clear()
    loop.handle("And?")  # a reply with no reasoning reads as on any other model
    assert "Plain answer.\n" in "".join(output) and "—" not in "".join(output)


def test_history_heads_each_reply_s_reasoning_and_answer_as_it_streamed(
    fetched_root, gemma_tokenizer
):
    """Afterwards as live: a reply's reasoning under its heading, then its answer; one that
    hit the token limit while reasoning shows the reasoning it reached, not an empty line."""
    replies = [GEMMA_REPLY, "Plain\x1b answer.", "<|channel>thought\nMade-up reasoning, long."]
    session, _ = chat(fetched_root, gemma_tokenizer, replies)
    output: list[str] = []
    loop = ChatLoop(session, "chat", read=lambda default: "", write=output.append)
    for message in ("Hello", "And?", "/set max_tokens 12", "More?"):
        loop.handle(message)
    assert (
        last_turn(session) == ("", "Mad") and records(session, "call")[-1]["stop_type"] == "limit"
    )
    output.clear()
    loop.handle("/history")
    assert "".join(output) == (
        "you: Hello\n"
        "model:\n— reasoning —\nMade-up reasoning.\n— answer —\nMade-up answer.\n"
        "you: And?\n"
        "model: Plain⟨U+001B⟩ answer.\n"
        "you: More?\n"
        "model:\n— reasoning —\nMad\n"
    )


@pytest.mark.parametrize(
    ("second", "shown"),
    [
        (GEMMA_REPLY, "— reasoning —\nMade-up reasoning.\n— answer —\nMade-up answer.\n"),
        ("Plain answer.", "Plain answer.\n"),
    ],
    ids=["with reasoning", "without"],
)
def test_each_reply_of_a_regen_gets_its_own_headings(fetched_root, gemma_tokenizer, second, shown):
    """The first reply ends while reasoning; the second starts its headings afresh."""
    replies = ["First.", "<|channel>thought\nMade-up reas", second]
    session, _ = chat(fetched_root, gemma_tokenizer, replies)
    output: list[str] = []
    loop = ChatLoop(session, "chat", read=lambda default: "", write=output.append)
    loop.handle("Hello")
    output.clear()
    loop.handle("/regen 2")
    first, then = "".join(output).split("— reply 2 of 2, seed ")
    assert first.endswith(" —\n— reasoning —\nMade-up reas\n\n")
    assert then.split(" —\n", 1)[1].startswith(shown + "reply 1: ")


@pytest.mark.parametrize("before", [False, True], ids=["with its ID", "before its ID"])
def test_llama_cpp_streams_each_chunk_by_its_id_s_part(
    monkeypatch, fetched_root, gemma_tokenizer, before
):
    # The first ID is the answer's, so losing its text, sent before it, changes the answer.
    reply = "Made-up <|channel>thought\nMade-up café.<channel|>crème."
    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, gemma_tokenizer, [reply])
    seen["chunks"] = chunked(gemma_tokenizer, before)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)  # ty: ignore[invalid-argument-type]
    events: list[dict[str, Any]] = []
    try:
        Commands(session).run("say", "Hello", events.append)
    finally:
        session.close()
    assert (by_part(events, "answer"), by_part(events, "reasoning")) == last_turn(session)
    assert last_turn(session) == ("Made-up crème.", "Made-up café.")
    assert [t for t in (e["text"] for e in texts(events)) if any(w in t for w in NEVER)] == []


# --- the stream itself, on the label tests' tokenizers (a few words are one token each)

LABELLED = [
    (HARMONY, "<|channel|>analysis<|message|>Blip café.<|end|><|start|>assistant"
     "<|channel|>analysis<|message|>Zorp.<|end|><|start|>assistant<|channel|>final"
     "<|message|>A frob is teal.<|return|>"),
    (HARMONY, "Zip.<|channel|>final<|message|>Teal<|weird|> or not.<|return|>"),
    (HARMONY, "<|channel|>analysis<|message|>Blip wa"),
    (GEMMA, "<|channel>thought\nZorp blip.<channel|>Teal crème.<turn|>"),
    (GEMMA, "<|channel>notes\nZorp.<channel|>Teal.<|tool_call>call:zap{}<tool_call|><eos>"),
    (GEMMA, "<|channel>though"),
    (HARMONY, "<|channel|>analysis<|message|>Blip café"),
    (GEMMA, "<|channel>thought\nZorp café"),
]  # fmt: skip
# The last two stop between the two bytes of their "é": the test drops the last ID.
CUT_IN_A_CHARACTER = {reply for _, reply in LABELLED[-2:]}


def each_id_s_text(tokenizer, ids: list[int]) -> list[str]:
    """As llama-server sends them: a character split across IDs comes with the last."""
    texts, given = [], 0
    for i in range(len(ids)):
        now = tokenizer.decode(ids[: i + 1])
        whole = not now.endswith("\ufffd")
        texts.append(now[given:] if whole else "")
        given = len(now) if whole else given
    return texts


@pytest.mark.parametrize(("special", "reply"), LABELLED)
@pytest.mark.parametrize("size", [1, 3], ids=["an ID a piece", "three IDs a piece"])
@pytest.mark.parametrize("texts", [True, False], ids=["texts by ID", "decoded"])
def test_the_stream_by_part_is_the_split_s_parts(special, reply, size, texts):
    """A piece's text belongs to its last ID; with no texts by ID, the stream decodes."""
    tokenizer = made_up(special)
    fmt = thinking.format_of(tokenizer)
    assert fmt is not None
    ids = tokenizer.encode(reply)[: -1 if reply in CUT_IN_A_CHARACTER else None]
    each = each_id_s_text(tokenizer, ids)
    stream, pairs, sent = thinking.Stream(fmt, tokenizer, texts), [], []
    for at in range(0, len(ids), size):
        piece = "".join(each[at : at + size])
        sent += [""] * (len(ids[at : at + size]) - 1) + [piece]
        pairs += stream.feed(piece if texts else "not read", ids[at : at + size])
    pairs += stream.finish()
    spans = thinking.split(fmt, tokenizer, ids, sent if texts else [])
    answer, reasoning = thinking.parts(spans, fmt.name)
    got = ["".join(t for p, t in pairs if p == part) for part in ("answer", "reasoning")]
    assert got == [answer, reasoning or ""]
    assert all(text for _, text in pairs) and {p for p, _ in pairs} <= {"reasoning", "answer"}
