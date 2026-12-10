"""A call on a model with a thinking format: the reply split into reasoning and answer, on
the record and the turn, and the checks that follow from the split.

The fake backend streams each ID with its text as llama-server does (tests/fakes.py), on
made-up tokenizers that hold each format's markers (tests/conftest.py). The replies' shapes
are gpt-oss's and Gemma 4's on llama.cpp; the words are made up.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from clarity_chat import thinking
from clarity_chat.backends import BackendError
from clarity_chat.backends.llama_cpp import LlamaCppBackend
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import Commands
from clarity_chat.profiles import ConfigError, load_server_config
from clarity_chat.session import Session
from tests.conftest import TOY_TEMPLATE, build_tokenizer
from tests.fake_llama import fake_llama, startup
from tests.fakes import FakeBackend

LIMIT = "The reply stopped at the token limit before its answer began. Raise max_tokens to leave room for one."  # noqa: E501
NO_ANSWER = "The reply ended without an answer."

# gpt-oss: an analysis message, then the final one; the fake ends it with <|return|>.
HARMONY_REPLY = (
    "<|channel|>analysis<|message|>Made-up reasoning.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Made-up answer."
)
# Gemma 4: a thought block, then the answer; the fake ends it with <turn|>.
GEMMA_REPLY = "<|channel>thought\nMade-up reasoning.<channel|>Made-up answer."
# Qwen3's think tags, each one ordinary token; the fake ends it with </s>.
THINK_REPLY = "<think>\nMade-up reasoning.\n</think>\n\nMade-up answer."


def quiet(event: dict) -> None:
    pass


def chat(root, tokenizer, replies: list[str], backend: FakeBackend | None = None):
    backend = backend or FakeBackend(replies, tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    session.new_conversation("chat")
    session.set_setting("max_tokens", "400")
    return session, backend


def records(session: Session, kind: str) -> list[dict[str, Any]]:
    assert session.conversation is not None
    lines = session.conversation.log.path.read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r.get("type") == kind]


def kinds(record: dict[str, Any]) -> list[tuple[str, str]]:
    return [(span["kind"], span["text"]) for span in record.get("output_spans", [])]


class Altered(FakeBackend):
    """Writes the answer's capital A as a lower-case a: text that really differs from its IDs."""

    def complete(self, *args, **kwargs):
        result = super().complete(*args, **kwargs)
        result.token_texts = [text.replace("A", "a") for text in result.token_texts]
        result.text = "".join(result.token_texts)
        return result


# --- reasoning and an answer


def test_a_harmony_reply_is_split_into_reasoning_and_answer(fetched_root, harmony_tokenizer):
    session, _ = chat(fetched_root, harmony_tokenizer, [HARMONY_REPLY])
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", "Made-up reasoning.")
    record = outcome.record
    assert record.get("thinking_format") == "harmony"
    assert kinds(record) == [
        ("marker", "<|channel|>analysis<|message|>"),
        ("reasoning", "Made-up reasoning."),
        ("marker", "<|end|><|start|>assistant<|channel|>final<|message|>"),
        ("answer", "Made-up answer."),
        ("marker", "<|return|>"),
    ]
    spans = record.get("output_spans", [])
    assert spans and spans[0]["tokens"][0] == 0
    assert spans[-1]["tokens"][1] == len(record["output_ids"])
    assert all(a["tokens"][1] == b["tokens"][0] for a, b in zip(spans, spans[1:], strict=False))
    assert record["output_text"] == HARMONY_REPLY  # the backend's text, markers and all
    assert record["flags"] == []
    turn = records(session, "turn")[-1]
    assert (turn["text"], turn.get("reasoning")) == ("Made-up answer.", "Made-up reasoning.")


def test_a_gemma_reply_is_split_into_reasoning_and_answer(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", "Made-up reasoning.")
    assert outcome.record.get("thinking_format") == "gemma4"
    assert kinds(outcome.record) == [
        ("marker", "<|channel>thought\n"),
        ("reasoning", "Made-up reasoning."),
        ("marker", "<channel|>"),
        ("answer", "Made-up answer."),
        ("marker", "<turn|>"),
    ]
    assert outcome.record["flags"] == []


def test_two_reasoning_messages_join_with_a_blank_line(fetched_root, harmony_tokenizer):
    reply = (
        "<|channel|>analysis<|message|>First.<|end|><|start|>assistant<|channel|>analysis"
        "<|message|>Second.<|end|><|start|>assistant<|channel|>final<|message|>Done."
    )
    session, _ = chat(fetched_root, harmony_tokenizer, [reply])
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Done.", "First.\n\nSecond.")


def test_the_next_prompt_holds_the_answer_and_not_the_reasoning(fetched_root, gemma_tokenizer):
    session, backend = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY, "Again."])
    session.say("Hello")
    session.say("And?")
    sent = gemma_tokenizer.decode(backend.calls[-1]["token_ids"])
    assert "<assistant>Made-up answer.</s>" in sent
    assert "reasoning" not in sent


def test_the_reply_s_result_and_history_carry_the_reasoning(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    result = Commands(session).run("say", "Hello", quiet)
    assert result.get("reasoning") == "Made-up reasoning."
    reply = session.history()[-1]
    assert (reply["text"], reply.get("reasoning")) == ("Made-up answer.", "Made-up reasoning.")
    assert "reasoning" not in session.history()[-2]  # the message


# --- the text check, span by span


@pytest.mark.parametrize(
    ("reply", "fixture"),
    [
        (HARMONY_REPLY, "harmony_tokenizer"),
        (GEMMA_REPLY, "gemma_tokenizer"),
        (THINK_REPLY, "think_tokenizer"),  # compared whole, not span by span
    ],
    ids=["harmony", "gemma4", "think_tags"],
)
def test_an_answer_whose_text_differs_from_its_ids_is_flagged(
    fetched_root, request, reply, fixture
):
    tokenizer = request.getfixturevalue(fixture)
    backend = Altered([reply.replace("answer", "Answer")], tokenizer=tokenizer)
    session, _ = chat(fetched_root, tokenizer, [], backend)
    record = session.say("Hello").record
    assert "text_differs_from_ids" in record["flags"]
    assert "Made-up Answer." in record.get("decoded_output_text", "")
    assert "Made-up answer." in record["output_text"]
    if fixture == "think_tokenizer":
        assert record["thinking_format"] == "think_tags"
        assert record["decoded_output_text"] == tokenizer.decode(record["output_ids"])


# --- reasoning and no answer


def test_a_reply_that_hit_the_limit_while_reasoning_says_so(fetched_root, harmony_tokenizer):
    session, _ = chat(fetched_root, harmony_tokenizer, [HARMONY_REPLY])
    session.set_setting("max_tokens", "40")
    outcome = session.say("Hello")
    assert outcome.record["stop_type"] == "limit"
    assert outcome.turn.text == ""
    assert outcome.turn.reasoning and "Made-up reasoning.".startswith(outcome.turn.reasoning)
    assert "empty_reply" in outcome.record["flags"]
    assert "text_differs_from_ids" not in outcome.record["flags"]
    assert LIMIT in outcome.warnings and LIMIT in outcome.record["warnings"]


def test_a_harmony_tool_call_ends_without_an_answer(fetched_root, harmony_tokenizer):
    reply = (
        "<|channel|>analysis<|message|>Made-up reasoning.<|end|><|start|>assistant"
        "<|channel|>commentary to=functions.made_up <|constrain|>json<|message|>{}"
    )
    backend = FakeBackend([reply], tokenizer=harmony_tokenizer)
    backend.end = "<|call|>"
    session, _ = chat(fetched_root, harmony_tokenizer, [], backend)
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up reasoning.")
    assert ("other", "{}") in kinds(outcome.record)
    assert kinds(outcome.record)[-1] == ("marker", "<|call|>")
    assert {"empty_reply", "unplaced_output"} <= set(outcome.record["flags"])
    assert "text_differs_from_ids" not in outcome.record["flags"]
    assert NO_ANSWER in outcome.warnings


def test_a_gemma_reply_that_ends_after_its_thought_says_so(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, ["<|channel>thought\nMade-up.<channel|>"])
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up.")
    assert outcome.record["flags"] == ["empty_reply"]
    assert outcome.warnings == [NO_ANSWER]


def test_a_reply_with_no_reasoning_and_no_answer_has_no_sentence(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [" "])
    outcome = session.say("Hello")
    assert outcome.turn.reasoning is None
    assert outcome.record["flags"] == ["empty_reply"]
    assert outcome.warnings == []


# --- text the rule can't place


@pytest.mark.parametrize("written", [True, False], ids=["tool tokens as text", "no text"])
def test_a_gemma_tool_call_after_an_answer_is_unplaced(fetched_root, gemma_tokenizer, written):
    reply = GEMMA_REPLY + "<|tool_call>call:made_up{}<tool_call|>"
    backend = FakeBackend([reply], tokenizer=gemma_tokenizer)
    backend.end = "<|tool_response>"
    if not written:
        backend.textless |= {"<|tool_call>", "<tool_call|>"}
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", "Made-up reasoning.")
    other = [text for kind, text in kinds(outcome.record) if kind == "other"]
    assert other == ["<|tool_call>call:made_up{}<tool_call|>" if written else "call:made_up{}"]
    assert outcome.record["flags"] == ["unplaced_output"]
    assert outcome.warnings == []


def test_a_replay_keeps_its_reply_s_split_and_prints_the_unplaced_text(
    fetched_root, gemma_tokenizer
):
    """A replay's record keeps the split of its own reply, as the call's does, so its
    printed result can quote the text the rule couldn't place."""
    from clarity_chat.cli import format_replay

    reply = GEMMA_REPLY + "<|tool_call>call:made_up{}<tool_call|>"
    backend = FakeBackend([reply, reply], tokenizer=gemma_tokenizer)
    backend.end = "<|tool_response>"
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)
    call = session.say("Hello").record
    replayed = session.replay_current()
    assert replayed["flags"] == ["unplaced_output"]
    assert replayed.get("thinking_format") == call["thinking_format"]
    assert replayed.get("output_spans") == call["output_spans"]
    assert (
        "! part of this reply is neither reasoning nor answer: "
        "'<|tool_call>call:made_up{}<tool_call|>'"
    ) in format_replay(replayed, call["settings"]).splitlines()


def terminal(session: Session) -> tuple[ChatLoop, list[str]]:
    output: list[str] = []
    return ChatLoop(session, "chat", read=lambda default: "", write=output.append), output


def test_the_terminal_says_a_flag_s_sentence_and_shows_unplaced_text(fetched_root, gemma_tokenizer):
    # A direction control in the unplaced text, and more than the 60 characters shown.
    unplaced = "<|tool_call>‮" + "x" * 70 + "<tool_call|>"
    backend = FakeBackend([GEMMA_REPLY + unplaced], tokenizer=gemma_tokenizer)
    backend.end = "<|tool_response>"
    backend.result_flags = ["incomplete_output_ids"]
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)
    loop, output = terminal(session)
    loop.handle("Hello")
    lines = "".join(output).splitlines()
    shown = "'<|tool_call>⟨U+202E⟩" + "x" * 47 + "'"  # the first 60 characters
    assert f"! part of this reply is neither reasoning nor answer: {shown}" in lines
    assert "! some output token IDs are missing, so replay compares text" in lines
    assert not [line for line in lines if line.startswith("! flags:")]


def test_the_terminal_says_a_failed_check_in_the_page_s_words(fetched_root, gemma_tokenizer):
    backend = FakeBackend([GEMMA_REPLY], tokenizer=gemma_tokenizer)
    backend.result_flags = ["check_failed:prompt_echo", "unplaced_output"]
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)
    loop, output = terminal(session)
    loop.handle("Hello")
    lines = "".join(output).splitlines()
    assert "! 1 check failed: prompt_echo" in lines
    # Flagged with no unplaced span to show: the sentence alone.
    assert "! part of this reply is neither reasoning nor answer" in lines


# --- cancelled while reasoning


def test_a_reply_cancelled_while_reasoning_keeps_it(fetched_root, gemma_tokenizer):
    session, backend = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    backend.cancel_after = len("<|channel>thought\nMade-up")
    outcome = session.say("Hello")
    assert outcome.record["stop_type"] == "cancelled"
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up")
    assert turn_reasoning(session) == "Made-up"
    assert outcome.warnings == []


def turn_reasoning(session: Session) -> str | None:
    return records(session, "turn")[-1].get("reasoning")


# --- a character split across IDs


def test_a_character_split_across_ids_reads_whole(fetched_root, gemma_tokenizer):
    reply = "<|channel>thought\nMade-up café.<channel|>Made-up crème."
    session, backend = chat(fetched_root, gemma_tokenizer, [reply, "Again."])
    backend.split_characters = True
    outcome = session.say("Hello")
    record = outcome.record
    assert "incomplete_output_ids" in record["flags"]
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up crème.", "Made-up café.")
    assert "�" not in json.dumps(records(session, "call")[-1], ensure_ascii=False)
    assert "�" not in json.dumps(records(session, "turn")[-1], ensure_ascii=False)
    session.say("And?")
    sent = gemma_tokenizer.decode(backend.calls[-1]["token_ids"])
    assert "Made-up crème." in sent and "�" not in sent


# --- no format, and a control token in the reply


def test_a_control_token_in_a_reply_with_no_format_is_flagged(fetched_root, tmp_path):
    tokenizer = build_tokenizer(tmp_path, True, True, TOY_TEMPLATE, ("<|weird|>",))
    session, _ = chat(fetched_root, tokenizer, ["Made-up<|weird|> answer."])
    outcome = session.say("Hello")
    assert "control_tokens_in_output" in outcome.record["flags"]
    assert "thinking_format" not in outcome.record


def test_a_control_token_as_the_last_id_at_the_limit_is_flagged(fetched_root, tmp_path):
    """Only an end token, in a reply that stopped on it, is left out of the check."""
    tokenizer = build_tokenizer(tmp_path, True, True, TOY_TEMPLATE, ("<|weird|>",))
    session, _ = chat(fetched_root, tokenizer, ["Made-up<|weird|> answer."])
    session.set_setting("max_tokens", "8")  # "Made-up" is 7 IDs, one a byte
    outcome = session.say("Hello")
    assert outcome.record["stop_type"] == "limit"
    assert tokenizer.decode(outcome.record["output_ids"][-1:]) == "<|weird|>"
    assert "control_tokens_in_output" in outcome.record["flags"]


# --- no format, or Gemma 4 with no thought: no reasoning in the turn


def test_a_model_with_no_format_writes_today_s_records(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, ["Made-up answer."])
    outcome = session.say("Hello")
    assert outcome.record["flags"] == []  # its end token isn't a control token in the reply
    assert not {"thinking_format", "output_spans"} & set(records(session, "call")[-1])
    assert "reasoning" not in records(session, "turn")[-1]
    assert outcome.turn.reasoning is None
    assert "reasoning" not in Commands(session).run("say", "Again", quiet)


@pytest.mark.parametrize("end", ["<turn|>", "<eos>"])
def test_a_gemma_reply_with_no_thought_reads_as_today(fetched_root, gemma_tokenizer, end):
    backend = FakeBackend(["Made-up answer."], tokenizer=gemma_tokenizer)
    backend.end = end
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)
    outcome = session.say("Hello")
    assert outcome.record.get("thinking_format") == "gemma4"
    assert kinds(outcome.record) == [("answer", "Made-up answer."), ("marker", end)]
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", None)
    assert "reasoning" not in records(session, "turn")[-1]
    assert outcome.record["flags"] == [] and outcome.warnings == []


# --- branches and resume


def test_regen_edit_and_switch_keep_each_reply_s_reasoning(fetched_root, gemma_tokenizer):
    replies = [GEMMA_REPLY.replace("reasoning", f"reasoning {i}") for i in range(3)]
    session, _ = chat(fetched_root, gemma_tokenizer, replies)
    first = session.say("Hello").turn
    second = session.regen().turn
    third = session.edit("Hello again").turn
    assert [t.reasoning for t in (first, second, third)] == [
        f"Made-up reasoning {i}." for i in range(3)
    ]
    turn, _ = session.switch(first.turn_id)
    assert turn.reasoning == "Made-up reasoning 0."
    assert session.history()[-1].get("reasoning") == "Made-up reasoning 0."


THOUGHT_ONLY = "<|channel>thought\nMade-up.<channel|>"
NO_ANSWER_HEAD = "The next message continues after a reply with no answer."


def test_undo_and_switch_say_the_reply_they_go_to_had_no_answer(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [THOUGHT_ONLY, GEMMA_REPLY, GEMMA_REPLY])
    loop, output = terminal(session)
    loop.handle("One")
    first = records(session, "turn")[-1]["turn_id"]
    loop.handle("/regen")
    output.clear()
    loop.handle(f"/switch {first}")  # the branch's newest reply: the first, with no answer
    assert f"Switched. {NO_ANSWER_HEAD}" in "".join(output).splitlines()
    loop.handle("Two")
    output.clear()
    loop.handle("/undo")
    assert f"Undone. {NO_ANSWER_HEAD}" in "".join(output).splitlines()


def test_resume_says_the_reply_it_continues_after_had_no_answer(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [THOUGHT_ONLY])
    session.say("One")
    assert session.conversation is not None
    conversation_id = session.conversation.conversation_id
    session.new_conversation("chat")
    loop, output = terminal(session)
    loop.handle(f"/resume {conversation_id}")
    assert "It continues after a reply with no answer." in "".join(output)


def test_resume_rebuilds_each_turn_s_reasoning(fetched_root, gemma_tokenizer):
    replies = [GEMMA_REPLY, "Made-up, no thought.", GEMMA_REPLY.replace("answer", "end")]
    session, _ = chat(fetched_root, gemma_tokenizer, replies)
    for text in ("One", "Two", "Three"):
        session.say(text)
    assert session.conversation is not None
    log, before = session.conversation.log.path, session.history()
    session.new_conversation("chat")
    record = session.resume(log)
    assert record["render"] is None or record["render"]["identical"], record["render"]
    after = session.history()
    assert [t.get("reasoning") for t in after] == [t.get("reasoning") for t in before]
    assert [t["text"] for t in after] == [t["text"] for t in before]


@pytest.mark.parametrize("reasoning", [5, None, ["Made-up."]])
def test_a_turn_whose_reasoning_isnt_text_is_refused(fetched_root, gemma_tokenizer, reasoning):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row.get("type") == "turn" and "reasoning" in row:
            row["reasoning"] = reasoning
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    session.new_conversation("chat")
    with pytest.raises(ConfigError, match="^Can't read the records of"):
        session.resume(log)


def spans_with(**change):
    """The reply call's spans, each with `change` made; nothing for any other call."""
    return lambda row: "output_spans" in row and [{**s, **change} for s in row["output_spans"]]


CRAFTED = {  # a turn's reasoning, or a call's split, as Clarity never writes it
    "not text": ("turn", "reasoning", lambda row: row["role"] == "assistant" and {"x": 1}),
    "on a message": ("turn", "reasoning", lambda row: row["role"] == "user" and "Made-up."),
    "with no format": ("turn", "reasoning", lambda row: row["role"] == "assistant" and "Made-up."),
    "spans not a list": ("call", "output_spans", lambda row: "output_spans" in row and "x"),
    "a span not an object": ("call", "output_spans", lambda row: "output_spans" in row and [1]),
    "a span's one token end": ("call", "output_spans", spans_with(tokens=[1])),
    "a span's three token ends": ("call", "output_spans", spans_with(tokens=[1, 2, 3])),
    "a span's ends not numbers": ("call", "output_spans", spans_with(tokens=["1", "2"])),
    "a span's unknown kind": ("call", "output_spans", spans_with(kind="thought")),
    "a span's text not text": ("call", "output_spans", spans_with(text=5)),
    "an unknown format": (
        "call",
        "thinking_format",
        lambda row: "output_spans" in row and "made-up-format",
    ),
    "a failed call's format": (
        "call",
        "thinking_format",
        lambda row: "error" in row and "made-up-format",
    ),
}


@pytest.mark.parametrize("shape", list(CRAFTED))
def test_a_reasoning_clarity_doesn_t_write_is_refused_by_every_reader(
    fetched_root, gemma_tokenizer, chat_tokenizer, shape
):
    from clarity_chat.export import export_log
    from clarity_chat.export_inspect import export_chat

    kind, name, crafted = CRAFTED[shape]
    tokenizer = chat_tokenizer if shape == "with no format" else gemma_tokenizer
    session, backend = chat(fetched_root, tokenizer, [GEMMA_REPLY])
    if shape == "a failed call's format":  # a message that failed, then the reply
        backend.fail_with = "Made-up failure."
        with pytest.raises(BackendError):
            session.say("Hello")
        backend.fail_with = None
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    changed = 0
    for row in rows:
        if row.get("type") == kind and (value := crafted(row)):
            row[name] = value
            changed += 1
    assert changed == 1, changed
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    session.new_conversation("chat")
    reads = {
        "resume": lambda: session.resume(log),
        "export": lambda: export_log(session, log),
        "Inspect export": lambda: export_chat(session, log),
    }
    for read_name, read in reads.items():
        with pytest.raises(ConfigError) as refused:
            read()
        error = str(refused.value)
        assert error.startswith("Can't read the records of"), (read_name, error)
        assert f"{name} isn't one Clarity writes" in error, (read_name, error)


def test_a_value_error_while_reading_a_chat_is_said_as_unreadable(
    fetched_root, gemma_tokenizer, monkeypatch
):
    """A ValueError from a read (a crafted field's unpacking, say) is refused with the
    unreadable sentence, as a KeyError or TypeError is, not raised as an unexpected error."""
    from clarity_chat import session as session_module

    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path

    def unpacks(*args, **kwargs):
        raise ValueError("not enough values to unpack (expected 2, got 1)")

    monkeypatch.setattr(session, "history", unpacks)
    monkeypatch.setattr(session_module, "rebuild", unpacks)
    reads = {
        "/history": lambda: Commands(session).run("history", "", quiet),
        "resume": lambda: session.resume(log),
    }
    for name, read in reads.items():
        with pytest.raises(Exception) as raised:
            read()
        error = raised.value
        assert isinstance(error, ConfigError), (name, repr(error))
        assert "records" in str(error) and "(ValueError: not enough values" in str(error), error


# --- text mode: the reply continues the document, so it is never split


def text_chat(root, tokenizer, replies: list[str]):
    session, backend = chat(root, tokenizer, replies)
    session.new_conversation("text")
    session.set_setting("max_tokens", "400")
    return session, backend


def test_a_text_mode_reply_on_a_harmony_tokenizer_keeps_its_words(fetched_root, harmony_tokenizer):
    reply = " upon a time there was a fox."
    session, _ = text_chat(fetched_root, harmony_tokenizer, [reply, " The end."])
    events: list[dict[str, Any]] = []
    Commands(session).run("say", "Once", events.append)
    assert records(session, "turn")[-1]["text"] == reply
    call = records(session, "call")[-1]
    assert not {"thinking_format", "output_spans"} & set(call)
    assert call["flags"] == []
    streamed = [e for e in events if e["event"] == "text"]
    assert "".join(e["text"] for e in streamed) == reply  # it streams, with no part
    assert [e for e in streamed if "part" in e] == []
    session.say("More")
    assert reply in harmony_tokenizer.decode(records(session, "call")[-1]["prompt_ids"])


def test_a_text_mode_reply_with_gemma_s_markers_resumes_and_replays(fetched_root, gemma_tokenizer):
    reply = "<|channel>thought\nHmm.<channel|> upon a time."
    session, _ = text_chat(fetched_root, gemma_tokenizer, [reply, reply])
    outcome = session.say("Once")
    assert (outcome.turn.text, outcome.turn.reasoning) == (reply, None)
    # The markers show: their IDs are flagged, and their text, which llama-server sends,
    # isn't in the IDs decoded without special tokens.
    flags = ["control_tokens_in_output", "text_differs_from_ids"]
    assert outcome.record["flags"] == flags
    assert outcome.record["decoded_output_text"] == "thought\nHmm. upon a time."
    assert "reasoning" not in records(session, "turn")[-1]
    assert session.replay_current()["flags"] == flags
    assert session.conversation is not None
    log, before = session.conversation.log.path, session.history()
    session.new_conversation("chat")
    session.resume(log)
    assert session.history() == before


def test_replay_takes_the_mode_from_the_call_s_bos_record(fetched_root, gemma_tokenizer):
    """Replay doesn't parse the logged profile's text, so a log another program wrote can't
    stop it there. (The export for Inspect does parse it, and refuses such a log as
    unreadable: tests/test_export_inspect.py.)"""
    import json
    import tomllib

    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY, GEMMA_REPLY])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row.get("type") == "call":
            row["profile"]["toml"] = "not = [toml"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    try:
        replayed = session.replay_current()
    except tomllib.TOMLDecodeError as e:
        pytest.fail(f"read the logged profile's text: {e}")
    assert replayed["flags"] == []  # split as a chat: bos.mode is "chat"


# --- spans with no texts: the Transformers backend's


def test_a_reply_with_no_ids_texts_is_split_by_decoding(gemma_tokenizer):
    fmt = thinking.format_of(gemma_tokenizer)
    assert fmt is not None
    ids = gemma_tokenizer.encode(GEMMA_REPLY + "<turn|>")
    spans = thinking.split(fmt, gemma_tokenizer, ids, [])
    assert [(s["kind"], s["text"]) for s in spans] == [
        ("marker", "<|channel>thought\n"),
        ("reasoning", "Made-up reasoning."),
        ("marker", "<channel|>"),
        ("answer", "Made-up answer."),
        ("marker", "<turn|>"),
    ]
    assert thinking.parts(spans, fmt.name) == ("Made-up answer.", "Made-up reasoning.")


# --- on the llama.cpp backend: each chunk's text beside its ID


def chunked(tokenizer, before: bool):
    """llama-server's chunks: one ID each with its text, the end token's with none, and no
    chunk for an ID that leaves a character split. `before`: the first ID's text comes in
    a chunk of its own, with no ID, just before it."""

    def chunks(text: str, ids: list[int]) -> list[dict[str, Any]]:
        out, given = [], 0
        for i, token in enumerate(ids):
            now = tokenizer.decode(ids[: i + 1])
            if now.endswith("\ufffd"):
                continue
            end = tokenizer.tok.convert_ids_to_tokens(token) == "<turn|>"
            out.append({"content": "" if end else now[given:], "tokens": [token]})
            given = len(now)
        if before:
            out[:1] = [{"content": out[0]["content"], "tokens": []}, {**out[0], "content": ""}]
        return out

    return chunks


@pytest.mark.parametrize("before", [False, True], ids=["with its ID", "before its ID"])
def test_llama_cpp_keeps_each_chunk_s_text_beside_its_id(
    monkeypatch, fetched_root, gemma_tokenizer, before
):
    # The first ID is the answer's, so its text, sent before it, is the answer's first letter.
    reply = "Made-up <|channel>thought\nMade-up café.<channel|>crème."
    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, gemma_tokenizer, [reply])
    seen["chunks"] = chunked(gemma_tokenizer, before)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)  # ty: ignore[invalid-argument-type]
    try:
        outcome = session.say("Hello")
    finally:
        session.close()
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up crème.", "Made-up café.")
    assert outcome.record["output_text"] == reply
    assert "incomplete_output_ids" in outcome.record["flags"]
    assert kinds(outcome.record)[0] == ("answer", "Made-up ")


def test_a_cancelled_llama_cpp_reply_keeps_a_split_character_whole(
    monkeypatch, fetched_root, gemma_tokenizer
):
    """The cancel comes just after the chunk that ends "é", whose first ID had no chunk."""
    import threading

    reply = "<|channel>thought\nMade-up café.<channel|>crème."
    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, gemma_tokenizer, [reply])
    seen["chunks"] = chunked(gemma_tokenizer, False)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session, _ = chat(fetched_root, gemma_tokenizer, [], backend)  # ty: ignore[invalid-argument-type]
    cancel = threading.Event()
    try:
        outcome = session.say(
            "Hello", on_text=lambda text, ids: "é" in text and cancel.set(), cancel=cancel
        )
    finally:
        session.close()
    assert outcome.record["stop_type"] == "cancelled"
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up café")


# --- Compare and a batch run take the answer


def same_seed_pair(fetched_root, gemma_tokenizer, first: str, second: str):
    """Two replies with seed 42, the second under another temperature: Compare's pair."""
    from tests.test_compare import again_with_seed

    session, _ = chat(fetched_root, gemma_tokenizer, [first, second])
    session.say("Hello")
    session.set_setting("temperature", "0.9")
    again_with_seed(session, 42)
    result = Commands(session).run("compare", "", quiet)
    session.close()
    (pair,) = result["pairs"]
    return result, pair


def test_compare_cuts_where_the_answers_part_counted_from_the_answer(fetched_root, gemma_tokenizer):
    from clarity_chat.cli import format_compare

    result, pair = same_seed_pair(
        fetched_root,
        gemma_tokenizer,
        "<|channel>thought\nMade-up reasoning.<channel|>Abcdefgh.",
        "<|channel>thought\nMade-up reasoning.<channel|>AbcdeXgh.",
    )
    assert pair["first_different_char"] == 5
    assert pair.get("reasoning_differs") is False
    # The token counts in the whole reply, markers and reasoning too; the character in the answer.
    assert f"part at token {pair['first_different_token']} (character 5 of the answer)." in (
        format_compare(result)
    )


def test_compare_says_the_reasoning_differs_and_cuts_nothing(fetched_root, gemma_tokenizer):
    from clarity_chat.cli import format_compare

    result, pair = same_seed_pair(
        fetched_root,
        gemma_tokenizer,
        "<|channel>thought\nOne way.<channel|>Made-up answer.",
        "<|channel>thought\nTwo ways.<channel|>Made-up answer.",
    )
    assert pair.get("reasoning_differs") is True
    assert pair["first_different_char"] is None
    # The page's note: tests/test_web_compare_reasoning.py.
    assert format_compare(result).count("These replies' reasoning differs.") == 1


def test_compare_says_where_equal_answers_part(fetched_root, gemma_tokenizer):
    """Same reasoning, same answer, different IDs after the answer: no cut, and a line that
    says where they part."""
    from clarity_chat.cli import format_compare
    from clarity_chat.web import pair_note

    result, pair = same_seed_pair(
        fetched_root,
        gemma_tokenizer,
        "<|channel>thought\nSame.<channel|>Same answer.<|tool_call>call:x{}<tool_call|>",
        "<|channel>thought\nSame.<channel|>Same answer.<|tool_call>call:y{}<tool_call|>",
    )
    token = pair["first_different_token"]
    assert (pair["first_different_char"], pair["prefix"]) == (None, False)
    assert pair_note(pair) == "parts outside the reasoning and the answer"
    assert f"part at token {token}, outside the reasoning and the answer." in format_compare(result)


def test_compare_on_a_model_with_no_format_gives_today_s_pair(fetched_root, chat_tokenizer):
    _, pair = same_seed_pair(fetched_root, chat_tokenizer, "Abcdefgh.", "AbcdeXgh.")
    assert set(pair) == {
        "seed",
        "a",
        "b",
        "first_different_token",
        "prefix",
        "first_different_char",
    }
    assert pair["first_different_char"] == 5


def test_a_batch_run_writes_the_answers(fetched_root, gemma_tokenizer):
    from clarity_chat.batch import run_batch

    (fetched_root / "openings.txt").write_text("Hello\n---\nAnd then?\n", encoding="utf-8")
    profiles = fetched_root / "profiles"
    chat_profile = (profiles / "chat.toml").read_text(encoding="utf-8")
    (profiles / "think.toml").write_text(
        chat_profile.replace("max_tokens = 16", "max_tokens = 200"), encoding="utf-8"
    )
    backend = FakeBackend([GEMMA_REPLY, GEMMA_REPLY], tokenizer=gemma_tokenizer)
    run_dir = fetched_root / "runs" / "run-test"
    session = Session(
        fetched_root,
        backend=backend,
        logs_dir=run_dir,
        tokenizer_loader=lambda r, v: gemma_tokenizer,
    )
    blind = run_batch(
        session, "run-test", run_dir, fetched_root / "openings.txt", ["think"], 1, [].append
    )
    text = blind.read_text(encoding="utf-8")
    assert text.count("\n\nMade-up answer.\n\nRating:") == 2
    assert "Made-up reasoning." not in text and "channel" not in text
    lines = (run_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    turns = [
        r for r in map(json.loads, lines) if r.get("type") == "turn" and r["role"] == "assistant"
    ]
    assert [(t["text"], t["reasoning"]) for t in turns] == [
        ("Made-up answer.", "Made-up reasoning.")
    ] * 2
