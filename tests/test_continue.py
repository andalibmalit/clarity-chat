"""/continue: edit the current reply's answer and let the model go on from your text, as a
new branch. The words are made up.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.backends import BackendError
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import Commands
from clarity_chat.export import export_log
from clarity_chat.profiles import ConfigError
from clarity_chat.session import CancelledBeforeReply, Session, prefilled_fields
from tests.test_branches import make_session, records  # noqa: F401
from tests.test_export import read_export
from tests.test_meaning import raised
from tests.test_prefill import done
from tests.test_prefill_paths import MODEL, SEAM, log_of, resumed
from tests.test_prefill_reply import prefill, said
from tests.test_think_tags import rewrite, run, tokenizers  # noqa: F401
from tests.test_thinking_call import GEMMA_REPLY, HARMONY_REPLY, THINK_REPLY

NO_ANSWER = "This reply has no answer to edit. Set a prefill to start its reasoning another way."


def continued(session: Session, text: str) -> dict[str, Any]:
    """/continue TEXT's result, with its events under "events"."""
    events: list[dict[str, Any]] = []
    result = done(lambda: Commands(session).run("continue", text, events.append))
    return {**result, "events": events}


def turn_record(session: Session, turn_id: str) -> dict[str, Any]:
    return next(r for r in records(session, "turn") if r["turn_id"] == turn_id)


# --- the new branch


def test_continue_makes_a_branch_whose_reply_starts_with_your_text(make_session):  # noqa: F811
    session, backend = make_session([" Hi there.", " the hill."])
    first = session.say("Tell me a story.")
    chat_prefill = session.conversation.settings["prefill"]
    result = continued(session, "He climbs")
    [reply] = result["replies"]
    call = reply["call"]
    assert call["settings"]["prefill"] == {"value": "He climbs", "origin": "continue"}
    assert call["prompt_text"].endswith("He climbs")
    turn = turn_record(session, call["turn_id"])
    assert turn["text"] == "He climbs the hill."
    assert turn["continues"] == first.turn.turn_id
    assert turn["regen_of"] == first.record["call_id"]
    assert turn["parent_id"] == first.turn.parent_id  # a sibling of the reply you edited
    assert session.conversation.head == call["turn_id"]
    assert session.conversation.settings["prefill"] == chat_prefill  # unchanged


def test_continue_takes_the_next_seed_as_regen_does(make_session):  # noqa: F811
    session, _ = make_session([" one", " two", " three"])
    session.say("Hi")
    call = continued(session, "Well,")["replies"][0]["call"]
    assert call["settings"]["seed"] == {"value": 43, "origin": "regen"}
    assert done(lambda: session.regen_seed()) == 44


def test_continue_keeps_a_trailing_space(make_session):  # noqa: F811
    session, _ = make_session([" one", "two"])
    session.say("Hi")
    call = continued(session, " He said ")["replies"][0]["call"]
    assert call["settings"]["prefill"]["value"] == " He said "
    assert turn_record(session, call["turn_id"])["text"] == " He said two"


def test_continue_refuses_text_ending_with_the_start_of_a_stop_string(make_session):  # noqa: F811
    session, backend = make_session([" one"])
    session.say("Hi")
    error = raised(lambda: Commands(session).run("continue", " Hi\nUs", lambda e: None))
    assert isinstance(error, ConfigError)
    assert 'ends with "\\nUs", the start of the stop string "\\nUser:"' in str(error)
    assert len(backend.calls) == 1


def test_the_result_has_the_shape_of_regen_s(make_session):  # noqa: F811
    session, _ = make_session([" one", " two"])
    session.say("Hi")
    result = continued(session, "So")
    assert set(result) == {"replies", "events"}
    assert set(result["replies"][0]) == {"call", "warnings"}
    starts = [e for e in result["events"] if e["event"] == "reply_start"]
    assert starts == [{"event": "reply_start", "k": 1, "n": 1, "seed": 43}]


# --- reasoning


@pytest.mark.parametrize(
    ("reply", "shape"),
    [(HARMONY_REPLY, "harmony"), (GEMMA_REPLY, "gemma"), (THINK_REPLY, "single")],
    ids=["harmony", "gemma", "think tags"],
)
def test_continue_keeps_the_reasoning_and_counts_it_all_as_prefilled(
    fetched_root,
    harmony_tokenizer,
    gemma_tokenizer,
    tokenizers,  # noqa: F811
    reply,
    shape,
):
    tokenizer = {"harmony": harmony_tokenizer, "gemma": gemma_tokenizer}.get(shape) or tokenizers(
        shape
    )
    session, _ = run(fetched_root, tokenizer, [reply, " on."])
    first, _ = said(session, "Hello")
    old = turn_record(session, first["turn_id"])
    before = reply[: reply.index("Made-up answer.")]
    call = continued(session, "He climbs")["replies"][0]["call"]
    assert call["settings"]["prefill"]["value"] == before + "He climbs"
    turn = turn_record(session, call["turn_id"])
    assert (turn["text"], turn.get("reasoning")) == ("He climbs on.", old["reasoning"])
    counted = {"answer": len("He climbs"), "reasoning": len(old["reasoning"])}
    assert prefilled_fields(call) == {"prefilled": counted}


@pytest.mark.parametrize(
    ("reply", "shape"),
    [(HARMONY_REPLY, "harmony"), (GEMMA_REPLY, "gemma"), (THINK_REPLY, "single")],
    ids=["harmony", "gemma", "think tags"],
)
def test_continue_checks_only_your_text_for_control_tokens(
    fetched_root,
    harmony_tokenizer,
    gemma_tokenizer,
    tokenizers,  # noqa: F811
    reply,
    shape,
):
    """The reply's markers before its answer are the model's own: only your text can
    hold control-token text you typed."""
    tokenizer = {"harmony": harmony_tokenizer, "gemma": gemma_tokenizer}.get(shape) or tokenizers(
        shape
    )
    session, _ = run(fetched_root, tokenizer, [reply, " on.", " on."])
    said(session, "Hello")
    call = continued(session, "He climbs")["replies"][0]["call"]
    assert "special_tokens_in_content" not in call["flags"]
    assert [e for e in call["special_tokens_in_content"] if e["in"] == "prefill"] == []
    typed = "He " + reply[: reply.index("Made-up answer.")]  # the markers, typed by you
    call = continued(session, typed)["replies"][0]["call"]
    assert "special_tokens_in_content" in call["flags"]
    [found] = [e for e in call["special_tokens_in_content"] if e["in"] == "prefill"]
    assert found["tokens"], found


def test_continue_keeps_the_message_s_own_control_token_entries(fetched_root, tokenizers):  # noqa: F811
    """Checking only your text in the prefill leaves the rest of the prompt's check alone:
    a message holding control-token text is still flagged."""
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [THINK_REPLY, " on."])
    markers = THINK_REPLY[: THINK_REPLY.index("Made-up answer.")]
    first, _ = said(session, "Hi " + markers)
    message = [e for e in first["special_tokens_in_content"] if e["in"] != "prefill"]
    assert message, first["special_tokens_in_content"]
    call = continued(session, "He climbs")["replies"][0]["call"]
    assert [e for e in call["special_tokens_in_content"] if e["in"] != "prefill"] == message
    assert "special_tokens_in_content" in call["flags"]


def test_continue_checks_the_kept_reasoning_for_control_tokens(fetched_root, harmony_tokenizer):
    """The reasoning /continue keeps goes back in as text, where control-token text would
    read as a control token: it's checked as your text is. The markers around it aren't."""
    session, _ = run(fetched_root, harmony_tokenizer, [HARMONY_REPLY, " on."])
    first, _ = said(session, "Hello")
    assert session.conversation is not None
    record = session.conversation.calls[first["call_id"]]
    [span] = [s for s in record["output_spans"] if s["kind"] == "reasoning"]
    span["text"] += "<|return|>"  # as text the model spelled out, piece by piece
    call = continued(session, "He climbs")["replies"][0]["call"]
    found = [e["tokens"] for e in call["special_tokens_in_content"] if e["in"] == "prefill"]
    assert found == [["<|return|>"]]
    assert "special_tokens_in_content" in call["flags"]


def test_continue_on_a_prefilled_reply_keeps_the_prefill_and_the_model_s_part(
    fetched_root,
    tokenizers,  # noqa: F811
):
    session, _ = run(fetched_root, tokenizers("single"), [MODEL, " on."])
    prefill(session, SEAM)
    said(session, "Hello")
    prefill(session, "")
    call = continued(session, "He climbs")["replies"][0]["call"]
    assert call["settings"]["prefill"]["value"] == "<think>\nMade-up musing.\n</think>\n\nHe climbs"
    assert turn_record(session, call["turn_id"])["reasoning"] == "Made-up musing.\n"


def test_a_continued_reply_resumes_and_re_renders_with_its_prefill(fetched_root, tokenizers):  # noqa: F811
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [THINK_REPLY, " on."])
    said(session, "Hello")
    call = continued(session, "He climbs")["replies"][0]["call"]
    session.close()
    fresh, record = resumed(fetched_root, tokenizer, log_of(session))
    assert record["render"] == {"call_id": call["call_id"], "identical": True}
    assert fresh.conversation is not None
    assert getattr(fresh.conversation.turns[call["turn_id"]], "continues", None) is not None
    assert fresh.conversation.settings["prefill"].value == ""


# --- refusals


def test_continue_with_no_text_gives_the_usage_line(make_session):  # noqa: F811
    session, _ = make_session([" one"])
    session.say("Hi")
    error = raised(lambda: Commands(session).run("continue", "", lambda e: None))
    assert str(error) == "Usage: /continue TEXT"


def test_continue_with_no_reply_yet_is_refused(make_session):  # noqa: F811
    session, _ = make_session()
    error = raised(lambda: Commands(session).run("continue", "So", lambda e: None))
    assert str(error) == "No reply to continue yet."


def test_continue_on_a_reply_with_no_answer_is_refused(fetched_root, gemma_tokenizer):
    session, backend = run(fetched_root, gemma_tokenizer, ["<|channel>thought\nMade-up.<channel|>"])
    said(session, "Hello")
    error = raised(lambda: Commands(session).run("continue", "So", lambda e: None))
    assert str(error) == NO_ANSWER
    assert len(backend.calls) == 1


def test_continue_on_a_split_reply_with_missing_ids_is_refused(fetched_root, gemma_tokenizer):
    session, backend = run(fetched_root, gemma_tokenizer, [GEMMA_REPLY])
    backend.result_flags = ["incomplete_output_ids"]
    said(session, "Hello")
    error = raised(lambda: Commands(session).run("continue", "So", lambda e: None))
    assert isinstance(error, ConfigError)
    assert "output token IDs" in str(error) and "Set a prefill" in str(error)
    assert len(backend.calls) == 1


def test_a_failed_continue_leaves_you_on_the_reply_you_edited(make_session):  # noqa: F811
    session, backend = make_session([" one"])
    first = session.say("Hi")
    backend.fail_with = "server gone"
    error = raised(lambda: Commands(session).run("continue", "So", lambda e: None))
    assert isinstance(error, BackendError) and "server gone" in str(error)
    assert session.conversation.head == first.turn.turn_id


def test_a_cancelled_continue_leaves_you_on_the_reply_you_edited(make_session):  # noqa: F811
    session, backend = make_session([" one"])
    first = session.say("Hi")
    cancel = threading.Event()
    backend.on_call = cancel.set
    error = raised(lambda: session.continue_reply("So", cancel=cancel))
    assert isinstance(error, CancelledBeforeReply)
    assert session.conversation.head == first.turn.turn_id


def test_cancel_stops_a_continue(make_session):  # noqa: F811
    session, backend = make_session([" one"])
    first = session.say("Hi")
    c = Commands(session)
    backend.on_call = lambda: c.run("cancel", "", lambda e: None)  # from another thread, say
    error = raised(lambda: c.run("continue", "So", lambda e: None))
    assert isinstance(error, CancelledBeforeReply), error
    assert session.conversation.head == first.turn.turn_id


def test_a_refused_continue_starts_no_reply(fetched_root, gemma_tokenizer, make_session):  # noqa: F811
    gemma, _ = run(fetched_root, gemma_tokenizer, ["<|channel>thought\nMade-up.<channel|>"])
    said(gemma, "Hello")
    text, _ = make_session([" one"])
    text.say("Hi")
    for session, typed in [(gemma, "So"), (text, " Hi\nUs")]:  # no answer; a stop's start
        events: list[dict[str, Any]] = []
        c = Commands(session)
        error = raised(
            lambda c=c, typed=typed, events=events: c.run("continue", typed, events.append)
        )
        assert isinstance(error, ConfigError), error
        assert [e for e in events if e["event"] == "reply_start"] == [], typed


# --- the record


@pytest.mark.parametrize(
    "spoil",
    [
        lambda turn: 42,
        lambda turn: "turn-made-up",
        lambda turn: turn["parent_id"],  # a message, not a reply
    ],
    ids=["not text", "no such turn", "not a reply"],
)
def test_resume_refuses_a_continues_that_isn_t_a_sibling_reply(
    make_session,  # noqa: F811
    fetched_root,
    tiny_tokenizer,
    spoil,
):
    session, backend = make_session([" one", " two"])
    session.say("Hi")
    call = continued(session, "So")["replies"][0]["call"]
    session.close()

    def edit(row: dict[str, Any]) -> None:
        if row.get("type") == "turn" and row["turn_id"] == call["turn_id"]:
            row["continues"] = spoil(row)

    rewrite(log_of(session), edit)
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    refused = raised(lambda: fresh.resume(log_of(session)))
    assert isinstance(refused, ConfigError), refused
    assert "continues isn't one Clarity writes" in str(refused)


def test_resume_refuses_a_continues_naming_an_earlier_message_s_reply(
    make_session,  # noqa: F811
    fetched_root,
    tiny_tokenizer,
):
    """A reply /continue edited answers the same message: a reply to another isn't one."""
    session, backend = make_session([" one", " two", " three"])
    earlier = session.say("Hi").turn.turn_id
    session.say("Again")
    call = continued(session, "So")["replies"][0]["call"]
    session.close()

    def edit(row: dict[str, Any]) -> None:
        if row.get("type") == "turn" and row["turn_id"] == call["turn_id"]:
            row["continues"] = earlier

    rewrite(log_of(session), edit)
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    refused = raised(lambda: fresh.resume(log_of(session)))
    assert isinstance(refused, ConfigError), refused
    assert "continues isn't one Clarity writes" in str(refused)


def test_an_export_row_names_the_reply_a_continue_edited(make_session):  # noqa: F811
    session, _ = make_session([" one", " two"])
    first = session.say("Hi")
    continued(session, "So")
    _, rows = read_export(Path(export_log(session, log_of(session))["path"]))
    assert [row.get("continues") for row in rows] == [None, first.turn.turn_id]


def test_compare_shows_the_end_of_a_long_prefill(make_session):  # noqa: F811
    from clarity_chat.cli import format_compare

    session, _ = make_session([" one", " two"])
    session.say("Hi")
    typed = "Made-up words " * 8 + "and the end"
    continued(session, typed)
    text = format_compare(Commands(session).run("compare", "", lambda e: None))
    [line] = [x for x in text.splitlines() if x.startswith("Group") and "and the end" in x]
    assert len(line) <= 72, line
    assert line.endswith('and the end"'), line


# --- the terminal


@pytest.fixture
def terminal(make_session):  # noqa: F811
    session, backend = make_session([" Hi there.", " the hill.", " the stairs."])
    output: list[str] = []
    inputs: list[str] = []
    defaults: list[str] = []

    def read(default: str) -> str:
        defaults.append(default)
        return inputs.pop(0) if inputs else ""

    loop = ChatLoop(session, "text", read=read, write=output.append)
    return loop, session, output, inputs, defaults, backend


def test_the_terminal_s_empty_continue_fills_the_input_with_the_answer(terminal):
    loop, session, output, inputs, defaults, _ = terminal
    loop.handle("Tell me a story.")
    inputs.append("He climbs")
    loop.handle("/continue")
    assert defaults == [" Hi there."]
    assert session.conversation.last_call["settings"]["prefill"]["value"] == "He climbs"
    assert "He climbs the hill." in "".join(output)


def test_the_terminal_s_cleared_continue_is_cancelled(terminal):
    loop, session, output, _, _, _ = terminal
    loop.handle("Tell me a story.")
    head = session.conversation.head
    output.clear()
    loop.handle("/continue")
    assert "".join(output) == "Continue cancelled.\n"
    assert session.conversation.head == head


def test_the_terminal_s_continue_takes_its_text_exactly_and_says_so(terminal):
    loop, session, output, _, _, _ = terminal
    loop.handle("Tell me a story.")
    assert "starts with your text" not in "".join(output)
    output.clear()
    loop.handle("/continue He climbs ")
    shown = "".join(output)
    assert session.conversation.last_call["settings"]["prefill"]["value"] == "He climbs "
    assert "He climbs  the hill." in shown
    assert "starts with your text" in shown
    assert "seed 43 (regen)" in shown


def test_a_failed_terminal_continue_is_back_in_the_input(terminal):
    loop, _, output, _, _, backend = terminal
    loop.handle("Tell me a story.")
    backend.fail_with = "server gone"
    loop.handle("/continue He climbs")
    assert loop.draft == "/continue He climbs"
    assert "Call failed: server gone" in "".join(output)
