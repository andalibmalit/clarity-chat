"""Live tests of gpt-oss-20b on the real llama-server at the pin.

Run with `uv run pytest -m gptoss -v -s` once `uv run clarity fetch gpt-oss-20b` has fetched
it. Its file is 13.8 GB, and it loads more: check that no other model is loaded and that
about 16 GB is free first. With -s it prints the memory the model measured at its start, and
how many of the emoji reply's IDs came with no chunk. Made-up messages.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from clarity_chat.backends.llama_cpp import server_binary
from clarity_chat.models import check_weights_quick, lock_entry
from clarity_chat.profiles import ConfigError, load_models, load_server_config
from clarity_chat.session import Session
from tests import contract
from tests.thinking_live import (
    Reply,
    as_streamed_and_as_the_fake_sends,
    check_split,
    memory,
    record_chunks,
    say,
)

pytestmark = pytest.mark.gptoss

REPO = Path(__file__).resolve().parents[1]
MODEL = PROFILE = "gpt-oss-20b"
# Made-up, like every message here. A character split across IDs comes with no chunk for its
# first IDs and is flagged, so this reply is asked to keep to plain ASCII: the no-flag, chunk
# and shape tests need a reply with every ID sent. The emoji test covers the split.
QUESTION = "In plain ASCII with no emoji: how can I keep cut tulips fresh for longer?"
CHANNEL, START, END, MESSAGE, RETURN = 200005, 200006, 200007, 200008, 200002


def _available() -> str | None:
    try:
        server_binary(load_server_config(REPO).llama_cpp_dir)
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError as e:
        return str(e)
    return None


if (reason := _available()) is not None:
    pytestmark = [pytest.mark.gptoss, pytest.mark.skip(reason=reason)]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    session = Session(REPO, logs_dir=tmp_path_factory.mktemp("logs"))
    yield session
    session.close()


@pytest.fixture(scope="module")
def start(session):
    conversation = session.new_conversation(PROFILE)
    assert conversation.started_server is not None, "the model didn't start a server"
    return conversation.started_server


@pytest.fixture(scope="module")
def chunks(session, start):
    return record_chunks(session)


@pytest.fixture(scope="module")
def first(session, chunks) -> Reply:
    session.new_conversation(PROFILE)
    return say(session, chunks, QUESTION)


def test_gpt_oss_s_end_tokens_and_its_memory(start, capsys):
    """The model file's end tokens are <|return|>, <|call|> and <|endoftext|>; <|end|> ends a
    message, not the reply. The memory the model measured is printed."""
    ends = {token["text"] for token in start["model_file"]["eog_tokens"]}
    assert {"<|return|>", "<|call|>"} <= ends, ends
    assert "<|end|>" not in ends, ends
    with capsys.disabled():
        print("\n" + "\n".join(memory(start)))


def test_a_gpt_oss_reply_splits_with_no_flag(first):
    """Reasoning, then an answer; the parts the session streamed are the turn's; the prompt
    holds the profile's date and reasoning effort; every check passes."""
    assert check_split(first, CHANNEL), "the reply has no reasoning"
    prompt = first.record["prompt_text"]
    assert "Current date: 2026-12-03" in prompt
    assert "Reasoning: medium" in prompt
    failed = {name: c for name, c in first.record["checks"].items() if not c["ok"]}
    assert not failed, failed
    assert first.record["checks"]["prompt_echo"]["ok"]


def test_a_gptoss_reply_s_chunks_are_as_the_fake_sends_them(session, first):
    """Each marker's ID comes with the marker's text, and the end token's with none."""
    streamed, fake = as_streamed_and_as_the_fake_sends(session, first)
    ids, texts = streamed
    sent = dict(zip(ids, texts, strict=True))
    assert sent[CHANNEL] == "<|channel|>" and sent[MESSAGE] == "<|message|>"
    assert sent[END] == "<|end|>" and sent[START] == "<|start|>"
    assert ids[-1] == RETURN and texts[-1] == ""
    assert streamed == fake


def test_a_gpt_oss_call_record_keeps_its_shape(session, first):
    """The record's fields, as fixtures/backend_shapes.json keeps them for gpt-oss."""
    ends = [token["id"] for token in session.backend.server_record["model_file"]["eog_tokens"]]
    pieces = [first.parts.get("reasoning", ""), first.parts.get("answer", "")]
    contract.check_or_write(
        "llama.cpp gpt-oss", {"eos": contract.shape(first.record, pieces, ends)}
    )


def test_the_same_seed_repeats_a_replay_is_identical_and_the_next_prompt(session, chunks, first):
    """The same message on a new chat gives the same IDs, and its replay is Identical. The
    next message's prompt holds the answer, closed by <|end|> as the template writes an
    earlier reply, and not the reasoning."""
    session.new_conversation(PROFILE)
    again = say(session, chunks, QUESTION)
    assert again.record["output_ids"] == first.record["output_ids"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    assert first.reasoning is not None
    after = say(session, chunks, "Which of those matters most?").record
    assert f"<|message|>{first.answer}<|end|>" in after["prompt_text"]
    assert first.reasoning not in after["prompt_text"]
    assert RETURN not in after["prompt_ids"]
    assert END in after["prompt_ids"]


def test_an_emoji_answer_is_whole_in_the_answer_and_the_next_prompt(session, chunks, capsys):
    """The flamingo emoji is three tokens; llama-server sends the first two with no chunk and
    the third with the whole character, so the record's IDs miss two and say so."""
    assert len(session.tokenizer.encode("🦩")) > 1
    session.new_conversation(PROFILE)
    reply = say(session, chunks, "Reply with only the flamingo emoji, nothing else.")
    with capsys.disabled():
        print(f"\nemoji reply: {reply.missing} of {reply.record['tokens_predicted']} IDs missing")
    assert "🦩" in reply.answer, reply.record["output_text"]
    assert any("🦩" in text for text, _ in reply.chunks)
    assert reply.missing > 0
    assert reply.record["flags"] == ["incomplete_output_ids"]
    after = say(session, chunks, "Thanks.").record
    assert f"<|message|>{reply.answer}<|end|>" in after["prompt_text"]


def test_a_lower_reasoning_effort_changes_one_line_of_the_prompt(session, chunks, first, tmp_path):
    folder = tmp_path / "profiles"
    folder.mkdir()
    text = (REPO / "profiles" / f"{PROFILE}.toml").read_text(encoding="utf-8")
    low = text.replace('reasoning_effort = "medium"', 'reasoning_effort = "low"')
    assert low != text
    path = folder / "gpt-oss-low.toml"
    path.write_text(low, encoding="utf-8")
    session.new_conversation(str(path))
    session.set_setting("max_tokens", "16")
    prompt = say(session, chunks, QUESTION).record["prompt_text"]
    before = first.record["prompt_text"].splitlines()
    differ = [(a, b) for a, b in zip(before, prompt.splitlines(), strict=True) if a != b]
    assert differ == [("Reasoning: medium", "Reasoning: low")]


def test_a_plain_prefill_isn_t_placed_and_a_channel_header_places_it(session):
    """A reply starts with a channel header, so plain text right after `<|start|>assistant`
    is neither reasoning nor answer: the call's `prefill_placed` check fails. A prefill that
    starts with the final channel's header places the rest in the answer."""
    session.new_conversation(PROFILE)
    session.set_setting("max_tokens", "16")
    session.set_setting("prefill", "Sure,")
    plain = session.say(QUESTION).record
    assert plain["prompt_text"].endswith("<|start|>assistant" + "Sure,")
    assert [p["kind"] for p in plain["prefill_parts"]] == ["other"]
    assert plain["checks"]["prefill_placed"]["ok"] is False
    assert "check_failed:prefill_placed" in plain["flags"], plain["flags"]
    session.new_conversation(PROFILE)
    session.set_setting("max_tokens", "16")
    session.set_setting("prefill", "<|channel|>final<|message|>Sure,")
    outcome = session.say(QUESTION)
    record, turn = outcome.record, outcome.turn
    assert turn is not None
    assert [p["kind"] for p in record["prefill_parts"]] == ["marker", "answer"]
    assert record["checks"]["prefill_placed"]["ok"] is True
    # The header is control-token text you typed, so the call says so.
    assert "special_tokens_in_content" in record["flags"], record["flags"]
    assert turn.reasoning is None
    assert turn.text.startswith("Sure,")
    replayed = session.replay_current()
    assert replayed["identical"], replayed


def test_continue_on_a_gpt_oss_reply_keeps_its_reasoning(session, chunks):
    """/continue on a reply with reasoning: the new call's prefill is the reply up to its
    answer (the analysis channel and the final channel's header), then the edit."""
    session.new_conversation(PROFILE)
    first = say(session, chunks, QUESTION)
    assert first.reasoning, "the reply didn't reason"
    edited = session.continue_reply("To keep them fresh")
    record, turn = edited.record, edited.turn
    assert turn is not None
    kinds = [p["kind"] for p in record["prefill_parts"]]
    assert "reasoning" in kinds and kinds[-1] == "answer", kinds
    assert record["flags"] == [], record["flags"]
    assert turn.reasoning == first.reasoning
    assert turn.text.startswith("To keep them fresh")
    replayed = session.replay_current()
    assert replayed["identical"], replayed
