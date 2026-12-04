"""Live tests of Gemma 4 E4B with thinking on, on the real llama-server at the pin.

Run with `uv run pytest -m gemma -v -s` once setup has fetched `gemma-4-e4b` (about 6 GB
loaded). Gemma 4 may answer without thinking even with thinking on, so the thinking test
sends three questions that need working out, checks each reply by whether it opened a
channel, and prints how many did. Made-up messages.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from clarity_chat.backends.llama_cpp import server_binary
from clarity_chat.models import check_weights_quick, lock_entry
from clarity_chat.profiles import ConfigError, load_models, load_server_config
from clarity_chat.session import Session
from tests.thinking_live import (
    Reply,
    as_streamed_and_as_the_fake_sends,
    check_split,
    record_chunks,
    say,
)

pytestmark = pytest.mark.gemma

REPO = Path(__file__).resolve().parents[1]
MODEL, THINKING, PLAIN = "gemma-4-e4b", "gemma-4-e4b-think", "gemma-4-e4b"
OPEN, CLOSE = 100, 101  # <|channel> and <channel|>
QUESTIONS = (  # made-up, and each needs working out
    "A train leaves at 9:40 and the trip takes 2 hours and 35 minutes. When does it arrive?",
    "If three pencils cost 45 cents, how much do eleven pencils cost?",
    "I have 7 apples, give 3 away, then buy twice as many as I have left. How many now?",
)


def _available() -> str | None:
    try:
        server_binary(load_server_config(REPO).llama_cpp_dir)
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError as e:
        return str(e)
    return None


if (reason := _available()) is not None:
    pytestmark = [pytest.mark.gemma, pytest.mark.skip(reason=reason)]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    session = Session(REPO, logs_dir=tmp_path_factory.mktemp("logs"))
    session.new_conversation(THINKING)
    yield session
    session.close()


@pytest.fixture(scope="module")
def chunks(session):
    return record_chunks(session)


@pytest.fixture(scope="module")
def replies(session, chunks) -> list[Reply]:
    """Each question on a chat of its own, thinking on."""
    out = []
    for question in QUESTIONS:
        session.new_conversation(THINKING)
        out.append(say(session, chunks, question))
    return out


def test_gemma_with_thinking_on_splits_each_reply_by_its_channel(replies, capsys):
    """The prompt asks the model to think; each reply that opens a channel splits into
    reasoning and an answer, and one that doesn't has no reasoning, with nothing flagged.
    The parts the session streamed are the turn's."""
    for reply in replies:
        assert "<|think|>" in reply.record["prompt_text"]
    reasoned = [check_split(reply, OPEN) for reply in replies]
    with capsys.disabled():
        print(f"\n{sum(reasoned)} of {len(replies)} replies thought")
    assert any(reasoned), "no reply thought"


def test_a_gemma_reply_s_chunks_are_as_the_fake_sends_them(session, replies):
    """The channel's two tokens come as their text, and the end token as none."""
    compared = [r for r in replies if OPEN in r.record["output_ids"] and r.missing == 0]
    assert compared, "no reply thought with every ID sent"
    for reply in compared:
        streamed, fake = as_streamed_and_as_the_fake_sends(session, reply)
        ids, texts = streamed
        sent = dict(zip(ids, texts, strict=True))
        assert sent[OPEN] == "<|channel>" and sent[CLOSE] == "<channel|>"
        assert texts[-1] == "", (ids[-1], texts[-1])
        assert streamed == fake


def test_gemma_with_thinking_off_doesn_t_ask_it_to_think(session, chunks):
    """As the gate checks the shipped profile: the prompt ends at the model's turn with no
    <|think|>, and the reply has no reasoning."""
    session.new_conversation(PLAIN)
    reply = say(session, chunks, QUESTIONS[0])
    assert reply.record["prompt_text"].endswith("<|turn>model\n")
    assert "<|think|>" not in reply.record["prompt_text"]
    assert check_split(reply, OPEN) is False


def test_gemma_thinking_repeats_replays_and_sends_the_answer_alone(session, chunks, replies):
    """The first question that thought, on a new chat: the same IDs, a replay Identical, and
    the next message's prompt holds the answer and not the reasoning."""
    thought = next((i for i, r in enumerate(replies) if r.reasoning is not None), None)
    assert thought is not None, "no reply thought"
    session.new_conversation(THINKING)
    again = say(session, chunks, QUESTIONS[thought])
    first = replies[thought]
    assert again.record["output_ids"] == first.record["output_ids"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    assert first.reasoning is not None
    after = say(session, chunks, "Show the sum another way.").record
    assert first.answer.strip() in after["prompt_text"]
    assert first.reasoning.strip() not in after["prompt_text"]
