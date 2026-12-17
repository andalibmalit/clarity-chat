"""Qwen3 8B and Qwen3 8B Base on both backends (opt-in: `uv run pytest -m qwen -v -s`).

Needs both models fetched (`clarity fetch qwen3-8b`, `clarity fetch qwen3-8b-base`), the
built llama-server, and the `hf` extra for the Transformers tests. Each model is about 16 GB
and only one is loaded at a time: check that no other model is loaded and that about 20 GB is
free first. With -s each test prints the memory the model took.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from clarity_chat.session import Session
from tests.test_hf import checks_ok, make_and_steer, steered
from tests.test_live import steering_project
from tests.test_llama import copy, need
from tests.thinking_live import (
    as_streamed_and_as_the_fake_sends,
    check_split,
    keeps_its_shape,
    memory,
    record_chunks,
    repeats_replays_and_leaves_out_its_reasoning,
    say,
)

pytestmark = pytest.mark.qwen

REPO = Path(__file__).resolve().parents[1]
INSTRUCT, BASE = "qwen3-8b", "qwen3-8b-base"
THINK, END_THINK = 151667, 151668  # <think> and </think>, one token each in Qwen3's vocabulary
MESSAGE = "Describe a quiet harbour in two sentences."  # made-up, like every message here
# A question whose whole reply, reasoning and answer, ran 140 tokens on Transformers and 170
# on llama.cpp at the thinking profiles' settings (2026-12-06): their 4,096 leaves room for
# a reasoning many times as long. The profiles sample, as the model card says: greedy
# decoding with thinking on can repeat itself without end.
THINKING_MESSAGE = "What is 17 plus 25? Answer in one short sentence."
# A question whose reasoning reached the 4,096-token limit on both backends at the same
# settings, for timing a long stream.
LONG_MESSAGE = (
    "Three friends split a bill of 47 dollars plus a 15 percent tip equally. "
    "How much does each pay?"
)
PROFILES = {  # each model's Transformers profile and its llama.cpp twin
    INSTRUCT: ("qwen3-8b", "qwen3-8b-llamacpp"),
    BASE: ("qwen3-8b-base", "qwen3-8b-base-llamacpp"),
}
THINKING = {"transformers": "qwen3-8b-think", "llama.cpp": "qwen3-8b-think-llamacpp"}


def printed(session: Session, capsys) -> None:
    """The memory the running model took: the start record's figures on llama.cpp, MPS's
    allocation on Transformers."""
    lines = []
    backend = session.backend
    if backend is not None and backend.name == "transformers":
        import torch

        gb = 1e9
        lines.append(
            f"MPS: {torch.mps.current_allocated_memory() / gb:.2f} GB allocated, "
            f"{torch.mps.driver_allocated_memory() / gb:.2f} GB by the driver"
        )
    elif session.conversation is not None and session.conversation.started_server:
        lines += memory(session.conversation.started_server)
    with capsys.disabled():
        print("\n" + "\n".join(lines))


@pytest.mark.parametrize("model", [INSTRUCT, BASE])
def test_both_backends_get_the_same_prompt_ids_and_every_check_passes(tmp_path, capsys, model):
    """Each model's two profiles send the same message: the same prompt IDs on both backends,
    and every check passes, the echo check included. On Instruct, thinking off ends the
    prompt with <think>, newlines, </think> and newlines, and the reply holds no think
    block. On Base the message is the whole prompt, a document the model continues, and
    each call replays in a new session."""
    need(model)
    need(model, "transformers")
    session = Session(REPO, logs_dir=tmp_path / "logs")
    records, logs = {}, {}
    try:
        for name in PROFILES[model]:
            backend = "transformers" if name == PROFILES[model][0] else "llama.cpp"
            conversation = session.new_conversation(copy(tmp_path, name, backend, max_tokens="64"))
            records[backend] = session.say(MESSAGE).record
            logs[backend] = conversation.log.path
            checks_ok(records[backend])
            printed(session, capsys)
    finally:
        session.close()
    llama, hf = records["llama.cpp"], records["transformers"]
    assert llama["prompt_ids"] == hf["prompt_ids"]
    if model == INSTRUCT:
        ids = llama["prompt_ids"]
        assert llama["prompt_text"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        opened = len(ids) - 1 - ids[::-1].index(THINK)
        closed = ids.index(END_THINK, opened)
        assert opened < closed - 1 < len(ids) - 2, ids[opened:]  # newlines between and after
        for record in records.values():
            assert THINK not in record["output_ids"] and END_THINK not in record["output_ids"]
            assert "<think>" not in record["output_text"]
    else:
        assert llama["prompt_text"] == hf["prompt_text"] == MESSAGE
        replaying = Session(REPO, logs_dir=tmp_path / "replay")
        try:
            for backend, record in records.items():
                replayed = replaying.replay(logs[backend], record["call_id"])
                assert replayed["identical"], (backend, replayed)
        finally:
            replaying.close()


def test_qwen3_on_transformers_repeats_and_replays(tmp_path, capsys):
    """The thinking-off profile on MPS: the same seed gives the same reply, and a replay
    after a reload is Identical."""
    need(INSTRUCT, "transformers")
    session = Session(REPO, logs_dir=tmp_path / "chat")
    try:
        records = []
        for _ in range(2):
            session.new_conversation(copy(tmp_path, "qwen3-8b", "transformers", max_tokens="64"))
            records.append(session.say(MESSAGE).record)
        printed(session, capsys)
        assert session.conversation is not None
        log = session.conversation.log.path
    finally:
        session.close()
    first, second = records
    checks_ok(first)
    assert first["settings"]["seed"]["value"] == 42
    assert second["output_ids"] == first["output_ids"]
    other = Session(REPO, logs_dir=tmp_path / "replay")
    try:
        replayed = other.replay(log, second["call_id"])
    finally:
        other.close()
    assert replayed["identical"], replayed


def test_a_vector_made_on_transformers_steers_both_backends(tmp_path, capsys):
    """tests/test_hf.py's make on Qwen3 8B, then its snippet (the middle block, scale 1.0)
    on the llama.cpp twin: the steering checks pass, the reply differs from scale 0 at the
    same seed, and the steered call replays Identical after its server has stopped."""
    need(INSTRUCT, "transformers")
    need(INSTRUCT)
    root = steering_project(tmp_path)
    record = make_and_steer(root, tmp_path, capsys, "qwen3-8b", MESSAGE, max_tokens="48")
    assert record["vector"]["model_hint"] == "qwen3"
    middle = (len(record["vector"]["blocks"]) + 1) // 2
    folder = tmp_path / "llamacpp"
    folder.mkdir()
    vector = record["vector"]
    name = steered(
        folder, "qwen3-8b-llamacpp", vector["file"], vector["sha256"], "1.0",
        backend="llama.cpp", max_tokens="48",
    )  # fmt: skip
    path = Path(name)
    text = path.read_text(encoding="utf-8")
    path.write_text(text + f"layers = [{middle}]\n", encoding="utf-8")
    session = Session(root, logs_dir=tmp_path / "steer")
    try:
        session.new_conversation(name)
        steered_record = session.say(MESSAGE).record
        printed(session, capsys)
        checks_ok(steered_record)
        assert steered_record["checks"]["steering_start"]["ok"]
        assert steered_record["request"]["steering"]["layers"] == [middle]
        assert session.conversation is not None
        log = session.conversation.log.path
        session.new_conversation(name)
        session.set_setting("steering_scale", "0")
        plain = session.say(MESSAGE).record
    finally:
        session.close()
    assert steered_record["output_ids"] != plain["output_ids"]
    other = Session(root, logs_dir=tmp_path / "replay")
    try:
        replayed = other.replay(log, steered_record["call_id"])
    finally:
        other.close()
    assert replayed["identical"], replayed


@pytest.mark.parametrize("backend", ["llama.cpp", "transformers"])
def test_qwen3_with_thinking_on_splits_its_reply_at_its_tags(tmp_path, capsys, backend):
    """With thinking on, as the shipped profile has it, the reply opens its own block:
    `<think>` and its newline, then the reasoning, then `</think>` and its newlines, then
    the answer. The parts the session streamed are the turn's, and nothing is flagged."""
    need(INSTRUCT, backend)
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation(THINKING[backend])
        chunks = record_chunks(session) if backend == "llama.cpp" else []
        reply = say(session, chunks, THINKING_MESSAGE)
        printed(session, capsys)
    finally:
        session.close()
    assert reply.record["thinking_format"] == "think_tags"
    assert check_split(reply, THINK), "the reply didn't reason"
    ids, spans = reply.record["output_ids"], reply.record["output_spans"]
    assert spans[0]["kind"] == "marker" and ids[slice(*spans[0]["tokens"])][0] == THINK
    closing = next(s for s in spans[2:] if s["kind"] == "marker")
    assert closing["text"].startswith("</think>")
    assert ids[closing["tokens"][0]] == END_THINK
    if backend == "llama.cpp":
        streamed, fake = as_streamed_and_as_the_fake_sends(session, reply)
        sent = dict(zip(*streamed, strict=True))
        assert sent[THINK] == "<think>" and sent[END_THINK] == "</think>"
        assert streamed[1][-1] == "", (streamed[0][-1], streamed[1][-1])
        assert streamed == fake


@pytest.mark.parametrize("backend", ["llama.cpp", "transformers"])
def test_qwen3_with_thinking_on_repeats_replays_and_leaves_its_reasoning_out(
    tmp_path, capsys, backend
):
    """The shipped thinking profile: the reply's record keeps the shape every think-tags
    reply has on its backend, the same seed gives the same reply, its replay is Identical,
    and the next prompt holds the answer with no think block."""
    need(INSTRUCT, backend)
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation(THINKING[backend])
        chunks = record_chunks(session)
        first = say(session, chunks, THINKING_MESSAGE)
        printed(session, capsys)
        assert check_split(first, THINK), "the reply didn't reason"
        after = repeats_replays_and_leaves_out_its_reasoning(
            session, chunks, THINKING[backend], THINKING_MESSAGE, first
        )
        assert THINK not in after["prompt_ids"] and END_THINK not in after["prompt_ids"]
        keeps_its_shape(session, first)
    finally:
        session.close()


def test_qwen3_s_transformers_stream_keeps_its_speed_through_a_long_reasoning(tmp_path, capsys):
    """The Transformers stream decodes a growing run of IDs for each piece it sends. On a
    reasoning of about 4,000 tokens it still decodes at least half as fast as on a short
    reply. It prints each reply's tokens, seconds and tokens per second."""
    need(INSTRUCT, "transformers")
    session = Session(REPO, logs_dir=tmp_path / "logs")
    rates = {}
    lines = []
    try:
        for label, message in (("short", THINKING_MESSAGE), ("long", LONG_MESSAGE)):
            session.new_conversation(THINKING["transformers"])
            # Streamed, as a chat streams: the long reply may end in its reasoning, with no
            # turn, so only the record is read.
            timings = session.say(message, on_text=lambda piece, part: None).record["timings"]
            n, seconds = timings["predicted_n"], timings["predicted_ms"] / 1000
            rates[label] = n / seconds
            lines.append(f"{label}: {n:,} tokens in {seconds:,.1f} s, {rates[label]:.2f} tok/s")
            if label == "long":
                assert n > 3000, f"the long reply ran {n} tokens: time another question"
    finally:
        session.close()
    with capsys.disabled():
        print("\nqwen3-8b-think's stream on Transformers:\n" + "\n".join(lines))
    assert rates["long"] >= rates["short"] / 2, rates


def test_tracking_changes_no_output_on_qwen3_on_transformers(tmp_path):
    """tests/test_hf.py's no-change test on the thinking-off profile on MPS, with a random
    vector tracked at blocks 10 and 20: each way a reply ends, the same output_ids and
    log-probabilities, and checks.track passes."""
    from tests.test_hf import check_tracking_changes_nothing, project, tracking_a_random_vector

    need(INSTRUCT, "transformers")
    root = project(tmp_path)
    folder = tmp_path / "profiles"
    folder.mkdir()
    plain = copy(folder, "qwen3-8b", "transformers")
    tracked = tracking_a_random_vector(root, plain, INSTRUCT, [10, 20])
    check_tracking_changes_nothing(root, tmp_path, plain, tracked, [["10", "20"]])


def test_the_try_renders_a_new_message_as_a_chat_s_first_turn_on_qwen3(tmp_path):
    """The try's token IDs for a new message are a first turn's prompt_ids on the
    thinking-off profile, with each side's system message."""
    from tests.test_hf import check_the_try_renders_as_a_chat, project

    need(INSTRUCT, "transformers")
    folder = tmp_path / "profiles"
    folder.mkdir()
    check_the_try_renders_as_a_chat(
        project(tmp_path),
        tmp_path,
        lambda **extra: copy(folder, "qwen3-8b", "transformers", **extra),
    )


@pytest.mark.parametrize("backend", ["llama.cpp", "transformers"])
def test_where_a_prefill_lands_on_qwen3_and_continue_keeps_its_reasoning(tmp_path, backend):
    """Thinking off: the template has written an empty think block, so a plain prefill
    starts the answer. Thinking on: a plain prefill starts the answer too, and the model
    then skips its reasoning; `<think>` and a line break start the reasoning instead.
    /continue on a reply with reasoning keeps that reasoning and starts the answer with the
    edit. Each call is checked and the last replays identical."""
    need(INSTRUCT, backend)
    plain, thinking = PROFILES[INSTRUCT][backend == "llama.cpp"], THINKING[backend]
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation(plain)
        session.set_setting("prefill", "Sure,")
        off = session.say(MESSAGE)
        session.new_conversation(thinking)
        session.set_setting("prefill", "Sure,")
        on = session.say(THINKING_MESSAGE)
        session.set_setting("prefill", '"<think>\\n"')
        opened = session.say(THINKING_MESSAGE)
        session.new_conversation(thinking)
        first = session.say(THINKING_MESSAGE)
        edited = session.continue_reply("The answer is")
        replayed = session.replay_current()
    finally:
        session.close()
    assert off.record["prompt_text"].endswith("<think>\n\n</think>\n\nSure,")
    assert on.record["prompt_text"].endswith("<|im_start|>assistant\nSure,")
    for outcome in (off, on):
        assert outcome.turn is not None
        assert [p["kind"] for p in outcome.record["prefill_parts"]] == ["answer"]
        assert outcome.record["flags"] == [], outcome.record["flags"]
        checks_ok(outcome.record)
        assert outcome.turn.reasoning is None, outcome.turn.reasoning[:300]
        assert outcome.turn.text.startswith("Sure,")
    assert opened.turn is not None
    assert [p["kind"] for p in opened.record["prefill_parts"]] == ["marker"]
    # `<think>` is control-token text you typed, so the call says so.
    assert opened.record["flags"] == ["special_tokens_in_content"], opened.record["flags"]
    assert opened.turn.reasoning and opened.turn.reasoning.strip()
    assert first.turn is not None and first.turn.reasoning, "the reply didn't reason"
    assert edited.turn is not None
    kinds = [p["kind"] for p in edited.record["prefill_parts"]]
    assert kinds[0] == "marker" and "reasoning" in kinds and kinds[-1] == "answer", kinds
    assert edited.record["flags"] == [], edited.record["flags"]
    checks_ok(edited.record)
    assert edited.turn.reasoning == first.turn.reasoning
    assert edited.turn.text.startswith("The answer is")
    assert replayed["identical"], replayed
