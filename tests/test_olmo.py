"""OLMo 3 Instruct and Base through the managed llama-server (opt-in: `pytest -m olmo`).

Needs both models fetched (`clarity fetch olmo-3-7b-instruct`, `clarity fetch olmo-3-7b-base`).
Only one 7B model is loaded at a time: switching profiles stops the old server first.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from clarity_chat.models import check_weights_quick, lock_entry, source_weights
from clarity_chat.profiles import ConfigError, load_models
from clarity_chat.session import Session

REPO = Path(__file__).resolve().parents[1]
INSTRUCT, BASE = "olmo-3-7b-instruct", "olmo-3-7b-base"
# generation_config.json's eos_token_id. OLMo 3's template ends the last assistant message with
# eos_token, <|endoftext|> (100257), and the model does the same: both <|im_end|> (100265) and
# <|endoftext|> are its declared end tokens.
END_TOKENS = {100265, 100257}
THINK, THINK_PROFILE = "olmo-3-7b-think", "olmo-3-7b-think-llamacpp"
CLOSING = [524, 27963, 1363]  # `</`, `think`, `>` and two newlines: OLMo 3's closing tag

pytestmark = pytest.mark.olmo


def _missing() -> str | None:
    try:
        models = load_models(REPO)
        for name in (INSTRUCT, BASE):
            check_weights_quick(REPO, lock_entry(REPO, models[name]))
    except ConfigError as e:
        return str(e)
    return None


if (reason := _missing()) is not None:
    pytestmark = [pytest.mark.olmo, pytest.mark.skip(reason=reason)]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    session = Session(REPO, logs_dir=tmp_path_factory.mktemp("logs"))
    yield session
    session.close()


def checks_ok(record: dict) -> None:
    failed = {name: check for name, check in record["checks"].items() if not check["ok"]}
    assert not failed, failed


@pytest.mark.parametrize(
    ("profile", "n_prompt"), [("olmo-3-7b-chat", 37), ("olmo-3-7b-chat-blank", 15)]
)
def test_instruct_chat_reply_ends_with_an_end_token(session, profile, n_prompt):
    session.new_conversation(profile)
    record = session.say("hi").record
    checks_ok(record)
    assert record["n_prompt_client"] == n_prompt
    assert record["stop_type"] == "eos", record["output_text"]
    assert record["output_ids"][-1] in END_TOKENS


def test_same_seed_same_server_gives_identical_output_ids(session):
    session.new_conversation("olmo-3-7b-chat-blank")
    first = session.say("Name three rivers.").record
    session.new_conversation("olmo-3-7b-chat-blank")
    second = session.say("Name three rivers.").record
    assert first["prompt_ids"] == second["prompt_ids"]
    assert first["output_ids"] == second["output_ids"]
    assert first["stop_type"] == second["stop_type"]


def test_replay_after_a_long_call_and_after_a_restart(session):
    """The long call wraps OLMo's sliding-window KV ring (4608 cells) during prefill."""
    session.new_conversation("olmo-3-7b-chat-blank")
    first = session.say("Name three rivers.").record
    ids, stop = first["prompt_ids"], first["stop"]
    settings = {name: s["value"] for name, s in first["settings"].items()}
    assert session.tokenizer is not None
    long_ids = session.tokenizer.encode(" word" * 6000)[:5000]
    assert len(long_ids) == 5000
    backend = session.backend
    backend.complete(long_ids, {**settings, "max_tokens": 1}, [])
    assert backend.complete(ids, settings, stop).token_ids == first["output_ids"]
    assert session.model is not None
    backend.close()
    backend.start(session.model, check_weights_quick(REPO, session.model_lock), backend.n_ctx)
    assert backend.complete(ids, settings, stop).token_ids == first["output_ids"]


def test_raw_text_mode_on_the_instruct_model(session):
    session.new_conversation("olmo-3-7b-instruct-text")
    record = session.say("Hello, who are you?").record
    checks_ok(record)
    assert record["prompt_text"] == "User: Hello, who are you?\nAssistant:"
    if record["stop_type"] == "word":
        assert "\nUser:" not in record["output_text"]


def on_transformers(folder: Path, base: str, max_tokens: int | None = None) -> str:
    """A copy of profiles/<base>.toml on the Transformers backend. Skips without the `hf`
    extra or the model's official weights. Used through the module's session, so switching
    to it stops llama-server first: only one 7B model is in memory."""
    pytest.importorskip("torch")
    text = (REPO / "profiles" / f"{base}.toml").read_text(encoding="utf-8")
    model = INSTRUCT if INSTRUCT in text else BASE
    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[model]))
    except ConfigError as e:
        pytest.skip(str(e))
    text = text.replace('backend = "llama.cpp"', 'backend = "transformers"')
    if max_tokens is not None:
        text = re.sub(r"(?m)^max_tokens = \d+$", f"max_tokens = {max_tokens}", text)
    path = folder / f"{base}-transformers.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("profile", "llama_cpp", "transformers"),
    [
        ("olmo-3-7b-instruct-text", [100257, 100265], [100257, 100265]),
        # The base model's generation_config.json lists no end token, so Transformers takes the
        # tokenizer's, <|endoftext|>; llama.cpp also finds <|im_end|> by name.
        ("olmo-3-7b-base", [100257, 100265], [100257]),
    ],
)
def test_each_backend_stops_on_its_own_end_tokens(
    session, tmp_path, profile, llama_cpp, transformers
):
    from clarity_chat.replay import facts_from_call

    found = {}
    for name in (profile, on_transformers(tmp_path, profile)):
        session.new_conversation(name)
        server = session.backend.server_record
        found[server["backend"]] = facts_from_call({"model": {}}, server)["end_tokens"]
    assert found == {"llama.cpp": llama_cpp, "transformers": transformers}


def test_the_base_profiles_send_the_same_document_on_both_backends_and_replay(session):
    """olmo-3-7b-base and its Transformers twin continue the same text: it's the whole
    prompt, the same IDs on both backends, and every check passes. The base model's
    generation_config.json lists no end token, so Transformers takes the tokenizer's. Each
    call replays after its model is unloaded, so it loads again."""
    pytest.importorskip("torch")
    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[BASE]))
    except ConfigError as e:
        pytest.skip(str(e))
    document = "The lighthouse keeper opened the logbook and wrote"
    records, logs = {}, {}
    for name in ("olmo-3-7b-base", "olmo-3-7b-base-transformers"):
        conversation = session.new_conversation(name)
        session.set_setting("max_tokens", "64")
        record = session.say(document).record
        checks_ok(record)
        assert record["prompt_text"] == document, name
        backend = record["backend"]["backend"]
        records[backend], logs[backend] = record, conversation.log.path
    assert session.backend.server_record["eos_token_id_from"].startswith("tokenizer")
    assert records["llama.cpp"]["prompt_ids"] == records["transformers"]["prompt_ids"]
    session.backend.close()
    for backend, record in records.items():
        replayed = session.replay(logs[backend], record["call_id"])
        assert replayed["identical"], (backend, replayed)


def test_logprobs_change_no_output_on_transformers(session, tmp_path):
    """On MPS, asking generate for its logits changes how the cache is cropped each step,
    and OLMo 3 has sliding-window layers; SmolLM2 and the CPU take neither path."""
    records = {}
    for n in (0, 5):
        name = on_transformers(tmp_path, "olmo-3-7b-chat-blank", max_tokens=64)
        with open(name, "a", encoding="utf-8") as f:
            f.write(f"logprobs = {n}\n")  # [settings] is the file's last table
        session.new_conversation(name)
        records[n] = session.say("Name three rivers.").record
        checks_ok(records[n])
    assert records[0]["output_ids"] == records[5]["output_ids"]
    assert len(records[5]["logprobs"]["tokens"]) == len(records[5]["output_ids"])
    # The recompute check's own loop on the same loaded model: gap 0 on the model and
    # device the experiments use, not only on SmolLM2.
    from clarity_chat.recompute import measure

    measured = measure(records[5], session.backend.model, "transformers")["measured"]
    assert measured is not None
    assert (measured["largest_gap"], measured["top_changed"]) == (0.0, 0), measured


def test_switching_models_restarts_the_server(session):
    session.new_conversation("olmo-3-7b-instruct-text")
    instruct_path = session.backend.server_record["props"]["model_path"]
    session.new_conversation("olmo-3-7b-base")
    base_path = session.backend.server_record["props"]["model_path"]
    assert instruct_path.endswith(f"{INSTRUCT}-bf16.gguf")
    assert base_path.endswith(f"{BASE}-bf16.gguf")


def test_steering_olmo_3_instruct_on_mps(session, tmp_path):
    """The four steering checks of tests/test_hf.py on the model the experiments use, with a
    random direction the test writes across blocks 10 to 20. Loads about 15 GB at a time:
    the module's session, which may hold a 7B model in llama-server, closes first, and each
    session here closes before the next starts."""
    import numpy as np

    session.close()  # a later test that needs it starts its model again

    from tests.test_hf import check_steering, project, steered, write_vector

    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[INSTRUCT]))
    except ConfigError as e:
        pytest.skip(str(e))
    root = project(tmp_path)
    rng = np.random.default_rng(0)
    blocks = {}
    for n in range(10, 21):
        v = rng.standard_normal(4096).astype(np.float32)
        blocks[n] = v / np.linalg.norm(v)
    vectors = root / "local" / "vectors"
    zero_sha = write_vector(vectors / "zero.gguf", {n: v * 0 for n, v in blocks.items()}, "olmo3")
    real_sha = write_vector(vectors / "random.gguf", blocks, "olmo3")
    folder = tmp_path / "profiles"
    folder.mkdir()
    short = {"max_tokens": "48"}
    zero = steered(folder, "olmo-3-7b-chat", "local/vectors/zero.gguf", zero_sha, "8.0", **short)
    real = steered(folder, "olmo-3-7b-chat", "local/vectors/random.gguf", real_sha, "8.0", **short)
    check_steering(root, tmp_path, zero, real, "Describe a quiet harbour in two sentences.")


def test_making_a_vector_on_olmo_3_instruct_on_mps(session, tmp_path, capsys):
    """tests/test_hf.py's make on the model the experiments use, timed: twice on MPS, then
    the snippet (block 16, scale 1.0) steers a chat that differs from unsteered at seed 42
    and replays identically. Loads about 15 GB: the module's session closes first."""
    session.close()  # a later test that needs it starts its model again

    from tests.test_hf import make_and_steer, project

    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[INSTRUCT]))
    except ConfigError as e:
        pytest.skip(str(e))
    message = "Describe a quiet harbour in two sentences."
    make_and_steer(project(tmp_path), tmp_path, capsys, "olmo-3-7b-chat", message, max_tokens="48")


def test_steering_olmo_3_instruct_on_llama_cpp(session, tmp_path):
    """The steering live checks (test_live.check_steering_on_llama_cpp) on OLMo 3 7B Instruct
    on llama.cpp, with the random direction across blocks 10 to 20 that the Transformers test
    above writes. The module's session closes first, so only one model is loaded."""
    import numpy as np

    from tests.test_hf import steered, write_vector
    from tests.test_live import check_steering_on_llama_cpp, steering_project

    session.close()  # a later test that needs it starts its model again
    root = steering_project(tmp_path)
    rng = np.random.default_rng(0)
    blocks = {}
    for n in range(10, 21):
        v = rng.standard_normal(4096).astype(np.float32)
        blocks[n] = v / np.linalg.norm(v)
    vectors = root / "local" / "vectors"
    zero_sha = write_vector(vectors / "zero.gguf", {n: v * 0 for n, v in blocks.items()}, "olmo3")
    real_sha = write_vector(vectors / "random.gguf", blocks, "olmo3")
    folder = tmp_path / "profiles"
    folder.mkdir()
    short = {"backend": "llama.cpp", "max_tokens": "48"}
    base = "olmo-3-7b-chat"
    zero = steered(folder, base, "local/vectors/zero.gguf", zero_sha, "8.0", **short)
    real = steered(folder, base, "local/vectors/random.gguf", real_sha, "8.0", **short)
    message = "Describe a quiet harbour in two sentences."
    check_steering_on_llama_cpp(root, tmp_path / "logs", zero, real, message)


@pytest.mark.parametrize(
    "name",
    [
        "olmo-3-7b-chat-transformers",
        "olmo-3-7b-instruct-text-transformers",
        "olmo-3-7b-base-transformers",
    ],
)
def test_each_olmo_3_transformers_profile_repeats_and_replays(session, tmp_path, name):
    """Once per weights and mode: Instruct in chat and in plain text, and Base. The module's
    session closes first, so only one model is loaded."""
    from tests.test_hf import repeats_and_replays

    session.close()
    model = BASE if name.startswith("5-") else INSTRUCT
    pytest.importorskip("torch")
    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[model]))
    except ConfigError as e:
        pytest.skip(str(e))
    record = repeats_and_replays(tmp_path, name, "Describe a quiet harbour in two sentences.")
    assert record["backend"]["backend"] == "transformers"


def test_olmo_3_think_s_reply_starts_in_reasoning_and_its_chunks_are_as_the_fake_sends(
    session, tmp_path, capsys
):
    """Its prompt ends inside an open `<think>`, so the reply starts in its reasoning. The
    closing tag comes as `</`, `think` and `>` with the newlines after it, all three the
    marker, and the answer starts at the next token. The parts the session streamed are the
    turn's, and each ID's text is as the fake sends it. It prints the memory its start took,
    at the profile's context."""
    from tests.thinking_live import as_streamed_and_as_the_fake_sends, memory, record_chunks, say

    try:
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[THINK]))
    except ConfigError as e:
        pytest.skip(str(e))
    session.new_conversation(THINK_PROFILE)
    chunks = record_chunks(session)
    # A question whose whole reply ran 298 tokens at this profile's settings and seed
    # (2026-12-06), asked at the profile's own max_tokens, 12,288: room for a reasoning many
    # times as long, so the test doesn't hang on how long one sample reasons.
    reply = say(session, chunks, "What is 17 plus 25? Answer in one short sentence.")
    conversation = session.conversation
    assert conversation is not None
    started = conversation.started_server
    with capsys.disabled():
        print(f"\n{THINK_PROFILE} at ctx_size {conversation.ctx_size.value:,}:")
        print("\n".join(memory(started)) if started else "no start record: its server was running")
    record = reply.record
    assert record["prompt_text"].endswith("<think>")
    assert record["flags"] == [], record["flags"]
    assert record["thinking_format"] == "think_tags"
    assert reply.reasoning and reply.reasoning.strip() and reply.answer.strip()
    kinds = [s["kind"] for s in record["output_spans"]]
    assert kinds[:3] == ["reasoning", "marker", "answer"], kinds
    ids, marker = record["output_ids"], record["output_spans"][1]
    assert ids[slice(*marker["tokens"])] == CLOSING, ids[slice(*marker["tokens"])]
    assert marker["text"] == "</think>\n\n"
    assert reply.parts.get("reasoning") == reply.reasoning
    assert reply.parts.get("answer", "") == reply.answer
    streamed, fake = as_streamed_and_as_the_fake_sends(session, reply)
    assert streamed == fake


@pytest.mark.parametrize("profile", ["olmo-3-7b-think-llamacpp", "olmo-3-7b-think"])
def test_olmo_3_think_repeats_replays_and_leaves_its_reasoning_out(session, profile):
    """On each backend: the reply splits into reasoning and an answer, its record keeps the
    shape every think-tags reply has on that backend, the same seed gives the same reply,
    its replay is Identical, and the next prompt holds the answer and not the reasoning.
    The module's session closes first, so only one model is loaded."""
    from tests.thinking_live import (
        keeps_its_shape,
        record_chunks,
        repeats_replays_and_leaves_out_its_reasoning,
        say,
    )

    session.close()
    entry = lock_entry(REPO, load_models(REPO)[THINK])
    try:
        if profile == THINK_PROFILE:
            check_weights_quick(REPO, entry)
        else:
            pytest.importorskip("torch")
            source_weights(REPO, entry)
    except ConfigError as e:
        pytest.skip(str(e))
    message = "What is 17 plus 25? Answer in one short sentence."  # as the test above asks
    session.new_conversation(profile)
    chunks = record_chunks(session)
    first = say(session, chunks, message)
    record = first.record
    assert record["flags"] == [], record["flags"]
    kinds = [s["kind"] for s in record["output_spans"]]
    assert kinds[:3] == ["reasoning", "marker", "answer"], kinds
    assert record["output_spans"][1]["text"] == "</think>\n\n"
    repeats_replays_and_leaves_out_its_reasoning(session, chunks, profile, message, first)
    keeps_its_shape(session, first)


def test_tracking_changes_no_output_on_olmo_3_instruct_on_mps(session, tmp_path):
    """tests/test_hf.py's no-change test, with a random vector tracked at blocks 10 and 20:
    each way a reply ends, the same output_ids and log-probabilities, and checks.track
    passes. Loads about 15 GB: the module's session closes first."""
    session.close()  # a later test that needs it starts its model again

    from tests.test_hf import check_tracking_changes_nothing, project, tracking_a_random_vector

    root = project(tmp_path)
    folder = tmp_path / "profiles"
    folder.mkdir()
    plain = on_transformers(folder, "olmo-3-7b-chat")
    tracked = tracking_a_random_vector(root, plain, INSTRUCT, [10, 20])
    check_tracking_changes_nothing(root, tmp_path, plain, tracked, [["10", "20"]])


def test_the_try_renders_a_new_message_as_a_chat_s_first_turn_on_olmo_3(session, tmp_path):
    """The try's token IDs for a new message are a first turn's prompt_ids on OLMo 3 7B
    Instruct, with each side's system message. Loads about 15 GB."""
    session.close()  # a later test that needs it starts its model again

    from tests.test_hf import check_the_try_renders_as_a_chat, project
    from tests.test_llama import copy, need

    need(INSTRUCT, "transformers")
    folder = tmp_path / "profiles"
    folder.mkdir()
    root = project(tmp_path)
    check_the_try_renders_as_a_chat(
        root, tmp_path, lambda **extra: copy(folder, "olmo-3-7b-chat", "transformers", **extra)
    )


def test_a_vector_made_on_olmo_3_is_tried_twice_for_the_same_record(session, tmp_path):
    """/track on a vector made from the made-up pairs: the try's re-read sides match the make
    record's gap at each block, and a second try, after the tracked copy is moved away,
    writes the same record, in place of the first. Loads about 15 GB at a time."""
    import json

    session.close()  # a later test that needs it starts its model again

    from clarity_chat import track as tracking
    from clarity_chat.commands import Commands
    from clarity_chat.maker import make
    from tests.test_hf import project
    from tests.test_llama import copy, need
    from tests.test_maker_render import PAIRS

    need(INSTRUCT, "transformers")
    root = project(tmp_path)
    (root / "profiles").mkdir()
    target = Path(copy(root / "profiles", "olmo-3-7b-chat", "transformers"))
    (root / "brief.toml").write_text(PAIRS, encoding="utf-8", newline="\n")
    maker = Session(root, logs_dir=tmp_path / "make")
    try:
        assert make(maker, root / "brief.toml", str(target)) == 0
    finally:
        maker.close()
    copied = root / "local" / "profiles" / f"brief-{target.stem}-tracked.toml"
    records, notices = [], []
    for _ in range(2):
        copied.unlink(missing_ok=True)
        c = Commands(Session(root, logs_dir=tmp_path / "track"))
        try:
            result = c.run(
                "track",
                f"brief {target.stem}",
                lambda e: notices.append(e.get("text", "")) if e["event"] == "notice" else None,
            )
        finally:
            c.session.close()
        records.append((root / result["record"]).read_bytes())
    assert records[0] == records[1]
    assert any(n.endswith(", in place of the earlier try.") for n in notices), notices
    # The try itself stops when a re-read gap is off by more than GAP_TOLERANCE, so the
    # result above already holds that; this prints how close they came, for the run's record.
    blocks = json.loads(records[0])["blocks"]
    largest = 0.0
    for b, at in blocks.items():
        now = at["positive"]["mean"] - at["negative"]["mean"]
        off = abs(now - at["gap"]) / abs(at["gap"])
        largest = max(largest, off)
        print(f"block {b}: gap {at['gap']:.6f} at the make, {now:.6f} at the try, {off:.2e} off")
    print(f"largest relative gap: {largest:.2e}, against GAP_TOLERANCE {tracking.GAP_TOLERANCE}")


def _prefilled_spans(session, profile: str, prefill: str) -> list[dict]:
    """The message spans of a one-token call on `profile` with `prefill` (a TOML string)."""
    session.new_conversation(profile)
    session.set_setting("max_tokens", "1")
    session.set_setting("prefill", prefill)
    return session.say("Name a made-up colour.").record["message_spans"]


def test_a_prefill_s_first_character_can_join_the_generation_prompt_s_last_token(session):
    """OLMo 3 Think's generation prompt ends in `<think>`, whose last token is `>`: a prefill
    that starts with a letter shares its first token with it, so the span before the
    prefill says `edge_token`, and one that starts with a space doesn't. The chat template
    of OLMo 3 Instruct ends its generation prompt with a line break, which a prefill that
    starts with a line break joins."""
    try:
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[THINK]))
    except ConfigError as e:
        pytest.skip(str(e))
    joined = _prefilled_spans(session, THINK_PROFILE, "Sure")
    apart = _prefilled_spans(session, THINK_PROFILE, '" Sure"')
    assert joined[-1]["kind"] == apart[-1]["kind"] == "prefill"
    assert joined[-2].get("edge_token") == "end", joined[-2:]
    assert "edge_token" not in apart[-2], apart[-2:]
    line_break = _prefilled_spans(session, "olmo-3-7b-chat", '"\\nSure"')
    letter = _prefilled_spans(session, "olmo-3-7b-chat", "Sure")
    assert line_break[-2].get("edge_token") == "end", line_break[-2:]
    assert "edge_token" not in letter[-2], letter[-2:]


def test_a_plain_prefill_starts_olmo_3_think_s_reasoning_and_continue_keeps_it(session):
    """The template has opened the think block, so a plain prefill is the reasoning's start.
    /continue on a reply with reasoning keeps that reasoning and starts the answer with the
    edit; the new call replays identical."""
    from tests.thinking_live import record_chunks, say

    try:
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[THINK]))
    except ConfigError as e:
        pytest.skip(str(e))
    message = "What is 17 plus 25? Answer in one short sentence."  # as the tests above ask
    session.new_conversation(THINK_PROFILE)
    session.set_setting("prefill", '" Let me add"')
    outcome = session.say(message)
    record, turn = outcome.record, outcome.turn
    assert turn is not None
    assert record["prompt_text"].endswith("<think> Let me add")
    assert [p["kind"] for p in record["prefill_parts"]] == ["reasoning"]
    assert record["flags"] == [], record["flags"]
    assert turn.reasoning and turn.reasoning.startswith(" Let me add")
    session.new_conversation(THINK_PROFILE)
    chunks = record_chunks(session)
    first = say(session, chunks, message)
    assert first.reasoning, "the reply didn't reason"
    edited = session.continue_reply("The sum is")
    record, again = edited.record, edited.turn
    assert again is not None
    kinds = [p["kind"] for p in record["prefill_parts"]]
    assert kinds == ["reasoning", "marker", "answer"], kinds
    assert record["flags"] == [], record["flags"]
    assert again.reasoning == first.reasoning
    assert again.text.startswith("The sum is")
    replayed = session.replay_current()
    assert replayed["identical"], replayed
