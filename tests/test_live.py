"""Live tests: the real llama-server (server.toml) and the fetched SmolLM2-135M-Instruct.

Run with `uv run pytest -m live`. Skipped if llama-server isn't built or SmolLM2 isn't fetched.
Only the `gpu`-marked test needs the model on a GPU; CI runs the rest on a Linux CPU build
(`-m "live and not gpu"`, with `n-gpu-layers = 0`).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from clarity_chat.backends import BackendError
from clarity_chat.backends.llama_cpp import LlamaCppBackend, free_port, server_binary
from clarity_chat.logs import read_records
from clarity_chat.models import check_weights_quick, lock_entry
from clarity_chat.profiles import ConfigError, Setting, load_models, load_server_config
from clarity_chat.render import Tokenizer
from clarity_chat.replay import find_call
from clarity_chat.session import ContextError, Session
from tests import contract

pytestmark = pytest.mark.live

REPO = Path(__file__).resolve().parents[1]
MODEL = "smollm2-135m-instruct"


def _available() -> str | None:
    try:
        server_binary(load_server_config(REPO).llama_cpp_dir)
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError as e:
        return str(e)
    return None


if (reason := _available()) is not None:
    pytestmark = [pytest.mark.live, pytest.mark.skip(reason=reason)]


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    session = Session(REPO, logs_dir=tmp_path_factory.mktemp("logs"))
    session.new_conversation("smol-text")
    yield session
    session.close()


def all_checks_ok(record: dict) -> None:
    failed = {name: check for name, check in record["checks"].items() if not check["ok"]}
    assert not failed, failed


def test_server_start_is_logged_with_props(session):
    record = session.backend.server_record
    assert record["props"]["model_path"].endswith(f"{MODEL}-bf16.gguf")
    assert record["props"]["default_generation_settings"]["n_ctx"] == 8192
    assert record["warnings"] == []
    assert "--no-context-shift" in record["argv"]
    # Read from llama.cpp's startup log: a llama.cpp update that changes the line shows here.
    assert [t["id"] for t in record["model_file"]["eog_tokens"]] == [0, 2, 4]


@pytest.mark.gpu  # CI's CPU build runs `-m "live and not gpu"`
def test_server_start_puts_the_model_on_the_gpu(session):
    placement = session.backend.server_record["placement"]
    assert placement["devices"], f"no GPU device in use: {placement}"
    if sys.platform == "darwin":
        assert placement["devices"][0]["name"].startswith("MTL"), placement
        # llama.cpp keeps the token-embedding table on the CPU, so only some buffers are Metal.
        assert any(b["buffer"].startswith("MTL") for b in placement["model_buffers"]), placement


def test_the_server_refuses_requests_without_its_key(session):
    import httpx

    url = session.backend.server.url
    assert httpx.get(f"{url}/health", trust_env=False).status_code == 200  # public
    assert httpx.get(f"{url}/props", trust_env=False).status_code == 401
    body = {"prompt": [1, 2], "n_predict": 1}
    assert httpx.post(f"{url}/completion", json=body, trust_env=False).status_code == 401
    assert httpx.get(f"{url}/", trust_env=False).status_code != 200  # --no-webui
    assert "api_keys: (redacted by Clarity)" in session.backend.server.output_text()


def test_text_mode_reply_stops_before_the_next_user_line(session, tmp_path):
    session.new_conversation(text_with_header(tmp_path))
    session.say("What is the capital of France?")
    outcome = session.say("And of Italy?")
    record = outcome.record
    all_checks_ok(record)
    assert contract.STOP_HEADER in record["prompt_text"]
    assert record["stop_type"] == "word", record["output_text"]
    assert record["stopping_word"] == "\nUser:"
    assert "\nUser:" not in record["output_text"]
    assert record["tokens_evaluated"] == record["n_prompt_client"]
    assert record["timings"]["cache_n"] == 0
    assert "incomplete_output_ids" not in record["flags"]


def test_chat_mode_reply_ends_with_the_end_of_turn_token(session):
    session.new_conversation("smol-chat")  # same model: the server keeps running
    outcome = session.say("Name one colour.")
    record = outcome.record
    all_checks_ok(record)
    assert record["prompt_text"].endswith("<|im_start|>assistant\n")
    assert record["bos"]["prepended"] is False
    assert record["template"]["sha256"]
    assert record["stop_type"] == "eos", record["output_text"]
    im_end = session.tokenizer.tok.convert_tokens_to_ids("<|im_end|>")
    assert record["output_ids"][-1] == im_end
    follow_up = session.say("And another?").record
    all_checks_ok(follow_up)
    assert f"{record['output_text']}<|im_end|>" in follow_up["prompt_text"]


def test_same_seed_same_server_gives_identical_output_ids(session):
    """If this fails, no replay result means anything."""
    outputs = []
    for _ in range(2):
        session.new_conversation("smol-text")
        outputs.append(session.say("Tell me a short story about a robot.").record)
    assert outputs[0]["prompt_ids"] == outputs[1]["prompt_ids"]
    assert outputs[0]["output_ids"] == outputs[1]["output_ids"]
    assert outputs[0]["stop_type"] == outputs[1]["stop_type"]


def test_replay_after_a_longer_call_and_after_a_restart(session):
    """Replaying a call from an older log always follows other calls and a server restart."""
    session.new_conversation("smol-text")
    first = session.say("Tell me about the sea.").record
    ids, stop = first["prompt_ids"], first["stop"]
    settings = {name: s["value"] for name, s in first["settings"].items()}
    backend = session.backend
    backend.complete(counting_ids(300), {**settings, "max_tokens": 8}, [])  # longer, different
    assert backend.complete(ids, settings, stop).token_ids == first["output_ids"]
    assert session.model is not None
    backend.close()
    backend.start(session.model, check_weights_quick(REPO, session.model_lock), backend.n_ctx)
    assert backend.complete(ids, settings, stop).token_ids == first["output_ids"]


def test_over_long_prompt_is_refused_before_sending(session):
    session.new_conversation("smol-text")
    with pytest.raises(ContextError, match="Nothing was sent"):
        session.say("word " * 9000)
    calls = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"]
    assert calls[-1]["error"].startswith("ContextError")
    assert "output_ids" not in calls[-1]


def text_with_header(tmp_path) -> str:
    """smol-text with contract.STOP_HEADER. On the conversation alone, SmolLM2 can end its
    reply at once with its end token: no Ctrl-C lands, and no stop string fires. Under the
    header it writes on, into the next "User:" line."""
    text = (REPO / "profiles" / "smol-text.toml").read_text(encoding="utf-8")
    header = f'mode = "text"\nheader = {json.dumps(contract.STOP_HEADER)}\n'
    path = tmp_path / "smol-text-header.toml"
    path.write_text(text.replace('mode = "text"\n', header), encoding="utf-8", newline="\n")
    return str(path)


def test_ctrl_c_cancels_the_reply_and_the_server_keeps_working(session, tmp_path):
    session.new_conversation(text_with_header(tmp_path))

    def interrupt(_text: str, _part: str | None) -> None:
        raise KeyboardInterrupt

    outcome = session.say("Write a long poem about the sea.", on_text=interrupt)
    assert contract.STOP_HEADER in outcome.record["prompt_text"]
    assert outcome.record["stop_type"] == "cancelled", outcome.record["output_text"]
    assert "cancelled" in outcome.record["flags"]
    all_checks_ok(session.say("Thanks.").record)


@pytest.fixture(scope="module")
def small_context_backend(tmp_path_factory):
    """A second server with a 256-token context, to find llama-server's exact limit."""
    config = load_server_config(REPO)
    backend = LlamaCppBackend(config, tmp_path_factory.mktemp("logs-small"))
    model = load_models(REPO)[MODEL]
    backend.start(model, check_weights_quick(REPO, lock_entry(REPO, model)), 256)
    yield backend
    backend.close()


def counting_ids(n: int) -> list[int]:
    """`n` token IDs of "1 2 3 …": the model keeps counting instead of stopping early."""
    model = load_models(REPO)[MODEL]
    tokenizer = Tokenizer.from_hub(model.tokenizer_repo, model.tokenizer_revision)
    ids = tokenizer.encode(" ".join(str(i) for i in range(1, 400)))
    assert len(ids) >= n
    return ids[:n]


MAX_TOKENS = 32
SETTINGS = {
    "temperature": 0.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": 1,
    "max_tokens": MAX_TOKENS,
    "samplers": ["temperature"],
    "logprobs": 0,  # a setting with a default: every request reads it
}


def test_context_guard_matches_llama_servers_limit(small_context_backend):
    from clarity_chat.session import room_left

    n_ctx, max_tokens = 256, MAX_TOKENS
    fitting = n_ctx - max_tokens - 1  # the largest prompt the client allows
    assert room_left(n_ctx, fitting, max_tokens) == 0
    assert room_left(n_ctx, fitting + 1, max_tokens) == -1

    full = small_context_backend.complete(counting_ids(fitting), SETTINGS, [])
    assert full.stop_type == "limit"
    assert full.response["truncated"] is False
    assert full.n_predicted == max_tokens

    # At prompt + max_tokens == n_ctx the server still returns every token but marks the
    # reply truncated; the client refuses this case so an allowed call is never marked.
    one_more = small_context_backend.complete(counting_ids(fitting + 1), SETTINGS, [])
    assert one_more.response["truncated"] is True
    assert one_more.n_predicted == max_tokens
    assert "context_full" in one_more.flags

    # One token further, the context really cuts the reply: n_predicted = n_ctx - n_prompt.
    two_more = small_context_backend.complete(counting_ids(fitting + 2), SETTINGS, [])
    assert two_more.response["truncated"] is True
    assert two_more.n_predicted == n_ctx - (fitting + 2)


def test_llama_arg_variables_are_removed(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "1024")
    backend = LlamaCppBackend(load_server_config(REPO), tmp_path)
    model = load_models(REPO)[MODEL]
    try:
        record = backend.start(model, check_weights_quick(REPO, lock_entry(REPO, model)), 8192)
        assert record is not None
        assert "LLAMA_ARG_CTX_SIZE" in record["env_removed"]
        assert record["props"]["default_generation_settings"]["n_ctx"] == 8192
    finally:
        backend.close()
    assert backend.server is None


def test_a_batch_run_with_both_modes(tmp_path):
    from clarity_chat.batch import run_batch

    openings = tmp_path / "openings.txt"
    openings.write_text("Name a colour.\n---\nCount to three.\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    session = Session(REPO, logs_dir=run_dir)
    try:
        blind = run_batch(
            session, "run-live", run_dir, openings, ["smol-chat", "smol-text"], 2, lambda s: None
        )
    finally:
        session.close()
    rows = list(read_records(run_dir / "calls.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    assert len(calls) == 2 * 2 * 2
    for call in calls:
        all_checks_ok(call)
        assert call["settings"]["seed"]["origin"] == "run"
    assert sum(r["type"] == "server_start" for r in rows) == 1  # one model, one server
    assert blind.read_text(encoding="utf-8").count("Rating:") == 8


def test_a_run_exported_for_inspect_holds_each_calls_prompt_ids(tmp_path):
    """Real templates' spans, through inspect_ai's own writer and reader."""
    from inspect_ai.log import read_eval_log

    from clarity_chat.batch import run_batch
    from clarity_chat.export_inspect import export_run

    openings = tmp_path / "openings.txt"
    openings.write_text("Name a colour.\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    session = Session(REPO, logs_dir=run_dir)
    try:
        run_batch(
            session, "run-live", run_dir, openings, ["smol-chat", "smol-text"], 2, lambda s: None
        )
        result = export_run(session, run_dir)
    finally:
        session.close()
    calls = {r["call_id"]: r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "call"}
    names = [Path(f["path"]).name for f in result["files"]]
    assert names == ["1-smol-chat.eval", "2-smol-text.eval"]
    seen: list[str] = []
    for f in result["files"]:
        log = read_eval_log(f["path"])
        assert log.samples is not None and len(log.samples) == 2
        for sample in log.samples:
            call = calls[str(sample.uuid)]
            assert sample.metadata is not None
            assert sample.metadata["prompt_ids"] == call["prompt_ids"]
            text, prompt = call["prompt_text"], sample.messages[:-1]  # the last is the reply
            if f["path"].endswith("chat.eval"):  # each message is its part of prompt_text
                for message in prompt:
                    start, end = (message.metadata or {})["clarity"]["chars"]
                    assert message.content == text[start:end]
            else:
                assert [m.content for m in prompt] == [text]
            assert sample.messages[-1].content == call["output_text"]
            seen.append(str(sample.uuid))
    assert sorted(seen) == sorted(calls)


@pytest.mark.parametrize(
    "change",
    [
        {"temperature": 0.0},
        {"temperature": 1.0},
        {"temperature": 0.7, "top_k": 1, "samplers": ["top_p", "min_p", "temperature", "top_k"]},
    ],
    ids=["temperature-0", "temperature-1", "top-k-1-last"],
)
def test_asking_llama_cpp_for_probabilities_leaves_the_reply_unchanged(tmp_path, change):
    """Asking llama-server for probabilities (`logprobs` above 0, sent as `n_probs`) changes
    how it builds its sampler chain. By its source, that can change a reply only where the
    chain would end greedy: temperature last at 0 (smol-chat's samplers end in temperature),
    or top_k last at 1. Temperature 1 never ends greedy and is the control. Each reply, seed
    42 and 128 tokens, must be the same token for token with `logprobs` 0 and 5, and with 5
    each token's entry is that token's."""
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation("smol-chat")
        first = session.say("Tell me a short story about a robot.").record
        settings = {name: s["value"] for name, s in first["settings"].items()} | change
        assert (settings["seed"], settings["max_tokens"]) == (42, 128)
        replies = {}
        for logprobs in (0, 5):
            result = session.backend.complete(
                first["prompt_ids"], settings | {"logprobs": logprobs}, first["stop"]
            )
            assert result.request["n_probs"] == logprobs
            failed = {name: c for name, c in result.checks.items() if not c["ok"]}
            assert not failed, failed
            replies[logprobs] = result.token_ids
        assert len(replies[0]) > 16, replies[0]
        assert replies[5] == replies[0]
        assert result.logprobs is not None
        assert [t["id"] for t in result.logprobs["tokens"]] == result.token_ids
    finally:
        session.close()


def test_a_llama_cpp_call_records_a_probability_entry_for_each_output_token(tmp_path):
    """Through the chat, as a user would: `logprobs` 5, then a message. The call records one
    entry per output token, each with the token's ID and its top 5, every check passes, and
    `/probs` reads them back. Its own session, so the setting stays out of other tests."""
    from clarity_chat.commands import Commands

    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation("smol-chat")
        session.set_setting("logprobs", "5")
        call = session.say("Name three colours.").record
        all_checks_ok(call)
        assert "logprobs" in call["checks"]
        tokens = call["logprobs"]["tokens"]
        assert [t["id"] for t in tokens] == call["output_ids"]
        assert all(len(t["top"]) == 5 for t in tokens)
        probs = Commands(session).run("probs", call["call_id"], lambda e: None)
        assert probs.get("reason") is None
        assert [t["id"] for t in probs["tokens"]] == call["output_ids"]
    finally:
        session.close()


def test_llama_cpp_sends_one_probability_entry_per_token_chunk(tmp_path, monkeypatch):
    """With `logprobs` 5, each stream chunk that carries a token carries one
    completion_probabilities entry, for that token. That holds too for a chunk whose text is
    held back because it may start a stop string: the chunk has its token and no text. The
    stop strings here start with common words, so the reply runs into them and out again.
    These chunks are the shape the fake server plays. They're written to g2-chunks.json in
    the test's tmp_path, which pytest keeps for its last few runs."""
    from clarity_chat.backends import llama_cpp

    chunks: list[dict] = []

    def parse_and_keep(line: str):
        chunk = parse_sse_line(line)
        if chunk is not None:
            chunks.append(chunk)
        return chunk

    parse_sse_line = llama_cpp.parse_sse_line
    stop = [" the zqxj", " a zqxj"]
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation("smol-chat")
        first = session.say("Tell me a short story about a robot.").record
        settings = {name: s["value"] for name, s in first["settings"].items()}
        monkeypatch.setattr(llama_cpp, "parse_sse_line", parse_and_keep)
        result = session.backend.complete(first["prompt_ids"], settings | {"logprobs": 5}, stop)
    finally:
        session.close()
    out = tmp_path / "g2-chunks.json"
    out.write_text(json.dumps({"stop": stop, "chunks": chunks}, indent=1), "utf-8")
    print(f"Probability chunks: {out}")
    failed = {name: c for name, c in result.checks.items() if not c["ok"]}
    assert not failed, failed
    with_token = [c for c in chunks if c.get("tokens")]
    for chunk in with_token:
        assert len(chunk["tokens"]) == 1, chunk
        entries = chunk.get("completion_probabilities")
        assert isinstance(entries, list) and len(entries) == 1, chunk
        assert entries[0]["id"] == chunk["tokens"][0], chunk
        assert len(entries[0]["top_logprobs"]) == 5, chunk
    held = [c for c in with_token if c.get("content") == ""]
    assert held, "no chunk held its text back; pick stop strings the reply runs into"


def test_replay_on_the_running_server_is_identical_and_nothing_differs(session):
    session.say("Name a fruit.")
    record = session.replay_current()
    assert record["identical"], record
    assert record["differences"] == {}, record["differences"]
    all_checks_ok(record)


def test_replay_from_the_log_on_a_new_server_with_logged_flags(session, tmp_path):
    outcome = session.say("Name a river.")
    path = session.conversation.log.path
    other = Session(REPO, logs_dir=tmp_path)
    _, server = find_call(path, outcome.record["call_id"])
    assert server is not None
    other.use_server_flags(server["flags"])
    try:
        record = other.replay(path, outcome.record["call_id"], flags_from="logged")
    finally:
        other.close()
    assert record["identical"], record
    assert record["server_id"] != server["server_id"]
    # A new server process: only facts that can't change output may differ.
    assert set(record["differences"]) <= {"client", "libraries"}, record["differences"]


GGUF_ENTRY = """\
[smol-q8]
# A third-party quantization, used only to test the GGUF-download route.
route = "gguf"
repo = "bartowski/SmolLM2-135M-Instruct-GGUF"
revision = "09816acd5d99df7be770d85ea30822623dab342c"
file = "SmolLM2-135M-Instruct-Q8_0.gguf"
sha256 = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"
tokenizer_repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer_revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
"""


def test_the_gguf_download_route_end_to_end(tmp_path, monkeypatch):
    """Downloads 145 MB once (then the Hugging Face cache has it)."""
    import shutil

    import huggingface_hub.constants

    from clarity_chat.models import fetch

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)  # conftest sets it

    root = tmp_path / "project"
    (root / "profiles").mkdir(parents=True)
    shutil.copy(REPO / "defaults.toml", root)
    server = (REPO / "server.toml").read_text(encoding="utf-8")
    llama_dir = (REPO / "vendor" / "llama.cpp").as_posix()
    server = server.replace('llama_cpp_dir = "vendor/llama.cpp"', f'llama_cpp_dir = "{llama_dir}"')
    (root / "server.toml").write_text(server, encoding="utf-8")
    (root / "models.toml").write_text(GGUF_ENTRY, encoding="utf-8")
    profile = (REPO / "profiles" / "smol-text.toml").read_text(encoding="utf-8")
    profile = profile.replace('model = "smollm2-135m-instruct"', 'model = "smol-q8"')
    (root / "profiles" / "q8.toml").write_text(profile, encoding="utf-8")

    entry = fetch(root, load_models(root)["smol-q8"], load_server_config(root))
    assert entry["gguf"]["path"].startswith("~/"), entry["gguf"]["path"]  # the HF cache
    assert entry["gguf"]["path"].endswith("/SmolLM2-135M-Instruct-Q8_0.gguf")  # not the blob
    session = Session(root, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation("q8")
        outcome = session.say("Name a colour.")
    finally:
        session.close()
    all_checks_ok(outcome.record)  # includes the echo check: tokenizer and GGUF agree
    assert outcome.record["model"]["gguf_sha256"] == entry["gguf"]["sha256"]


def test_the_next_start_stops_a_server_a_killed_clarity_left(tmp_path):
    """Against a real llama-server: a Clarity that dies without stopping its server
    leaves it recorded; the next start proves it's that server (its key and model) and
    stops it."""
    from clarity_chat import instance

    project = tmp_path / "project"  # holds only local/ (the lock and clarity.json)
    project.mkdir()
    with instance.hold(project, "chat") as held:
        session = Session(REPO, logs_dir=tmp_path / "logs", on_server=held.record_server)
        session.new_conversation("smol-text")
        assert isinstance(session.backend, LlamaCppBackend)
        server = session.backend.server
        assert server is not None and server.proc is not None
        proc, port = server.proc, server.port
        # A crash: the block ends without session.close(), so the server keeps running.
    try:
        assert proc.poll() is None, "the abandoned server should still be running"
        assert instance.read_info(project)["server"]["port"] == port  # still recorded
        with instance.hold(project, "chat") as again:
            assert again.orphan is not None and "Stopped llama-server" in again.orphan
        proc.wait(timeout=20)  # it exits on the SIGTERM the next start sent
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=20)


def test_a_quantized_copy_repeats_and_replays(session, tmp_path):
    """Every other same-output test runs bf16. llama-quantize makes a Q4_K_M copy of SmolLM2;
    a greedy and a seeded request each run twice, then again on a new server, as a replay
    does."""
    import subprocess

    config = load_server_config(REPO)
    tool = config.llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not tool.exists():
        pytest.skip(
            "llama-quantize isn't built: cmake --build vendor/llama.cpp/build "
            "--config Release -j 8 --target llama-quantize"
        )
    session.new_conversation("smol-text")
    first = session.say("Tell me about the sea.").record
    ids, stop = first["prompt_ids"], first["stop"]
    settings = {name: s["value"] for name, s in first["settings"].items()}
    requests = {
        "greedy": {**settings, "temperature": 0.0},
        "seeded": {**settings, "temperature": 0.8, "seed": 1234},
    }
    quantized = tmp_path / f"{MODEL}-Q4_K_M.gguf"
    bf16 = check_weights_quick(REPO, session.model_lock)
    subprocess.run(
        [str(tool), str(bf16), str(quantized), "Q4_K_M"], check=True, capture_output=True
    )
    assert session.model is not None
    backend = LlamaCppBackend(config, tmp_path / "logs")
    try:
        backend.start(session.model, quantized, 8192)
        outputs = {}
        for name, request in requests.items():
            outputs[name] = backend.complete(ids, request, stop).token_ids
            assert backend.complete(ids, request, stop).token_ids == outputs[name], name
        backend.close()
        backend.start(session.model, quantized, 8192)
        for name, request in requests.items():
            assert backend.complete(ids, request, stop).token_ids == outputs[name], name
    finally:
        backend.close()


def test_smollm2_s_file_gives_its_three_facts():
    """The facts steering checks a vector against on llama.cpp, as gguf's own reader reads them."""
    from tests.test_model_file import facts

    path = check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    assert facts(path) == ("llama", 576, 30)


def test_shipped_smollm2_bans_no_tokens(session):
    """llama-server's key dump is read, and SmolLM2's file has no
    tokenizer.ggml.suppress_tokens. A llama.cpp update that changes the dump's lines
    refuses the start, which shows here."""
    assert session.backend.server_record["model_file"]["suppress_tokens"] == []
    session.new_conversation("smol-text")
    record = session.say("Say hello.").record
    assert "suppress_tokens" not in record["backend_settings"]
    assert "suppress_tokens" not in record["checks"]


def test_a_file_that_bans_tokens_is_recorded_and_applied(session, tmp_path):
    """A copy of SmolLM2's file banning the first token of its greedy reply, and
    one more ID. The record lists both, the reply starts differently, and the check passes:
    the only real-file evidence that llama-server applies the ban the log shows."""
    from tests.gguf_ban import with_suppress_tokens

    session.new_conversation("smol-text")
    first = session.say("Say hello.").record
    ids, stop = first["prompt_ids"], first["stop"]
    greedy = {**{name: s["value"] for name, s in first["settings"].items()}, "temperature": 0.0}
    assert session.model is not None
    config = load_server_config(REPO)
    bf16 = check_weights_quick(REPO, session.model_lock)
    backend = LlamaCppBackend(config, tmp_path / "logs")
    try:
        backend.start(session.model, bf16, 8192)
        before = backend.complete(ids, greedy, stop).token_ids[0]
        backend.close()
        banned = [before, (before + 1) % 49152]
        copy = with_suppress_tokens(bf16, tmp_path / f"{MODEL}-banned.gguf", banned)
        record = backend.start(session.model, copy, 8192)
        assert record is not None and record["model_file"]["suppress_tokens"] == banned
        result = backend.complete(ids, greedy, stop)
        assert result.token_ids[0] != before
        assert result.backend_settings["suppress_tokens"] == {
            "value": banned,
            "origin": "model file",
        }
        assert result.checks["suppress_tokens"] == {"ok": True}
    finally:
        backend.close()
        (tmp_path / f"{MODEL}-banned.gguf").unlink(missing_ok=True)  # about 270 MB


def test_a_message_holding_unicode_line_separators_completes_and_replays(session):
    """The call's final chunk carries the prompt, so a message
    holding U+2028, U+2029 or U+0085 reaches the stream raw whatever the model replies."""
    from clarity_chat.backends import BackendError

    session.new_conversation("smol-chat")
    try:
        record = session.say("Reply ok. ls:\u2028 ps:\u2029 nel:\u0085 end").record
    except BackendError as e:
        pytest.fail(f"the stream was refused: {e}")
    all_checks_ok(record)
    assert session.replay_current()["identical"]


def test_converting_twice_gives_the_same_file(tmp_path, capsys):
    """fetch's convert step, run twice on SmolLM2 into scratch folders, writes the same bytes.
    The second folder holds the first's file and entry, as a fetch again finds them: the same
    bytes keep no earlier file. Whether they also equal models.lock's hash is printed, not
    asserted: the converter's environment may have changed since the model was fetched. The
    sha256 and the converter's Python are printed too, to compare a Python uv installed with
    conda-forge's."""
    import shutil

    from clarity_chat.files import sha256_file
    from clarity_chat.models import CONVERTER_REQUIREMENTS, fetch_convert, write_lock_entry

    model = load_models(REPO)[MODEL]
    config = load_server_config(REPO)
    entries = [fetch_convert(tmp_path / "a", model, config)]
    path = entries[0]["gguf"]["path"]
    (tmp_path / "b" / path).parent.mkdir(parents=True)
    shutil.copy2(tmp_path / "a" / path, tmp_path / "b" / path)
    write_lock_entry(tmp_path / "b", MODEL, entries[0])
    capsys.readouterr()
    entries.append(fetch_convert(tmp_path / "b", model, config))
    assert f"{MODEL} converted to the same file as before." in capsys.readouterr().out
    assert "earlier" not in entries[1]
    assert sorted(p.name for p in (tmp_path / "b" / path).parent.glob("*.gguf")) == [
        Path(path).name
    ]
    first, second = (entry["gguf"]["sha256"] for entry in entries)
    assert first == second
    # The entry names the requirements file the converter's environment came from
    shipped = sha256_file(CONVERTER_REQUIREMENTS)
    assert [entry["converter"].get("requirements_sha256") for entry in entries] == [shipped] * 2
    with capsys.disabled():
        same = first == lock_entry(REPO, model)["gguf"]["sha256"]
        print(f"\nconverted file equals models.lock's: {same}")
        print(f"sha256 {first}, converter Python {entries[0]['converter']['python']}")


def test_a_call_made_on_an_earlier_file_replays_on_it(tmp_path):
    """SmolLM2's real file, kept as an earlier file beside made-up bytes standing as the
    current one, in a scratch project folder: `clarity replay` of a call made on the real
    file loads the kept copy and comes back identical."""
    import shutil

    from clarity_chat.files import sha256_file
    from clarity_chat.models import write_lock_entry

    chat = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        chat.new_conversation("smol-text")
        call = chat.say("Name a river.").record
        log = chat.conversation.log.path if chat.conversation else None
    finally:
        chat.close()
    assert log is not None
    entry = lock_entry(REPO, load_models(REPO)[MODEL])
    root = tmp_path / "project"
    (root / "models" / MODEL).mkdir(parents=True)
    for name in ("defaults.toml", "server.toml", "models.toml"):
        shutil.copy(REPO / name, root / name)
    (root / "vendor").symlink_to(REPO / "vendor", target_is_directory=True)
    sha = entry["gguf"]["sha256"]
    current = root / entry["gguf"]["path"]
    kept = current.with_name(f"{current.stem}.{sha[:12]}.gguf")
    shutil.copyfile(check_weights_quick(REPO, entry), kept)
    current.write_bytes(b"GGUF made-up bytes standing as the current file")

    def record(path: Path, digest: str) -> dict:
        stat = path.stat()
        relative = path.relative_to(root).as_posix()
        return {
            "path": relative,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": digest,
        }

    earlier = {"gguf": record(kept, sha), "llama_cpp": entry["llama_cpp"]}
    earlier |= {"converter": entry["converter"]} if "converter" in entry else {}
    moved = {**entry, "gguf": record(current, sha256_file(current)), "earlier": [earlier]}
    write_lock_entry(root, MODEL, moved)
    replayer = Session(root, logs_dir=tmp_path / "replays")
    try:
        replayed = replayer.replay(log, call["call_id"])
        started = (replayer.backend.server_record or {}).get("argv", [])
    finally:
        replayer.close()
    assert replayed["identical"], replayed
    assert replayed["earlier_gguf"] == {"path": earlier["gguf"]["path"], "sha256": sha}
    assert [arg for arg in started if arg.endswith(f"/{kept.name}")], started
    assert "gguf_sha256" not in replayed["differences"], replayed["differences"]


def test_a_conversion_to_new_bytes_keeps_the_file_a_call_was_made_on(tmp_path):
    """A conversion that writes other bytes, rehearsed on SmolLM2 with Clarity's commands,
    offline, in a scratch project folder and a scratch Hugging Face cache holding a copy of
    SmolLM2's snapshot: `clarity fetch`, one call, a made-up `_name_or_path` in the copy's
    config.json (the converter names the model from it), `clarity fetch` again. The first
    file is kept and listed under `earlier`; `clarity replay` of the call loads it and comes
    back identical, and `clarity verify` passes both files. The scratch folder makes its own
    converter environment, from uv's cache or the network."""
    import json
    import os
    import shutil
    import subprocess

    import huggingface_hub.constants

    from clarity_chat.models import read_lock

    model = load_models(REPO)[MODEL]
    cached = (
        Path(huggingface_hub.constants.HF_HUB_CACHE) / f"models--{model.repo.replace('/', '--')}"
    )
    hub = tmp_path / "hf" / "hub"
    snapshot = hub / cached.name / "snapshots" / model.revision
    shutil.copytree(cached / "snapshots" / model.revision, snapshot)  # files, not links
    root = tmp_path / "project"
    root.mkdir()
    for name in ("defaults.toml", "server.toml", "models.toml", "models.lock"):
        shutil.copy(REPO / name, root / name)
    shutil.copytree(REPO / "profiles", root / "profiles")
    (root / "vendor").symlink_to(REPO / "vendor", target_is_directory=True)
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(hub),
        "HF_HUB_OFFLINE": "1",
    }

    def clarity(*args: str) -> str:
        done = subprocess.run(
            [sys.executable, "-m", "clarity_chat.cli", "--root", str(root), *args],
            cwd=tmp_path,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        assert done.returncode == 0, (args, done.stdout, done.stderr)
        return done.stdout

    clarity("fetch", MODEL)
    first = read_lock(root)["models"][MODEL]
    openings = tmp_path / "openings.txt"
    openings.write_text("Name a river.\n", encoding="utf-8")
    clarity("run", "--openings", str(openings), "--profiles", "smol-text")
    (log,) = (root / "runs").glob("*/calls.jsonl")
    (call,) = [r for r in read_records(log) if r["type"] == "call"]
    assert call["model"]["gguf_sha256"] == first["gguf"]["sha256"]

    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    config["_name_or_path"] = "made-up-org/made-up-model"
    (snapshot / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    clarity("fetch", MODEL)
    second = read_lock(root)["models"][MODEL]
    assert second["gguf"]["sha256"] != first["gguf"]["sha256"]
    (earlier,) = second["earlier"]
    assert earlier["gguf"]["sha256"] == first["gguf"]["sha256"]
    current = root / second["gguf"]["path"]
    kept = current.with_name(f"{current.stem}.{first['gguf']['sha256'][:12]}.gguf")
    assert earlier["gguf"]["path"] == kept.relative_to(root).as_posix()
    assert kept.is_file()

    replayed = clarity("replay", str(log), call["call_id"])
    assert f"Replayed on {MODEL}'s earlier file, {earlier['gguf']['path']}," in replayed
    verified = clarity("verify", MODEL).splitlines()
    assert len(verified) == 2, verified
    assert verified[0].startswith(
        f"ok    {MODEL}: sha256 matches ({second['gguf']['sha256'][:16]}…)"
    ), verified
    assert verified[1] == f"ok    {MODEL}: earlier file {kept.name} matches its sha256."


def test_a_model_card_beside_the_snapshot_leaves_the_converted_file_alone(tmp_path):
    """The converter copies a model card's front matter into the GGUF, and fetch never
    downloads one; another tool can leave one in the shared Hugging Face cache. Fetched
    offline, from a scratch cache holding a copy of SmolLM2's snapshot with a made-up
    README.md beside it, the file has the shipped sha256. The scratch folder makes its own
    converter environment, from uv's cache or the network."""
    import os
    import shutil
    import subprocess

    import huggingface_hub.constants

    from clarity_chat.models import read_lock

    model = load_models(REPO)[MODEL]
    cached = (
        Path(huggingface_hub.constants.HF_HUB_CACHE) / f"models--{model.repo.replace('/', '--')}"
    )
    hub = tmp_path / "hf" / "hub"
    snapshot = hub / cached.name / "snapshots" / model.revision
    shutil.copytree(cached / "snapshots" / model.revision, snapshot)  # files, not links
    (snapshot / "README.md").write_text(
        "---\nlicense: mit\nlanguage:\n- en\n---\n\nA made-up model card.\n", encoding="utf-8"
    )
    root = tmp_path / "project"
    root.mkdir()
    for name in ("defaults.toml", "server.toml", "models.toml", "models.lock"):
        shutil.copy(REPO / name, root / name)
    (root / "vendor").symlink_to(REPO / "vendor", target_is_directory=True)
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(hub),
        "HF_HUB_OFFLINE": "1",
    }
    done = subprocess.run(
        [sys.executable, "-m", "clarity_chat.cli", "--root", str(root), "fetch", MODEL],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 0, (done.stdout, done.stderr)
    fetched = read_lock(root)["models"][MODEL]["gguf"]["sha256"]
    assert fetched == lock_entry(REPO, model)["gguf"]["sha256"]


def test_the_backend_contract_on_llama_cpp(tmp_path):
    """The call record's shape for each stop type, kept in fixtures/backend_shapes.json."""
    session = Session(REPO, logs_dir=tmp_path)
    try:
        text = text_with_header(tmp_path)
        shapes = contract.run_scenarios(session, "smol-chat", text, contract.STOP_HEADER)
    finally:
        session.close()
    contract.check_or_write("llama.cpp", shapes)


def test_a_stopped_server_says_so_and_resume_starts_it_again(tmp_path):
    from clarity_chat.backends import BackendError
    from clarity_chat.commands import Commands

    session = Session(REPO, logs_dir=tmp_path)
    c = Commands(session)
    try:
        c.run("profile", "smol-chat", lambda e: None)
        c.run("say", "Name one colour.", lambda e: None)
        backend = session.backend
        assert isinstance(backend, LlamaCppBackend) and backend.server is not None
        proc = backend.server.proc
        assert proc is not None
        proc.kill()
        proc.wait()
        events: list[dict] = []
        with pytest.raises(BackendError, match="llama-server has stopped"):
            c.run("say", "And another?", events.append)
        assert {"event": "status", "status": "stopped"} in events
        assert session.conversation is not None
        c.run("resume", session.conversation.conversation_id, lambda e: None)
        record = c.run("say", "And another?", lambda e: None)["call"]
        all_checks_ok(record)
        assert record["stop_type"] in ("eos", "limit")
    finally:
        session.close()


# --- attachments

TRAIL_NOTES = b"Made-up trail notes.\nThree cairns mark the ridge.\nNo water after the pass.\n"


def test_a_call_with_an_attachment_replays_identical(session):
    from clarity_chat.documents import extract

    session.new_conversation("smol-chat")
    session.attach(extract(TRAIL_NOTES, "trail-notes.md"))
    record = session.say("What marks the ridge?").record
    all_checks_ok(record)
    assert '<document name="trail-notes.md">\nMade-up trail notes.' in record["prompt_text"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    assert replayed["differences"] == {}, replayed["differences"]


def test_a_resumed_chat_with_an_excerpt_renders_identical(tmp_path):
    from clarity_chat.documents import extract

    session = Session(REPO, logs_dir=tmp_path)
    try:
        session.new_conversation("smol-chat")
        session.attach(extract(TRAIL_NOTES, "trail-notes.md"), "lines", 2, 3)
        first = session.say("Is there water?").record
        all_checks_ok(first)
        assert "Excerpt: lines 2 to 3 of 3\nThree cairns" in first["prompt_text"]
        assert session.conversation is not None
        resumed = session.resume(session.conversation.log.path)
        assert resumed["render"]["identical"] is True, resumed["render"]
        follow_up = session.say("And the ridge?").record
        all_checks_ok(follow_up)
        assert follow_up["prompt_ids"][: len(first["prompt_ids"])] == first["prompt_ids"]
    finally:
        session.close()


# --- search


def scratch_library(tmp_path, monkeypatch) -> None:
    """A library in a scratch folder, so the repo's local/documents/ is never read."""
    from clarity_chat.documents import library as library_module
    from clarity_chat.documents import library_add

    scratch = tmp_path / "scratch"
    library_add(scratch, b"## Ridge\n" + TRAIL_NOTES, "trail.md")
    monkeypatch.setattr(library_module, "LIBRARY", scratch / "local" / "documents")


def words_chat(tmp_path) -> str:
    """smol-chat searching by words, stated: CI's live-cpu job has no embedder, and the shipped
    profile searches by meaning by default.
    Meaning search's replay and resume are test_embed's."""
    text = (REPO / "profiles" / "smol-chat.toml").read_text(encoding="utf-8")
    path = tmp_path / "smol-chat-words.toml"
    path.write_text(text + '\n[documents]\nsearch_method = "words"\n', encoding="utf-8")
    return str(path)


def test_a_searched_call_replays_identical(session, tmp_path, monkeypatch):
    scratch_library(tmp_path, monkeypatch)
    session.new_conversation(words_chat(tmp_path))
    session.set_search(["trail"])
    record = session.say("What marks the ridge?").record
    all_checks_ok(record)
    assert '<part document="trail" title="Ridge">' in record["prompt_text"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    assert replayed["differences"] == {}, replayed["differences"]


def test_a_resumed_chat_with_found_parts_renders_identical(tmp_path, monkeypatch):
    scratch_library(tmp_path, monkeypatch)
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        session.new_conversation(words_chat(tmp_path))
        session.set_search(["trail"])
        first = session.say("What marks the ridge?").record
        all_checks_ok(first)
        assert '<part document="trail"' in first["prompt_text"]
        assert session.conversation is not None
        resumed = session.resume(session.conversation.log.path)
        assert resumed["render"]["identical"] is True, resumed["render"]
        follow_up = session.say("And the pass?").record
        all_checks_ok(follow_up)
        assert follow_up["prompt_ids"][: len(first["prompt_ids"])] == first["prompt_ids"]
    finally:
        session.close()


def searching_profiles(tmp_path) -> list[str]:
    """smol-chat twice, searching the trail notes, one with the block at the start of the
    message and one at its end (test_ci_live reads a test body's "placement" as the GPU's,
    so the key is written here)."""
    text = (REPO / "profiles" / "smol-chat.toml").read_text(encoding="utf-8")
    paths = []
    for where in ("start", "end"):
        path = tmp_path / f"trail-{where}.toml"
        documents = (  # by words: CI's live-cpu job has no embedder
            f'\n[documents]\nsearch = ["trail"]\nplacement = "{where}"\nsearch_method = "words"\n'
        )
        path.write_text(text + documents, encoding="utf-8", newline="\n")
        paths.append(str(path))
    return paths


def test_a_blind_run_of_two_block_positions_finds_the_same_parts_for_every_seed(
    tmp_path, monkeypatch
):
    """A searching blind run on a real model. Two profiles
    that differ only in where the block goes, both searching one made-up document, two
    seeds: each opening's `found` is the same for every seed (searched once per opening),
    and a call replays identical."""
    from clarity_chat.batch import run_batch

    scratch_library(tmp_path, monkeypatch)
    profiles = searching_profiles(tmp_path)
    openings = tmp_path / "openings.txt"
    openings.write_text("What marks the ridge?\n---\nIs there water after the pass?\n")
    run_dir = tmp_path / "run"
    session = Session(REPO, logs_dir=run_dir)
    try:
        run_batch(session, "run-live-search", run_dir, openings, profiles, 2, lambda s: None)
    finally:
        session.close()
    rows = list(read_records(run_dir / "calls.jsonl"))
    turns = {r["turn_id"]: r for r in rows if r["type"] == "turn"}
    calls = [r for r in rows if r["type"] == "call"]
    assert len(calls) == 2 * 2 * 2
    found: dict[tuple, list] = {}
    for call in calls:
        all_checks_ok(call)
        key = (call["run"]["opening"], call["profile"]["name"])
        found.setdefault(key, []).append(turns[call["parent_id"]]["found"])
    assert len(found) == 4
    for key, each in found.items():
        assert each[0]["parts"], key  # the trail notes match both openings' words
        assert all(f == each[0] for f in each), key  # one search per opening, every seed
    replayer = Session(REPO, logs_dir=tmp_path / "replays")
    try:
        replayed = replayer.replay(run_dir / "calls.jsonl", calls[-1]["call_id"])
    finally:
        replayer.close()
    assert replayed["identical"], replayed


# --- what a start's output says about the build


def test_a_start_s_output_holds_the_build_line_and_system_info(session):
    """llama-server logs "build N (commit) with COMPILER for TARGET" and a system_info line
    (common_params_print_info, common.cpp:418-439) at log-verbosity 4. Replay can compare
    them only if Clarity's startup_output holds both. Prints them."""
    output = session.backend.server_record["startup_output"]
    build = [line for line in output.splitlines() if "common_params_print_info: build " in line]
    info = [line for line in output.splitlines() if "system_info: " in line]
    print("\n" + "\n".join(build + info))
    assert build, "no build line in startup_output"
    assert info, "no system_info line in startup_output"
    # Replay reads both from the start, so a call made on it compares its build.
    from clarity_chat.replay import facts_from_call

    # A conversation of its own: an earlier test leaves the shared session searching a
    # scratch library that's gone by now, so the order between tests doesn't matter.
    session.new_conversation("smol-text")
    record = session.say("Name a colour.").record
    built = facts_from_call(record, session.backend.server_record).get("build") or {}
    # "COMMIT with COMPILER for TARGET", no build number; the commit as
    # llama.cpp prints it, a short form of server.toml's pin.
    line = built.get("line") or ""
    commit = line.split(" with ")[0]
    pin = load_server_config(REPO).llama_cpp_commit
    assert len(commit) >= 7 and pin.startswith(commit), (line, pin)
    assert " with " in line and " for " in line and not line.startswith("build "), line
    assert built.get("features"), built


# --- SmolLM2's context size: where a start states its trained maximum, whether a new size
# changes a seeded reply, and start_model at another size. Each prints what it finds. Run with -s
# to see the lines: uv run pytest -m live -v -s -k gate_g

N_CTX_TRAIN_LINE = re.compile(r"print_info: n_ctx_train\s+=\s+(\d+)")
CONTEXT_LENGTH_KV = re.compile(r"\b([\w-]+)\.context_length\b.*?=\s*(\d+)")


def test_gate_where_a_start_shows_the_trained_maximum(session):
    """Where a real SmolLM2 start says the size it was trained on: the print_info line, the GGUF
    metadata dump, /v1/models' meta. It prints what it finds and asserts nothing."""
    import httpx

    output = session.backend.server_record["startup_output"]
    line = N_CTX_TRAIN_LINE.search(output)
    kv = CONTEXT_LENGTH_KV.search(output)
    server = session.backend.server
    r = httpx.get(f"{server.url}/v1/models", headers=server.headers, timeout=10, trust_env=False)
    body = r.json() if r.status_code == 200 else {}
    meta = [m.get("meta", {}).get("n_ctx_train") for m in body.get("data", [])]
    found = {
        "print_info: n_ctx_train": int(line[1]) if line else None,
        "<arch>.context_length": int(kv[2]) if kv else None,
        "/v1/models meta.n_ctx_train": meta[0] if meta else None,
    }
    print("\nThe trained maximum on SmolLM2's start:")
    for source, value in found.items():
        print(f"  {source}: {value}")
    print(f"  the n_ctx_train line: {line[0] if line else None!r}")
    print(f"  the metadata line: {kv[0].strip() if kv else None!r}")
    print(f"  /v1/models: HTTP {r.status_code}, meta {meta}")
    first = next((s for s, v in found.items() if v == 8192), None)
    print(f"  The first source equal to 8,192: {first}")


CONTEXT_SIZE_PROMPTS = (
    "Tell me a short story about a lighthouse keeper.",
    "List three uses for a paper clip.",
    "Describe a quiet morning in a made-up mountain town.",
)
CONTEXT_SIZE_SEEDS = (42, 7)


def test_gate_does_the_context_size_change_a_seeded_reply(session, tmp_path):
    """The same logged request (prompt, settings, seed) sent to a new server at 4,096 and to
    a new server at 8,192, against the reply made at 8,192. Records whether 4,096 changes
    output_ids. The new 8,192 server is the control, and the only assertion: if it differs,
    a difference at 4,096 says nothing about the size."""
    asked = [(prompt, seed) for prompt in CONTEXT_SIZE_PROMPTS for seed in CONTEXT_SIZE_SEEDS]
    calls = []
    for prompt, seed in asked:
        session.new_conversation("smol-chat")  # temperature 0.6: the seed decides
        calls.append(session.say(prompt, seed=Setting(seed, "run")).record)
    assert {c["n_ctx"] for c in calls} == {8192}
    model = load_models(REPO)[MODEL]
    weights = check_weights_quick(REPO, lock_entry(REPO, model))
    outputs: dict[int, list[list[int]]] = {}
    for n_ctx in (4096, 8192):
        backend = LlamaCppBackend(load_server_config(REPO), tmp_path / f"logs-{n_ctx}")
        try:
            backend.start(model, weights, n_ctx)
            assert backend.n_ctx == n_ctx
            outputs[n_ctx] = [
                backend.complete(
                    c["prompt_ids"],
                    {k: v["value"] for k, v in c["settings"].items()},
                    c["stop"],
                    request=c["request"],
                ).token_ids
                for c in calls
            ]
        finally:
            backend.close()

    def first_difference(a: list[int], b: list[int]) -> int | None:
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)

    print("\nThe same request at 4,096 and on a new 8,192 server, against the 8,192 reply:")
    differs = {4096: 0, 8192: 0}
    for i, call in enumerate(calls):
        cells = []
        for n_ctx in (4096, 8192):
            got, want = outputs[n_ctx][i], call["output_ids"]
            same = got == want
            differs[n_ctx] += not same
            where = (
                ""
                if same
                else f" (first at {first_difference(got, want)}, {len(got)} vs {len(want)})"
            )
            cells.append(f"{n_ctx}: {'equal' if same else 'DIFFERENT'}{where}")
        (prompt, seed), n = asked[i], len(call["output_ids"])
        print(f"  seed {seed}, {n} tokens, {prompt!r}: {'; '.join(cells)}")
    print(f"  4,096 differs in {differs[4096]} of {len(calls)}; the control in {differs[8192]}")
    assert differs[8192] == 0, "a new server at the same size differs: 4,096's result means nothing"


def test_gate_the_restart_and_restore_path_today(tmp_path):
    """start_model at another size in a live chat, as a restart for a new size uses it:
    4,096, then 16,384 (above SmolLM2's 8,192, so refused). Two forms: (a) where nothing
    changes the conversation's ctx_size; (b) the conversation's ctx_size set to 4,096 after
    the start worked. Prints each call's n_ctx and the server_start records. Asserts the
    16,384 start is refused, the chat goes on after it, and each call's logged server
    started at the call's n_ctx."""
    session = Session(REPO, logs_dir=tmp_path)
    try:
        session.new_conversation("smol-chat")
        conversation = session.conversation
        assert conversation is not None
        prepared = session.prepare("smol-chat")
        steps = [("the chat's start", session.say("Name one colour.").record)]

        # (a) nothing sets conversation.ctx_size.
        assert session.start_model(prepared, Setting(4096, "chat")) is not None
        steps.append(("(a) after start_model at 4,096", session.say("Name another.").record))
        with pytest.raises((ConfigError, BackendError)) as refused_a:
            session.start_model(prepared, Setting(16384, "chat"))
        steps.append(("(a) after the refused 16,384", session.say("And one more.").record))

        # (b) the conversation's size follows a start that worked.
        session.start_model(prepared, Setting(4096, "chat"))
        conversation.ctx_size = Setting(4096, "chat")
        steps.append(("(b) after start_model at 4,096", session.say("Name a fruit.").record))
        with pytest.raises((ConfigError, BackendError)) as refused_b:
            session.start_model(prepared, Setting(16384, "chat"))
        steps.append(("(b) after the refused 16,384", session.say("And a tree.").record))
        log = conversation.log.path
    finally:
        session.close()

    records = list(read_records(log))
    starts = {r["server_id"]: r for r in records if r["type"] == "server_start"}
    print("\nG3, the restart and restore path today:")
    print(f"  (a) the refusal: {type(refused_a.value).__name__}: {refused_a.value}")
    print(f"  (b) the refusal: {type(refused_b.value).__name__}: {refused_b.value}")
    for label, call in steps:
        print(f"  {label}: call n_ctx {call['n_ctx']}, server {call['backend']['server_id']}")
    print(f"  server_start records in the log: {len(starts)}")
    for server_id, start in starts.items():
        n_ctx = start["props"]["default_generation_settings"]["n_ctx"]
        print(f"    {server_id}: ctx-size {start['flags'].get('ctx-size')}, /props n_ctx {n_ctx}")
    print(f"  conversation records: {sum(r['type'] == 'conversation' for r in records)}")

    for label, call in steps:
        all_checks_ok(call)
        assert call["stop_type"] in ("eos", "limit"), (label, call["stop_type"])
        start = starts.get(call["backend"]["server_id"])
        assert start is not None, f"{label}: its server's start isn't in the log"
        assert start["props"]["default_generation_settings"]["n_ctx"] == call["n_ctx"], label
        at = next(
            i
            for i, r in enumerate(records)
            if r["type"] == "call" and r["call_id"] == call["call_id"]
        )
        assert records.index(start) < at, f"{label}: its server's start is logged after the call"


# --- a steered start's log: compute-buffer lines twice, one more node per steered block
# Run it on its own line:
# uv run pytest -m live -v -s -k steered_start

REPENG = REPO / "tests" / "fixtures" / "steering" / "smollm2-repeng.gguf"  # blocks 10, 15, 20
REPENG_SHA256 = "ed3236f9f64dc4714b402b9a32f7e209471d3108033eff28dc4ad9230d1724f2"
NODES_RE = re.compile(r"graph(?: \(.*?\))?: nodes = (\d+)")


def started_log(extra: list[str], logs_dir: Path) -> str:
    """Start the pinned llama-server on SmolLM2 with server.toml's flags and `extra`, wait for
    /health, and return its start log. Clarity's own launch and drain, but not its checks: the
    log is what's read here."""
    import dataclasses

    from clarity_chat.backends.llama_cpp import LlamaServer, server_env

    config = load_server_config(REPO)
    config = dataclasses.replace(config, flags={**config.flags, "ctx-size": 8192})
    gguf = check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    logs_dir.mkdir(parents=True)  # LlamaServer.start makes it; _launch's drain doesn't
    server = LlamaServer(config, gguf, logs_dir)
    env = {**server_env()[0], "LLAMA_API_KEY": server.api_key}
    server.port = free_port()
    argv = [str(server_binary(config.llama_cpp_dir)), "--model", str(server.gguf)]
    argv += [*config.flag_argv(), *extra, "--host", "127.0.0.1", "--port", str(server.port)]
    try:
        error = server._launch([*argv, "--no-slots", "--no-webui"], env)
        assert error is None, error
        return server.output_text()
    finally:
        server.stop()


def reservation_lines(log: str) -> list[str]:
    keep = ("nodes = ", "compute buffer size", "KV buffer size", "control", "cvec")
    return [line for line in log.splitlines() if any(k in line for k in keep)]


def figures(log: str) -> dict:
    """What Clarity's readers make of a start log: each device's memory less its limit, the
    graph splits, and how many nodes the last graph has over the first."""
    from clarity_chat.backends.llama_cpp import device_placement, graph_splits, memory_use

    nodes = [int(n) for n in NODES_RE.findall(log)]
    assert nodes, f"no graph line in a start log of {len(log)} characters: {log[-2000:]!r}"
    memory = memory_use(log, device_placement(log))
    return {
        "memory": [{k: v for k, v in m.items() if k != "limit_mib"} for m in memory],
        "graph splits": graph_splits(log),
        "nodes, last less first": nodes[-1] - nodes[0],
    }


def test_a_steered_start_logs_the_same_memory_as_an_unsteered_one(tmp_path):
    """llama.cpp reserves the graph a second time after loading a control vector, so its
    compute-buffer lines come twice, and the second graph has one node more per block in the
    range (CPU). Clarity's readers must give a steered start the unsteered figures. Each
    device's limit is left out: it's the free memory at that start.

    Not marked gpu: only the checks of where the model went are (test_ci_live.py). Metal's
    log is left to a run on a Mac. On CI's CPU build no GPU is in use, so the
    memory lists are empty and the splits and the node count are what's compared."""
    plain = started_log([], tmp_path / "plain")
    flags = ["--control-vector-scaled", f"{REPENG}:4.0", "--control-vector-layer-range"]
    steered = started_log([*flags, "10", "20"], tmp_path / "steered")
    for name, log in (("unsteered", plain), ("steered, 10 to 20", steered)):
        print(f"\n{name}:\n" + "\n".join(reservation_lines(log)))

    assert figures(plain)["nodes, last less first"] == 0, reservation_lines(plain)
    assert figures(steered) == {**figures(plain), "nodes, last less first": 20 - 10 + 1}


# --- steering on llama.cpp
# A replay of a steered llama.cpp call is checked at the end of this file.


def steering_project(tmp_path: Path) -> Path:
    """A scratch project folder that uses this checkout's config, models and llama.cpp, so
    the test's vectors sit inside a project folder without touching your local/."""
    import shutil

    root = tmp_path / "project"
    (root / "local" / "vectors").mkdir(parents=True)
    for name in ("defaults.toml", "server.toml", "models.toml", "models.lock"):
        shutil.copy(REPO / name, root / name)
    for name in ("models", "vendor"):
        (root / name).symlink_to(REPO / name, target_is_directory=True)
    return root


def write_vector(path: Path, blocks: dict) -> str:
    """Write a SmolLM2 vector with gguf's reference writer; returns its sha256."""
    import hashlib

    import gguf

    writer = gguf.GGUFWriter(path, "controlvector")
    writer.add_string("controlvector.model_hint", "llama")
    writer.add_uint32("controlvector.layer_count", len(blocks))
    for n, values in blocks.items():
        writer.add_tensor(f"direction.{n}", values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def steered_profile(folder: Path, file: str | None, sha256: str, scale: str, temp: str) -> str:
    """smol-chat at `temp` (its seed is 42), steered by `file` at `scale`, or not at all."""
    text = (REPO / "profiles" / "smol-chat.toml").read_text(encoding="utf-8")
    text = text.replace("temperature = 0.6", f"temperature = {temp}")
    if file is not None:
        text = text.replace("[settings]", f"[settings]\nsteering_scale = {scale}")
        text += f'\n[steering]\nfile = "{file}"\nsha256 = "{sha256}"\n'
    path = folder / f"smol-chat-{len(list(folder.iterdir()))}.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_steering_smollm2_on_llama_cpp(tmp_path):
    """A zero vector at scale 8 gives the unsteered reply, greedy and seeded, so the vector's
    path through llama.cpp adds nothing; repeng's vector changes the reply; the same seed
    twice gives the same reply; and every check passes, where the model went included."""
    import shutil

    import numpy as np

    from clarity_chat.steering import load

    root = steering_project(tmp_path)
    shutil.copy(REPENG, root / "local" / "vectors" / "repeng.gguf")
    repeng = load(REPENG, REPENG_SHA256)
    zeros = {n: np.zeros_like(v) for n, v in repeng.directions.items()}
    zero_sha = write_vector(root / "local" / "vectors" / "zero.gguf", zeros)
    folder = tmp_path / "profiles"
    folder.mkdir()
    message = "Tell me about rivers."

    session = Session(root, logs_dir=tmp_path / "logs")
    try:

        def say(profile: str) -> dict:
            session.new_conversation(profile)
            record = session.say(message).record
            all_checks_ok(record)
            return record

        for temp in ("0", "0.8"):  # greedy, then sampled at seed 42
            plain = say(steered_profile(folder, None, "", "0", temp))
            zero = steered_profile(folder, "local/vectors/zero.gguf", zero_sha, "8.0", temp)
            zeroed = say(zero)
            assert plain["request"]["steering"] is None
            assert zeroed["request"]["steering"]["scale"] == 8.0
            assert zeroed["checks"]["steering_start"]["ok"]
            assert "steering" not in zeroed["checks"]  # Transformers' check, not llama.cpp's
            assert zeroed["output_ids"] == plain["output_ids"], temp
        real = steered_profile(folder, "local/vectors/repeng.gguf", repeng.sha256, "4.0", "0.8")
        first, second = say(real), say(real)
        assert first["output_ids"] != plain["output_ids"]
        assert second["output_ids"] == first["output_ids"]
        assert first["backend"]["server_id"] != plain["backend"]["server_id"]
    finally:
        session.close()


def test_a_vector_llama_cpp_cant_load_stops_the_server(tmp_path):
    """llama-server answers unsteered when a vector fails to load. Here the vector is 64
    wide on SmolLM2's 576, given to the backend's start directly, around the profile's
    checks of the vector against the model file on purpose: Clarity's start check must catch
    llama.cpp's silence."""
    import numpy as np

    from clarity_chat.steering import Steering, load

    path = tmp_path / "narrow.gguf"
    sha256 = write_vector(path, {15: np.ones(64, dtype=np.float32)})
    steering = Steering("narrow.gguf", load(path, sha256), 4.0, [15])
    config = load_server_config(REPO)
    entry = lock_entry(REPO, load_models(REPO)[MODEL])
    backend = LlamaCppBackend(config, tmp_path / "logs")
    try:
        with pytest.raises(BackendError, match="started without the vector") as raised:
            backend.start(
                load_models(REPO)[MODEL], check_weights_quick(REPO, entry), 2048, steering
            )
        print(f"\n{raised.value}")
        assert backend.stopped
    finally:
        backend.close()


def check_steering_on_llama_cpp(root: Path, logs: Path, zero: str, real: str, message: str):
    """The live checks for a model's own tier, as test_steering_smollm2_on_llama_cpp
    runs them: a zero vector at a non-zero scale gives the reply `/set steering_scale 0`
    gives, greedy and seeded, so the vector's path through llama.cpp adds nothing; the real
    vector changes the reply on a server of its own; the same seed twice gives the same
    reply; every check passes; and the steered call replays Identical from outside the chat,
    after its server has stopped."""
    session = Session(root, logs_dir=logs / "chat")
    try:

        def run(name: str, temperature: str, scale: str | None = None) -> tuple[dict, Path]:
            session.new_conversation(name)
            session.set_setting("temperature", temperature)
            if scale is not None:  # a new strength starts the model again
                session.set_setting("steering_scale", scale)
            record = session.say(message).record
            all_checks_ok(record)
            assert session.conversation is not None
            return record, session.conversation.log.path

        for temperature in ("0", "0.8"):  # greedy, then sampled at the profile's seed
            plain, _ = run(zero, temperature, scale="0")
            zeroed, _ = run(zero, temperature)
            assert plain["request"]["steering"] is None
            assert zeroed["request"]["steering"]["scale"] == 8.0
            assert zeroed["checks"]["steering_start"]["ok"]
            assert zeroed["output_ids"] == plain["output_ids"], temperature
        (first, log), (second, _) = run(real, "0.8"), run(real, "0.8")
        assert first["checks"]["steering_start"]["ok"]
        assert first["output_ids"] != plain["output_ids"]
        assert second["output_ids"] == first["output_ids"]
        assert first["backend"]["server_id"] != plain["backend"]["server_id"]
    finally:
        session.close()
    replaying = Session(root, logs_dir=logs / "replay")
    try:
        replayed = replaying.replay(log, first["call_id"])
    finally:
        replaying.close()
    assert replayed["identical"], replayed


# --- a new strength in a chat
# uv run pytest -m live -v -s -k new_strength


def test_a_new_strength_starts_smollm2_again_and_both_calls_replay_outside_the_chat(tmp_path):
    """/set steering_scale starts the model again at the new strength, said as a start;
    /regen same answers on that server; and both calls replay Identical from a session with
    no chat, as `clarity replay` runs them, each on a server started at its own strength."""
    import shutil

    from clarity_chat.commands import Commands
    from clarity_chat.steering import load

    root = steering_project(tmp_path)
    shutil.copy(REPENG, root / "local" / "vectors" / "repeng.gguf")
    repeng = load(REPENG, REPENG_SHA256)
    folder = tmp_path / "profiles"
    folder.mkdir()
    profile = Path(
        steered_profile(folder, "local/vectors/repeng.gguf", repeng.sha256, "4.0", "0.8")
    )
    (root / "local" / "profiles").mkdir()  # /profile takes a name, never a path
    shutil.copy(profile, root / "local" / "profiles" / profile.name)
    events: list[dict] = []
    session = Session(root, logs_dir=tmp_path / "logs")
    try:
        c = Commands(session)
        c.run("profile", profile.stem, lambda e: None)
        first = c.run("say", "Tell me about rivers.", lambda e: None)["call"]
        c.run("set", "steering_scale 2.0", events.append)
        (again,) = [r["call"] for r in c.run("regen", "same", lambda e: None)["replies"]]
        assert session.conversation is not None
        path = session.conversation.log.path
    finally:
        session.close()
    assert [e["status"] for e in events if e["event"] == "status"] == ["starting", "ready"]
    for call, scale in ((first, 4.0), (again, 2.0)):
        all_checks_ok(call)
        assert call["request"]["steering"]["scale"] == scale
        assert call["checks"]["steering_start"]["ok"]
    assert again["settings"]["seed"]["value"] == first["settings"]["seed"]["value"]
    assert again["backend"]["server_id"] != first["backend"]["server_id"]
    outside = Session(root, logs_dir=tmp_path / "logs")
    try:
        for call in (first, again):
            replay = outside.replay(path, call["call_id"])
            print(f"\n{call['call_id']} at ×{call['request']['steering']['scale']}: {replay}")
            assert replay["identical"], call["call_id"]
    finally:
        outside.close()


# --- a sweep of strengths
# uv run pytest -m live -v -s -k sweep


def test_a_sweep_starts_smollm2_at_each_strength_and_every_reply_replays_outside(tmp_path):
    """/sweep steering_scale on a chat at ×4: 0, 2 and 6, each on a server started at its
    strength, then ×4 again, so four starts, said before the first. Each reply has the
    first reply's prompt and seed, and differs from it from some token on (printed, as
    Compare's split marker shows it); the unsteered one differs. Every reply replays
    Identical outside the chat, on a server started at its own strength."""
    import shutil

    from clarity_chat.commands import COMMANDS, Commands
    from clarity_chat.steering import load

    assert "sweep" in COMMANDS, "no /sweep command"
    root = steering_project(tmp_path)
    shutil.copy(REPENG, root / "local" / "vectors" / "repeng.gguf")
    repeng = load(REPENG, REPENG_SHA256)
    folder = tmp_path / "profiles"
    folder.mkdir()
    profile = Path(
        steered_profile(folder, "local/vectors/repeng.gguf", repeng.sha256, "4.0", "0.8")
    )
    (root / "local" / "profiles").mkdir()  # /profile takes a name, never a path
    shutil.copy(profile, root / "local" / "profiles" / profile.name)
    events: list[dict] = []
    session = Session(root, logs_dir=tmp_path / "logs")
    try:
        c = Commands(session)
        c.run("profile", profile.stem, lambda e: None)
        first = c.run("say", "Tell me about rivers.", lambda e: None)["call"]
        result = c.run("sweep", "steering_scale", events.append)
        assert session.conversation is not None
        path = session.conversation.log.path
        servers = [session.backend.server_record]
    finally:
        session.close()
    assert "stopped" not in result, result["stopped"]
    assert [v["value"] for v in result["values"]] == [0.0, 2.0, 6.0]
    assert result["setting"] == {"value": 4.0, "origin": "profile"}
    assert [e.get("starts") for e in events if e["event"] == "sweep_value"] == [4, None, None]
    assert [e["status"] for e in events if e["event"] == "status"] == ["starting", "ready"] * 4
    assert servers[0] is not None and servers[0]["steering"]["scale"] == 4.0

    def first_difference(a: list[int], b: list[int]) -> int | None:
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)

    calls = []
    for value in result["values"]:
        (reply,) = value["replies"]
        call = reply["call"]
        all_checks_ok(call)
        assert call["prompt_ids"] == first["prompt_ids"]
        assert call["settings"]["seed"]["value"] == first["settings"]["seed"]["value"]
        steering = call["request"]["steering"]
        assert (steering["scale"] if steering else 0.0) == value["value"]
        at = first_difference(call["output_ids"], first["output_ids"])
        print(f"\n×{value['value']} against ×4.0: first different token at {at}")
        calls.append(call)
    assert calls[0]["output_ids"] != first["output_ids"], "the vector changed nothing"
    outside = Session(root, logs_dir=tmp_path / "logs")
    try:
        for call in calls:
            replay = outside.replay(path, call["call_id"])
            assert replay["identical"], call["call_id"]
    finally:
        outside.close()


# --- a run at two strengths
# uv run pytest -m live -v -s -k run_at_two_strengths


def test_a_run_at_two_strengths_sends_and_logs_each_and_the_replies_differ(tmp_path):
    """`clarity run --scales 2 6` on smol-chat steered by repeng's vector: one opening, one
    seed, so two calls. Each call's server started at its strength, the call logs it with
    the origin "run", key.json's label says it, and the two replies differ."""
    import shutil

    from clarity_chat import cli
    from clarity_chat.steering import load

    root = steering_project(tmp_path)
    shutil.copy(REPENG, root / "local" / "vectors" / "repeng.gguf")
    repeng = load(REPENG, REPENG_SHA256)
    folder = tmp_path / "profiles"
    folder.mkdir()
    profile = Path(
        steered_profile(folder, "local/vectors/repeng.gguf", repeng.sha256, "4.0", "0.8")
    )
    openings = root / "openings.txt"
    openings.write_text("Tell me about rivers.\n", encoding="utf-8")

    argv = ["--root", str(root), "run", "--openings", str(openings)]
    assert cli.main([*argv, "--profiles", str(profile), "--seeds", "1", "--scales", "2", "6"]) == 0
    (run_dir,) = (root / "runs").iterdir()
    rows = list(read_records(run_dir / "calls.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    starts = [r for r in rows if r["type"] == "server_start"]
    assert [s["steering"]["scale"] for s in starts] == [2.0, 6.0]
    for call, scale in zip(calls, (2.0, 6.0), strict=True):
        all_checks_ok(call)
        assert call["checks"]["steering_start"]["ok"]
        assert call["request"]["steering"]["scale"] == scale
        assert call["settings"]["steering_scale"] == {"value": scale, "origin": "run"}
    key = json.loads((run_dir / "key.json").read_text(encoding="utf-8"))
    (labels,) = [o["labels"] for o in key["openings"]]
    assert sorted(label["steering_scale"] for label in labels.values()) == [2.0, 6.0]
    for call in calls:
        print(f"\n×{call['request']['steering']['scale']}: {call['output_text']!r}")
    assert calls[0]["settings"]["seed"] == calls[1]["settings"]["seed"]
    assert calls[0]["output_ids"] != calls[1]["output_ids"], "the two strengths gave one reply"


# --- a continuation chat
# uv run pytest -m live -v -s -k continuation_chat


def continuation_profile(folder: Path, backend: str) -> str:
    """smol-text in continuation mode on `backend`: its settings, no names and no stop."""
    text = (REPO / "profiles" / "smol-text.toml").read_text(encoding="utf-8")
    dropped = ("#", "description", "user_name", "assistant_name", "stop")
    lines = [line for line in text.splitlines() if not line.startswith(dropped)]
    text = "\n".join(lines).replace('mode = "text"', 'mode = "continuation"')
    path = folder / f"smol-continuation-{backend}.toml"
    text = text.replace('backend = "llama.cpp"', f'backend = "{backend}"')
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def a_continuation_chat_replays(session: Session, name: str) -> None:
    """Two sends and an empty one: each call's prompt is the document so far, after the BOS
    token where the tokenizer adds one; every check passes; and the last call replays
    Identical."""
    session.new_conversation(name)
    first = session.say("The lighthouse keeper").record
    second = session.say(" opened the logbook and").record
    third = session.say("").record
    for record in (first, second, third):
        all_checks_ok(record)
    document = "The lighthouse keeper" + first["output_text"]
    assert second["prompt_text"].endswith(document + " opened the logbook and")
    document += " opened the logbook and" + second["output_text"]
    assert third["prompt_text"].endswith(document)
    replayed = session.replay_current()
    assert replayed["identical"], replayed


def test_a_continuation_chat_on_smollm2_sends_the_document_and_replays(session, tmp_path):
    a_continuation_chat_replays(session, continuation_profile(tmp_path, "llama.cpp"))


def test_a_prefilled_reply_and_its_continuation_replay_identical(session):
    """The prefill ends the prompt after the generation prompt; the reply is the prefill and
    then the model's part, and the call replays token for token. /continue makes a sibling
    reply from edited text, with the edit as that call's prefill and the chat's unchanged."""
    session.new_conversation("smol-chat")
    session.set_setting("max_tokens", "24")
    session.set_setting("prefill", "Sure,")
    outcome = session.say("Name a colour.")
    record, turn = outcome.record, outcome.turn
    assert turn is not None
    all_checks_ok(record)
    assert record["prompt_text"].endswith("<|im_start|>assistant\nSure,")
    assert record["message_spans"][-1]["kind"] == "prefill"
    assert record["prefill_parts"] == [{"kind": "answer", "chars": [0, 5], "text": "Sure,"}]
    assert turn.text == "Sure," + record["output_text"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    assert replayed["differences"] == {}, replayed["differences"]

    edited = session.continue_reply("Sure, the colour is")
    call, again = edited.record, edited.turn
    assert again is not None and again.continues == turn.turn_id
    all_checks_ok(call)
    assert call["settings"]["prefill"] == {"value": "Sure, the colour is", "origin": "continue"}
    assert call["prompt_text"].endswith("<|im_start|>assistant\nSure, the colour is")
    assert again.text == "Sure, the colour is" + call["output_text"]
    assert session.conversation is not None
    assert session.conversation.settings["prefill"].value == "Sure,"
    replayed = session.replay_current()
    assert replayed["identical"], replayed


def test_profiles_check_reads_smollm2_s_own_system_message_from_its_tokenizer(tmp_path):
    """/profiles check on the real tokenizer: the template's own text, what comes before
    your message and what opens the reply, as the offline copy of its template gives them."""
    from clarity_chat.commands import Commands
    from tests.test_profiles_check import FACTS

    c = Commands(Session(REPO, logs_dir=tmp_path))
    result = c.run("profiles", "check smol-chat", lambda event: None)
    own, before, opening = FACTS["smol-chat"]
    first = result["first_prompt"]
    assert result["chat_template"] is True
    assert first["template_text"] == own
    assert [p["kind"] for p in first["pieces"]] == ["template", "message", "template", "reply"]
    assert first["pieces"][0]["text"].endswith(own + before)
    assert first["pieces"][2]["text"].endswith(opening)
