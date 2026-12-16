"""The llama.cpp backend without a server: request building, checks, stream parsing, env."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from clarity_chat.backends import BackendError
from clarity_chat.backends.llama_cpp import (
    NEUTRAL_REQUEST,
    build_request,
    check_generation_settings,
    device_placement,
    eog_tokens,
    graph_splits,
    llama_config_files,
    parse_sse_line,
    placement_problem,
    server_env,
    start_warnings,
)
from tests.fake_llama import (
    DEVICE_LINES,
    ERROR,
    LOADED,
    MODELS,
    PREFIX,
    loaded,
    loading,
    startup,
)
from tests.fakes import echoed

SETTINGS = {
    "temperature": 0.6,
    "top_k": 0,
    "top_p": 0.95,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "seed": 42,
    "max_tokens": 1024,
    "samplers": ["top_k", "top_p", "min_p", "temperature"],
    "logprobs": 0,
}


def test_request_sends_ids_every_setting_and_neutral_extras():
    request = build_request([1, 2, 3], SETTINGS, ["\nUser:"])
    assert request["prompt"] == [1, 2, 3]
    assert request["n_predict"] == 1024
    assert request["samplers"] == ["top_k", "top_p", "min_p", "temperature"]
    assert request["stop"] == ["\nUser:"]
    assert request["cache_prompt"] is False
    assert request["return_tokens"] is True
    assert request["stream"] is True
    for key, value in NEUTRAL_REQUEST.items():
        assert request[key] == value
    assert request["mirostat"] == 0
    assert request["logit_bias"] == []


def test_request_needs_a_concrete_seed():
    with pytest.raises(BackendError):
        build_request([1], {**SETTINGS, "seed": "random"}, [])


def test_echo_check_passes_at_float32_precision():
    request = build_request([1], SETTINGS, [])
    checks = check_generation_settings(request, echoed(request))
    assert checks["settings_echo"]["ok"], checks
    assert checks["unaccounted_settings"]["ok"], checks


def test_echo_check_flags_a_changed_value():
    request = build_request([1], SETTINGS, [])
    gs = echoed(request)
    gs["top_p"] = 1.0  # e.g. clamped by the server
    gs["samplers"] = ["top_k", "temperature"]  # e.g. an unknown name skipped
    checks = check_generation_settings(request, gs)
    assert not checks["settings_echo"]["ok"]
    assert set(checks["settings_echo"]["mismatched"]) == {"top_p", "samplers"}


def test_echo_check_flags_a_new_unknown_sampling_key():
    request = build_request([1], SETTINGS, [])
    gs = {**echoed(request), "brand_new_sampler": 0.3}
    checks = check_generation_settings(request, gs)
    assert checks["unaccounted_settings"] == {"ok": False, "keys": ["brand_new_sampler"]}


def test_echo_check_flags_speculative_decoding_or_logit_bias():
    request = build_request([1], SETTINGS, [])
    gs = {**echoed(request), "speculative.types": "ngram", "logit_bias": [{"token": 5, "bias": -1}]}
    mismatched = check_generation_settings(request, gs)["settings_echo"]["mismatched"]
    assert set(mismatched) == {"speculative.types", "logit_bias"}


def test_sse_lines():
    assert parse_sse_line('data: {"content": "hi", "tokens": [5]}') == {
        "content": "hi",
        "tokens": [5],
    }
    assert parse_sse_line(": ping") is None
    assert parse_sse_line("") is None
    assert parse_sse_line("data: [DONE]") is None


def test_server_env_removes_flag_variables(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "4096")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
    monkeypatch.setenv("LLAMA_API_KEY", "x")
    monkeypatch.setenv("GGML_METAL_SOMETHING", "1")
    env, removed, kept = server_env()
    assert "LLAMA_ARG_CTX_SIZE" not in env
    assert {"LLAMA_ARG_CTX_SIZE", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_API_KEY"} <= set(removed)
    assert kept["GGML_METAL_SOMETHING"] == "1"  # values are logged, not just names


def test_values_of_secret_looking_variables_are_never_logged(monkeypatch):
    monkeypatch.setenv("LLAMA_CLOUD_API_KEY", "made-up-key-123")
    monkeypatch.setenv("GGML_SOME_TOKEN", "made-up-token")
    env, _, kept = server_env()
    assert env["LLAMA_CLOUD_API_KEY"] == "made-up-key-123"  # the server still gets it
    assert "made-up" not in str(kept)
    assert set(kept) >= {"LLAMA_CLOUD_API_KEY", "GGML_SOME_TOKEN"}  # the names are logged


def test_a_clean_server_has_no_start_warnings():
    assert start_warnings({"dirty": False}, {}) == []


def test_start_warnings_name_what_you_can_act_on():
    text = " ".join(start_warnings({"dirty": True}, {"GGML_X": "1"}))
    assert "uncommitted changes" in text
    assert "GGML_X" in text


def test_the_inherited_variables_are_named_in_words():
    assert start_warnings({"dirty": False}, {"GGML_X": "1", "LLAMA_Y": "2"}) == [
        "llama-server inherits GGML_X and LLAMA_Y from your environment. Some GGML_*/LLAMA_* "
        "variables change how it computes; the values are logged. Unset them unless you mean "
        "to keep them."
    ]


@pytest.mark.parametrize(
    ("found", "message"),
    [
        (
            ["/made/up/config.ini"],
            "A llama.cpp config file /made/up/config.ini would apply settings before any flag. "
            "Remove or rename it.",
        ),
        (
            ["/made/up/one.ini", "/made/up/two.ini"],
            "llama.cpp config files /made/up/one.ini and /made/up/two.ini would apply settings "
            "before any flag. Remove or rename them.",
        ),
    ],
)
def test_a_llama_cpp_config_file_stops_the_start_by_name(monkeypatch, root, found, message):
    from pathlib import Path

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import ConfigError, load_server_config

    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [Path(p) for p in found])
    server = llama_cpp.LlamaServer(
        load_server_config(root), root / "model.gguf", root / "logs", None
    )
    with pytest.raises(ConfigError) as refused:
        server.start()
    assert str(refused.value) == message


def test_a_server_built_from_another_commit_is_an_error(monkeypatch, root):
    from clarity_chat.profiles import ConfigError, load_server_config

    with pytest.raises(ConfigError, match="rebuild llama-server"):
        started_server(monkeypatch, root, STARTUP_GPU, build_info="b1-0000000")
    pinned = load_server_config(root).llama_cpp_commit  # the pin in server.toml
    started_server(monkeypatch, root, STARTUP_GPU, build_info="b1-" + pinned[:7])


def test_config_files_are_found(monkeypatch, tmp_path):
    if __import__("os").name == "nt":
        monkeypatch.setenv("APPDATA", str(tmp_path))
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert not [p for p in llama_config_files() if tmp_path in p.parents]
    (tmp_path / "llama.cpp").mkdir()
    (tmp_path / "llama.cpp" / "config.ini").write_text("[*]\n", encoding="utf-8")
    assert tmp_path / "llama.cpp" / "config.ini" in llama_config_files()


STARTUP_GPU = startup().replace(
    f"{PREFIX}print_info: EOG token             = 2 '</s>'\n",
    f"{PREFIX}print_info: EOG token             = 100257 '<|endoftext|>'\n"
    f"{PREFIX}print_info: EOG token             = 100265 '<|im_end|>'\n",
)
STARTUP_HIDDEN_GPU = (  # no device line: the GPU hidden, as a sandbox can
    loading(
        devices="",
        buffers=f"{PREFIX}load_tensors: offloaded 31/31 layers to GPU\n"
        f"{PREFIX}load_tensors:   CPU_Mapped model buffer size =   312.75 MiB\n",
    )
    + LOADED
)


def test_gpu_placement_is_read_from_startup_output():
    placement = device_placement(STARTUP_GPU)
    assert placement["devices"] == [
        {"name": "MTL0", "description": "Apple M2 Max", "free_mib": 25558}
    ]
    assert {"buffer": "MTL0_Mapped", "mib": 256.5} in placement["model_buffers"]
    assert placement_problem({"n-gpu-layers": "all"}, placement) is None


@pytest.mark.parametrize("host_buffer", ["CUDA_Host", "Vulkan_Host"])
def test_pinned_host_buffers_count_as_cpu(host_buffer):
    # CUDA and Vulkan name pinned system-memory buffers "<backend>_Host": not on the GPU.
    startup = loading(
        devices=f"{PREFIX}llama_prepare_model_devices: using device CUDA0 (NVIDIA RTX 4090) "
        "(0000:01:00.0) - 23000 MiB free\n",
        buffers=f"{PREFIX}load_tensors: offloaded 31/31 layers to GPU\n"
        f"{PREFIX}load_tensors:   CPU_Mapped model buffer size =    56.25 MiB\n"
        f"{PREFIX}load_tensors: {host_buffer:>12} model buffer size =   256.50 MiB\n",
    )
    problem = placement_problem({"n-gpu-layers": 99}, device_placement(startup))
    assert problem == (
        "n-gpu-layers = 99, but llama-server put the model on the CPU (devices: CUDA0; model "
        f"buffers: CPU_Mapped and {host_buffer}). Is the GPU visible to this process? A sandbox "
        "can hide it."
    )


def test_model_quietly_on_cpu_is_an_error_when_gpu_layers_are_asked_for():
    placement = device_placement(STARTUP_HIDDEN_GPU)
    problem = placement_problem({"n-gpu-layers": "all"}, placement)
    assert problem is not None
    assert problem.startswith(
        'n-gpu-layers = "all", but llama-server put the model on the CPU (devices: none; '
    ), problem
    assert placement_problem({"n-gpu-layers": 0}, placement) is None


def test_a_seed_that_isnt_an_integer_is_named_as_written():
    with pytest.raises(BackendError) as refused:
        build_request([1, 2], {**SETTINGS, "seed": "random"}, [])
    assert str(refused.value) == 'Seed must be an integer, got "random".'


class FakeStream:
    def __init__(self, lines):
        self.status_code = 200
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_bytes(self):  # as llama-server's body arrives: lines, each ending "\n"
        for line in self.lines:
            yield line.encode("utf-8") + b"\n"


class ExitsAfterSending:
    """A process running when the request is sent (the first poll) and exited after."""

    def __init__(self) -> None:
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        return None if self.polls == 1 else 1


class ExitedServer:
    """A server whose process exited once the reply was in."""

    url = "http://127.0.0.1:1"
    headers = {"Authorization": "Bearer test-key"}
    steering = None  # started unsteered
    config = SimpleNamespace(ctx_size=8192)

    def __init__(self) -> None:
        self.proc = ExitsAfterSending()
        self.record = {"model_file": {"suppress_tokens": []}}  # a file that bans nothing

    def file_changed(self) -> None:
        return None  # its file is as it started

    def what_changed(self) -> None:
        return None


def fake_backend(monkeypatch, root, lines):
    import json

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_server_config

    backend = llama_cpp.LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", ExitedServer())  # only what complete() uses
    encoded = [line if isinstance(line, str) else "data: " + json.dumps(line) for line in lines]
    monkeypatch.setattr(llama_cpp.httpx, "stream", lambda *a, **k: FakeStream(encoded))
    return backend


FINAL = {
    "content": "",
    "tokens": [],
    "stop": True,
    "stop_type": "eos",
    "tokens_evaluated": 2,
    "tokens_predicted": 1,
    "timings": {"cache_n": 0},
    "generation_settings": {},
}


def test_a_server_gone_after_the_reply_is_a_failed_check_not_a_lost_reply(monkeypatch, root):
    backend = fake_backend(monkeypatch, root, [{"content": "Hi", "tokens": [5]}, FINAL])
    result = backend.complete([1, 2], SETTINGS, [])
    assert result.text == "Hi"
    assert result.checks["server_running"] == {"ok": False, "exit_code": 1}
    assert "check_failed:server_running" in result.flags
    # The context size isn't read from a server that has stopped: that check fails too.
    assert result.checks.get("n_ctx") == {"ok": False, "asked": 8192, "server": None}
    assert "check_failed:n_ctx" in result.flags


def test_a_malformed_stream_chunk_is_a_backend_error_with_the_partial_reply(monkeypatch, root):
    backend = fake_backend(monkeypatch, root, [{"content": "Hi", "tokens": [5]}, "data: {oops"])
    with pytest.raises(BackendError, match="malformed") as caught:
        backend.complete([1, 2], SETTINGS, [])
    assert caught.value.partial is not None and caught.value.partial.text == "Hi"


# llama-server writes U+2028, U+2029 and
# U+0085 raw inside its JSON, and httpx's iter_lines splits on them as str.splitlines does.
SEPARATORS = ["\u2028", "\u2029", "\u0085"]


def real_response(monkeypatch, chunks: list[bytes]):
    """httpx.stream returns a real httpx.Response whose body arrives in these chunks, so the
    backend's own reading of it is what's tested."""
    import contextlib

    import httpx

    from clarity_chat.backends import llama_cpp

    class Chunks(httpx.SyncByteStream):
        def __iter__(self):
            yield from chunks

    @contextlib.contextmanager
    def stream(*args, **kwargs):
        yield httpx.Response(200, stream=Chunks())

    monkeypatch.setattr(llama_cpp.httpx, "stream", stream)


def read_whole(backend):
    """The call's result; the reader refusing the stream fails the test on its own terms."""
    try:
        return backend.complete([1, 2], SETTINGS, [])
    except BackendError as e:
        pytest.fail(f"the stream was refused: {e}")


def sse(chunk: dict) -> bytes:
    import json

    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"


@pytest.mark.parametrize("separator", SEPARATORS, ids=["U+2028", "U+2029", "U+0085"])
def test_a_reply_holding_a_unicode_line_separator_is_read_whole(monkeypatch, root, separator):
    backend = fake_backend(monkeypatch, root, [])
    text = f"one{separator}two"
    final = {**FINAL, "prompt": f"asked{separator}here"}
    real_response(monkeypatch, [sse({"content": text, "tokens": [5, 6]}), sse(final)])
    result = read_whole(backend)
    assert result.text == text and result.token_ids == [5, 6]
    assert result.response["prompt"] == f"asked{separator}here"


def test_a_chunk_boundary_inside_a_character_and_crlf_line_ends(monkeypatch, root):
    """The body's chunks fall anywhere, inside a UTF-8 character too; a line may end "\r\n"."""
    backend = fake_backend(monkeypatch, root, [])
    body = (sse({"content": "a\u2028b", "tokens": [5]}) + sse(FINAL)).replace(b"\n", b"\r\n")
    cut = body.index("\u2028".encode()) + 1  # one byte into U+2028's three
    real_response(monkeypatch, [body[:cut], body[cut:]])
    result = read_whole(backend)
    assert result.text == "a\u2028b" and result.token_ids == [5]


def test_a_final_line_with_no_newline_is_read(monkeypatch, root):
    """As httpx's iter_lines does: a body whose last line has no "\\n" is still read."""
    backend = fake_backend(monkeypatch, root, [])
    real_response(monkeypatch, [sse({"content": "Hi", "tokens": [5]}), sse(FINAL).rstrip(b"\n")])
    assert read_whole(backend).text == "Hi"


def test_an_invalid_byte_reads_as_the_replacement_character(monkeypatch, root):
    """As httpx's decoder did (errors="replace"): U+FFFD in the text, never an exception."""
    backend = fake_backend(monkeypatch, root, [])
    real_response(monkeypatch, [b'data: {"content": "a\xffb", "tokens": [5]}\n\n', sse(FINAL)])
    assert read_whole(backend).text == "a\ufffdb"


def test_a_done_line_in_a_crlf_body_is_skipped(monkeypatch, root):
    """A "\\r" before "\\n" is dropped, so "data: [DONE]" reads as the end marker it is."""
    backend = fake_backend(monkeypatch, root, [])
    body = sse({"content": "Hi", "tokens": [5]}) + b"data: [DONE]\n\n" + sse(FINAL)
    real_response(monkeypatch, [body.replace(b"\n", b"\r\n")])
    assert read_whole(backend).text == "Hi"


def started_server(
    monkeypatch, root, startup, props_ok=True, on_change=None, build_info=None, models=None
):
    """A LlamaServer.start() with every outside step faked: what it launched, and the record.
    /v1/models answers `models`, else a model trained on 32,768 tokens; `launched["asked"]`
    holds the URLs it was asked at."""
    import json
    from pathlib import Path

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_server_config

    config = load_server_config(root)
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs", on_change)
    launched = {}

    def launch(argv, env):
        launched.update(argv=argv, env=env)
        server.output = [startup]
        exited = type("Exited", (), {"pid": 4242, "poll": lambda self: 0})()
        monkeypatch.setattr(server, "proc", exited)
        return None

    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"commit": config.llama_cpp_commit})
    monkeypatch.setattr(llama_cpp, "server_binary", lambda d: Path("llama-server"))
    monkeypatch.setattr(server, "_launch", launch)
    props = {
        "model_path": str(root / "model.gguf"),
        "default_generation_settings": {"n_ctx": config.ctx_size},
        "build_info": build_info or "b1-" + config.llama_cpp_commit[:7],
    }
    monkeypatch.setattr(server, "get_props", lambda: props)
    monkeypatch.setattr(server, "check_props", lambda p: [] if props_ok else ["n_ctx differs"])
    launched["asked"] = models_answer(monkeypatch, MODELS if models is None else models)
    record = server.start()
    return server, launched, json.dumps(record)


@pytest.mark.parametrize(
    ("printed", "launches", "said"),
    [
        (  # llama-server's own line when the port is taken (tools/server/server-http.cpp)
            f"{ERROR}srv         start: couldn't bind HTTP server socket, hostname: 127.0.0.1, "
            "port: 8080\n",
            3,
            "failed to start after retries",
        ),
        (  # another failure whose text says "address" and "bind"
            f"{PREFIX}print_info: general.name = Made-up Address Rebinder\n"
            f"{ERROR}main: failed to load the model\n",
            1,
            "failed to start: exited with code 1",
        ),
    ],
)
def test_only_a_taken_port_starts_the_server_again(monkeypatch, root, printed, launches, said):
    """A start is tried on a new port only when llama-server says it couldn't bind its port."""
    from pathlib import Path

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_server_config

    config = load_server_config(root)
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs", None)
    ports = []

    def launch(argv, env):
        ports.append(argv[argv.index("--port") + 1])
        server.output = [printed]
        return f"exited with code 1:\n{printed}"

    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"commit": config.llama_cpp_commit})
    monkeypatch.setattr(llama_cpp, "server_binary", lambda d: Path("llama-server"))
    monkeypatch.setattr(server, "_launch", launch)
    with pytest.raises(BackendError) as refused:
        server.start()
    assert len(ports) == launches, ports
    assert said in str(refused.value), str(refused.value)


@pytest.mark.parametrize(
    "props, problem",
    [
        ([], "/props isn't a JSON object"),
        ({"default_generation_settings": None}, "/props n_ctx is none,"),
        ({"default_generation_settings": []}, "/props n_ctx is none,"),
        ({"model_path": 5}, "/props model_path is 5"),
        ({"model_path": "/made-up\0.gguf"}, '/props model_path is "/made-up\\u0000.gguf"'),
        ({"model_path": "/made-up\ud800.gguf"}, '/props model_path is "/made-up\\ud800.gguf"'),
    ],
)
def test_a_malformed_props_names_its_problem_and_stops_the_server(
    monkeypatch, root, props, problem
):
    """A /props reply of another shape fails the start's check with the reason, and the
    server it started is stopped, as for any other problem the check finds. (Running, the
    made-up process, is defined with the memory tests below.)"""
    from pathlib import Path

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_server_config

    config = load_server_config(root)
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs")
    process = Running()

    def launch(argv, env):
        server.output = [STARTUP_GPU]
        server.proc = process  # ty: ignore[invalid-assignment]
        return None

    good = {
        "model_path": str(root / "model.gguf"),
        "default_generation_settings": {"n_ctx": config.ctx_size},
        "build_info": "b1-" + config.llama_cpp_commit[:7],
    }
    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"commit": config.llama_cpp_commit})
    monkeypatch.setattr(llama_cpp, "server_binary", lambda d: Path("llama-server"))
    monkeypatch.setattr(server, "_launch", launch)
    monkeypatch.setattr(server, "get_props", lambda: {**good, **props} if props else props)
    with pytest.raises(Exception) as refused:
        server.start()
    error = refused.value
    assert isinstance(error, BackendError), repr(error)
    assert str(error).startswith("llama-server isn't the server Clarity started: "), error
    assert problem in str(error), error
    assert process.code is not None and server not in llama_cpp.RUNNING  # stopped


def test_graph_splits_are_read_from_startup_output():
    same = (
        "0.00.062.265 I sched_reserve: graph: nodes = 1131, splits = 2, input objects = 3, "
        "input tensors = 4"
    )
    assert graph_splits(same) == {"prompt": 2, "reply": 2}
    differ = (
        "0.00.062.265 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 1131 / 1100, "
        "splits = 2 / 3, input objects = 3, input tensors = 4"
    )
    assert graph_splits(differ) == {"prompt": 2, "reply": 3}
    assert graph_splits("no such line") is None


def test_end_of_reply_tokens_are_logged(monkeypatch, root):
    _, _, record = started_server(monkeypatch, root, STARTUP_GPU)
    assert '"eog_tokens": [{"id": 100257, "text": "<|endoftext|>"}, {"id": 100265' in record
    windows = STARTUP_GPU.replace("\n", "\r\n")
    assert [t["id"] for t in eog_tokens(windows) or []] == [100257, 100265]
    assert eog_tokens("no such line") is None  # not found, which isn't "no end tokens"


def models_answer(monkeypatch, body) -> list[str]:
    """llama-server's /v1/models answering `body`: the URLs asked."""
    import httpx

    from clarity_chat.backends import llama_cpp

    asked = []

    def get(url, **kwargs):
        asked.append(url)
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))

    monkeypatch.setattr(llama_cpp.httpx, "get", get)
    return asked


def test_a_start_records_the_size_the_model_was_trained_on(monkeypatch, root):
    """From /v1/models' meta, so the page offers only the sizes the model takes."""
    import json

    meta = {"n_ctx": 4096, "n_ctx_train": 8192, "n_vocab": 49152}
    body = {"object": "list", "data": [{"id": "m", "meta": meta}]}
    server, launched, record = started_server(monkeypatch, root, STARTUP_GPU, models=body)
    assert (json.loads(record).get("n_ctx_train"), launched["asked"]) == (
        8192,
        [f"{server.url}/v1/models"],
    )


@pytest.mark.parametrize(
    "body",
    [
        {"data": []},
        {"data": [{"id": "m"}]},
        {"data": [{"id": "m", "meta": {"n_ctx_train": "8192"}}]},
        {"data": [{"id": "m", "meta": {"n_ctx_train": True}}]},
        {"data": [{"id": "m", "meta": {"n_ctx_train": 0}}]},
        {"data": [{"id": "m", "meta": {"n_ctx_train": -4096}}]},
        [],
    ],
    ids=["no-model", "no-meta", "not-a-number", "true", "zero", "negative", "not-an-object"],
)
def test_a_start_whose_model_list_has_no_trained_size_says_so(monkeypatch, root, body):
    """The size only caps the page's presets, so the start goes on: its record has null and
    a warning that says why, rather than a guess. A size must be a whole number above 0:
    true isn't one, 0 would read as not known, and a negative one would offer no preset."""
    import json

    stopped, record = None, "{}"
    try:
        _, _, record = started_server(monkeypatch, root, STARTUP_GPU, models=body)
    except BackendError as e:
        stopped = str(e)
    assert stopped is None
    start = json.loads(record)
    said = [w for w in start["warnings"] if "/v1/models" in w]
    assert (start["n_ctx_train"], len(said)) == (None, 1)
    assert said[0].startswith(
        "llama-server's /v1/models didn't give the size this model was trained on: its answer "
        "holds no n_ctx_train in data[0].meta: "
    ), said
    assert said[0].endswith(". The Context row offers every size."), said


def test_the_server_key_goes_in_the_environment_and_is_never_logged(monkeypatch, root):
    server, launched, record = started_server(monkeypatch, root, STARTUP_GPU)
    assert launched["env"]["LLAMA_API_KEY"] == server.api_key
    assert server.api_key not in " ".join(launched["argv"])
    assert server.api_key not in record
    assert '"api_key": "random per start; value not logged"' in record
    assert {"--no-slots", "--no-webui"} <= set(launched["argv"])
    assert server.headers == {"Authorization": f"Bearer {server.api_key}"}


def test_clarity_s_own_flags_come_last_so_no_configured_flag_overrides_them(monkeypatch, root):
    _, launched, _ = started_server(monkeypatch, root, STARTUP_GPU)
    argv = launched["argv"]
    assert argv[-6:-4] == ["--host", "127.0.0.1"] and argv[-4] == "--port"
    assert argv[-2:] == ["--no-slots", "--no-webui"]


def test_each_start_draws_a_new_key(monkeypatch, root):
    first, _, _ = started_server(monkeypatch, root, STARTUP_GPU)
    second, _, _ = started_server(monkeypatch, root, STARTUP_GPU)
    assert first.api_key != second.api_key


def test_the_key_suffix_line_is_redacted_in_the_output_and_the_server_log(root):
    import io

    from clarity_chat.backends.llama_cpp import LlamaServer
    from clarity_chat.profiles import load_server_config

    server = LlamaServer(load_server_config(root), root / "model.gguf", root / "logs")
    server.log_path.parent.mkdir(parents=True)
    lines = b"main: loading model\nsrv          init: api_keys: ****Wx9z\nmain: ready\n"
    server._drain(io.BytesIO(lines))
    for text in (server.output_text(), server.log_path.read_text(encoding="utf-8")):
        assert "Wx9z" not in text
        assert "api_keys: (redacted by Clarity)" in text
        assert "main: ready" in text


def test_the_context_size_goes_into_the_servers_flags_and_a_new_size_restarts(monkeypatch, root):
    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_models, load_server_config

    sizes = []

    def start(server):
        sizes.append(server.config.flags["ctx-size"])
        server.hold()
        server.proc = type("Running", (), {"poll": lambda self: None})()
        return {}

    monkeypatch.setattr(llama_cpp.LlamaServer, "start", start)
    monkeypatch.setattr(llama_cpp.LlamaServer, "stop", lambda server: None)
    backend = llama_cpp.LlamaCppBackend(load_server_config(root), root / "logs")
    model = load_models(root)["tiny"]
    (root / "m.gguf").write_bytes(b"weights")
    backend.start(model, root / "m.gguf", 16384)
    assert backend.n_ctx == 16384 and backend.config.ctx_size == 8192  # server.toml untouched
    assert backend.start(model, root / "m.gguf", 16384) is None
    backend.start(model, root / "m.gguf", 4096)
    assert sizes == [16384, 4096]


def test_a_file_replaced_under_a_running_server_restarts_it(monkeypatch, root):
    """`fetch` replaces a GGUF by rename, so the path stays the same while the bytes change.
    The running server still has the old file open."""
    import os

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_models, load_server_config

    started = []

    def start(server):
        started.append(server.gguf)
        server.hold()
        server.proc = type("Running", (), {"poll": lambda self: None})()
        return {}

    monkeypatch.setattr(llama_cpp.LlamaServer, "start", start)
    monkeypatch.setattr(llama_cpp.LlamaServer, "stop", lambda server: None)
    backend = llama_cpp.LlamaCppBackend(load_server_config(root), root / "logs")
    model = load_models(root)["tiny"]
    weights = root / "m.gguf"
    weights.write_bytes(b"old weights")
    backend.start(model, weights, 8192)
    assert backend.start(model, weights, 8192) is None  # the same file: kept
    fetched = root / "m.gguf.part"
    fetched.write_bytes(b"new weights")
    os.replace(fetched, weights)
    assert backend.start(model, weights, 8192) is not None
    assert len(started) == 2


def test_a_size_above_the_training_context_names_the_limit(monkeypatch, root):
    from clarity_chat.profiles import ConfigError

    warning = (
        "srv    load_model: the slot context (65536) exceeds the training context of the "
        "model (32768) - capping\n"
    )
    with pytest.raises(ConfigError, match=r"trained on \(32768 tokens\).*32768 or less"):
        started_server(monkeypatch, root, STARTUP_GPU + warning, props_ok=False)


def test_a_cancel_is_checked_between_stream_lines(monkeypatch, root):
    import threading

    cancel = threading.Event()
    cancel.set()  # set while llama-server is still reading the prompt: only pings so far
    backend = fake_backend(monkeypatch, root, [": ping", {"content": "Hi", "tokens": [5]}, FINAL])
    result = backend.complete([1, 2], SETTINGS, [], cancel=cancel)
    assert (result.stop_type, result.cancelled_during, result.text) == ("cancelled", "prompt", "")

    cancel = threading.Event()
    lines = [{"content": "Hi", "tokens": [5]}, {"content": "!", "tokens": [6]}, FINAL]
    backend = fake_backend(monkeypatch, root, lines)
    result = backend.complete(
        [1, 2], SETTINGS, [], on_text=lambda text, ids: cancel.set(), cancel=cancel
    )
    assert (result.stop_type, result.cancelled_during, result.text) == ("cancelled", "reply", "Hi")
    assert result.flags == ["cancelled"]


# OLMo 3 7B at ctx-size 32768, flash attention off, on an M2 Max (measured by test_measure.py's
# memory test).
STARTUP_OLMO_32K = loading(
    buffers=f"{PREFIX}load_tensors: offloaded 33/33 layers to GPU\n"
    f"{PREFIX}load_tensors:   CPU_Mapped model buffer size =   783.42 MiB\n"
    f"{PREFIX}load_tensors:  MTL0_Mapped model buffer size = 13137.44 MiB\n"
) + loaded(
    f"{PREFIX}sched_reserve:       MTL0 compute buffer size =  2193.01 MiB\n"
    f"{PREFIX}sched_reserve:        CPU compute buffer size =   137.02 MiB\n",
    kv=f"{PREFIX}llama_kv_cache:       MTL0 KV buffer size =  4096.00 MiB\n"
    f"{PREFIX}llama_kv_cache:       MTL0 KV buffer size =  1728.00 MiB\n",
)


def test_memory_use_sums_each_gpus_buffers():
    from clarity_chat.backends.llama_cpp import memory_use

    memory = memory_use(STARTUP_OLMO_32K, device_placement(STARTUP_OLMO_32K))
    assert memory == [
        {
            "device": "MTL0",
            "limit_mib": 25558,
            "model_mib": 13137.44,
            "kv_mib": 5824.0,  # the full-attention layers' cache grows with ctx; the SWA one not
            "compute_mib": 2193.01,
            "total_mib": 21154.45,
        }
    ]


def test_more_than_the_gpu_had_free_is_refused_on_metal_only():
    from clarity_chat.backends.llama_cpp import memory_problem

    over = {"device": "MTL0", "limit_mib": 20000, "model_mib": 13137.44}
    over |= {"kv_mib": 5824.0, "compute_mib": 2193.01, "total_mib": 21154.45}
    problem = memory_problem(32768, [over])
    assert problem is not None
    assert "At ctx_size 32768, the model needs 21,154 MiB" in problem
    assert "recommended maximum for this GPU, 20,000 MiB. Lower ctx_size" in problem
    assert memory_problem(32768, [{**over, "device": "CUDA0"}]) is None  # logged only
    assert memory_problem(32768, [{**over, "limit_mib": 25558}]) is None
    too_big = {**over, "limit_mib": 12000}  # the model alone is over the limit
    assert "no ctx_size fits" in (memory_problem(8192, [too_big]) or "")


def test_the_memory_figures_are_logged_and_an_overflow_stops_the_server(monkeypatch, root):
    from clarity_chat.profiles import ConfigError

    _, _, record = started_server(monkeypatch, root, STARTUP_OLMO_32K)
    assert '"memory": [{"device": "MTL0", "limit_mib": 25558' in record
    tight = STARTUP_OLMO_32K.replace("25558 MiB free", "20000 MiB free")
    with pytest.raises(ConfigError, match="recommended maximum for this GPU, 20,000 MiB"):
        started_server(monkeypatch, root, tight)


def test_the_server_is_recorded_when_launched_and_cleared_once_it_exits(root):
    import dataclasses
    import sys

    from clarity_chat.backends.llama_cpp import LlamaServer
    from clarity_chat.profiles import load_server_config

    config = dataclasses.replace(load_server_config(root), startup_timeout_s=0.5)
    heard = []
    server = LlamaServer(config, root / "model.gguf", root / "logs", heard.append)
    server.log_path.parent.mkdir(parents=True)
    server.port = 1  # nothing answers /health there: the launch times out and stops it
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert server._launch(sleeper, dict(__import__("os").environ)) is not None
    assert heard[0] == {
        "port": 1,
        "pid": heard[0]["pid"],
        "api_key": server.api_key,
        "model_path": str(root / "model.gguf"),
    }
    assert heard[-1] is None and server.proc is not None and server.proc.poll() is not None


def test_the_server_log_is_readable_only_by_you(root):
    """llama-server's output can hold prompt text, so its log is private like the chat's."""
    import io
    import os

    from clarity_chat.backends.llama_cpp import LlamaServer
    from clarity_chat.profiles import load_server_config

    server = LlamaServer(load_server_config(root), root / "model.gguf", root / "logs")
    server.log_path.parent.mkdir(parents=True)
    server._drain(io.BytesIO(b"main: ready\n"))
    if os.name != "nt":
        assert server.log_path.stat().st_mode & 0o777 == 0o600


# Each setting and the request field that carries it.
REQUEST_FIELD = {
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "repeat_penalty": "repeat_penalty",
    "repeat_last_n": "repeat_last_n",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "seed": "seed",
    "max_tokens": "n_predict",
    "samplers": "samplers",
    "logprobs": "n_probs",
}


def any_settings():
    from hypothesis import strategies as st

    unit = st.floats(0, 1, allow_nan=False)
    return st.fixed_dictionaries(
        {
            "temperature": st.floats(0, 2, allow_nan=False),
            "top_k": st.integers(0, 200),
            "top_p": unit,
            "min_p": unit,
            "repeat_penalty": st.floats(0.5, 2, allow_nan=False),
            "repeat_last_n": st.integers(0, 512),
            "presence_penalty": st.floats(-2, 2, allow_nan=False),
            "frequency_penalty": st.floats(-2, 2, allow_nan=False),
            "seed": st.integers(0, 2**31 - 1),
            "max_tokens": st.integers(1, 4096),
            "samplers": st.permutations(["top_k", "top_p", "min_p", "temperature"]),
            "logprobs": st.integers(0, 20),
        }
    )


def test_each_setting_reaches_its_own_request_field():
    """What the record says was set is what was sent: no swapped field, no fixed value. The
    echo check can't catch either, since it compares the request with the server's echo."""
    from hypothesis import given
    from hypothesis import settings as hypothesis_settings

    @hypothesis_settings(max_examples=200, deadline=None)
    @given(any_settings())
    def check(settings):
        request = build_request([1], settings, ["\nUser:"])
        for name, field in REQUEST_FIELD.items():
            assert request[field] == settings[name], (name, field)

    check()


# --- the memory check beside the other server. Metal's "MiB free"
# counts only this process (memory_use's docstring), so the second server to start adds the
# running one's logged total. Made-up startup logs.


def startup_using(limit: int, model: float, kv: float, compute: float) -> str:
    return loading(
        devices=DEVICE_LINES.replace("25558 MiB", f"{limit} MiB"),
        buffers=f"{PREFIX}load_tensors: offloaded 31/31 layers to GPU\n"
        f"{PREFIX}load_tensors:  MTL0_Mapped model buffer size = {model:.2f} MiB\n",
    ) + loaded(
        f"{PREFIX}sched_reserve:       MTL0 compute buffer size = {compute:.2f} MiB\n",
        kv=f"{PREFIX}llama_kv_cache:       MTL0 KV buffer size = {kv:.2f} MiB\n",
    )


CHAT_9000 = startup_using(10700, 7000, 1200, 800)  # 9,000 MiB
CHAT_8000 = startup_using(10700, 6000, 1200, 800)  # 8,000 MiB
EMBEDDER_1800 = startup_using(10700, 1100, 0, 700)  # 1,800 MiB


class Running:
    """A llama-server process that hasn't exited, until it's stopped."""

    pid = 4242

    def __init__(self) -> None:
        self.code = None

    def poll(self):
        return self.code

    def terminate(self) -> None:
        self.code = 0

    def wait(self, timeout=None):
        return self.code


def running_server(monkeypatch, root, startup, embedder=False):
    """A LlamaServer.start() that leaves its made-up process running (the chat server, or
    with the embedder's flags the embedder): the server, or the ConfigError it raised."""
    import dataclasses
    from pathlib import Path

    from clarity_chat.backends import llama_cpp
    from clarity_chat.documents.embedder import FLAGS
    from clarity_chat.profiles import ConfigError, load_server_config

    config = load_server_config(root)
    if embedder:
        config = dataclasses.replace(config, flags=dict(FLAGS))
    else:  # not the embedder's 8,192, so a mix-up of the two shows
        config = dataclasses.replace(config, flags={**config.flags, "ctx-size": CHAT_CTX})
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs", None)

    def launch(argv, env):
        server.output = [startup]
        server.proc = Running()  # ty: ignore[invalid-assignment]
        return None

    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"commit": config.llama_cpp_commit})
    monkeypatch.setattr(llama_cpp, "server_binary", lambda d: Path("llama-server"))
    monkeypatch.setattr(server, "_launch", launch)
    props = {"build_info": "b1-" + config.llama_cpp_commit[:7]}
    monkeypatch.setattr(server, "get_props", lambda: props)
    monkeypatch.setattr(server, "check_props", lambda p: [])
    monkeypatch.setattr(server, "get_models", lambda: MODELS)
    try:
        server.start()
    except ConfigError as e:
        return e
    return server


CHAT_CTX = 4096


@pytest.fixture
def two_servers(monkeypatch, root):  # conftest's no_running_servers empties RUNNING first
    return lambda startup, embedder=False: running_server(monkeypatch, root, startup, embedder)


BOTH = (
    "Meaning search's embedder needs 1,800 MiB of GPU memory and the chat model 9,000 MiB at "
    "ctx_size {ctx}. Together that's 10,800 MiB, more than Metal's recommended maximum for "
    "this GPU, 10,700 MiB. Use a smaller chat model or a lower ctx_size. Or search by words: set "
    'search_method to "words".'
)


def test_the_embedder_s_start_counts_the_running_chat_server(two_servers, root):
    """A chat server at 9,000 MiB of a 10,700 MiB limit, then the embedder
    at 1,800: each fits alone, the two don't. The refusal names both figures and only ways
    out the user can take (never the embedder's fixed 8,192)."""

    chat = two_servers(CHAT_9000)
    assert not isinstance(chat, Exception), chat
    refused = two_servers(EMBEDDER_1800, embedder=True)
    assert isinstance(refused, Exception), "the embedder started"
    assert str(refused) == BOTH.format(ctx=CHAT_CTX)
    assert chat.proc.poll() is None  # the chat server keeps running


def test_the_chat_server_s_start_counts_the_running_embedder(two_servers, root):

    embedder = two_servers(EMBEDDER_1800, embedder=True)
    assert not isinstance(embedder, Exception), embedder
    refused = two_servers(CHAT_9000)
    assert isinstance(refused, Exception), "the chat server started"
    assert str(refused) == BOTH.format(ctx=CHAT_CTX)


def test_two_servers_under_the_limit_both_start(two_servers):
    assert not isinstance(two_servers(CHAT_8000), Exception)
    assert not isinstance(two_servers(EMBEDDER_1800, embedder=True), Exception)


def test_a_chat_server_that_exited_on_its_own_isn_t_counted(two_servers):
    """A crash isn't a stop(), so only the process's state says it."""
    chat = two_servers(CHAT_9000)
    chat.proc.code = 1  # exited, never stopped
    assert not isinstance(two_servers(EMBEDDER_1800, embedder=True), Exception)


def test_a_stopped_server_isn_t_counted(two_servers):
    chat = two_servers(CHAT_9000)
    chat.stop()
    assert not isinstance(two_servers(EMBEDDER_1800, embedder=True), Exception)


EMBEDDER_ALONE = (
    "Meaning search's embedder needs 1,800 MiB of GPU memory, more than Metal's "
    'recommended maximum for this GPU, 1,500 MiB. Search by words: set search_method to "words".'
)


def test_the_embedder_alone_over_the_limit_isn_t_told_to_lower_its_ctx_size(two_servers):
    refused = two_servers(startup_using(1500, 1100, 0, 700), embedder=True)
    assert isinstance(refused, Exception), "the embedder started"
    assert str(refused) == EMBEDDER_ALONE


def test_the_embedder_alone_over_the_limit_beside_a_chat_server_says_only_its_way_out(
    two_servers,
):
    """With a chat server running, an embedder over the limit by itself isn't told to use a
    smaller chat model or a lower ctx_size, which can't help it. It gets the embedder-alone
    sentence."""
    chat = two_servers(startup_using(1500, 500, 100, 200))  # 800 MiB: fits alone
    assert not isinstance(chat, Exception), chat
    refused = two_servers(startup_using(1500, 1100, 0, 700), embedder=True)
    assert isinstance(refused, Exception), "the embedder started"
    assert str(refused) == EMBEDDER_ALONE


def test_the_start_refuses_a_llama_cpp_folder_whose_git_can_t_be_read_inside_a_repository(
    root, repo_around, monkeypatch
):
    """git_state doesn't walk up from a llama.cpp folder with an empty .git to the
    repository around it, which would name that repository's commit as llama.cpp's.
    It refuses, saying the folder isn't a git checkout of its own. Real git."""
    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import ConfigError, load_server_config

    config = load_server_config(root)
    (config.llama_cpp_dir / ".git").mkdir(parents=True)
    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs")
    with pytest.raises(ConfigError) as refused:
        server.start()
    assert repo_around[:12] not in str(refused.value)
    assert "not a git checkout of its own" in str(refused.value)
    assert server.proc is None


@pytest.mark.parametrize(
    "system, machine, then",
    [
        (
            "Darwin",
            "arm64",
            "Setup fetches and builds that commit: quit Clarity, then, in a new terminal "
            "window, in Clarity's folder, run: uv run --group setup clarity setup. If you built "
            "llama.cpp yourself, check out that commit and build it again.",
        ),
        ("Linux", "x86_64", "Check out that commit and rebuild."),
        ("Darwin", "x86_64", "Check out that commit and rebuild."),
    ],
    ids=["mac", "linux", "intel-mac"],
)
def test_a_start_at_another_commit_says_how_to_move_to_it(root, monkeypatch, system, machine, then):
    """llama.cpp's checkout isn't at the pin, as after a move to a new release whose
    setup wasn't run. On a Mac with Apple silicon the refusal names `clarity setup`, which
    fetches and builds the pin, with the line to run it once Clarity is quit (setup refuses
    while Clarity runs), and the way for a checkout you built. Setup runs nowhere else."""
    import platform

    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import ConfigError, load_server_config

    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    config = load_server_config(root)
    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"commit": "0" * 40})
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs")
    with pytest.raises(ConfigError) as refused:
        server.start()
    assert str(refused.value) == (
        f"{config.llama_cpp_dir} is at {'0' * 40}, but server.toml pins "
        f"{config.llama_cpp_commit}. {then}"
    )
    assert server.proc is None


def test_a_checkout_git_can_t_read_is_refused_before_a_start(root, monkeypatch):
    """With no commit to read, the start can't check the checkout against the pin, and
    says how to put it right."""
    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import ConfigError, load_server_config

    config = load_server_config(root)
    monkeypatch.setattr(llama_cpp, "llama_config_files", lambda: [])
    monkeypatch.setattr(llama_cpp, "git_state", lambda d: {"error": "not a git checkout"})
    server = llama_cpp.LlamaServer(config, root / "model.gguf", root / "logs")
    with pytest.raises(ConfigError) as refused:
        server.start()
    assert str(refused.value) == (
        f"{config.llama_cpp_dir} has no commit git can read (not a git checkout), so Clarity "
        "can't check it against the commit server.toml pins, "
        f"{config.llama_cpp_commit}. Check out that commit there and rebuild."
    )
    assert server.proc is None


def test_a_server_that_stopped_is_named_as_the_one_clarity_started(root):
    """The start's check names a stopped server as the process Clarity started."""
    from clarity_chat.backends import llama_cpp
    from clarity_chat.profiles import load_server_config

    server = llama_cpp.LlamaServer(load_server_config(root), root / "model.gguf", root / "logs")
    server.proc = None
    assert "the llama-server process Clarity started isn't running" in server.check_props({})
