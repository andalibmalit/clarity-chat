"""The checks after a llama.cpp call: each fails when the server leaves its value out or
reports another one, and the reply is kept. Made-up text only."""

from __future__ import annotations

import json

import pytest

from clarity_chat.backends import llama_cpp
from clarity_chat.backends.llama_cpp import (
    EXPECTED_UNSENT,
    NEUTRAL_REQUEST,
    NOT_ECHOED,
    LlamaCppBackend,
    build_request,
    check_generation_settings,
)
from clarity_chat.logs import read_records
from clarity_chat.profiles import load_server_config
from clarity_chat.session import Session
from tests.contract import SHAPES
from tests.fake_llama import fake_llama, startup
from tests.fakes import echoed
from tests.test_llama_cpp import FINAL, SETTINGS, ExitedServer, FakeStream

# --- which keys the real server reports ---

GOLDEN = SHAPES.parent / "golden"


def reported() -> set[str]:
    """The `generation_settings` keys llama-server reported on the live tier."""
    shapes = json.loads(SHAPES.read_text(encoding="utf-8"))
    return set(shapes["llama.cpp"]["eos"]["keys"]["generation_settings"])


def test_the_fields_not_echoed_are_the_sent_ones_the_live_server_left_out():
    sent = set(build_request([1], SETTINGS, [])) - {"prompt"}
    assert sent - reported() == NOT_ECHOED
    assert NOT_ECHOED <= sent
    fixed = {name for name, value in EXPECTED_UNSENT.items() if value is not None}
    assert fixed <= reported()


def test_every_logged_llama_cpp_request_key_is_echoed_or_known_not_to_be():
    """So replaying an old call can't newly fail the echo check on a key of its own. (The
    request's keys don't depend on the profile, so today's build covers every profile.)"""
    logs = sorted(GOLDEN.glob("*.jsonl"))
    assert len(logs) >= 19
    for log in logs:
        for record in read_records(log):
            if record["type"] != "call" or record["backend"]["backend"] == "transformers":
                continue
            unknown = set(record.get("request") or {}) - {"steering"} - reported() - NOT_ECHOED
            assert not unknown, (log.name, record["call_id"], unknown)


# --- the echo check, on its own ---


def test_an_empty_echo_fails_and_names_every_key_it_should_hold():
    request = build_request([1], SETTINGS, [])
    check = check_generation_settings(request, {})["settings_echo"]
    assert not check["ok"]
    # Every key the real server reports, but the two it reports without a fixed value.
    assert set(check["mismatched"]) == set(echoed(request)) - {"chat_format", "reasoning_format"}
    assert check["mismatched"]["temperature"] == {"sent": 0.6}
    assert check["mismatched"]["max_tokens"] == {"expected": 1024}


def test_an_echo_without_three_sent_keys_names_those_three():
    request = build_request([1], SETTINGS, [])
    gs = echoed(request)
    for name in ("temperature", "seed", "samplers"):
        del gs[name]
    check = check_generation_settings(request, gs)["settings_echo"]
    assert check == {
        "ok": False,
        "mismatched": {
            "temperature": {"sent": 0.6},
            "seed": {"sent": 42},
            "samplers": {"sent": ["top_k", "top_p", "min_p", "temperature"]},
        },
    }


def test_a_server_that_reports_another_seed_fails_on_the_seed():
    request = build_request([1], SETTINGS, [])
    check = check_generation_settings(request, {**echoed(request), "seed": 7})["settings_echo"]
    assert check == {"ok": False, "mismatched": {"seed": {"sent": 42, "got": 7}}}


# --- one call through the backend, the server's final chunk changed ---


class StaysUp:
    def poll(self) -> int | None:
        return None


class RunningServer(ExitedServer):
    """A server whose process is running before and after the reply."""

    def __init__(self) -> None:
        super().__init__()
        self.proc = StaysUp()


def backend_with(monkeypatch, root, final: dict) -> tuple[LlamaCppBackend, list[dict]]:
    """The llama.cpp backend on a running fake server whose reply is "Hi" then `final`.
    Returns the backend and the list each sent request body is added to."""
    backend = LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", RunningServer())
    lines = ["data: " + json.dumps(chunk) for chunk in ({"content": "Hi", "tokens": [5]}, final)]
    sent: list[dict] = []

    def stream(*args, **kwargs):
        sent.append(kwargs["json"])
        return FakeStream(lines)

    monkeypatch.setattr(llama_cpp.httpx, "stream", stream)
    return backend, sent


def whole_final(request: dict) -> dict:
    """The final chunk of a reply to [1, 2] with every check's value as it should be."""
    return {**FINAL, "prompt": "made up", "generation_settings": echoed(request)}


def test_an_empty_echo_in_the_stream_fails_the_call_and_keeps_the_reply(monkeypatch, root):
    final = {**FINAL, "prompt": "made up", "generation_settings": {}}
    backend, _ = backend_with(monkeypatch, root, final)
    result = backend.complete([1, 2], SETTINGS, [])
    assert result.text == "Hi"
    assert "check_failed:settings_echo" in result.flags
    assert result.checks["settings_echo"]["mismatched"]["seed"] == {"sent": 42}


def test_a_whole_final_chunk_passes_every_check(monkeypatch, root):
    final = whole_final(build_request([1, 2], SETTINGS, []))
    backend, _ = backend_with(monkeypatch, root, final)
    result = backend.complete([1, 2], SETTINGS, [])
    assert [f for f in result.flags if f.startswith("check_failed")] == []


@pytest.mark.parametrize(
    ("timings", "logged"),
    [({}, None), ({"cache_n": 3}, 3)],
    ids=["cache_n missing", "cache_n 3"],
)
def test_no_cache_reuse_fails_unless_the_server_reports_zero(monkeypatch, root, timings, logged):
    final = {**whole_final(build_request([1, 2], SETTINGS, [])), "timings": timings}
    backend, _ = backend_with(monkeypatch, root, final)
    result = backend.complete([1, 2], SETTINGS, [])
    assert result.checks["no_cache_reuse"] == {"ok": False, "cache_n": logged}
    assert "check_failed:no_cache_reuse" in result.flags


@pytest.mark.parametrize("server", [3, None], ids=["off by one", "missing"])
def test_tokens_evaluated_fails_unless_it_is_the_prompts_length(monkeypatch, root, server):
    final = whole_final(build_request([1, 2], SETTINGS, []))
    if server is None:
        del final["tokens_evaluated"]
    else:
        final["tokens_evaluated"] = server
    backend, _ = backend_with(monkeypatch, root, final)
    result = backend.complete([1, 2], SETTINGS, [])
    assert result.checks["tokens_evaluated"] == {"ok": False, "client": 2, "server": server}
    assert "check_failed:tokens_evaluated" in result.flags


def test_a_replay_sends_the_logged_request_not_todays(monkeypatch, root):
    """A logged request whose neutral values differ from today's table, one changed and one
    absent, is sent as logged, with the prompt and without its steering key."""
    logged = {k: v for k, v in build_request([1, 2], SETTINGS, []).items() if k != "prompt"}
    logged["typical_p"] = 0.5
    del logged["n_indent"]
    logged["steering"] = None
    backend, sent = backend_with(monkeypatch, root, whole_final(logged))
    result = backend.complete([1, 2], SETTINGS, [], request=logged)
    without_steering = {k: v for k, v in logged.items() if k != "steering"}
    assert sent == [{**without_steering, "prompt": [1, 2]}]
    assert result.request == logged
    assert result.backend_settings == {
        k: {"value": logged[k], "origin": "backend"} for k in NEUTRAL_REQUEST if k in logged
    }


# --- one call through a session, on the fake llama-server ---


@pytest.fixture
def llama(monkeypatch, fetched_root, chat_tokenizer):
    """A session on the real llama.cpp backend: (session, what the fake server saw)."""
    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    session.new_conversation("chat")
    yield session, seen
    session.close()


def test_a_final_chunk_with_no_settings_fails_settings_echo(llama):
    session, seen = llama
    seen["final"] = lambda final: final.pop("generation_settings")
    record = session.say("Hello there").record
    assert "check_failed:settings_echo" in record["flags"]
    assert record["output_text"] == " ok"


def test_a_final_chunk_with_no_prompt_fails_prompt_echo(llama):
    session, seen = llama
    seen["final"] = lambda final: final.pop("prompt")
    record = session.say("Hello there").record
    assert "check_failed:prompt_echo" in record["flags"]
    assert record["checks"]["prompt_echo"]["ok"] is False
    assert record["output_text"] == " ok"


def test_a_plain_call_on_the_fake_server_fails_no_check(llama):
    session, _ = llama
    record = session.say("Hello there").record
    assert [f for f in record["flags"] if f.startswith("check_failed")] == []
    assert record["checks"]["prompt_echo"] == {"ok": True}
