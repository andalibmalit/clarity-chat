"""Token probabilities on llama.cpp: the request asks for them as `logprobs` says, and each
token's entry from the server is read, checked and recorded in the shape Transformers writes.
The chunks are ones llama-server sent (fixtures/llama_cpp_probs.json); other text is made up."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import pytest

from clarity_chat.backends import Result, llama_cpp
from clarity_chat.backends.llama_cpp import (
    LlamaCppBackend,
    build_request,
    check_generation_settings,
)
from clarity_chat.profiles import ConfigError, load_server_config
from clarity_chat.session import Session
from tests.conftest import FIXTURES
from tests.fake_llama import fake_llama, startup
from tests.fakes import echoed
from tests.test_call_checks import RunningServer
from tests.test_llama_cpp import FINAL, SETTINGS, FakeStream

SAVED = json.loads((FIXTURES / "llama_cpp_probs.json").read_text(encoding="utf-8"))
CHUNKS: list[dict[str, Any]] = SAVED["chunks"]
OFF = {**SETTINGS, "logprobs": 0}
ON = {**SETTINGS, "logprobs": SAVED["n_probs"]}
VIEW = "raw logits, before any sampler"


def call(monkeypatch, root, chunks: list[dict], settings: dict = ON) -> Result:
    """One call on a running fake server that streams `chunks`, then a final chunk whose
    every other check passes."""
    backend = LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", RunningServer())
    request = build_request([1, 2], settings, SAVED["stop"])
    final = {
        **FINAL,
        "tokens_predicted": sum(len(c["tokens"]) for c in chunks),
        "prompt": "made up",
        "generation_settings": echoed(request),
    }
    lines = ["data: " + json.dumps(chunk) for chunk in [*chunks, final]]
    monkeypatch.setattr(llama_cpp.httpx, "stream", lambda *args, **kwargs: FakeStream(lines))
    return backend.complete([1, 2], settings, SAVED["stop"])


def changed(at: int, change) -> list[dict]:
    """The saved chunks, with the one at `at` changed by `change`."""
    chunks = copy.deepcopy(CHUNKS)
    change(chunks[at])
    return chunks


# --- the request ---


def test_logprobs_sets_n_probs_in_the_place_it_always_had():
    on, off = build_request([1], ON, []), build_request([1], OFF, [])
    assert (on["n_probs"], on["post_sampling_probs"]) == (5, False)
    assert off["n_probs"] == 0
    assert list(on) == list(off)


def test_with_logprobs_off_the_request_is_the_one_sent_before_probabilities_ran():
    """Saved before llama.cpp gave probabilities: the same keys, values and order."""
    sent = build_request([1, 2, 3], OFF, ["\nUser:"])
    saved = (FIXTURES / "llama_cpp_request.json").read_text(encoding="utf-8")
    assert json.dumps(sent, indent=1) + "\n" == saved


def test_the_settings_echo_covers_n_probs():
    request = build_request([1], ON, [])
    check = check_generation_settings(request, {**echoed(request), "n_probs": 0})
    assert check["settings_echo"] == {"ok": False, "mismatched": {"n_probs": {"sent": 5, "got": 0}}}


@pytest.mark.parametrize("settings", [OFF, ON], ids=["logprobs-0", "logprobs-5"])
def test_n_probs_isnt_a_fixed_backend_setting(monkeypatch, root, settings):
    result = call(monkeypatch, root, CHUNKS, settings)
    assert result.request["n_probs"] == settings["logprobs"]
    assert "n_probs" not in result.backend_settings


# --- what the server sent with each token ---


def test_each_token_gets_the_entry_the_server_sent_with_it(monkeypatch, root):
    result = call(monkeypatch, root, CHUNKS)
    assert result.token_ids == [788, 253, 1165, 28, 37209, 3102]
    assert result.checks.get("logprobs") == {"ok": True}
    assert not [flag for flag in result.flags if flag.startswith("check_failed")]
    expected = [
        {
            "id": entry["id"],
            "logprob": entry["logprob"],
            "top": [[alt["id"], alt["logprob"]] for alt in entry["top_logprobs"]],
        }
        for chunk in CHUNKS
        for entry in chunk["completion_probabilities"]
    ]
    assert result.logprobs == {"view": VIEW, "n": 5, "tokens": expected}


def test_a_held_back_token_and_the_token_after_it_are_read_by_their_ids(monkeypatch, root):
    """The second token is held back as a possible start of a stop string: its chunk has no
    text and its entry no token or bytes. The next chunk's entry has both tokens' text. Each
    entry is read by its ID, so each token gets its own numbers."""
    assert (CHUNKS[1]["content"], CHUNKS[1]["completion_probabilities"][0]["bytes"]) == ("", [])
    assert CHUNKS[2]["completion_probabilities"][0]["token"] == " a small"
    tokens = (call(monkeypatch, root, CHUNKS).logprobs or {}).get("tokens", [])
    assert [(t["id"], t["logprob"]) for t in tokens[1:3]] == [
        (253, -0.7306078672409058),
        (1165, -1.4542478322982788),
    ]


def test_the_servers_lowest_number_is_recorded_as_sent(monkeypatch, root):
    """llama-server sends -3.4e38 for a probability below float32's range."""
    lowest = -3.4028234663852886e38

    def to_lowest(chunk):
        entry = chunk["completion_probabilities"][0]
        entry["logprob"] = lowest
        entry["top_logprobs"][-1]["logprob"] = lowest

    result = call(monkeypatch, root, changed(2, to_lowest))
    assert result.checks.get("logprobs") == {"ok": True}
    token = (result.logprobs or {}).get("tokens", [{}] * 3)[2]
    assert (token.get("logprob"), token.get("top", [[None, None]])[-1][1]) == (lowest, lowest)


def entry(chunk: dict) -> dict:
    return chunk["completion_probabilities"][0]


BROKEN = {
    "no-entry": (
        lambda chunk: chunk.pop("completion_probabilities"),
        "token 3 (ID 1165) came with no probabilities",
    ),
    "null-entries": (
        lambda chunk: chunk.update(completion_probabilities=None),
        "token 3 (ID 1165) came with no probabilities",
    ),
    "another-id": (
        lambda chunk: entry(chunk).update(id=28),
        "token 3's probabilities are for ID 28, not 1165",
    ),
    "string-number": (
        lambda chunk: entry(chunk).update(logprob="-1.5"),
        "token 3's log-probability isn't a number: '-1.5'",
    ),
    "null-number": (
        lambda chunk: entry(chunk)["top_logprobs"][2].update(logprob=None),
        "token 3's alternative 3 isn't an ID and a log-probability",
    ),
    "alternative-id": (
        lambda chunk: entry(chunk)["top_logprobs"][0].update(id=-1),
        "token 3's alternative 1 isn't an ID and a log-probability",
    ),
    "alternative-above-0": (
        lambda chunk: entry(chunk)["top_logprobs"][1].update(logprob=0.25),
        "token 3's alternative 2 isn't an ID and a log-probability",
    ),
    "negative-id": (
        lambda chunk: (chunk.update(tokens=[-1]), entry(chunk).update(id=-1)),
        "token 3's ID isn't a token ID: -1",
    ),
    "huge-id": (
        lambda chunk: (chunk.update(tokens=[2**40]), entry(chunk).update(id=2**40)),
        f"token 3's ID isn't a token ID: {2**40}",
    ),
    "bool-id": (
        lambda chunk: (chunk.update(tokens=[1]), entry(chunk).update(id=True)),
        "token 3's probabilities are for ID True, not 1",
    ),
    "two-entries": (
        lambda chunk: chunk["completion_probabilities"].append(entry(chunk)),
        "token 3 (ID 1165) came with no probabilities",
    ),
    "above-0": (
        lambda chunk: entry(chunk).update(logprob=0.5),
        "token 3's log-probability is above 0: 0.5",
    ),
    "too-big": (
        lambda chunk: entry(chunk).update(logprob=10**400),
        "token 3's log-probability isn't a number: " + repr(10**400)[:79] + "…",
    ),
    "escape-id": (
        lambda chunk: entry(chunk).update(id="\x1b[2J"),
        "token 3's probabilities are for ID '\\x1b[2J', not 1165",
    ),
    "long-id": (
        lambda chunk: entry(chunk).update(
            id="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        ),
        "token 3's probabilities are for ID "
        + repr(
            "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
        )[:79]
        + "…, not 1165",
    ),
    "nan": (
        lambda chunk: entry(chunk).update(logprob=math.nan),
        "token 3's log-probability isn't a number: nan",
    ),
    "short-list": (
        lambda chunk: entry(chunk)["top_logprobs"].pop(),
        "token 3 has 4 alternatives, not 5",
    ),
}


@pytest.mark.parametrize("case", BROKEN.values(), ids=BROKEN.keys())
def test_a_bad_entry_fails_the_check_and_keeps_the_reply(monkeypatch, root, case):
    """A server's reply is untrusted: one bad entry makes the call's probabilities
    unavailable, with the reason, and the reply is kept."""
    change, why = case
    result = call(monkeypatch, root, changed(2, change))
    assert result.text == "In a small, quaint town"
    assert (result.checks.get("logprobs"), result.logprobs) == ({"ok": False}, {"unavailable": why})
    assert "check_failed:logprobs" in result.flags


def test_a_cancelled_reply_keeps_the_probabilities_that_arrived(monkeypatch, root):
    """A cancel after the third token: the reply so far, and each of its tokens' entries."""
    import threading

    backend = LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", RunningServer())
    lines = ["data: " + json.dumps(chunk) for chunk in [*CHUNKS, FINAL]]
    monkeypatch.setattr(llama_cpp.httpx, "stream", lambda *args, **kwargs: FakeStream(lines))
    cancel, seen = threading.Event(), []

    def on_text(text: str, ids: list[int]) -> None:
        seen.extend(ids)
        if len(seen) == 3:
            cancel.set()

    result = backend.complete([1, 2], ON, SAVED["stop"], on_text=on_text, cancel=cancel)
    assert (result.stop_type, result.token_ids) == ("cancelled", [788, 253, 1165])
    assert result.checks.get("logprobs") == {"ok": True}
    tokens = (result.logprobs or {}).get("tokens", [])
    assert [(t["id"], t["logprob"]) for t in tokens] == [
        (e["id"], e["logprob"]) for c in CHUNKS[:3] for e in c["completion_probabilities"]
    ]


def test_a_reply_cancelled_in_its_prompt_records_no_tokens(monkeypatch, root):
    import threading

    backend = LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", RunningServer())
    lines = [": ping", *("data: " + json.dumps(chunk) for chunk in [*CHUNKS, FINAL])]
    monkeypatch.setattr(llama_cpp.httpx, "stream", lambda *args, **kwargs: FakeStream(lines))
    cancel = threading.Event()
    cancel.set()
    result = backend.complete([1, 2], ON, SAVED["stop"], cancel=cancel)
    assert (result.stop_type, result.cancelled_during) == ("cancelled", "prompt")
    assert result.logprobs == {"view": VIEW, "n": 5, "tokens": []}


def test_a_bad_entry_in_a_cancelled_reply_fails_the_check(monkeypatch, root):
    import threading

    backend = LlamaCppBackend(load_server_config(root), root / "logs")
    monkeypatch.setattr(backend, "server", RunningServer())
    chunks = changed(0, lambda chunk: entry(chunk).update(id=28))
    lines = ["data: " + json.dumps(chunk) for chunk in [*chunks, FINAL]]
    monkeypatch.setattr(llama_cpp.httpx, "stream", lambda *args, **kwargs: FakeStream(lines))
    cancel = threading.Event()
    result = backend.complete(
        [1, 2], ON, SAVED["stop"], on_text=lambda text, ids: cancel.set(), cancel=cancel
    )
    assert result.stop_type == "cancelled" and result.checks.get("logprobs") == {"ok": False}
    assert "check_failed:logprobs" in result.flags


# --- one call through a session, on the fake llama-server ---


def test_a_llama_cpp_replay_records_the_probabilities_it_gets(
    monkeypatch, fetched_root, chat_tokenizer
):
    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    try:
        session.new_conversation("chat")
        session.set_setting("logprobs", "3")
        seen["chunks"] = with_entries(chat_tokenizer, 3)
        record = session.say("Hello there").record
        replayed = session.replay_current()
        assert seen["requests"][-1]["n_probs"] == 3
        assert replayed["checks"]["logprobs"] == {"ok": True}
        assert replayed["logprobs"] == record["logprobs"]
    finally:
        session.close()


def test_settings_leaves_out_a_backend_setting_an_old_log_holds(
    monkeypatch, fetched_root, chat_tokenizer
):
    """Calls logged before probabilities ran on llama.cpp hold `n_probs` among the backend's
    fixed settings. It isn't one now: `logprobs` sets it, so /settings leaves it out."""
    from clarity_chat.commands import settings_view

    fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    try:
        session.new_conversation("chat")
        record = session.say("Hello there").record
        record["backend_settings"]["n_probs"] = {"value": 0, "origin": "backend"}
        assert session.conversation is not None and session.conversation.last_call is record
        shown = settings_view(session)["backend_settings"]
        assert "n_probs" not in shown and "mirostat" in shown
    finally:
        session.close()


def test_settings_keeps_the_last_call_s_banned_tokens(monkeypatch, fetched_root, chat_tokenizer):
    """A call on a model file that bans tokens logs them among the backend's settings. A
    server started since may be on a file with none: /settings still shows what the last
    call ran with."""
    from clarity_chat.commands import settings_view

    fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    try:
        session.new_conversation("chat")
        record = session.say("Hello there").record
        banned = {"value": [7], "origin": "model file"}
        record["backend_settings"]["suppress_tokens"] = banned
        assert settings_view(session)["backend_settings"].get("suppress_tokens") == banned
    finally:
        session.close()


def with_entries(tokenizer, n: int):
    """Chunks as llama-server sends them with probabilities: one per token, each with its
    entry and `n` made-up alternatives."""

    def chunks(text: str, ids: list[int]) -> list[dict]:
        out = []
        for i in ids:
            top = [{"id": j, "token": "", "bytes": [], "logprob": -1.0 - j} for j in range(n)]
            probs = [{"id": i, "token": "", "bytes": [], "logprob": -0.5, "top_logprobs": top}]
            out.append(
                {"content": tokenizer.decode([i]), "tokens": [i], "completion_probabilities": probs}
            )
        return out

    return chunks


def test_a_llama_cpp_chat_with_logprobs_records_them(monkeypatch, fetched_root, chat_tokenizer):
    from clarity_chat.commands import settings_view

    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    try:
        session.new_conversation("chat")
        assert "n_probs" not in settings_view(session)["backend_settings"]
        try:
            session.set_setting("logprobs", "3")
            refused = None
        except ConfigError as e:
            refused = str(e)
        assert refused is None
        seen["chunks"] = with_entries(chat_tokenizer, 3)
        record = session.say("Hello there").record
        assert seen["requests"][-1]["n_probs"] == 3
        assert record["checks"]["logprobs"] == {"ok": True}
        assert "n_probs" not in record["backend_settings"]
        tokens = record["logprobs"]["tokens"]
        assert [t["id"] for t in tokens] == record["output_ids"]
        assert tokens[0]["top"] == [[0, -1.0], [1, -2.0], [2, -3.0]]
    finally:
        session.close()


def test_probs_shows_a_cancelled_llama_cpp_reply_s_probabilities(
    monkeypatch, fetched_root, chat_tokenizer
):
    import threading

    from clarity_chat.commands import Commands

    seen = fake_llama(monkeypatch, fetched_root, {"tiny": startup()}, chat_tokenizer)
    backend = LlamaCppBackend(load_server_config(fetched_root), fetched_root / "logs")
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    try:
        session.new_conversation("chat")
        session.set_setting("logprobs", "3")
        seen["chunks"] = with_entries(chat_tokenizer, 3)
        cancel, shown = threading.Event(), []

        def on_text(text: str, part: str | None) -> None:  # one chunk, one token, each time
            shown.append(text)
            if len(shown) == 2:
                cancel.set()

        record = session.say("Hello there", on_text=on_text, cancel=cancel).record
        assert record["stop_type"] == "cancelled" and len(record["output_ids"]) == 2
        probs = Commands(session).run("probs", record["call_id"], lambda e: None)
        assert probs.get("reason") is None
        assert [t["id"] for t in probs["tokens"]] == record["output_ids"]
    finally:
        session.close()
