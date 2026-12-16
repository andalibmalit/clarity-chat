"""/sweep: your last message answered again at several values of one setting.

For each value, the sweep sets it as /set does and makes what /regen same would make, the
same seeds at every value. It checks every value before it makes anything, and it ends by
putting the setting back with the origin it had and the head back on the reply it started
from, after a cancel or a failure too. It adds no record kind: its log holds the settings,
call, turn and head records /set, /regen and /switch write. Transformers' steering is the
fake backend here; llama.cpp's is the real backend on the fake llama-server, which starts
the model again for each strength. The live tier runs both on SmolLM2 (tests/test_live.py,
tests/test_hf.py).
"""

from __future__ import annotations

import io
import json
import shutil
from typing import Any

import pytest

from clarity_chat.backends import BackendError
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands, model_starts
from clarity_chat.json_chat import JsonChat
from clarity_chat.logs import read_records
from clarity_chat.profiles import SETTING_NAMES, ConfigError
from clarity_chat.session import ContextError
from tests.fake_llama import fake_llama, startup
from tests.fakes import FakeBackend
from tests.test_meaning import raised
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import (
    HOW,
    each_call_ran_on_its_server,
    quiet,
    say,
    scales,
    session_on,
    statuses,
)
from tests.test_steering_llama_cpp import model_like

KNOWN = [n for n in SETTING_NAMES if n != "seed"]
SWEEP_KNOWN = f"{', '.join(KNOWN[:-1])} and {KNOWN[-1]}"
NO_SWEEP = "no /sweep command"
RESULT = {"name", "values", "from_reply", "setting"}
STOPPED = RESULT | {"stopped", "server_stopped"}
CANCELLED = RESULT | {"cancelled"}


def transformers_chat(root, tiny_tokenizer, scale: str | None = "4.0"):
    """A chat on the profile `steered` (×4 unless `scale` says), on a fake backend that
    steers as Transformers does: a new strength starts nothing."""
    steer_root(root)
    backend = FakeBackend([" Hi."] * 4, tokenizer=tiny_tokenizer)
    backend.name = "transformers"
    c = Commands(session_on(root, tiny_tokenizer, backend))
    c.run("profile", steered(root, scale=scale), quiet)
    return c, backend


@pytest.fixture
def llama(monkeypatch, root, tiny_tokenizer):
    """A chat on the profile `steered` at ×4 on the real llama.cpp backend and the fake
    server: (commands, what the fake saw)."""
    steer_root(root)
    model_like(root)
    seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    session = session_on(root, tiny_tokenizer)
    steered(root, backend="llama.cpp")
    c = Commands(session)
    c.run("profile", "steered", quiet)
    yield c, seen
    session.close()


def sweep(c: Commands, args: str, emit=quiet) -> dict[str, Any]:
    """The sweep's result; a refused sweep fails here, on this assertion."""
    out: dict[str, Any] = {}
    refused = raised(lambda: out.update(c.run("sweep", args, emit)))
    assert refused is None, f"the sweep was refused: {refused!r}"
    return out


def head(c: Commands) -> str | None:
    conversation = c.session.conversation
    assert conversation is not None
    return conversation.head


def log_bytes(c: Commands) -> bytes:
    conversation = c.session.conversation
    assert conversation is not None
    return conversation.log.path.read_bytes()


def made(value: dict[str, Any], name: str) -> list[Any]:
    """The value each reply of one of the result's values was made at."""
    return [r["call"]["settings"][name]["value"] for r in value["replies"]]


# --- the shape: what the terminal and the page are drawn from ------------------------------


def test_a_strength_sweep_makes_a_reply_at_each_default_and_comes_back(root, tiny_tokenizer):
    """At ×4 the defaults are 0, 2, 4 and 6; the reply at ×4 is the one the sweep starts
    from, so 0, 2 and 6 are made, each at the profile's seed. Then the chat is back at the
    profile's ×4, on that reply, with no chat value."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    first = say(c)
    start = head(c)
    events: list[dict] = []
    result = sweep(c, "steering_scale", events.append)
    assert set(result) == RESULT
    assert result["name"] == "steering_scale"
    assert [v["value"] for v in result["values"]] == [0.0, 2.0, 6.0]
    for value in result["values"]:
        assert set(value) == {"value", "seeds", "replies"}
        assert value["seeds"] == [42]
        (reply,) = value["replies"]
        assert {"call", "warnings"} <= set(reply)
        assert reply["call"]["settings"]["seed"]["value"] == 42
        assert reply["call"]["prompt_ids"] == first["prompt_ids"]
        assert made(value, "steering_scale") == [value["value"]]
    assert result["from_reply"] == start
    assert result["setting"] == {"value": 4.0, "origin": "profile"}
    conversation = c.session.conversation
    assert conversation is not None
    assert conversation.head == start
    assert "steering_scale" not in conversation.chat_settings
    assert conversation.settings["steering_scale"].value == 4.0
    message = conversation.turns[start or ""].parent_id or ""
    assert len(conversation.replies_to(message)) == 4
    announced = [e for e in events if e["event"] == "sweep_value"]
    assert announced == [
        {
            "event": "sweep_value",
            "name": "steering_scale",
            "value": v,
            "k": k,
            "n": 3,
            "from_reply": start,
        }
        for k, v in enumerate([0.0, 2.0, 6.0], 1)
    ], "each value is announced with its place and the reply it started from"
    order = [e["event"] for e in events if e["event"] in ("sweep_value", "reply_start")]
    assert order == ["sweep_value", "reply_start"] * 3
    assert statuses(events) == []
    assert len(backend.started) == 1


def test_typed_values_are_made_in_the_order_typed(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    result = sweep(c, "temperature 0.9 0.3")
    assert [v["value"] for v in result["values"]] == [0.9, 0.3]
    assert [made(v, "temperature") for v in result["values"]] == [[0.9], [0.3]]
    assert result["setting"] == {"value": 0.6, "origin": "profile"}


def test_a_chat_value_comes_back_as_a_chat_value(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    c.run("set", "temperature 0.5", quiet)
    say(c)
    result = sweep(c, "temperature 0.9")
    assert result["setting"] == {"value": 0.5, "origin": "chat"}
    conversation = c.session.conversation
    assert conversation is not None
    assert conversation.chat_settings["temperature"] == 0.5


def test_two_seeds_are_made_again_at_each_value(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    c.run("regen", "", quiet)
    result = sweep(c, "temperature 0.9 0.3")
    for value in result["values"]:
        assert value["seeds"] == [42, 43]
        assert [r["call"]["settings"]["seed"]["value"] for r in value["replies"]] == [42, 43]


# --- refused before anything is made --------------------------------------------------------


@pytest.mark.parametrize(
    "args, words",
    [
        ("temperature abc", '/sweep: temperature must be a number >= 0, got "abc".'),
        ("temperature 0.9 -1", "/sweep: temperature must be a number >= 0, got -1."),
        ("temperature 0.5 0.50", "temperature 0.50 is given twice. Give each value once."),
        ("temperature 0.0 -0.0", "temperature -0.0 is given twice. Give each value once."),
        (
            "samplers top_k,temperature top_k,temperature",
            "samplers top_k,temperature is given twice. Give each value once.",
        ),
        ("seed 1 2", "/regen N"),
        ("ctx_size 512 1024", "ctx_size"),
        ("label_set made-up", "label_set"),
        ("search_method words", "search_method"),
        ("min_similarity 0.5", "min_similarity"),
        ("budget 100", "budget"),
        ("wobble 1", f"/sweep: unknown setting 'wobble'. Known: {SWEEP_KNOWN}."),
    ],
)
def test_a_bad_value_or_a_setting_it_leaves_out_makes_nothing(root, tiny_tokenizer, args, words):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start, logged, calls = head(c), log_bytes(c), len(backend.calls)
    refused = raised(lambda: c.run("sweep", args, quiet))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert words in str(refused), str(refused)
    assert len(backend.calls) == calls, "a reply was made"
    assert log_bytes(c) == logged, "something was logged"
    assert head(c) == start


def test_a_strength_sweep_with_today_s_max_tokens_too_large_is_refused_before_anything(
    root, tiny_tokenizer
):
    """max_tokens is 8192 in a context of 8,192 tokens: no reply fits at any strength, so a
    strength sweep is refused with the call's own sentence before it sets or makes anything
    (on llama.cpp, before the model starts)."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    c.run("set", "max_tokens 8192", quiet)
    start, logged, calls = head(c), log_bytes(c), len(backend.calls)
    refused = raised(lambda: c.run("sweep", "steering_scale", quiet))
    assert isinstance(refused, ContextError), f"not refused as the call is: {refused!r}"
    assert "with max_tokens 8192 it doesn't fit in the context of 8,192 tokens." in str(refused)
    assert len(backend.calls) == calls, "a reply was made"
    assert log_bytes(c) == logged, "something was logged"
    assert head(c) == start


def test_a_reply_one_token_short_of_the_context_fits(root, tiny_tokenizer):
    """A call needs prompt + max_tokens < n_ctx: one token short fits, and at n_ctx the
    sweep's check refuses it, as the call does."""
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    session, conversation = c.session, c.session.conversation
    assert conversation is not None
    user = conversation.turns[conversation.current_reply("regenerate").parent_id or ""]
    room = backend.n_ctx - len(session.build_prompt(user).ids)
    fits = raised(lambda: session.check_fit([room - 1]))
    assert fits is None, f"refused one token short of the context: {fits!r}"
    assert isinstance(raised(lambda: session.check_fit([room])), ContextError)


@pytest.mark.parametrize("args", ["max_tokens 8 8192", "max_tokens 8192 8"])
def test_a_max_tokens_that_doesn_t_fit_is_refused_before_anything_is_made(
    root, tiny_tokenizer, args
):
    """The context is 8,192 tokens: with max_tokens 8192 no reply fits, so the sweep is
    refused with the call's own sentence, whichever value comes first."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start, logged, calls = head(c), log_bytes(c), len(backend.calls)
    refused = raised(lambda: c.run("sweep", args, quiet))
    assert isinstance(refused, ContextError), f"not refused as the call is: {refused!r}"
    assert str(refused).startswith("The prompt is "), str(refused)
    assert (
        "with max_tokens 8192 it doesn't fit in the context of 8,192 tokens. Nothing was sent. "
        in str(refused)
    ), str(refused)
    assert str(refused).endswith(
        "Shorten your message, start a new chat, lower max_tokens, or raise ctx_size."
    ), str(refused)
    assert len(backend.calls) == calls, "a reply was made"
    assert log_bytes(c) == logged, "something was logged"
    assert head(c) == start


def test_a_reply_that_no_longer_fits_stops_the_sweep_and_the_chat_comes_back(root, tiny_tokenizer):
    """A context that shrinks after the first reply: the second value's call is refused,
    which ends the sweep as a failure does, with the reply made and the chat back."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = head(c)
    backend.on_call = lambda: setattr(backend, "_n_ctx", 8)
    result = sweep(c, "temperature 0.9 0.3")
    assert set(result) == STOPPED
    assert result["stopped"].startswith("The prompt is "), result["stopped"]
    assert [len(v["replies"]) for v in result["values"]] == [1, 0]
    assert result["setting"] == {"value": 0.6, "origin": "profile"}
    assert head(c) == start


def test_strength_on_a_profile_with_no_vector_is_refused_before_anything_is_made(
    root, tiny_tokenizer
):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    c.run("profile", steered(root, "plain", steering="", scale=None), quiet)
    say(c)
    logged, calls = log_bytes(c), len(backend.calls)
    refused = raised(lambda: c.run("sweep", "steering_scale 2", quiet))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert "/sweep: steering_scale is 2" in str(refused), str(refused)
    assert "no [steering] vector" in str(refused), str(refused)
    assert (len(backend.calls), log_bytes(c)) == (calls, logged)


def test_no_name_gets_the_usage_line(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    calls = len(backend.calls)
    refused = raised(lambda: c.run("sweep", "", quiet))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert str(refused) == "Usage: /sweep NAME [VALUE …]"
    assert len(backend.calls) == calls


@pytest.mark.parametrize(
    ("name", "example"),
    [
        ("temperature", "/sweep temperature 0.2 1.2"),
        ("samplers", "/sweep samplers top_k,temperature min_p,temperature"),
    ],
)
def test_no_values_but_for_strength_says_to_give_them(root, tiny_tokenizer, name, example):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    calls, logged = len(backend.calls), log_bytes(c)
    refused = raised(lambda: c.run("sweep", name, quiet))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert str(refused) == (
        "Only steering_scale has values to try by default: give the values after the name, "
        f"as in {example}."
    ), repr(refused)
    assert (len(backend.calls), log_bytes(c)) == (calls, logged)


def test_strength_with_no_values_on_a_profile_with_no_vector_says_why(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    c.run("profile", steered(root, "plain", steering="", scale=None), quiet)
    say(c)
    calls, logged = len(backend.calls), log_bytes(c)
    refused = raised(lambda: c.run("sweep", "steering_scale", quiet))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert str(refused) == (
        "This chat's profile has no [steering] vector, so it has no strength to try. Add a "
        "[steering] table to a profile in local/profiles/, then start a chat on it."
    ), repr(refused)
    assert (len(backend.calls), log_bytes(c)) == (calls, logged)


def test_strength_0_in_the_chat_and_the_profile_says_to_give_the_values(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer, scale="0")
    say(c)
    calls = len(backend.calls)
    refused = raised(lambda: c.run("sweep", "steering_scale", quiet))
    assert str(refused) == (
        "The strength is 0 in this chat and its profile, so there's none to try values "
        "around. Give the values to try, as in /sweep steering_scale 2 4."
    ), repr(refused)
    assert len(backend.calls) == calls


def test_strength_0_in_the_chat_takes_its_defaults_from_the_profile(root, tiny_tokenizer):
    """The chat at 0, the profile at ×4: 0, 2, 4 and 6, and 0 has its reply already. The
    chat's 0 comes back as the chat's."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    c.run("set", "steering_scale 0", quiet)
    say(c)
    result = sweep(c, "steering_scale")
    assert [v["value"] for v in result["values"]] == [2.0, 4.0, 6.0]
    assert result["setting"] == {"value": 0.0, "origin": "chat"}


def test_with_no_reply_it_is_regen_s_refusal(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    refused = raised(lambda: c.run("sweep", "temperature 0.9", quiet))
    assert str(refused) == "No reply to regenerate yet.", repr(refused)
    assert backend.calls == []


def test_every_value_already_made_is_said_and_makes_nothing(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    sweep(c, "temperature 0.9 0.3")
    start, logged, calls = head(c), log_bytes(c), len(backend.calls)
    result = sweep(c, "temperature 0.3 0.9")
    assert result == {
        "name": "temperature",
        "values": [],
        "from_reply": start,
        "setting": {"value": 0.6, "origin": "profile"},
    }
    assert (len(backend.calls), log_bytes(c), head(c)) == (calls, logged, start)


def test_settings_says_what_a_strength_sweep_would_make(llama):
    """At ×4 with one reply at seed 42: the defaults, the seeds each would make (none at the
    chat's own ×4) and the starts on llama.cpp. After the sweep, nothing is left to make."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = llama
    say(c)
    plan = c.run("settings", "", quiet).get("sweep")
    assert plan == {
        "name": "steering_scale",
        "values": [
            {"value": 0.0, "seeds": [42]},
            {"value": 2.0, "seeds": [42]},
            {"value": 4.0, "seeds": []},
            {"value": 6.0, "seeds": [42]},
        ],
        "starts": 4,
    }
    result = sweep(c, "steering_scale")
    assert [(v["value"], v["seeds"]) for v in result["values"]] == [
        (v["value"], v["seeds"]) for v in plan["values"] if v["seeds"]
    ]
    after = c.run("settings", "", quiet)["sweep"]
    assert [v["seeds"] for v in after["values"]] == [[], [], [], []]
    assert after["starts"] == 0


def test_settings_counts_no_starts_on_transformers(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    assert c.run("settings", "", quiet).get("sweep", {}).get("starts") == 0


def test_settings_has_no_sweep_until_the_chat_is_on_a_reply(root, tiny_tokenizer):
    """Before any message, after a call that failed, and while a message's reply is
    written, the head isn't a reply: there's nothing to answer again, so no plan, and
    /settings still answers. The page asks /settings on each draw while a reply runs."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    assert c.run("settings", "", quiet)["sweep"] is None
    backend.fail_with = "made-up failure"
    assert isinstance(raised(lambda: c.run("say", "Hi", quiet)), BackendError)
    assert c.run("settings", "", quiet)["sweep"] is None
    backend.fail_with = None
    during: list[Any] = []  # /settings' error, or its sweep, from the first text event

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == "text" and not during:
            out: dict[str, Any] = {}
            during.append(raised(lambda: out.update(c.run("settings", "", quiet))))
            during.append(out.get("sweep"))

    c.run("say", "Hi again", emit)
    assert during == [None, None]


def test_settings_has_no_sweep_with_no_strength(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer, scale="0")
    say(c)
    settings = c.run("settings", "", quiet)
    assert "sweep" in settings and settings["sweep"] is None


def test_a_reply_without_a_seed_has_none_to_start_from(root, tiny_tokenizer):
    """A log whose reply lost its call record (as an edited log can): resumed, the reply
    has no seed, so the sweep is refused before it makes anything."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    call = say(c)
    conversation = c.session.conversation
    assert conversation is not None
    path = conversation.log.path
    lines = path.read_bytes().splitlines(keepends=True)
    kept = [x for x in lines if not (b'"type": "call"' in x and call["call_id"].encode() in x)]
    assert len(kept) == len(lines) - 1
    path.write_bytes(b"".join(kept))
    c.run("resume", conversation.conversation_id, quiet)
    calls = len(backend.calls)
    refused = raised(lambda: c.run("sweep", "temperature 0.9", quiet))
    assert str(refused) == "No reply to this message has a seed to start from."
    assert len(backend.calls) == calls


def test_a_default_strength_out_of_range_is_refused_before_anything_is_made(root, tiny_tokenizer):
    """At ×3e38, 1.5 times is 4.5e38, past float32: refused first, as a typed value is."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer, scale="3e38")
    say(c)
    calls = len(backend.calls)
    refused = raised(lambda: c.run("sweep", "steering_scale", quiet))
    assert refused is not None and "4.5e+38" in str(refused), repr(refused)
    assert str(refused).startswith("/sweep: steering_scale must be"), str(refused)
    assert len(backend.calls) == calls


def test_the_chat_s_own_strength_is_swept_exactly(root, tiny_tokenizer):
    """At ×1.23456789 the chat's own value is the reply it starts from, so no reply is made
    at a rounded 1.23457."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer, scale="1.23456789")
    say(c)
    result = sweep(c, "steering_scale")
    assert [v["value"] for v in result["values"]] == [0.0, 0.617284, 1.85185]


# --- stopping part way: the same ending -----------------------------------------------------


@pytest.mark.parametrize("cancel_after, partial", [(None, 0), (2, 1)])
def test_a_cancel_stops_the_rest_and_the_chat_comes_back(
    root, tiny_tokenizer, cancel_after, partial
):
    """/cancel during the second value's reply: before its first token (no reply), or after
    two characters (a cancelled reply). The third value isn't made."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = head(c)

    def during() -> None:
        if len(backend.calls) == 3:  # the say, then the sweep's first and second
            backend.cancel_after = cancel_after
            assert c.run("cancel", "", quiet)["cancelled"]

    backend.on_call = during
    result = sweep(c, "temperature 0.9 0.3 0.1")
    assert set(result) == CANCELLED, "a cancel is said as one, not as a stop"
    assert result["cancelled"] is True
    assert [v["value"] for v in result["values"]] == [0.9, 0.3], "the last is where it stopped"
    assert len(result["values"][1]["replies"]) == partial
    assert len(backend.calls) == 3
    assert result["setting"] == {"value": 0.6, "origin": "profile"}
    assert head(c) == start


def test_a_reply_that_fails_part_way_stops_the_rest_and_the_chat_comes_back(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = head(c)
    backend.on_call = lambda: setattr(backend, "fail_with", "made-up failure")
    result = sweep(c, "temperature 0.9 0.3 0.1")
    assert set(result) == STOPPED
    assert result["stopped"] == "made-up failure", "the failure's own sentence; values says where"
    assert result["server_stopped"] is False
    assert [len(v["replies"]) for v in result["values"]] == [1, 0]
    assert result["setting"] == {"value": 0.6, "origin": "profile"}
    assert head(c) == start


def test_a_strength_that_cant_start_stops_the_sweep_and_the_chat_comes_back(llama):
    """×6 can't start: /set starts ×2 again, the sweep stops there, and the ending starts
    the profile's ×4."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    start = head(c)
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) == 2 else "loads")
    events: list[dict] = []
    result = sweep(c, "steering_scale 2 6", events.append)
    assert scales(seen) == [4.0, 2.0, 6.0, 2.0, 4.0]
    assert set(result) == STOPPED
    assert not result["stopped"].startswith("At "), result["stopped"]
    assert [len(v["replies"]) for v in result["values"]] == [1, 0]
    assert result["setting"] == {"value": 4.0, "origin": "profile"}
    assert head(c) == start
    conversation = c.session.conversation
    assert conversation is not None
    assert each_call_ran_on_its_server(conversation.log.path) == 2


def test_when_the_ending_cant_start_the_chat_says_where_it_is_and_the_way_back(llama):
    """×2 is made, then the ending's ×4 can't start and ×2 starts again: the chat stays at
    ×2, a chat value, and the result says what it couldn't go back to and why."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) == 2 else "loads")
    result = sweep(c, "steering_scale 2")
    assert scales(seen) == [4.0, 2.0, 4.0, 2.0]
    assert set(result) == RESULT | {"not_back"}
    assert set(result["not_back"]) == {"value", "origin", "reason"}
    assert (result["not_back"]["value"], result["not_back"]["origin"]) == (4.0, "profile")
    assert result["setting"] == {"value": 2.0, "origin": "chat"}
    conversation = c.session.conversation
    assert conversation is not None
    assert conversation.chat_settings["steering_scale"] == 2.0


def test_when_the_ending_cant_start_a_chat_value_is_the_way_back(llama):
    """At a chat value of ×3, the ending's ×3 can't start and ×2 starts again: not_back is
    the chat's 3.0, and the terminal gives it in the way back."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    loop, output = terminal(c)
    loop.handle("Hi")
    loop.handle("/set steering_scale 3")
    output.clear()
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) == 3 else "loads")
    events: list[dict] = []
    result = sweep(c, "steering_scale 2", events.append)
    assert scales(seen) == [4.0, 3.0, 2.0, 3.0, 2.0]
    assert result["not_back"]["value"] == 3.0
    assert result["not_back"]["origin"] == "chat"
    loop.show_sweep(result)
    assert (
        "".join(output)
        .rstrip()
        .endswith("This chat is at strength 2.0 now. To go back: /set steering_scale 3.0")
    ), "".join(output)


# --- a start that fails, and the restart after it too: the chat is gone ----------------------


def test_a_value_whose_start_and_restart_fail_ends_with_the_restart_s_sentence(llama):
    """×2 is made; ×6 can't start, nor can ×2 again, so the session has no chat. The sweep
    ends with that sentence, as /set does, not an internal error. The chat's log took the
    head's move back, so a resume opens on the reply it started from."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    start = head(c)
    conversation = c.session.conversation
    assert conversation is not None
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) >= 2 else "loads")
    events: list[dict] = []
    e = raised(lambda: c.run("sweep", "steering_scale 2 6", events.append))
    assert scales(seen) == [4.0, 2.0, 6.0, 2.0]
    assert isinstance(e, BackendError), f"not the restart's failure: {e!r}"
    assert "Restarting tiny for the current conversation failed too" in str(e), str(e)
    assert c.session.conversation is None
    seen.update(cvec="loads", during_start=None)
    c.run("resume", conversation.conversation_id, quiet)
    assert head(c) == start


def test_an_ending_whose_start_and_restart_fail_ends_with_that_sentence(llama):
    """×2 is made; the ending's ×4 can't start, nor can ×2 again: the restart's sentence,
    not a way back to a chat that's gone."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    start = head(c)
    conversation = c.session.conversation
    assert conversation is not None
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) >= 2 else "loads")
    out: dict[str, Any] = {}
    e = raised(lambda: out.update(c.run("sweep", "steering_scale 2", quiet)))
    assert scales(seen) == [4.0, 2.0, 4.0, 2.0]
    assert "not_back" not in out, "a way back offered to a chat that's gone"
    assert isinstance(e, BackendError), f"not the restart's failure: {e!r}"
    assert "Restarting tiny for the current conversation failed too" in str(e), str(e)
    seen.update(cvec="loads", during_start=None)
    c.run("resume", conversation.conversation_id, quiet)
    assert head(c) == start


@pytest.mark.parametrize(
    ("chat", "args", "strength"),
    [
        (None, "steering_scale 2 6", {"value": 4.0, "origin": "profile"}),
        (None, "steering_scale 2", {"value": 4.0, "origin": "profile"}),
        ("3", "steering_scale 2 6", {"value": 3.0, "origin": "chat"}),
    ],
    ids=["a-value-fails", "the-ending-fails", "at-a-chat-value"],
)
def test_a_resume_after_a_lost_chat_opens_at_its_own_strength(llama, chat, args, strength):
    """×2 is made; then a start fails (×6, or the ending's), and so does ×2 again. The
    chat's log takes the strength back with no start, so a resume opens at the strength
    the chat had before the sweep, with its origin: the profile's ×4, or a /set ×3."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    if chat is not None:
        c.run("set", f"steering_scale {chat}", quiet)
    conversation = c.session.conversation
    assert conversation is not None
    loaded = len(seen["argv"]) + 1  # the sweep's first start loads; each after it fails
    seen["during_start"] = lambda: seen.update(
        cvec="fails" if len(seen["argv"]) >= loaded else "loads"
    )
    assert isinstance(raised(lambda: c.run("sweep", args, quiet)), BackendError)
    assert c.session.conversation is None
    seen.update(cvec="loads", during_start=None)
    c.run("resume", conversation.conversation_id, quiet)
    resumed = c.session.conversation
    assert resumed is not None
    assert resumed.settings["steering_scale"].to_json() == strength
    assert scales(seen)[-1] == strength["value"]


def test_under_json_a_chat_gone_mid_sweep_is_an_error_and_the_session_goes_on(llama):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) >= 2 else "loads")
    stdout = io.StringIO()
    chat = JsonChat(c.session, io.BytesIO(), stdout)
    chat.commands = c
    goes_on = chat.execute({"command": "sweep", "args": "steering_scale 2 6", "id": 1})
    (error,) = [e for e in map(json.loads, stdout.getvalue().splitlines()) if e["event"] == "error"]
    assert (error["type"], goes_on) == ("BackendError", True), error
    assert "failed too" in error["message"]


# --- llama.cpp: a start for each strength ---------------------------------------------------


def test_on_llama_cpp_each_strength_starts_the_model_and_the_count_is_said_first(llama):
    """At ×4: 0, 2 and 6, then ×4 again, so four starts, said with the first value. Each
    call ran on the server started at its strength."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    events: list[dict] = []
    result = sweep(c, "steering_scale", events.append)
    assert scales(seen) == [4.0, 0.0, 2.0, 6.0, 4.0]
    announced = [e for e in events if e["event"] == "sweep_value"]
    assert announced[0]["starts"] == 4
    assert ["starts" in e for e in announced] == [True, False, False]
    assert statuses(events) == ["starting", "ready"] * 4
    assert result["setting"] == {"value": 4.0, "origin": "profile"}
    conversation = c.session.conversation
    assert conversation is not None
    assert each_call_ran_on_its_server(conversation.log.path) == 4


def turn_logged(event: dict[str, Any]) -> bool:
    record = event.get("record") or {}
    return record.get("type") == "turn" and record.get("role") == "assistant"


@pytest.mark.parametrize(
    ("cancel_on", "values", "replies", "starts"),
    [
        (lambda e: e["event"] == "sweep_value" and e["k"] == 1, [2.0], [0], [4.0]),
        (
            lambda e: e["event"] == "sweep_value" and e["k"] == 2,
            [2.0, 6.0],
            [1, 0],
            [4.0, 2.0, 4.0],
        ),
        (turn_logged, [2.0], [1], [4.0, 2.0, 4.0]),
    ],
    ids=[
        "as-the-first-value-is-said",
        "as-the-second-value-is-said",
        "as-the-first-value-s-reply-is-logged",
    ],
)
def test_a_cancel_between_values_starts_no_strength_it_won_t_use(
    llama, cancel_on, values, replies, starts
):
    """A cancel as ×2 is said starts nothing, so nothing needs to go back. A cancel after
    ×2's reply ends the sweep before ×6 starts: the only starts are ×2 and the way back to
    ×4. Either way the setting is back, with no way back to offer."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)

    def emit(event: dict[str, Any]) -> None:
        if cancel_on(event):
            assert c.run("cancel", "", quiet)["cancelled"]

    result = sweep(c, "steering_scale 2 6", emit)
    assert scales(seen) == starts
    assert "not_back" not in result, result["not_back"]
    assert result["cancelled"] is True
    assert [v["value"] for v in result["values"]] == values
    assert [len(v["replies"]) for v in result["values"]] == replies


def stop_the_server_during(seen, request: int) -> None:
    """llama-server exits during the `request`th call, as a crash leaves it."""
    import httpx

    def final(chunk: dict[str, Any]) -> None:
        if len(seen["requests"]) == request:
            seen["procs"][-1].returncode = -9
            raise httpx.ReadError("connection reset")

    seen["final"] = final


def test_a_server_that_stops_mid_sweep_and_is_started_again_isn_t_said_stopped(llama):
    """The server exits during ×6's reply; the ending starts it again at ×4. "Start the
    model again to go on." was true when the call failed and isn't by the end, so neither
    the result nor the terminal says it."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    loop, output = terminal(c)
    loop.handle("Hi")
    stop_the_server_during(seen, 3)
    output.clear()
    loop.handle("/sweep steering_scale 2 6")
    text = "".join(output)
    assert scales(seen) == [4.0, 2.0, 6.0, 4.0]
    assert (
        "! Stopped. At steering_scale 6.0 (2 of 2): llama-server stopped during the call "
        "(exit code -9).\n"
    ) in text, text
    assert "Start the model again" not in text, text
    assert "/resume" not in text, text


def test_a_server_still_stopped_after_a_sweep_says_so_and_how_to_start_it(llama):
    """The server exits during the second temperature's reply; putting the temperature back
    starts nothing, so the model is still stopped, and the terminal says how to go on."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    loop, output = terminal(c)
    loop.handle("Hi")
    stop_the_server_during(seen, 3)
    output.clear()
    loop.handle("/sweep temperature 0.9 0.3")
    text = "".join(output)
    assert "(exit code -9). Start the model again to go on.\n/resume " in text, text


def test_a_chat_s_replay_of_a_reply_at_another_strength_names_it_and_clarity_replay_runs_all(
    llama, root, tiny_tokenizer
):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    first = say(c)
    result = sweep(c, "steering_scale 2")
    (reply,) = result["values"][0]["replies"]
    call = reply["call"]
    refused = raised(lambda: c.session.replay_current(call=call))
    assert str(refused) == (
        f"Call {call['call_id']} was steered ×2.0, but this chat's model runs at ×4.0: {HOW} "
        "Set steering_scale to 2.0 to replay it here."
    )
    conversation = c.session.conversation
    assert conversation is not None
    path = conversation.log.path
    replaying = session_on(root, tiny_tokenizer)  # clarity replay: no conversation
    try:
        for each in (first, call):
            seen["replies"].append(each["output_text"])
            outcome = replaying.replay(path, each["call_id"])
            assert outcome["identical"], each["call_id"]
    finally:
        replaying.close()


# --- the log: what exists, resumed as it was ------------------------------------------------


def test_a_sweep_logs_only_records_that_exist(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    before = len(log_bytes(c).splitlines())
    sweep(c, "temperature 0.9 0.3")
    conversation = c.session.conversation
    assert conversation is not None
    added = list(read_records(conversation.log.path))[before:]
    assert {r["type"] for r in added} <= {"settings", "call", "turn", "head"}
    assert {"settings", "call", "turn", "head"} <= {r["type"] for r in added}


def test_a_resume_after_a_sweep_opens_on_the_reply_it_started_from(llama):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    say(c)
    start = head(c)
    sweep(c, "steering_scale 2")
    conversation = c.session.conversation
    assert conversation is not None
    c.run(
        "profile",
        steered(c.session.root, "plain", steering="", scale=None, backend="llama.cpp"),
        quiet,
    )
    refused = raised(lambda: c.run("resume", conversation.conversation_id, quiet))
    assert refused is None, f"the resume was refused: {refused!r}"
    assert head(c) == start
    resumed = c.session.conversation
    assert resumed is not None
    assert resumed.settings["steering_scale"].value == 4.0
    assert "steering_scale" not in resumed.chat_settings
    assert scales(seen)[-1] == 4.0


def test_a_sweep_killed_part_way_resumes_on_the_last_reply_at_the_value_tried(
    root, tiny_tokenizer, tmp_path
):
    """The log as it stands during the second value's reply, as a kill leaves it: resumed,
    the chat is on the first value's reply, at the second value, a chat value."""
    from clarity_chat.session import Session

    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    conversation = c.session.conversation
    assert conversation is not None
    killed = tmp_path / "killed"
    killed.mkdir()
    copy = killed / conversation.log.path.name

    def during() -> None:
        if len(backend.calls) == 3:
            shutil.copy(conversation.log.path, copy)

    backend.on_call = during
    result = sweep(c, "temperature 0.9 0.3")
    call_id = result["values"][0]["replies"][0]["call"]["call_id"]
    first_reply = [
        r["turn_id"]
        for r in read_records(conversation.log.path)
        if r["type"] == "turn" and r.get("call_id") == call_id
    ]
    other = FakeBackend([" Hi."], tokenizer=tiny_tokenizer)
    other.name = "transformers"
    session = Session(
        root, backend=other, tokenizer_loader=lambda r, v: tiny_tokenizer, logs_dir=killed
    )
    try:
        resumed = Commands(session)
        refused = raised(lambda: resumed.run("resume", conversation.conversation_id, quiet))
        assert refused is None, f"the resume was refused: {refused!r}"
        again = session.conversation
        assert again is not None
        assert [again.head] == first_reply
        assert again.chat_settings["temperature"] == 0.3
    finally:
        session.close()


# --- /state during a sweep, for a reload -----------------------------------------------------


def test_state_during_a_sweep_says_its_place_and_a_reply_is_running(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = head(c)
    seen: list[Any] = []

    def during() -> None:
        state = c.run("state", "", quiet)
        seen.append((state["running"], c.reply_running()))

    backend.on_call = during
    sweep(c, "temperature 0.9 0.3")
    places = [running.get("sweep") for running, _ in seen]
    assert places == [
        {"name": "temperature", "value": 0.9, "k": 1, "n": 2, "from_reply": start},
        {"name": "temperature", "value": 0.3, "k": 2, "n": 2, "from_reply": start},
    ], "a reload keeps the thread on the reply the sweep started from"
    assert all(running["command"] == "sweep" for running, _ in seen)
    assert all(writing for _, writing in seen)
    assert c.run("state", "", quiet)["running"] is None


# --- the terminal --------------------------------------------------------------------------


def terminal(c: Commands) -> tuple[ChatLoop, list[str]]:
    """The terminal's chat loop over the commands `c` runs."""
    output: list[str] = []
    loop = ChatLoop(c.session, "steered", read=lambda default: "", write=output.append)
    loop.commands = c
    return loop, output


def test_the_terminal_heads_each_value_and_says_where_the_chat_is(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    loop, output = terminal(c)
    loop.handle("Hi")
    output.clear()
    loop.handle("/sweep steering_scale")
    text = "".join(output)
    headings = ["— steering_scale 0.0 (1 of 3) —", "— steering_scale 2.0 (2 of 3) —"]
    headings.append("— steering_scale 6.0 (3 of 3) —")
    assert [line for line in text.splitlines() if line.startswith("— ")] == headings, text
    assert text.rstrip().endswith(
        "Back at steering_scale 4.0, on the reply you started from. "
        "/compare shows the replies side by side."
    ), text
    assert "starts again" not in text


def test_each_reply_s_status_line_is_under_its_own_heading(root, tiny_tokenizer):
    """As a reply ends, its status line follows it, so the line about a value's reply is
    under that value's heading, not gathered after the last one."""
    from clarity_chat.cli import format_status

    c, _ = transformers_chat(root, tiny_tokenizer)
    loop, output = terminal(c)
    loop.handle("Hi")
    output.clear()
    loop.handle("/sweep temperature 0.9 0.3")
    conversation = c.session.conversation
    assert conversation is not None
    made = list(conversation.calls.values())[-2:]
    statuses = [format_status(call, True) for call in made]
    lines = [line for line in "".join(output).splitlines() if line]
    wanted = ["— temperature 0.9 (1 of 2) —", statuses[0]]
    wanted += ["— temperature 0.3 (2 of 2) —", statuses[1]]
    assert [line for line in lines if line in wanted] == wanted


def test_the_terminal_says_when_every_value_was_made_already(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, _ = transformers_chat(root, tiny_tokenizer)
    loop, output = terminal(c)
    loop.handle("Hi")
    loop.handle("/sweep temperature 0.9")
    output.clear()
    loop.handle("/sweep temperature 0.9")
    assert "".join(output).strip() == (
        "Every seed already has a reply at each of these values. /compare shows them."
    )


def test_the_terminal_says_the_starts_on_llama_cpp_and_a_way_back(llama):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, seen = llama
    loop, output = terminal(c)
    loop.handle("Hi")
    loop.handle("/sweep steering_scale")
    assert (
        "On llama.cpp the model starts again for each new strength and once to come back: 4 starts."
    ) in "".join(output)
    output.clear()
    seen["during_start"] = lambda: seen.update(cvec="fails" if len(seen["argv"]) == 6 else "loads")
    loop.handle("/sweep steering_scale 3")
    text = "".join(output)
    assert scales(seen)[5:] == [3.0, 4.0, 3.0]
    assert "! The model didn't start again at strength 4.0 (" in text, text
    assert text.rstrip().endswith(
        "This chat is at strength 3.0 now. To go back: /set steering_scale"
    ), text


def test_the_terminal_says_where_a_sweep_stopped(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    loop, output = terminal(c)
    loop.handle("Hi")
    backend.on_call = lambda: setattr(backend, "fail_with", "made-up failure")
    output.clear()
    loop.handle("/sweep temperature 0.9 0.3")
    text = "".join(output)
    assert "! Stopped. At temperature 0.3 (2 of 2): made-up failure" in text, text
    assert text.rstrip().endswith("/compare shows the replies side by side."), text


def test_the_terminal_says_where_a_sweep_was_cancelled(root, tiny_tokenizer):
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    loop, output = terminal(c)
    loop.handle("Hi")

    def during() -> None:
        if len(backend.calls) == 3:
            assert c.run("cancel", "", quiet)["cancelled"]

    backend.on_call = during
    output.clear()
    loop.handle("/sweep temperature 0.9 0.3 0.1")
    text = "".join(output)
    assert "Cancelled at temperature 0.3 (2 of 3).\n" in text, text
    assert "! Stopped." not in text, "a cancel you asked for isn't a stop"


def test_a_backend_error_in_a_sweep_is_a_stop_not_a_raise(root, tiny_tokenizer):
    """A failure the first reply of the first value meets is a stop too: the chat comes
    back, and the result says where."""
    assert "sweep" in COMMANDS, NO_SWEEP
    c, backend = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = head(c)
    backend.fail_with = "made-up failure"
    result = sweep(c, "temperature 0.9")
    assert result["stopped"] == "made-up failure"
    assert result["values"][0]["replies"] == []
    assert head(c) == start


@pytest.mark.parametrize(
    ("values", "starts"),
    [([], 0), ([0.0], 2), ([4.0, 0.0], 2), ([0.0, 4.0], 2), ([0.0, 2.0], 3), ([0.0, 4.0, 2.0], 4)],
)
def test_the_model_starts_once_for_each_change_of_strength(values, starts):
    """From strength 4.0 through `values` and back to it: a value the model already runs at
    starts nothing, so a sweep through the chat's own strength counts no start there."""
    assert model_starts(4.0, values) == starts
