"""The backend contract: the call record every backend writes, for each way a reply ends.

The live tiers run SCENARIOS on SmolLM2 through each real backend and keep each record's
shape in `fixtures/backend_shapes.json` (committed). Offline, `test_contract.py` runs the
same scenarios on FakeBackend and holds it to the llama.cpp shapes, so a fake that drifts
from the real backends fails in CI. Differences that are expected are written down below.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

SHAPES = Path(__file__).parent / "fixtures" / "backend_shapes.json"

# Record fields that hold dicts whose keys are part of the contract.
NESTED = ("request", "backend", "backend_settings", "timings", "response", "generation_settings")

# The four ways a reply ends (Result.stop_type). "word" runs in text mode, the rest in chat.
SCENARIOS = ("eos", "word", "limit", "cancelled")

# On the conversation alone, SmolLM2 in text mode can end its reply with its end token, so
# no stop string fires. Under this header it goes on to write the next "User:" line, which
# the text profile's stop string cuts. The live tiers' text profile adds it.
STOP_HEADER = "A conversation between User and Assistant.\n\n"

Allowances = dict[tuple[str, ...], tuple[str, frozenset[str]]]  # difference -> why, where
ALL = frozenset(SCENARIOS)
REPLIED = frozenset({"eos", "word", "limit"})  # llama.cpp's final chunk came
CANCELLED = frozenset({"cancelled"})

# Where FakeBackend may differ from llama.cpp's record, why, and in which scenarios. Each
# entry must still be a real difference in each scenario it names, so none goes stale.
FAKE_DIFFERS: Allowances = {}

# The ways a tracked chat reply ends: tracking needs chat mode, so no stop word.
TRACKED = ("eos", "limit", "cancelled")

# Where FakeBackend, as the Transformers backend, may differ from a tracked Transformers
# call's record, why, and in which scenarios. Each entry must still be a real difference.
FAKE_TRACKED_DIFFERS: Allowances = {}


def tracking_parts(shape: dict[str, Any]) -> dict[str, Any]:
    """What tracking adds to a call record's shape: the `track` field's type, request.track,
    and checks.track's keys."""
    return {
        "track": shape["fields"].get("track"),
        "request.track": "track" in shape["keys"].get("request", []),
        "checks.track": shape["checks"].get("track"),
    }


# The live tests behind the fake's thinking replies (FakeBackend._pieces): llama-server
# sends each marker's ID with the marker's text, each end token's ID with no text, and a
# character split across IDs as one chunk with the character whole and an ID missing. The
# fake sends that only with split_characters set; otherwise each of the character's first
# IDs comes with empty text, which llama-server never sends but which joins to the same text.
THINKING_LIVE = {
    "harmony": "-m gptoss: test_a_gptoss_reply_s_chunks_are_as_the_fake_sends_them",
    "gemma4": "-m gemma: test_a_gemma_reply_s_chunks_are_as_the_fake_sends_them",
    "think_tags": (
        "-m qwen: test_qwen3_with_thinking_on_splits_its_reply_at_its_tags; -m olmo: "
        "test_olmo_3_think_s_reply_starts_in_reasoning_and_its_chunks_are_as_the_fake_sends"
    ),
}
# No live test stands behind the fake's text for `<|constrain|>` (the marker as written, as
# for gpt-oss's other markers): no gpt-oss reply seen so far held one.

# Where Transformers' record differs from llama.cpp's, why, and in which scenarios.
BACKENDS_DIFFER: Allowances = {
    ("keys", "request"): ("each backend logs its own request body", ALL),
    ("keys", "backend"): ("describe() names each backend's own versions", ALL),
    ("keys", "backend_settings"): ("each backend's neutral values have their own names", ALL),
    ("keys", "response"): ("Transformers logs the effective GenerationConfig instead", ALL),
    ("keys", "timings"): ("Transformers measures four of llama-server's timing names", ALL),
    ("checks",): ("each backend runs its own checks", ALL),
    ("keys", "generation_settings"): ("llama-server's echo; Transformers has none", REPLIED),
    ("fields", "generation_settings"): ("llama-server's echo; Transformers has none", REPLIED),
    ("fields", "tokens_cached"): ("llama-server reports it; Transformers has no cache", REPLIED),
    ("fields", "truncated"): ("llama-server reports it; Transformers has none", REPLIED),
    # On a cancel, llama.cpp's stream ends before its final chunk, which holds the counts.
    ("fields", "tokens_evaluated"): ("llama.cpp has no count after a cancel", CANCELLED),
    ("fields", "tokens_predicted"): ("llama.cpp has no count after a cancel", CANCELLED),
}


def allowed(table: Allowances, scenario: str) -> set[tuple[str, ...]]:
    """The differences `table` allows in `scenario`."""
    return {key for key, (_, scenarios) in table.items() if scenario in scenarios}


def type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def field_type(field: str, value: Any) -> str:
    """A field's type in the shape. `recommended` is a table when the profile takes the model's
    recommended settings, and null when it doesn't. That depends on the profile, not the backend.
    Two tiers write one shape key from different profiles (`think_tags`, from Qwen3 and OLMo 3
    Think), so either is one type here."""
    if field == "recommended" and (value is None or isinstance(value, dict)):
        return "dict or null"
    return type_name(value)


def shape(record: dict[str, Any], pieces: list[str], end_ids: list[int]) -> dict[str, Any]:
    """What the contract compares: field names and types, nested keys, each check's keys,
    the flags, whether the streamed pieces add up to the reply, and whether the output IDs
    end with an end token."""
    return {
        "fields": {k: field_type(k, v) for k, v in sorted(record.items())},
        "keys": {k: sorted(record[k]) for k in NESTED if isinstance(record.get(k), dict)},
        "checks": {k: sorted(v) for k, v in sorted(record.get("checks", {}).items())},
        # not_applied depends on the profile's settings and the backend, not the stop: the
        # smol profiles' sampler order isn't Transformers' fixed order.
        "flags": sorted(f for f in record["flags"] if f != "not_applied"),
        "pieces_join_to_output_text": "".join(pieces) == record["output_text"],
        "output_ids_end_with_end_token": bool(record["output_ids"])
        and record["output_ids"][-1] in end_ids,
    }


def run_scenarios(
    session: Any, chat: str, text: str, header: str = ""
) -> dict[str, dict[str, Any]]:
    """Each scenario on `session`, with the chat-mode and text-mode profiles given. `header`
    is text the text profile's prompt must hold for its stop string to fire."""
    return {scenario: run_one(session, scenario, chat, text, header) for scenario in SCENARIOS}


def run_one(session: Any, scenario: str, chat: str, text: str, header: str = "") -> dict[str, Any]:
    pieces: list[str] = []
    cancel = threading.Event()

    def on_text(piece: str, part: str | None) -> None:
        pieces.append(piece)
        if scenario == "cancelled" and len(pieces) == 1:
            # From another thread, between two pieces, as a UI's Stop button does.
            setter = threading.Thread(target=cancel.set)
            setter.start()
            setter.join()

    if scenario == "word":
        session.new_conversation(text)
        session.say("What is the capital of France?")
        record = session.say("And of Italy?", on_text=on_text).record
        assert header in record["prompt_text"], record["prompt_text"]
    else:
        session.new_conversation(chat)
        if scenario == "limit":
            session.set_setting("max_tokens", "4")
        message = "Name one colour." if scenario == "eos" else "Write a long poem."
        record = session.say(message, on_text=on_text, cancel=cancel).record
    assert record["stop_type"] == scenario, (scenario, record["output_text"])
    return shape(record, pieces, [session.tokenizer.tok.eos_token_id])


def differences(a: dict[str, Any], b: dict[str, Any]) -> dict[tuple[str, ...], Any]:
    """Where two scenario shapes differ, keyed like FAKE_DIFFERS."""
    found: dict[tuple[str, ...], Any] = {}
    for part in ("fields", "keys"):
        for name in sorted(set(a[part]) | set(b[part])):
            if a[part].get(name) != b[part].get(name):
                found[(part, name)] = (a[part].get(name), b[part].get(name))
    for part in ("checks", "flags", "pieces_join_to_output_text", "output_ids_end_with_end_token"):
        if a[part] != b[part]:
            found[(part,)] = (a[part], b[part])
    return found


def check_or_write(backend: str, shapes: dict[str, dict[str, Any]]) -> None:
    """Live tiers: compare with the committed shapes; on a difference, write the new ones
    and fail, so the change is read in the diff and committed on purpose."""
    saved = json.loads(SHAPES.read_text(encoding="utf-8")) if SHAPES.exists() else {}
    if saved.get(backend) == shapes:
        return
    saved[backend] = shapes
    SHAPES.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    raise AssertionError(
        f"{backend}'s call records changed shape: {SHAPES.name} is rewritten. Read the diff, "
        "then commit it (and fix FakeBackend if test_contract.py now fails)."
    )
