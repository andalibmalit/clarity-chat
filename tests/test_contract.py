"""FakeBackend keeps to the contract the real backends' call records set (tests/contract.py).

The shapes come from SmolLM2 runs on each backend (`-m live` and `-m hf`), committed in
fixtures/backend_shapes.json. These tests read that file; they need no model.
"""

from __future__ import annotations

import json

import pytest

from clarity_chat.session import Session
from tests import contract
from tests.fakes import FakeBackend

LONG = " The sea is wide and the sky is grey, and the gulls cry out at the end of day."


def saved_shapes() -> dict:
    return json.loads(contract.SHAPES.read_text(encoding="utf-8"))


@pytest.fixture
def fake_shapes(fetched_root, chat_tokenizer):
    replies = [" Blue.", " Paris.", " Rome.\nUser: And Spain?", LONG, LONG]
    backend = FakeBackend(replies, tokenizer=chat_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    return contract.run_scenarios(session, chat="chat", text="text")


@pytest.mark.parametrize("scenario", contract.SCENARIOS)
def test_the_fake_backend_writes_llama_cpps_record_shapes(fake_shapes, scenario):
    found = contract.differences(saved_shapes()["llama.cpp"][scenario], fake_shapes[scenario])
    assert set(found) - contract.allowed(contract.FAKE_DIFFERS, scenario) == set()
    # An allowance nothing needs any more is removed, so the contract doesn't loosen.
    assert contract.allowed(contract.FAKE_DIFFERS, scenario) <= set(found)


@pytest.mark.parametrize("scenario", contract.SCENARIOS)
def test_the_real_backends_differ_only_where_written_down(scenario):
    shapes = saved_shapes()
    found = contract.differences(shapes["llama.cpp"][scenario], shapes["transformers"][scenario])
    assert set(found) - contract.allowed(contract.BACKENDS_DIFFER, scenario) == set()
    assert contract.allowed(contract.BACKENDS_DIFFER, scenario) <= set(found)


@pytest.fixture
def fake_tracked_shapes(root, chat_tokenizer):
    """A tracked chat's scenarios on the fake Transformers backend, a made-up vector
    tracked at one block."""
    from tests.test_steering import steer_root
    from tests.test_track_profile import tracked

    steer_root(root)
    backend = FakeBackend([" Blue.", LONG, LONG], tokenizer=chat_tokenizer)
    backend.name = "transformers"
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    name = tracked(root, ['file = "local/vectors/calm.gguf"\nsha256 = "SHA"\nlayers = [2]'])
    return {s: contract.run_one(session, s, name, "") for s in contract.TRACKED}


@pytest.mark.parametrize("scenario", contract.TRACKED)
def test_the_fake_backend_writes_a_tracked_call_s_record_shape(fake_tracked_shapes, scenario):
    """Held to the shape `-m hf` keeps for a tracked SmolLM2 call on Transformers. The fake
    writes llama.cpp's record, so it differs where the two backends do, and where
    FAKE_TRACKED_DIFFERS says; what tracking adds (the `track` field, request.track and
    checks.track) must match exactly, since those differences allow the whole of
    `checks` and request's keys."""
    saved = saved_shapes()["transformers tracked"][scenario]
    fake = fake_tracked_shapes[scenario]
    assert contract.tracking_parts(fake) == contract.tracking_parts(saved)
    found = set(contract.differences(saved, fake))
    allowed = contract.allowed(contract.FAKE_TRACKED_DIFFERS, scenario)
    assert found - contract.allowed(contract.BACKENDS_DIFFER, scenario) - allowed == set()
    assert allowed <= found


def test_a_record_s_shape_is_the_same_whether_its_profile_takes_the_recommended_settings():
    """Two live tiers write the same key from different profiles: one with
    use_recommended, which logs `recommended` as a table, and one without, which logs
    null. Their shapes must agree, or each tier rewrites the other's. Any other type still
    shows as itself, so it fails the shape."""
    plain = {"flags": [], "output_text": "A.", "output_ids": [1], "recommended": None}
    taken = {**plain, "recommended": {"temperature": 0.6}}
    assert contract.shape(taken, ["A."], [1]) == contract.shape(plain, ["A."], [1])
    listed = contract.shape({**plain, "recommended": []}, ["A."], [1])
    assert listed["fields"]["recommended"] == "list"  # any other type still shows as itself


def test_the_fake_backend_writes_a_gpt_oss_reply_s_record_shape(fetched_root, harmony_tokenizer):
    """A reasoned reply on a made-up harmony tokenizer, ended by <|return|> as gpt-oss's
    replies end, against the shape `-m gptoss` keeps for a gpt-oss reply."""
    reply = (
        "<|channel|>analysis<|message|>Made-up reasoning.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Made-up answer."
    )
    backend = FakeBackend([reply], tokenizer=harmony_tokenizer)
    backend.end, backend.split_characters = "<|return|>", True
    session = Session(
        fetched_root, backend=backend, tokenizer_loader=lambda r, v: harmony_tokenizer
    )
    session.new_conversation("chat")
    session.set_setting("max_tokens", "400")  # room for the whole reply
    parts: dict[str | None, str] = {}

    def on_text(piece: str, part: str | None) -> None:
        parts[part] = parts.get(part, "") + piece

    record = session.say("Hello", on_text=on_text).record
    ends = harmony_tokenizer.tok.convert_tokens_to_ids(["<|return|>", "<|call|>", "<|endoftext|>"])
    fake = contract.shape(record, [parts.get("reasoning", ""), parts.get("answer", "")], ends)
    assert contract.differences(saved_shapes()["llama.cpp gpt-oss"]["eos"], fake) == {}
