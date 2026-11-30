"""The live tests' raw llama-server requests, read offline from their source."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIVE = ("tests/test_hf.py", "tests/test_gemma.py")


def first_token_bodies() -> list[tuple[str, int, dict]]:
    """Every dict literal in the live tests that asks for probabilities before sampling,
    as (file, line, {key: literal value or None})."""
    found = []
    for name in LIVE:
        tree = ast.parse((REPO / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = [k.value if isinstance(k, ast.Constant) else None for k in node.keys]
            if "post_sampling_probs" not in keys:
                continue
            values = {}
            for key, value in zip(keys, node.values, strict=True):
                try:
                    values[key] = ast.literal_eval(value)
                except ValueError:
                    values[key] = None  # a name or call: read at run time
            found.append((name, node.lineno, values))
    return found


def test_the_raw_first_token_requests_sample_greedily_with_a_fixed_seed():
    """llama-server keeps a generated token's probabilities only when the text so far is
    whole UTF-8, so a sampled byte token leaves `completion_probabilities` out of the reply.
    Greedy sampling with a fixed seed makes the one token the same on every run."""
    bodies = first_token_bodies()
    assert bodies, f"no raw first-token request found in {LIVE}"
    unpinned = [
        f"{name}:{line}"
        for name, line, body in bodies
        if body.get("temperature") != 0.0
        or not isinstance(body.get("seed"), int)
        or body["seed"] < 0
    ]
    assert not unpinned, f"these requests sample at the server's defaults: {unpinned}"


def test_a_reply_without_probabilities_fails_with_its_keys_and_stop_fields():
    """The live tests read the reply through `first_token_logprobs`, which names what the
    server sent instead of raising a bare KeyError."""
    from tests.test_hf import first_token_logprobs

    reply = {
        "content": "",
        "stop_type": "limit",
        "stopping_word": "",
        "tokens_predicted": 1,
        "generation_settings": {"temperature": 0.0, "seed": 0},
    }
    with pytest.raises(AssertionError) as raised:
        first_token_logprobs(reply)
    said = str(raised.value)
    assert "the reply's keys: ['content', 'generation_settings', 'stop_type'" in said
    assert "'stop_type': 'limit'" in said and "'tokens_predicted': 1" in said
    top = [{"id": 1, "token": "a", "logprob": -0.1}]
    assert (
        first_token_logprobs({**reply, "completion_probabilities": [{"top_logprobs": top}]}) == top
    )
    with pytest.raises(AssertionError, match="'temperature': 0.8"):
        first_token_logprobs({**reply, "generation_settings": {"temperature": 0.8, "seed": 0}})
