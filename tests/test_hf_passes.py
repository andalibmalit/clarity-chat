"""Live: the forward passes Transformers' generate makes for a reply, on SmolLM2-135M-Instruct,
on the CPU and on MPS. A reading of a block's output is taken from these passes, so they pin
what a reading's check relies on:

- the first pass covers the whole prompt, with nothing in the cache;
- each later pass covers one token, the one the pass before chose;
- on MPS, generate may run one pass more than the reply has tokens, and that pass is the
  last one, on the reply's last token;
- a hook that only reads a block's output leaves the reply's token IDs and its logged
  log-probabilities equal, bit for bit.

Each way a reply ends is tried: a stop word, the token limit and an end token. SmolLM2 doesn't
think, and the backend has no code for thinking: a thinking reply is one generate call whose
reasoning is split from its text afterwards, so its passes are those of a reply that ends on an
end token or the limit, which stand in for it.

Run with `uv run pytest -m hf -k passes -s` to see each case's passes printed.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.session import Session
from tests.test_hf import REPO, _available, checks_ok, profile

pytestmark = pytest.mark.hf
if (reason := _available()) is not None:
    pytestmark = [pytest.mark.hf, pytest.mark.skip(reason=reason)]

# A text-mode header that shows the model short turns, so a reply tends to end on "\nUser:".
TURNS = '"A conversation between User and Assistant.\\n\\nUser: Hi.\\nAssistant: Hello.\\n"'

# Each way a reply ends: the profile, its settings, the message, and the stop_type wanted.
ENDINGS = {
    "a stop word": ("smol-text", {"header": TURNS}, "How are you?", "word"),
    "the token limit": ("smol-chat", {"max_tokens": "6"}, "Tell me about rivers.", "limit"),
    "an end token": ("smol-chat", {}, "Say hello in one word.", "eos"),
}


@contextmanager
def watched(model: Any) -> Generator[tuple[list[dict], list[int]]]:
    """Record each forward pass of `model` (its input token IDs, and how many tokens its cache
    held) and how many rows its middle block gave each time. The hooks only read."""
    from clarity_chat.steering import model_blocks

    passes: list[dict] = []
    rows: list[int] = []

    def before(module: Any, args: Any, kwargs: dict) -> None:
        ids = kwargs["input_ids"] if "input_ids" in kwargs else args[0]
        cache = kwargs.get("past_key_values")
        cached = 0 if cache is None else int(cache.get_seq_length())
        passes.append({"ids": ids[0].tolist(), "cached": cached})

    def after(module: Any, args: Any, output: Any) -> None:
        out = output[0] if isinstance(output, tuple) else output
        rows.append(int(out.detach().float().cpu().shape[1]))

    blocks = model_blocks(model)
    handles = [
        model.register_forward_pre_hook(before, with_kwargs=True),
        blocks[len(blocks) // 2].register_forward_hook(after),
    ]
    try:
        yield passes, rows
    finally:
        for handle in handles:
            handle.remove()


def shown(pairs: list) -> str:
    """The first three items and the last two."""
    return f"{pairs[:3]} ... {pairs[-2:]}" if len(pairs) > 5 else str(pairs)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("ending", ENDINGS)
def test_generate_s_passes_for_each_way_a_reply_ends(tmp_path: Path, device: str, ending: str):
    base, settings, message, wanted = ENDINGS[ending]
    session = Session(REPO, logs_dir=tmp_path)
    folder = tmp_path / "profiles"
    folder.mkdir()

    def say(seed: int) -> dict:
        name = profile(folder, base, device=f'"{device}"', seed=str(seed), **settings)
        with open(name, "a", encoding="utf-8") as f:
            f.write("logprobs = 5\n")  # [settings] is the file's last table
        session.new_conversation(name)
        return session.say(message).record

    try:
        for seed in range(42, 50):  # the first seed whose reply ends the way wanted
            plain = say(seed)
            if plain["stop_type"] == wanted:
                break
        else:
            pytest.fail(f"no seed from 42 to 49 gave a reply that ends on {ending}")
        backend: Any = session.backend  # the Transformers backend, which has a model
        with watched(backend.model) as (passes, rows):
            record = say(seed)
    finally:
        session.close()
    checks_ok(plain)
    checks_ok(record)
    prompt, output = record["prompt_ids"], record["output_ids"]
    extra = len(passes) - len(output)
    print(
        f"\n{device}, {ending} (seed {seed}, stop_type {record['stop_type']}): "
        f"{len(prompt)} prompt tokens, {len(output)} reply tokens, {len(passes)} passes "
        f"({extra} extra)\n"
        f"  (tokens in, tokens cached) per pass: "
        f"{shown([(len(p['ids']), p['cached']) for p in passes])}\n"
        f"  middle block's rows per pass: {shown(rows)}"
    )

    # A read-only hook changes nothing.
    assert record["output_ids"] == plain["output_ids"]
    assert record["logprobs"]["tokens"] == plain["logprobs"]["tokens"]
    # The first pass: the whole prompt, nothing cached.
    assert passes[0] == {"ids": prompt, "cached": 0}
    # Each later pass: the token the pass before chose, after everything before it. So an
    # extra pass can only come last, on the reply's last token.
    for k, seen in enumerate(passes[1:], start=1):
        assert seen == {"ids": [output[k - 1]], "cached": len(prompt) + k - 1}
    # One pass per reply token; on MPS there may be one more.
    assert extra in ((0, 1) if device == "mps" else (0,))
    # The block ran once a pass: the prompt's rows, then one row each.
    assert rows == [len(prompt)] + [1] * (len(passes) - 1)
