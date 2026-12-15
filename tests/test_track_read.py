"""Reading a block's output along a tracked vector during a call, on tiny models in bf16 on the
CPU: the hook, its values, and checks.track. The pass shapes these rely on are the ones
tests/test_hf_passes.py pins on SmolLM2, on the CPU and on MPS."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from clarity_chat import track as tracking
from clarity_chat.backends import CHECK_HELP, BackendError
from clarity_chat.profiles import ConfigError
from clarity_chat.steering import Steering, load, model_blocks
from clarity_chat.track import Reading, Tracked
from tests.fakes import FakeBackend
from tests.test_steering import PROMPT, SETTINGS, directions, sha, tiny, write

REPO = Path(__file__).resolve().parents[1]
TYPES = ["llama", "olmo3", "gemma4", "qwen3"]


def vector(tmp_path, name, blocks, seed=0, model_type="llama"):
    path = write(tmp_path / name, directions(*blocks, seed=seed), model_hint=model_type)
    return load(path, sha(path.read_bytes()))


@pytest.fixture(params=TYPES)
def backend(request, tiny_tokenizer):
    """The Transformers backend on a tiny model of each steerable type, with the tiny
    tokenizer."""
    from clarity_chat.backends.transformers_hf import TransformersBackend

    model, _ = tiny(request.param, vocab_size=258)
    backend = TransformersBackend("cpu", 64)
    backend.model = model
    backend.tokenizer = tiny_tokenizer.tok
    backend.eos_ids, backend.eos_from = [257], "generation_config.json"
    return backend


def calm(tmp_path, backend, blocks=(1, 3)):
    return Tracked(
        "local/vectors/calm.gguf",
        vector(tmp_path, "calm.gguf", blocks, model_type=backend.model.config.model_type),
        [*blocks],
    )


def step_by_step(backend, prompt, output, block, direction):
    """The block's output at the last position, along `direction` at length 1, read the way
    generate runs: the prompt in one pass, then one token per pass with the cache."""
    import torch

    model = backend.model
    unit = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
    rows = []
    handle = model_blocks(model)[block].register_forward_hook(
        lambda module, args, out: rows.append(out[0, -1].float().numpy().astype(np.float64))
    )
    try:
        with torch.inference_mode():
            ids = torch.tensor([prompt])
            out = model(ids, attention_mask=torch.ones_like(ids), use_cache=True)
            for k, token in enumerate(output[:-1]):
                out = model(
                    torch.tensor([[token]]),
                    attention_mask=torch.ones(1, len(prompt) + k + 1, dtype=torch.long),
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
    finally:
        handle.remove()
    return [float(row @ unit) for row in rows]


def read(result, table=0):
    """The values a call read for one table, by block."""
    assert isinstance(result.track, list), result.track
    return result.track[table]["values"]


def hooks_left(model):
    blocks = model_blocks(model)
    return sum(len(b._forward_hooks) for b in blocks) + len(model._forward_pre_hooks)


# --- the call -----------------------------------------------------------------------------


def test_a_tracked_call_reads_each_block_once_per_pass(tmp_path, backend):
    tracked = calm(tmp_path, backend)
    plain = backend.complete(PROMPT, {**SETTINGS, "logprobs": 5}, [])
    result = backend.complete(PROMPT, {**SETTINGS, "logprobs": 5}, [], track=[tracked])
    n = len(result.token_ids)
    assert result.request.get("track") == [
        {"file": "local/vectors/calm.gguf", "sha256": tracked.vector.sha256, "layers": [1, 3]}
    ]
    assert result.checks.get("track") == {
        "ok": True,
        "model_passes": n,
        "rows": {"1": n, "3": n},
        "first_pass_tokens": {"1": len(PROMPT), "3": len(PROMPT)},
    }
    assert len(result.track) == 1
    assert {block: len(values) for block, values in read(result).items()} == {"1": n, "3": n}
    # Reading changes nothing: the same tokens, and the same log-probabilities.
    assert result.token_ids == plain.token_ids
    assert result.logprobs == plain.logprobs
    assert "check_failed:track" not in result.flags
    assert set(result.checks) <= set(CHECK_HELP)
    assert hooks_left(backend.model) == 0


def test_an_untracked_call_records_no_tracking(backend):
    result = backend.complete(PROMPT, SETTINGS, [])
    assert "track" not in result.request
    assert "track" not in result.checks
    assert result.track is None


def test_each_value_is_the_block_s_output_along_the_vector_at_the_token_it_chose(tmp_path, backend):
    """Value 0 is read at the prompt's last token, before the reply; value i is the state that
    chose output token i."""
    tracked = calm(tmp_path, backend)
    result = backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    expected = {
        str(block): pytest.approx(
            step_by_step(
                backend, PROMPT, result.token_ids, block, tracked.vector.directions[block]
            ),
            rel=1e-5,
            abs=1e-5,  # float32's rounding, on a value near zero
        )
        for block in (1, 3)
    }
    assert result.track == [{"values": expected}]


def test_the_reading_is_taken_after_the_steering(tmp_path, backend):
    """On a steered call the reading holds the steering's push: at block 1, value 0 grows by
    the scale times the direction's length, since the prompt pass is the same up to block 1."""
    tracked = calm(tmp_path, backend, blocks=(1,))
    steer = Steering(tracked.file, tracked.vector, 40.0, [1])
    plain = backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    steered = backend.complete(
        PROMPT, {**SETTINGS, "steering_scale": 40.0}, [], steering=steer, track=[tracked]
    )
    push = 40.0 * float(np.linalg.norm(tracked.vector.directions[1].astype(np.float64)))
    moved = read(steered)["1"][0] - read(plain)["1"][0]
    assert moved == pytest.approx(push, rel=0.02)
    assert steered.checks["track"]["ok"] and steered.checks["steering"]["ok"]
    assert hooks_left(backend.model) == 0


def test_two_tables_on_one_block_each_read_their_own_vector(tmp_path, backend):
    first = calm(tmp_path, backend, blocks=(1, 3))
    other = vector(tmp_path, "plain.gguf", (1,), seed=1)
    second = Tracked("local/vectors/plain.gguf", other, [1])
    both = backend.complete(PROMPT, SETTINGS, [], track=[first, second])
    alone = [read(backend.complete(PROMPT, SETTINGS, [], track=[t])) for t in (first, second)]
    assert [read(both, 0), read(both, 1)] == alone
    assert read(both, 0)["1"] != read(both, 1)["1"]
    assert both.checks["track"]["rows"] == {"1": len(both.token_ids), "3": len(both.token_ids)}


def guide_reader() -> str:
    """The lines in the guide's "Read a block's output from a logged call"."""
    guides = REPO / "docs" / "guides.md"
    section = guides.read_text(encoding="utf-8").split(
        "\n## Read a block's output from a logged call\n", 1
    )[1]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


@pytest.mark.parametrize("steer", [False, True])
def test_the_guide_s_lines_read_what_the_call_logged(tmp_path, backend, monkeypatch, steer):
    """The guide's by-hand lines, run from the project folder on an export's call line, print
    True: step by step, under the call's own steering, they read exactly the values it
    logged. The hf tier runs them on SmolLM2 from a real export, on the CPU and on MPS."""
    import contextlib
    import io
    import json

    from clarity_chat.export import logged_steering, logged_track

    folder = tmp_path / "local" / "vectors"
    folder.mkdir(parents=True)
    model_type = backend.model.config.model_type
    calm = vector(folder, "calm.gguf", (1, 3), model_type=model_type)
    tracked = Tracked("local/vectors/calm.gguf", calm, [1, 3])
    steering = Steering(tracked.file, calm, 40.0, [1]) if steer else None
    settings = {**SETTINGS, "steering_scale": 40.0} if steer else SETTINGS
    result = backend.complete(PROMPT, settings, [], steering=steering, track=[tracked])
    assert result.checks["track"]["ok"]
    logged = {"request": result.request, "track": result.track}
    call = {
        "prompt_ids": PROMPT,
        "output_ids": result.token_ids,
        "steering": logged_steering(logged),
        "track": logged_track(logged),
    }
    assert (call["steering"] != "none") == steer
    exports = tmp_path / "logs" / "exports"
    exports.mkdir(parents=True)
    lines = [json.dumps({"made_up_header": True}), json.dumps(call)]
    (exports / "ID.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(guide_reader(), {"model": backend.model})
    assert printed.getvalue() == "True\n"
    assert hooks_left(backend.model) == 0


def test_the_hooks_come_off_however_the_call_ends(tmp_path, backend, monkeypatch):
    tracked = calm(tmp_path, backend)
    limit = backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    assert limit.stop_type == "limit" and hooks_left(backend.model) == 0

    # The first token that isn't a repeat ends the reply, after k + 1 tokens; a reply of one
    # token over and over ends at its first.
    later = (k for k, t in enumerate(limit.token_ids) if k and t not in limit.token_ids[:k])
    k = next(later, 0)
    backend.eos_ids = [limit.token_ids[k]]
    eos = backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    assert eos.stop_type == "eos" and hooks_left(backend.model) == 0
    assert {block: len(values) for block, values in read(eos).items()} == {"1": k + 1, "3": k + 1}
    backend.eos_ids = [257]

    cancel = threading.Event()
    passes = []

    def third(module, args, output):  # a Ctrl-C mid-reply, after three forward passes
        passes.append(1)
        if len(passes) == 3:
            cancel.set()

    lm_head = backend.model.get_output_embeddings()
    handle = lm_head.register_forward_hook(third)
    try:
        cut = backend.complete(PROMPT, SETTINGS, [], cancel=cancel, track=[tracked])
    finally:
        handle.remove()
    assert cut.stop_type == "cancelled" and cut.token_ids
    assert cut.track == {"unavailable": "cancelled"}
    assert "track" not in cut.checks
    assert hooks_left(backend.model) == 0

    def fail(*args, **kwargs):
        assert hooks_left(backend.model) > 0
        raise RuntimeError("made-up failure")

    monkeypatch.setattr(backend.model, "generate", fail)
    with pytest.raises(BackendError, match="made-up failure"):
        backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    monkeypatch.undo()
    assert hooks_left(backend.model) == 0


def test_a_replay_tracks_as_logged_or_is_refused(tmp_path, backend):
    tracked = calm(tmp_path, backend)
    result = backend.complete(PROMPT, SETTINGS, [], track=[tracked])
    logged = result.request.get("track")
    assert isinstance(logged, list)
    # The session adds each table's label to the logged entry; a replay compares the rest.
    request = {**result.request, "track": [{**logged[0], "held_out": {}}]}
    again = backend.complete(PROMPT, SETTINGS, [], request=request, track=[tracked])
    assert again.token_ids == result.token_ids and again.track == result.track
    with pytest.raises(BackendError, match=r"\[\[track\]\]"):
        backend.complete(PROMPT, SETTINGS, [], request=result.request)
    moved = Tracked(tracked.file, tracked.vector, [1])
    with pytest.raises(BackendError, match=r"\[\[track\]\]"):
        backend.complete(PROMPT, SETTINGS, [], request=result.request, track=[moved])


def test_a_direction_of_zeros_is_refused(tmp_path, backend):
    values = directions(1, 3)
    values[1] = np.zeros_like(values[1])
    path = write(tmp_path / "flat.gguf", values)
    flat = Tracked("local/vectors/flat.gguf", load(path, sha(path.read_bytes())), [1, 3])
    with pytest.raises(ConfigError, match="direction.1 is all zeros"):
        backend.complete(PROMPT, SETTINGS, [], track=[flat])
    assert hooks_left(backend.model) == 0


def test_a_dropped_row_is_flagged(tmp_path, backend, monkeypatch):
    """Say a later Transformers skipped a block in one pass: the check fails and the call is
    flagged."""
    real = tracking.read

    def dropping(*args, **kwargs):
        context = real(*args, **kwargs)
        reading = context.__enter__()
        try:
            yield reading
        finally:
            reading.tokens[3].pop()
            reading.values[3].pop()
            context.__exit__(None, None, None)

    from contextlib import contextmanager

    monkeypatch.setattr(tracking, "read", contextmanager(dropping))
    result = backend.complete(PROMPT, SETTINGS, [], track=[calm(tmp_path, backend)])
    assert result.checks.get("track", {}).get("ok") is False
    assert "check_failed:track" in result.flags


def test_a_failed_check_keeps_every_row_it_read(tmp_path, backend, monkeypatch):
    """Say a later Transformers read block 1 twice in the last pass: the check fails, and
    block 1 keeps its extra row while block 3 keeps its own."""
    real = tracking.read

    def doubling(*args, **kwargs):
        context = real(*args, **kwargs)
        reading = context.__enter__()
        try:
            yield reading
        finally:
            reading.tokens[1].append(1)
            reading.values[1].append(reading.values[1][-1])
            context.__exit__(None, None, None)

    from contextlib import contextmanager

    monkeypatch.setattr(tracking, "read", contextmanager(doubling))
    result = backend.complete(PROMPT, SETTINGS, [], track=[calm(tmp_path, backend)])
    assert result.checks.get("track", {}).get("ok") is False
    assert result.track is not None and not isinstance(result.track, dict)
    n = len(result.token_ids)
    assert {b: len(v) for b, v in result.track[0]["values"].items()} == {"1": n + 1, "3": n}


# --- the check, on made-up pass shapes ----------------------------------------------------


def reading(*tokens):
    """A Reading of block 1 whose passes took these token counts, with value k at pass k."""
    torch = pytest.importorskip("torch")
    values = [torch.tensor([float(k)]) for k in range(len(tokens))]
    return Reading({1: [0]}, {1: list(tokens)}, {1: values})


@pytest.mark.parametrize(
    ("tokens", "passes", "mps", "ok"),
    [
        ((4, 1, 1), 3, False, True),
        ((4, 1, 1, 1), 4, True, True),  # MPS's extra pass, last
        ((4, 1, 1), 3, True, True),  # MPS needn't run it
        ((4, 1, 1, 1), 4, False, False),  # an extra pass on the CPU
        ((4, 1), 3, False, False),  # a pass the block missed
        ((4, 1, 1, 1, 1), 5, True, False),  # two extra passes
        ((3, 1, 1), 3, False, False),  # the first pass didn't cover the prompt
        ((4, 2, 1), 3, False, False),  # a later pass of two tokens
        ((4, 1, 1), 2, False, False),  # the block ran twice in a pass
    ],
)
def test_the_check_wants_the_prompt_then_one_token_a_pass(tokens, passes, mps, ok):
    found = reading(*tokens).check(prompt=4, generated=3, passes=passes, mps=mps)
    assert found == {
        "ok": ok,
        "model_passes": passes,
        "rows": {"1": len(tokens)},
        "first_pass_tokens": {"1": tokens[0]},
    }


def test_mps_s_extra_row_is_dropped_from_the_values(tmp_path):
    tracked = [Tracked("local/vectors/v.gguf", vector(tmp_path, "v.gguf", (1,)), [1])]
    assert reading(4, 1, 1, 1).values_for(tracked, generated=3, ok=True) == [
        {"values": {"1": [0.0, 1.0, 2.0]}}
    ]
    # A row beside the wrong token isn't cut to fit: the check failed, and every row stays.
    assert reading(4, 1, 1, 1).values_for(tracked, generated=3, ok=False) == [
        {"values": {"1": [0.0, 1.0, 2.0, 3.0]}}
    ]


# --- the fake backend ---------------------------------------------------------------------


def test_the_fake_backend_reads_a_value_per_token_for_each_block(tmp_path):
    fake = FakeBackend()
    fake.replies = ["Made-up words."]
    v = Tracked("local/vectors/calm.gguf", vector(tmp_path, "calm.gguf", (1, 3)), [1, 3])
    result = fake.complete([1, 2, 3], {**SETTINGS, "max_tokens": 64}, [], track=[v])
    n = len(result.token_ids)
    assert {block: len(values) for block, values in read(result).items()} == {"1": n, "3": n}
    assert result.checks["track"]["ok"] is True
    assert fake.calls[-1]["track"] == [v]
