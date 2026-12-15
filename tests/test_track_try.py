"""The try on new messages: sixteen everyday messages, each read as a chat's first turn under
the first system pair whose sides differ, decide whether a tracked vector tells its two
setups apart on messages it wasn't made from. The try's record lives beside the vector, and
a profile's load reads it, checks it and labels each [[track]] table. Made-up text and
made-up numbers only.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

import numpy as np
import pytest

from clarity_chat import steering
from clarity_chat import track as tracking
from clarity_chat.maker import prepare, toml_string
from clarity_chat.profiles import ConfigError
from tests.conftest import FIXTURES, GEMMA_MARKERS, HARMONY_MARKERS, build_tokenizer
from tests.test_maker_render import HF_CHAT, hf_root, profile, session_for
from tests.test_track_profile import CALM, digest, session, tracked
from tests.test_track_read import backend, calm
from tests.test_vector_make import GGUF, made, project, session_on

# the tiny Llama's project with brief.toml; the tiny model on each steerable type; and the
# tiny model's project on a fake Transformers backend, with calm.gguf at blocks 1 and 2
__all__ = ["backend", "project", "session"]

SYSTEM = ("Reply in a calm, even tone.", "Reply in an excited, breathless tone.")
NO_TRY = "no record of a try for this vector on this model"
UNSOUND = "its record doesn't add up"
TRIED = "local/vectors/calm.held-out.json"


# --- the prompt is the one a chat sends --------------------------------------------------


def shaped(tmp_path, name):
    """A made-up tokenizer on a real chat template from tests/fixtures, with the markers its
    format needs, and the profile lines a chat on it takes: a thinking switch, a pinned
    date."""
    template = (FIXTURES / name / "chat_template.jinja").read_text(encoding="utf-8")
    if name == "qwen3-8b":
        special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
        words = ("<think>", "</think>", "\n\n")
        tokenizer = build_tokenizer(tmp_path, None, False, template, special, "<|im_end|>", words)
        return tokenizer, "template_kwargs = { enable_thinking = false }"
    if name == "olmo3-think":
        special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>")
        return build_tokenizer(tmp_path, None, False, template, special, "<|endoftext|>"), ""
    if name == "gpt-oss-20b":
        tokenizer = build_tokenizer(tmp_path, None, False, template, HARMONY_MARKERS, "<|return|>")
        return (
            tokenizer,
            'template_date = "2026-11-30"\ntemplate_kwargs = { reasoning_effort = "low" }',
        )
    return build_tokenizer(tmp_path, None, False, template, GEMMA_MARKERS, "<turn|>"), ""


PRIMED = (
    'priming = [{ role = "user", content = "Hi." }, { role = "assistant", content = "Hello." }]\n'
    'template_kwargs = { greeting = "hey" }'
)
TEMPLATES = ["toy", "olmo3-instruct", "qwen3-8b", "olmo3-think", "gemma-4-e4b", "gpt-oss-20b"]


@pytest.mark.parametrize("name", TEMPLATES)
def test_a_new_message_s_prompt_is_a_chat_s_first_turn_under_that_system_message(
    root, tmp_path, name, chat_tokenizer, olmo_tokenizer
):
    """For each chat template the offline tests hold, thinking ones included, the try's token
    IDs for a new message are the prompt_ids of a first turn on the profile with that side's
    system message."""
    if name == "toy":
        tokenizer, extra = chat_tokenizer, PRIMED
    elif name == "olmo3-instruct":
        tokenizer, extra = olmo_tokenizer, ""
    else:
        tokenizer, extra = shaped(tmp_path, name)
    hf_root(root)
    session = session_for(root, tokenizer)
    session.backend.name = "transformers"
    session.backend.replies = ["Fine."] * 8
    sets = tracking.new_prompts(prepare(session, profile(root, extra=extra)), SYSTEM, 4096)
    assert isinstance(sets, dict) and set(sets) == {"first", "second"}, sets
    for k, (side, system) in enumerate(zip(("positive", "negative"), SYSTEM, strict=True)):
        text = HF_CHAT.replace('"Be brief."', toml_string(system))
        sided = profile(root, f"side-{k}", extra, text)
        for which, messages in zip(("first", "second"), tracking.MESSAGES, strict=True):
            for i in (0, len(messages) - 1):
                session.new_conversation(sided)
                record = session.say(messages[i]).record
                assert sets[which][side][i] == record["prompt_ids"], (which, side, i)
    session.close()


def test_the_messages_seed_and_directions_are_the_looks():
    """The try ships the measured looks' sixteen messages, their seed and their count of
    random directions: two sets of eight different messages."""
    from tests import test_held_out_look as look

    assert tracking.MESSAGES == look.MESSAGES
    assert (tracking.N_RANDOM, tracking.RANDOM_SEED) == (look.N_RANDOM, look.RANDOM_SEED)
    assert len({m for s in tracking.MESSAGES for m in s}) == 16


# --- the scale is tied to the reading ----------------------------------------------------


def test_a_tracked_call_s_value_0_is_the_try_s_reading_of_its_prompt(tmp_path, backend):
    """Value 0, read before the reply, is what the try's reader reads at the prompt's last
    token, to float32 rounding."""
    from tests.test_steering import PROMPT, SETTINGS

    table = calm(tmp_path, backend)
    result = backend.complete(PROMPT, SETTINGS, [], track=[table])
    along = {
        b: (d.astype(np.float64) / np.linalg.norm(d.astype(np.float64)))[None]
        for b, d in table.vector.directions.items()
    }
    read = tracking.read_prompts(backend.model, [PROMPT], along)
    assert set(read) == {1, 3}, read
    for b in (1, 3):
        value_0 = result.track[0]["values"][str(b)][0]
        assert read[b][0, 0] == pytest.approx(value_0, rel=1e-5, abs=1e-6), b


# --- the rule -------------------------------------------------------------------------------


def test_a_set_passes_only_over_the_spread_and_every_random_direction():
    """Column 0 reads along the vector, the rest along random directions. A set passes when
    its difference is more than the pairs' spread and more than every random direction's."""

    def at(positive, negative, spread_sides):
        low, high = spread_sides
        sides = {
            "positive": tracking.side(np.array([low, high])),
            "negative": tracking.side(np.array([0.0])),
        }
        first = tracking.on_set(np.array(positive), np.array(negative))
        return tracking.filled({**sides, "first": first, "second": first})["first"]

    quiet = [[3.0, 0.5], [3.0, 0.5]], [[0.0, 0.0], [0.0, 0.0]]
    assert at(*quiet, (0.0, 2.0)) | {"values": None} == {
        "positive": {"mean": 3.0, "lowest": 3.0, "highest": 3.0},
        "negative": {"mean": 0.0, "lowest": 0.0, "highest": 0.0},
        "values": None,
        "largest_random": 0.5,
        "difference": 3.0,
        "passes": True,
    }
    assert not at(*quiet, (0.0, 3.0))["passes"]  # not more than the spread
    loud = [[3.0, -4.0]], [[0.0, 0.0]]
    assert at(*loud, (0.0, 2.0))["largest_random"] == 4.0
    assert not at(*loud, (0.0, 2.0))["passes"]  # a random direction moved more


def on(difference, passes):
    return {"difference": difference, "largest_random": 0.5, "passes": passes}


def test_the_first_set_picks_the_widest_margin_and_the_second_confirms_only_there():
    blocks: dict[int, dict[str, Any]] = {
        1: {"spread": 2.0, "first": on(3.0, True), "second": on(1.0, False)},
        2: {"spread": 2.0, "first": on(5.0, True), "second": on(5.0, True)},
        3: {"spread": 2.0, "first": on(1.0, False), "second": on(9.0, True)},
        4: {"spread": 9.0, "first": on(10.0, True), "second": on(1.0, False)},
    }
    # block 2 passes by 5 / 2; block 4's wider difference is a narrower margin, 10 / 9
    assert tracking.verdict(blocks) == {"block": 2, "picked": True, "passed": True}
    blocks[2]["second"] = on(1.0, False)  # a fail at the confirm, not tried elsewhere
    assert tracking.verdict(blocks) == {"block": 2, "picked": True, "passed": False}
    for at in blocks.values():  # a fail at the pick: the closest block, by its margin
        at["first"] = {**at["first"], "passes": False}
    assert tracking.verdict(blocks) == {"block": 2, "picked": False, "passed": False}


def test_each_block_s_random_directions_come_from_numpy_seeded_by_the_seed_and_block():
    """The record says how its random directions were drawn, numpy's default_rng([7,
    block]), so a notebook can draw them again: each block's are its own."""
    from pathlib import Path

    width = 16
    made_up = {b: np.full(width, float(b), np.float32) for b in (2, 5)}
    along = tracking.directions(steering.Vector(Path("made-up.gguf"), "", made_up, None))
    for b in (2, 5):
        drawn = np.random.default_rng([7, b]).standard_normal((20, width))
        assert along[b][1:] == pytest.approx(drawn / np.linalg.norm(drawn, axis=1, keepdims=True))
    assert not np.allclose(along[2][1:], along[5][1:]), "two blocks drew the same directions"


def test_a_random_direction_reads_a_difference_close_to_0():
    """The guide's arithmetic: along a random direction at length 1, two setups' difference
    typically reads about its length over the square root of the width, 1/64 of it at a width of
    4,096, so beating 20 of them is a low bar. Along the vector, the same difference reads its
    whole length."""
    from pathlib import Path

    width = 4096
    gap = np.random.default_rng(0).standard_normal(width)
    vector = steering.Vector(Path("made-up.gguf"), "", {3: gap.astype(np.float32)}, None)
    along = tracking.directions(vector)[3]
    positive, negative = np.tile(gap, (8, 1)) @ along.T, np.zeros((8, 1 + tracking.N_RANDOM))
    read = tracking.on_set(positive, negative)
    length = float(np.linalg.norm(gap))
    assert read["positive"]["mean"] == pytest.approx(length)
    typical = length / np.sqrt(width)
    randoms = positive[0, 1:]
    assert 0.7 * typical < np.sqrt(np.mean(randoms**2)) < 1.4 * typical
    assert read["largest_random"] < 4 * typical  # under 1/16 of the length


def test_a_spread_of_zero_is_a_margin_and_not_an_error():
    blocks = {
        1: {"spread": 0.0, "first": on(1.0, True), "second": on(1.0, True)},
        2: {"spread": 2.0, "first": on(9.0, True), "second": on(9.0, True)},
    }
    assert tracking.verdict(blocks) == {"block": 1, "picked": True, "passed": True}
    blocks[1]["first"] = on(0.0, False)
    blocks[2]["first"] = on(-1.0, False)
    assert tracking.verdict(blocks)["block"] == 2


def sides(then, now):
    return {
        "gap": then,
        "positive": {"mean": now, "lowest": now, "highest": now},
        "negative": {"mean": 0.0, "lowest": 0.0, "highest": 0.0},
    }


def test_pairs_that_read_differently_now_stop_the_try():
    with pytest.raises(ConfigError) as e:
        tracking.check_sides({11: sides(4.0, 4.0), 12: sides(9.39, 9.61)})
    assert str(e.value) == (
        "These pairs read differently than when the vector was made (block 12: 9.39 then, "
        "9.61 now), so the model, its dtype, its device or a library has changed. "
        "Nothing is tracked."
    )
    with pytest.raises(ConfigError) as e:  # as many decimals as tell them apart
        tracking.check_sides({3: sides(1.0, 1.0021)})
    assert "(block 3: 1.000 then, 1.002 now)" in str(e.value)
    with pytest.raises(ConfigError) as e:
        tracking.check_sides({3: sides(1.0, float("nan"))})
    assert "(block 3: 1.00 then, nan now)" in str(e.value)
    tracking.check_sides({3: sides(1.0, 1.0009)})  # within a thousandth: the same


# --- the try, end to end on the tiny Llama ------------------------------------------------


def started(project, chat_tokenizer):
    session = session_on(project, chat_tokenizer)
    prepared = prepare(session, "hf-chat")
    session.start_model(prepared, session.ctx_size_for(prepared.profile))
    return session, prepared, session.backend.model


RECORD_FIELDS = {"clarity", "rule", "vector", "pairs", "model", "dtype", "device", "system"}
RECORD_FIELDS |= {"messages", "prompt_ids", "blocks", "verdict"}


def test_a_try_records_what_made_it_and_two_runs_give_the_same_bytes(project, chat_tokenizer):
    import torch

    make_record = made(project, chat_tokenizer)
    sha = make_record["vector"]["sha256"]
    vector = steering.load(project / GGUF, sha)
    session, prepared, model = started(project, chat_tokenizer)
    state = torch.get_rng_state()
    try:
        record = tracking.try_vector(model, prepared, 256, GGUF, vector, make_record)
        again = tracking.try_vector(model, prepared, 256, GGUF, vector, make_record)
    finally:
        session.close()
    assert set(record) == RECORD_FIELDS  # no time: a run on this machine gives these bytes
    assert torch.equal(torch.get_rng_state(), state)  # a later reply samples as it would
    path = tracking.write_try(project, GGUF, record)
    assert path == "local/vectors/brief-hf-chat.held-out.json"
    first = (project / path).read_bytes()
    tracking.write_try(project, GGUF, again)
    assert (project / path).read_bytes() == first
    if os.name != "nt":
        assert (project / path).stat().st_mode & 0o777 == 0o600
    assert record["vector"] == {"file": GGUF, "sha256": sha}
    assert record["pairs"] == {"sha256": make_record["pairs"]["sha256"]}
    assert record["model"] == {k: getattr(prepared.model, k) for k in tracking.MADE_ON}
    assert (record["dtype"], record["device"]) == ("bfloat16", "cpu")
    assert record["rule"] == {
        "version": 1,
        "text": tracking.RULE,
        "random_directions": 20,
        "seed": 7,
        "generator": "numpy default_rng([seed, block])",
    }
    assert record["system"] == {"positive": "Reply plainly.", "negative": "Reply ornately."}
    assert record["messages"] == {
        "first": list(tracking.MESSAGES[0]),
        "second": list(tracking.MESSAGES[1]),
    }
    assert record["prompt_ids"] == tracking.new_prompts(
        prepared, ("Reply plainly.", "Reply ornately."), 256
    )
    assert set(record["blocks"]) == {"1", "2", "3"}
    gaps = {row["block"]: row["gap"] for row in make_record["readout"]["blocks"]}
    for b, at in record["blocks"].items():
        assert at == tracking.filled(at)
        assert at["gap"] == gaps[int(b)]
        assert abs(at["difference"] - at["gap"]) <= 1e-3 * at["gap"]  # the pairs read as made
        assert [
            len(at[w]["values"][s]) for w in ("first", "second") for s in ("positive", "negative")
        ] == [8] * 4
    blocks = {int(b): at for b, at in record["blocks"].items()}
    assert record["verdict"] == tracking.verdict(blocks)
    found = record["verdict"]
    held = tracking.held_out(project, GGUF, sha, [found["block"]], prepared.model)
    assert (held.get("passed"), held.get("block"), held.get("record")) == (
        found["passed"],
        found["block"],
        path,
    )


def test_a_try_whose_pairs_read_differently_now_stops(project, chat_tokenizer):
    make_record = made(project, chat_tokenizer)
    make_record["readout"]["blocks"][1]["gap"] *= 1.01  # as if made on another model
    vector = steering.load(project / GGUF, make_record["vector"]["sha256"])
    session, prepared, model = started(project, chat_tokenizer)
    try:
        with pytest.raises(ConfigError) as e:
            tracking.try_vector(model, prepared, 256, GGUF, vector, make_record)
    finally:
        session.close()
    said = str(e.value)
    assert said.startswith("These pairs read differently than when the vector was made (block 2: ")
    assert said.endswith(
        "so the model, its dtype, its device or a library has changed. Nothing is tracked."
    )


def test_a_try_stopped_says_nothing_is_tracked(project, chat_tokenizer):
    make_record = made(project, chat_tokenizer)
    vector = steering.load(project / GGUF, make_record["vector"]["sha256"])
    session, prepared, model = started(project, chat_tokenizer)
    cancel = threading.Event()
    cancel.set()
    try:
        with pytest.raises(ConfigError) as e:
            tracking.try_vector(model, prepared, 256, GGUF, vector, make_record, cancel=cancel)
    finally:
        session.close()
    assert str(e.value) == "Stopped: nothing is tracked."


def test_pairs_that_differ_only_in_the_message_have_no_setup_to_try():
    head = 'description = "Two moods."\nauthor = "me"\n'
    sunny = '[[pair]]\nmessage = { positive = "A sunny day!", negative = "A grey day." }\n'
    text = head + sunny + sunny.replace("day", "morning")
    assert tracking.first_system_pair(text, "moods.toml") is None
    calm = '[[pair]]\nsystem = "Calm."\nmessage = { positive = "Yes!", negative = "No." }\n'
    loud = '[[pair]]\nsystem = { positive = "Calm.", negative = "Loud." }\nmessage = "Hi."\n'
    assert tracking.first_system_pair(head + calm + loud, "moods.toml") == ("Calm.", "Loud.")
    made_record = {"pairs": {"text": text, "file": "moods.toml"}}
    with pytest.raises(ConfigError) as e:
        tracking.try_vector(None, None, 256, GGUF, None, made_record)  # ty: ignore[invalid-argument-type]
    assert str(e.value) == (
        "These pairs differ in the message, not the system message, so there's no setup to "
        "send new messages under."
    )


# --- the reader: a record beside the vector, checked when a profile loads ----------------


def side(mean, lowest, highest):
    return {"mean": mean, "lowest": lowest, "highest": highest}


def new(d):
    """A set that read d higher on the positive side; the pairs' spread is 4."""
    return {
        "positive": side(d, d - 1.0, d + 1.0),
        "negative": side(0.0, -1.0, 1.0),
        "values": {"positive": [d - 1.0, d + 1.0], "negative": [-1.0, 1.0]},
        "largest_random": 0.5,
        "difference": d,
        "passes": d > 4.0,
    }


def block(first, second):
    return {
        "positive": side(5.0, 3.0, 7.0),
        "negative": side(-2.0, -4.0, 0.0),
        "gap": 7.0,
        "difference": 7.0,
        "spread": 4.0,
        "first": new(first),
        "second": new(second),
    }


# calm.gguf holds blocks 1 and 2; block 2 passes by the wider margin, 6 over a spread of 4
PASSED = {"1": block(5.0, 3.0), "2": block(6.0, 6.0)}
CONFIRM_FAILED = {"1": block(5.0, 3.0), "2": block(6.0, 3.0)}
NONE_PICKED = {"1": block(1.0, 9.0), "2": block(3.0, 9.0)}


def test_the_try_s_line_names_the_system_pair_it_read_under():
    """When the pairs' first system pair has the same message on both sides, the try reads
    under a later one, and its line names that one, not the first."""
    head = 'description = "Two moods."\nauthor = "me"\n'
    calm = '[[pair]]\nsystem = "Calm."\nmessage = { positive = "Yes!", negative = "No." }\n'
    loud = '[[pair]]\nsystem = { positive = "Calm.", negative = "Loud." }\nmessage = "Hi."\n'
    assert tracking.first_system_pair(head + calm + loud, "moods.toml") == ("Calm.", "Loud.")
    line = tracking.outcome(
        {"blocks": PASSED, "verdict": {"block": 2, "picked": True, "passed": True}}
    )
    assert line.startswith(
        "Under the first system pair whose sides differ, 8 new messages read 6.00 higher on "
        "average under the positive one at block 2."
    ), line


def write_tried(session, blocks, verdict, /, **changes):
    """A try's made-up record beside calm.gguf, for the tracked profile's model."""
    root = session.root
    model = session.prepare(tracked(root, [])).model
    record: dict[str, Any] = {
        "clarity": {"version": "0.5.3"},
        "rule": {"version": 1, "text": tracking.RULE, "random_directions": 20, "seed": 7},
        "vector": {"file": CALM, "sha256": digest(root)},
        "pairs": {"sha256": "0" * 64},
        "model": {k: getattr(model, k) for k in tracking.MADE_ON},
        "dtype": "bfloat16",
        "device": "cpu",
        "system": dict(zip(("positive", "negative"), SYSTEM, strict=True)),
        "blocks": blocks,
        "verdict": verdict,
    }
    for keys, value in changes.items():
        *outer, last = keys.split("__")
        at: Any = record
        for key in outer:
            at = at[key]
        at[last] = value
    (root / TRIED).write_text(json.dumps(record), encoding="utf-8")


def label_of(session, layers=(2,)):
    """The label a chat on a profile tracking calm.gguf gives it, in /settings and on a
    call; the chat loads and replies whatever the record holds."""
    from clarity_chat.cli import format_settings
    from clarity_chat.commands import settings_view

    table = f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [{", ".join(map(str, layers))}]'
    session.new_conversation(tracked(session.root, [table]))
    shown = settings_view(session)["track"][0]["held_out"]
    record = session.say("A made-up message.").record
    assert record["request"]["track"][0]["held_out"] == shown
    line = next(
        x for x in format_settings(settings_view(session)).splitlines() if x.startswith("track:")
    )
    return shown, line.split(", ", 1)[1]


def test_a_vector_that_passed_is_labelled_with_the_confirm_s_numbers(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    held, line = label_of(session)
    assert held == {
        "record": TRIED,
        "passed": True,
        "block": 2,
        "rule": 1,
        "blocks": {
            "2": {
                "positive": side(5.0, 3.0, 7.0),
                "negative": side(-2.0, -4.0, 0.0),
                "spread": 4.0,
                "difference": 6.0,
                "largest_random": 0.5,
            }
        },
    }
    assert line == "block 2, passed on new messages"


def test_a_vector_that_didn_t_pass_is_labelled_with_the_deciding_set_s_numbers(session):
    write_tried(session, CONFIRM_FAILED, {"block": 2, "picked": True, "passed": False})
    held, line = label_of(session)
    assert held.get("passed") is False and held.get("block") == 2, held
    assert held["blocks"]["2"]["difference"] == 3.0
    assert line == "block 2, didn't pass on new messages"
    # no block picked: the first set's numbers, at each tracked block
    write_tried(session, NONE_PICKED, {"block": 2, "picked": False, "passed": False})
    held, line = label_of(session, (1, 2))
    assert {b: at["difference"] for b, at in held["blocks"].items()} == {"1": 1.0, "2": 3.0}
    assert line == "blocks 1, 2, didn't pass on new messages"


@pytest.mark.parametrize(
    "edit",
    [
        {"verdict__passed": False},  # a stored verdict its numbers don't give
        {"verdict__block": 1},
        {"blocks__2__first__passes": False},
        {"blocks__2__second__difference": 9.0},
        {"blocks__2__spread": 1.0},
        {"blocks__2__positive__highest": 99.0},  # the spread widens, and nothing passes
        {"blocks__2__first": "wide"},
        {"blocks": {}},
    ],
)
def test_a_record_whose_numbers_don_t_give_its_verdict_doesn_t_add_up(session, edit):
    write_tried(
        session,
        json.loads(json.dumps(PASSED)),
        {"block": 2, "picked": True, "passed": True},
        **edit,
    )
    assert label_of(session) == (
        {"unavailable": UNSOUND},
        f"block 2, not tried on new messages: {UNSOUND}",
    )


def label_or_stop(session):
    """label_of, or what stopped the chat: a bad record must never stop one."""
    try:
        return label_of(session)
    except Exception as e:
        return f"the chat stopped: {e!r}"


DOESN_T_ADD_UP = ({"unavailable": UNSOUND}, f"block 2, not tried on new messages: {UNSOUND}")


@pytest.mark.parametrize(
    ("where", "number"),
    [
        ("positive__mean", "1" + "0" * 400),  # an int past a float's range
        ("positive__highest", "-1e400"),  # a float that parses to -inf
        ("positive__highest", "-Infinity"),
        ("negative__highest", "NaN"),
        # outside the label, which gives the confirm's numbers, and passes as it was
        ("first__largest_random", "-Infinity"),
        ("first__largest_random", "-1e400"),
    ],
)
def test_a_record_with_a_number_that_isn_t_finite_doesn_t_add_up(session, where, number):
    """Each of these left the spread and the verdict as they were, or stopped the chat."""
    write_tried(
        session,
        json.loads(json.dumps(PASSED)),
        {"block": 2, "picked": True, "passed": True},
        **{f"blocks__2__{where}": "NUMBER"},
    )
    record = (session.root / TRIED).read_text("utf-8")
    (session.root / TRIED).write_text(record.replace('"NUMBER"', number), "utf-8")
    assert label_or_stop(session) == DOESN_T_ADD_UP


@pytest.mark.parametrize(
    "edit",
    [
        {"verdict__passed": 1},  # 1 == True, so the verdict matches
        {"verdict__block": 2.0},
        {"blocks__2__positive__note": "A made-up note."},
        {"blocks__2__second__largest_random": False},  # a bool, which compares as 0
        {"blocks__2__second__largest_random": -(10**20)},  # an int past a float's exact ones
    ],
    ids=["passed 1", "block 2.0", "a side's extra key", "a bool", "a huge int"],
)
def test_a_record_that_gives_a_label_clarity_doesn_t_write_doesn_t_add_up(session, edit):
    """Each reads as passed, and its label would be one the log's readers refuse."""
    write_tried(
        session,
        json.loads(json.dumps(PASSED)),
        {"block": 2, "picked": True, "passed": True},
        **edit,
    )
    assert label_or_stop(session) == DOESN_T_ADD_UP


@pytest.mark.parametrize("key", ["0_2", " 2", "02", "+2", "\u0662"])
def test_a_record_whose_block_isn_t_written_as_a_number_doesn_t_add_up(session, key):
    blocks = json.loads(json.dumps(PASSED))
    blocks[key] = blocks.pop("2")
    write_tried(session, blocks, {"block": 2, "picked": True, "passed": True})
    assert label_or_stop(session) == DOESN_T_ADD_UP


@pytest.mark.parametrize(
    "edit",
    [{"vector__sha256": "f" * 64}, {"model__revision": "another"}, {"rule__version": 2}],
)
def test_a_record_of_another_vector_model_or_rule_is_no_try(session, edit):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True}, **edit)
    assert label_of(session)[0] == {"unavailable": NO_TRY}


def test_no_record_beside_the_vector_is_no_try(session):
    assert label_of(session) == (
        {"unavailable": NO_TRY},
        f"block 2, not tried on new messages: {NO_TRY}",
    )


def test_a_record_for_another_block_names_it(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    reason = "its record is for block 2"
    assert label_of(session, (1,))[0] == {"unavailable": reason}


def test_a_table_of_more_blocks_than_the_record_s_says_so(session):
    """A passed vector is placed only at the block its try passed it on, so a table that
    tracks that block and another says the record is for that block alone."""
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    reason = "its record is for block 2 alone, and this table tracks more blocks"
    assert label_of(session, (1, 2)) == (
        {"unavailable": reason},
        f"blocks 1, 2, not tried on new messages: {reason}",
    )


def test_a_record_linked_from_outside_is_labelled_and_the_chat_goes_on(session, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "tried.json"
    outside.write_text("{}", encoding="utf-8")
    try:
        os.symlink(outside, session.root / TRIED)
    except OSError:  # Windows without the right to make links: the case below still runs
        pytest.skip("this system can't make a symbolic link")
    assert label_of(session)[0] == {"unavailable": f"{TRIED} is outside the project folder"}


def test_a_record_that_can_t_be_read_safely_is_labelled_and_the_chat_goes_on(session, monkeypatch):
    root = session.root
    (root / TRIED).parent.mkdir(parents=True, exist_ok=True)
    (root / TRIED).mkdir()
    assert label_of(session)[0] == {"unavailable": f"{TRIED} isn't a regular file"}
    (root / TRIED).rmdir()
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    monkeypatch.setattr(steering, "RECORD_BYTES", 10)
    assert label_of(session)[0] == {"unavailable": f"{TRIED} is over 64 MB"}
    monkeypatch.undo()
    (root / TRIED).write_text("{ not json", encoding="utf-8")
    assert label_of(session)[0] == {"unavailable": UNSOUND}


def test_vectors_made_from_pairs_leave_out_a_try_s_record(project, chat_tokenizer):
    from clarity_chat.profiles import load_models

    made(project, chat_tokenizer)
    tried = project / "local" / "vectors" / "brief-hf-chat.held-out.json"
    tried.write_text(json.dumps({"pairs": {"file": "brief.toml"}}), encoding="utf-8")
    assert list(tracking.made_for(project, "brief", load_models(project)["tiny"])) == [GGUF]
