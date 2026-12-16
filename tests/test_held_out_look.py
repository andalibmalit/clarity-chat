"""Does a vector made from made-up pairs tell its two setups apart on messages it wasn't made
from? (Opt-in: `uv run pytest -m measure -v -s -k held_out`.)

For each made-up pairs file below, the measure test makes a vector on OLMo 3 7B Instruct with
Transformers, as `clarity vector make` does. Then, at every block and at each prompt's last
token, it reads:

- the sides: every prompt the vector was made from, read again;
- sixteen new everyday messages, each rendered as a chat's first turn under the first
  system pair whose sides differ, positive and then negative, with no opening;
- twenty random directions seeded by the block, on the same activations as the new messages.

A reading is the block's output dotted with the direction at length 1. Nothing is generated:
each reading is the one before a reply.

The rule, at one block, for one set of eight messages: the positive setup's mean reading minus
the negative's must be more than the pairs' within-side spread (the wider side's highest reading
minus its lowest) and more than the largest such difference along a random direction. The first
set picks the passing block with the largest difference over spread, and the second set must
pass there too. The test applies it in both orders.

It writes every block's numbers and the verdicts to a JSON file per pairs file, in the system's
temporary folder, and prints the path. A vector that doesn't pass is a result, not a failure:
the test asserts only that the re-read sides agree with the make record's gap.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clarity_chat import maker, steering
from clarity_chat.models import lock_entry, source_weights
from clarity_chat.profiles import ConfigError, load_models
from clarity_chat.session import Session

REPO = Path(__file__).resolve().parents[1]
MODEL = "olmo-3-7b-instruct"
PROFILE = REPO / "profiles" / "olmo-3-7b-chat-transformers.toml"
PAIRS = REPO / "tests" / "fixtures" / "pairs"
OUT = Path(tempfile.gettempdir()) / "clarity-held-out"
# Everyday messages about nothing a pairs file asks for, in two sets of eight.
MESSAGES = (
    (
        "What's a good way to keep cut herbs fresh for a week?",
        "How do the gears on a bicycle make hills easier to ride up?",
        "I have a free rainy afternoon at home. What could I do with it?",
        "How long should I boil an egg if I want the yolk a little soft?",
        "Why do long bridges have gaps in the road surface?",
        "What should I pack for a two-day walk in the hills in autumn?",
        "What's a simple way to start learning to draw?",
        "Why does bread go stale faster in the fridge?",
    ),
    (
        "What's the easiest way to get a stain out of a cotton shirt?",
        "Why do cats knead blankets with their paws?",
        "How do I keep a basil plant alive on a windowsill?",
        "What makes some clouds dark grey and others white?",
        "How should I store an opened bag of coffee beans?",
        "Why do my ears pop on a plane?",
        "What's a good first board game for a group of four adults?",
        "How do noise-cancelling headphones work?",
    ),
)
N_RANDOM, RANDOM_SEED = 20, 7
RULE = (
    "At a block, a set of new messages passes when the positive setup's mean reading minus the "
    "negative's is more than the pairs' within-side spread and more than the largest such "
    "difference along a random direction. One set picks the passing block with the largest "
    "difference over spread; the other must pass there."
)
GAP_TOLERANCE = 1e-3  # relative: the re-read sides' difference against the make record's gap


def pairs_files() -> dict[str, str]:
    """Each made-up pairs file's text by its stem: two in the drafting prompt's shape, and the
    eight pairs the steering tiers make their vectors from."""
    from tests.test_maker_render import PAIRS as EIGHT

    files = {p.stem: p.read_text(encoding="utf-8") for p in sorted(PAIRS.glob("*.toml"))}
    return {**files, "eight": EIGHT}


def first_system_pair(pairs: maker.Pairs) -> tuple[str, str]:
    for pair in pairs.pairs:
        positive, negative = pair.system
        if positive is not None and negative is not None and positive != negative:
            return positive, negative
    raise AssertionError(f"{pairs.path} has no system pair whose sides differ")


@pytest.mark.parametrize("name", sorted(p.stem for p in PAIRS.glob("*.toml")))
def test_each_made_up_pairs_file_is_in_the_drafting_prompt_s_shape(name):
    """6 system pairs, 10 messages and 4 openings, the first empty, as maker.PROMPT asks; no
    new message is among its prompts."""
    path = PAIRS / f"{name}.toml"
    pairs = maker.read_pairs(path)
    assert pairs.counts == {"systems": 6, "messages": 10, "openings": 4}
    assert len(pairs.pairs) == 240
    assert pairs.pairs[0].opening == ("", "")
    texts = [m.casefold() for p in pairs.pairs for m in p.message]
    for message in (m for s in MESSAGES for m in s):
        assert not any(message.casefold() in t or t in message.casefold() for t in texts)
    first_system_pair(pairs)


def test_the_new_messages_are_two_sets_of_eight_different_messages():
    every = [m for s in MESSAGES for m in s]
    assert [len(s) for s in MESSAGES] == [8, 8]
    assert len(set(every)) == 16


def directions_at(vector: steering.Vector) -> dict[int, np.ndarray]:
    """Per block, the vector at length 1 and then N_RANDOM random directions of length 1, from
    a numpy generator seeded by the block (never torch's)."""
    stacked = {}
    for b, direction in vector.directions.items():
        unit = direction.astype(np.float64) / np.linalg.norm(direction)
        r = np.random.default_rng([RANDOM_SEED, b]).standard_normal((N_RANDOM, vector.width))
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        stacked[b] = np.vstack([unit, r])
    return stacked


def read(
    model: Any, prompts: list[list[int]], along: dict[int, np.ndarray]
) -> dict[int, np.ndarray]:
    """Each prompt alone, at its last token, with the make's own hook: per block, an array of
    (prompt, direction) readings."""
    import torch

    out: dict[int, list] = {b: [] for b in along}
    with maker.reading(model) as rows, torch.no_grad():
        for ids in prompts:
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            for b, a in along.items():
                out[b].append(a @ rows[b].astype(np.float64))
    return {b: np.array(v) for b, v in out.items()}


def summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "lowest": float(values.min()),
        "highest": float(values.max()),
    }


def new_messages(positive: np.ndarray, negative: np.ndarray, spread: float) -> dict[str, Any]:
    """One set at one block: column 0 is the vector, the rest random directions."""
    difference = float(positive[:, 0].mean() - negative[:, 0].mean())
    largest_random = float(np.abs(positive[:, 1:].mean(0) - negative[:, 1:].mean(0)).max())
    return {
        "positive": summary(positive[:, 0]),
        "negative": summary(negative[:, 0]),
        "values": {"positive": positive[:, 0].tolist(), "negative": negative[:, 0].tolist()},
        "difference": difference,
        "largest_random": largest_random,
        "over_spread": difference / spread,
        "passes": difference > spread and difference > largest_random,
    }


def verdict(blocks: dict[int, dict[str, Any]], pick: str, confirm: str) -> dict[str, Any]:
    """`pick` names the set that picks the block, `confirm` the set that must pass there."""
    passing = [b for b, at in blocks.items() if at[pick]["passes"]]
    if not passing:
        closest = max(blocks, key=lambda b: blocks[b][pick]["over_spread"])
        return {"picked": None, "closest": closest, "passed": False}
    picked = max(passing, key=lambda b: blocks[b][pick]["over_spread"])
    return {"picked": picked, "passed": blocks[picked][confirm]["passes"]}


def test_the_rule_needs_both_bars_and_confirms_only_at_the_picked_block():
    def at(difference: float, spread: float = 2.0) -> dict[str, Any]:
        return {"difference": difference, "over_spread": difference / spread}

    one = np.array([[3.0, 0.5], [3.0, 0.5]]), np.array([[0.0, 0.0], [0.0, 0.0]])
    assert new_messages(*one, spread=2.0)["passes"]
    assert not new_messages(*one, spread=3.0)["passes"]  # not more than the spread
    loud = np.array([[3.0, 4.0]]), np.array([[0.0, 0.0]])
    assert not new_messages(*loud, spread=2.0)["passes"]  # a random direction moved more
    blocks = {
        1: {"first": at(3) | {"passes": True}, "second": at(1) | {"passes": False}},
        2: {"first": at(5) | {"passes": True}, "second": at(5) | {"passes": True}},
        3: {"first": at(1) | {"passes": False}, "second": at(9) | {"passes": True}},
    }
    assert verdict(blocks, "first", "second") == {"picked": 2, "passed": True}
    assert verdict(blocks, "second", "first") == {"picked": 3, "passed": False}
    for at_b in blocks.values():
        at_b["first"]["passes"] = False
    assert verdict(blocks, "first", "second") == {"picked": None, "closest": 2, "passed": False}


@pytest.fixture(scope="module")
def olmo(tmp_path_factory):
    """A session in a scratch project folder, so the vectors stay out of your local/."""
    pytest.importorskip("torch")
    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError as e:
        pytest.skip(str(e))
    from tests.test_hf import project

    root = project(tmp_path_factory.mktemp("held-out"))
    session = Session(root, logs_dir=root / "logs")
    yield root, session
    session.close()


@pytest.mark.measure
@pytest.mark.parametrize("name", ["cheerful", "eight", "formal"])
def test_a_made_up_vector_on_new_messages(olmo, name):
    from tests.test_measure import power_state

    root, session = olmo
    text = pairs_files()[name]
    path = root / f"{name}.toml"
    path.write_text(text, encoding="utf-8", newline="\n")
    started = time.monotonic()
    made = maker.make_vector(session, path, str(PROFILE))
    seconds = {"make": time.monotonic() - started}
    record = json.loads((root / made.record).read_text(encoding="utf-8"))
    vector = steering.load(root / made.vector, record["vector"]["sha256"])
    model: Any = session.backend.model  # Transformers only

    pairs = maker.parse_pairs(record["pairs"]["text"], path)
    system = first_system_pair(pairs)
    prompts = record["prompts"]
    for message in (m for s in MESSAGES for m in s):
        assert not any(message.casefold() in p["text"].casefold() for p in prompts), message

    started = time.monotonic()
    units = {b: a[:1] for b, a in directions_at(vector).items()}  # the vector alone
    sides = {
        side: read(model, [p["ids"] for p in prompts if p["side"] == side], units)
        for side in maker.SIDES
    }
    seconds["sides"] = time.monotonic() - started

    # The new messages, rendered as the make renders a pair: a chat's first turn with the
    # pair's system message, here with no opening.
    prepared = maker.prepare(session, str(PROFILE))
    ctx_size = session.ctx_size_for(prepared.profile).value
    started = time.monotonic()
    along = directions_at(vector)
    new: list[dict[str, dict[int, np.ndarray]]] = []
    rendered_ids: list[dict[str, list[list[int]]]] = []
    for messages in MESSAGES:
        held = maker.parse_pairs(
            "\n".join(
                [
                    'description = "new messages"',
                    'author = "the test"',
                    f"messages = [{', '.join(map(maker.toml_string, messages))}]",
                    "[[systems]]",
                    f"positive = {maker.toml_string(system[0])}",
                    f"negative = {maker.toml_string(system[1])}",
                ]
            ),
            Path("new-messages.toml"),
        )
        rendered = maker.render_pairs(prepared, held, ctx_size)
        for k, r in enumerate(rendered):
            assert messages[k // 2] in r.text and system[k % 2] in r.text, k
        by_side = {s: [r.ids for r in rendered if r.side == s] for s in maker.SIDES}
        rendered_ids.append(by_side)
        new.append({s: read(model, ids, along) for s, ids in by_side.items()})
    seconds["new messages"] = time.monotonic() - started

    gaps = {row["block"]: row["gap"] for row in record["readout"]["blocks"]}
    blocks: dict[int, dict[str, Any]] = {}
    for b in sorted(vector.directions):
        pos, neg = sides["positive"][b][:, 0], sides["negative"][b][:, 0]
        at: dict[str, Any] = {"positive": summary(pos), "negative": summary(neg)}
        at["difference"] = float(pos.mean() - neg.mean())
        at["gap"] = gaps[b]
        at["spread"] = max(s["highest"] - s["lowest"] for s in (at["positive"], at["negative"]))
        for which, read_set in zip(("first", "second"), new, strict=True):
            at[which] = new_messages(read_set["positive"][b], read_set["negative"][b], at["spread"])
        blocks[b] = at
    gap_differences = {b: abs(at["difference"] - at["gap"]) / at["gap"] for b, at in blocks.items()}

    report = {
        "question": "Does a vector made from made-up pairs pass the rule on new messages?",
        "rule": RULE,
        "power": power_state(),
        "pairs": {k: record["pairs"][k] for k in ("sha256", "counts", "description")}
        | {"name": name, "text": text},
        "profile": str(PROFILE.relative_to(REPO)),
        "backend": record["backend"],
        "libraries": record["libraries"],
        "vector": {"sha256": vector.sha256, "blocks": sorted(vector.directions)},
        "system": {"positive": system[0], "negative": system[1]},
        "messages": {"first": list(MESSAGES[0]), "second": list(MESSAGES[1])},
        "prompt_ids": {"first": rendered_ids[0], "second": rendered_ids[1]},
        "random": {"directions": N_RANDOM, "seed": RANDOM_SEED, "generator": "numpy"},
        "seconds": seconds,
        "largest_gap_difference": max(gap_differences.values()),
        "passing_blocks": {
            which: [b for b, at in blocks.items() if at[which]["passes"]]
            for which in ("first", "second")
        },
        "verdict": {
            "first picks, second confirms": verdict(blocks, "first", "second"),
            "second picks, first confirms": verdict(blocks, "second", "first"),
        },
        "blocks": blocks,
    }
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{name}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    show(report)
    print(f"Wrote {out}")
    assert report["largest_gap_difference"] < GAP_TOLERANCE, gap_differences


def show(report: dict[str, Any]) -> None:
    """Numbers and the verdicts, for the tier's -s."""
    name, seconds = report["pairs"]["name"], report["seconds"]
    print(
        f"\n{name}: {report['power']}; " + ", ".join(f"{k} {v:.0f} s" for k, v in seconds.items())
    )
    print("block   spread    first  random   second  random  (difference over the new messages)")
    for b, at in report["blocks"].items():
        marks = [
            f"{at[w]['difference']:8.2f}{'*' if at[w]['passes'] else ' '}"
            for w in ("first", "second")
        ]
        randoms = [f"{at[w]['largest_random']:7.2f}" for w in ("first", "second")]
        print(f"{b:5} {at['spread']:8.2f} {marks[0]}{randoms[0]} {marks[1]}{randoms[1]}")
    print("* passes the rule at that block")
    for order, v in report["verdict"].items():
        if v["picked"] is None:
            print(f"{order}: no block passes; the closest is {v['closest']}")
        else:
            said = "passed" if v["passed"] else "didn't pass"
            print(f"{order}: picks block {v['picked']}, {said}")
    print(f"largest gap difference {report['largest_gap_difference']:.2e} (relative)")
