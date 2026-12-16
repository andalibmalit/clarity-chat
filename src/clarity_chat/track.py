"""Tracking: reading how far a model's state points along a steering vector, while you chat."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, TypeGuard

from clarity_chat.backends import BackendError
from clarity_chat.files import NotPlain, local_path, write_text_atomic
from clarity_chat.profiles import ConfigError, ModelEntry, written
from clarity_chat.steering import Vector, middle_block, model_blocks, read_record

if TYPE_CHECKING:
    import numpy as np

    from clarity_chat.commands import Commands, Emit
    from clarity_chat.session import Prepared

# The model fields that say a vector was made on a model: its name, and the repos and
# revisions of its weights and tokenizer. Fields a later model entry adds don't count.
MADE_ON = ("name", "repo", "revision", "tokenizer_repo", "tokenizer_revision")


def made_for(
    root: Path, pairs: str, model: ModelEntry, passed: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """The vectors made from pairs file `pairs` on `model`, by the records `clarity vector
    make` wrote beside them in local/vectors/: each vector's path relative to the project
    folder, and its record as read, in order of name, so brief-a comes before brief-a-2. A
    record that can't be read, or isn't a make's, is passed over, and so is one whose vector
    is gone; `passed` gets why, for each that may be this vector: a make names it after its
    pairs."""
    folder = root / "local" / "vectors"
    if not folder.is_dir():
        return {}
    want = {k: getattr(model, k) for k in MADE_ON}
    found, passed = {}, passed if passed is not None else []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stem):
        if path.name.endswith(TRIED):  # a try's record, not a make's
            continue
        record = path.relative_to(root).as_posix()
        data = read_record(root, record)
        if isinstance(data, dict):
            if path.stem.startswith(f"{pairs}-"):
                passed.append(data["unknown"])
            continue
        try:
            made = json.loads(data)
            # a Windows path splits on both kinds of slash; the stem is the pairs' name
            name = PureWindowsPath(made["pairs"]["file"]).stem
            on = made["backend"]["model"]
            same = name == pairs and all(on.get(k) == v for k, v in want.items())
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            if path.stem.startswith(f"{pairs}-"):
                passed.append(f"{record} isn't a make record Clarity can read")
            continue
        vector = Path(record).with_suffix(".gguf").as_posix()
        if same and not (root / vector).is_file():
            passed.append(
                f"{record} says it was made from these pairs on this model, but {vector} "
                "isn't there"
            )
        elif same:
            found[vector] = made
    return found


@dataclass(frozen=True)
class Tracked:
    """A `[[track]]` table, loaded: the vector to read along, at these blocks."""

    file: str
    vector: Vector
    layers: list[int]

    def to_json(self) -> dict[str, Any]:
        """The table as the request logs it; the session adds its label."""
        return {"file": self.file, "sha256": self.vector.sha256, "layers": list(self.layers)}


def unlabelled(entries: object) -> object:
    """A logged request's tables as the backend logs them, without the label the session
    adds to each. Anything else in the field is left as it is, to be refused."""
    if not isinstance(entries, list):
        return entries
    return [
        {k: v for k, v in e.items() if k != "held_out"} if isinstance(e, dict) else e
        for e in entries
    ]


def labelled(entries: list[dict[str, Any]], labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tables as the session logs them: each with its label, `held_out`."""
    return [{**e, "held_out": held} for e, held in zip(entries, labels, strict=True)]


def written_readings(readings: object, tables: list[list[int]]) -> bool:
    """Whether a logged call's `track` is one Clarity writes for its tables, given by their
    blocks: in their order, each a list of values for each block the table reads."""
    return (
        isinstance(readings, list)
        and len(readings) == len(tables)
        and all(
            isinstance(r, dict)
            and set(r) == {"values"}
            and isinstance(r["values"], dict)
            and set(r["values"]) == {str(b) for b in layers}
            and all(isinstance(v, list) and all(map(value, v)) for v in r["values"].values())
            for r, layers in zip(readings, tables, strict=True)
        )
    )


def compared(logged: list[dict[str, Any]], now: list[dict[str, Any]]) -> dict[str, Any]:
    """A replay's readings against the call's, value by value: the same, the largest
    difference, the first block where they don't have as many values, or the first place
    where they differ and one isn't a finite number, which has no difference to give."""
    if logged == now:
        return {"track_identical": True}
    for old, new in zip(logged, now, strict=True):
        for block, values in old["values"].items():
            if len(values) != len(again := new["values"].get(block, [])):
                counts = {"block": int(block), "logged": len(values), "now": len(again)}
                return {"track_identical": False, "track_counts": counts}
    largest = 0.0
    for old, new in zip(logged, now, strict=True):
        for block, values in old["values"].items():
            for a, b in zip(values, new["values"][block], strict=True):
                if a in NOT_FINITE or b in NOT_FINITE:
                    if a != b:
                        at = {"block": int(block), "logged": a, "now": b}
                        return {"track_identical": False, "track_not_finite": at}
                else:
                    largest = max(largest, abs(a - b))
    return {"track_identical": False, "track_largest_difference": largest}


def track_words(entries: object) -> str:
    """A request's tracking in a sentence: its tables as TOML writes them, or none."""
    return f"[[track]] tables {written(entries)}" if entries else "no [[track]] tables"


@dataclass
class Reading:
    """What one call read, by block: the tables that read it (their places in the call's
    list), how many tokens each forward pass gave it, and each pass's values, one per
    table. The values stay on the model's device until the call ends."""

    tables: dict[int, list[int]]
    tokens: dict[int, list[int]]
    values: dict[int, list[Any]]

    def check(self, prompt: int, generated: int, passes: int, mps: bool) -> dict[str, Any]:
        """checks.track: each block was read in every forward pass, the whole prompt first
        and then one token a pass, once per reply token. On MPS, generate reads its stop a
        step late and runs one more pass, which it then undoes, so one row more is ok."""
        rows = {generated, generated + 1} if mps else {generated}
        ok = all(
            t[:1] == [prompt] and all(n == 1 for n in t[1:]) and len(t) == passes and len(t) in rows
            for t in self.tokens.values()
        )
        return {
            "ok": ok,
            "model_passes": passes,
            "rows": {str(b): len(t) for b, t in self.tokens.items()},
            "first_pass_tokens": {str(b): t[0] if t else 0 for b, t in self.tokens.items()},
        }

    def values_for(self, tracked: list[Tracked], generated: int, ok: bool) -> list[Any]:
        """Each table's values by block, one per reply token, a value that isn't finite by
        its name. MPS's undone row is dropped only when the check passed: a failed check
        keeps every row as it was read."""
        import torch

        by_block = {
            b: [[named(x) for x in row] for row in torch.stack(v).cpu().tolist()] if v else []
            for b, v in self.values.items()
        }
        if ok:
            by_block = {b: rows[:generated] for b, rows in by_block.items()}
        return [
            {
                "values": {
                    str(b): [row[self.tables[b].index(i)] for row in by_block[b]]
                    for b in table.layers
                }
            }
            for i, table in enumerate(tracked)
        ]


def refuse_zeros(file: str, vector: Vector, layers: list[int]) -> None:
    """Refuse a vector whose direction at a tracked block is all zeros: there's nothing to
    read along. A chat checks it when it loads the vector, before any message."""
    import numpy as np

    for b in layers:
        if not np.any(vector.directions[b]):
            raise ConfigError(
                f"{file}: direction.{b} is all zeros, so there's no direction to read along."
            )


@contextmanager
def read(model: Any, tracked: list[Tracked]) -> Generator[Reading]:
    """Read each tracked block's output at the last position along its tables' vectors at
    length 1, in float32, for one call. The hooks go on after steering's, which is added
    first, so a steered call's reading holds the steering. They only read, and come off
    however the call ends."""
    import numpy as np
    import torch

    tables: dict[int, list[int]] = {}
    for i, table in enumerate(tracked):
        for b in table.layers:
            tables.setdefault(b, []).append(i)
    device = next(model.parameters()).device
    units: dict[int, list[Any]] = {}
    for b, which in tables.items():
        units[b] = []
        for i in which:
            direction = tracked[i].vector.directions[b].astype(np.float64)
            refuse_zeros(tracked[i].file, tracked[i].vector, [b])  # checked at load too
            unit = torch.tensor(
                direction / np.linalg.norm(direction), dtype=torch.float32, device=device
            )
            units[b].append(unit)
    reading = Reading(tables, {b: [] for b in tables}, {b: [] for b in tables})

    def reader(b: int) -> Any:
        def on_output(module: Any, args: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise BackendError(
                    f"Block {b} returned {type(output).__name__}, not a tensor; it can't be read."
                )
            reading.tokens[b].append(output.shape[1])
            state = output[0, -1].float()
            # one dot product per table, so a table reads the same beside others as alone
            reading.values[b].append(torch.stack([unit @ state for unit in units[b]]))

        return on_output

    blocks = model_blocks(model)
    handles = []
    try:
        for b in tables:
            handles.append(blocks[b].register_forward_hook(reader(b)))
        yield reading
    finally:
        for handle in handles:
            handle.remove()


# --- the try on new messages ------------------------------------------------------------
# Everyday messages about nothing a pairs file asks for, in two sets of eight: the first set
# picks a block, the second confirms it there.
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
SETS, SIDES = ("first", "second"), ("positive", "negative")
# a side's numbers, and a label's numbers at a block besides its sides
SIDE, AT_BLOCK = ("mean", "lowest", "highest"), ("spread", "difference", "largest_random")
N_RANDOM, RANDOM_SEED, RULE_VERSION = 20, 7, 1
RULE = (
    "At a block, a set of new messages passes when the positive setup's mean reading minus the "
    "negative's is more than the pairs' within-side spread and more than the largest such "
    "difference along a random direction. The first set picks the passing block with the "
    "largest difference over spread; the second must pass there."
)
GAP_TOLERANCE = 1e-3  # relative: the re-read sides' difference against the make record's gap
TRIED = ".held-out.json"
NO_TRY = "no record of a try for this vector on this model"
UNSOUND = "its record doesn't add up"
NO_SETUP = (
    "These pairs differ in the message, not the system message, so there's no setup to send "
    "new messages under."
)
STOPPED = "Stopped: nothing is tracked."


def made_shape(made: dict[str, Any]) -> str | None:
    """What's wrong with the fields of a make record that the try reads, as a file Clarity
    didn't write: the vector's digest, the pairs, a list of prompts on both sides, and the
    readout's gap at each block."""
    vector, pairs, prompts = made.get("vector"), made.get("pairs"), made.get("prompts")
    if not isinstance(vector, dict) or not isinstance(vector.get("sha256"), str):
        return "its vector's sha256 isn't text"
    if not isinstance(pairs, dict) or not all(
        isinstance(pairs.get(k), str) for k in ("file", "sha256", "text")
    ):
        return "its pairs' file, sha256 and text aren't all text"
    if not isinstance(prompts, list) or not all(
        isinstance(p, dict)
        and type(p.get("pair")) is int
        and p.get("side") in SIDES
        and isinstance(p.get("ids"), list)
        and all(type(i) is int for i in p["ids"])
        for p in prompts
    ):
        return "its prompts aren't each a pair number, a side and a list of token IDs"
    if (empty := next((n for n, p in enumerate(prompts, 1) if not p["ids"]), None)) is not None:
        return f"prompt {empty} has no token IDs"
    for s in SIDES:
        if not any(p["side"] == s for p in prompts):
            return f"it has no {s} prompts"
    readout = made.get("readout")
    rows = readout.get("blocks") if isinstance(readout, dict) else None
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and type(row.get("block")) is int and "gap" in row for row in rows
    ):
        return "its readout's blocks aren't each a block number and a gap"
    return None


def made_fits(made: dict[str, Any], blocks: list[int], vocab: int) -> str | None:
    """What keeps a make record's prompts and gaps from being read on this model: a block of
    the vector with no finite gap, or a token ID the tokenizer doesn't have."""
    gaps = {
        row["block"]: row["gap"] for row in made["readout"]["blocks"]
    }  # made_shape checked them
    for b in blocks:
        if not number(gaps.get(b)):
            return f"it has no finite gap for block {b}"
    for n, p in enumerate(made["prompts"], 1):
        if (bad := next((i for i in p["ids"] if not 0 <= i < vocab), None)) is not None:
            return f"prompt {n} has token ID {bad}, which this model's tokenizer doesn't have"
    return None


def past_context(record: str, made: dict[str, Any], target: str, ctx_size: int) -> None:
    """Refuse a make record's prompt longer than TARGET's context. The record is sound: it
    was made at a larger context."""
    for p in made["prompts"]:
        if len(p["ids"]) > ctx_size:
            raise ConfigError(
                f"Pair {p['pair']}'s {p['side']} prompt in {record} is {len(p['ids'])} tokens, "
                f"more than {target}'s context size, {ctx_size}. Raise ctx_size in {target}."
            )


def first_system_pair(pairs_text: str, file: str) -> tuple[str, str] | None:
    """The first system pair whose sides differ, from a make record's pairs text."""
    from clarity_chat import maker

    for pair in maker.parse_pairs(pairs_text, Path(file)).pairs:
        positive, negative = pair.system
        if positive is not None and negative is not None and positive != negative:
            return positive, negative
    return None


def setup(made: dict[str, Any]) -> tuple[str, str]:
    """The two system messages the try sends new messages under, from the vector's make
    record. Refused when the pairs have none, or when a new message is one of the pairs' own,
    so the try would read what made the vector."""
    from clarity_chat import maker

    text, file = made["pairs"]["text"], made["pairs"]["file"]
    system = first_system_pair(text, file)
    if system is None:
        raise ConfigError(NO_SETUP)

    def plain(message: str) -> str:
        return " ".join(message.split()).casefold()

    own = {plain(m) for pair in maker.parse_pairs(text, Path(file)).pairs for m in pair.message}
    for n, message in enumerate((m for messages in MESSAGES for m in messages), 1):
        if plain(message) in own:
            raise ConfigError(f"Message {n} of the try is among these pairs' own.")
    return system


def new_prompts(
    prepared: Prepared, system: tuple[str, str], ctx_size: int
) -> dict[str, dict[str, list[list[int]]]]:
    """Each set's token IDs by side: each message as a chat's first turn on the profile, under
    each side's system message, rendered as the make renders a pair with no opening. A
    prompt past the context is refused in the try's words: the messages are Clarity's."""
    from clarity_chat import maker

    sets, total, before = {}, sum(map(len, MESSAGES)), 0
    target = prepared.profile.name
    for which, messages in zip(SETS, MESSAGES, strict=True):
        pairs = [
            maker.Pair(system, (m, m), ("", ""), ("system pair 1", f"message {i}", "opening 1"))
            for i, m in enumerate(messages, 1)
        ]
        held = maker.Pairs(Path("new messages"), "", "", "", "", "list", {}, pairs)
        rendered = maker.render_pairs(prepared, held, sys.maxsize)  # the context: checked here
        for r in rendered:
            if len(r.ids) > ctx_size:
                raise ConfigError(
                    f"The try's new message {before + r.pair} of {total}, under the {r.side} side "
                    f"of the first system pair whose sides differ, is {len(r.ids)} tokens, "
                    f"more than {target}'s context size, {ctx_size}. Raise ctx_size in {target}."
                )
        sets[which] = {s: [r.ids for r in rendered if r.side == s] for s in SIDES}
        before += len(messages)
    return sets


def directions(vector: Vector) -> dict[int, np.ndarray]:
    """Per block, the vector at length 1, then N_RANDOM random directions of length 1 from a
    numpy generator seeded by the block, so the record's seed draws them again on any device
    and torch version, with the same numpy version."""
    import numpy as np

    along = {}
    for b, direction in sorted(vector.directions.items()):
        unit = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
        r = np.random.default_rng([RANDOM_SEED, b]).standard_normal((N_RANDOM, vector.width))
        along[b] = np.vstack([unit, r / np.linalg.norm(r, axis=1, keepdims=True)])
    return along


def read_prompts(
    model: Any,
    prompts: list[list[int]],
    along: dict[int, np.ndarray],
    step: Callable[[], None] = lambda: None,
    cancel: threading.Event | None = None,
) -> dict[int, np.ndarray]:
    """Each prompt alone, at its last token, with the make's own hook: per block, an array of
    readings by prompt and direction."""
    import numpy as np
    import torch

    from clarity_chat import maker

    out: dict[int, list[Any]] = {b: [] for b in along}
    with maker.reading(model) as rows, torch.no_grad():
        for ids in prompts:
            if cancel is not None and cancel.is_set():
                raise ConfigError(STOPPED)
            model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            for b, a in along.items():
                out[b].append(a @ rows[b].astype(np.float64))
            step()
    return {b: np.array(v) for b, v in out.items()}


def side(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "lowest": float(values.min()),
        "highest": float(values.max()),
    }


def on_set(positive: np.ndarray, negative: np.ndarray) -> dict[str, Any]:
    """One set at one block, from its readings by message and direction (column 0 is the
    vector): each side, and the largest difference along a random direction."""
    import numpy as np

    randoms = np.abs(positive[:, 1:].mean(0) - negative[:, 1:].mean(0))
    return {
        "positive": side(positive[:, 0]),
        "negative": side(negative[:, 0]),
        "values": {"positive": positive[:, 0].tolist(), "negative": negative[:, 0].tolist()},
        "largest_random": float(randoms.max()),
    }


def filled(at: dict[str, Any]) -> dict[str, Any]:
    """A block's numbers with what follows from its sides: the sides' difference, the
    spread, and each set's difference and whether it passes. The try writes these, and the
    reader checks a record's against them."""
    spread = max(at[s]["highest"] - at[s]["lowest"] for s in SIDES)
    out = {**at, "difference": at["positive"]["mean"] - at["negative"]["mean"], "spread": spread}
    for which in SETS:
        d = at[which]["positive"]["mean"] - at[which]["negative"]["mean"]
        passes = d > spread and d > at[which]["largest_random"]
        out[which] = {**at[which], "difference": d, "passes": passes}
    return out


def verdict(blocks: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """The first set picks, among the blocks where it passes, the one with the largest
    difference over spread, and the second set must pass there. With no block picked, the
    block is the closest one."""

    def over(b: int) -> float:
        d, spread = blocks[b]["first"]["difference"], blocks[b]["spread"]
        return d / spread if spread > 0 else float("inf") if d > 0 else float("-inf")

    passing = [b for b in blocks if blocks[b]["first"]["passes"]]
    if not passing:
        return {"block": max(blocks, key=over), "picked": False, "passed": False}
    picked = max(passing, key=over)
    return {"block": picked, "picked": True, "passed": blocks[picked]["second"]["passes"]}


def check_sides(blocks: dict[int, dict[str, Any]]) -> None:
    """Stops the try when the pairs' own prompts read differently than when the vector was
    made: the re-read sides' difference against the make record's gap, at each block."""
    for b, at in blocks.items():
        then, now = at["gap"], at["positive"]["mean"] - at["negative"]["mean"]
        if not abs(now - then) <= GAP_TOLERANCE * abs(then):  # NaN stops too
            n = next((n for n in range(2, 10) if f"{then:.{n}f}" != f"{now:.{n}f}"), 9)
            raise ConfigError(
                f"These pairs read differently than when the vector was made (block {b}: "
                f"{then:.{n}f} then, {now:.{n}f} now), so the model, its dtype, its device or a "
                "library has changed. Nothing is tracked."
            )


def try_vector(
    model: Any,
    prepared: Prepared,
    ctx_size: int,
    file: str,
    vector: Vector,
    made: dict[str, Any],
    on_progress: Callable[[int, int], None] = lambda k, total: None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Try a vector on new messages, on the model unsteered: the record to write beside it.
    `made` is the vector's make record. It holds no time, so two runs give the same bytes."""
    system = setup(made)
    sets = new_prompts(prepared, system, ctx_size)  # its refusals come before any reading
    own = {s: [p["ids"] for p in made["prompts"] if p["side"] == s] for s in SIDES}
    total, done = sum(map(len, own.values())) + 4 * len(MESSAGES[0]), [0]

    def step() -> None:
        done[0] += 1
        if 10 * done[0] // total > 10 * (done[0] - 1) // total:
            on_progress(done[0], total)

    along = directions(vector)
    units = {b: a[:1] for b, a in along.items()}
    sides = {s: read_prompts(model, own[s], units, step, cancel) for s in SIDES}
    gaps = {row["block"]: row["gap"] for row in made["readout"]["blocks"]}
    blocks = {
        b: {
            "positive": side(sides["positive"][b][:, 0]),
            "negative": side(sides["negative"][b][:, 0]),
            "gap": gaps[b],
        }
        for b in along
    }
    check_sides(blocks)
    read = {
        w: {s: read_prompts(model, sets[w][s], along, step, cancel) for s in SIDES} for w in SETS
    }
    for b, at in blocks.items():
        for w in SETS:
            at[w] = on_set(read[w]["positive"][b], read[w]["negative"][b])
        blocks[b] = filled(at)
    parameter = next(model.parameters())
    return {
        "clarity": {"version": version("clarity-chat")},
        "rule": {
            "version": RULE_VERSION,
            "text": RULE,
            "random_directions": N_RANDOM,
            "seed": RANDOM_SEED,
            "generator": "numpy default_rng([seed, block])",
        },
        "vector": {"file": file, "sha256": vector.sha256},
        "pairs": {"sha256": made["pairs"]["sha256"]},
        "model": {k: getattr(prepared.model, k) for k in MADE_ON},
        "dtype": str(parameter.dtype).removeprefix("torch."),
        "device": str(parameter.device),
        "system": dict(zip(SIDES, system, strict=True)),
        "messages": dict(zip(SETS, map(list, MESSAGES), strict=True)),
        "prompt_ids": sets,
        "blocks": {str(b): at for b, at in blocks.items()},
        "verdict": verdict(blocks),
    }


def try_target(root: Path, file: str) -> tuple[str, Path]:
    """Where a try's record goes, beside the vector under local/: its path relative to the
    project folder, and the place, checked to be a plain file or nothing, with no link on
    the way."""
    path = Path(file).with_suffix(TRIED).as_posix()
    try:
        return path, local_path(root, *Path(path).relative_to("local").parts)
    except NotPlain as e:
        raise ConfigError(e.sentence("write there" if e.folder else "replace it")) from None


def write_try(root: Path, file: str, record: dict[str, Any]) -> str:
    """Write a try's record beside the vector; its path relative to the project folder."""
    path, target = try_target(root, file)
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    try:
        write_text_atomic(target, text, private=True)
    except OSError as e:
        raise ConfigError(f"Can't write {path}: {e.strerror or e}.") from None
    return path


def not_a_number(name: str) -> float:
    """json.loads reads NaN and Infinity, which aren't JSON; a record holding one doesn't
    add up."""
    raise ValueError(f"{name} isn't a number")


def finite_float(text: str) -> float:
    """A JSON float, which isn't finite when it's past a float's range, as 1e400 is."""
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"{text} isn't a finite number")
    return x


def held_out(
    root: Path, file: str, sha256: str, layers: list[int], model: ModelEntry
) -> dict[str, Any]:
    """A tracked vector's label, from the try's record beside it, read as a file Clarity
    didn't write: its verdict and its numbers at the tracked blocks, or why it has none. The
    record's verdict counts only when its own numbers give it. A bad record labels a
    reading and never stops a chat."""
    path = Path(file).with_suffix(TRIED).as_posix()
    if not os.path.lexists(root / path):
        return {"unavailable": NO_TRY}
    data = read_record(root, path)
    if isinstance(data, dict):
        return {"unavailable": data["unknown"]}
    try:
        tried = json.loads(data, parse_constant=not_a_number, parse_float=finite_float)
        if (
            tried["vector"]["sha256"] != sha256
            or tried["model"] != {k: getattr(model, k) for k in MADE_ON}
            or tried["rule"]["version"] != RULE_VERSION
        ):
            return {"unavailable": NO_TRY}
        if any(str(int(b)) != b for b in tried["blocks"]):
            return {"unavailable": UNSOUND}
        blocks = {int(b): at for b, at in tried["blocks"].items()}
        found = tried["verdict"]
        if any(filled(at) != at for at in blocks.values()) or verdict(blocks) != found:
            return {"unavailable": UNSOUND}
        # the numbers of the set that decided: the confirm's once a block was picked
        which = "second" if found["picked"] else "first"
        numbers = {
            str(b): {
                "positive": blocks[b]["positive"],
                "negative": blocks[b]["negative"],
                "spread": blocks[b]["spread"],
                "difference": blocks[b][which]["difference"],
                "largest_random": blocks[b][which]["largest_random"],
            }
            for b in layers
        }
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, ArithmeticError):
        return {"unavailable": UNSOUND}
    label = {
        "record": path,
        "passed": found["passed"],
        "block": found["block"],
        "rule": RULE_VERSION,
        "blocks": numbers,
    }
    if not written_label(label, layers):  # the log's readers would refuse it
        return {"unavailable": UNSOUND}
    if label["passed"] and layers != [label["block"]]:
        alone = " alone, and this table tracks more blocks" if label["block"] in layers else ""
        return {"unavailable": f"its record is for block {label['block']}{alone}"}
    return label


# What the terminal and the page say about a reading: the one place for this text.
# docs/reference.md repeats it (tests/test_docs.py checks they match). A changed sentence is
# checked against its sources again before it ships.
TRACK_HELP: dict[str, str] = {
    "passed": "passed on new messages",
    "didn't pass": "didn't pass on new messages",
    "not tried": "not tried on new messages: {reason}",
    "reply mean": "The reply's mean: {mean}, over {tokens}.",
    "steered": (
        "This call is steered at {blocks}, so part of this reading is the steering's own push. "
        "The vector was tried with steering off."
    ),
    "stopped": "No reading: the reply was stopped.",
    "failed": "No reading: the call failed.",
    "unreadable": "No reading: this call's tracking isn't one Clarity writes.",
    # Details' Track section says these too
    "placed": (
        "Before the reply: {before}, at the prompt's last token, {fraction} of the way from the "
        "negative side to the positive."
    ),
    "before": "Before the reply: {before}, at the prompt's last token.",
    "prefilled": "This call's prompt ends with its prefill, so that's the prefill's last token.",
    "not finite": "not a finite number ({name})",
    "no fraction": (
        "It has a dot on the bar and no fraction: the try on new messages reads only where a "
        "reply starts, and in one of Clarity's tests the mean moved far less."
    ),
    "side": "The {side} side: the pairs' {side} prompts read {mean} on average, from {lowest} "
    "to {highest}.",
    # the try's line, from these and the next three
    "try passed": "Passed on new messages.",
    "try didn't pass": "Didn't pass on new messages, so this reading isn't placed between the "
    "sides.",
    # /track says these too, and the two after them
    "try read": (
        "Under the first system pair whose sides differ, {messages} read "
        "{difference} higher on average under the positive one at block {block}."
    ),
    "try beat": (
        "That's more than the pairs' own spread, {spread}, and more than the largest "
        "difference along any of {randoms} random directions, {largest_random}."
    ),
    "try rule": (
        "To pass, that must be more than the pairs' own spread there, {spread}, and more than "
        "the largest difference along any of {randoms} random directions, {largest_random}."
    ),
    "not confirmed": "Block {block} passed on the first {first} messages and not on the second "
    "{second}.",
    "none passed": "On new messages no block passed; the closest was block {block}.",
    "bar": "Solid: before the reply.",
    "hollow": "Hollow: the reply's mean, which wasn't tried on new messages.",
    "so far": "Faint: the replies before this one, oldest first: {fractions} of the way.",
}


def label(held: dict[str, Any]) -> str:
    """A table's label, as /settings and a reply's reading give it."""
    if "unavailable" in held:
        return TRACK_HELP["not tried"].format(reason=held["unavailable"])
    return TRACK_HELP["passed" if held["passed"] else "didn't pass"]


def summary(call: dict[str, Any]) -> list[dict[str, Any]] | dict[str, str] | None:
    """A tracked call's reading, one entry per table and block, as /history and Details give
    it: the value before the reply; the reply's mean, over the answer's values on a thinking
    model; how far the value before the reply sits from the negative side to the positive,
    when the vector passed; the label; and the steered blocks at or below the block. None
    for an untracked call, and the reason for a cancelled or failed one. Every read checks
    each value, so a call changed in place since the last read has none."""
    from statistics import fmean

    from clarity_chat.thinking import ANSWER

    request = call.get("request")  # none on a call that failed before it was sent
    readings = call.get("track")
    if not isinstance(request, dict) or not request.get("track"):
        return None
    unreadable = {"unavailable": "unreadable"}
    if not written_tracking(call):
        return unreadable
    if "track" not in call:  # a failed call read nothing
        return {"unavailable": "failed"}
    if not isinstance(readings, list):
        return readings
    spans = call.get("output_spans")
    steered = (request.get("steering") or {}).get("layers", [])
    out = []
    for table, reading in zip(request["track"], readings, strict=True):
        held = table["held_out"]
        for b in table["layers"]:
            values = reading["values"][str(b)]
            reply = values
            if spans is not None:  # value k chose output token k
                answer = (k for s in spans if s["kind"] == ANSWER for k in range(*s["tokens"]))
                reply = [values[k] for k in answer if k < len(values)]
            before = values[0] if values else None
            floats = [NOT_FINITE[v] if isinstance(v, str) else v for v in reply]
            try:
                # fsum refuses infinity less infinity, where the plain sum gives NaN
                finite = all(map(math.isfinite, floats))
                mean = (fmean(floats) if finite else sum(floats) / len(floats)) if reply else None
            except OverflowError:  # finite values whose sum isn't, as 1e308 twice is
                return unreadable
            sides = held["blocks"][str(b)] if held.get("passed") else None
            low, high = (sides["negative"]["mean"], sides["positive"]["mean"]) if sides else (0, 0)
            out.append(
                {
                    "file": table["file"],
                    "block": b,
                    "before": before,
                    "fraction": (before - low) / (high - low)
                    if number(before) and high != low
                    else None,
                    "reply_mean": None if mean is None else named(mean),
                    "reply_tokens": len(reply),
                    "answer": spans is not None,
                    "label": label(held),
                    "steered_at": [s for s in steered if s <= b],
                }
            )
    return out


def blocks_words(layers: list[int]) -> str:
    return ("block " if len(layers) == 1 else "blocks ") + ", ".join(map(str, layers))


def table_words(track: dict[str, Any]) -> str:
    """A tracked vector's blocks and label, as /settings and Settings give them."""
    return f"{blocks_words(track['layers'])}, {label(track['held_out'])}"


OF_THE_WAY = "of the way from negative to positive"


def reading_lines(reading: list[dict[str, Any]] | dict[str, str]) -> list[str]:
    """A reply's reading as /history and Details give it: one line per table and block, and
    the steering's line under one whose block is steered at or below."""
    if isinstance(reading, dict):  # a reply that was stopped, a failed call, or a changed one
        why = reading["unavailable"]
        return [TRACK_HELP[{"cancelled": "stopped", "failed": "failed"}.get(why, "unreadable")]]
    lines = []
    for at in reading:
        before = "no value" if at["before"] is None else plain(at["before"])
        placed = at["fraction"] is not None
        where = f"{at['fraction']:.2f} {OF_THE_WAY}" if placed else before
        line = f"{PurePosixPath(at['file']).stem}: {where} before the reply (block {at['block']})"
        if at["reply_mean"] is not None:
            # beside a fraction, a mean could read as one
            line += f"; reply mean {plain(at['reply_mean'])}" + ", not placed" * placed
        lines.append(line if placed else f"{line}; {at['label']}")
        if at["steered_at"]:
            lines.append(TRACK_HELP["steered"].format(blocks=blocks_words(at["steered_at"])))
    return lines


def plain(x: float | str) -> str:
    """A number in the terminal's reading lines; one that isn't finite says so."""
    return TRACK_HELP["not finite"].format(name=x) if isinstance(x, str) else f"{x:.2f}"


def reading_sentences(
    at: dict[str, Any], held: dict[str, Any], prefilled: bool = False
) -> list[str]:
    """One table and block's reading as Details gives it, from its summary entry and its
    table's label: the reading before the reply, placed between the sides with its
    arithmetic when the vector passed, and where it was read on a `prefilled` call; each
    side; the reply's mean; and the try's line."""
    before, fraction = at["before"], at["fraction"]
    lines = []
    if fraction is not None:
        low, high = (held["blocks"][str(at["block"])][s]["mean"] for s in ("negative", "positive"))
        lines += [
            TRACK_HELP["placed"].format(before=typeset(before), fraction=typeset(fraction)),
            f"({typeset(before)} − {typeset(low, True)}) ÷ ({typeset(high)} − "
            f"{typeset(low, True)}) = {typeset(fraction)}",
        ]
    elif before is not None:
        lines.append(TRACK_HELP["before"].format(before=typeset(before)))
    if prefilled and before is not None:
        lines.append(TRACK_HELP["prefilled"])
    if "blocks" in held:
        lines += [
            TRACK_HELP["side"].format(
                side=s, **{k: typeset(v) for k, v in held["blocks"][str(at["block"])][s].items()}
            )
            for s in ("negative", "positive")
        ]
    if at["reply_mean"] is not None:
        n = at["reply_tokens"]
        over = f"{"the answer's" if at['answer'] else 'its'} {n} token{'s' * (n != 1)}"
        lines.append(TRACK_HELP["reply mean"].format(mean=typeset(at["reply_mean"]), tokens=over))
        if fraction is not None and number(at["reply_mean"]):  # its dot is on the bar
            lines.append(TRACK_HELP["no fraction"])
    if "blocks" not in held:
        lines.append(at["label"][0].upper() + at["label"][1:] + ".")
    else:
        numbers = {k: typeset(v) for k, v in held["blocks"][str(at["block"])].items() if number(v)}
        passed = held["passed"]
        lead = TRACK_HELP["try passed" if passed else "try didn't pass"]
        said = tried_words(passed, f"{len(MESSAGES[1])} new messages", at["block"], numbers)
        lines.append(" ".join([lead, *said]))
    return lines


def typeset(x: float | str, bracketed: bool = False) -> str:
    """A number in the page's sentences and arithmetic, with a minus sign: in brackets when
    it's negative and subtracted. A reading that isn't finite says so, with its name."""
    if isinstance(x, str):
        return TRACK_HELP["not finite"].format(name=x)
    shown = f"{x:.2f}".replace("-", "−")
    return f"({shown})" if bracketed and x < 0 else shown


def number(x: object) -> TypeGuard[int | float]:
    """A number Clarity writes: a finite float, or an int a float holds exactly. A guard,
    not TypeIs: a bool or NaN isn't one, and is still an int or a float."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return abs(x) <= 2**53
    return isinstance(x, float) and math.isfinite(x)


# A model can read NaN or infinity, on a float16 overflow, say. A reading logs such a value
# by the name Python's json gives it, as text, since JSON has no such number.
NOT_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def value(x: object) -> bool:
    """A reading's value as Clarity writes it: a number, or one of NOT_FINITE's names."""
    return number(x) or (isinstance(x, str) and x in NOT_FINITE)


def named(x: float) -> float | str:
    """A value as a reading logs it: by name when it isn't finite."""
    if math.isfinite(x):
        return x
    return "NaN" if math.isnan(x) else "Infinity" if x > 0 else "-Infinity"


def blocks_list(layers: object) -> bool:
    return isinstance(layers, list) and bool(layers) and all(type(b) is int for b in layers)


def written_label(held: object, layers: list[int]) -> bool:
    """Whether a logged table's `held_out` is one Clarity writes for these blocks."""
    if isinstance(held, dict) and set(held) == {"unavailable"}:
        return isinstance(held["unavailable"], str)

    def numbers(s: object) -> bool:
        return isinstance(s, dict) and set(s) == {*SIDE} and all(map(number, s.values()))

    blocks = held.get("blocks") if isinstance(held, dict) else None
    return (
        isinstance(held, dict)
        and set(held) == {"record", "passed", "block", "rule", "blocks"}
        and isinstance(held["record"], str)
        and isinstance(held["passed"], bool)
        and type(held["block"]) is int
        and type(held["rule"]) is int
        and isinstance(blocks, dict)
        and set(blocks) == {str(b) for b in layers}
        and all(
            isinstance(at, dict)
            and set(at) == {*SIDES, *AT_BLOCK}
            and all(numbers(at[s]) for s in SIDES)
            and all(number(at[k]) for k in AT_BLOCK)
            for at in blocks.values()
        )
    )


def written_tracking(call: dict[str, Any]) -> bool:
    """Whether a logged call's tracking is one Clarity writes, so every reader of the chat
    can index it: each table's blocks and label, the readings for each or a cancel, and the
    steered blocks a reading names."""
    request = call.get("request")
    tables = request.get("track") if isinstance(request, dict) else None
    if tables is None and "track" not in call:
        return True
    if not isinstance(request, dict):  # readings with no request to say what they read
        return False
    steering = request.get("steering")
    return (
        isinstance(tables, list)
        and bool(tables)
        and all(
            isinstance(t, dict)
            and isinstance(t.get("file"), str)
            and blocks_list(t.get("layers"))
            and written_label(t.get("held_out"), t["layers"])
            for t in tables
        )
        and len({t["file"] for t in tables}) == len(tables)  # as a profile's tables are
        and (steering is None or isinstance(steering, dict) and blocks_list(steering.get("layers")))
        and (
            call.get("track") == {"unavailable": "cancelled"}
            or ("track" not in call and bool(call.get("error")))  # a failed call read nothing
            or written_readings(call.get("track"), [t["layers"] for t in tables])
        )
    )


# --- /track ------------------------------------------------------------------------------


def tried_words(passed: bool, messages: str, block: int, numbers: dict[str, str]) -> list[str]:
    """What the try read at a block and the rule it passed or failed, in TRACK_HELP's words."""
    fields = {"messages": messages, "block": block, "randoms": N_RANDOM, **numbers}
    return [
        TRACK_HELP[k].format(**fields) for k in ("try read", "try beat" if passed else "try rule")
    ]


def outcome(record: dict[str, Any]) -> str:
    """What the try found, from its record: the numbers of the set that decided."""
    found = record["verdict"]
    b = found["block"]
    at = record["blocks"][str(b)]
    which = at["second"] if found["picked"] else at["first"]
    numbers = {
        "difference": f"{which['difference']:.2f}",
        "spread": f"{at['spread']:.2f}",
        "largest_random": f"{which['largest_random']:.2f}",
    }
    first, second = len(MESSAGES[0]), len(MESSAGES[1])
    if found["passed"]:
        said = tried_words(True, f"{second} new messages", b, numbers)
    elif found["picked"]:
        lead = TRACK_HELP["not confirmed"].format(block=b, first=first, second=second)
        said = [lead, *tried_words(False, f"the second {second}", b, numbers)]
    else:
        lead = TRACK_HELP["none passed"].format(block=b)
        said = [lead, *tried_words(False, f"{first} new messages", b, numbers)]
    return " ".join(said)


def command(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """`/track NAME TARGET`: try the vector made from pairs NAME on TARGET's model on new
    messages, on the model unsteered, then write the try's record and a tracked copy of
    TARGET, and open a chat on it. Its steps: check, held_out, profile, open. Everything a
    file or profile can refuse is checked before the model loads, so a refusal changes
    nothing; once it loads, the open chat ends, as a make ends it."""
    from clarity_chat import maker as mk
    from clarity_chat import steer, steering
    from clarity_chat.backends import MODEL_ERRORS, typed
    from clarity_chat.commands import _start, end_chat, is_profile_name, named_profile
    from clarity_chat.profiles import joined, load_models, load_profile

    cancel = c.cancel_event

    def stopped(sentence: str = STOPPED) -> None:
        if cancel is not None and cancel.is_set():
            raise ConfigError(sentence)

    stopped()  # kept while it waited its turn
    words = args.split()
    if len(words) != 2:
        raise ConfigError("Usage: /track NAME TARGET")
    name, target_name = words
    session, root = c.session, c.session.root

    def step(which: str) -> None:
        with c.progress:
            c.step = which
        emit({"event": "track", "step": which})

    def say(text: str) -> None:
        emit({"event": "notice", "text": text})

    step("check")
    mk.check_name(name)
    if not is_profile_name(target_name):
        raise ConfigError(
            "/track takes a profile name from profiles/ or local/profiles/, not a path."
        )
    named_profile(c, target_name)  # "not found" as /profile says it
    target = load_profile(root, target_name, session.defaults)
    if target.mode != "chat":
        raise ConfigError(
            f"{target.name} is in {target.mode} mode; /track tries a vector on a chat-mode profile."
        )
    if target.backend != "transformers":
        lead = f"{target.name} runs on llama.cpp, which can't be tracked."
        try:
            reads = steer.maker_for(root, target, session.defaults).name
        except ConfigError as e:
            raise ConfigError(f"{lead} {e}") from None
        raise ConfigError(
            f"{lead} Track {reads}, the Transformers profile that reads the same prompt."
        )
    model = load_models(root)[target.model]
    passed: list[str] = []
    found = made_for(root, name, model, passed)  # each vector's make record, read
    if not found:
        usable = f" that Clarity can use: {'; '.join(passed)}" if passed else ""
        raise ConfigError(
            f"No vector named {name} was made on {model.name}{usable}. Make one with /steer, "
            "then run this again."
        )
    if len(found) > 1:
        raise ConfigError(
            f"{len(found)} vectors were made from {name} on {model.name}: {joined(found)}. "
            "Clarity needs exactly one, so move the others out of local/vectors/."
        )
    ((vector, made),) = found.items()
    made_path = Path(vector).with_suffix(".json").as_posix()

    def unusable(reason: str | None) -> None:
        if reason is not None:
            raise ConfigError(f"{made_path} isn't a make record Clarity can use: {reason}.")

    unusable(made_shape(made))
    digest = made["vector"]["sha256"]
    loaded = steering.load(root / vector, digest)  # a vector changed since its record: refused
    say(f"Using {vector}: it was made from these pairs on this model.")
    base = target.name.removesuffix("-tracked")
    if target.steering is not None and base.startswith(f"{name}-"):
        # One click's copy steered by NAME is NAME-MAKER: "steered", not NAME again, which
        # also keeps it apart from /track NAME MAKER's copy.
        profile = f"{base}-steered-tracked"
    else:
        profile = f"{name}-{base}-tracked"
    for path in (f"profiles/{profile}.toml", f"local/profiles/{profile}.toml"):
        if os.path.lexists(root / path):
            raise ConfigError(steer.taken(path))
    try_target(root, vector)  # a folder or link there would stop the try at its end
    mk.local_folder(root, "profiles")
    blocks = sorted(loaded.directions)
    steer.tracked_profile_text(root, target, vector, digest, blocks[0], "A placeholder.")
    prepared = mk.prepare(session, target.name)  # unsteered: the try reads the model as made
    # The copy's vectors, checked against the model as its chat's start will check them, so a
    # copy that can't open is refused before the try: TARGET's own by that start's checks,
    # then the new one by the same checks a [[track]] vector gets.
    session.prepare(target.name)
    refuse_zeros(
        vector, *session.load_vector(vector, digest, blocks, prepared.weights, "transformers")
    )
    ctx_size = session.ctx_size_for(prepared.profile)
    unusable(made_fits(made, blocks, len(prepared.tokenizer.tok)))
    past_context(made_path, made, target.name, ctx_size.value)
    try:
        system = setup(made)
    except ConfigError as e:  # nothing to try; the table at the middle block, as /steer steers
        table = (
            f'[[track]]\nfile = {mk.toml_string(vector)}\nsha256 = "{digest}"\n'
            f"layers = [{middle_block(len(blocks) + 1)}]"  # a make reads 1 to n-1
        )
        raise ConfigError(
            f"{e} Nothing is tracked. To read it anyway, add this to a Transformers profile; "
            f"its readings will say they weren't tried:\n{table}"
        ) from None
    new_prompts(prepared, system, ctx_size.value)  # a prompt past the context: refused now
    stopped()
    step("held_out")
    own, new = len(made["prompts"]), sum(map(len, MESSAGES))
    say(
        f"Trying it on new messages: reading the vector's {own} prompts again, then {new} new "
        f"messages under each side, {own + 2 * new} prompts, about as long as the make."
    )
    stopped()  # a Stop before the model starts keeps the chat
    session.start_model(prepared, ctx_size)
    try:
        ended = end_chat(c, "trying a vector", emit)
        try:
            record = try_vector(
                session.backend.model,  # ty: ignore[unresolved-attribute]  # Transformers only
                prepared,
                ctx_size.value,
                vector,
                loaded,
                made,
                on_progress=lambda k, n: emit({"event": "making", "done": k, "total": n}),
                cancel=cancel,
            )
        except MODEL_ERRORS as e:  # MPS out of memory, say
            raise BackendError(f"Reading the prompts failed ({typed(e)}).") from e
    finally:
        session.free_model()
    again = os.path.lexists(root / Path(vector).with_suffix(TRIED))
    say(outcome(record))  # before the write, which can fail
    written = write_try(root, vector, record)
    say(f"Wrote {written}{', in place of the earlier try' if again else ''}.")
    found_block, passed = record["verdict"]["block"], record["verdict"]["passed"]
    step("profile")
    stopped(
        "Stopped before the profile was written: nothing is tracked. The try's record is "
        f"{written}."
    )
    said = f"Tracking {vector} at block {found_block}. {target.description or ''}"
    text = steer.tracked_profile_text(root, target, vector, digest, found_block, said)
    path = steer.write_profile(root, profile, text, written, tried=True)
    didnt = "" if passed else " Its readings will say it didn't pass."
    say(f"Wrote {path}: {target.name}, tracking block {found_block}.{didnt}")
    step("open")
    stopped(
        f"Stopped before the chat opened: {path} is written; choose it in the picker to open it."
    )
    try:
        opened = _start(c, named_profile(c, profile), emit)
    except (ConfigError, BackendError) as e:
        raise ConfigError(
            f"{e} The profile {profile} is written; choose it in the picker to try again."
        ) from e
    return {
        "name": name,
        "vector": vector,
        "record": written,
        "passed": passed,
        "block": found_block,
        "profile": profile,
        "conversation_id": opened["conversation_id"],
        "ended": ended,
        "warnings": opened["warnings"],
    }
