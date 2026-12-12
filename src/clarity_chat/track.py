"""Tracking: reading how far a model's state points along a steering vector, while you chat."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

from clarity_chat.backends import BackendError
from clarity_chat.profiles import ConfigError, ModelEntry, written
from clarity_chat.steering import Vector, model_blocks, read_record

if TYPE_CHECKING:
    import numpy as np

    from clarity_chat.session import Prepared

# The model fields that say a vector was made on a model: its name, and the repos and
# revisions of its weights and tokenizer. Fields a later model entry adds don't count.
MADE_ON = ("name", "repo", "revision", "tokenizer_repo", "tokenizer_revision")


def made_for(root: Path, pairs: str, model: ModelEntry) -> list[str]:
    """The vectors made from pairs file `pairs` on `model`, by the records `clarity vector
    make` wrote beside them in local/vectors/, as paths relative to the project folder in
    order of name, so brief-a comes before brief-a-2. A record that can't be read, or isn't
    a make's, is passed over."""
    folder = root / "local" / "vectors"
    if not folder.is_dir():
        return []
    want = {k: getattr(model, k) for k in MADE_ON}
    found = []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stem):
        if path.name.endswith(TRIED):  # a try's record, not a make's
            continue
        record = path.relative_to(root).as_posix()
        data = read_record(root, record)
        if isinstance(data, dict):
            continue
        try:
            made = json.loads(data)
            # a Windows path splits on both kinds of slash; the stem is the pairs' name
            name = PureWindowsPath(made["pairs"]["file"]).stem
            on = made["backend"]["model"]
            same = name == pairs and all(on.get(k) == v for k, v in want.items())
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            continue
        if same:
            found.append(Path(record).with_suffix(".gguf").as_posix())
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


def labelled(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tables as the session logs them: each with how its vector read on held-out
    pairs, which no record gives yet."""
    return [{**e, "held_out": {"unavailable": "no record"}} for e in entries]


def written_readings(readings: object, tables: list[Tracked]) -> bool:
    """Whether a logged call's `track` is one Clarity writes for its tables: in their order,
    each a list of numbers for each block the table reads."""

    def numbers(values: object) -> bool:
        return isinstance(values, list) and all(
            isinstance(x, int | float) and not isinstance(x, bool) for x in values
        )

    return (
        isinstance(readings, list)
        and len(readings) == len(tables)
        and all(
            isinstance(r, dict)
            and set(r) == {"values"}
            and isinstance(r["values"], dict)
            and set(r["values"]) == {str(b) for b in t.layers}
            and all(numbers(v) for v in r["values"].values())
            for r, t in zip(readings, tables, strict=True)
        )
    )


def compared(logged: list[dict[str, Any]], now: list[dict[str, Any]]) -> dict[str, Any]:
    """A replay's readings against the call's, value by value: the same, or the largest
    difference."""
    if logged == now:
        return {"track_identical": True}
    pairs = (
        abs(a - b)
        for old, new in zip(logged, now, strict=True)
        for block, values in old["values"].items()
        for a, b in zip(values, new["values"].get(block, []), strict=False)
    )
    return {"track_identical": False, "track_largest_difference": max(pairs, default=0.0)}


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
        """Each table's values by block, one per reply token. MPS's undone row is dropped
        only when the check passed: a failed check keeps every row as it was read."""
        import torch

        by_block = {b: torch.stack(v).cpu().tolist() if v else [] for b, v in self.values.items()}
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
            length = np.linalg.norm(direction)
            if length == 0:
                raise ConfigError(
                    f"{tracked[i].file}: direction.{b} is all zeros, so there's no direction "
                    "to read along."
                )
            unit = torch.tensor(direction / length, dtype=torch.float32, device=device)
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


def first_system_pair(pairs_text: str, file: str) -> tuple[str, str] | None:
    """The first system pair whose sides differ, from a make record's pairs text."""
    return None


def new_prompts(
    prepared: Prepared, system: tuple[str, str], ctx_size: int
) -> dict[str, dict[str, list[list[int]]]]:
    """Each set's token IDs by side: each message as a chat's first turn on the profile, under
    each side's system message, rendered as the make renders a pair with no opening."""
    return {}


def directions(vector: Vector) -> dict[int, np.ndarray]:
    """Per block, the vector at length 1, then N_RANDOM random directions of length 1 from a
    numpy generator seeded by the block: never torch's, whose state a later reply samples
    from."""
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
    return {}


def side(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "lowest": float(values.min()),
        "highest": float(values.max()),
    }


def on_set(positive: np.ndarray, negative: np.ndarray) -> dict[str, Any]:
    """One set at one block, from its readings by message and direction (column 0 is the
    vector): each side, and the largest difference along a random direction."""
    return {}


def filled(at: dict[str, Any]) -> dict[str, Any]:
    """A block's numbers with what follows from its sides: the sides' difference, the
    spread, and each set's difference and whether it passes. The try writes these, and the
    reader checks a record's against them."""
    return at


def verdict(blocks: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """The first set picks, among the blocks where it passes, the one with the largest
    difference over spread, and the second set must pass there. With no block picked, the
    block is the closest one."""
    return {"block": None, "picked": False, "passed": False}


def check_sides(blocks: dict[int, dict[str, Any]]) -> None:
    """Stops the try when the pairs' own prompts read differently than when the vector was
    made: the re-read sides' difference against the make record's gap, at each block."""
    return None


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
    return {}


def write_try(root: Path, file: str, record: dict[str, Any]) -> str:
    """Write a try's record beside the vector; its path relative to the project folder."""
    return ""


def held_out(
    root: Path, file: str, sha256: str, layers: list[int], model: ModelEntry
) -> dict[str, Any]:
    """A tracked vector's label, from the try's record beside it, read as a file Clarity
    didn't write: its verdict and its numbers at the tracked blocks, or why it has none. The
    record's verdict counts only when its own numbers give it. A bad record labels a
    reading and never stops a chat."""
    return {"unavailable": "no record"}


def label(held: dict[str, Any]) -> str:
    """A table's label, as /settings and a reply's reading give it."""
    if "unavailable" in held:
        return f"not tried on new messages: {held['unavailable']}"
    return "passed on new messages" if held["passed"] else "didn't pass on new messages"
