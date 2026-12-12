"""Tracking: reading how far a model's state points along a steering vector, while you chat."""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from clarity_chat.backends import BackendError
from clarity_chat.profiles import ConfigError, ModelEntry, written
from clarity_chat.steering import Vector, model_blocks, read_record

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
