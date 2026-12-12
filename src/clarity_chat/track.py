"""Tracking: reading how far a model's state points along a steering vector, while you chat."""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from clarity_chat.profiles import ModelEntry
from clarity_chat.steering import Vector, read_record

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
        return {"file": self.file, "sha256": self.vector.sha256, "layers": list(self.layers)}


@dataclass
class Reading:
    tables: dict[int, list[int]]
    tokens: dict[int, list[int]]
    values: dict[int, list[Any]]

    def check(self, prompt: int, generated: int, passes: int, mps: bool) -> dict[str, Any]:
        return {}

    def values_for(self, tracked: list[Tracked], generated: int, ok: bool) -> list[Any]:
        return []


@contextmanager
def read(model: Any, tracked: list[Tracked]) -> Generator[Reading]:
    yield Reading({}, {}, {})
