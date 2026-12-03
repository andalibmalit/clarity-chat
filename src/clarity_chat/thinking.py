"""A thinking model's reply, split by its token IDs into markers, reasoning, answer and other.

Not written yet: every name is here so its tests fail on what they check.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Format:
    name: str
    ids: dict[str, int]
    ends: frozenset[int]
    special: frozenset[int]


def format_of(tokenizer: Any) -> Format | None:
    return None


class Labeller:
    def __init__(self, fmt: Format, decode: Callable[[list[int]], str]) -> None:
        self.fmt, self.decode = fmt, decode

    def feed(self, token: int) -> list[str]:
        return []

    def finish(self) -> list[str]:
        return []


def labels(fmt: Format, decode: Callable[[list[int]], str], ids: Iterable[int]) -> list[str]:
    return []


def spans(labels: list[str]) -> list[dict[str, Any]]:
    return []
