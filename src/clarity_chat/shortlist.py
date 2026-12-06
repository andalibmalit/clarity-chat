"""shortlist.toml: the models the picker leads with, each with its name, why line and
entries. It is for display only: no prompt, setting or log record reads it."""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clarity_chat.files import read_text
from clarity_chat.profiles import ConfigError, ModelEntry, read_toml

SHORTLIST_FILE = "shortlist.toml"
MODEL_KEYS = {"family", "name", "why", "test", "entries"}
ENTRY_KEYS = {"model", "checkpoint", "line", "thinking", "ndif_checked"}


@dataclass(frozen=True)
class Entry:
    """One models.toml entry of a shortlisted model. `thinking` is None for a model that
    doesn't think, else {"key", "value"}: the template key that switches it and the
    template's default, or no key and "always"."""

    model: str
    checkpoint: str | None
    line: str | None
    thinking: dict[str, Any] | None
    ndif_checked: str | None

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Shortlisted:
    family: str
    name: str
    why: str | None
    test: bool  # the test model: listed after your own models, not shortlisted
    entries: tuple[Entry, ...]


def read_shortlist(root: Path, models: dict[str, ModelEntry]) -> list[Shortlisted]:
    """The shipped shortlist.toml, in its order; none without the file. Anything it can't
    read stops with one error that names the file and the line."""
    path = root / SHORTLIST_FILE
    if not path.is_file():
        return []
    data, text = read_toml(path), read_text(path)  # read_toml's error names the line

    def refuse(found: str, problem: str) -> ConfigError:
        """The first line holding `found`, the key or value the problem is about."""
        lines = text.splitlines()
        number = next((n for n, line in enumerate(lines, 1) if found in line), len(lines))
        return ConfigError(f"{path}, line {number}: {problem}")

    unknown = set(data) - {"models"}
    if unknown or not isinstance(data.get("models", []), list):
        raise refuse(min(unknown, default="models"), "the file holds [[models]] tables only.")
    out, seen = [], set()
    for table in data.get("models", []):
        if not isinstance(table, dict):
            raise refuse("models", "the file holds [[models]] tables only.")
        family = table.get("family")
        where = f'family = "{family}"' if isinstance(family, str) else "[[models]]"
        if extra := set(table) - MODEL_KEYS:
            raise refuse(min(extra), f"unknown key {min(extra)!r} in a [[models]] table.")
        for key in ("family", "name"):
            if not isinstance(table.get(key), str) or not table[key]:
                raise refuse(where, f"each [[models]] table needs {key}, a string.")
        if not isinstance(table.get("why", ""), str) or not isinstance(
            table.get("test", False), bool
        ):
            raise refuse(where, "why is a string and test is true or false.")
        entries = []
        for item in table.get("entries", []):
            if not isinstance(item, dict):
                raise refuse(where, "entries are [[models.entries]] tables.")
            model = item.get("model")
            if not isinstance(model, str) or model not in models:
                raise refuse(
                    f'"{model}"' if isinstance(model, str) else where,
                    f"model {model!r} isn't in models.toml or local/models.toml.",
                )
            if model in seen:
                raise refuse(f'"{model}"', f"model {model!r} is listed twice.")
            seen.add(model)
            entries.append(entry(item, lambda problem, m=model: refuse(f'"{m}"', problem)))
        out.append(
            Shortlisted(
                family, table["name"], table.get("why"), table.get("test", False), tuple(entries)
            )
        )
    return out


def entry(item: dict[str, Any], refuse: Callable[[str], ConfigError]) -> Entry:
    if extra := set(item) - ENTRY_KEYS:
        raise refuse(f"unknown key {min(extra)!r} in an entry.")
    for key in ("checkpoint", "line"):
        if not isinstance(item.get(key, ""), str):
            raise refuse(f"{key} is a string.")
    thinking = item.get("thinking")
    if thinking == "always":
        thinking = {"key": None, "value": "always"}
    elif thinking is not None:
        if not (
            isinstance(thinking, dict)
            and set(thinking) == {"key", "default"}
            and isinstance(thinking["key"], str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", thinking["key"])
        ):
            raise refuse('thinking is "always" or { key = "TEMPLATE_KEY", default = VALUE }.')
        thinking = {"key": thinking["key"], "value": thinking["default"]}
    checked = item.get("ndif_checked")
    if checked is not None and type(checked) is not datetime.date:
        raise refuse("ndif_checked is a date, such as 2026-12-06.")
    return Entry(
        item["model"],
        item.get("checkpoint"),
        item.get("line"),
        thinking,
        checked.isoformat() if checked is not None else None,
    )
