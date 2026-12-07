"""shortlist.toml: the models the picker leads with, each with its name, why line and
entries. It is for display only: no prompt, setting or log record reads it."""

from __future__ import annotations

import datetime
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    """The shipped shortlist.toml, in its order. `models` is the shipped models.toml's
    entries: the file names those only, so a model of your own never joins a shipped
    family. A missing file, a file with no [[models]] table and a wrong value each stop with
    one error. A TOML error names the line (read_toml's); a wrong value names its table and
    entry, since tomllib gives no position for a value."""
    path = root / SHORTLIST_FILE
    if not path.is_file():  # as read_toml says, with how to get one for a folder made by hand
        raise ConfigError(
            f"{path}: file not found. It names the models Clarity lists first. A Clarity "
            "folder you made by hand needs a copy from Clarity's own folder, keeping only the "
            "models its models.toml has."
        )
    data = read_toml(path)
    if unknown := set(data) - {"models"}:
        raise ConfigError(
            f"{path}: unknown key {min(unknown)!r}. The file holds [[models]] tables only."
        )
    tables = data.get("models")
    if not tables:
        raise ConfigError(f"{path}: no [[models]] table. Each model it lists is one.")
    if not isinstance(tables, list) or not all(isinstance(t, dict) for t in tables):
        raise ConfigError(f"{path}: the file holds [[models]] tables only.")
    out, families, seen = [], set(), set()
    for place, table in enumerate(tables, 1):
        family = table.get("family")
        id_like = isinstance(family, str) and bool(family) and plain(family)
        named = id_like and family not in families
        where = f'{path}, family "{family}"' if named else f"{path}, [[models]] table {place}"

        def refuse(problem: str, where: str = where) -> ConfigError:
            return ConfigError(f"{where}: {problem}")

        if not id_like:
            raise refuse("family is a short ID, not blank.")
        if family in families:
            raise refuse(f'family "{family}" is listed twice.')
        families.add(family)
        if extra := set(table) - MODEL_KEYS:
            raise refuse(f"unknown key {min(extra)!r} in a [[models]] table.")
        if not is_text(table.get("name")):
            raise refuse("name is a line of text, not blank.")
        if "why" in table and not is_text(table["why"]):
            raise refuse("why is a line of text, not blank.")
        if not isinstance(table.get("test", False), bool):
            raise refuse("test is true or false.")
        items = table.get("entries", [])
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise refuse("entries are [[models.entries]] tables.")
        entries = []
        for number, item in enumerate(items, 1):
            model = item.get("model")
            if not isinstance(model, str):
                raise refuse("model is a name in models.toml.", f"{where}, entry {number}")
            here = f'{where}, entry "{model}"'
            if model not in models:
                raise refuse(
                    f"model {model!r} isn't in models.toml. Delete the entry: the shortlist "
                    "names only models listed there.",
                    here,
                )
            if model in seen:
                raise refuse(f"model {model!r} is listed twice.", here)
            seen.add(model)
            entries.append(entry(item, lambda problem, here=here: refuse(problem, here)))
        if len({e.checkpoint is None for e in entries}) > 1:
            raise refuse("either every entry has a checkpoint or none has.")
        out.append(
            Shortlisted(
                family, table["name"], table.get("why"), table.get("test", False), tuple(entries)
            )
        )
    return out


def is_text(value: Any) -> bool:
    """One line: a string with something other than spaces in it, and no control character
    (`plain`)."""
    return isinstance(value, str) and bool(value.strip()) and plain(value)


def plain(text: str) -> bool:
    """No line break, tab or other control character (Unicode's Cc), no format character
    (Cf: the text-direction controls among them), and no line or paragraph separator: the
    terminal shows most of these in ⟨U+…⟩ notation, but passes a newline and a tab."""
    return not any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in text)


# A thinking switch's default: what a TOML value can be that a template compares.
DEFAULTS = (bool, int, float, str)


def entry(item: dict[str, Any], refuse: Callable[[str], ConfigError]) -> Entry:
    if extra := set(item) - ENTRY_KEYS:
        raise refuse(f"unknown key {min(extra)!r}.")
    for key in ("checkpoint", "line"):
        if key in item and not is_text(item[key]):
            raise refuse(f"{key} is a line of text, not blank.")
    thinking = item.get("thinking")
    if thinking == "always":
        thinking = {"key": None, "value": "always"}
    elif thinking is not None:
        if not (
            isinstance(thinking, dict)
            and set(thinking) == {"key", "default"}
            and isinstance(thinking["key"], str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", thinking["key"])
            and isinstance(thinking["default"], DEFAULTS)
            and (not isinstance(thinking["default"], str) or plain(thinking["default"]))
        ):
            raise refuse(
                'thinking is "always" or { key = "TEMPLATE_KEY", default = VALUE }, where '
                "VALUE is true, false, a number or a string."
            )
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
