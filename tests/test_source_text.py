"""Clarity's source writes an invisible character as an escape, such as `"\\ufeff"`, so a
reader sees what the code compares. A literal one reads as nothing: `startswith("")`."""

from __future__ import annotations

import unicodedata
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
TEXT = {".py", ".js", ".html", ".css", ".txt"}


def invisible(ch: str) -> bool:
    """A character that shows as nothing, or as plain space, in an editor."""
    kind = unicodedata.category(ch)
    if kind == "Cc":
        return ch not in "\t\n\r"
    return kind in ("Cf", "Co", "Cn", "Zl", "Zp") or (kind == "Zs" and ch != " ")


def test_the_source_writes_invisible_characters_as_escapes():
    found = []
    for path in sorted(SRC.rglob("*")):
        if path.suffix in TEXT and path.is_file():
            for n, line in enumerate(path.read_text("utf-8").split("\n"), 1):
                found += [
                    f"{path.relative_to(SRC).as_posix()}:{n} U+{ord(ch):04X}"
                    for ch in line
                    if invisible(ch)
                ]
    assert found == []
