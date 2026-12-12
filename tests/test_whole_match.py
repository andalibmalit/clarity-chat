"""A pattern meant to match a whole value is used with fullmatch, not match.

`$` also matches before a final line break, so `re.match(r"^[0-9a-f]{64}$", value)` accepts
64 hex digits with a newline after them. No source file calls `.match` with a pattern that
ends in `$`: one written in the call, or a name bound to `re.compile` of one.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def pattern_of(node: ast.expr) -> str | None:
    """A pattern written as a string, or the end of an f-string's."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values:
        return pattern_of(node.values[-1])
    return None


def ends_in_line_end(pattern: str) -> bool:
    """`$` at the end, not a literal `\\$`."""
    before = pattern[:-1]
    return pattern.endswith("$") and (len(before) - len(before.rstrip("\\"))) % 2 == 0


def is_re(node: ast.expr, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "re"
    )


def compiled(trees: list[ast.AST]) -> dict[str, str]:
    """Each name bound to re.compile(PATTERN), in any of the files: a module may import it."""
    names = {}
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                continue
            if (
                isinstance(target, ast.Name)
                and isinstance(value, ast.Call)
                and is_re(value.func, "compile")
                and value.args
                and (pattern := pattern_of(value.args[0])) is not None
            ):
                names[target.id] = pattern
    return names


def matched_to_a_line_end(files: dict[str, str]) -> list[str]:
    """Each `.match` call, by file and line, whose pattern ends in `$`."""
    trees = {name: ast.parse(text) for name, text in files.items()}
    names = compiled(list(trees.values()))
    found = []
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "match"
            ):
                continue
            owner = node.func.value
            if is_re(node.func, "match"):
                pattern = pattern_of(node.args[0]) if node.args else None
            elif isinstance(owner, ast.Name):
                pattern = names.get(owner.id)
            else:
                pattern = None
            if pattern is not None and ends_in_line_end(pattern):
                found.append(f"{name}:{node.lineno}")
    return found


def test_no_source_file_matches_a_pattern_that_ends_in_a_line_end():
    files = {
        path.relative_to(SRC).as_posix(): path.read_text("utf-8")
        for path in sorted(SRC.rglob("*.py"))
    }
    assert matched_to_a_line_end(files) == []


def test_the_check_finds_both_forms_and_passes_the_rest():
    made_up = """
import re
WHOLE = re.compile(r"^[0-9a-f]{4}$")
PRICE = re.compile(r"cost \\$")
re.match(r"^[0-9a-f]{4}$", value)
WHOLE.match(value)
WHOLE.fullmatch(value)
re.fullmatch(r"^[0-9a-f]{4}$", value)
PRICE.match(value)
re.match(rf"^{prefix}done$", value)
re.match(r"^[0-9a-f]{4}", value)
"""
    assert matched_to_a_line_end({"made_up.py": made_up}) == [
        "made_up.py:5",
        "made_up.py:6",
        "made_up.py:10",
    ]
