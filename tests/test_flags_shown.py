"""Every flag Clarity puts on a record is shown on the page, not only on the terminal.

The terminal names any flag it has no words for ("! flags: NAME"); the page shows a flag
only through FLAG_WARNINGS, FLAG_DETAILS, or a fact that reads it by name. So a new flag
in `src/` must be in one of the tables or in HANDLED below, with where the page shows it.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

HANDLED = {  # flag (or a prefix ending in ":"): where the page shows it
    "cancelled": "the facts line: stopped by you",
    "length": "the facts line: stopped at the token limit",
    "empty_reply": "the facts line, or the box under a reply with only reasoning",
    "context_full": "the facts line: the context is full",
    "not_applied": "the facts line counts the call's not_applied entries",
    "check_failed:": "the facts line: N checks failed, by name",
    "split_differs": "the note under a replay's result",
}


def flag_literals(node: ast.AST) -> list[str]:
    """The flag names an expression adds: a string, an f-string's fixed start, or those
    in a list, a conditional or a comprehension."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return [first.value]
        return ["<f-string>"]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [name for elt in node.elts for name in flag_literals(elt)]
    if isinstance(node, ast.IfExp):
        return flag_literals(node.body) + flag_literals(node.orelse)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return flag_literals(node.elt)
    if isinstance(node, ast.BinOp):
        return flag_literals(node.left) + flag_literals(node.right)
    return []


def is_flags(node: ast.AST) -> bool:
    """`flags`, or `x["flags"]`."""
    if isinstance(node, ast.Name):
        return node.id == "flags"
    return (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == "flags"
    )


def flags_added(source: str) -> list[str]:
    """Every flag name a file adds: `flags.append(...)`, `flags.extend(...)`,
    `flags += ...`, `flags = ...` and a `flags=...` keyword, with `flags` a name or a
    `["flags"]` item."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in ("append", "extend"):
                if is_flags(func.value) and node.args:
                    found += flag_literals(node.args[0])
            found += [n for k in node.keywords if k.arg == "flags" for n in flag_literals(k.value)]
        elif isinstance(node, ast.AugAssign) and is_flags(node.target):
            found += flag_literals(node.value)
        elif isinstance(node, ast.Assign) and any(is_flags(t) for t in node.targets):
            found += flag_literals(node.value)
    return found


def unshown(names: list[str]) -> list[str]:
    from clarity_chat.cli import FLAG_DETAILS, FLAG_WARNINGS

    said = set(FLAG_WARNINGS) | set(FLAG_DETAILS) | set(HANDLED)
    prefixes = tuple(name for name in HANDLED if name.endswith(":"))
    return sorted({n for n in names if n not in said and not n.startswith(prefixes)})


def test_every_flag_src_adds_is_shown_on_the_page():
    files = sorted(SRC.rglob("*.py"))
    added = [name for f in files for name in flags_added(f.read_text(encoding="utf-8"))]
    assert {"length", "cancelled", "text_differs_from_ids", "split_differs"} <= set(added)
    assert unshown(added) == []


def test_each_handled_flag_is_still_added_somewhere():
    files = sorted(SRC.rglob("*.py"))
    added = {name for f in files for name in flags_added(f.read_text(encoding="utf-8"))}
    assert [name for name in HANDLED if name not in added] == []


def test_a_planted_flag_in_each_form_is_found():
    planted = (
        'flags.append("one")\n'
        'record["flags"].append("two")\n'
        'flags += [f"three:{name}" for name in checks]\n'
        'flags = ["four"] if cancelled else []\n'
        'flags.extend(("five",))\n'
        'Result(flags=["six"])\n'
        'flags.append("length")\n'
    )
    assert unshown(flags_added(planted)) == ["five", "four", "one", "six", "three:", "two"]
