"""A pattern meant to match a whole value is used with fullmatch, not match or search.

`$` also matches before a final line break, so `re.match(r"^[0-9a-f]{64}$", value)` accepts
64 hex digits with a newline after them. No source file calls `match` with a pattern that
ends in `$`, or `search` with one that also starts with `^`: one written in the call, or a
name bound to `re.compile` of one, used by its name or as `module.NAME`. A function
imported from re by name counts too. A multi-line pattern is left alone: there `^` and `$`
mean a line's ends, as meant.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
SEARCHES = ("match", "search")


def pattern_of(node: ast.expr) -> str | None:
    """A pattern written as a string; in an f-string, `{}` stands for each value."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(pattern_of(part) or "{}" for part in node.values)
    return None


def ends_in_line_end(pattern: str) -> bool:
    """`$` at the end, not a literal `\\$`."""
    before = pattern[:-1]
    return pattern.endswith("$") and (len(before) - len(before.rstrip("\\"))) % 2 == 0


def whole_value(method: str, pattern: str) -> bool:
    """A match to the end, or a search anchored at both ends: meant for the whole value."""
    anchored = method == "match" or pattern.startswith(("^", "\\A"))
    return anchored and ends_in_line_end(pattern) and not pattern.startswith("(?m)")


def multi_line(call: ast.Call) -> bool:
    """re.M or re.MULTILINE among the call's flags."""
    flags = [*call.args[1:], *(k.value for k in call.keywords)]
    return any(
        isinstance(node, ast.Attribute) and node.attr in ("M", "MULTILINE")
        for flag in flags
        for node in ast.walk(flag)
    )


def is_re(node: ast.expr, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "re"
    )


def compiled(trees: list[ast.AST]) -> dict[str, str]:
    """Each name bound to re.compile(PATTERN), not multi-line, in any of the files: a
    module may import it."""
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
                and not multi_line(value)
                and (pattern := pattern_of(value.args[0])) is not None
            ):
                names[target.id] = pattern
    return names


def from_re(tree: ast.AST) -> dict[str, str]:
    """Each name a file imports from re, as `from re import match as whole`, with the
    function it names."""
    return {
        alias.asname or alias.name: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "re"
        for alias in node.names
    }


def searched(
    call: ast.Call, names: dict[str, str], imported: dict[str, str]
) -> tuple[str, str | None] | None:
    """The method (match or search) and the pattern of a call, if it's one of re's or a
    compiled pattern's, else None."""
    func, first = call.func, (pattern_of(call.args[0]) if call.args else None)
    if multi_line(call):
        return None
    if isinstance(func, ast.Name) and imported.get(func.id) in SEARCHES:
        return imported[func.id], first
    if not (isinstance(func, ast.Attribute) and func.attr in SEARCHES):
        return None
    owner = func.value
    if isinstance(owner, ast.Name) and owner.id == "re":
        return func.attr, first
    if isinstance(owner, ast.Name):  # a compiled pattern
        return func.attr, names.get(owner.id)
    if isinstance(owner, ast.Attribute):  # module.NAME
        return func.attr, names.get(owner.attr)
    return None


def matched_to_a_line_end(files: dict[str, str]) -> list[str]:
    """Each call, by file and line, that matches or searches for a whole value ending in
    `$`."""
    trees = {name: ast.parse(text) for name, text in files.items()}
    names = compiled(list(trees.values()))
    found = []
    for name, tree in trees.items():
        imported = from_re(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (seen := searched(node, names, imported)):
                method, pattern = seen
                if pattern is not None and whole_value(method, pattern):
                    found.append(f"{name}:{node.lineno}")
    return sorted(found, key=lambda place: (place.rsplit(":", 1)[0], int(place.rsplit(":", 1)[1])))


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


def test_the_check_finds_a_search_an_import_and_a_module_s_name():
    """A search anchored at both ends, a module's compiled name and a function imported
    from re are whole-value checks too; a search for a line's end, a multi-line pattern
    and fullmatch aren't."""
    made_up = """
import re
from re import match, search as find
from clarity_chat import models
LINES = re.compile(r"^name: .*$", re.MULTILINE)
re.search(r"^[0-9a-f]{4}$", value)
re.search(r"\\A[0-9a-f]{4}$", value)
re.search(r"done$", value)
models.WHOLE.match(value)
match(r"^[0-9a-f]{4}$", value)
find(r"^[0-9a-f]{4}$", value)
LINES.search(value)
re.search(r"^[0-9a-f]{4}$", value, flags=re.M)
re.search(r"(?m)^[0-9a-f]{4}$", value)
models.WHOLE.fullmatch(value)
"""
    whole = 'import re\nWHOLE = re.compile(r"^[0-9a-f]{4}$")\n'
    assert matched_to_a_line_end({"made_up.py": made_up, "models.py": whole}) == [
        "made_up.py:6",
        "made_up.py:7",
        "made_up.py:9",
        "made_up.py:10",
        "made_up.py:11",
    ]
