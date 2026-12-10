"""A test waits on a condition, not for a fixed time.

A fixed pause (`page.wait_for_timeout`, `time.sleep`, `asyncio.sleep`, or `.wait` on a
`threading.Event()` made for it, which nothing sets) is too short on a slow machine and wasted
time on a fast one. Its one honest use is to show that nothing happens: a late answer doesn't
redraw, a second read doesn't start. A pause that does that says so in a comment on one of the
call's lines. An empty comment, or one for a tool, isn't a reason. The test sees whether the
comment is there, not whether it is true. KEPT lists the pauses that had no such comment when
this test was written: it may only shrink. The tests are parsed, so a pause inside a string (a
made-up slow program's source) isn't a pause.
"""

from __future__ import annotations

import ast
import io
import tokenize
from collections import Counter

from tests.conftest import REPO

TOOL_COMMENTS = ("noqa", "type:", "ty:", "pyright:", "fmt:", "pragma")

# (file, call) for each unexplained pause, as it reads in the file; a call written twice is
# listed twice.
KEPT = [
    ("tests/fakes.py", "time.sleep(self.piece_delay)"),
    ("tests/test_browser.py", "second.wait_for_timeout(4000)"),
    ("tests/test_browser.py", "page.wait_for_timeout(6000)"),
    ("tests/test_browser.py", "time.sleep(0.6)"),
    ("tests/test_browser.py", "time.sleep(seconds)"),
    ("tests/test_browser.py", "page.wait_for_timeout(50)"),
    ("tests/test_browser.py", "page.wait_for_timeout(50)"),
    ("tests/test_browser.py", "time.sleep(0.05)"),
    ("tests/test_browser.py", "threading.Event().wait(0.05)"),
    ("tests/test_browser_attach.py", "page.wait_for_timeout(500)"),
    ("tests/test_browser_attach.py", "threading.Event().wait(0.05)"),
    ("tests/test_browser_attach_sheet_edges.py", "page.wait_for_timeout(100)"),
    ("tests/test_browser_controls_respond.py", "page.wait_for_timeout(100)"),
    ("tests/test_browser_controls_respond.py", "page.wait_for_timeout(100)"),
    ("tests/test_browser_inspect.py", "page.wait_for_timeout(1500)"),
    ("tests/test_browser_inspect.py", "page.wait_for_timeout(1000)"),
    ("tests/test_browser_inspect.py", "page.wait_for_timeout(2000)"),
    ("tests/test_browser_inspect.py", "page.wait_for_timeout(1000)"),
    ("tests/test_browser_inspect.py", "time.sleep(0.1)"),
    ("tests/test_browser_inspect_export.py", "page.wait_for_timeout(2000)"),
    ("tests/test_browser_inspect_export.py", "page.wait_for_timeout(1500)"),
    ("tests/test_browser_inspect_export.py", "page.wait_for_timeout(2000)"),
    ("tests/test_browser_pairs.py", "time.sleep(0.05)"),
    ("tests/test_browser_picker.py", "page.wait_for_timeout(50)"),
    ("tests/test_browser_settings_context.py", "time.sleep(seconds)"),
    ("tests/test_browser_strengths.py", "threading.Event().wait(0.05)"),
    ("tests/test_commands_attach.py", "time.sleep(0.01)"),
    ("tests/test_documents_extract.py", "threading.Event().wait(0.01)"),
    ("tests/test_json_chat.py", "time.sleep(0.01)"),
    ("tests/test_json_chat.py", "time.sleep(0.01)"),
    ("tests/test_json_chat.py", "threading.Event().wait(0.4)"),
    ("tests/test_measure.py", "time.sleep(0.5)"),
    ("tests/test_qa_browser_session.py", "time.sleep(self.world.goto_s)"),
    ("tests/test_qa_browser_session.py", "time.sleep(ms / 1000)"),
    ("tests/test_qa_browser_session.py", "time.sleep(0.1)"),
    ("tests/test_qa_browser_session.py", "time.sleep(0.2)"),
    ("tests/test_web.py", "asyncio.sleep(0.1)"),
    ("tests/test_web.py", "asyncio.sleep(0.1)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.05)"),
    ("tests/test_web.py", "threading.Event().wait(0.02)"),
    ("tests/test_web.py", "threading.Event().wait(0.02)"),
    ("tests/test_web.py", "threading.Event().wait(0.02)"),
    ("tests/test_web_pairs.py", "time.sleep(self.pace)"),
    ("tests/test_web_pairs.py", "time.sleep(0.05)"),
    ("tests/test_web_settings_context.py", "time.sleep(1.0)"),
    ("tests/test_web_shell.py", "threading.Event().wait(0.05)"),
]


def is_new_event(node: ast.expr) -> bool:
    """`threading.Event()` or `Event()`: an event that nothing else holds, so nothing sets it."""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr == "Event" and isinstance(f.value, ast.Name) and f.value.id == "threading"
    return isinstance(f, ast.Name) and f.id == "Event"


def is_pause(call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Attribute):
        if f.attr == "wait_for_timeout":
            return True
        if f.attr == "wait" and is_new_event(f.value):  # threading.Event().wait(N)
            return True
        return (
            f.attr == "sleep"
            and isinstance(f.value, ast.Name)
            and f.value.id in ("time", "asyncio")
        )
    return isinstance(f, ast.Name) and f.id == "sleep"  # from time import sleep


def pauses(source: str) -> list[tuple[int, str, bool]]:
    """Each pause in `source`: (line, call, whether a comment of its own on its lines gives a
    reason)."""
    reasons = {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and (text := token.string.lstrip("# "))
        and not text.startswith(TOOL_COMMENTS)
    }
    return sorted(
        (
            node.lineno,
            " ".join((ast.get_source_segment(source, node) or "").split()),
            bool(reasons & set(range(node.lineno, (node.end_lineno or node.lineno) + 1))),
        )
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and is_pause(node)
    )


def unexplained(source: str) -> list[tuple[int, str]]:
    """Each pause in `source` with no reason: (line, call)."""
    return [(line, call) for line, call, explained in pauses(source) if not explained]


def test_a_pause_counts_only_as_a_call_and_only_without_a_reason():
    source = (
        "import asyncio, threading, time\n"
        "from threading import Event\n"
        "from time import sleep\n"
        "async def f(page):\n"
        '    code = "import time; time.sleep(60)"  # a slow program\'s text, not a pause\n'
        "    page.wait_for_timeout(500)  # shows nothing happens: no second read\n"
        "    page.wait_for_timeout(\n"
        "        500,  # a reason on any line of the call\n"
        "    )\n"
        "    time.sleep(0.1)\n"
        "    sleep(0.1)  # noqa: E501\n"
        "    await asyncio.sleep(0.1)\n"
        "    threading.Event().wait(0.1)\n"
        "    Event().wait(0.1)\n"
        "    gate = threading.Event()\n"
        "    gate.wait(10)\n"
        "    time.sleep(0.2)  #\n"
        "    time.sleep(0.3)  # pyright: ignore\n"
    )
    assert unexplained(source) == [
        (10, "time.sleep(0.1)"),
        (11, "sleep(0.1)"),
        (12, "asyncio.sleep(0.1)"),
        (13, "threading.Event().wait(0.1)"),
        (14, "Event().wait(0.1)"),
        (17, "time.sleep(0.2)"),
        (18, "time.sleep(0.3)"),
    ]


def test_no_new_fixed_pause_without_a_reason():
    found: Counter[tuple[str, str]] = Counter()
    where: dict[tuple[str, str], list[int]] = {}
    seen = 0
    for path in sorted((REPO / "tests").rglob("*.py")):
        name = path.relative_to(REPO).as_posix()
        for line, call, explained in pauses(path.read_text(encoding="utf-8")):
            seen += 1
            if not explained:
                found[name, call] += 1
                where.setdefault((name, call), []).append(line)
    assert seen > 0, "The scan found no pause at all, so it isn't reading the tests."
    kept = Counter(KEPT)
    new = [
        f"{name}:{', '.join(map(str, where[name, call]))}: {call}" for name, call in found - kept
    ]
    gone = [f"{name}: {call}" for name, call in kept - found]
    assert new == [], (
        "A fixed pause with no reason. Wait on the condition instead (an element, an event, "
        "a request). A pause can only show that nothing happens; if that's its job, say so in "
        "a comment on one of the call's lines:\n" + "\n".join(new)
    )
    assert gone == [], (
        "KEPT lists a pause that is gone or now has its reason: take it off the list.\n"
        + "\n".join(gone)
    )
