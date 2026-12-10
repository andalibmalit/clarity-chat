"""The page-fuzz test's own workings, offline: does its default run's fixed seed run every
rule, and does each sequence keep the console errors that belong to it?

The page-fuzz tier (`pytest -m pagefuzz`, in test_browser_fuzz.py) fails when a rule never
ran. Hypothesis turns a random set of rules off in each sequence, and the rules have
preconditions, so a run that's too short misses some. Its default run has a fixed seed, so
whether it runs every rule is fixed too, and this file checks it without a browser: it runs
the real test function against a model page, a small in-memory thread that answers the
test's commands and acts on its clicks. A change to the rules, or to the default run's size,
that leaves a rule out fails here before the tier runs.

The model follows the page only as far as the rules' preconditions need: a reply, Stopped or
not, has a call ID, and a chat has a log ID from its first message.
"""

from __future__ import annotations

import inspect
import itertools
import types
from pathlib import Path
from typing import Any

import pytest
from hypothesis.stateful import RULE_MARKER

from tests import test_browser_fuzz as fuzz

ids = itertools.count(1)


class Thread:
    """The server's side: chats, each a tree of turns and the path on screen."""

    def __init__(self) -> None:
        self.chats: dict[str, tuple[list[dict], list[dict], str]] = {}
        self.settings = {"temperature": 0.6, "top_p": 0.95}
        self.new()

    def new(self) -> None:
        self.conversation_id = f"conversation-{next(ids)}"
        self.turns: list[dict[str, Any]] = []
        self.path: list[dict[str, Any]] = []
        self.log_id: str | None = None

    def keep(self) -> None:
        if self.log_id:
            self.chats[self.log_id] = (self.turns, self.path, self.conversation_id)

    def resume(self, log_id: str) -> None:
        self.keep()
        self.turns, self.path, self.conversation_id = self.chats[log_id]
        self.log_id = log_id

    def add(self, role: str, parent: str | None) -> dict[str, Any]:
        call_id = f"call-{next(ids):012x}" if role == "assistant" else None
        turn = {"turn_id": f"t{next(ids)}", "role": role, "text": "x", "call_id": call_id}
        self.turns.append({**turn, "parent": parent})
        return turn

    def send(self) -> None:
        self.log_id = self.log_id or f"log-{next(ids)}"
        user = self.add("user", self.path[-1]["turn_id"] if self.path else None)
        self.path += [user, self.add("assistant", user["turn_id"])]
        self.keep()

    def regenerate(self) -> None:
        self.path[-1] = self.add("assistant", self.path[-2]["turn_id"])
        self.keep()

    def state(self) -> dict[str, Any]:
        head = self.path[-1]["turn_id"] if self.path else None
        return {
            "running": None,
            "head": head,
            "conversation_id": self.conversation_id,
            "log_id": self.log_id,
            "turns": self.path,
        }

    def forks(self) -> list[dict[str, Any]]:
        children: dict[str | None, list[str]] = {}
        for turn in self.turns:
            children.setdefault(turn["parent"], []).append(turn["turn_id"])
        return [
            {"at": at, "options": [{"turn_id": t} for t in options]}
            for at, options in children.items()
            if len(options) > 1
        ]


class ModelPage:
    """The few Playwright calls the test makes. The screen is always the server's thread,
    so the thread's check passes; only which rules run is under test."""

    def __init__(self) -> None:
        self.thread = Thread()
        self.context = types.SimpleNamespace(browser=None)
        self.listeners: dict[str, list] = {}

    def on(self, event: str, listener) -> None:
        self.listeners.setdefault(event, []).append(listener)

    def goto(self, url: str) -> None:
        pass

    def reload(self) -> None:
        pass

    def wait_for_selector(self, selector: str, **_: Any) -> None:
        pass

    def wait_for_timeout(self, ms: float) -> None:
        pass

    def get_attribute(self, selector: str, name: str) -> str:
        return "long"  # the model has one profile, so a pick starts it

    def press(self, selector: str, key: str) -> None:
        pass

    def fill(self, selector: str, value: str) -> None:
        if selector.startswith("#set-"):
            self.thread.settings[selector.removeprefix("#set-")] = float(value)

    def click(self, selector: str, force: bool = False) -> None:
        if selector == "#send":
            self.thread.send()
        elif "[data-action=regen]" in selector:
            self.thread.regenerate()
        elif selector == "#new-chat":
            self.thread.keep()
            self.thread.new()
        elif "[data-resume=" in selector:
            self.thread.resume(selector.split("'")[1])

    def evaluate(self, script: str, name: str = "") -> Any:
        if script == fuzz.SCREEN:
            return fuzz.server_rows(self.thread.state(), self.thread.forks())
        results = {
            "state": self.thread.state,
            "branches": lambda: {"forks": self.thread.forks()},
            "settings": lambda: {
                "settings": {k: {"value": v} for k, v in self.thread.settings.items()}
            },
        }
        return {"result": results[name]()}


class ErrorOnLoad(ModelPage):
    """A page that logs a console error each time it loads."""

    def reload(self) -> None:
        for listener in self.listeners.get("console", []):
            listener(types.SimpleNamespace(type="error", text="The thread failed to draw"))


class ErrorOnSend(ModelPage):
    """A page that logs a console error each time a message is sent."""

    def click(self, selector: str, force: bool = False) -> None:
        super().click(selector, force)
        if selector == "#send":
            for listener in self.listeners.get("console", []):
                listener(types.SimpleNamespace(type="error", text="The send failed"))


def fake_backend() -> types.SimpleNamespace:
    return types.SimpleNamespace(replies=[], gate=None, piece_delay=0.0, fail_with=None)


def run(page: ModelPage) -> None:
    fuzz.test_page_actions_in_any_order_keep_the_thread_true(
        ("", Path("/redirect.html"), fake_backend()), page
    )


def test_the_default_page_fuzz_run_runs_every_rule():
    """Its fixed seed, at the default profile's size, runs each rule the machine has at least
    once on the model page. Checked here as well as by the test itself, so the check can't go
    with a change to that test."""
    assert fuzz.runs().derandomize, "the default run's seed isn't fixed"
    rules = {name for name, f in inspect.getmembers(fuzz.PageMachine) if hasattr(f, RULE_MARKER)}
    assert rules == set(fuzz.RULES), "each rule is in RULES, and counted"
    run(ModelPage())
    assert [name for name in fuzz.RULES if not fuzz.fired[name]] == []


def test_an_error_while_a_sequence_starts_is_that_sequence_s():
    """Each sequence starts by reloading the page. An error logged while it loads stays for
    the sequence's console check; only errors from before the reload are cleared."""
    page, errors = ErrorOnLoad(), ["from the sequence before"]
    page.on("console", lambda message: errors.append(message.text))
    fuzz.PageMachine(page, fake_backend(), errors).start()
    assert errors == ["The thread failed to draw"]


def test_an_error_after_a_sequence_s_last_check_fails_that_sequence():
    """An error logged after the last step's checks, by a late redraw say, fails the
    sequence at its end, not the next one at its start."""
    errors: list[str] = []
    machine = fuzz.PageMachine(ModelPage(), fake_backend(), errors)
    machine.no_console_error()  # the last step's checks pass
    errors.append("a late redraw failed")
    with pytest.raises(AssertionError, match="a late redraw failed"):
        machine.teardown()


def test_a_step_s_console_error_is_reported_by_its_own_check():
    """The step's console check reports the error, not the end-of-sequence check, which
    Hypothesis also runs after a failure: the report names the check that failed."""
    with pytest.raises(AssertionError) as failure:
        run(ErrorOnSend())
    assert "errors after the last step" not in str(failure.value)
    assert "The send failed" in str(failure.value)
