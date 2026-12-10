"""Generated sequences of page actions in a real browser, with the thread checked after every
step.

Each browser test walks one path a person takes through the page. Here Hypothesis picks the
path: send a message, stop a reply while it streams, regenerate, reload (with a reply being
written or not), open Settings and change a setting or not, open Details on a reply, and start
a new chat and go back to an earlier one through the Chats drawer, in any order. After every
step it checks two things: the page logged no error, and the thread on screen is the server's
own thread, turn by turn, with each turn's text and each reply's count of replies. That is
where a redraw bug shows: a page that applies an answer to the wrong reply, drops a reply
after a redraw, or loses a count after a reload.

It's a trial. It stays if it catches a page fault the browser tests miss, or finds a real one
in a long run; otherwise it goes. It covers only the actions above: not attachments,
documents, edits, marks, steering, sweeps or a second tab. A run in which a rule never ran
fails, since it checked less than it says.

Run it with `uv run pytest -m pagefuzz` (needs `uv sync --group browser`, and Chrome on the
Mac). Each sequence starts on a reloaded page in a new chat. By default it runs 30 sequences
of up to 11 actions with a fixed seed. test_page_fuzz_coverage checks, against a model of the
page, that this runs every rule.
The long run, `--hypothesis-profile=pagefuzz-long`, runs 100 sequences of up to 29 actions
from a fresh seed. Hypothesis keeps its failing sequences in clarity-pagefuzz under that
run's temporary folder, and the next long run with the same folder tries them first.

A failure prints the shortest sequence that breaks a check: make it a named browser test,
committed red before its fix.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from clarity_chat.profiles import CALL_ID
from tests.test_browser import chat_on, clarity, say, until  # noqa: F401 (clarity: a fixture)

pytestmark = pytest.mark.pagefuzz


def runs() -> settings:
    """The long run's profile when it's loaded, and the short run's otherwise. Both are in
    conftest.py; the size comes only from them."""
    long = settings.get_current_profile_name() == "pagefuzz-long"
    return settings.get_profile("pagefuzz-long" if long else "pagefuzz")


# Made-up messages; one has markup and an ampersand, which the page must show as text.
MESSAGES = ("Hi", "Two short words", "Is <b>this</b> bold & plain?", "Again, please.")
# Each differs from the long profile's value: temperature 0.6, top_p 0.95.
CHANGES = (("temperature", "0.3"), ("temperature", "1.2"), ("top_p", "0.8"))
# A held reply stops after its first piece, "H": text arrived, so a Stop keeps a reply.
HELD = "Held part way, then stopped."
# The rules, each counted when it runs: a run that never ran one fails, as it checked less.
RULES = (
    "send",
    "stop_while_sending",
    "regenerate",
    "stop_while_regenerating",
    "reload",
    "settings",
    "details",
    "start_a_new_chat",
    "switch_back",
)
fired: Counter[str] = Counter()

# The thread's rows on screen: [turn ID, role, text, count]. A reply with controls always
# has a Replies button on the last reply, and on an earlier one when it has more than one
# reply; the button shows the count only when it's more than 1. A last reply without the
# button shows as such, not as a count of 1. A reply without controls (no call ID) has no
# count.
SCREEN = """() => [...document.querySelectorAll("#thread li.turn[data-turn]")].map((li) => {
  const user = li.classList.contains("user");
  const button = li.querySelector(":scope > .tb [data-action=replies]");
  const count = button
    ? Number(button.querySelector(".n")?.textContent ?? 1)
    : li.classList.contains("last") ? "no Replies button" : 1;
  return [
    li.dataset.turn,
    user ? "user" : "assistant",
    li.querySelector(":scope > .msg")?.textContent ?? null,
    user || !li.dataset.call ? null : count,
  ];
})"""


def server_rows(state: dict[str, Any], forks: list[dict[str, Any]]) -> list[list[Any]]:
    """The rows the screen should show, from the server's /state and /branches: a reply's
    count is the number of replies at its fork, 1 where there's no fork. It follows
    `web.versions`, which gives the page its counts; a change there changes this."""
    options = {fork["at"]: [o["turn_id"] for o in fork["options"]] for fork in forks}
    rows, parent = [], None
    for turn in state["turns"]:
        count = None
        if turn["role"] == "assistant" and CALL_ID.fullmatch(turn["call_id"] or ""):
            at = options.get(parent, [])
            count = len(at) if turn["turn_id"] in at else 1
        rows.append([turn["turn_id"], turn["role"], turn["text"], count])
        parent = turn["turn_id"]
    return rows


def last_reply(state: dict[str, Any]) -> bool:
    """The last turn is a reply with controls, so it has Regenerate."""
    turns = state["turns"]
    return bool(turns) and bool(CALL_ID.fullmatch(turns[-1]["call_id"] or ""))


class PageMachine(RuleBasedStateMachine):
    """One page on the fake backend. `state` is the server's /state when the last step's
    checks passed; the rules' preconditions read it."""

    def __init__(self, page, backend, errors: list[str]) -> None:
        super().__init__()
        self.page, self.backend, self.errors = page, backend, errors
        self.state: dict[str, Any] = {}
        self.expected: list[list[Any]] = []
        self.chats: list[str] = []  # log IDs of this sequence's chats that have a message
        self.sent = 0
        self.checked = False  # the last step's checks passed

    # --- helpers

    def step(self, rule: str) -> None:
        """A rule starts: counted, and not yet checked."""
        fired[rule] += 1
        self.checked = False

    def command(self, name: str) -> dict[str, Any]:
        answer = self.page.evaluate("(name) => clarity.command(name)", name)
        assert "result" in answer, answer
        return answer["result"]

    def idle(self, what: str = "the command ended") -> None:
        until(self.page, lambda: self.command("state")["running"] is None, 30, what)

    def ran(self, head: str | None, what: str) -> None:
        """The command the step started has ended: the server is idle on a new head."""

        def ended() -> bool:
            state = self.command("state")
            return state["running"] is None and state["head"] != head

        until(self.page, ended, 30, what)

    def next_reply(self, text: str | None = None) -> None:
        self.sent += 1
        self.backend.replies = [text or f" Reply {self.sent}."]

    def hold(self) -> threading.Event:
        """The next reply holds after its first piece until the event is set, or a cancel."""
        gate = threading.Event()
        self.backend.gate = gate
        return gate

    def new_chat(self) -> None:
        before = self.command("state")["conversation_id"]
        self.page.click("#clarity-button")
        self.page.click("#new-chat")

        def started() -> bool:
            state = self.command("state")
            return state["running"] is None and state["conversation_id"] not in (None, before)

        until(self.page, started, 30, "a new chat")

    def stop_when_writing(self) -> None:
        self.page.wait_for_selector("#writing:has-text('H')")
        self.page.click("#stop")
        self.idle("the stopped reply ended")

    def close_panel(self) -> None:
        self.page.click("#panel [data-action=panel-close]")
        self.page.wait_for_selector("#panel", state="hidden")

    # --- the start of each sequence

    @initialize()
    def start(self) -> None:
        """A reloaded page in a new chat, with no reply held: a sequence before this one,
        even one that failed, leaves nothing behind. Errors are cleared before the reload, so
        one the page logs while it loads fails this sequence."""
        self.checked = False
        self.idle()
        self.backend.gate, self.backend.piece_delay, self.backend.fail_with = None, 0.0, None
        self.errors.clear()
        self.page.reload()
        self.page.wait_for_selector("body[data-page=ready]")
        self.new_chat()
        self.state = self.command("state")

    def teardown(self) -> None:
        """An error logged after the last step's checks fails this sequence, not the next.
        Hypothesis runs this after a failed step too: then the step's own failure stands."""
        if self.checked:
            assert not self.errors, f"errors after the last step: {self.errors}"

    # --- the rules

    @rule(text=st.sampled_from(MESSAGES))
    def send(self, text: str) -> None:
        self.step("send")
        self.next_reply()
        head = self.state["head"]
        say(self.page, text)
        self.ran(head, "the reply was written")

    @rule(text=st.sampled_from(MESSAGES))
    def stop_while_sending(self, text: str) -> None:
        self.step("stop_while_sending")
        self.next_reply(HELD)
        gate = self.hold()
        try:
            say(self.page, text)
            self.stop_when_writing()
        finally:
            gate.set()

    @precondition(lambda self: last_reply(self.state))
    @rule()
    def regenerate(self) -> None:
        self.step("regenerate")
        self.next_reply()
        head = self.state["head"]
        self.page.click(".reply.last [data-action=regen]")
        self.ran(head, "the new reply was written")

    @precondition(lambda self: last_reply(self.state))
    @rule()
    def stop_while_regenerating(self) -> None:
        self.step("stop_while_regenerating")
        self.next_reply(HELD)
        gate = self.hold()
        try:
            self.page.click(".reply.last [data-action=regen]")
            self.stop_when_writing()
        finally:
            gate.set()

    @rule(mid_reply=st.booleans(), text=st.sampled_from(MESSAGES))
    def reload(self, mid_reply: bool, text: str) -> None:
        self.step("reload")
        if not mid_reply:
            self.page.reload()
            self.page.wait_for_selector("body[data-page=ready]")
            return
        self.next_reply(HELD)
        gate = self.hold()
        try:
            say(self.page, text)
            self.page.wait_for_selector("#writing:has-text('H')")
            self.page.reload()
            self.page.wait_for_selector("body[data-page=ready]")
        finally:
            gate.set()  # the reply goes on to its end, and the reloaded page follows it
        self.idle("the reply ended after the reload")

    @rule(change=st.none() | st.sampled_from(CHANGES))
    def settings(self, change: tuple[str, str] | None) -> None:
        self.step("settings")
        self.page.click("#composer-row [data-action=settings]")
        self.page.wait_for_selector("#panel:not([hidden]) [data-setting=temperature]")
        if change is not None:
            name, value = change
            self.page.fill(f"#set-{name}", value)
            self.page.press(f"#set-{name}", "Enter")
            until(
                self.page,
                lambda: self.command("settings")["settings"][name]["value"] == float(value),
                10,
                f"{name} set to {value}",
            )
        self.close_panel()

    @precondition(lambda self: any(row[3] is not None for row in self.expected))
    @rule(which=st.integers(0, 3))
    def details(self, which: int) -> None:
        self.step("details")
        replies = [row[0] for row in self.expected if row[3] is not None]  # with controls
        turn = replies[which % len(replies)]
        # An earlier reply's Details shows on hover: force skips the wait for it to show.
        self.page.click(f"#thread li[data-turn='{turn}'] [data-action=details]", force=True)
        self.page.wait_for_selector("#panel:not([hidden]) .sec")
        self.close_panel()

    @precondition(lambda self: any(turn["role"] == "user" for turn in self.state["turns"]))
    @rule()
    def start_a_new_chat(self) -> None:
        self.step("start_a_new_chat")
        if self.state["log_id"] not in self.chats:
            self.chats.append(self.state["log_id"])
        self.new_chat()

    @precondition(lambda self: any(chat != self.state["log_id"] for chat in self.chats))
    @rule(which=st.integers(0, 3))
    def switch_back(self, which: int) -> None:
        self.step("switch_back")
        others = [chat for chat in self.chats if chat != self.state["log_id"]]
        log_id = others[which % len(others)]
        self.page.click("#chats-handle")
        self.page.wait_for_selector("#drawer:not([hidden]) .crow")
        self.page.click(f"#drawer [data-resume='{log_id}']")
        self.page.wait_for_selector("#drawer", state="hidden")

        def resumed() -> bool:
            state = self.command("state")
            return state["running"] is None and state["log_id"] == log_id

        until(self.page, resumed, 30, f"chat {log_id} resumed")

    # --- the checks, after every step. Hypothesis runs invariants in name order, so the
    # thread's check, which waits for the page to settle, runs before the console's.

    @invariant()
    def matches_the_server(self) -> None:
        """The thread on screen is the server's: the same turns, text and reply counts, once
        the server is idle and the page has had up to 10 s to redraw."""

        def same() -> bool:
            self.state = self.command("state")
            if self.state["running"] is not None:
                return False
            self.expected = server_rows(self.state, self.command("branches")["forks"])
            return self.page.evaluate(SCREEN) == self.expected

        try:
            until(self.page, same, 10, "the thread on screen matches the server's")
        except AssertionError:
            pass  # the assert below shows the difference
        assert self.page.evaluate(SCREEN) == self.expected

    @invariant()
    def no_console_error(self) -> None:
        assert self.errors == []
        self.checked = True  # the last check, in name order


def test_page_actions_in_any_order_keep_the_thread_true(clarity, page):  # noqa: F811
    _, redirect, backend = clarity
    errors: list[str] = []

    def logged(message) -> None:
        if message.type == "error":
            errors.append(message.text)

    page.on("console", logged)
    page.on("pageerror", lambda error: errors.append(str(error)))
    chat_on(page, redirect, "long")
    fired.clear()

    class Run(PageMachine):  # Hypothesis makes each machine with no arguments
        def __init__(self) -> None:
            super().__init__(page, backend, errors)

    run_state_machine_as_test(Run, settings=runs())
    never = [name for name in RULES if not fired[name]]
    assert not never, f"rules that never ran: {never}"
