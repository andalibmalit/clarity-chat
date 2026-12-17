"""The page in a real browser: the secret, the reload, the live tab, a page on another port,
and a reply joined after a reload mid-reply; the shell's flows.

Run with `uv run pytest -m browser` (needs `uv sync --group browser`; on the Mac it drives
the installed Chrome, on CI Playwright's Chromium). The server is uvicorn on a free port with
the fake backend; nothing reaches a model.
"""

from __future__ import annotations

import dataclasses
import html
import http.server
import re
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from clarity_chat import commands, profiles, web
from clarity_chat.session import Session
from tests.conftest import TEXT_PROFILE
from tests.fakes import FakeBackend
from tests.test_web_shell import OTHER_MODEL

pytestmark = pytest.mark.browser


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def clarity(fetched_root, tiny_tokenizer):
    """Clarity served by `web.serve` on a free port: (origin, the redirect file, backend)."""
    long = TEXT_PROFILE.replace("max_tokens = 16", "max_tokens = 200")
    (fetched_root / "profiles" / "long.toml").write_text(long, encoding="utf-8")
    with (fetched_root / "models.toml").open("a", encoding="utf-8") as f:  # one not fetched
        f.write(OTHER_MODEL)
    far = TEXT_PROFILE.replace('model = "tiny"', 'model = "other"')
    (fetched_root / "profiles" / "far.toml").write_text(far, encoding="utf-8")
    backend = FakeBackend([], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    profiles.set_hint_folder(fetched_root)  # as `clarity ui`'s run_command sets it
    try:
        for origin, redirect in served(fetched_root, session):
            yield origin, redirect, backend
    finally:
        profiles.set_hint_folder(None)


def served(root: Path, session: Session):
    """`web.serve` on a free port for `session`, until the test ends: (origin, the redirect
    file)."""
    port, opened, servers = free_port(), [], []
    thread = threading.Thread(
        target=web.serve,
        kwargs={
            "root": root,
            "port": port,
            "session_factory": lambda: session,
            "opener": opened.append,
            "on_ready": servers.append,
            "write": lambda text: None,
            "read_lines": False,
        },
        daemon=True,
    )
    thread.start()
    for _ in range(200):
        if servers and servers[0].started:
            break
        threading.Event().wait(0.05)
    yield f"http://127.0.0.1:{port}", opened[0]
    servers[0].should_exit = True
    thread.join(10)


def open_clarity(page, redirect: Path) -> None:
    go_to(page, redirect)
    page.wait_for_selector("body[data-page=ready]")


def go_to(page, redirect: Path) -> None:
    """Open the redirect file, without waiting for the page to be ready."""
    browser = page.context.browser
    if browser is not None and browser.browser_type.name == "webkit":
        # Playwright's WebKit driver asserts in _WKPage._onTargetCreated on the redirect
        # file's file:// to http:// hop and stops, taking every later test with it (CI
        # 43754075636 on Linux, 43756769126 on macOS): Playwright's bug, not the page's. So
        # WebKit opens the page by the link the file holds. The redirect file stays tested in
        # Chrome and Firefox, and the job summary says so.
        link = re.search(r'url=([^"]+)"', redirect.read_text(encoding="utf-8"))
        assert link is not None, redirect
        page.goto(html.unescape(link[1]))
    else:
        page.goto(redirect.as_uri())


def test_the_link_opens_the_page_and_leaves_the_address_bar(clarity, page):
    origin, redirect, _ = clarity
    open_clarity(page, redirect)
    assert page.url == f"{origin}/" and "key=" not in page.url
    assert page.is_visible("#app")
    assert not redirect.exists()  # gone at the first request with the secret


def test_a_reload_keeps_working(clarity, page):
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.reload()
    page.wait_for_selector("body[data-page=ready]")


def test_a_tab_without_the_secret_is_told_where_the_link_is(clarity, context):
    origin, _, _ = clarity
    page = context.new_page()
    page.goto(f"{origin}/")
    page.wait_for_selector("body[data-page=no-key]")
    assert page.text_content("[data-for=no-key] p") == (
        "Open Clarity from the window where you started it: press Enter there."
    )


def test_a_secret_from_an_earlier_start_is_cleared(clarity, page):
    origin, _, _ = clarity
    page.goto(f"{origin}/#key=from-an-earlier-start")
    page.wait_for_selector("body[data-page=no-key]")
    assert page.evaluate("sessionStorage.getItem('clarity-key')") is None


def test_a_page_on_another_port_can_neither_read_nor_act(clarity, page, tmp_path):
    origin, redirect, _ = clarity
    chat_on(page, redirect)  # Clarity is running, with a chat and its secret in that tab
    turns = len(page.evaluate("clarity.command('state')")["result"]["turns"])
    attacker = tmp_path / "attack.html"
    attacker.write_text(
        f"""<!doctype html><script>
        const say = JSON.stringify({{command: "say", args: "hi", tab: "x"}});
        const tries = [
          fetch("{origin}/view/thread", {{headers: {{Authorization: "Bearer guess"}}}}),
          fetch("{origin}/command", {{method: "POST", headers: {{"Content-Type":
            "application/json"}}, body: say}}),
          fetch("{origin}/events?tab=x"),
        ];
        // A "simple" request needs no preflight: no-cors, text/plain. Its answer can't be
        // read (opaque), so what counts is that it did nothing (security review, 10).
        const simple = fetch("{origin}/command", {{method: "POST", mode: "no-cors",
          headers: {{"Content-Type": "text/plain"}}, body: say}}).catch(() => null);
        Promise.allSettled(tries.map(t => t.then(r => r.text()))).then(async results => {{
          await simple;
          document.title = results.map(r => r.status === "fulfilled" ? "READ:" + r.value
            : "blocked").join("|");
        }});
        </script>""",
        encoding="utf-8",
    )
    handler = lambda *a: http.server.SimpleHTTPRequestHandler(*a, directory=str(tmp_path))  # noqa: E731
    other = http.server.ThreadingHTTPServer(("127.0.0.1", free_port()), handler)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        evil = page.context.new_page()
        evil.goto(f"http://127.0.0.1:{other.server_address[1]}/attack.html")
        evil.wait_for_function("document.title.includes('|')")
        results = evil.title().split("|")
    finally:
        other.shutdown()
    # Nothing came back that a page could read: blocked by CORS, or refused without the secret.
    assert all(r == "blocked" or "Open Clarity from the window" in r for r in results), results
    # And nothing happened: the no-cors text/plain POST added no turn.
    assert len(page.evaluate("clarity.command('state')")["result"]["turns"]) == turns


def test_a_reply_reloaded_mid_way_joins_exactly_with_an_emoji(clarity, page, monkeypatch):
    import dataclasses

    from clarity_chat import commands

    _, redirect, backend = clarity
    open_clarity(page, redirect)
    page.evaluate("clarity.command('profile', 'long')")
    reply = " One 🙂 two 🙂🙂 three four five six seven eight nine ten"
    backend.replies, backend.piece_delay = [reply], 0.25
    # A function returning nothing, so evaluate doesn't wait for the command's promise.
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    # Part of the reply has arrived. "attached": the writing box shows only once a redraw
    # has read /state, and this reply was sent without one.
    page.wait_for_selector("#writing:has-text('two')", state="attached")
    # The reloaded page's /state answers late, so pieces are buffered meanwhile, some at
    # positions /state's reply_end already covers. Slowed in the server, not in a route
    # handler, whose time.sleep would hold every request the page makes.
    real = commands.COMMANDS["state"]

    def late(c, args, emit):
        time.sleep(0.6)
        return real.run(c, args, emit)

    monkeypatch.setitem(commands.COMMANDS, "state", dataclasses.replace(real, run=late))
    page.reload()  # mid-reply: the new page reads /state, then joins the stream
    page.wait_for_selector("body[data-last-call]", timeout=20_000)
    assert page.text_content("#writing") == reply


def test_trusted_types_let_only_swap_put_html_in_the_page(clarity, page):
    """The CSP's Trusted Types: swap() works through its policy; any other sink throws."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    swapped = page.evaluate(
        """() => clarity.view("thread").then(html => {
             clarity.swap(document.getElementById("writing"), html);
             return document.querySelector("#writing ol.thread") !== null;
           })"""
    )
    assert swapped is True
    refused = page.evaluate(
        """() => { try { document.body.innerHTML = "<b>x</b>"; return "allowed"; }
                   catch (e) { return e.name; } }"""
    )
    assert refused == "TypeError"


# --- the shell


def hold_start(backend, seconds: float) -> None:
    """Make the backend's model start take `seconds`, so the page shows it starting."""
    real = backend.start

    def slow(*args, **kwargs):
        time.sleep(seconds)
        return real(*args, **kwargs)

    backend.start = slow


def tab_key(page) -> str:
    """The key that moves the focus to the next button. WebKit on macOS, as Safari, skips
    buttons on Tab unless "Press Tab to highlight each item" is on; Option+Tab reaches them."""
    browser = page.context.browser
    webkit = browser is not None and browser.browser_type.name == "webkit"
    return "Alt+Tab" if webkit and sys.platform == "darwin" else "Tab"


def focused(page) -> str:
    return page.evaluate(
        "document.activeElement.id || document.activeElement.dataset.profile"
        " || document.activeElement.dataset.model"
    )


def picker_read(page) -> None:
    """Wait until the picker is open with its profiles read. If the read returns within 300 ms, the
    picker opens filled. A slower read opens it busy, with focus on the dialog, and the picker fills
    when the read returns."""
    page.wait_for_selector("#picker-menu:not([hidden]):not([aria-busy]):not(:has([aria-busy]))")


def pick(page, profile: str, model: str = "tiny") -> None:
    """Start `profile` from the open picker: its model on the first screen, then the
    profile on that model's screen (a model with one profile starts it at once)."""
    page.click(f"#picker-menu [data-model={model}]")
    if page.get_attribute(f"#picker-menu [data-model={model}]", "data-profile") is None:
        page.click(f"#picker-menu .pk-screen:not([hidden]) [data-profile={profile}]")


def test_with_no_profile_chosen_a_pick_starts_the_model(clarity, page):
    _, redirect, backend = clarity
    open_clarity(page, redirect)
    # The picker is open, focus on its first row, and the message box waits.
    assert page.is_visible("#picker-menu")
    assert page.text_content("#picker-menu .mhead") == "Choose a model to start"
    assert focused(page) == "far"  # the first model: a model of your own, before the test model
    assert page.is_disabled("#message") and page.is_disabled("#send")
    hold_start(backend, 1.5)
    pick(page, "text")
    # Starting, from the status events; you can type, and Send and the picker wait.
    page.wait_for_selector("#thread [role=status]")
    assert page.text_content("#thread [role=status]") == "Starting text…"
    assert page.get_attribute("#picker-button", "aria-disabled") == "true"
    assert page.text_content("#picker-waits") == "Waits until the model has started."
    assert page.is_enabled("#message")
    # Send waits with its reason (aria-disabled), reachable, as the picker does.
    assert page.get_attribute("#send", "aria-disabled") == "true"
    assert page.get_attribute("#send", "disabled") is None
    assert page.text_content("#send-waits") == "Waits until the model has started."
    # Ready.
    page.wait_for_selector("#thread .intro")
    assert page.text_content("#picker-button .nm") == "text · tiny"
    assert page.text_content("#title-text") == "New chat"
    assert page.is_enabled("#send") and focused(page) == "message"
    # In a chat the picker marks the chat's model and profile; Escape steps back and closes
    # it, and returns focus.
    page.click("#picker-button")
    picker_read(page)
    assert page.get_attribute("[data-model=tiny]", "aria-current") == "true"
    assert focused(page) == "tiny"
    page.keyboard.press("Enter")
    assert page.get_attribute("[data-profile=text]", "aria-current") == "true"
    assert focused(page) == "text"
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu") and focused(page) == "picker-button"


def test_a_start_on_a_model_that_isnt_here_says_so_as_a_notice(clarity, page, fetched_root):
    """Not "far didn't start": the row said the model isn't here, and the notice says how to
    fetch it."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    assert page.text_content("[data-model=other] .cnt") == "Starts far · not on this computer yet"
    pick(page, "far", model="other")
    page.wait_for_selector("#notice [role=status]")
    folder = profiles.shell_folder(fetched_root)  # the hint names the folder
    assert page.text_content("#notice [role=status]") == (
        "other isn't on this computer yet. In a new Terminal window, run: cd "
        f"{folder} && uv run clarity fetch other. Then try again."
    )
    assert page.query_selector("#notice [role=alert]") is None
    assert page.text_content("#picker-button .nm") == "Choose a model"
    assert page.is_disabled("#message")


def test_with_nothing_fetched_the_first_screen_says_so(clarity, page, fetched_root):
    _, redirect, _ = clarity
    (fetched_root / "models" / "tiny" / "tiny-bf16.gguf").unlink()
    open_clarity(page, redirect)
    assert page.text_content("#picker-none").startswith("No model is on this computer yet")


def test_a_start_warning_shows_whole(clarity, page):
    _, redirect, backend = clarity
    warning = (
        "The chat template never reads template_kwargs ['enable_thinkng'], so they change "
        "nothing. Check their names against the template text in the prompt."
    )
    backend.start_warnings = [warning]
    open_clarity(page, redirect)
    pick(page, "text")
    page.wait_for_selector("#thread .intro")
    assert page.text_content("#thread .problem") == f"! {warning}"


def test_the_picker_waits_while_a_reply_is_written(clarity, page):
    _, redirect, backend = clarity
    open_clarity(page, redirect)
    pick(page, "text")
    page.wait_for_selector("#thread .intro")
    backend.replies, backend.piece_delay = [" A slow reply, one piece at a time."], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#picker-button[aria-disabled=true]")
    assert page.text_content("#picker-waits") == "Waits until the reply is done."
    page.click("#picker-button", force=True)  # Playwright won't click aria-disabled otherwise
    assert page.is_hidden("#picker-menu")  # it waits: it doesn't open


def test_a_streamed_reply_shows_its_controls(clarity, page):
    """As the thread shows them once the reply is done: ⟨U+202E⟩, so it can't reorder the page."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")  # `text` stops at 16 tokens, before "gamma"
    backend.replies = [" Alpha\x1b beta\u202e gamma delta epsilon zeta eta theta."]
    backend.piece_delay = 0.15
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing:has-text('gamma')")
    assert page.text_content("#writing").startswith(" Alpha⟨U+001B⟩ beta⟨U+202E⟩ gamma")


def test_quit_shows_the_stopped_page(clarity, page):
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.keyboard.press("Escape")  # the first screen's picker
    page.click("#clarity-button")
    assert focused(page) == "new-chat"
    page.click("[data-action=quit]")
    page.wait_for_selector("body[data-page=stopped]")
    assert page.text_content("#stopped-plain") == "Clarity has stopped."
    assert page.is_hidden("#stopped-error")


def test_an_unexpected_error_shows_it_whole(clarity, page):
    _, redirect, backend = clarity
    open_clarity(page, redirect)
    page.evaluate("clarity.command('profile', 'text')")

    def boom():
        raise RuntimeError("made-up: out of memory")

    backend.on_call = boom
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("body[data-page=stopped]")
    assert page.text_content("#stopped-crash") == "Clarity stopped after an unexpected error."
    assert page.text_content("#stopped-error") == "RuntimeError: made-up: out of memory"
    # A reload keeps the error: load() shows a stopped /state's error whole, not the plain page,
    # which points at the terminal.
    page.reload()
    page.wait_for_selector("body[data-page=stopped]")
    assert page.is_visible("#stopped-error") and page.is_hidden("#stopped-plain")
    assert page.text_content("#stopped-error") == "RuntimeError: made-up: out of memory"


def test_about_shows_the_version_and_help_opens_the_docs_at_this_commit(clarity, page):
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    state = page.evaluate("clarity.command('state')")["result"]
    page.keyboard.press("Escape")
    page.click("#clarity-button")
    commit = state["clarity"]["commit"]
    docs = f"https://github.com/andalibmalit/clarity-chat/tree/{commit}/docs"
    assert page.get_attribute("#help", "href") == docs
    page.click("[data-action=about]")
    page.wait_for_selector("#about[open] dd")
    assert page.text_content("#about dd") == state["clarity"]["version"]
    assert commit in page.text_content("#about")
    page.keyboard.press("Escape")
    assert page.is_hidden("#about") and focused(page) == "clarity-button"


def test_a_second_tab_offers_use_it_here_and_takes_over(clarity, context):
    _, redirect, _ = clarity
    found = re.search(r'url=([^"]+)"', redirect.read_text(encoding="utf-8"))
    assert found
    link = found.group(1)
    first, second = context.new_page(), context.new_page()
    first.goto(link)
    first.wait_for_selector("body[data-page=ready]")
    second.goto(link)
    second.wait_for_selector("body[data-page=not-live]")
    assert second.text_content("[data-for=not-live] h1") == "Clarity is open in another tab."
    second.click("#use-here")
    second.wait_for_selector("body[data-page=ready]")
    first.wait_for_selector("body[data-page=not-live]")


# --- the thread


def chat_on(page, redirect, profile: str = "text") -> None:
    """Open Clarity and start a profile: `long` for replies longer than 16 tokens."""
    open_clarity(page, redirect)
    pick(page, profile)
    page.wait_for_selector("#thread .intro")


def say(page, text: str) -> None:
    page.fill("#message", text)
    page.click("#send")


def test_send_writes_and_stop_keeps_the_part_that_arrived(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.replies = [" One two three four five six seven eight nine ten eleven twelve."]
    backend.piece_delay = 0.3
    say(page, "Hi")
    # Writing, in a status region; Stop where Send was; the picker waits.
    page.wait_for_selector("#writing:has-text('two')")  # not wait_for_function: the CSP
    assert page.text_content("#writing-status") == "Writing…"
    assert page.is_visible("#stop") and page.is_hidden("#send")
    assert page.text_content("#stop-label") == "Stop"
    assert page.get_attribute("#picker-button", "aria-disabled") == "true"
    assert page.get_attribute("#writing", "aria-live") is None  # the reply isn't announced
    assert focused(page) == "message"  # sent from the box, focus stays there
    page.click("#stop")
    # The part that arrived is kept, and the facts line says who stopped it.
    page.wait_for_selector(".reply.last .facts")
    assert page.text_content(".reply.last .facts") == "stopped by you during the reply"
    state = page.evaluate("clarity.command('state')")["result"]
    assert page.text_content(".reply.last .msg") == state["turns"][-1]["text"]
    assert page.is_visible("#send") and page.is_hidden("#writing-box")
    assert page.get_attribute("#picker-button", "aria-disabled") is None
    assert page.evaluate("document.activeElement.closest('.reply.last .tb') !== null")
    # The status region stays in the page, empty, so the next "Writing…" is announced.
    assert page.evaluate("document.getElementById('writing-status').closest('[hidden]')") is None


def test_several_replies_say_which_is_being_written(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.replies = [" A first one, " * 5, " A second one, " * 5, " A third."]
    backend.piece_delay = 0.4
    page.evaluate("() => { clarity.command('regen', '3'); }")
    page.wait_for_selector("#writing-status:has-text('Writing reply 2 of 3')")
    assert page.text_content("#stop-label") == "Stop the rest"
    assert page.locator("#writing-dots span").count() == 3
    page.wait_for_selector("#stop", state="hidden", timeout=20_000)  # done: the page knew
    assert page.text_content(".reply.last [data-action=replies]") == "Replies 4"


def test_a_failed_message_comes_back_to_the_box(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.fail_with = "A made-up failure."
    say(page, "Hi there")
    page.wait_for_selector("#thread [data-failed]")
    assert page.text_content("#thread [data-failed] [role=alert]") == "! Failed: A made-up failure."
    assert page.is_visible("#thread [data-failed] [data-action=details]")
    assert page.input_value("#message") == "Hi there"
    # No Try again button: the message is back in the box to send again. (The hidden page
    # for a failed load says "Reload the page to try again.", which text= would match.)
    assert page.get_by_role("button", name="Try again").count() == 0


def test_a_failed_regenerate_offers_try_again(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=regen]")
    backend.fail_with = "A made-up failure."
    page.click(".reply.last [data-action=regen]")
    page.wait_for_selector("#notice [role=alert]")
    assert page.text_content("#notice [role=alert]") == "! Failed: A made-up failure."
    failed = page.get_attribute("#notice [data-call]", "data-call")  # the failed call's own
    record = page.evaluate(f"clarity.command('prompt', '{failed}')")["result"]["call"]
    assert record["error"] == "BackendError: A made-up failure."
    assert page.is_visible("#notice [data-action=details]")
    backend.fail_with = None
    page.click("#notice [data-action=regen]")
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 2')")


def test_when_the_server_stopped_start_the_model_again(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.stopped = True
    say(page, "Again")
    page.wait_for_selector("#thread [data-action=restart]")
    assert page.is_enabled("#send")  # no wait without a reason: Send fails with the sentence
    hold_start(backend, 1.5)
    page.click("#thread [data-action=restart]")
    page.wait_for_selector("#thread .starting")
    assert page.text_content("#thread .starting [role=status]") == "Starting text…"
    assert page.input_value("#message") == "Again"  # your text stays in the box
    page.wait_for_selector("#thread .starting", state="detached")
    page.click("#send")
    page.wait_for_selector(".reply.last .msg:has-text('ok')")


def test_a_message_that_doesnt_fit_stays_in_the_box(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend._n_ctx = 160
    say(page, "x" * 200)
    page.wait_for_selector("#thread [data-failed]")
    sentence = page.text_content("#thread [data-failed] [role=alert]")
    assert sentence.startswith("! The prompt is ") and "Failed" not in sentence
    assert page.input_value("#message") == "x" * 200


def test_stopped_before_any_text_says_so(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.cancel_after = 0
    say(page, "Hi")
    page.wait_for_selector("#thread [data-failed][role=status]")
    assert page.text_content("#thread [data-failed]") == "Stopped before the reply started."
    assert page.input_value("#message") == "Hi"


def test_a_stop_while_the_reply_waits_its_turn_stops_it(clarity, page, monkeypatch):
    """Stop shows as Send is pressed, before the server starts the reply: the reply waits
    its turn behind any command running. A Stop pressed then is kept, and the reply starts
    stopped."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    said = cancels(monkeypatch)
    gate, waits = waiting_its_turn(monkeypatch, "say")
    try:
        say(page, "Hi")
        until(page, waits.is_set, what="the reply waiting its turn")
        page.click("#stop")
        until(page, lambda: said, what="the Stop's cancel")
        assert said == [{"cancelled": True, "command": "say"}]
    finally:
        gate.set()
    page.wait_for_selector("#thread [data-failed][role=status]")
    assert page.text_content("#thread [data-failed]") == "Stopped before the reply started."
    assert page.input_value("#message") == "Hi"


def test_a_stop_that_lands_after_a_failed_reply_leaves_the_failure(clarity, page, monkeypatch):
    """The reply failed, and the Stop's cancel lands after: the failure stays above the
    message box, not replaced by a cancel that stopped nothing."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=regen]")
    gate, entered, shown = threading.Event(), threading.Event(), threading.Event()
    real = backend.complete

    def held(*args, **kwargs):
        entered.set()
        gate.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(backend, "complete", held)
    backend.fail_with = "A made-up failure."
    said = lands_once_ended(monkeypatch, before=gate.set, hold=shown)
    try:
        page.click(".reply.last [data-action=regen]")
        until(page, entered.is_set, what="the reply held")
        page.click("#stop")
        page.wait_for_selector("#notice [role=alert]", timeout=20_000)
    finally:
        gate.set()
        shown.set()  # the failure is drawn: the cancel answers now
    until(page, lambda: said, timeout=20, what="the Stop's cancel")
    assert said == [{"cancelled": False, "reason": "Nothing is running."}]
    settled(page)
    page.wait_for_timeout(500)  # the cancel's answer has reached the page
    assert page.inner_text("#notice").startswith("! Failed: A made-up failure.")


def test_a_second_press_of_stop_leaves_what_the_first_one_did(clarity, page, monkeypatch):
    """Stop pressed twice: the first press stops the reply before it starts, and the second
    lands after the end, stopping nothing. The page says what the first press did."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    said, ended = [], threading.Event()
    real = commands.COMMANDS["cancel"]

    def cancel(c, args, emit):
        if said:  # the second press: it reaches the server once the reply has ended
            ended.wait(30)
        answer = real.run(c, args, emit)
        said.append(answer)
        return answer

    monkeypatch.setitem(commands.COMMANDS, "cancel", dataclasses.replace(real, run=cancel))
    gate, waits = waiting_its_turn(monkeypatch, "say")
    try:
        say(page, "Hi")
        until(page, waits.is_set, what="the reply waiting its turn")
        page.click("#stop")
        until(page, lambda: said, what="the first press's cancel")
        page.click("#stop")
    finally:
        gate.set()
    try:
        page.wait_for_selector("#thread [data-failed][role=status]", timeout=20_000)
    finally:
        ended.set()
    until(page, lambda: len(said) == 2, timeout=20, what="the second press's cancel")
    assert said == [
        {"cancelled": True, "command": "say"},
        {"cancelled": False, "reason": "Nothing is running."},
    ]
    settled(page)
    page.wait_for_timeout(500)  # the second answer has reached the page
    assert page.text_content("#thread [data-failed]") == "Stopped before the reply started."


def test_edit_your_message_then_step_through_its_versions(clarity, page, context, browser_name):
    _, redirect, _ = clarity
    if browser_name == "chromium":
        context.grant_permissions(["clipboard-read", "clipboard-write"])  # none elsewhere
    chat_on(page, redirect)
    say(page, "Hi")
    page.click(".turn.user [data-action=edit]")
    assert page.input_value("#edit-text") == "Hi" and focused(page) == "edit-text"
    page.fill("#edit-text", "Hello")
    page.click("[data-edit] button[type=submit]")
    page.wait_for_selector(".msgbar .n")
    assert page.text_content(".msgbar .n [aria-hidden]") == "2 / 2"
    assert page.text_content(".msgbar .n .vh") == "Version 2 of 2"
    page.click(".reply.last [data-action=copy]")
    page.wait_for_selector(".reply.last .copied:has-text('Copied')")
    # WebKit refuses the test's own clipboard read ("NotAllowedError ... not allowed by the
    # user agent", CI 43757928341) and Playwright grants no clipboard permission there, so in
    # WebKit the check ends at "Copied"; Chrome and Firefox read the text back.
    if browser_name != "webkit":
        copied = page.evaluate("navigator.clipboard.readText()")
        assert copied == page.text_content(".reply.last .msg")
    page.click("[aria-label='Previous version of your message']")
    page.wait_for_selector(".msgbar .n [aria-hidden]:has-text('1 / 2')")
    assert page.text_content(".turn.user .msg") == "Hi"


def test_marks_and_a_note_on_a_reply(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.click(".reply.last .bm")
    assert page.is_visible(".reply.last .pop") and "Not marked" in page.text_content(".pop .ph")
    page.click(".pop [data-action=mark]")
    page.wait_for_selector(".pop .lab:has-text('interesting')")
    page.click(".pop [data-action=note-edit]")
    page.fill(".pop textarea", "Short and kind.")
    page.click(".pop [data-note] button[type=submit]")
    page.wait_for_selector(".pop .noted")
    assert page.text_content(".pop .noted") == "Note: “Short and kind.”"
    turn = page.evaluate("clarity.command('state')")["result"]["turns"][-1]
    assert [m["label"] for m in turn["marks"]] == ["interesting"]
    assert turn["notes"][-1]["text"] == "Short and kind."
    page.keyboard.press("Escape")
    assert page.is_hidden(".pop") and page.evaluate(
        "document.activeElement.classList.contains('bm')"
    )
    page.click(".reply.last .bm")
    page.click("[aria-label='Remove the mark interesting']")
    page.wait_for_selector(".pop .ph:has-text('Not marked')")


def test_the_facts_line_shows_a_failed_check(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.result_flags = ["check_failed:no_cache_reuse"]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .facts")
    assert (
        page.text_content(".reply.last .facts .warn")
        == "! 1 check failed: no_cache_reuse · Details"
    )


def test_after_a_reload_mid_reply_the_page_learns_the_reply_ended(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    reply = " Slowly," * 12 + " done."
    backend.replies, backend.piece_delay = [reply], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing:has-text('Slowly, Slowly,')", state="attached")
    page.reload()
    page.wait_for_selector("#stop", state="visible")
    page.wait_for_selector("#stop", state="hidden", timeout=20_000)
    assert page.get_attribute("#picker-button", "aria-disabled") is None
    assert page.text_content(".reply.last .msg") == reply


# --- tab takeover, a retried edit, a failed redraw, reload mid-reply, start warnings


def test_a_tab_showing_another_tab_stays_there_when_the_live_one_goes(clarity, context):
    """A tab showing "Clarity is open in another tab." takes over only by "Use it here", never by
    polling, so it stays there when the live tab closes."""
    _, redirect, _ = clarity
    found = re.search(r'url=([^"]+)"', redirect.read_text(encoding="utf-8"))
    assert found
    first, second = context.new_page(), context.new_page()
    first.goto(found.group(1))
    first.wait_for_selector("body[data-page=ready]")
    second.goto(found.group(1))
    second.wait_for_selector("body[data-page=not-live]")
    first.close()
    # Shows nothing happens: longer than the page's reconnect backoff, the tab stays put.
    second.wait_for_timeout(4000)
    assert second.evaluate("document.body.dataset.page") == "not-live"


def test_a_failed_edit_opens_the_edit_again_with_its_text(clarity, page):
    """Send then retries the edit; the message box stays as it was."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.click(".turn.user [data-action=edit]")
    backend.fail_with = "A made-up failure."
    page.fill("#edit-text", "Hello")
    page.click("[data-edit] button[type=submit]")
    page.wait_for_selector("#notice [role=alert]")
    assert page.is_visible("#edit-text") and page.input_value("#edit-text") == "Hello"
    assert page.input_value("#message") == ""


def test_a_view_that_fails_and_a_refused_switch_say_so(clarity, page):
    """A redraw that fails, or a refused /switch, shows the sentence."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.click(".turn.user [data-action=edit]")
    page.fill("#edit-text", "Hello")
    page.click("[data-edit] button[type=submit]")
    page.wait_for_selector(".msgbar .n")
    page.evaluate("document.querySelector('[data-switch]').dataset.switch = 'turn-000000000000'")
    page.click("[data-switch]")
    page.wait_for_selector("#notice [role=alert]")
    assert "turn-000000000000" in page.text_content("#notice [role=alert]")
    page.route("**/view/thread", lambda route: route.fulfill(status=503, body="A made-up refusal."))
    page.evaluate("clarity.refresh()")
    page.wait_for_selector("#notice [role=alert]:has-text('A made-up refusal.')")


def test_after_a_reload_mid_reply_the_page_reads_only_state_until_it_ends(clarity, page):
    """The wait for a reply this page didn't send reads /state, not every view."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    reply = " Slowly," * 14 + " done."
    backend.replies, backend.piece_delay = [reply], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing:has-text('Slowly, Slowly,')", state="attached")
    views: list[str] = []
    page.on("request", lambda r: views.append(r.url) if "/view/thread" in r.url else None)
    page.reload()
    page.wait_for_selector("#stop", state="visible")
    page.wait_for_selector("#stop", state="hidden", timeout=20_000)
    page.wait_for_selector(".reply.last .tb")
    assert len(views) <= 2, views  # the page load's draw and the one at the reply's end


def test_a_start_warning_is_alerted_once_not_on_every_redraw(clarity, page):
    """A redraw doesn't announce the same sentence again."""
    _, redirect, backend = clarity
    backend.start_warnings = ["A made-up warning."]
    chat_on(page, redirect)
    warning = "#thread .problem p"
    assert page.get_attribute(warning, "role") == "alert"
    page.evaluate(f"document.querySelector('{warning}').dataset.seen = '1'")
    page.evaluate("clarity.refresh()")  # evaluate waits for the redraw's promise
    # A thread that hasn't changed isn't drawn again: the same line, so no new alert.
    assert page.get_attribute(warning, "data-seen") == "1"
    assert page.locator("#thread [role=alert]").count() == 1
    say(page, "Hi")  # a redraw that changes the thread draws the line again, not as an alert
    page.wait_for_selector(".reply.last .tb")
    assert page.get_attribute(warning, "data-seen") is None
    assert page.text_content(warning) == "! A made-up warning."
    assert page.get_attribute(warning, "role") is None


def test_a_second_message_is_written_from_its_own_start(clarity, page):
    """The reply so far is reset for each message."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.replies = [" First reply here.", " Second reply, written slowly, word by word."]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.piece_delay = 0.3
    say(page, "Again")
    page.wait_for_selector("#writing:has-text('Second reply,')")
    assert page.text_content("#writing").startswith(" Second reply,")


# --- replies and Compare


def until(page, check, timeout: float = 10.0, what: str = "") -> None:
    """Wait until `check()` is true, polling in Playwright (which keeps the page's requests
    flowing), up to `timeout` seconds. An order a test depends on is waited for, never a
    fixed pause, which a slow runner can outlast."""
    for _ in range(int(timeout / 0.05)):
        if check():
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"not true after {timeout} s: {what or check}")


def cancels(monkeypatch) -> list[dict]:
    """What each /cancel answered, in order. Stop sends its cancel without waiting for the answer. A
    test that holds a reply waits for this before it lets the reply go. Otherwise, on a slow runner,
    the cancel can reach the server after the held reply has ended, which is a later Stop than the
    test means."""
    said: list[dict] = []
    real = commands.COMMANDS["cancel"]

    def heard(c, args, emit):
        answer = real.run(c, args, emit)
        said.append(answer)
        return answer

    monkeypatch.setitem(commands.COMMANDS, "cancel", dataclasses.replace(real, run=heard))
    return said


def lands_once_ended(monkeypatch, before=None, hold=None) -> list[dict]:
    """A Stop whose cancel reaches the server only once the command it meant has ended, as
    when Stop is pressed at its last token: it stops nothing. `before` runs first (to let a
    held command go); `hold`, if given, is waited on after the end, so the page has drawn
    the command's end before the cancel answers. Returns what each /cancel answered."""
    said: list[dict] = []
    real = commands.COMMANDS["cancel"]

    def late(c, args, emit):
        if before is not None:
            before()
        for _ in range(400):  # until the command has ended
            if c.running is None:
                break
            time.sleep(0.05)
        if hold is not None:
            hold.wait(30)
        answer = real.run(c, args, emit)
        said.append(answer)
        return answer

    monkeypatch.setitem(commands.COMMANDS, "cancel", dataclasses.replace(real, run=late))
    return said


def waiting_its_turn(monkeypatch, name: str) -> tuple[threading.Event, threading.Event]:
    """Hold the next /NAME the page sends after the server has taken it and before it
    starts running, until the returned gate is set; the other event is set once it waits
    there. The page shows Stop from the press, so this is the gap a command spends waiting
    its turn behind another."""
    gate, waits = threading.Event(), threading.Event()
    run = commands.Commands.run

    def held(self, command, args, emit, **kwargs):
        if command == name and not waits.is_set():
            waits.set()
            gate.wait(30)
        return run(self, command, args, emit, **kwargs)

    monkeypatch.setattr(commands.Commands, "run", held)
    return gate, waits


def settled(page) -> None:
    """The last command has ended, and a redraw made after that has landed: any redraw still
    in flight from before is older, so it's dropped when it lands (refresh's newest-wins).
    A reply's toolbar can show while its command is still finishing, and an older redraw
    can still be reading views (CI on 242de15). The page doesn't await an open panel's
    redraw, so this awaits it too."""
    until(page, lambda: page.evaluate("clarity.command('state')")["result"]["running"] is None,
          what="the command ended")  # fmt: skip
    # Awaited: the views are drawn before this returns, the open panel's among them.
    page.evaluate("async () => { await clarity.refresh(); await clarity.panelDrawn; }")


def wait_for(page, selector: str, timeout: int = 30_000) -> None:
    """wait_for_selector, printing what the page shows if it times out (a flake's evidence)."""
    try:
        page.wait_for_selector(selector, timeout=timeout)
    except Exception:
        for label, script in (
            ("button", "document.querySelector('.reply.last [data-action=replies]')?.textContent"),
            ("notice", "document.getElementById('notice').textContent"),
            ("page state", "JSON.stringify(clarity.state && clarity.state.running)"),
            ("replies", "clarity.command('compare').then(a => a.result.replies.length)"),
            ("running now", "clarity.command('state').then(a => JSON.stringify(a.result.running))"),
            ("head now", "clarity.command('state').then(a => a.result.head)"),
            ("panel current", "document.querySelector('#panel .bcard.cur')?.dataset.turn"),
            ("last reply", "document.querySelector('.reply.last')?.dataset.turn"),
        ):
            print("DUMP", label, page.evaluate(script))
        raise


def open_replies(page) -> None:
    page.click(".reply.last [data-action=replies]")
    page.wait_for_selector(".listpop")


def test_more_replies_from_the_pop_out_of_one_reply(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    open_replies(page)
    # One reply, so only More replies, prefilled 3; focus on the box.
    assert page.text_content(".listpop .lh span") == "1 reply to this message"
    assert page.input_value("#more-n") == "3" and focused(page) == "more-n"
    assert page.locator(".listpop .lrow").count() == 0
    # Under the reply's toolbar, not over the reply.
    toolbar = page.locator(".reply.last .tb").bounding_box()
    box = page.locator(".listpop").bounding_box()
    assert toolbar and box and box["y"] >= toolbar["y"] + toolbar["height"] - 1
    page.fill("#more-n", "2")
    assert page.text_content("#more-make") == "Make 2"  # "Make N", as Again's button
    page.fill("#more-n", "3")
    page.keyboard.press("Escape")
    assert (
        page.is_hidden(".listpop")
        and page.evaluate("document.activeElement.dataset.action") == "replies"
    )
    open_replies(page)
    backend.replies = [" Second, " * 4, " Third, " * 4, " Fourth."]
    backend.piece_delay = 0.3
    page.click(".listpop button[type=submit]")
    page.wait_for_selector("#writing-status:has-text('Writing reply 2 of 3')")
    assert page.text_content("#stop-label") == "Stop the rest"
    page.wait_for_selector("#stop", state="hidden", timeout=20_000)
    assert page.text_content(".reply.last [data-action=replies]") == "Replies 4"


SAY_READ_LATE = """() => {
  // The say answer is read a second late, as on a slow runner still busy with the reply's
  // text events (CI run 46847012284, Linux Chromium). The redraw your message started lands
  // first, after the reply, with its toolbar; write()'s own redraw comes a second later.
  const fetch0 = window.fetch;
  window.fetch = (url, options) => {
    const answer = fetch0(url, options);
    if (!(options && String(options.body).includes('"command":"say"'))) return answer;
    return answer.then((r) => new Promise((done) => setTimeout(() => done(r), 1000)));
  };
}"""

REPLIES_HELD_FOR_A_REDRAW = """async () => {
  // Replies pressed while a redraw is on its way: the pop-out's view comes after it.
  const fetch0 = window.fetch;
  let release;
  const held = new Promise((done) => (release = done));
  window.fetch = (url, options) => {
    if (!String(url).includes("/view/replies")) return fetch0(url, options);
    return held.then(() => fetch0(url, options));
  };
  document.querySelector(".reply.last [data-action=replies]").click();
  await clarity.refresh();
  window.fetch = fetch0;
  release();
}"""


def test_the_replies_pop_out_stays_open_through_a_redraw(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.evaluate(SAY_READ_LATE)
    say(page, "Hi")
    page.wait_for_selector(".reply.last [data-action=replies]")
    open_replies(page)  # before write()'s redraw, as in CI
    until(page, lambda: page.text_content("#finished") == "Reply finished", what="the say answer")
    page.evaluate("clarity.refresh()")  # awaited: a redraw has landed since the pop-out opened
    assert page.is_visible(".listpop"), "a redraw closed the pop-out you had just opened"
    assert focused(page) == "more-n", "a redraw took the focus out of the pop-out"
    page.keyboard.press("Escape")
    page.wait_for_selector(".listpop", state="detached")
    page.evaluate(REPLIES_HELD_FOR_A_REDRAW)
    until(page, lambda: page.is_visible(".listpop"), timeout=5, what="opened during a redraw")
    assert page.get_attribute(".reply.last [data-action=replies]", "aria-expanded") == "true"


def test_a_redraw_that_changes_nothing_keeps_an_edit_and_the_marks_popover(clarity, page):
    # Edit opened as a reply ended, and write()'s redraw, landing late, showed the message
    # again (seen in CI on Linux Chromium).
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.evaluate(SAY_READ_LATE)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".turn.user [data-action=edit]")  # before write()'s redraw, as in CI
    page.fill("[data-edit] textarea", "Hi there")
    until(page, lambda: page.text_content("#finished") == "Reply finished", what="the say answer")
    page.evaluate("clarity.refresh()")  # awaited: a redraw has landed since Edit opened
    assert page.is_hidden(".turn.user .msg"), "a redraw closed the edit you had opened"
    assert page.input_value("[data-edit] textarea") == "Hi there", "a redraw lost your edit's text"
    page.click("[data-edit] [data-action=edit-cancel]")
    page.click(".reply.last .bm")
    page.wait_for_selector(".reply.last .pop:not([hidden])")
    page.evaluate("clarity.refresh()")
    assert page.is_visible(".reply.last .pop"), "a redraw closed the marks popover you had opened"


def make_three(page, backend) -> None:
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.replies = [" Second one.", " Third one."]
    page.evaluate("clarity.command('regen', '2')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 3')")


def test_the_rows_and_showing_another_reply(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    open_replies(page)
    compared = page.evaluate("clarity.command('compare')")["result"]
    rows = page.locator(".listpop .lrow")
    assert rows.count() == 3
    for i, reply in enumerate(compared["replies"]):
        assert rows.nth(i).locator(".n").text_content() == f"reply {reply['k']} of 3"
        assert rows.nth(i).locator(".df").text_content() == f"seed {reply['seed']}"
    assert page.text_content(".listpop .lrow.cur .act") == "You are here"
    rows.nth(0).locator(".go").click()
    page.wait_for_selector(".reply.last .msg:has-text('ok')")  # reply 1's text
    assert page.is_hidden(".listpop")


def test_again_with_the_same_seeds_after_a_change_then_compare(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    page.evaluate("clarity.command('set', 'temperature 0.3')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector(".reply.last .tb")
    open_replies(page)
    assert page.text_content(".listpop .again span") == (
        "Again with the same 3 seeds, now at temperature 0.3"
    )
    backend.replies = [" ok, then more.", " Second one!", " Third one."]
    page.click(".listpop [data-action=again]")
    wait_for(page, ".reply.last [data-action=replies]:has-text('Replies 6')")
    open_replies(page)
    assert page.text_content(".listpop .divider") == "At temperature 0.3"
    assert page.locator(".listpop [data-action=again]").count() == 0
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden]) .cmp-grid")
    assert focused(page) == "compare-back" and page.is_hidden("#threadarea")
    assert page.locator("#compare .split").count() >= 1
    page.set_viewport_size({"width": 400, "height": 800})
    page.set_viewport_size({"width": 1280, "height": 720})
    page.keyboard.press("Escape")
    assert page.is_hidden("#compare") and page.is_visible("#threadarea")
    assert page.evaluate("document.activeElement.dataset.action") == "replies"


def test_compare_cards_when_only_the_seed_differs_and_when_both_do(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare .cmp-cards")
    assert page.text_content("#compare .cmp-lead") == (
        "These replies differ only by seed, so where they part says nothing about a setting."
    )
    page.click("#compare-back")
    page.evaluate("clarity.command('set', 'temperature 0.3')")
    page.evaluate("clarity.command('regen')")
    page.evaluate("clarity.refresh()")
    wait_for(page, ".reply.last [data-action=replies]:has-text('Replies 4')")
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare .cmp-cards")  # advice in the lead's style, not an error
    assert "differ in seed and in temperature" in page.text_content("#compare .cmp-lead")
    assert page.query_selector("#compare .problem") is None


def test_an_earlier_reply_s_pop_out_lists_without_more_replies(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    say(page, "And then?")
    page.wait_for_selector(".reply.early [data-action=replies]")
    page.click(".reply.early [data-action=replies]")
    page.wait_for_selector(".listpop")
    assert page.locator(".listpop .lrow").count() == 3
    assert page.locator("#more-n").count() == 0
    assert "continued, 2 more turns" in page.text_content(".listpop .lrow.cur")


def test_a_redraw_that_changes_the_list_draws_the_open_pop_out_again(clarity, page):
    """A mark made elsewhere (another tab, say) while the Replies pop-out is open: the thread
    is drawn again with the mark, and the pop-out, still open, lists it too."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    open_replies(page)
    marked = ".listpop .lrow.cur .mkc svg"
    assert page.locator(marked).count() == 0
    page.evaluate("clarity.command('mark', 'landed')")  # elsewhere: this page hasn't redrawn
    page.evaluate("clarity.refresh()")  # awaited: the redraw with the mark has landed
    until(page, lambda: page.locator(marked).count() == 1, what="the mark in the open pop-out")
    assert page.is_visible(".listpop")
    assert page.evaluate("Boolean(document.activeElement.closest('.listpop'))"), "focus lost"


# --- Settings


def open_settings(page) -> None:
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) [data-setting=temperature]")


def test_settings_change_a_value_go_back_and_a_refusal(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    assert focused(page) == "panel-title"
    assert page.input_value("#set-temperature") == "0.6"
    page.fill("#set-temperature", "0.3")
    page.press("#set-temperature", "Enter")
    page.wait_for_selector("[data-setting=temperature] .tag:has-text('chat')")
    settings = page.evaluate("clarity.command('settings')")["result"]["settings"]
    assert settings["temperature"] == {
        "value": 0.3,
        "origin": "chat",
        "profile": {"value": 0.6, "origin": "profile"},
    }
    page.wait_for_selector("#composer-row .ch:has-text('1 changed')")
    assert page.text_content("[data-setting=temperature] [data-set]") == "Back to 0.6 (profile)"
    # A refused value: the backend's sentence under the row; the box keeps what you typed.
    page.fill("#set-top_p", "1.5")
    page.press("#set-top_p", "Enter")
    page.wait_for_selector("[data-setting=top_p] .refused:not([hidden])")
    assert page.text_content("[data-setting=top_p] .refused") == (
        "top_p must be a number from 0 to 1, got 1.5."
    )
    assert page.text_content("[data-setting=top_p] .note") == (
        "Not applied: the next reply still uses 0.95 (profile)."
    )
    assert page.input_value("#set-top_p") == "1.5"
    page.click("[data-setting=temperature] [data-set]")
    page.wait_for_selector("[data-setting=temperature] .tag:has-text('profile')")
    assert page.locator("#panel [data-action=reset-all]").count() == 0
    # A slider sends /set when it's released (a change), not on every step.
    page.click("#panel details.more summary")
    page.locator("[data-setting=min_p] input[type=range]").fill("0.05")
    page.wait_for_selector("[data-setting=min_p] .tag:has-text('chat')")
    assert (
        page.evaluate("clarity.command('settings')")["result"]["settings"]["min_p"]["value"] == 0.05
    )
    assert page.is_visible("[data-setting=top_k]")  # More settings stayed open
    page.keyboard.press("Escape")
    assert page.is_hidden("#panel")
    assert page.evaluate("document.activeElement.dataset.action") == "settings"


def test_a_refusal_goes_when_you_type_in_its_box(clarity, page):
    """A refusal's sentence names the value refused, so typing another in its box takes it away
    until that one is sent."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    page.fill("#set-top_p", "1.5")
    page.press("#set-top_p", "Enter")
    page.wait_for_selector("[data-setting=top_p] .refused:not([hidden])")
    page.fill("#set-top_p", "1.6")  # typed, not yet sent
    assert page.is_hidden("[data-setting=top_p] .refused"), "the sentence names 1.5"
    assert page.is_hidden("[data-setting=top_p] .note")
    assert page.get_attribute("#set-top_p", "aria-invalid") is None
    page.press("#set-top_p", "Enter")
    page.wait_for_selector("[data-setting=top_p] .refused:not([hidden])")
    assert page.text_content("[data-setting=top_p] .refused") == (
        "top_p must be a number from 0 to 1, got 1.6."
    )


def test_a_value_refused_as_settings_closes_shows_as_a_notice(clarity, page):
    """Escape with a value typed and not sent sends it as the panel closes. A refusal can't
    show under its row, which is hidden, so it shows above the message box."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    page.fill("#set-top_p", "1.5")
    page.keyboard.press("Escape")
    assert page.is_hidden("#panel")
    page.wait_for_selector("#notice [role=alert]", timeout=5_000)
    assert page.text_content("#notice [role=alert]") == (
        "! top_p must be a number from 0 to 1, got 1.5."
    )


def test_a_value_refused_as_details_opens_shows_as_a_notice(clarity, page):
    """Leaving the box for a reply's Details sends the value; the panel shows Details by the
    time the refusal comes back, so it has no row for it, and it shows above the message box."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    open_settings(page)
    page.fill("#set-top_p", "1.5")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    # The refusal has come back: as a notice, or held for the Settings row.
    # Polled from here: the page's CSP forbids wait_for_function's string once it polls.
    until(
        page,
        lambda: page.evaluate(
            "!!(document.querySelector('#notice [role=alert]') || clarity.rowRefused)"
        ),
        what="the refusal came back",
    )
    assert page.locator("#notice [role=alert]").all_text_contents() == [
        "! top_p must be a number from 0 to 1, got 1.5."
    ]


def test_settings_wait_while_a_reply_is_written(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    open_settings(page)
    backend.replies, backend.piece_delay = [" Slowly," * 10], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#panel .waits")
    assert page.text_content("#panel .waits") == "Changes wait until this reply is done."
    assert page.get_attribute("#set-temperature", "aria-disabled") == "true"
    page.wait_for_selector("#panel .waits", state="detached", timeout=20_000)
    assert page.get_attribute("#set-temperature", "aria-disabled") is None


# --- Details


def test_details_on_a_reply_and_its_replay(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    call = page.evaluate("clarity.command('prompt')")["result"]["call"]
    assert page.text_content("#panel-title") == "Details · this reply"
    assert focused(page) == "panel-title"
    assert page.is_visible("#panel pre[data-pane=text]")
    page.click("#panel .seg [data-pane=ids]")
    assert page.is_hidden("#panel pre[data-pane=text]")
    assert page.text_content("#panel pre[data-pane=ids]") == " ".join(map(str, call["prompt_ids"]))
    backend.replies, backend.piece_delay = [" Slowly," * 10], 0.3
    page.click("#panel [data-action=replay]")
    page.wait_for_selector("#panel [role=status]:has-text('Replaying…')")
    assert focused(page) is None and page.evaluate("document.activeElement.textContent") == "Stop"
    page.wait_for_selector("#panel .result", timeout=20_000)
    replays = page.evaluate(f"clarity.command('prompt', '{call['call_id']}')")["result"]["replays"]
    assert len(replays) == 1 and not replays[0]["identical"]
    assert "replayed 1×, different" in page.text_content("#panel")
    # Stop: the replay is cancelled, and the backend's sentence says nothing was logged.
    backend.replies = [" Slowly," * 10]
    page.click("#panel [data-action=replay]")
    page.wait_for_selector("#panel [data-action=replay-stop]")
    page.click("#panel [data-action=replay-stop]")
    page.wait_for_selector("#panel .refused:not([hidden])", timeout=20_000)
    assert "Replay stopped" in page.text_content("#panel .refused")
    until(page, lambda: focused(page) == "replay", what="focus back on Replay")
    page.keyboard.press("Escape")
    assert page.is_hidden("#panel")


def test_details_on_a_failed_call(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.fail_with = "A made-up failure."
    say(page, "Hi")
    page.wait_for_selector("#thread [data-failed] [data-action=details]")
    page.click("#thread [data-failed] [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) .sec")
    assert page.text_content("#panel-title") == "Details · failed call"
    assert "! Failed: A made-up failure." in page.text_content("#panel")
    assert page.locator("#panel [data-action=replay]").count() == 0


# --- Probabilities


def test_probabilities_shade_the_reply_and_a_token_shows_its_chance(clarity, page):
    _, redirect, backend = clarity
    tokenizer = backend.tokenizer
    chat_on(page, redirect, "long")
    backend.replies = [" Café, olé!"]
    ids = tokenizer.encode(" Café, olé!") + [tokenizer.tok.eos_token_id]
    (z,) = tokenizer.encode("z")
    backend.logprobs = {
        "view": "raw logits, before any sampler",
        "n": 2,
        "tokens": [
            {"id": t, "logprob": -0.05 * (i % 40), "top": [[t, -0.05 * (i % 40)], [z, -3.0]]}
            for i, t in enumerate(ids)
        ],
    }
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-key=probs]")
    assert "2 likeliest per token" in page.text_content("#panel [data-key=probs] summary")
    page.click("#panel [data-key=probs] summary")
    page.wait_for_selector("#thread .msg.shaded .tok")
    call = page.evaluate("clarity.command('prompt')")["result"]["call"]
    shaded = page.text_content("#thread .msg.shaded")
    assert shaded.startswith(call["output_text"])  # the reply, then its end token
    page.click("#thread .msg.shaded .tok >> nth=2")
    info = page.text_content("#panel .tokinfo:not([hidden])")
    assert "chance" in info and "The likeliest tokens here" in info
    page.keyboard.press("ArrowRight")
    assert page.get_attribute("#thread .msg.shaded .tok >> nth=3", "aria-pressed") == "true"
    page.click("#panel [data-key=probs] summary")  # closing the section clears the shading
    page.wait_for_selector("#thread .msg.shaded", state="detached")


def test_the_shaded_reply_keeps_its_line_breaks_and_enter_picks_a_token(clarity, page):
    """The shaded copy takes the reply's place: the same lines, the same height."""
    _, redirect, backend = clarity
    tokenizer = backend.tokenizer
    chat_on(page, redirect, "long")
    reply = " Made-up list:\n- one\n- two\n- three"
    backend.replies = [reply]
    ids = tokenizer.encode(reply)
    backend.logprobs = {
        "view": "raw logits, before any sampler",
        "n": 1,
        "tokens": [{"id": t, "logprob": -0.5, "top": [[t, -0.5]]} for t in ids],
    }
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    height = page.eval_on_selector(".reply.last > .msg", "e => e.getBoundingClientRect().height")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-key=probs]")
    page.click("#panel [data-key=probs] summary")
    page.wait_for_selector("#thread .msg.shaded .tok")
    shaded = page.eval_on_selector("#thread .msg.shaded", "e => e.getBoundingClientRect().height")
    assert abs(shaded - height) < 2, (shaded, height)
    page.focus("#thread .msg.shaded .tok >> nth=0")
    page.keyboard.press("Enter")
    assert page.get_attribute("#thread .msg.shaded .tok >> nth=0", "aria-pressed") == "true"
    assert "chance" in page.text_content("#panel .tokinfo:not([hidden])")


def test_the_focused_control_stays_in_view_when_the_window_narrows(clarity, page):
    """Back from Compare at 1280 px, focus is on the last reply's Replies button; narrowed to
    390 px, the thread scrolls so that button shows, as Space then acts on it."""
    _, redirect, backend = clarity
    page.set_viewport_size({"width": 1280, "height": 800})
    chat_on(page, redirect)
    long = " " + " ".join(["A made-up line that runs on for a while."] * 12)
    for text in ["First", "Second"]:
        backend.replies = [long]
        say(page, text)
        page.wait_for_selector(".reply.last .tb")
        settled(page)
    backend.replies = [long, long]
    page.evaluate("clarity.command('regen', '2')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 3')")
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare:not([hidden])")
    page.keyboard.press("Escape")
    assert page.evaluate("document.activeElement.dataset.action") == "replies"
    page.set_viewport_size({"width": 390, "height": 800})

    def shown() -> bool:
        return page.evaluate(
            """() => {
                const area = document.getElementById("threadarea").getBoundingClientRect();
                const at = document.activeElement.getBoundingClientRect();
                return at.top >= area.top && at.bottom <= area.bottom;
            }"""
        )

    until(page, shown, timeout=2.0, what="the focused Replies button is in the thread's view")
    assert page.evaluate("document.activeElement.dataset.action") == "replies"


def test_tokens_that_cant_be_placed_are_listed_and_can_be_picked(clarity, page):
    """The panel's list answers clicks and arrow keys."""
    _, redirect, backend = clarity
    tokenizer = backend.tokenizer
    chat_on(page, redirect, "long")
    backend.replies = [" Hello"]
    (z,) = tokenizer.encode("z")
    backend.logprobs = {
        "view": "raw logits, before any sampler",
        "n": 2,
        "tokens": [{"id": z, "logprob": -0.5, "top": [[z, -0.5], [z, -3.0]]}] * 3,
    }
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-key=probs]")
    page.click("#panel [data-key=probs] summary")
    page.click("#panel .toklist .tok >> nth=1")
    assert page.get_attribute("#panel .toklist .tok >> nth=1", "aria-pressed") == "true"
    assert "chance" in page.text_content("#panel .tokinfo:not([hidden])")
    page.keyboard.press("ArrowRight")
    assert page.get_attribute("#panel .toklist .tok >> nth=2", "aria-pressed") == "true"
    assert page.query_selector("#thread .msg.shaded") is None


def test_shading_leaves_a_message_being_edited_hidden(clarity, page):
    """`shade()` leaves a hidden message hidden, Edit's too."""
    _, redirect, backend = clarity
    tokenizer = backend.tokenizer
    chat_on(page, redirect, "long")
    backend.replies = [" Hello"]
    ids = tokenizer.encode(" Hello")
    backend.logprobs = {
        "view": "raw logits, before any sampler",
        "n": 1,
        "tokens": [{"id": t, "logprob": -0.5, "top": [[t, -0.5]]} for t in ids],
    }
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".turn.user [data-action=edit]")
    assert page.is_hidden(".turn.user .msg")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-key=probs]")
    page.click("#panel [data-key=probs] summary")
    page.wait_for_selector("#thread .msg.shaded .tok")
    page.click("#panel [data-key=probs] summary")  # closing it unhides the reply only
    page.wait_for_selector("#thread .msg.shaded", state="detached")
    assert page.is_hidden(".turn.user .msg") and page.is_visible(".reply.last .msg")


@pytest.mark.parametrize("backend_name", ["llama.cpp", "transformers"])
def test_probabilities_say_why_there_are_none(clarity, page, backend_name):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.name = backend_name
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-key=probs]")
    assert page.text_content("#panel [data-key=probs] summary .n") == "not recorded"
    page.click("#panel [data-key=probs] summary")
    assert page.locator("#panel [data-key=probs] [data-set='logprobs 5']").count() == 1


def test_settings_turn_probabilities_on_for_a_llama_cpp_profile(clarity, page):
    """The fake backend runs the llama.cpp profiles: the row is there, and it sets the value."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.click("#composer-row [data-action=settings]")
    page.wait_for_selector("#panel:not([hidden]) [data-setting=logprobs]")
    page.fill("#set-logprobs", "5")
    page.press("#set-logprobs", "Enter")
    page.wait_for_selector("[data-setting=logprobs] .tag:has-text('chat')")
    settings = page.evaluate("clarity.command('settings')")["result"]["settings"]
    assert settings["logprobs"]["value"] == 5


# --- Branches


def shows_marked_only(page, on: bool) -> None:
    """Which list "Marked only" shows, by visibility: text_content() reads hidden text too."""
    ends, marked = "#panel ul[data-list=ends]", "#panel div[data-list=marked]"
    assert page.is_visible(marked if on else ends) and page.is_hidden(ends if on else marked)
    assert page.get_attribute("#marked-only", "aria-pressed") == str(on).lower()


def test_branches_appear_with_the_second_and_take_you_to_one(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    assert page.is_hidden("#branches-button")  # one branch: nothing to list
    backend.replies = [" Second one."]
    page.click(".reply.last [data-action=regen]")
    page.wait_for_selector("#branches-button:not([hidden])")
    assert page.text_content("#branches-count") == "2"
    page.click("#branches-button")
    page.wait_for_selector("#panel .bcard")
    ends = page.evaluate("clarity.command('branches', 'all')")["result"]["ends"]
    assert page.locator("#panel [data-list=ends] .bcard").count() == len(ends) == 2
    shows_marked_only(page, False)
    page.click("#marked-only")
    shows_marked_only(page, True)
    assert "No marked replies in this chat yet." in page.text_content(
        "#panel div[data-list=marked]"
    )
    page.click("#marked-only")
    shows_marked_only(page, False)
    first = next(e for e in ends if not e["current"])
    page.click(f"#panel [data-switch='{first['turn_id']}']")
    wait_for(page, f"#panel .bcard.cur[data-turn='{first['turn_id']}']")
    assert page.text_content(".reply.last .msg") == first["text"]


def test_a_marked_reply_picked_in_branches_is_outlined(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    first = page.evaluate("clarity.command('prompt')")["result"]["call"]
    page.evaluate(f"clarity.command('mark', '{first['call_id']} landed')")
    backend.replies = [" Second one."]
    page.click(".reply.last [data-action=regen]")
    page.wait_for_selector("#branches-button:not([hidden])")
    page.click("#branches-button")
    page.wait_for_selector("#panel .bcard")
    shows_marked_only(page, False)
    page.click("#marked-only")
    shows_marked_only(page, True)
    page.click("#marked-only")
    shows_marked_only(page, False)
    page.click("#marked-only")
    page.wait_for_selector("#panel [data-list=marked] .bcard")
    shows_marked_only(page, True)
    assert page.text_content("#panel [data-list=marked] .lbl") == "Marked: landed"
    page.click("#panel [data-list=marked] [data-reveal]")
    page.wait_for_selector(f"li.revealed[data-turn='{first['turn_id']}']")


# --- Reset all, and an empty settings box


def test_reset_all_puts_every_changed_setting_back(clarity, page):
    """One /set NAME per changed row."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    for name, value in (("temperature", "0.3"), ("top_p", "0.5")):
        page.fill(f"#set-{name}", value)
        page.press(f"#set-{name}", "Enter")
        page.wait_for_selector(f"[data-setting={name}] .tag:has-text('chat')")
    page.click("#panel [data-action=reset-all]")
    page.wait_for_selector("#panel [data-action=reset-all]", state="detached")
    settings = page.evaluate("clarity.command('settings')")["result"]["settings"]
    assert all(s["origin"] != "chat" for s in settings.values())


def test_an_empty_box_is_refused_in_the_page_and_sends_nothing(clarity, page):
    """An empty box would send `/set NAME`, which puts the setting back."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_settings(page)
    page.fill("#set-temperature", "0.3")
    page.press("#set-temperature", "Enter")
    page.wait_for_selector("[data-setting=temperature] .tag:has-text('chat')")
    page.fill("#set-temperature", "")
    page.press("#set-temperature", "Enter")
    page.wait_for_selector("[data-setting=temperature] .refused:not([hidden])")
    assert page.text_content("[data-setting=temperature] .refused") == (
        "Type a value; an empty box changes nothing."
    )
    settings = page.evaluate("clarity.command('settings')")["result"]["settings"]
    assert settings["temperature"]["value"] == 0.3  # nothing was sent


# --- Chats and export

UNREADABLE = 'not a record\n{"type": "title"}\n'


def new_chat(page) -> str:
    """Start a new chat on the same profile; returns the earlier chat's log ID."""
    first = page.evaluate("clarity.command('state')")["result"]["log_id"]
    page.click("#clarity-button")
    page.click("#new-chat")
    page.wait_for_selector("#thread .intro")
    return first


def open_drawer(page) -> None:
    page.click("#chats-handle")
    page.wait_for_selector("#drawer:not([hidden]) .crow")


def test_a_chat_picked_in_the_drawer_reopens_and_says_what_differs(clarity, page):
    _, redirect, _ = clarity
    root = redirect.parent.parent
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    first = new_chat(page)
    profile = root / "profiles" / "text.toml"
    profile.write_text(profile.read_text("utf-8") + "\n# changed\n", "utf-8")
    open_drawer(page)
    assert page.get_attribute("#chats-handle", "aria-expanded") == "true"
    current = page.evaluate("clarity.command('state')")["result"]["log_id"]
    assert page.get_attribute('#drawer .crow[aria-current="true"]', "data-resume") == current
    page.click(f"#drawer [data-resume='{first}']")
    page.wait_for_selector("#drawer", state="hidden")
    page.wait_for_selector("#thread .resume")
    assert page.text_content(".turn.user .msg") == "Hi"
    assert "1 thing differs from when this chat was written" in page.text_content("#thread .resume")
    assert page.is_hidden("#differ")
    page.click("#thread [data-action=differ]")
    assert page.is_visible("#differ") and "The profile's file has changed" in page.text_content(
        "#differ"
    )
    assert page.get_attribute("#thread [data-action=differ]", "aria-expanded") == "true"
    say(page, "Again")  # the line goes with the next reply
    page.wait_for_selector("#thread .resume", state="detached")


def test_a_refused_chat_says_so_under_its_row_and_the_open_one_stays(clarity, page):
    _, redirect, _ = clarity
    root = redirect.parent.parent
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    (root / "logs" / "20261028-101544-7c2e9d.jsonl").write_text(UNREADABLE, "utf-8")
    open_drawer(page)
    row = "#drawer [data-resume='20261028-101544-7c2e9d']"
    assert page.text_content(f"{row} .bad") == "! can’t be read"
    page.click(row)
    item = "#drawer li:has([data-resume='20261028-101544-7c2e9d'])"
    page.wait_for_selector(f"{item} .problem:not([hidden])")
    problem = page.text_content(f"{item} .problem")
    assert problem.startswith("! Didn’t open. ") and "20261028-101544-7c2e9d" in problem
    assert page.is_visible("#drawer") and page.text_content(".turn.user .msg") == "Hi"
    page.keyboard.press("Escape")
    page.wait_for_selector("#drawer", state="hidden")
    say(page, "Still here")
    page.wait_for_selector(".reply.last .msg:has-text('ok')")


def test_a_chat_whose_model_is_gone_says_so_under_its_row(clarity, page, fetched_root):
    """A chat whose model file was deleted, or a log copied from another computer: the
    refusal says how to fetch it, under the chat's row, with the drawer still open."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    first = new_chat(page)
    (fetched_root / "models" / "tiny" / "tiny-bf16.gguf").unlink()
    open_drawer(page)
    page.click(f"#drawer [data-resume='{first}']")
    item = f"#drawer li:has([data-resume='{first}'])"
    page.wait_for_selector(f"{item} .problem:not([hidden])")
    problem = page.text_content(f"{item} .problem")
    assert "tiny-bf16.gguf is missing." in problem and "uv run clarity fetch tiny" in problem
    assert page.is_visible("#drawer") and page.query_selector("#notice .problem") is None


def test_with_no_chats_the_drawer_says_so(clarity, page):
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.keyboard.press("Escape")  # the picker opens first
    page.click("#chats-handle")
    page.wait_for_selector("#drawer:not([hidden]) .empty")
    assert page.text_content("#drawer .empty") == (
        "No chats yet. Each chat you start is listed here."
    )
    assert page.get_attribute("#drawer .newchat", "aria-disabled") == "true"


def test_rename_in_place_waits_on_an_empty_box_and_cancels(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    assert page.is_hidden("#title")  # nothing to rename before the first message
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click("#title")
    page.click("#title-menu [data-action=rename]")
    assert page.is_visible("#rename") and page.is_hidden("#title")
    assert focused(page) == "rename-text" and page.input_value("#rename-text") == "Hi"
    page.fill("#rename-text", "")
    assert page.get_attribute("#rename-save", "aria-disabled") == "true"
    page.keyboard.press("Escape")
    assert page.is_hidden("#rename") and page.text_content("#title-text") == "Hi"
    page.click("#title")
    page.click("#title-menu [data-action=rename]")
    page.fill("#rename-text", "Field notes")
    page.click("#rename-save")
    page.wait_for_selector("#title-text:has-text('Field notes')")
    assert page.evaluate("clarity.command('state')")["result"]["title"] == "Field notes"
    open_drawer(page)
    assert page.text_content('#drawer .crow[aria-current="true"] .t') == "Field notes"


def test_export_shows_the_sheet_and_downloads_the_file(clarity, page):
    _, redirect, _ = clarity
    root = redirect.parent.parent
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    (root / "logs" / "exports").write_text("in the way", "utf-8")
    page.click("#title")
    page.click("#title-menu [data-action=export]")
    page.wait_for_selector("#export-sheet[open] #export-title")
    assert page.text_content("#export-title") == "Not exported"
    assert "Can't write the export to" in page.text_content("#export-sheet .problem")
    (root / "logs" / "exports").unlink()
    page.click("#export-sheet [data-action=export]")  # Try again
    page.wait_for_selector("#export-title:has-text('Exported for a Python notebook')")
    path = page.text_content("#export-sheet .path")
    assert Path(path).is_file()
    href = page.get_attribute("#export-sheet a[data-docs]", "href")
    assert href.endswith("/docs/guides.md#take-a-conversation-to-a-notebook")
    with page.expect_download() as info:
        page.click("#export-sheet [data-action=download]")
    download = info.value
    assert download.suggested_filename == Path(path).name
    assert Path(download.path()).read_bytes() == Path(path).read_bytes()
    page.click("#export-sheet [data-action=export-close]")
    assert not page.evaluate("document.getElementById('export-sheet').open")


def test_a_restart_whose_model_file_is_gone_says_how_to_fetch_it(clarity, page):
    """Nothing failed: the model isn't on this computer any more. Start the model again says
    so as a notice with the fetch line, as a start does, not as a start that failed."""
    from clarity_chat.profiles import NotFetched, fetch_hint

    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.stopped = True
    say(page, "Again")
    page.wait_for_selector("#thread [data-action=restart]")
    gone = Path("models") / "tiny" / "tiny-bf16.gguf"

    def refused(*args):
        raise NotFetched("tiny", gone)

    backend.start = refused
    page.click("#thread [data-action=restart]")
    page.wait_for_selector("#notice .status")
    assert page.text_content("#notice [role=status]") == (
        f"tiny isn't on this computer yet. {gone} is missing. {fetch_hint('tiny')}"
    )
    assert page.query_selector("#notice .problem") is None


@pytest.mark.parametrize("kind", ["not fetched", "failed"])
def test_a_notice_with_a_long_unbroken_path_fits_its_column(clarity, page, kind):
    """A path in the Hugging Face cache holds a 40-character hash with nowhere to break, which would
    run past a narrow column and scroll the thread sideways. Each notice wraps it."""
    from clarity_chat.backends import BackendError
    from clarity_chat.profiles import NotFetched

    _, redirect, backend = clarity
    page.set_viewport_size({"width": 390, "height": 800})
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.stopped = True
    say(page, "Again")
    page.wait_for_selector("#thread [data-action=restart]")
    gone = Path("models") / "snapshots" / ("0123456789abcdef" * 3) / "chat_template.jinja"

    def refused(*args):
        if kind == "not fetched":
            raise NotFetched("tiny", gone)
        raise BackendError(f"llama-server failed to start: {gone} can't be read.")

    backend.start = refused
    page.click("#thread [data-action=restart]")
    page.wait_for_selector("#notice .status" if kind == "not fetched" else "#notice .problem")
    widths = page.eval_on_selector("#notice", "e => [e.scrollWidth, e.clientWidth]")
    assert widths[0] <= widths[1], widths


def test_a_refused_restart_shows_the_server_s_output(clarity, page):
    from clarity_chat.backends import BackendError

    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.stopped = True
    say(page, "Again")
    page.wait_for_selector("#thread [data-action=restart]")

    def refused(*args):
        raise BackendError("llama-server failed to start: exited with code 1:\nline one\nline two")

    real = backend.start
    backend.start = refused
    page.click("#thread [data-action=restart]")
    page.wait_for_selector("#notice .outbox")
    assert page.text_content("#notice [role=alert]") == (
        "! The model didn’t start again. llama-server failed to start: exited with code 1:"
    )
    assert page.text_content("#notice .outbox") == "line one\nline two"
    # The chat stays with its server stopped, as the thread draws it: the button to try again, and
    # your message in the box.
    page.wait_for_selector("#thread [data-action=restart]")
    assert page.text_content(".turn.user .msg") == "Hi" and page.input_value("#message") == "Again"
    assert page.evaluate("clarity.command('state')")["result"]["model"] == "stopped"
    backend.start = real  # a retry that works
    page.click("#thread [data-action=restart]")
    page.wait_for_selector("#thread [data-action=restart]", state="detached")
    page.click("#send")
    page.wait_for_selector(".reply.last .msg:has-text('ok')")


# --- Appearance and access


def open_appearance(page) -> None:
    page.click("#clarity-button")
    page.click("#clarity-menu [data-action=appearance]")
    page.wait_for_selector("#appearance[open]")


def style(page, selector: str, name: str) -> str:
    return page.evaluate(f"getComputedStyle(document.querySelector('{selector}')).{name}")


def tab_indexes(page, selector: str) -> list[int]:
    return page.evaluate(f"[...document.querySelectorAll('{selector}')].map(b => b.tabIndex)")


def classes(page) -> list[str]:
    return page.evaluate("[...document.documentElement.classList]")


def test_appearance_applies_at_once_is_kept_and_returns_focus(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    open_appearance(page)
    assert page.evaluate("document.activeElement.value") == "notebook"
    assert page.is_hidden("#motion-row")  # nothing moves in Notebook
    assert page.text_content("#theme-desc") == "Notebook: serif text on warm paper. The default."
    page.click("#appearance .card:has(input[value=sky])")
    assert "t-sky" in classes(page) and "scenic" in classes(page)
    assert page.is_visible(".scene.sky") and page.is_visible("#motion-row")
    assert page.get_attribute("#motion", "aria-checked") == "true"
    page.click("#motion")  # off: the scenery pauses where it is
    assert page.get_attribute("#motion", "aria-checked") == "false"
    assert "motion-off" in classes(page)
    assert style(page, ".sky .flight", "animationPlayState") == "paused"
    page.check("#appearance input[value=dark]")
    assert page.get_attribute("html", "data-scheme") == "dark"
    page.keyboard.press("Escape")
    page.wait_for_selector("#appearance", state="hidden")
    assert focused(page) == "clarity-button"
    page.reload()  # kept in the browser's storage
    page.wait_for_selector("body[data-page=ready]")
    assert {"t-sky", "scenic", "motion-off"} <= set(classes(page))
    assert page.get_attribute("html", "data-scheme") == "dark"
    open_appearance(page)
    page.click("#appearance .card:has(input[value=hc])")
    width = page.evaluate(
        "getComputedStyle(document.documentElement).getPropertyValue('--focus-width')"
    )
    assert width.strip() == "3px" and page.is_hidden("#motion-row")


def test_every_theme_s_name_fits_its_card_at_390_px(clarity, page):
    """High contrast, the longest name, among them: none runs past its card's edge."""
    _, redirect, _ = clarity
    page.set_viewport_size({"width": 390, "height": 800})
    chat_on(page, redirect)
    open_appearance(page)
    cards = page.eval_on_selector_all(
        "#appearance .card",
        """(cards) => cards.map((card) => {
          const name = card.querySelector(".cn");
          const words = document.createRange();
          words.selectNodeContents(name);
          const text = words.getBoundingClientRect(), box = card.getBoundingClientRect();
          return [name.textContent.trim(), text.left >= box.left && text.right <= box.right,
                  name.scrollWidth <= name.clientWidth];
        })""",
    )
    assert "High contrast" in [name for name, _, _ in cards]
    assert all(inside and fits for _, inside, fits in cards), cards
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


def test_motion_is_off_by_default_when_the_system_asks(clarity, page):
    _, redirect, _ = clarity
    page.emulate_media(reduced_motion="reduce")
    chat_on(page, redirect)
    open_appearance(page)
    page.click("#appearance .card:has(input[value=space])")
    assert page.get_attribute("#motion", "aria-checked") == "false"
    assert page.text_content("#motion-why") == "Off because your system asks for reduced motion."
    assert page.is_visible("#motion-why")
    assert style(page, ".space .shoot", "animationPlayState") == "paused"
    page.click("#motion")  # your choice stands over the default
    assert page.get_attribute("#motion", "aria-checked") == "true" and page.is_hidden("#motion-why")


def test_a_toolbar_is_one_tab_stop_with_arrow_keys_inside(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    toolbar = '.reply.last .tb[role="toolbar"]'
    stops = tab_indexes(page, f"{toolbar} button")
    assert stops.count(0) == 1 and stops[0] == 0
    page.focus(f"{toolbar} button >> nth=0")
    page.keyboard.press("ArrowRight")
    assert page.evaluate("document.activeElement.dataset.action") == "reply-edit"
    page.keyboard.press("ArrowRight")
    assert page.evaluate("document.activeElement.dataset.action") == "regen"
    page.keyboard.press("End")
    assert page.evaluate("document.activeElement.dataset.action") == "details"
    page.keyboard.press("Home")
    assert page.evaluate("document.activeElement.dataset.action") == "copy"
    # Regenerate: focus goes to Stop, then back to Regenerate on the new reply's toolbar.
    backend.replies, backend.piece_delay = [" A longer second reply."], 0.2
    page.keyboard.press("ArrowRight")  # Edit
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    page.wait_for_selector("#stop:not([hidden])")
    assert focused(page) == "stop"
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 2')")
    until(
        page,
        lambda: page.evaluate("document.activeElement.dataset.action") == "regen",
        what="focus back on Regenerate",
    )
    assert page.text_content("#finished") == "Reply finished"  # for screen readers only
    assert page.text_content("#writing-status") == ""


def test_enter_sends_and_shift_enter_starts_a_new_line(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.fill("#message", "one")
    page.press("#message", "Shift+Enter")
    page.keyboard.type("two")
    assert page.input_value("#message") == "one\ntwo"
    page.press("#message", "Enter")
    page.wait_for_selector(".turn.user .msg")
    assert page.text_content(".turn.user .msg") == "one\ntwo"
    assert focused(page) == "message"  # sent from the box: focus stays there


def test_the_replies_rows_are_one_tab_stop_with_up_and_down(clarity, page):
    _, redirect, backend = clarity
    chat_on(page, redirect)
    backend.replies = [" One.", " Two.", " Three."]
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.evaluate("clarity.command('regen', '2')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector(".reply.last [data-action=replies]:has-text('Replies 3')")
    page.click(".reply.last [data-action=replies]")
    page.wait_for_selector(".listpop .rows .go")
    stops = tab_indexes(page, ".listpop .rows .go")
    assert stops == [0, -1]
    page.focus(".listpop .rows .go >> nth=0")
    page.keyboard.press("ArrowDown")
    assert page.evaluate("document.activeElement.textContent").startswith("Show this reply")
    assert tab_indexes(page, ".listpop .rows .go") == [-1, 0]


def test_a_narrow_window_shows_branches_as_its_icon_and_count(clarity, page):
    _, redirect, backend = clarity
    page.set_viewport_size({"width": 720, "height": 800})
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.replies = [" Second one."]
    page.click(".reply.last [data-action=regen]")
    page.wait_for_selector("#branches-button:not([hidden])")
    assert page.get_attribute("#branches-button", "aria-label") == "Branches, 2"
    assert page.is_hidden("#branches-button .lbl") and page.is_visible("#branches-count")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden])")
    assert style(page, "#panel", "position") == "absolute"


def test_the_shipped_fonts_load_from_clarity_itself(clarity, page):
    """Rasa and IBM Plex come from /static (CSP font-src 'self'), not the system or the web."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    for family in ("Rasa", "IBM Plex Sans", "IBM Plex Mono"):
        loaded = page.evaluate(f"document.fonts.load('16px \"{family}\"').then(f => f.length)")
        assert loaded >= 1, family
        assert page.evaluate(f"document.fonts.check('16px \"{family}\"')"), family


def test_the_title_menu_waits_while_a_reply_is_written(clarity, page):
    """Rename and Export wait during a reply."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    backend.replies = [" One two three four five six seven eight nine ten."]
    backend.piece_delay = 0.3
    say(page, "Again")
    page.wait_for_selector("#writing:has-text('two')")
    assert page.get_attribute("#title", "aria-disabled") == "true"
    # force: Playwright would otherwise wait for aria-disabled to go, i.e. the reply's end.
    page.click("#title", force=True)
    assert page.is_hidden("#title-menu") and page.is_visible("#stop")
    page.click("#stop")
    page.wait_for_selector(".reply.last .tb")
    assert page.get_attribute("#title", "aria-disabled") is None


def test_picking_the_open_chat_in_the_drawer_just_closes_it(clarity, page):
    """No /resume of the chat that's open."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    open_drawer(page)
    page.click('#drawer .crow[aria-current="true"]')
    page.wait_for_selector("#drawer", state="hidden")
    state = page.evaluate("clarity.command('state')")["result"]
    assert state["resume_differ"] is None  # a resume would have set it
    assert page.query_selector("#thread .resume") is None


def test_a_title_has_a_length_limit_and_a_long_one_is_cut_with_an_ellipsis(clarity, page):
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    assert page.get_attribute("#rename-text", "maxlength") == "120"
    page.evaluate(f"clarity.command('title', '{'word ' * 23}')")
    page.evaluate("clarity.refresh()")
    page.wait_for_selector("#title-text:has-text('word word')")
    assert style(page, "#title-text", "textOverflow") == "ellipsis"


# --- a dropped connection


def test_a_dropped_connection_keeps_trying_and_reloads_when_clarity_answers(clarity, page):
    """A lost connection says Clarity isn't answering, keeps trying quietly, and loads the page
    again once Clarity answers. "Clarity has stopped" is only for Quit, or a server that says it
    stopped."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    for path in ("**/events*", "**/command"):
        page.route(path, lambda route: route.abort())
    page.evaluate("clarity.dropStream()")  # as if the connection had dropped
    page.wait_for_selector("body[data-page=lost]")
    assert page.text_content("[data-for=lost] h1") == "Clarity isn't answering. Trying again…"
    # Shows nothing happens: 6 s of unanswered polls later, the page is still trying.
    page.wait_for_timeout(6000)
    assert page.get_attribute("body", "data-page") == "lost"
    page.unroute("**/events*")
    page.unroute("**/command")
    page.wait_for_selector("body[data-page=ready]", timeout=20000)
    page.wait_for_selector(".turn.user .msg")
    assert page.text_content(".turn.user .msg") == "Hi"


# --- the page: Enter mid-reply, the size limit, a closed panel, a dropped request


def test_enter_during_a_reply_sends_nothing_and_keeps_the_text(clarity, page):
    """While a reply is written, showWriting hides Send without disabling it, so `send()` checks
    whether Send is hidden. Enter mid-reply sends nothing, so the reply being written isn't reset,
    and the text stays in the box."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.replies = [" One two three four five six seven eight nine ten."]
    backend.piece_delay = 0.3
    say(page, "Hi")
    page.wait_for_selector("#writing:has-text('two')")
    page.fill("#message", "Not yet")
    page.press("#message", "Enter")
    page.wait_for_selector("#writing-box", state="hidden", timeout=20_000)
    turns = page.evaluate("clarity.command('state')")["result"]["turns"]
    assert [t["text"] for t in turns if t["role"] == "user"] == ["Hi"]
    assert page.input_value("#message") == "Not yet"


def test_a_message_over_the_size_limit_is_refused_with_its_sentence(clarity, page):
    """A long message reaches the
    command table (here the context refuses it, with its own sentence); one over /command's
    8 MB limit is refused with the limit named, and the text stays in the box."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.fill("#message", "a" * 70_000)
    page.press("#message", "Enter")
    # Read and judged: the context refuses it, in the thread's failed line.
    page.wait_for_selector(".problem:has-text('Nothing was sent')", timeout=60_000)
    assert page.query_selector(".problem:has-text('Too big')") is None
    huge = "a" * (8 * 1024 * 1024 + 1)
    page.evaluate("text => { document.getElementById('message').value = text; }", huge)
    page.press("#message", "Enter")
    page.wait_for_selector("#notice .problem:has-text('Too big')")
    # The whole notice: not a dropped connection, not "Failed".
    assert (
        page.text_content("#notice .problem") == "! Too big: Clarity takes at most 8 MB at a time."
    )
    assert page.is_hidden("#writing-box") and page.is_visible("#send")
    assert page.evaluate("document.getElementById('message').value.length") == len(huge)


def test_a_closed_panel_stays_closed_when_a_redraw_lands_late(clarity, page):
    """Closing Details counts as newer than a view still on its way, so a redraw's view that lands
    after Details closed doesn't reopen it."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden])")

    held: list = []
    page.route("**/view/details*", lambda route: held.append(route))  # answered below
    page.evaluate("() => { clarity.refresh(); }")
    for _ in range(100):  # until the redraw's Details view is on its way
        if held:
            break
        page.wait_for_timeout(50)
    assert held
    page.click("#panel [data-action=panel-close]")
    assert page.is_hidden("#panel")
    with page.expect_event("requestfinished", lambda r: "/view/details" in r.url):
        held[0].continue_()
    page.wait_for_timeout(1000)  # shows nothing happens: the late view doesn't reopen it
    assert page.is_hidden("#panel")


def test_a_replay_or_export_whose_request_drops_says_so(clarity, page):
    """A dropped replay or export request says "Clarity didn't answer" in a notice, and Replay is
    drawn again without Stop. Only the command's own request drops, so the redraw after it succeeds
    and can't supply the sentence: the notice can only be the command's own."""

    def drop(command: str):
        def handle(route):
            if f'"command":"{command}"' in (route.request.post_data or ""):
                route.abort()
            else:
                route.continue_()

        return handle

    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel [data-action=replay]")
    page.route("**/command", drop("replay"))
    page.click("#panel [data-action=replay]")
    until(page, lambda: page.is_visible("#notice .problem"), what="the replay's own notice")
    page.wait_for_selector("#panel [data-action=replay]")  # redrawn: no Stop left
    assert page.query_selector("#panel [data-action=replay-stop]") is None
    assert page.text_content("#notice .problem").startswith("! Clarity didn't answer (")
    page.unroute("**/command")
    page.click("#panel [data-action=panel-close]")
    page.evaluate("() => notice(null, null)")
    page.route("**/command", drop("export"))
    page.click("#title")
    page.click("#title-menu [data-action=export]")
    until(page, lambda: page.is_visible("#notice .problem"), what="the export's own notice")
    assert page.text_content("#notice .problem").startswith("! Clarity didn't answer (")
    page.unroute("**/command")


# --- reconnecting to another start, and a lost page


def squat(page) -> None:
    """From here on, another program answers on Clarity's port: a /state like Clarity's
    with another start's value, and views of its own."""
    fake = {**page.evaluate("clarity.command('state')")["result"], "start": "another-start"}
    fake["title"] = "Not Clarity"
    page.route("**/command", lambda route: route.fulfill(json={"id": 1, "result": fake}))
    page.route("**/view/**", lambda route: route.fulfill(body="<p id=squat>Not Clarity</p>"))
    page.route(
        "**/events*",
        lambda route: route.fulfill(
            body='{"event": "hello"}\n', content_type="application/x-ndjson"
        ),
    )


def test_a_reconnect_to_another_start_stops_and_draws_nothing(clarity, page):
    """A stream that drops and reconnects to a program with another start's
    /state shows "Clarity has stopped" and draws nothing it sent."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)  # no redraw of the real start's left to read the squatter's views
    page.evaluate("window.samePage = true")
    squat(page)
    page.evaluate("clarity.dropStream()")
    page.wait_for_selector("body[data-page=stopped], #squat")
    assert page.get_attribute("body", "data-page") == "stopped"
    assert page.query_selector("#squat") is None
    assert page.text_content("#title-text") != "Not Clarity"
    assert page.is_visible("#stopped-plain") and page.evaluate("window.samePage") is True


def test_a_lost_page_doesnt_reload_from_another_start(clarity, page):
    """A page that lost Clarity, then hears from a program with another start's
    /state, shows "Clarity has stopped" and doesn't reload (which would load that program's
    page here, with this origin's storage)."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    state = {**page.evaluate("clarity.command('state')")["result"], "start": "another-start"}
    for path in ("**/events*", "**/command"):
        page.route(path, lambda route: route.abort())
    page.evaluate("window.samePage = true")
    page.evaluate("clarity.dropStream()")
    page.wait_for_selector("body[data-page=lost]", timeout=20_000)
    page.unroute("**/events*")
    page.unroute("**/command")
    page.route("**/command", lambda route: route.fulfill(json={"id": 1, "result": state}))
    page.wait_for_selector("body[data-page=stopped], body[data-page=ready]", timeout=10_000)
    assert page.evaluate("window.samePage") is True  # not reloaded
    assert page.get_attribute("body", "data-page") == "stopped"


# --- the picker reads the profiles again when it opens


def test_the_picker_reads_the_profiles_again_when_it_opens(clarity, page):
    """The picker reads the profiles when it opens, not as of the page's last redraw, so a profile
    saved since (in local/profiles/, say) is listed."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    root = redirect.parent.parent
    (root / "profiles" / "later.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    page.click("#picker-button")
    picker_read(page)
    page.click("#picker-menu [data-model=tiny]")
    assert page.query_selector("#picker-menu [data-profile=later]") is not None
    assert page.get_attribute("#picker-button", "aria-expanded") == "true"
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    assert page.is_hidden("#picker-menu")
    assert page.evaluate("document.activeElement.id") == "picker-button"


# --- Enter during a start, Details on the newest reply, a keyboard-picked profile


def test_enter_during_a_start_says_it_waits_and_enter_after_it_sends(clarity, page):
    """During a start, Enter says on screen, beside Send, that Send waits: a reason said only to a
    screen reader reads as "Enter doesn't send". The text stays, and Enter once the model is ready
    sends it. The steps are a person's: pick a profile, click the box, type, press Enter."""
    _, redirect, backend = clarity
    open_clarity(page, redirect)
    hold_start(backend, 3)
    pick(page, "text")
    page.wait_for_selector("#thread [role=status]")  # Starting text…
    page.get_by_role("textbox", name="Message").click()
    page.keyboard.type("Name one animal.")

    def shown() -> bool:  # not only to a screen reader (.vh is visually hidden)
        return "vh" not in (page.get_attribute("#send-waits", "class") or "").split()

    assert not shown()  # said to a screen reader only, until you send
    page.keyboard.press("Enter")
    # The visible line is beside Send, not above the box.
    until(page, shown, what="the wait beside Send")
    assert page.text_content("#notice") == ""
    assert page.text_content("#send-waits") == "Waits until the model has started."
    assert page.input_value("#message") == "Name one animal."
    page.wait_for_selector("#thread .intro")  # ready
    assert not shown() and page.text_content("#send-waits") == ""
    page.get_by_role("textbox", name="Message").click()
    page.keyboard.press("Enter")
    page.wait_for_selector(".turn.user .msg")
    assert page.text_content(".turn.user .msg") == "Name one animal."


def test_details_on_the_newest_reply_is_that_reply_s(clarity, page):
    """Details in the toolbar "Actions for this reply" opens the newest reply's own Details, not "An
    earlier reply". The test runs the steps three times over."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.piece_delay = 0.05
    for n in range(3):
        backend.replies = [" A polar bear.", " A blue whale."]
        page.get_by_role("textbox", name="Message").fill(f"Name one animal ({n}).")
        page.get_by_role("button", name="Send").click()
        page.get_by_role("button", name="Regenerate").wait_for()
        page.get_by_role("textbox", name="Message").fill(f"Name another animal ({n}).")
        page.get_by_role("button", name="Send").click()
        page.wait_for_selector(f".turn.user .msg:has-text('Name another animal ({n}).')")
        page.get_by_role("button", name="Regenerate").wait_for()
        newest = page.evaluate("clarity.command('state')")["result"]["turns"][-1]["call_id"]
        until(page, lambda last=newest: page.get_attribute(".reply.last", "data-call") == last)
        page.get_by_role("toolbar", name="Actions for this reply").get_by_role(
            "button", name="Details"
        ).click()
        page.wait_for_selector("#panel:not([hidden]) #panel-title")
        page.wait_for_selector("#panel [data-call]")
        heading = page.text_content("#panel-title")
        shown = page.get_attribute("#panel [data-call]", "data-call")
        assert (n, shown, "An earlier reply" in heading) == (n, newest, False), heading
        page.get_by_role("complementary").get_by_role("button", name="Close").click()


def test_details_closes_when_the_chat_changes(clarity, page):
    """Details shows a call of the chat on screen. A new chat closes it, with no notice, rather than
    keep the earlier chat's call under "! call-… isn't a call in this conversation.\""""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-call]")
    new_chat(page)
    settled(page)
    assert (page.is_hidden("#panel"), page.text_content("#notice").strip()) == (True, "")


def test_a_details_read_answered_after_a_new_chat_says_nothing(clarity, page):
    """A redraw of Details reads its call, which waits behind any command. Starting a new
    chat just then answers it after the switch: "isn't a call in this conversation". The
    new chat's redraw closes the panel, so that refusal isn't said."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-call]")
    settled(page)
    details: list = []
    page.route("**/view/details*", lambda route: details.append(route))
    page.evaluate("() => { clarity.refresh(); }")  # its Details read is held
    until(page, lambda: len(details) == 1, what="the redraw's Details read held")
    # The new chat's redraws wait at their thread read, so none closes the panel yet.
    threads: list = []
    page.route("**/view/thread*", lambda route: threads.append(route))
    assert page.evaluate("clarity.command('new')")["result"]
    details[0].continue_()  # answered by the new chat
    page.evaluate("clarity.panelDrawn")
    # Continued before unrouting: unroute lets a held read go on, and none goes on twice.
    for route in threads:
        route.continue_()
    page.unroute("**/view/thread*")
    page.unroute("**/view/details*")
    settled(page)
    assert (page.is_hidden("#panel"), page.text_content("#notice").strip()) == (True, "")


def test_a_refused_redraw_on_the_chat_on_screen_is_said(clarity, page):
    """A redraw's refused read is dropped only when /state names another chat. While /state
    still names the chat on screen, the refusal is said: it's an error that lasts."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)
    page.click(".reply.last [data-action=details]")
    page.wait_for_selector("#panel:not([hidden]) [data-call]")
    settled(page)
    page.route(
        "**/view/details*", lambda route: route.fulfill(status=400, body="A made-up refusal.")
    )
    settled(page)  # its redraw reads Details, refused, and then /state
    page.unroute("**/view/details*")
    assert page.text_content("#notice").strip() == "! A made-up refusal."


def test_a_profile_picked_by_keyboard_puts_focus_in_the_message_box(clarity, page):
    """After Enter on a profile, focus goes to the message box as soon as it can. The picker button
    waits while the model starts, so keys pressed there would go nowhere useful; the box takes text
    during a start."""
    _, redirect, backend = clarity
    open_clarity(page, redirect)
    hold_start(backend, 3)
    page.focus("#picker-menu [data-model=tiny]")
    page.keyboard.press("Enter")  # focus on the model's first fetched profile, chat
    page.keyboard.press("End")
    assert focused(page) == "text"
    page.keyboard.press("Enter")
    page.wait_for_selector("#thread [role=status]")  # Starting text…
    until(page, lambda: focused(page) == "message", what="focus in the message box")
    page.keyboard.type("Hi")
    assert page.input_value("#message") == "Hi"
    page.wait_for_selector("#thread .intro")
    assert focused(page) == "message"


# --- Enter during a replay or after a reload, dropped requests, Details and Close ordering


def waits_shown(page) -> bool:
    """#send-waits is shown, not only to a screen reader (.vh hides it visually)."""
    return "vh" not in (page.get_attribute("#send-waits", "class") or "").split()


def test_enter_during_a_replay_says_it_waits_and_sends_nothing(clarity, page):
    """Send during a Replay says "Waits until the command is done." beside Send, sends nothing and
    keeps the text. The redraw after the replay hides the line."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    settled(page)  # no redraw from Hi's reply left to show Stop during the replay
    page.click(".reply.last [data-action=details]")
    backend.replies, backend.piece_delay = [" Slowly," * 10], 0.3
    page.click("#panel [data-action=replay]")
    page.wait_for_selector("#panel [data-action=replay-stop]")
    page.fill("#message", "Not yet")
    page.press("#message", "Enter")
    until(page, lambda: waits_shown(page), what="the wait beside Send")
    assert page.text_content("#send-waits") == "Waits until the command is done."
    page.wait_for_selector("#panel .result", timeout=20_000)  # the replay is done
    page.wait_for_selector("#send-waits.vh", state="attached")
    turns = page.evaluate("clarity.command('state')")["result"]["turns"]
    assert [t["text"] for t in turns if t["role"] == "user"] == ["Hi"]
    assert page.input_value("#message") == "Not yet"


def test_enter_after_a_reload_mid_reply_sends_nothing_and_says_why(clarity, page):
    """After a reload mid-reply, Enter must not send a second message (the guard
    counts Send's hidden state): the reply's wait shows beside Send, and the text stays."""
    _, redirect, backend = clarity
    chat_on(page, redirect, "long")
    backend.replies, backend.piece_delay = [" Slowly," * 14 + " done."], 0.3
    page.evaluate("() => { clarity.command('say', 'Hi'); }")
    page.wait_for_selector("#writing:has-text('Slowly, Slowly,')", state="attached")
    page.reload()
    page.wait_for_selector("#stop", state="visible")
    page.fill("#message", "Not yet")
    page.press("#message", "Enter")
    until(page, lambda: waits_shown(page), what="the wait beside Send")
    assert page.text_content("#send-waits") == "Waits until the reply is done."
    page.wait_for_selector("#stop", state="hidden", timeout=20_000)
    turns = page.evaluate("clarity.command('state')")["result"]["turns"]
    assert [t["text"] for t in turns if t["role"] == "user"] == ["Hi"]
    assert page.input_value("#message") == "Not yet"


def test_a_message_whose_request_drops_says_so_and_gives_the_text_back(clarity, page):
    """The notice says Clarity didn't answer; Send replaces Stop, and the text is back in the
    box."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    page.route("**/command", lambda route: route.abort())
    page.fill("#message", "Hi")
    page.press("#message", "Enter")
    until(page, lambda: page.is_visible("#notice .problem"), what="a notice")
    page.unroute("**/command")
    assert page.text_content("#notice .problem").startswith("! Clarity didn't answer (")
    assert page.is_visible("#send") and page.is_hidden("#stop")
    assert page.input_value("#message") == "Hi"


def test_a_details_view_asked_for_after_a_redraw_s_still_wins(clarity, page):
    """Details for B is clicked and held, then a redraw of the open panel (A) is asked for. A redraw
    never outranks a panel you asked for that's still on its way, so the panel shows B, as clicked.
    """
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    say(page, "Again")
    until(page, lambda: page.locator(".reply.early").count() == 1, what="two replies")
    page.wait_for_selector(".reply.last .tb")
    earlier = page.get_attribute(".reply.early", "data-call")
    newest = page.get_attribute(".reply.last", "data-call")
    page.click(".reply.last [data-action=details]")  # A: the newest reply
    page.wait_for_selector(f"#panel [data-call='{newest}']")
    held: list = []
    page.route(f"**/view/details?call={earlier}", lambda route: held.append(route))
    page.click(".reply.early [data-action=details]", force=True)  # B, held
    until(page, lambda: bool(held), what="B's view on its way")
    page.evaluate("clarity.refresh()")  # a redraw of the open panel (A) lands first
    held[0].continue_()
    page.unroute(f"**/view/details?call={earlier}")
    until(  # B, as clicked
        page,
        lambda: page.get_attribute("#panel [data-call]", "data-call") == earlier,
        what="Details for the reply clicked",
    )


def test_a_panel_closed_while_its_view_was_on_the_way_stays_closed(clarity, page):
    """Closing Settings counts as newer than a clicked Details view still on its way in, so the view
    doesn't reopen Settings."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click("#composer-row [data-action=settings]")  # a panel, open, to close
    page.wait_for_selector("#panel:not([hidden])")
    held: list = []
    page.route("**/view/details*", lambda route: held.append(route))
    page.click(".reply.last [data-action=details]")
    until(page, lambda: bool(held), what="Details' view on its way")
    page.click("#panel [data-action=panel-close]")
    with page.expect_event("requestfinished", lambda r: "/view/details" in r.url):
        held[0].continue_()
    page.wait_for_timeout(500)  # shows nothing happens: the late view doesn't reopen it
    assert page.is_hidden("#panel")


def test_a_refusal_command_already_handled_isnt_called_a_dropped_connection(clarity, context):
    """A message sent from a tab that's no longer live gets a 409. The page shows "Use it here"
    only, not also "Clarity didn't answer (not the live tab).\""""
    _, redirect, _ = clarity
    found = re.search(r'url=([^"]+)"', redirect.read_text(encoding="utf-8"))
    assert found
    first, second = context.new_page(), context.new_page()
    first.goto(found.group(1))
    first.wait_for_selector("body[data-page=ready]")
    pick(first, "text")
    first.wait_for_selector("#thread .intro")
    second.goto(found.group(1))
    second.wait_for_selector("body[data-page=not-live]")
    second.click("#use-here")
    second.wait_for_selector("body[data-page=ready]")
    first.evaluate("() => write('say', 'Hi', 'Hi')")  # the first tab sends anyway
    first.wait_for_selector("body[data-page=not-live]")
    assert "didn't answer" not in first.text_content("#notice")


def test_a_start_whose_request_drops_says_so_and_focuses_the_picker(clarity, page):
    """A dropped start request is said in a notice, and focus goes back to the picker button, to
    choose again, not to the message box."""
    _, redirect, _ = clarity
    open_clarity(page, redirect)
    page.route("**/command", lambda route: route.abort())
    pick(page, "text")
    until(page, lambda: page.is_visible("#notice .problem"), what="a notice")
    page.unroute("**/command")
    assert page.text_content("#notice .problem").startswith("! text didn’t start. Clarity didn't")
    until(page, lambda: focused(page) == "picker-button", what="focus on the picker")


def test_a_rename_whose_request_drops_says_so(clarity, page):
    """A dropped rename request says "Clarity didn't answer (…)" in a notice."""
    _, redirect, _ = clarity
    chat_on(page, redirect)
    say(page, "Hi")
    page.wait_for_selector(".reply.last .tb")
    page.click("#title")
    page.click("#title-menu [data-action=rename]")
    page.fill("#rename-text", "A new title")
    page.route("**/command", lambda route: route.abort())
    page.press("#rename-text", "Enter")
    until(page, lambda: page.is_visible("#notice .problem"), what="a notice")
    page.unroute("**/command")
    assert page.text_content("#notice .problem").startswith("! Clarity didn't answer (")


def test_a_compare_card_s_bookmark_marks_its_reply(clarity, page):
    """The thread's bookmark and popover on each Compare card."""
    _, redirect, backend = clarity
    chat_on(page, redirect)
    make_three(page, backend)
    open_replies(page)
    page.click(".listpop [data-action=compare]")
    page.wait_for_selector("#compare .cmp-cards")
    first = page.evaluate("clarity.command('compare')")["result"]["replies"][0]["call_id"]
    card = f'#compare .card[data-call="{first}"]'
    page.click(f"{card} [data-action=marks]")
    page.wait_for_selector(f"{card} .pop:not([hidden])")
    page.click(f"{card} .pop [data-action=mark]")
    page.wait_for_selector(f"{card} .pop:not([hidden]) :text('Marked:')")
    assert "marked" in (page.get_attribute(f"{card} .bm", "class") or "")
    marks = page.evaluate("clarity.command('compare')")["result"]["replies"][0]["marks"]
    assert [m["label"] for m in marks] == ["interesting"]
    assert page.is_visible("#compare")  # still comparing


# --- menus that open up from the message box fit in the window


def fits_above(page, menu: str, scroller: str | None = None) -> None:
    """A menu that opens up from the message box fits in the window: its top is inside it,
    and a list too long for the room scrolls (the menu, or `scroller` inside it)."""
    box = page.eval_on_selector(
        menu,
        "(m, s) => { const l = s ? m.querySelector(s) : m;"
        " return {top: m.getBoundingClientRect().top, scrolls: l.scrollHeight > l.clientHeight}; }",
        scroller,
    )
    assert box["scrolls"], f"{menu}'s list doesn't fill the room, so this tests nothing"
    assert box["top"] >= 0, f"{menu}'s top is {box['top']:.0f} px, above the window"


def test_a_long_picker_opens_inside_a_short_window(clarity, page):
    _, redirect, _ = clarity
    root = redirect.parent.parent
    for n in range(14):
        (root / "profiles" / f"plain{n:02}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    page.set_viewport_size({"width": 1280, "height": 420})
    chat_on(page, redirect)
    page.click("#picker-button")
    picker_read(page)
    page.click("#picker-menu [data-model=tiny]")
    # At 420 px the list's least height doesn't fit beside the title and the memory note, so the
    # picker is short: the screen scrolls its title, filter box, rows and note as one.
    assert "short" in (page.get_attribute("#picker-menu", "class") or "").split()
    fits_above(page, "#picker-menu", ".pk-screen:not([hidden])")


PICKER_PARTS = """menu => {
  const screen = menu.querySelector(".pk-screen:not([hidden])");
  const list = screen.querySelector(".pk-list");
  return {
    max: parseFloat(menu.style.maxHeight),
    chrome: menu.offsetHeight - screen.clientHeight,
    fixed: screen.scrollHeight - list.offsetHeight,
    row: list.querySelector(".pk-p").offsetHeight,
    shown: list.clientHeight,
    top: menu.getBoundingClientRect().top,
  };
}"""


def test_a_picker_too_short_for_its_head_still_shows_a_whole_row(clarity, page):
    """A window just short enough that the screen's title, filter box and memory line fill
    the picker: its list keeps room for a row, and the screen scrolls."""
    _, redirect, _ = clarity
    root = redirect.parent.parent
    for n in range(14):
        (root / "profiles" / f"plain{n:02}.toml").write_text(TEXT_PROFILE, encoding="utf-8")
    page.set_viewport_size({"width": 1280, "height": 420})
    chat_on(page, redirect)
    page.click("#picker-button")
    picker_read(page)
    page.click("#picker-menu [data-model=tiny]")
    tall = page.eval_on_selector("#picker-menu", PICKER_PARTS)
    # The room that leaves the list half a row, and the window height that gives it: the
    # room moves one for one with the window's height.
    room = tall["chrome"] + tall["fixed"] + tall["row"] // 2
    assert room >= 120, f"{tall}: the head fits the picker's least height, so this tests nothing"
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 1280, "height": 420 - round(tall["max"] - room)})
    page.click("#picker-button")
    picker_read(page)
    page.click("#picker-menu [data-model=tiny]")
    short = page.eval_on_selector("#picker-menu", PICKER_PARTS)
    assert short["max"] < tall["chrome"] + tall["fixed"] + tall["row"], (tall, short)
    assert short["top"] >= 0, short
    assert short["shown"] >= short["row"], f"the list shows {short['shown']} px of a row: {short}"
