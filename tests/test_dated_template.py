"""A chat template that writes today's date (`strftime_now`) renders the profile's
`template_date` instead: a date, or "today", taken when the chat starts and logged. Without
the key, such a template is refused.

No shipped template calls strftime_now, so these use made-up templates. Made-up text only.
"""

from __future__ import annotations

import ast
import json
import threading
from datetime import datetime
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from transformers.utils import chat_template_utils

from clarity_chat import maker, profiles, render, web
from clarity_chat.batch import run_batch
from clarity_chat.cli import ChatLoop, format_settings
from clarity_chat.commands import settings_view
from clarity_chat.export import export_log
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from clarity_chat.render import Tokenizer, chat_messages, render_chat, template_own_text
from clarity_chat.session import Session
from tests.conftest import CHAT_PROFILE as CHAT_TOML
from tests.conftest import REPO, TOY_TEMPLATE, build_tokenizer
from tests.fakes import FakeBackend
from tests.test_export import read_export, without_spans
from tests.test_json_chat import line, run
from tests.test_maker_render import hf_root, pairs_file
from tests.test_maker_render import profile as maker_profile
from tests.test_maker_render import session_for as maker_session
from tests.test_thinking_call import HARMONY_REPLY
from tests.test_thinking_prompt import real
from tests.test_web import ORIGIN, PORT, SECRET, command

SRC = REPO / "src"
DATED = '{{ strftime_now("%d %b %Y") }}\n' + TOY_TEMPLATE
# The date only when the caller gives none.
DATE_IF_NONE = (
    "{%- if not date_string is defined %}"
    '{%- set date_string = strftime_now("%d %b %Y") %}'
    "{%- endif %}Today: {{ date_string }}\n" + TOY_TEMPLATE
)
LATE = "{% if messages | length > 3 %}{{ strftime_now('%Y') }}{% endif %}" + TOY_TEMPLATE
# Later than the start's probes look: from the fourth message of a chat with a system message.
LATER = "{% if messages | length > 7 %}{{ strftime_now('%Y') }}{% endif %}" + TOY_TEMPLATE
FOUR = (" R1.", " R2.", " R3.", " R4.")
PIN = 'template_date = "2026-11-30"\n'

REFUSED = "this model's chat template writes today's date into the prompt"
NOT_A_DATE = 'template_date must be a date as YYYY-MM-DD, or "today".'
NO_DATE = "The chat template writes no date, so template_date changes nothing."
UNDATED_CALL = "the chat template writes the date, and the call was logged before Clarity pinned it"
NOT_PINNED = "This chat's template writes today's date, and the chat was logged before"
NOT_PINNED_IN_FULL = (
    "This chat's template writes today's date, and the chat was logged before Clarity pinned "
    "it. Start a new chat on a profile with template_date to go on."
)


@pytest.fixture
def clock(monkeypatch) -> list[str]:
    """The machine's clock, on a day no pin names: each read is noted, so a test can hold
    that none happened."""
    reads: list[str] = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN206
            reads.append("now")
            return cls(2031, 5, 17, 9, 30)

    monkeypatch.setattr(chat_template_utils, "datetime", Clock)
    return reads


def tokenizer_for(tmp_path_factory, template: str) -> Tokenizer:
    return build_tokenizer(tmp_path_factory.mktemp("tok-dated"), True, True, template)


@pytest.fixture(scope="module")
def dated_tokenizer(tmp_path_factory) -> Tokenizer:
    return tokenizer_for(tmp_path_factory, DATED)


def write(root: Path, name: str, text: str) -> None:
    (root / "profiles" / f"{name}.toml").write_text(text, encoding="utf-8")


def session_on(root: Path, tokenizer: Tokenizer, replies=(" R1.", " R2.", " R3.")) -> Session:
    backend = FakeBackend(list(replies), tokenizer=tokenizer)
    return Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)


@pytest.fixture
def dated(fetched_root, dated_tokenizer) -> Session:
    """A session on DATED with three profiles: "pinned" (2026-11-30), "today", and "chat",
    which has no template_date."""
    write(fetched_root, "pinned", PIN + CHAT_TOML)
    write(fetched_root, "today", 'template_date = "today"\n' + CHAT_TOML)
    return session_on(fetched_root, dated_tokenizer)


def sent(session: Session) -> list:
    """What the session's fake backend was asked to generate."""
    assert isinstance(session.backend, FakeBackend)
    return session.backend.calls


def refusal(start) -> str:
    """The refusal `start` raises, or "" if it raised none."""
    try:
        start()
    except ConfigError as e:
        return str(e)
    return ""


def start(session: Session, name: str):
    """A new chat on profile `name`, which must start."""
    error = refusal(lambda: session.new_conversation(name))
    assert not error, error
    return session.conversation


def loaded(root: Path, name: str):
    """Profile `name` as Clarity loads it, which must load."""
    found: list = []
    error = refusal(lambda: found.append(load_profile(root, name, load_defaults(root))))
    assert not error, error
    return found[0]


def calls(path: Path) -> list[dict]:
    return [r for r in read_records(path) if r["type"] == "call"]


def test_the_prompt_holds_the_pinned_date_on_another_day(dated, clock):
    """Fails if Transformers stops caching compiled templates by their text: the pin is set
    on the cached one."""
    start(dated, "pinned")
    record = dated.say("Hi").record
    assert record["prompt_text"].startswith("30 Nov 2026\n"), record["prompt_text"]
    assert record["template"].get("date") == "2026-11-30"


def test_every_render_in_a_pinned_chat_leaves_the_clock_alone(dated, dated_tokenizer, clock):
    conversation = start(dated, "pinned")
    record = dated.say("Hi").record  # the prompt and the span placeholders
    assert isinstance(record["message_spans"], list), record["message_spans"]  # it rebuilds
    dated.room().tokens("More")
    new = dated.new_chat("pinned")
    assert new is not None
    dated.room(new).tokens("Hi")
    template_own_text(dated_tokenizer, conversation.profile, "30 Nov 2026\n", "system")
    log = conversation.log.path
    without_spans(log)  # so the export renders each call again, under its own date
    _, rows = read_export(Path(export_log(dated, log)["path"]))
    assert isinstance(rows[0]["message_spans"], list), rows[0]["message_spans"]
    assert clock == []


def test_only_the_helper_calls_apply_chat_template():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if isinstance(function, ast.FunctionDef):
                found += [
                    (path.name, function.name)
                    for node in ast.walk(function)
                    if isinstance(node, ast.Attribute) and node.attr == "apply_chat_template"
                ]
    assert found == [("render.py", "render_template")]


def test_a_later_render_without_a_pin_does_not_see_an_earlier_one(dated, dated_tokenizer, clock):
    pinned, undated = loaded(dated.root, "pinned"), loaded(dated.root, "chat")
    assert render_chat(dated_tokenizer, pinned, [("user", "Hi")]).startswith("30 Nov 2026")
    # A render outside Clarity's helper, as Transformers would make it: the machine's clock.
    hi = [{"role": "user", "content": "Hi"}]
    outside = dated_tokenizer.tok.apply_chat_template(hi, tokenize=False)
    assert (outside[:11], clock) == ("17 May 2031", ["now"])
    assert REFUSED in refusal(lambda: render_chat(dated_tokenizer, undated, [("user", "Hi")]))


def test_a_render_on_another_thread_waits_for_the_pinned_one(dated, dated_tokenizer, clock):
    """The second thread renders while the first is inside its template, at strftime_now: it
    must neither see the first one's date nor leave it in place."""
    helper = getattr(render, "render_template", None)
    assert helper is not None, "one helper renders every chat template"
    pinned, undated = loaded(dated.root, "pinned"), loaded(dated.root, "chat")
    seen: dict = {}
    threads: list[threading.Thread] = []

    def other() -> None:
        seen["error"] = refusal(lambda: render_chat(dated_tokenizer, undated, [("user", "Hi")]))

    def pinned_clock(form: str) -> str:
        thread = threading.Thread(target=other)
        thread.start()
        thread.join(0.2)
        seen["waited"] = thread.is_alive()
        threads.append(thread)
        return "PINNED"

    messages = chat_messages(pinned, [("user", "Hi")])
    text = helper(dated_tokenizer, pinned, messages, True, clock=pinned_clock)
    threads[0].join(5)
    assert text.startswith("PINNED") and seen["waited"]
    assert REFUSED in seen["error"]


def test_two_chats_with_two_dates_render_two_prompts(dated, fetched_root, clock):
    write(fetched_root, "later", 'template_date = "2026-12-24"\n' + CHAT_TOML)
    start(dated, "pinned")
    first = dated.say("Hi").record["prompt_text"]
    start(dated, "later")
    second = dated.say("Hi").record["prompt_text"]
    assert (first[:12], second[:12]) == ("30 Nov 2026\n", "24 Dec 2026\n")


def test_today_is_logged_and_a_resumed_chat_keeps_it(dated, clock, monkeypatch):
    monkeypatch.setattr(profiles, "today", lambda: "2026-12-01", raising=False)
    conversation = start(dated, "today")
    first = dated.say("Hi").record
    log = conversation.log.path
    assert next(read_records(log)).get("template_date") == "2026-12-01"
    assert first["template"].get("date") == "2026-12-01"
    assert first["prompt_text"].startswith("01 Dec 2026\n")
    monkeypatch.setattr(profiles, "today", lambda: "2026-12-02", raising=False)
    start(dated, "pinned")
    resumed = dated.resume(log)
    assert resumed["render"]["identical"], resumed["render"]
    assert dated.say("More").record["prompt_text"].startswith("01 Dec 2026\n")
    without_spans(log)  # the export renders each call again, under its own date
    _, rows = read_export(Path(export_log(dated, log)["path"]))
    assert all(isinstance(row["message_spans"], list) for row in rows), rows


def test_a_batch_runs_conversations_share_one_date(
    dated, dated_tokenizer, fetched_root, clock, monkeypatch
):
    days = iter(f"2026-12-{d:02}" for d in range(1, 29))
    monkeypatch.setattr(profiles, "today", lambda: next(days), raising=False)
    write(fetched_root, "today2", 'template_date = "today"\n' + CHAT_TOML.replace("brief", "kind"))
    (fetched_root / "openings.txt").write_text("One.\n---\nTwo.\n", encoding="utf-8")
    run_dir = fetched_root / "runs" / "run-test"
    backend = FakeBackend([" R."] * 4, tokenizer=dated_tokenizer)
    session = Session(
        fetched_root,
        backend=backend,
        logs_dir=run_dir,
        tokenizer_loader=lambda r, v: dated_tokenizer,
    )
    openings, names = fetched_root / "openings.txt", ["today", "today2"]
    error = refusal(
        lambda: run_batch(session, "run-test", run_dir, openings, names, 1, lambda text: None)
    )
    assert not error, error
    logged = calls(run_dir / "calls.jsonl")
    dates = {c["template"].get("date") for c in logged}
    assert len(logged) == 4 and len(dates) == 1 and None not in dates, dates
    assert clock == []  # the room check and every call rendered the run's date


def test_the_vector_makers_render_uses_the_pin(root, tmp_path, dated_tokenizer, clock):
    session = maker_session(hf_root(root), dated_tokenizer)
    prepared = maker.prepare(session, maker_profile(root, extra=PIN))
    rendered = maker.render_pairs(prepared, pairs_file(tmp_path), 4096)
    assert rendered and all(r.text.startswith("30 Nov 2026\n") for r in rendered)
    assert clock == []


# --- refusals, and the start warning


def test_a_dated_template_without_the_key_is_refused_and_nothing_starts(dated):
    error = refusal(lambda: dated.new_conversation("chat"))
    assert REFUSED in error and "Profile chat:" in error, error
    assert dated.conversation is None and sent(dated) == []


@pytest.fixture(scope="module")
def if_none_tokenizer(tmp_path_factory) -> Tokenizer:
    return tokenizer_for(tmp_path_factory, DATE_IF_NONE)


def test_a_template_that_asks_only_when_a_variable_is_unset(fetched_root, if_none_tokenizer):
    given = CHAT_TOML + '\n[template_kwargs]\ndate_string = "1 Jan 2000"\n'
    write(fetched_root, "given", given)
    session = session_on(fetched_root, if_none_tokenizer)
    assert REFUSED in refusal(lambda: session.new_conversation("chat"))
    start(session, "given")
    assert session.say("Hi").record["prompt_text"].startswith("Today: 1 Jan 2000\n")


def test_a_template_that_asks_from_a_later_message_is_refused_at_that_call(
    fetched_root, tmp_path_factory, clock
):
    session = session_on(fetched_root, tokenizer_for(tmp_path_factory, LATER), FOUR)
    start(session, "chat")
    for text in ("Hi", "More", "Again"):
        session.say(text)
    assert REFUSED in refusal(lambda: session.say("Once more"))
    assert len(sent(session)) == 3  # nothing was sent


def test_a_template_that_asks_only_in_a_longer_chat_is_seen_when_the_chat_starts(
    fetched_root, tmp_path_factory
):
    """The start's probe renders a longer made-up chat too: pinned, the date is no warning;
    not pinned, the chat is refused before anything is sent."""
    session = session_on(fetched_root, tokenizer_for(tmp_path_factory, LATE))
    write(fetched_root, "pinned", PIN + CHAT_TOML)
    warnings = start(session, "pinned").warnings
    assert (NO_DATE in warnings, refusal(lambda: session.new_conversation("chat"))) == (
        False,
        render.undated("chat"),
    )


@pytest.mark.parametrize(
    "value", ['"30-11-2026"', "20261130", '"tomorrow"', '"2026-02-30"', "2026-11-30T10:00:00"]
)
def test_template_date_must_be_a_date_or_today(dated, fetched_root, value):
    write(fetched_root, "bad", f"template_date = {value}\n" + CHAT_TOML)
    error = refusal(lambda: dated.new_conversation("bad"))
    assert f"Profile bad: {NOT_A_DATE}" in error, error


def test_a_date_without_quotes_is_taken_as_the_same_date(dated, fetched_root, clock):
    """TOML reads 2026-11-30 without quotes as a date, not a string."""
    write(fetched_root, "bare", "template_date = 2026-11-30\n" + CHAT_TOML)
    assert refusal(lambda: dated.new_conversation("bare")) == ""
    record = dated.say("Hi").record
    assert record["prompt_text"].startswith("30 Nov 2026\n"), record["prompt_text"]
    assert record["template"].get("date") == "2026-11-30"


def test_a_template_that_writes_no_date_warns_that_the_key_changes_nothing(
    fetched_root, chat_tokenizer
):
    write(fetched_root, "pinned", PIN + CHAT_TOML)
    session = session_on(fetched_root, chat_tokenizer)
    conversation = start(session, "pinned")
    assert NO_DATE in conversation.warnings
    assert "date" not in session.say("Hi").record["template"]
    view = settings_view(session)
    assert view.get("template_date") is None and "template's date" not in format_settings(view)


# --- what /settings says


@pytest.mark.parametrize(
    ("profile", "line"),
    [
        ("pinned", "The template's date: 2026-11-30 (from the profile)"),
        ("today", "The template's date: 2026-12-01 (today, when this chat started)"),
    ],
)
def test_settings_say_the_date(dated, monkeypatch, profile, line):
    monkeypatch.setattr(profiles, "today", lambda: "2026-12-01", raising=False)
    start(dated, profile)
    assert line in format_settings(settings_view(dated))


# --- templates with no date, and text mode


def test_a_template_with_no_date_call_renders_as_before(olmo_tokenizer):
    """Every shipped chat profile's template arguments, on OLMo 3 Instruct's template: the
    helper's render is Transformers' own, byte for byte."""
    defaults = load_defaults(REPO)
    turns = [("user", "Hi"), ("assistant", "Hello."), ("user", "More")]
    for path in sorted((REPO / "profiles").glob("*.toml")):
        profile = load_profile(REPO, path.stem, defaults)
        if profile.mode != "chat":
            continue
        expected = olmo_tokenizer.tok.apply_chat_template(
            chat_messages(profile, turns),
            tokenize=False,
            add_generation_prompt=True,
            **profile.template_kwargs,
        )
        assert render_chat(olmo_tokenizer, profile, turns) == expected, path.name


def test_a_text_mode_profile_is_never_probed(fetched_root, dated_tokenizer):
    session = session_on(fetched_root, dated_tokenizer)
    assert session.new_conversation("text").warnings == []


# --- a template that doesn't parse

BROKEN = "{% if x %}unclosed" + TOY_TEMPLATE  # doesn't parse
FAILED = "the chat template failed"


@pytest.fixture
def broken(fetched_root, chat_tokenizer, tmp_path_factory):
    """A session whose "broken" profile takes its template from a repo whose template
    doesn't parse; "broken-kwargs" is the same with a template_kwargs key, so unread_kwargs
    parses it too. Every other profile uses the toy template."""
    bad = build_tokenizer(tmp_path_factory.mktemp("tok-broken"), True, True, BROKEN)
    text = 'template_repo = "test/broken"\ntemplate_revision = "' + "a" * 40 + '"\n' + CHAT_TOML
    profiles = fetched_root / "profiles"
    (profiles / "broken.toml").write_text(text, encoding="utf-8")
    (profiles / "broken-kwargs.toml").write_text(
        text + "\n[template_kwargs]\nx = 1\n", encoding="utf-8"
    )
    backend = FakeBackend([" R1.", " R2."], tokenizer=chat_tokenizer)
    return Session(
        fetched_root,
        backend=backend,
        tokenizer_loader=lambda r, v: bad if r == "test/broken" else chat_tokenizer,
    )


@pytest.mark.parametrize("profile", ["broken", "broken-kwargs"])
def test_a_template_that_does_not_parse_is_refused_at_start(broken, profile):
    """A template that doesn't parse is refused at start with Clarity's sentence, not jinja2's
    error; with template_kwargs, unread_kwargs parses it first and refuses the same way."""
    with pytest.raises(Exception) as caught:
        broken.new_conversation(profile)
    assert isinstance(caught.value, ConfigError), repr(caught.value)
    assert FAILED in str(caught.value)


def test_the_terminal_says_so_and_goes_on(broken):
    output: list[str] = []
    loop = ChatLoop(broken, "chat", read=lambda default: "", write=output.append)
    loop.start()
    try:
        handled = loop.handle("/profile broken")
    except Exception as e:  # noqa: BLE001 (the failure is the escape itself)
        pytest.fail(f"/profile raised {e!r}")
    assert handled and FAILED in "".join(output)
    assert loop.handle("still here") and broken.conversation is not None


def test_json_says_so_and_goes_on(broken):
    events = run(broken, [line("profile", "chat"), line("profile", "broken"), line("state")])
    assert not any(e.get("stopped") for e in events), events
    assert any(e.get("event") == "error" and FAILED in e["message"] for e in events), events
    assert any(e.get("command") == "state" and e.get("result") for e in events)


def test_the_pages_picker_says_so_and_goes_on(broken):
    app = web.make_app(broken, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
        command(client, "profile", "chat")
        answer = command(client, "profile", "broken").json()
        assert not answer.get("stopped") and FAILED in str(answer.get("error")), answer
        assert command(client, "state").json().get("result")


def test_both_start_warnings_together(fetched_root, chat_tokenizer):
    """An unread template_kwargs key and a date the template never writes give both."""
    write(fetched_root, "both", PIN + CHAT_TOML + '\n[template_kwargs]\ngreting = "hey"\n')
    warnings = start(session_on(fetched_root, chat_tokenizer), "both").warnings
    assert NO_DATE in warnings
    assert any("never reads template_kwargs ['greting']" in w for w in warnings), warnings


# --- a chat logged before the pin


def logged_before_the_pin(log: Path) -> None:
    """Rewrite a pinned chat's log as a Clarity before template_date wrote it."""
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("template_date", None)
        if "profile" in row:
            row["profile"]["toml"] = row["profile"]["toml"].replace(PIN, "")
        if row["type"] == "call":
            row["template"].pop("date", None)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_a_logged_template_date_that_isn_t_a_date_is_refused_at_resume(dated, clock):
    """A log is untrusted: its date is checked before any render reads it."""
    conversation = start(dated, "pinned")
    dated.say("Hi")
    log = conversation.log.path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "conversation":
            row["template_date"] = "x"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    start(dated, "pinned")
    error = refusal(lambda: dated.resume(log))
    assert error == f"{log}: the conversation record's template_date isn't a date.", error


def test_a_chat_logged_before_the_pin_opens_replays_and_exports(dated, clock):
    conversation = start(dated, "pinned")
    dated.say("Hi")
    log = conversation.log.path
    logged_before_the_pin(log)
    write(dated.root, "pinned", CHAT_TOML)  # the file as it was then
    start(dated, "today")
    resumed = dated.resume(log)
    # No render check: the template can't render this chat without a date.
    assert (resumed["render"], resumed.get("date_not_logged")) == (None, True), resumed
    differ = [i["text"] for i in dated.conversation.resume_differ["items"]]
    assert any(NOT_PINNED in text for text in differ), differ
    assert not any("has changed since" in text for text in differ), differ
    replay = dated.replay_current()  # the fake's next reply differs; the prompt is the log's
    assert replay["type"] == "replay" and replay["checks"]["prompt_echo"]["ok"], replay
    without_spans(log)  # so the export renders the call again
    _, rows = read_export(Path(export_log(dated, log)["path"]))
    assert len(rows) == 1
    # Not the send refusal's advice: no profile change helps a call already logged.
    assert rows[0]["message_spans"] == {"unavailable": UNDATED_CALL}, rows[0]["message_spans"]
    # A new message or reply gets the resume sentence: setting template_date can't help here.
    assert refusal(lambda: dated.say("More")) == NOT_PINNED_IN_FULL
    assert refusal(lambda: dated.regen()) == NOT_PINNED_IN_FULL


def test_a_chat_logged_before_the_pin_on_a_late_asking_template_gets_the_resume_sentence(
    fetched_root, tmp_path_factory, clock
):
    """A template that asks for the date only in a longer chat passes the start's probe, so
    the profile looks undated. A chat logged with no date on it still can't take a date:
    a new message gets the resume sentence, and what differs doesn't advise setting
    template_date, which can't help a chat already logged."""
    session = session_on(fetched_root, tokenizer_for(tmp_path_factory, LATER), FOUR)
    write(fetched_root, "pinned", PIN + CHAT_TOML)
    conversation = start(session, "pinned")
    for text in ("Hi", "More", "Again", "Once more"):  # the last call is dated
        session.say(text)
    log = conversation.log.path
    logged_before_the_pin(log)
    write(fetched_root, "pinned", CHAT_TOML)  # the file as it was then
    start(session, "chat")
    session.resume(log)
    assert session.conversation is not None and session.conversation.resume_differ is not None
    differ = [i["text"] for i in session.conversation.resume_differ["items"]]
    advice = [text for text in differ if "Set template_date" in text]
    assert (advice, refusal(lambda: session.say("Again"))) == ([], NOT_PINNED_IN_FULL)


def test_gpt_oss_s_own_template_takes_the_pinned_date(fetched_root, tmp_path, clock):
    """The shipped template, which writes "Current date:" into its own system message."""
    tokenizer = real(tmp_path, "gpt-oss-20b")
    session = session_on(fetched_root, tokenizer, [HARMONY_REPLY])
    assert REFUSED in refusal(lambda: session.new_conversation("chat"))
    write(fetched_root, "pinned", PIN + CHAT_TOML)
    start(session, "pinned")
    record = session.say("Hi").record
    assert "Current date: 2026-11-30" in record["prompt_text"]
    assert record["template"].get("date") == "2026-11-30"
    assert isinstance(record["message_spans"], list), record["message_spans"]
    assert clock == []
