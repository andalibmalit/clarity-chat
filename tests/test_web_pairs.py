"""Steer a model, offline: the `pairs` view, drawn from /pairs."""

from __future__ import annotations

import html
import json
import re
import shutil
import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from clarity_chat import maker, web
from clarity_chat.backends import BackendError
from clarity_chat.models import read_lock, write_lock_entry
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests import test_steer_command
from tests.conftest import CHAT_PROFILE, fake_fetch
from tests.fakes import FakeBackend
from tests.test_maker_render import PAIRS, hf_root, profile
from tests.test_pairs_command import LIST
from tests.test_steer_command import DESCRIPTION, DRAFT
from tests.test_transformers import GPU
from tests.test_vector_make_command import project, scratch  # noqa: F401 - fixtures, by name
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET
from tests.test_web import command as post


@pytest.fixture
def page(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client, fetched_root


def pairs_view(client, **params) -> str:
    response = client.get("/view/pairs", params=params, headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    return html.unescape(response.text)


def test_the_view_is_headed_steer_a_model_with_no_chat_open(page):
    client, _ = page
    assert "Steer a model" in pairs_view(client)


def saved(root, name: str, text: str) -> None:
    folder = root / "local" / "pairs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.toml").write_text(text, encoding="utf-8", newline="")


def raw_view(client, **params):
    return client.get("/view/pairs", params=params, headers={**AUTH, **SAME})


def box(fragment: str) -> str:
    """The text box's text, as the browser reads it: the one newline after the tag dropped."""
    inside = fragment.split('<textarea id="pairs-text"')[1].split(">", 1)[1]
    text = inside.split("</textarea>")[0]
    return html.unescape(text.removeprefix("\n"))


def test_with_no_pairs_files_the_editor_is_folded_empty_and_save_waits(page):
    client, _ = page
    fragment = raw_view(client).text
    assert '<details class="pairs-own" id="pairs-own">' in fragment  # folded
    assert "Write or edit pairs yourself" in fragment
    assert "Clarity makes a vector from the average difference between their two sides." in fragment
    assert 'data-action="pairs-open"' not in fragment  # nothing to open
    assert 'id="pairs-name" value=""' in fragment and box(fragment) == ""
    assert 'id="pairs-save" aria-disabled="true"' in fragment  # Save waits


def test_the_open_list_names_each_file_that_passes_the_name_rule(page):
    client, root = page
    for name in ("brief", "warm-2", "bad name", "dot.ted"):
        saved(root, name, "description = 'x'\n")
    (root / "local" / "pairs" / "folder.toml").mkdir()
    fragment = raw_view(client).text
    listed = [line.split('data-name="')[1].split('"')[0] for line in fragment.split("<button")[1:]
              if 'data-action="pairs-open"' in line]  # fmt: skip
    assert listed == ["brief", "warm-2"]
    assert 'aria-pressed="true"' not in fragment.split('id="pairs-own"')[1]  # none open
    assert '<details class="pairs-own" id="pairs-own">' in fragment


def test_one_file_open_unfolds_the_editor_with_its_name_and_exact_text(page):
    client, root = page
    text = "\ndescription = 'Brief replies.'\r\nauthor = 'me'\n"  # a first line end, a CRLF
    saved(root, "brief", text)
    saved(root, "other", "x")
    fragment = raw_view(client, name="brief").text
    assert '<details class="pairs-own" id="pairs-own" open>' in fragment
    assert 'id="pairs-name" value="brief"' in fragment
    assert 'data-name="brief" aria-pressed="true"' in fragment
    assert 'data-name="other" aria-pressed="false"' in fragment
    assert box(fragment) == text


def test_the_files_text_is_escaped_in_the_box_and_kept_exactly(page):
    client, root = page
    text = "description = '</textarea><script>alert(1)</script>'\nauthor = 'a‮b'\n"
    saved(root, "hostile", text)
    fragment = raw_view(client, name="hostile").text
    assert "<script>" not in fragment and "&lt;/textarea&gt;" in fragment
    assert box(fragment) == text  # the direction control too, so Save keeps it


def test_a_file_that_cant_be_opened_says_why_with_the_box_empty(page):
    client, _ = page
    fragment = pairs_view(client, name="gone")
    assert "No pairs file named gone in local/pairs/, which has none yet." in fragment
    assert 'id="pairs-name" value=""' in fragment and box(fragment) == ""


@pytest.mark.parametrize("name", ["../brief", "a b", "brief.toml", ""])
def test_a_name_that_breaks_the_rule_is_a_400(page, name):
    client, root = page
    saved(root, "brief", "x")
    response = raw_view(client, name=name)
    assert response.status_code == 400, response.text
    assert response.text == maker.NAME_RULE


# --- What the model reads ---------------------------------------------------------------------


@pytest.fixture
def hf_page(root, chat_tokenizer):
    """A root with a Transformers chat profile, hf-chat, and the pairs file brief."""
    hf_root(root)
    profile(root, extra="ctx_size = 256")
    saved(root, "brief", PAIRS)
    backend = FakeBackend([" Hello!"], tokenizer=chat_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client, root


def test_an_open_file_shows_what_the_model_reads_with_a_choice_per_profile(hf_page):
    client, _ = hf_page
    fragment = raw_view(client, name="brief").text
    assert '<h3 class="pairs-h" id="pairs-reads-h">What the model reads</h3>' in fragment
    assert 'data-reads="hf-chat" aria-pressed="false"' in fragment
    chosen = raw_view(client, name="brief", profile="hf-chat").text
    assert 'data-reads="hf-chat" aria-pressed="true"' in chosen
    assert "What the model reads" not in raw_view(client).text  # no file open


@pytest.mark.parametrize("name", ["../hf-chat", "hf-chat.toml", ".hidden", ""])
def test_a_profile_that_isnt_a_name_is_a_400(hf_page, name):
    client, _ = hf_page
    response = raw_view(client, name="brief", profile=name)
    assert response.status_code == 400, response.text
    assert response.text == "That isn't a profile name."


ABOUT = [
    "Pairs: 2 system pairs × 2 messages × 2 openings.",
    '"Plain replies against ornate ones." Written by me, as the pairs file says.',
]
EACH = "Each pair, as hf-chat would send it (each prompt is read at its last token):"
NO_MAKE = (
    "Making a vector reads a model on the Transformers backend, and no chat profile here uses it."
)
SAVED_FILE = "What the model reads shows the saved file. Save to see your changes."


def command(client, args: str) -> dict:
    """/pairs ARGS, as the page sends it: its `result`, or a refusal's `error`."""
    return post(client, "pairs", args).json()


def shown_prompts(fragment: str) -> list[str]:
    """Each prompt's text in What the model reads, in order, as the page shows it."""
    parts = fragment.split('<pre class="pairs-prompt">')[1:]
    return [html.unescape(part.split("</pre>")[0]) for part in parts]


def rows(fragment: str) -> list[str]:
    """Each pair's row's opening tag, in order."""
    return [part.split(">")[0] for part in fragment.split('<details class="pairs-row"')[1:]]


def test_an_open_file_shows_its_check_under_the_box(hf_page):
    client, root = hf_page
    fragment = pairs_view(client, name="brief")
    assert 'id="pairs-check"' in fragment
    check = fragment.split('id="pairs-check"')[1].split("</div>")[0]
    assert [line.rsplit(">", 1)[1] for line in check.split("</p>")[:2]] == ABOUT
    saved(root, "short", LIST)
    assert "Pairs: 2, listed one by one." in pairs_view(client, name="short")


def test_a_file_that_fails_its_check_shows_the_problem_once_in_an_alert(hf_page):
    client, root = hf_page
    saved(root, "notes", "this isn't TOML\n")
    problem = command(client, "notes")["result"]["problem"]
    assert problem and "isn't a TOML file" in problem
    fragment = pairs_view(client, name="notes", profile="hf-chat")
    assert fragment.count(problem) == 1
    assert f'<p class="warn" role="alert" id="pairs-check">! {problem}</p>' in fragment
    assert box(raw_view(client, name="notes").text) == "this isn't TOML\n"
    assert "What the model reads" not in fragment  # nothing to read


def test_each_pair_shows_both_prompts_as_the_profile_would_send_them(hf_page):
    client, _ = hf_page
    prompts = command(client, "brief hf-chat")["result"]["prompts"]
    assert len(prompts) == 16  # 8 pairs, two sides each
    fragment = pairs_view(client, name="brief", profile="hf-chat")
    assert fragment.count(EACH) == 1
    assert shown_prompts(fragment) == [p["text"] for p in prompts]
    opened = rows(raw_view(client, name="brief", profile="hf-chat").text)
    assert len(opened) == 8 and opened[0] == " open" and set(opened[1:]) == {""}
    assert "system pair 2 · message 1 · opening 2" in fragment  # where pair 6's parts came from
    first = prompts[0]
    assert f"{first['side']} · {len(first['ids'])} tokens" in fragment


def test_a_control_character_is_shown_as_the_readout_shows_it(hf_page):
    client, root = hf_page
    pair = '[[pair]]\nmessage = {{ positive = "Ring\\u0007 it.", negative = "{}" }}\n'
    about = "description = 'A bell against none.'\nauthor = 'me'\n"
    saved(root, "bell", about + pair.format("No.") + pair.format("Not now."))
    result = command(client, "bell hf-chat")["result"]
    assert result["problem"] is None, result["problem"]
    prompts = result["prompts"]
    assert "\x07" in prompts[0]["text"]
    fragment = raw_view(client, name="bell", profile="hf-chat").text
    assert "\x07" not in fragment
    assert shown_prompts(fragment) == [maker.escaped(p["text"]) for p in prompts]
    assert "Ring\\x07 it." in shown_prompts(fragment)[0]


@pytest.mark.parametrize("kind", ["too long", "llama.cpp"])
def test_a_profile_with_a_problem_shows_it_once_and_no_rows(hf_page, kind):
    client, root = hf_page
    name = "chat"  # the root's llama.cpp chat profile
    if kind == "too long":
        name = profile(root, "hf-small", extra="ctx_size = 16")
    answer = command(client, f"brief {name}")
    problem = answer["result"]["problem"] if kind == "too long" else answer["error"]
    fragment = pairs_view(client, name="brief", profile=name)
    assert problem and fragment.count(problem) == 1
    assert f'<p class="warn" role="alert">! {problem}</p>' in fragment
    assert shown_prompts(fragment) == [] and EACH.replace("hf-chat", name) not in fragment
    assert box(raw_view(client, name="brief", profile=name).text) == PAIRS  # the file stays open
    assert "Pairs: 2 system pairs" in fragment  # and its check


def test_with_no_transformers_profile_the_lead_says_so_once_with_how_to_add_one(page):
    client, root = page
    saved(root, "brief", PAIRS)
    for params in ({}, {"name": "brief"}):
        fragment = raw_view(client, **params).text
        assert html.unescape(fragment).count(NO_MAKE) == 1
        how = '<a data-docs="guides.md#use-the-transformers-backend"'
        assert how in fragment and fragment.split(how)[1].split(">")[1] == "How to add one</a"
        assert 'data-action="pairs-profile"' not in fragment and shown_prompts(fragment) == []


def test_the_line_over_the_prompts_waits_for_an_edit(hf_page):
    client, _ = hf_page
    fragment = raw_view(client, name="brief", profile="hf-chat").text
    assert f'id="pairs-reads-saved" hidden>{SAVED_FILE}<' in fragment  # app.js shows it (37)


def test_1024_pairs_render_in_time(hf_page):
    client, root = hf_page
    systems = "".join(
        f"[[systems]]\npositive = 'Reply plainly {i}.'\nnegative = 'Reply ornately {i}.'\n"
        for i in range(16)
    )
    messages = ", ".join(f"'Question {i}?'" for i in range(16))
    about = "description = 'Plain against ornate.'\nauthor = 'me'\n"
    text = f"{about}messages = [{messages}]\nopenings = ['', 'Well,', 'So', 'Hm']\n{systems}"
    saved(root, "big", text)
    started = time.monotonic()
    fragment = raw_view(client, name="big", profile="hf-chat").text
    seconds = time.monotonic() - started
    print(f"1,024 pairs drawn in {seconds:.2f} s")
    assert "pairs-check" in fragment and 'role="alert"' not in fragment  # it passes
    assert len(rows(fragment)) == 1024 and len(shown_prompts(fragment)) == 2048


# --- Make ------------------------------------------------------------------------------------

MAKES = (
    "Makes local/vectors/brief-hf-chat.gguf and its record, reading 16 prompts with tiny on cpu."
)
ENDS = "Clarity keeps one model loaded, so this ends your open chat. It stays in Chats."
READING = "Reading 16 prompts (8 pairs) with tiny on cpu…"
EXISTS = (
    "local/vectors/brief-hf-chat.gguf exists. Its lines to add are in its record beside it, "
    "local/vectors/brief-hf-chat.json."
)
MADE_FACTS = "These are facts about the pairs, not a score."
PICKER = "Then choose that profile in the picker to start a steered chat."


class StubMake:
    """`maker.make_vector` without a model: it says READING, starts nothing, steps
    through the reads as the real one reports them, and writes a made-up vector. `hold`
    keeps it at "start" (the model loading, before `on_started`) or "read" (after the first
    step) until `go` is set or, reading, until a Stop. `fail` ends it as a make can end."""

    def __init__(self, root, hold: str | None = None, fail: Exception | None = None) -> None:
        self.root, self.hold, self.fail = root, hold, fail
        self.go, self.waiting = threading.Event(), threading.Event()
        self.pace = 0.0  # seconds between steps, so a page sees the count move
        self.snippet = '[steering]\nfile = "local/vectors/brief-hf-chat.gguf"\nlayers = [2]'

    def __call__(self, session, path, name, *, say, on_progress, cancel, pairs, on_started):
        say(READING)
        if cancel.is_set():
            raise ConfigError(maker.STOPPED)
        if self.hold == "start":  # loading: a Stop now acts once the model has started
            self.waiting.set()
            self.go.wait(20)
        ended = on_started()
        for k in (2, 4, 5, 7, 8, 10, 12, 13, 15, 16):
            if cancel.is_set():
                raise ConfigError(maker.STOPPED)
            on_progress(k, 16)
            time.sleep(self.pace)
            if k == 2 and self.hold == "read":
                self.waiting.set()
                for _ in range(400):
                    if self.go.is_set() or cancel.is_set():
                        break
                    time.sleep(0.05)
        if self.fail is not None:
            raise self.fail
        vectors = self.root / "local" / "vectors"
        vectors.mkdir(parents=True, exist_ok=True)
        (vectors / "brief-hf-chat.gguf").write_bytes(b"made up")
        return maker.Made(
            vector="local/vectors/brief-hf-chat.gguf",
            record="local/vectors/brief-hf-chat.json",
            pairs={
                "counts": {"systems": 2, "messages": 2, "openings": 2},
                "description": "Plain replies against ornate ones.",
                "author_self_reported": "me",
            },
            readout=[
                {
                    "block": b,
                    "activation_size": 10.0 * b,
                    "gap": 0.5 * b,
                    "agreement": 0.25 - 0.1 * b,
                }
                for b in (1, 2, 3)
            ],
            seconds=1.4,
            first_pair=("Made-up positive.", "Made-up negative."),
            snippet=self.snippet,
            unsteered=False,
            ended=ended,
            model="tiny",
            transformers_only=False,
        )


def make_part(fragment: str) -> str:
    """The Make part of the view, as the page shows its text."""
    assert 'id="pairs-make"' in fragment, "no Make part"
    return html.unescape(fragment.split('<div class="pairs-make" id="pairs-make"')[1])


def make_button(part: str) -> str:
    return part.split('id="pairs-make-button"')[1].split(">")[0]


def make_waits(part: str) -> str:
    return part.split('id="pairs-make-waits">')[1].split("<")[0]


def said(part: str) -> str | None:
    """The alert under the button, if any."""
    if 'id="pairs-make-said"' not in part:
        return None
    return part.split('id="pairs-make-said">')[1].split("</p>")[0]


def test_make_says_what_it_writes_and_that_it_ends_an_open_chat(hf_page):
    client, _ = hf_page
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert MAKES in part and ENDS not in part  # no chat open
    assert 'aria-disabled="false"' in make_button(part) and make_waits(part) == ""
    assert post(client, "profile", "text").json()["result"]
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert f"{MAKES} {ENDS}" in part  # with a chat open
    assert 'aria-disabled="false"' in make_button(part)


@pytest.mark.parametrize("why", ["no profile", "a problem", "the vector exists"])
def test_make_waits_and_says_why(hf_page, why):
    client, root = hf_page
    params = {"name": "brief", "profile": "hf-chat"}
    waits = {
        "no profile": "Waits until you choose a profile.",
        "a problem": "Waits until the problem above is fixed.",
        "the vector exists": "Waits until that file is renamed or deleted.",
    }[why]
    if why == "no profile":
        del params["profile"]
    elif why == "a problem":
        params["profile"] = profile(root, "hf-small", extra="ctx_size = 16")
    else:
        (root / "local" / "vectors").mkdir(parents=True)
        (root / "local" / "vectors" / "brief-hf-chat.gguf").write_bytes(b"made up")
    part = make_part(raw_view(client, **params).text)
    assert 'aria-disabled="true"' in make_button(part)
    assert f'data-waits="{waits}"' in make_button(part) and make_waits(part) == waits
    assert MAKES not in part
    assert (EXISTS in part) is (why == "the vector exists")


@pytest.fixture
def made_page(scratch, chat_tokenizer):  # noqa: F811
    """The tiny Llama's project, read for real on the CPU, served with no chat open."""
    session = Session(scratch, tokenizer_loader=lambda r, v: chat_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client, scratch


def test_a_make_draws_its_readout_and_the_lines_to_add(made_page):
    client, root = made_page
    raw_view(client, name="brief", profile="hf-chat")
    answer = post(client, "vector", "make brief hf-chat").json()
    assert "result" in answer, answer
    result = answer["result"]
    lines = maker.readout(maker.Made(**result))  # the CLI's
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert lines[0] in part  # "Made local/vectors/brief-hf-chat.gguf from 8 pairs in …"
    cells = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td></tr>", part)
    assert cells == [
        (
            str(x["block"]),
            f"{x['activation_size']:.2f}",
            f"{x['gap']:.2f}",
            f"{x['agreement']:+.2f}",
        )
        for x in result["readout"]
    ]
    assert len(cells) == 3  # every block that can be steered
    assert part.count(maker.LEGEND) == 1 and part.count(MADE_FACTS) == 1
    assert lines[-3] in part  # "To try it, add this to a profile of tiny, …"
    snippet = part.split('<pre class="pairs-snippet" id="pairs-snippet">')[1].split("</pre>")[0]
    assert snippet == lines[-1] == result["snippet"]  # the lines, as the CLI prints them
    assert f'data-copy="{lines[-1]}"' in part
    assert PICKER in part
    assert said(part) is None
    assert 'aria-disabled="true"' in make_button(part) and EXISTS in part  # made: it waits


def test_lines_with_an_invisible_character_are_shown_escaped_and_not_copied(hf_page, monkeypatch):
    client, root = hf_page
    stub = StubMake(root)
    stub.snippet = '[steering]\nfile = "local/vectors/brief-hf-chat.gguf"\nlayers = [2]‮'
    monkeypatch.setattr(maker, "make_vector", stub)
    assert "result" in post(client, "vector", "make brief hf-chat").json()
    fragment = raw_view(client, name="brief", profile="hf-chat").text
    assert "‮" not in fragment and "data-copy" not in make_part(fragment)
    assert "layers = [2]\\u202e" in make_part(fragment)


def test_a_make_that_ends_a_chat_says_so_with_the_readout(hf_page, monkeypatch):
    client, root = hf_page
    monkeypatch.setattr(maker, "make_vector", StubMake(root))
    post(client, "profile", "text")
    post(client, "say", "Name a fruit.")
    title = post(client, "state").json()["result"]["title"]
    assert title
    assert "result" in post(client, "vector", "make brief hf-chat").json()
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert f"Your chat “{title}” was ended to load tiny. It's in Chats." in part


@pytest.mark.parametrize("end", ["stopped", "refused", "failed"])
def test_a_make_that_ends_without_a_vector_says_why_under_the_button(hf_page, monkeypatch, end):
    client, root = hf_page
    if end == "stopped":
        monkeypatch.setattr(maker, "make_vector", StubMake(root, fail=ConfigError(maker.STOPPED)))
    elif end == "failed":
        failed = BackendError("Reading the prompts failed (RuntimeError: made up).")
        monkeypatch.setattr(maker, "make_vector", StubMake(root, fail=failed))
    else:  # the real refusal: a vector made meanwhile, by the terminal, say
        (root / "local" / "vectors").mkdir(parents=True)
        (root / "local" / "vectors" / "brief-hf-chat.gguf").write_bytes(b"made up")
    sentence = post(client, "vector", "make brief hf-chat").json()["error"]
    assert sentence
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert said(part) == f"! {sentence}"  # once
    assert part.count(sentence) == 1 and MADE_FACTS not in part


def test_a_view_drawn_during_a_make_opens_on_it(hf_page, monkeypatch):
    client, root = hf_page
    stub = StubMake(root, hold="read")
    monkeypatch.setattr(maker, "make_vector", stub)
    post(client, "profile", "text")
    raw_view(client, name="brief", profile="hf-chat")  # the page drew Make, then pressed it
    answers: list = []
    making = threading.Thread(
        target=lambda: answers.append(post(client, "vector", "make brief hf-chat").json())
    )
    making.start()
    try:
        assert stub.waiting.wait(10), "the make never reached its first step"
        part = html.unescape(raw_view(client).text)  # a reload, without a queued read
        assert 'id="pairs-making" role="status">' in part  # not hidden
        assert READING in part and 'id="pairs-making-count"></span>' in part  # the next step's
        assert 'data-action="pairs-stop"' in part
        assert 'id="pairs-ended" data-ended="' in part and "Your chat “" in part
        assert 'id="pairs-text"' not in raw_view(client).text  # only the make, while it runs
    finally:
        stub.go.set()
        making.join(20)
    assert "result" in answers[0]


# --- One click on the page ------------------------------------------------------------------


steering = test_steer_command.steering  # a fixture, by name


@pytest.fixture
def steer_page(steering, chat_tokenizer):
    """The tiny Llama's project as /steer's tests have it: drafter and chat on the fake
    llama-server, which replies with `server.replies`, and hf-chat, chat's maker, real."""
    from tests.conftest import by_backend
    from tests.test_vector_make_command import Server

    session = Session(steering, tokenizer_loader=lambda r, v: chat_tokenizer)
    server = Server([DRAFT], tokenizer=chat_tokenizer)
    by_backend(session, server)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client, steering, server


def steer_part(fragment: str) -> str:
    """One click's part of the view, its text as the page shows it."""
    assert 'id="steer"' in fragment, "no one-click part"
    return html.unescape(fragment.split('id="steer"')[1].split('id="pairs-own"')[0])


def picks(part: str, action: str) -> list[str]:
    """The names a choice list offers, as the buttons show them."""
    return [b.split(">")[1].split("<")[0] for b in part.split("<button")[1:] if action in b]


def placeholder(root: Path, path: str) -> str:
    """A file that takes a name. A profile must load, since the maker search reads every
    profile and stops at one it can't read: chat's text, which makes no vector."""
    if path.startswith("local/profiles/"):
        return (root / "profiles" / "chat.toml").read_text(encoding="utf-8")
    return ""


def ready(part: str) -> str:
    return part.split('id="steer-ready"')[1].split('id="steer-run"')[0]


LEAD = (
    "Describe how you want replies to change. Clarity asks a model on your computer to write "
    "example pairs and checks them. It then makes a steering vector from them and opens a chat "
    "steered with it. It saves the pairs in local/pairs/, the vector in local/vectors/ and the "
    "steered profile in local/profiles/. The draft chat stays in Chats. When it's done, Read "
    "the pairs opens the pairs."
)
PLAN_LINE = "Makes local/pairs/{name}.toml, a vector on hf-chat, and the profile {name}-chat."


def test_the_top_leads_with_one_click_and_its_choices(steer_page):
    client, root, _ = steer_page
    (root / "local" / "profiles").mkdir(parents=True, exist_ok=True)
    (root / "local" / "profiles" / "broken.toml").write_text("mode = ", encoding="utf-8")
    part = steer_part(raw_view(client).text)
    assert LEAD in part and 'id="steer-text"' in part
    assert picks(part, 'data-action="steer-drafter"') == ["chat", "drafter", "hf-chat"]
    assert picks(part, 'data-action="steer-target"') == ["chat", "drafter", "hf-chat"]
    assert 'data-pick="chat" aria-pressed="true"' in part  # no gemma-4-e4b: the first
    assert 'data-as="Steers {target} as {name}."' in part
    assert 'id="steer-go" data-action="steer-go" aria-disabled="true"' in part
    assert ">Describe the behaviour first.<" in part
    chosen = steer_part(raw_view(client, drafter="drafter", target="hf-chat").text)
    drafters = chosen.split('id="steer-change"')[0]
    assert 'data-pick="drafter" aria-pressed="true"' in drafters
    assert 'data-pick="hf-chat" aria-pressed="true"' in chosen.split('id="steer-change"')[1]


def test_names_taken_for_the_target_are_listed_for_names_fill(steer_page):
    client, root, _ = steer_page
    for path in (
        "local/pairs/brief.toml",
        "local/profiles/terse-chat.toml",  # chat's steered profile
        "local/profiles/other-drafter.toml",  # another target's: not taken for chat
        "local/vectors/plain-hf-chat.json",  # a vector record on chat's maker
        "local/vectors/loud-tiny.gguf",  # another maker's: not taken
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(placeholder(root, path), encoding="utf-8")
    taken = 'data-taken="brief hf plain terse"'  # hf: the project's own hf-chat profile
    assert taken in ready(steer_part(raw_view(client).text))


def test_each_taken_name_carries_the_path_the_click_names(steer_page):
    """Steer waits on a taken name with the click's own refusal, which names the first path
    the click finds taken: a pairs file before a vector, a vector before its record."""
    client, root, _ = steer_page
    for path in (
        "local/pairs/brief.toml",
        "local/vectors/brief-hf-chat.gguf",  # brief's pairs file is named first
        "local/vectors/plain-hf-chat.json",
        "local/profiles/terse-chat.toml",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(placeholder(root, path), encoding="utf-8")
    line = ready(steer_part(raw_view(client).text))
    assert "data-paths='" in line, "Steer can't say which path a taken name holds"
    paths = json.loads(html.unescape(line.split("data-paths='")[1].split("'")[0]))
    assert paths == {
        "brief": "local/pairs/brief.toml",
        "hf": "profiles/hf-chat.toml",
        "plain": "local/vectors/plain-hf-chat.json",
        "terse": "local/profiles/terse-chat.toml",
    }, "a taken name doesn't carry the path of the file found"
    said = html.unescape(line.split('data-said="')[1].split('"')[0])
    assert said == "{path} exists. Choose another name: one click never replaces a file."


def test_a_taken_name_is_compared_in_lower_case(steer_page):
    client, root, _ = steer_page
    (root / "local" / "pairs").mkdir(parents=True, exist_ok=True)
    (root / "local" / "pairs" / "Brief.toml").write_text("", encoding="utf-8")
    line = ready(steer_part(raw_view(client).text))
    taken = line.split('data-taken="')[1].split('"')[0]
    assert taken == "brief hf", "Brief.toml doesn't take brief, which /steer refuses on a Mac"
    paths = json.loads(html.unescape(line.split("data-paths='")[1].split("'")[0]))
    # The file as found: on a disk that tells case apart, the name typed isn't the file's.
    assert paths["brief"] == "local/pairs/Brief.toml", "the wait names a file that isn't there"


@pytest.mark.parametrize("folder", ["pairs", "vectors", "profiles"])
def test_names_are_read_through_no_link(steer_page, tmp_path, folder):
    import shutil

    client, root, _ = steer_page
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "outside.toml").write_text(
        placeholder(root, "local/profiles/x.toml"), encoding="utf-8"
    )
    linked = root / "local" / folder
    linked.parent.mkdir(parents=True, exist_ok=True)
    if linked.exists():
        shutil.rmtree(linked)
    linked.symlink_to(elsewhere, target_is_directory=True)
    line = ready(steer_part(raw_view(client).text))
    assert "outside" not in line, "Name's taken names were read through a link"
    assert '<p class="warn">! ' in line and "data-line" not in line  # Steer's problem


@pytest.mark.parametrize(
    "name",
    [
        "two words",  # a space splits /steer's arguments
        "tab\tbetween",  # so does any other whitespace
        "no\u00a0break",
        ".hidden",  # the view answers 400 to a name with a leading dot
    ],
)
def test_a_profile_whose_name_steer_cant_take_isnt_offered(steer_page, name):
    client, root, _ = steer_page
    (root / "local" / "profiles").mkdir(parents=True, exist_ok=True)
    (root / "local" / "profiles" / f"{name}.toml").write_text(CHAT_PROFILE, encoding="utf-8")
    part = steer_part(raw_view(client).text)
    assert name not in picks(part, 'data-action="steer-drafter"'), "offered as a drafter"
    assert name not in picks(part, 'data-action="steer-target"'), "offered as a target"


def test_steer_says_what_it_writes_and_that_it_ends_an_open_chat(steer_page):
    client, _, _ = steer_page
    line = ready(steer_part(raw_view(client).text))
    assert f'data-line="{PLAN_LINE}"' in line  # no chat open
    assert "minutes" not in line and 'data-waits=""' in line
    assert post(client, "profile", "chat").json()["result"]
    line = ready(steer_part(raw_view(client).text))
    assert f'data-line="{PLAN_LINE} It ends your open chat (it stays in Chats)."' in line


def test_the_shipped_makers_line_gives_the_minutes(steer_page, monkeypatch):
    from clarity_chat import steer

    client, _, _ = steer_page
    monkeypatch.setattr(steer, "SHIPPED_PAIR", ("tiny", "tiny"))  # hf-chat's model, as Gemma's
    line = ready(steer_part(raw_view(client).text))
    assert f'data-line="{PLAN_LINE} It takes 2 to 10 minutes."' in line


def test_everything_missing_shows_at_once_and_steer_waits(steer_page, monkeypatch):
    from clarity_chat import steer

    client, root, _ = steer_page
    monkeypatch.setattr(steer, "torch_installed", lambda: False)
    line = ready(steer_part(raw_view(client).text))
    assert 'data-waits="Waits until what’s listed is set up."' in line
    lines = steer.setup_lines(root, None, False)
    shown = [x.split(">", 1)[1] for x in line.split('id="steer-missing">')[1].split("</p>")[:-1]]
    assert shown == lines and "data-line" not in line
    assert f'<p class="steer-cmd">cd {lines[1].removeprefix("cd ")}</p>' in line
    assert f'<p class="steer-cmd">{steer.SYNC}</p>' in line


def test_a_refusal_before_anything_runs_shows_as_steers_problem(steer_page, monkeypatch):
    from clarity_chat import steer

    def no_maker(*args):
        raise ConfigError("No maker, made up.")

    client, _, _ = steer_page
    monkeypatch.setattr(steer, "maker_for", no_maker)
    line = ready(steer_part(raw_view(client).text))
    assert '<p class="warn">! No maker, made up.</p>' in line and "data-line" not in line
    assert 'data-waits="Waits until what’s listed is set up."' in line


def test_steer_and_the_terminal_give_a_ready_made_gguf_the_same_advice(steer_page, chat_tokenizer):
    """A target on a ready-made GGUF can't be copied onto Transformers as it is: the advice
    names the model with the official weights, in the same words here and in the terminal."""
    client, root, _ = steer_page
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(
            '\n[tiny-q]\nroute = "gguf"\nrepo = "test/tiny-gguf"\n'
            'revision = "0123456789abcdef0123456789abcdef01234567"\nfile = "tiny-q.gguf"\n'
            f'sha256 = "{"0" * 64}"\ntokenizer_repo = "test/tiny"\n'
            'tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"\n'
        )
    # Fetched, as tiny's file: the terminal says first a target it can't start.
    fake_fetch(root, "tiny-q")
    lock = read_lock(root)["models"]
    file = root / lock["tiny-q"]["gguf"]["path"]
    shutil.copyfile(root / lock["tiny"]["gguf"]["path"], file)
    gguf = {
        **lock["tiny-q"]["gguf"],
        "size": file.stat().st_size,
        "mtime_ns": file.stat().st_mtime_ns,
    }
    write_lock_entry(root, "tiny-q", {**lock["tiny-q"], "gguf": gguf})
    qchat = CHAT_PROFILE.replace('model = "tiny"', 'model = "tiny-q"')
    profile(root, "qchat", text=qchat.replace("Be brief.", "Be long."))  # hf-chat's isn't
    c, _ = test_steer_command.chain(root, chat_tokenizer)
    said = test_steer_command.refused(c, f"brief drafter qchat\n{DESCRIPTION}")
    assert 'model = "tiny" and no [steering] table' in said, said
    line = ready(steer_part(raw_view(client, target="qchat").text))
    assert f'<p class="warn">! {said}</p>' in line, "the page's words differ from the terminal's"


def test_a_maker_too_large_for_this_mac_says_steer_can_t_make_it(steer_page, monkeypatch):
    """Nothing listed can be set up to clear a refusal, so Steer doesn't wait for it."""
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf
    from tests.test_steer_command import on_mps

    client, root, _ = steer_page
    on_mps(root, monkeypatch)
    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    monkeypatch.setattr(transformers_hf, "memory_refusal", lambda name, size: "Made-up refusal.")
    line = ready(steer_part(raw_view(client).text))
    assert ">Made-up refusal.</p>" in line
    assert 'data-waits="Clarity can’t make this vector on this Mac."' in line


@pytest.fixture
def official(steer_page, monkeypatch):
    """hf-chat on MPS stands in for Gemma's official weights, with torch installed and
    Metal's made-up maximum. Its model's size is `sizes["tiny"]`, from no files."""
    from clarity_chat import models, steer
    from tests.test_steer_command import on_mps

    client, root, _ = steer_page
    on_mps(root, monkeypatch)
    monkeypatch.setattr(steer, "OFFICIAL_TARGET", "hf-chat")
    monkeypatch.setattr(steer, "torch_installed", lambda: True)
    sizes = {"tiny": GPU}  # no larger than Metal's maximum: it fits
    monkeypatch.setattr(models, "weight_size", lambda root, name: sizes.get(name))
    return client, root, sizes


def pressed(part: str) -> tuple[str, str]:
    """The chosen drafter and target."""
    drafter, target = re.findall(r'data-pick="([^"]+)" aria-pressed="true"', part)
    return drafter, target


def test_one_click_offers_the_official_weights_as_the_target_where_they_fit(official):
    client, _, _ = official
    part = steer_part(raw_view(client).text)
    assert pressed(part) == ("chat", "hf-chat"), (
        "the drafter's default changed, or the target's didn't"
    )
    line = "Makes local/pairs/{name}.toml, a vector on hf-chat, and the profile {name}-hf-chat."
    assert f'data-line="{line}' in ready(part)


def no_torch(root, monkeypatch, sizes):
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf

    monkeypatch.setattr(steer, "torch_installed", lambda: False)
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: pytest.fail("torch imported"))


def unknown_size(root, monkeypatch, sizes):
    sizes.clear()  # a figure the check can't compare, so it makes no claim


def no_metal(root, monkeypatch, sizes):
    from clarity_chat.backends import transformers_hf

    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: None)


def on_the_cpu(root, monkeypatch, sizes):
    profile(root, extra="ctx_size = 256")  # device = "cpu": no memory check runs


@pytest.mark.parametrize(
    "why",
    [
        lambda root, monkeypatch, sizes: sizes.update(tiny=GPU + 1),
        no_torch,
        unknown_size,
        no_metal,
        on_the_cpu,
    ],
    ids=["too-large", "no-torch", "unknown-size", "no-metal", "cpu"],
)
def test_where_the_official_weights_dont_fit_the_target_is_as_before(official, monkeypatch, why):
    """The target is gemma-4-e4b where it's listed, else the first: chat here."""
    client, root, sizes = official
    why(root, monkeypatch, sizes)
    assert pressed(steer_part(raw_view(client).text)) == ("chat", "chat")


def test_a_torch_that_won_t_import_is_the_pages_problem_with_how_to_reinstall_it(
    official, monkeypatch
):
    """The check before a click reads Metal's limit too, for the vector's own model."""
    from clarity_chat.backends import transformers_hf

    def broken():
        raise OSError("dlopen(libtorch_cpu.dylib, 0x0006): made-up reason")

    client, _, _ = official
    monkeypatch.setattr(transformers_hf, "metal_limit", broken)
    try:
        part = html.unescape(steer_part(raw_view(client).text))
    except OSError as e:
        part = repr(e)
    assert (
        "! Clarity couldn't import torch (dlopen(libtorch_cpu.dylib, 0x0006): made-up reason). "
        "To reinstall it, quit Clarity and run this in Clarity's folder, then start Clarity "
        "again: uv sync --locked --inexact --no-dev --extra hf --reinstall-package torch"
    ) in part
    assert pressed(part) == ("chat", "chat")  # the target stays chat: no claim on memory


def official_profile(root):
    from clarity_chat import steer
    from clarity_chat.profiles import load_defaults, load_profile

    return load_profile(root, steer.OFFICIAL_TARGET, load_defaults(root))


def test_a_torch_that_won_t_import_doesn_t_fit(official, monkeypatch):
    """Where no refusal follows (a maker of your own on the CPU), only this False keeps the
    official weights from being the default."""
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf

    def broken():
        raise OSError("dlopen(libtorch_cpu.dylib, 0x0006): made-up reason")

    _, root, _ = official
    monkeypatch.setattr(transformers_hf, "metal_limit", broken)
    assert steer.fits(root, official_profile(root)) is False


def test_an_unknown_size_doesn_t_fit_and_imports_no_torch(official, monkeypatch):
    """Metal's limit is read only once there's a size to compare: reading it imports torch."""
    from clarity_chat import steer
    from clarity_chat.backends import transformers_hf

    _, root, sizes = official
    sizes.clear()
    monkeypatch.setattr(transformers_hf, "metal_limit", lambda: pytest.fail("torch imported"))
    assert steer.fits(root, official_profile(root)) is False


def test_a_target_the_link_names_wins_over_the_official_weights(official):
    client, _, _ = official
    part = steer_part(raw_view(client, target="drafter").text)
    assert pressed(part) == ("chat", "drafter")


def test_after_a_failed_click_its_target_wins_over_the_official_weights(official, steer_page):
    """The page keeps the target the last click named, so it matches the target the Draft again
    button sends."""
    client, _, server = steer_page  # the client `official` set up
    server.replies[:] = ['description = "Made up."\nauthor = "a test", made up\n']
    assert post(client, "steer", f"brief chat drafter\n{DESCRIPTION}").json()["error"]
    part = steer_part(raw_view(client).text)
    assert 'data-action="steer-again" data-args="brief drafter">Draft again<' in part
    assert pressed(part) == ("chat", "drafter")


def test_a_draft_that_fails_the_check_offers_draft_again(steer_page):
    client, _, server = steer_page
    server.replies[:] = ['description = "Made up."\nauthor = "a test", made up\n']
    error = post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()["error"]
    assert error.startswith("The draft didn't pass the check, so nothing was made: ")
    part = steer_part(raw_view(client).text)
    assert f'id="steer-said" tabindex="-1">! {error}</p>' in part
    alert = re.search(r'<div role="alert">(.*?)</div>', part, re.S)
    assert alert and "Back to the chat shows it." in alert[1], "the alert doesn't say where"
    assert 'data-action="steer-again" data-args="brief chat">Draft again<' in part
    assert "steer-remake" not in part
    assert part.split('id="steer-text"')[1].split("</textarea>")[0].endswith(DESCRIPTION)
    assert 'data-pick="drafter" aria-pressed="true"' in part  # the click's own choices
    assert post(client, "profile", "chat").json()["result"]  # another chat: no Draft again
    assert "steer-again" not in steer_part(raw_view(client).text)


def test_a_failed_click_keeps_its_name(steer_page):
    client, _, server = steer_page
    server.replies[:] = ['description = "Made up."\nauthor = "a test", made up\n']
    assert "error" in post(client, "steer", f"mine drafter chat\n{DESCRIPTION}").json()
    part = steer_part(raw_view(client).text)
    assert 'id="steer-name" value="mine"' in part, "Name lost the click's name"


def test_a_draft_again_that_fails_still_shows_its_drafter(steer_page):
    client, _, server = steer_page
    unchecked = 'description = "Made up."\nauthor = "a test", made up\n'
    server.replies[:] = [unchecked, unchecked]
    assert "error" in post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()
    assert "result" in post(client, "regen").json()  # Draft again: the reply, then the chain
    assert "error" in post(client, "steer", "brief chat").json()
    part = steer_part(raw_view(client).text)
    assert 'data-action="steer-again" data-args="brief chat">Draft again<' in part
    drafters = part.split('id="steer-change"')[0]
    assert 'data-pick="drafter" aria-pressed="true"' in drafters, "not the draft chat's drafter"


def test_a_failed_draft_again_seen_from_another_chat_offers_the_default_drafter(steer_page):
    """Draft again's drafter is the model of the chat it ended on. Seen from another chat,
    that model isn't known, so Draft with offers the default, as before any click, and not
    the open chat's profile."""
    client, _, server = steer_page
    pressed = r'data-action="steer-drafter" data-pick="([^"]+)" aria-pressed="true"'
    default = re.findall(pressed, steer_part(raw_view(client).text))
    assert default == ["chat"]
    unchecked = 'description = "Made up."\nauthor = "a test", made up\n'
    server.replies[:] = [unchecked, unchecked]
    assert "error" in post(client, "steer", f"brief chat chat\n{DESCRIPTION}").json()
    assert "result" in post(client, "regen").json()  # Draft again: the reply, then the chain
    assert "error" in post(client, "steer", "brief chat").json()
    assert post(client, "profile", "drafter").json()["result"]  # another chat
    part = steer_part(raw_view(client).text)
    assert re.findall(pressed, part) == default, "the open chat's profile offered as drafter"


def test_a_view_drawn_mid_chain_shows_its_steps_then_make_again(steer_page, monkeypatch):
    client, root, _ = steer_page
    stub = StubMake(root, hold="read")
    monkeypatch.setattr(maker, "make_vector", stub)
    answers: list = []
    clicking = threading.Thread(
        target=lambda: answers.append(post(client, "steer", f"brief drafter chat\n{DESCRIPTION}"))
    )
    clicking.start()
    try:
        assert stub.waiting.wait(20), "the chain never reached the make's first step"
        part = steer_part(raw_view(client).text)
        states = re.findall(r'data-step="(\w+)" data-state="(\w+)"', part)
        assert states == [
            *[(step, "done") for step in ("draft", "check", "save")],
            ("make", "running"),
            *[(step, "waiting") for step in ("profile", "open")],
        ]
        assert 'id="steer-run" role="status">' in part and 'data-action="steer-stop"' in part
        assert f"readonly>\n{DESCRIPTION}</textarea>" in part
        assert "data-pick" not in part, "choices drawn mid-chain"  # they can't change now
        assert re.search(r'id="steer-name" value="brief"[^>]* readonly>', part), "Name editable"
        assert 'id="pairs-text"' not in raw_view(client).text  # only the chain, while it runs
        assert post(client, "cancel").json()["result"]
    finally:
        stub.go.set()
        clicking.join(20)
    error = answers[0].json()["error"]
    assert error == f"{maker.STOPPED} The pairs are saved as local/pairs/brief.toml."
    part = steer_part(raw_view(client).text)
    assert f"! {error}</p>" in part and "steer-again" not in part
    assert (
        'data-action="steer-remake" data-args="brief chat">Make the vector and open the chat<'
        in part
    )


@pytest.mark.parametrize(
    ("args", "first"), [("brief chat", "check"), (f"brief drafter chat\n{DESCRIPTION}", "draft")]
)
def test_a_view_drawn_during_the_first_checks_shows_the_chain_s_first_step(
    steer_page, monkeypatch, args, first
):
    """Before its first step, a chain is drawn as the page drew it at the click: a two-word
    chain has no draft, so Check runs and Draft is done; with a drafter, Draft runs."""
    from clarity_chat import steer

    client, _, _ = steer_page
    held, go = threading.Event(), threading.Event()
    checks = steer.first_checks

    def holding(c, words):
        held.set()
        assert go.wait(20), "never released"
        return checks(c, words)

    monkeypatch.setattr(steer, "first_checks", holding)
    clicking = threading.Thread(target=lambda: post(client, "steer", args))
    clicking.start()
    try:
        assert held.wait(20), "the chain never reached its first checks"
        part = steer_part(raw_view(client).text)
        states = dict(re.findall(r'data-step="(\w+)" data-state="(\w+)"', part))
        assert [s for s, state in states.items() if state == "running"] == [first]
        assert states["draft"] == ("running" if first == "draft" else "done")
    finally:
        go.set()
        clicking.join(20)


def test_done_is_said_once_and_the_steered_profile_is_marked(steer_page):
    client, _, _ = steer_page
    answer = post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()
    assert answer["result"]["profile"] == "brief-chat", answer
    part = steer_part(raw_view(client).text)  # the done notice, for the page to show
    assert 'id="steer-done"' in part, "no notice for the page"
    done = part.split('id="steer-done"')[1]
    assert done.startswith(' data-name="brief" hidden>')
    assert (
        "A chat on brief-chat, steered by a vector made from 8 pairs a model wrote for your "
        "description. Read the pairs:" in done
    )
    assert (
        "To see the difference, send a message. Then choose Off (0) under steering_scale in "
        "Settings, open Replies under the reply, and press Make beside “Again with the same "
        "seed”." in done
    ), "the notice names controls the page doesn't show"
    assert "Useful strengths are a narrow band" in done and "In the guide" not in done
    assert "steer-said" not in part and part.split("</textarea>")[0].endswith("\n")  # fresh
    again = steer_part(raw_view(client).text)
    assert 'id="steer-done"' not in again  # once
    assert (
        "brief-chat · steered" in again.split('id="steer-change"')[0]
    )  # the mark on the steered profile
    assert "brief-chat" not in again.split('id="steer-change"')[1]  # never a target


# --- One test per page line: each fails if its line is removed ------------------------------------


def test_done_says_what_is_known_of_the_weights_with_its_guide_link(steer_page, monkeypatch):
    """The done notice's last line, what's known of the weights, for the shipped pair: here
    the tiny model stands in for both of Gemma's files."""
    from clarity_chat import steer

    client, _, _ = steer_page
    monkeypatch.setattr(steer, "SHIPPED_PAIR", ("tiny", "tiny"))
    assert "result" in post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()
    done = steer_part(raw_view(client).text).split('id="steer-done"')[1]
    note = steer.weights_note("tiny", "tiny")
    assert note and note.startswith("The vector was made on Google's official weights")
    assert f"<p>{note} <a data-docs=" in done, "no weights sentence in the done notice"
    assert ">In the guide</a>" in done


def test_with_a_chat_open_the_shipped_makers_line_still_gives_the_minutes(steer_page, monkeypatch):
    from clarity_chat import steer

    client, _, _ = steer_page
    monkeypatch.setattr(steer, "SHIPPED_PAIR", ("tiny", "tiny"))
    assert post(client, "profile", "chat").json()["result"]
    line = ready(steer_part(raw_view(client).text))
    ends = "It ends your open chat (it stays in Chats) and takes 2 to 10 minutes."
    assert f'data-line="{PLAN_LINE} {ends}"' in line, "no minutes with a chat open"


@pytest.mark.parametrize("key", ["drafter", "target"])
@pytest.mark.parametrize("name", ["../chat", "chat.toml", ""])
def test_a_drafter_or_target_that_isnt_a_profile_name_is_a_400(steer_page, key, name):
    client, _, _ = steer_page
    response = raw_view(client, **{key: name})
    assert response.status_code == 400, f"{key}={name!r} was drawn"
    assert response.text == "That isn't a profile name."


def test_no_draft_again_once_the_pairs_file_is_there(steer_page):
    """Draft again would refuse: the pairs file the click would write exists (saved by
    hand after the failure, say)."""
    client, root, server = steer_page
    server.replies[:] = ['description = "Made up."\nauthor = "a test", made up\n']
    assert "error" in post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()
    assert "steer-again" in steer_part(raw_view(client).text)
    (root / "local" / "pairs").mkdir(parents=True, exist_ok=True)
    (root / "local" / "pairs" / "brief.toml").write_text(PAIRS, encoding="utf-8")
    assert "steer-again" not in steer_part(raw_view(client).text), "Draft again over the file"


def test_a_refusal_at_the_profile_step_offers_no_way_on(steer_page, monkeypatch):
    """The vector is made, so Make the vector and open the chat would refuse."""
    client, root, _ = steer_page
    made = maker.make_vector

    def make_then_a_profile_appears(*args, **kwargs):
        result = made(*args, **kwargs)
        (root / "local" / "profiles").mkdir(parents=True, exist_ok=True)
        (root / "local" / "profiles" / "brief-chat.toml").write_text("made up\n", "utf-8")
        return result

    monkeypatch.setattr(maker, "make_vector", make_then_a_profile_appears)
    error = post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()["error"]
    assert error.startswith("Didn't write the profile: ")
    part = steer_part(raw_view(client).text)
    assert f"! {error}</p>" in part
    assert "steer-remake" not in part, "Make the vector and open the chat, for a made vector"
    assert "steer-again" not in part


def test_a_click_refused_at_once_doesnt_take_the_last_clicks_step(steer_page):
    """A refusal before any step: the last click ended at the check on this chat, but this
    one has no draft to draft again."""
    client, _, server = steer_page
    server.replies[:] = ['description = "Made up."\nauthor = "a test", made up\n']
    assert "error" in post(client, "steer", f"brief drafter chat\n{DESCRIPTION}").json()
    assert "error" in post(client, "steer", f"x! drafter chat\n{DESCRIPTION}").json()
    part = steer_part(raw_view(client).text)
    assert "steer-again" not in part, "Draft again from the last click's step"


def test_a_view_drawn_while_the_maker_loads_doesnt_say_the_chat_ended(hf_page, monkeypatch):
    """The chat ends once the maker has started: until then its line is kept hidden."""
    client, root = hf_page
    stub = StubMake(root, hold="start")
    monkeypatch.setattr(maker, "make_vector", stub)
    post(client, "profile", "text")
    raw_view(client, name="brief", profile="hf-chat")
    making = threading.Thread(target=lambda: post(client, "vector", "make brief hf-chat"))
    making.start()
    try:
        assert stub.waiting.wait(10), "the make never started loading"
        part = html.unescape(raw_view(client).text)
        assert 'id="pairs-ended" data-ended="Your chat “' in part
        ended = part.split('id="pairs-ended"')[1].split("</p>")[0]
        assert ended.endswith(" hidden>"), "the chat's end was said before it ended"
    finally:
        stub.go.set()
        making.join(20)


def test_a_list_files_rows_dont_say_where(hf_page):
    """A list's pair is its own entry: its row's number says where it came from."""
    client, root = hf_page
    saved(root, "short", LIST)
    fragment = pairs_view(client, name="short", profile="hf-chat")
    assert len(rows(fragment)) == 2
    assert "pairs-where" not in fragment, "a list's rows repeat their pair number"
    assert "pairs-where" in pairs_view(client, name="brief", profile="hf-chat")  # crossed


def test_the_row_under_the_box_is_drawn_mid_chain(steer_page, monkeypatch):
    """/settings waits behind the chain, so the row leaves it out until the chain ends,
    rather than waiting with it."""
    client, root, _ = steer_page
    stub = StubMake(root, hold="start")  # the draft chat still open
    monkeypatch.setattr(maker, "make_vector", stub)
    clicking = threading.Thread(
        target=lambda: post(client, "steer", f"brief drafter chat\n{DESCRIPTION}")
    )
    clicking.start()
    drawn: list = []
    try:
        assert stub.waiting.wait(20), "the chain never reached the make"
        assert post(client, "state").json()["result"]["conversation_id"]
        row = threading.Thread(
            target=lambda: drawn.append(client.get("/view/picker", headers={**AUTH, **SAME}))
        )
        row.start()
        row.join(5)
        assert drawn, "the row waited for the chain"
        assert drawn[0].status_code == 200
    finally:
        stub.go.set()
        clicking.join(20)
