"""Steer a model (v0.4.9 P1 and on), offline: the `pairs` view, drawn from /pairs."""

from __future__ import annotations

import html
import re
import threading
import time

import pytest
from starlette.testclient import TestClient

from clarity_chat import maker, web
from clarity_chat.backends import BackendError
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_maker_render import PAIRS, hf_root, profile
from tests.test_pairs_command import LIST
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
    assert '<details class="pairs-own" id="pairs-own">' in fragment  # folded (decision 22)
    assert "Write or edit pairs yourself" in fragment
    assert "Clarity makes a vector from the average difference between their two sides." in fragment
    assert 'data-action="pairs-open"' not in fragment  # nothing to open
    assert 'id="pairs-name" value=""' in fragment and box(fragment) == ""
    assert 'id="pairs-save" aria-disabled="true"' in fragment  # state 35: Save waits


def test_the_open_list_names_each_file_that_passes_the_name_rule(page):
    client, root = page
    for name in ("brief", "warm-2", "bad name", "dot.ted"):
        saved(root, name, "description = 'x'\n")
    (root / "local" / "pairs" / "folder.toml").mkdir()
    fragment = raw_view(client).text
    listed = [line.split('data-name="')[1].split('"')[0] for line in fragment.split("<button")[1:]
              if 'data-action="pairs-open"' in line]  # fmt: skip
    assert listed == ["brief", "warm-2"]
    assert 'aria-pressed="true"' not in fragment  # none open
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


# --- P2: what the model reads -----------------------------------------------------------------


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


def test_g9_1024_pairs_render_in_time(hf_page):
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
    print(f"G9: 1,024 pairs drawn in {seconds:.2f} s")
    assert "pairs-check" in fragment and 'role="alert"' not in fragment  # it passes
    assert len(rows(fragment)) == 1024 and len(shown_prompts(fragment)) == 2048


# --- P3: Make (decisions 8 to 10, states 42 to 47) -------------------------------------------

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
    """`maker.make_vector` without a model: it says state 25's line, starts nothing, steps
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
    """State 46's alert under the button, if any."""
    if 'id="pairs-make-said"' not in part:
        return None
    return part.split('id="pairs-make-said">')[1].split("</p>")[0]


def test_make_says_what_it_writes_and_that_it_ends_an_open_chat(hf_page):
    client, _ = hf_page
    part = make_part(raw_view(client, name="brief", profile="hf-chat").text)
    assert MAKES in part and ENDS not in part  # state 42, no chat open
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
    assert 'aria-disabled="true"' in make_button(part)  # state 43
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
    assert said(part) == f"! {sentence}"  # state 46, once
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
        part = html.unescape(raw_view(client).text)  # a reload: state 47, without a queued read
        assert 'id="pairs-making" role="status">' in part  # not hidden
        assert READING in part and 'id="pairs-making-count"></span>' in part  # the next step's
        assert 'data-action="pairs-stop"' in part
        assert 'id="pairs-ended" data-ended="' in part and "Your chat “" in part
        assert 'id="pairs-text"' not in raw_view(client).text  # only the make, while it runs
    finally:
        stub.go.set()
        making.join(20)
    assert "result" in answers[0]
