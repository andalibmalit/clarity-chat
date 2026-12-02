"""Steer a model (v0.4.9 P1 and on), offline: the `pairs` view, drawn from /pairs."""

from __future__ import annotations

import html
import time

import pytest
from starlette.testclient import TestClient

from clarity_chat import maker, web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_maker_render import PAIRS, hf_root, profile
from tests.test_pairs_command import LIST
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
