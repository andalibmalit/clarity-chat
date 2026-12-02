"""Steer a model (v0.4.9 P1 and on), offline: the `pairs` view, drawn from /pairs."""

from __future__ import annotations

import html

import pytest
from starlette.testclient import TestClient

from clarity_chat import maker, web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_maker_render import PAIRS, hf_root, profile
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET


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
    assert 'data-profile="hf-chat" aria-pressed="false"' in fragment
    chosen = raw_view(client, name="brief", profile="hf-chat").text
    assert 'data-profile="hf-chat" aria-pressed="true"' in chosen
    assert "What the model reads" not in raw_view(client).text  # no file open


@pytest.mark.parametrize("name", ["../hf-chat", "hf-chat.toml", ".hidden", ""])
def test_a_profile_that_isnt_a_name_is_a_400(hf_page, name):
    client, _ = hf_page
    response = raw_view(client, name="brief", profile=name)
    assert response.status_code == 400, response.text
    assert response.text == "That isn't a profile name."
