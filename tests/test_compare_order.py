"""Compare over replies that differ in one number, as /sweep makes them: the columns sorted
by value, the split marker in whichever column was made first, one sentence for any number
of groups, and each reply's token count, on the page and in the terminal.

Offline, on the fake backend: the texts are chosen, not sampled. The thinking model's pair is
in tests/test_web_compare_reasoning.py.
"""

from __future__ import annotations

import html
import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.cli import format_compare
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_steering_chat import quiet, say
from tests.test_sweep import transformers_chat
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command

HEADS = re.compile(r'<span class="colh" role="columnheader">([^<]*)<')
CELLS = re.compile(r'role="cell" data-call="([^"]+)"')
MARKER = (
    '<span class="split"><span class="vh">first difference from the first column: </span></span>'
)


@contextmanager
def served(session: Session) -> Generator[TestClient]:
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client


@pytest.fixture
def chat(fetched_root, tiny_tokenizer):
    """A chat on the text profile, at temperature 0.6, with one exchange: (client, session).
    Each reply after it takes the next of `session.backend.replies`."""
    backend = FakeBackend([" One two three."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with served(session) as client:
        command(client, "profile", "text")
        result(client, "say", "Hi")
        yield client, session


def result(client, name: str, args: str = "") -> dict[str, Any]:
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def page(client, compared: dict[str, Any]) -> str:
    """Compare's page for the replies in `compared`, unescaped."""
    call = compared["replies"][0]["call_id"]
    response = client.get(f"/view/compare?call={call}", headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    return html.unescape(response.text)


def card(fragment: str, call: str) -> str:
    """A card's markup by its call, up to the next card."""
    start = fragment.index(f'data-call="{call}"')
    end = fragment.find('<div class="card"', start)
    return fragment[start : end if end > 0 else None]


def calls(compared: dict[str, Any], *ks: int) -> list[str]:
    by_k = {r["k"]: r["call_id"] for r in compared["replies"]}
    return [by_k[k] for k in ks]


def lead(fragment: str) -> str | None:
    found = re.search(r'<p class="cmp-lead">([^<]*)</p>', fragment)
    return found and found.group(1)


def swept(client, session, values: str, replies: list[str]) -> dict[str, Any]:
    """/sweep temperature at `values`, then /compare's result."""
    session.backend.replies = replies
    result(client, "sweep", f"temperature {values}")
    return result(client, "compare")


# --- the order ---------------------------------------------------------------------------


def test_four_values_made_out_of_order_come_sorted(chat):
    """0.6, then 0.9, 0.3 and 1.2: the columns run 0.3 to 1.2, on the page and in the
    terminal, and each reply keeps its number."""
    client, session = chat
    compared = swept(client, session, "0.9 0.3 1.2", [" One two four.", " One five.", " Six."])
    fragment = page(client, compared)
    assert HEADS.findall(fragment) == [
        "Temperature 0.3",
        "Temperature 0.6",
        "Temperature 0.9",
        "Temperature 1.2",
    ]
    assert CELLS.findall(fragment) == calls(compared, 3, 1, 2, 4)
    text = format_compare(compared)
    groups = [line for line in text.splitlines() if line.startswith("Group ")]
    assert groups == [
        "Group 1: temperature 0.3",
        "Group 2: temperature 0.6",
        "Group 3: temperature 0.9",
        "Group 4: temperature 1.2",
    ]
    lines = text.splitlines()  # reply K's line is line K
    assert ", group 2," in lines[1] and ", group 3," in lines[2]
    assert ", group 1," in lines[3] and ", group 4," in lines[4]


def test_a_text_setting_keeps_the_made_order(chat):
    """Sampler lists aren't numbers: the columns stay in the order the groups were made."""
    client, session = chat
    session.backend.replies = [" One two four.", " One five."]
    for samplers in ("top_p top_k min_p temperature", "min_p top_k top_p temperature"):
        result(client, "set", f"samplers {samplers}")
        result(client, "regen", "same")
    compared = result(client, "compare")
    assert HEADS.findall(page(client, compared)) == [
        "Samplers top_k, top_p, min_p, temperature",
        "Samplers top_p, top_k, min_p, temperature",
        "Samplers min_p, top_k, top_p, temperature",
    ]
    assert [line for line in format_compare(compared).splitlines() if "Group" in line][0] == (
        'Group 1: samplers ["top_k", "top_p", "min_p", "temperature"]'
    )


def test_strength_columns_are_headed_strength_v(root, tiny_tokenizer):
    """A sweep of a ×4 chat: 0, 2 and 6 beside 4, sorted, each headed by its strength, and
    the sentence says strength."""
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    c.run("sweep", "steering_scale", quiet)
    with served(c.session) as client:
        compared = result(client, "compare")
        fragment = page(client, compared)
    assert HEADS.findall(fragment) == [
        "Strength 0.0",
        "Strength 2.0",
        "Strength 4.0",
        "Strength 6.0",
    ]
    assert lead(fragment) == (
        "Replies 2–4 reused the seed of reply 1, so each row differs only in strength."
    )


# --- the marker ---------------------------------------------------------------------------


def test_the_marker_shows_in_a_column_made_before_the_first_column(chat):
    """0.3, made second, is the first column: reply 1, made before it, is marked where it
    parts from reply 2."""
    client, session = chat
    compared = swept(client, session, "0.3", [" One five."])
    fragment = page(client, compared)
    first, later = calls(compared, 1, 2)
    (pair,) = compared["pairs"]
    assert (pair["a"], pair["b"]) == (first, later)
    cut = pair["first_different_char"]
    text = compared["replies"][0]["text"]
    assert text[:cut] + MARKER + text[cut:] in card(fragment, first)
    assert "split" not in card(fragment, later)
    assert "first differs from the Temperature 0.3 one." in fragment


# --- the sentence -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "replies", "sentence"),
    [
        ("0.9", [" Two."], "Reply 2 reused the seed of reply 1"),
        ("0.9 0.3", [" Two.", " Three."], "Replies 2, 3 reused the seed of reply 1"),
        ("0.9 0.3 1.2", [" Two.", " Three.", " Four."], "Replies 2–4 reused the seed of reply 1"),
    ],
)
def test_the_sentence_names_the_replies_that_reused_the_first_seeds(
    chat, values, replies, sentence
):
    """Two, three and four groups."""
    client, session = chat
    compared = swept(client, session, values, replies)
    assert lead(page(client, compared)) == f"{sentence}, so each row differs only in temperature."


def test_the_sentence_names_three_settings_in_words(chat):
    """Three settings changed together, then /regen same: "a, b and c"."""
    client, session = chat
    session.backend.replies = [" Two."]
    for setting in ("temperature 0.9", "top_k 20", "top_p 0.8"):
        result(client, "set", setting)
    result(client, "regen", "same")
    compared = result(client, "compare")
    assert lead(page(client, compared)) == (
        "Reply 2 reused the seed of reply 1, so each row differs only in temperature, top_k "
        "and top_p."
    )


def test_no_sentence_when_a_cell_is_missing_or_the_prompts_differ(chat):
    """0.9 has no reply at seed 43, so no sentence; once it has one, the sentence; then one
    reply's prompt differs, and the rows don't differ only in temperature."""
    client, session = chat
    session.backend.replies = [" Two.", " Three.", " Four.", " Five.", " Six."]
    result(client, "sweep", "temperature 0.9")
    result(client, "regen")  # seed 43 at 0.6
    result(client, "sweep", "temperature 0.3")
    compared = result(client, "compare")
    assert len(compared["groups"]) == 3 and compared["same_prompt"] is True
    fragment = page(client, compared)
    assert 'class="cmp-grid"' in fragment and lead(fragment) is None
    result(client, "sweep", "temperature 0.9")  # seed 43 at 0.9: every cell filled
    compared = result(client, "compare")
    assert lead(page(client, compared)) == (
        "Replies 2, 4, 5, 6 reused the seeds of replies 1, 3, "
        "so each row differs only in temperature."
    )
    conversation = session.conversation
    assert conversation is not None
    conversation.calls[compared["replies"][-1]["call_id"]]["prompt_ids"] = [1, 2, 3]
    compared = result(client, "compare")
    assert compared["same_prompt"] is False
    assert lead(page(client, compared)) is None


# --- the count ----------------------------------------------------------------------------


def test_each_reply_gives_its_output_token_count(chat):
    """The count is the call's output IDs, as the status line counts them: in the result,
    in each card's foot, and in the terminal's reply lines. Two seeds at one temperature
    are cards; the same seeds at another are a grid."""
    client, session = chat
    session.backend.replies = [" Two.", " Three!", " Four four."]
    result(client, "regen")
    cards = result(client, "compare")
    shown = [(cards, page(client, cards), False)]  # the page as it is now
    result(client, "sweep", "temperature 0.3")
    grid = result(client, "compare")
    shown.append((grid, page(client, grid), True))
    conversation = session.conversation
    assert conversation is not None
    for compared, fragment, numbered in shown:
        assert ('class="cmp-grid"' in fragment) is numbered
        lines = format_compare(compared).splitlines()
        n = len(compared["replies"])
        for reply in compared["replies"]:
            count = len(conversation.calls[reply["call_id"]]["output_ids"])
            assert reply.get("output_tokens") == count
            place = f"reply {reply['k']} of {n} · seed {reply['seed']} · " if numbered else ""
            foot = f"{place}{count} tokens"
            assert f"<span>{foot}" in card(fragment, reply["call_id"])
            assert f", {count} tokens" in lines[reply["k"]]


def test_the_sentence_names_the_reply_that_used_each_seed_first(chat):
    """Seeds 42, 43, 43, 42 at 0.6, 0.9, 0.6, 0.9: reply 3 reused reply 2's seed, not reply
    1's, so the sentence names replies 1 and 2 as the ones whose seeds were reused."""
    client, session = chat
    session.backend.replies = [" Two.", " Three.", " Four."]
    result(client, "set", "temperature 0.9")
    result(client, "regen")
    result(client, "set", "temperature 0.6")
    result(client, "regen", "same")
    result(client, "sweep", "temperature 0.9")
    compared = result(client, "compare")
    assert [(r["seed"], r["k"]) for r in compared["replies"]] == [
        (42, 1),
        (43, 2),
        (43, 3),
        (42, 4),
    ]
    assert lead(page(client, compared)) == (
        "Replies 3, 4 reused the seeds of replies 1, 2, so each row differs only in temperature."
    )


def test_a_reply_whose_record_has_no_output_ids_can_t_be_counted(chat):
    """Two seeds at one temperature: no pair reads the output IDs, so only the count does.
    It says the record can't be read, as a pair does, rather than "0 tokens"."""
    client, session = chat
    session.backend.replies = [" Two."]
    second = result(client, "regen")["replies"][0]["call"]["call_id"]
    conversation = session.conversation
    assert conversation is not None
    conversation.calls[second].pop("output_ids")
    refused = (
        "Can't read this chat's records (KeyError: 'output_ids'). A log another program "
        "wrote or edited can cause this; if not, it's a bug in Clarity."
    )
    answer = command(client, "compare").json()
    assert answer.get("error") == f"/compare: {refused}", answer
    shown = client.get(f"/view/compare?call={second}", headers={**AUTH, **SAME})
    assert (shown.status_code, shown.text) == (503, refused)
