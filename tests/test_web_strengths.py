"""Try strengths on the page, offline: Settings' Strength row and its line, the thread's
line while a sweep runs, /state's thread during a sweep, and Compare's strength columns
with "Use V in this chat", the chat's own column and the seed line with "Add a seed".

The row's line is drawn from a made-up /settings result, as tests/test_web_settings.py
draws the steered rows; Compare is drawn from a real sweep on a fake backend that steers
as Transformers does (a new strength starts nothing). The page's own flow, at 1280 and
390 px, is tests/test_browser_strengths.py's. Made-up text only.
"""

from __future__ import annotations

import asyncio
import copy
import html
import re
import threading
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.commands import model_starts
from tests.fake_llama import fake_llama, startup
from tests.fakes import FakeBackend
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import quiet, say, session_on
from tests.test_steering_llama_cpp import model_like
from tests.test_sweep import llama, sweep, transformers_chat  # noqa: F401 (a fixture)
from tests.test_web import GET, ORIGIN, PORT, SECRET, command
from tests.test_web_settings import TRANSFORMERS, row

LINE = "try-line"  # the line's id: a button that waits points at it

# --- Settings' Strength row: the button and its line -----------------------------------------


def panel(settings: dict[str, Any], waits: str | None = None, running=None) -> str:
    fragment = web.templates.get_template("settings.html").render(
        **web.settings_panel(settings, waits, running)
    )
    return row(html.unescape(fragment), "steering_scale")


def with_sweep(values: list[tuple[float, list[int]]], starts: int = 0) -> dict[str, Any]:
    """TRANSFORMERS (strength 1.5 in the chat, 0.5 in the profile) with /settings' `sweep`."""
    settings: dict[str, Any] = copy.deepcopy(TRANSFORMERS)
    settings["sweep"] = {
        "name": "steering_scale",
        "values": [{"value": v, "seeds": seeds} for v, seeds in values],
        "starts": starts,
    }
    return settings


def button(fragment: str) -> str:
    found = re.search(r'<button [^>]*data-action="try-strengths"[^>]*>Try strengths<', fragment)
    assert found, "no Try strengths button"
    return found.group(0)


def line(fragment: str) -> str | None:
    found = re.search(rf'<p class="gl" id="{LINE}">(.*?)</p>', fragment, re.S)
    return found.group(1) if found else None


DEFAULTS = [(0.0, [7]), (0.75, [7]), (1.5, []), (2.25, [7])]


def test_the_line_lists_only_the_strengths_it_will_make_with_the_same_seed():
    fragment = panel(with_sweep(DEFAULTS))
    assert line(fragment) == (
        "Answers your last message again at strength 0.0, 0.75 and 2.25 with the same seed "
        "(3 replies), then opens Compare."
    )
    assert "aria-disabled" not in button(fragment)


def test_one_strength_to_make_is_one_reply():
    values = [(0.0, []), (0.75, [7]), (1.5, []), (2.25, [])]
    assert line(panel(with_sweep(values))) == (
        "Answers your last message again at strength 0.75 with the same seed (1 reply), then "
        "opens Compare."
    )


def test_with_more_than_one_seed_the_line_counts_the_replies():
    values = [(0.0, [7, 9]), (0.75, [7, 9]), (1.5, []), (2.25, [7, 9])]
    assert line(panel(with_sweep(values))) == (
        "Answers your last message again at strength 0.0, 0.75 and 2.25 with the same seeds "
        "(6 replies), then opens Compare."
    )


def test_seeds_that_differ_by_strength_count_as_more_than_one():
    """After a stop, one strength can lack a seed the others have."""
    values = [(0.0, [9]), (0.75, [7, 9]), (1.5, []), (2.25, [7, 9])]
    assert line(panel(with_sweep(values))) == (
        "Answers your last message again at strength 0.0, 0.75 and 2.25 with the same seeds "
        "(5 replies), then opens Compare."
    )


def test_on_llama_cpp_the_line_says_how_many_starts():
    settings = {**with_sweep(DEFAULTS, starts=4), "backend": "llama.cpp"}
    assert line(panel(settings)) == (
        "Answers your last message again at strength 0.0, 0.75 and 2.25 with the same seed "
        "(3 replies), then opens Compare. On llama.cpp the model starts again for each new "
        "strength and once to come back: 4 starts."
    )


def test_when_every_strength_has_its_reply_the_button_opens_compare():
    values = [(0.0, []), (0.75, []), (1.5, []), (2.25, [])]
    fragment = panel(with_sweep(values, starts=0))
    assert line(fragment) == (
        "This message already has a reply at strength 0.0, 0.75, 1.5 and 2.25. Try strengths "
        "opens Compare. To try others, change the strength first."
    )
    assert "aria-disabled" not in button(fragment)


def test_at_strength_0_in_the_chat_and_the_profile_the_button_waits_and_says_why():
    settings: dict[str, Any] = copy.deepcopy(TRANSFORMERS)
    settings["settings"]["steering_scale"] = {"value": 0.0, "origin": "default"}
    settings["sweep"] = None
    fragment = panel(settings)
    assert line(fragment) == (
        "This chat's strength is 0, in the chat and in its profile. Set a strength first."
    )
    assert 'aria-disabled="true"' in button(fragment)
    assert f'aria-describedby="{LINE}"' in button(fragment)


def test_at_strength_0_in_the_chat_only_it_waits_for_a_reply_not_a_strength():
    """The profile's strength is the sweep's base then: only a missing reply stops it."""
    settings: dict[str, Any] = copy.deepcopy(TRANSFORMERS)
    settings["settings"]["steering_scale"] = {
        "value": 0.0,
        "origin": "chat",
        "profile": {"value": 0.5, "origin": "profile"},
    }
    settings["sweep"] = None
    fragment = panel(settings)
    assert line(fragment) == "Try strengths waits until your last message has a reply."
    assert 'aria-disabled="true"' in button(fragment)


def test_with_no_reply_to_start_from_the_button_waits_and_says_why():
    settings: dict[str, Any] = copy.deepcopy(TRANSFORMERS)
    settings["sweep"] = None
    fragment = panel(settings)
    assert line(fragment) == "Try strengths waits until your last message has a reply."
    assert 'aria-disabled="true"' in button(fragment)
    assert f'aria-describedby="{LINE}"' in button(fragment)


def test_while_a_reply_is_written_the_button_waits_with_the_panel_and_has_no_line():
    settings: dict[str, Any] = copy.deepcopy(TRANSFORMERS)
    settings["sweep"] = None  # the turn being written isn't a reply yet
    running = {"command": "say", "args": "Hi", "k": 1, "n": 1}
    fragment = panel(settings, "Changes wait until this reply is done.", running)
    assert line(fragment) is None
    assert 'aria-disabled="true" aria-describedby="settings-waits"' in button(fragment)


SWEEPING: dict[str, Any] = {
    "command": "sweep",
    "args": "steering_scale",
    "k": 1,
    "n": 1,
    "sweep": {"name": "steering_scale", "value": 0.75, "k": 2, "n": 3, "from_reply": "t1"},
}


def test_while_a_sweep_runs_the_line_gives_its_place_not_a_plan():
    """/settings' `sweep` is worked out from the strength being tried, so the line says
    the place from /state instead."""
    settings = with_sweep([(0.0, [7]), (0.375, [7]), (0.75, []), (1.125, [7])])
    fragment = panel(settings, web.panel_waits("sweep"), SWEEPING)
    assert line(fragment) == (
        "Trying strength 0.75 (2 of 3)… The strength goes back when it's done."
    )
    assert 'aria-disabled="true"' in button(fragment)


def test_while_a_sweep_runs_the_panel_says_until_when_its_changes_wait():
    assert web.panel_waits("sweep") == "Changes wait until the strengths are tried."
    assert web.panel_waits("regen") == "Changes wait until this reply is done."


# --- the thread while a sweep runs ------------------------------------------------------------


def test_the_thread_s_line_says_the_strength_being_tried():
    """Only the tab that started the sweep opens Compare, so the line doesn't promise it."""
    assert web.sweep_status(SWEEPING) == "Trying strength 0.75 (2 of 3)…"


def test_after_the_last_strength_the_line_says_it_is_going_back():
    back = {**SWEEPING, "sweep": {**SWEEPING["sweep"], "k": 3, "value": 1.125, "back": True}}
    assert web.sweep_status(back) == "Going back to this chat's strength…"


def test_no_line_for_another_command_or_before_the_first_strength():
    assert web.sweep_status({"command": "regen", "args": "", "k": 1, "n": 2}) is None
    assert web.sweep_status({**SWEEPING, "sweep": None}) is None
    assert web.sweep_status(None) is None


def test_during_a_sweep_state_s_thread_ends_on_the_reply_it_started_from(root, tiny_tokenizer):
    """The head moves to each new reply as it's made; the thread /state draws stays put."""
    c, _ = transformers_chat(root, tiny_tokenizer)
    say(c)
    start = c.run("state", "", quiet)["head"]
    seen: list[tuple[str | None, str]] = []

    def look(event: dict[str, Any]) -> None:
        if event["event"] == "sweep_value" and event["k"] > 1:
            state = c.run("state", "", quiet)
            seen.append((state["head"], state["turns"][-1]["turn_id"]))

    sweep(c, "steering_scale", look)
    assert len(seen) == 2
    assert all(head != start for head, _ in seen), "the head didn't move: nothing to hold"
    assert [last for _, last in seen] == [start, start]


def test_state_says_when_a_sweep_is_going_back(llama):  # noqa: F811
    """On llama.cpp the last start comes back to the chat's strength: /state's place says
    so, as the start the page shows has no strength of its own."""
    c, _ = llama
    say(c)
    backs: list[Any] = []

    def look(event: dict[str, Any]) -> None:
        if event["event"] == "status" and event["status"] == "starting":
            backs.append(c.run("state", "", quiet)["running"]["sweep"].get("back"))

    sweep(c, "steering_scale", look)
    assert backs == [None, None, None, True]


# --- Compare's strength columns ----------------------------------------------------------------


@pytest.fixture
def steered_web(root, tiny_tokenizer):
    """The page over a chat on `steered` at ×4, on a fake backend that steers as
    Transformers does."""
    steer_root(root)
    backend = FakeBackend([" Hi."] * 30, tokenizer=tiny_tokenizer)
    backend.name = "transformers"
    session = session_on(root, tiny_tokenizer, backend)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        run(client, "profile", steered(root, scale="4.0"))
        yield client


def run(client, name: str, args: str = "") -> dict[str, Any]:
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def compare(client, call: str | None = None) -> str:
    """Compare for `call`, or for the thread's last reply."""
    call = call or run(client, "state")["turns"][-1]["call_id"]
    response = client.get("/view/compare", params={"call": call}, headers=GET)
    assert response.status_code == 200, response.text
    return html.unescape(response.text)


def heads(fragment: str) -> list[str]:
    """Each column head's markup, left to right."""
    found = re.search(r'<div class="cmp-row cmp-heads" role="row">(.*?)</div>', fragment, re.S)
    assert found, "no column heads"
    return found.group(1).split('<span class="colh"')[1:]


def uses(fragment: str) -> list[tuple[str, str]]:
    """Each Use button: (what it sends, its label)."""
    return re.findall(r'data-action="use-strength" data-args="([^"]*)"[^>]*>([^<]*)<', fragment)


def swept(client) -> str:
    run(client, "say", "Hi")
    run(client, "sweep", "steering_scale")
    return compare(client)


def test_each_strength_column_offers_use_and_the_chat_s_own_says_in_this_chat(steered_web):
    fragment = swept(steered_web)
    columns = heads(fragment)
    labels = [re.search(r">(Strength [\d.]+)<", h) for h in columns]
    assert [m.group(1) if m else None for m in labels] == [
        "Strength 0.0",
        "Strength 2.0",
        "Strength 4.0",
        "Strength 6.0",
    ]
    assert [uses(h) for h in columns] == [
        [("steering_scale 0.0", "Use 0.0 in this chat")],
        [("steering_scale 2.0", "Use 2.0 in this chat")],
        [],
        [("steering_scale 6.0", "Use 6.0 in this chat")],
    ]
    assert "In this chat" in columns[2]
    assert all("In this chat" not in h for i, h in enumerate(columns) if i != 2)


def test_each_card_in_a_row_names_its_seed(steered_web):
    """Compare scrolled sideways takes a row's seed label out of view with the columns left
    of it, so each card's foot names its seed too, after its place among the replies."""
    run(steered_web, "say", "Hi")
    run(steered_web, "sweep", "steering_scale")
    run(steered_web, "regen")
    run(steered_web, "sweep", "steering_scale")
    fragment = compare(steered_web)
    rows = fragment.split('<div class="cmp-row" role="row">')[1:]
    assert len(rows) == 2, f"{len(rows)} rows"
    for each in rows:
        seed = re.search(r'role="rowheader">seed (\d+)<', each)
        assert seed, "a row with no seed label"
        feet = re.findall(r'<p class="cfoot"><span>(.*?)</span>', each, re.S)
        assert len(feet) == 4
        assert all(re.match(rf"reply \d+ of \d+ · seed {seed.group(1)} · ", f) for f in feet), feet


def test_under_700_px_use_is_in_the_first_row_s_cards(steered_web):
    """The heads are hidden there, so each of the first row's cards has its own Use."""
    fragment = swept(steered_web)
    cards = re.findall(r'<p class="cellh">(.*?)</p>', fragment, re.S)
    assert [uses(c) for c in cards] == [
        [("steering_scale 0.0", "Use 0.0 in this chat")],
        [("steering_scale 2.0", "Use 2.0 in this chat")],
        [],
        [("steering_scale 6.0", "Use 6.0 in this chat")],
    ]
    assert "In this chat" in cards[2]


def test_after_use_the_chat_s_column_says_it_from_the_next_reply(steered_web):
    """Use 2.0 sets the chat's strength; the reply shown is still at 4.0, so the 2.0 column
    says the chat uses it from the next reply, and 4.0, the profile's, goes back to it."""
    swept(steered_web)
    run(steered_web, "set", "steering_scale 2.0")
    columns = heads(compare(steered_web))
    assert '<span class="inchat">In this chat, from the next reply</span>' in columns[1]
    assert uses(columns[1]) == []
    assert sum('<span class="inchat">' in h for h in columns) == 1
    assert uses(columns[2]) == [("steering_scale", "Use 4.0 in this chat")]
    assert all('<span class="inchat">In this chat</span>' not in h for h in columns)


def test_the_seed_line_counts_the_seeds_and_add_a_seed_sends_the_columns_values(steered_web):
    fragment = swept(steered_web)
    seeds = re.search(r'<div class="cmp-seeds" id="cmp-seeds">(.*?)</div>', fragment, re.S)
    assert seeds, "no seed line"
    assert '<span class="sl" role="status">1 seed: one sample at each strength. Add a' in (
        seeds.group(1)
    )
    assert 'data-action="add-seed" data-values="0.0 2.0 4.0 6.0"' in seeds.group(1)


def test_the_replies_pop_out_heads_each_strength_s_group_by_its_strength(steered_web):
    """A sweep's groups, in the order made: the dividers state each group, with no history
    of how it was made."""
    swept(steered_web)
    call = run(steered_web, "state")["turns"][-1]["call_id"]
    response = steered_web.get("/view/replies", params={"call": call}, headers=GET)
    assert response.status_code == 200, response.text
    dividers = re.findall(r'<p class="divider">(.*?)</p>', html.unescape(response.text))
    assert dividers == ["At strength 0.0", "At strength 2.0", "At strength 6.0"]


def test_no_head_lists_its_reply_numbers(steered_web):
    """Each card's foot says "reply k of n", so the heads don't list them too."""
    columns = heads(swept(steered_web))
    assert all('class="sub"' not in h for h in columns), columns[0]


def test_two_seeds_make_two_rows_and_one_lead_sentence(steered_web):
    swept(steered_web)
    run(steered_web, "regen")
    run(steered_web, "sweep", "steering_scale 0.0 2.0 4.0 6.0")
    fragment = compare(steered_web)
    assert fragment.count('<span class="seed" role="rowheader">') == 2
    assert '<span class="sl" role="status">2 seeds at each strength.' in fragment
    assert (
        '<p class="cmp-lead">Each row reuses one seed, so its replies differ only in '
        "strength.</p>" in fragment
    )
    cards = re.findall(r'<p class="cellh">(.*?)</p>', fragment, re.S)
    assert len(cards) == 8
    assert [len(uses(c)) for c in cards] == [1, 1, 0, 1] + [0] * 4, "Use past the first row"


def test_one_seed_keeps_the_sentence_that_names_the_replies(steered_web):
    fragment = swept(steered_web)
    assert "reused the seed of reply 1, so each row differs only in strength." in fragment


def test_replies_that_differ_in_more_than_strength_get_no_use_and_no_seed_line(steered_web):
    """The sweep matches on every setting: after a new temperature it makes a reply at the
    chat's own strength too, and Compare can't say a column is only a strength."""
    run(steered_web, "say", "Hi")
    run(steered_web, "set", "temperature 0.3")
    run(steered_web, "sweep", "steering_scale")
    fragment = compare(steered_web)
    assert uses(fragment) == []
    assert "cmp-seeds" not in fragment


def test_while_a_command_runs_use_and_add_a_seed_wait(steered_web, monkeypatch):
    """Compare drawn mid-command (a second tab): its buttons wait, as the bookmarks do."""
    fragment = swept(steered_web)
    assert 'aria-disabled="true"' not in "".join(
        re.findall(r'<button [^>]*data-action="(?:use-strength|add-seed)"[^>]*>', fragment)
    )
    real = web.result_of

    async def running(worker, name, args=""):
        out = await real(worker, name, args)
        if name == "state":
            out = {**out, "running": {"command": "regen", "args": "", "k": 1, "n": 1}}
        return out

    monkeypatch.setattr(web, "result_of", running)
    fragment = compare(steered_web)
    buttons = re.findall(r'<button [^>]*data-action="(?:use-strength|add-seed)"[^>]*>', fragment)
    assert buttons and all('aria-disabled="true"' in b for b in buttons)


def test_add_a_seed_is_only_on_your_last_message_s_compare(steered_web):
    """/regen and /sweep answer your last message: an earlier message's Compare keeps its
    seed line and Use, but has no Add a seed."""
    swept(steered_web)
    run(steered_web, "say", "Again")
    earlier = run(steered_web, "state")["turns"][1]["call_id"]
    fragment = compare(steered_web, earlier)
    assert "1 seed: one sample at each strength." in fragment
    assert uses(fragment), "no Use on an earlier message's strengths"
    assert 'data-action="add-seed"' not in fragment


def test_a_seed_some_strengths_lack_is_counted_by_strength(steered_web):
    """Add a seed stopped after 0.0: the new seed has a reply at 4.0 (its /regen) and at 0.0
    only, so the line says how many seeds each strength has."""
    swept(steered_web)
    run(steered_web, "regen")
    run(steered_web, "sweep", "steering_scale 0.0")
    fragment = compare(steered_web)
    assert fragment.count('<span class="seed" role="rowheader">') == 2
    assert '<span class="sl" role="status">2 seeds at strength 0.0 and 4.0, 1 at 2.0 and 6.0.' in (
        fragment
    )


def test_rows_that_each_lack_a_strength_aren_t_called_one_seed_at_each(steered_web):
    """Use 3.0, then Regenerate: seed 42 has replies at 0.0, 2.0, 4.0 and 6.0, the new seed
    one at 3.0 only. Each strength has one seed, but there are two in all."""
    swept(steered_web)
    run(steered_web, "set", "steering_scale 3.0")
    run(steered_web, "regen")
    fragment = compare(steered_web)
    assert fragment.count('<span class="seed" role="rowheader">') == 2
    line = (
        '<span class="sl" role="status">1 seed at each strength, 2 in all. Add a seed makes 10 '
        "more replies: one at each strength, and 5 where a seed has none yet.</span>"
    )
    assert line in fragment


def test_two_strengths_at_different_seeds_are_cards_with_no_use_or_seed_line(steered_web):
    """Only strength differs between the groups, but no seed is in both: no rows, so no
    columns to use or to add a seed to."""
    run(steered_web, "say", "Hi")
    run(steered_web, "set", "steering_scale 2.0")
    run(steered_web, "regen")
    fragment = compare(steered_web)
    assert 'class="cmp-cards"' in fragment
    assert uses(fragment) == []
    assert "cmp-seeds" not in fragment


def add_seed(fragment: str) -> str:
    found = re.search(r'<button [^>]*data-action="add-seed"[^>]*>', fragment)
    assert found, "no Add a seed"
    return found.group(0)


def test_add_a_seed_waits_while_the_chat_is_at_a_strength_compare_has_no_column(steered_web):
    """Its /regen makes the new seed's first reply at the chat's strength: at 3.0 that would
    be a fifth column with one reply. Use still works, and puts it right."""
    swept(steered_web)
    run(steered_web, "set", "steering_scale 3.0")
    fragment = compare(steered_web)
    assert 'aria-describedby="seed-waits"' in add_seed(fragment)
    assert (
        '<span class="waits" id="seed-waits">This chat is at strength 3.0, which has no reply '
        "here. Add a seed waits until the chat is at one of these strengths.</span>" in fragment
    )
    assert 'aria-disabled="true"' not in "".join(
        re.findall(r'<button [^>]*data-action="use-strength"[^>]*>', fragment)
    )


def test_add_a_seed_waits_while_another_setting_differs_from_compare_s(steered_web):
    """At another temperature the new seed's replies would differ in more than strength."""
    swept(steered_web)
    run(steered_web, "set", "temperature 0.3")
    fragment = compare(steered_web)
    assert 'aria-describedby="seed-waits"' in add_seed(fragment)
    assert (
        '<span class="waits" id="seed-waits">Waits until this chat is back at '
        "temperature 0.6.</span>" in fragment
    )


def test_on_llama_cpp_use_says_the_model_starts(steered_web, monkeypatch):
    """A new strength starts llama-server again, so Use carries the line the page shows
    while it does; on Transformers nothing starts."""
    assert "data-starting" not in swept(steered_web)
    real = web.result_of

    async def on_llama_cpp(worker, name, args=""):
        out = await real(worker, name, args)
        return {**out, "backend": "llama.cpp"} if name == "settings" else out

    monkeypatch.setattr(web, "result_of", on_llama_cpp)
    columns = heads(compare(steered_web))
    starting = [re.findall(r'data-starting="([^"]*)"', h) for h in columns]
    assert starting == [
        ["Starting the model at strength 0.0…"],
        ["Starting the model at strength 2.0…"],
        [],
        ["Starting the model at strength 6.0…"],
    ]


def test_the_seed_line_says_what_add_a_seed_makes(steered_web):
    """Its /regen at the chat's strength, 4.0, and its sweep at 0.0, 2.0 and 6.0: one more
    reply at each strength. On Transformers nothing starts."""
    fragment = swept(steered_web)
    assert (
        '<span class="sl" role="status">1 seed: one sample at each strength. Add a seed makes 4 '
        "more replies, one at each strength.</span>"
    ) in fragment


@pytest.mark.parametrize(
    ("before", "at", "makes", "gaps", "n", "starts"),
    [
        # Use 3.0, then Regenerate: seed 42 has none at 3.0, the new seed none at the others.
        ([("set", "steering_scale 3.0"), ("regen", "")], "3.0", 10, 5, 6, 6),
        # Add a seed stopped after 0.0: its seed has none at 2.0 and 6.0.
        ([("regen", ""), ("sweep", "steering_scale 0.0")], "4.0", 6, 2, 4, 4),
    ],
)
def test_add_a_seed_counts_the_gaps_its_sweep_fills(
    steered_web, monkeypatch, before, at, makes, gaps, n, starts
):
    """Its sweep makes every seed that has no reply at a strength, not only the new one:
    the line's replies and starts, and its place's "1 of n", count those too, and Add a
    seed then makes just that."""
    swept(steered_web)
    for name, args in before:
        run(steered_web, name, args)
    real = web.result_of

    async def on_llama_cpp(worker, name, args=""):
        out = await real(worker, name, args)
        return {**out, "backend": "llama.cpp"} if name == "settings" else out

    monkeypatch.setattr(web, "result_of", on_llama_cpp)
    fragment = compare(steered_web)
    assert (
        f"Add a seed makes {makes} more replies: one at each strength, and {gaps} where a seed "
        f"has none yet; on llama.cpp, {starts} model starts.</span>"
    ) in fragment
    button = add_seed(fragment)
    assert f'data-adding="Adding a seed: strength {at} (1 of {n})…"' in button, button
    values = re.search(r'data-values="([^"]*)"', button)
    assert values
    # What Add a seed sends: /regen, then /sweep at the columns' strengths.
    made = run(steered_web, "regen")
    ran = run(steered_web, "sweep", f"steering_scale {values.group(1)}")
    assert len(made["replies"]) + sum(len(v["replies"]) for v in ran["values"]) == makes
    assert 1 + len(ran["values"]) == n
    assert model_starts(float(at), [v["value"] for v in ran["values"]]) == starts


def test_with_add_a_seed_waiting_the_seed_line_says_nothing_it_would_make(steered_web):
    swept(steered_web)
    run(steered_web, "set", "steering_scale 3.0")
    fragment = compare(steered_web)
    assert "more replies" not in fragment


def test_on_llama_cpp_the_seed_line_says_add_a_seed_s_starts(steered_web, monkeypatch):
    """Add a seed's /regen is at the chat's strength, 4.0; its sweep starts the model at each
    other column's, 0.0, 2.0 and 6.0, and once to come back: 4 starts."""
    swept(steered_web)
    real = web.result_of

    async def on_llama_cpp(worker, name, args=""):
        out = await real(worker, name, args)
        return {**out, "backend": "llama.cpp"} if name == "settings" else out

    monkeypatch.setattr(web, "result_of", on_llama_cpp)
    fragment = compare(steered_web)
    assert (
        '<span class="sl" role="status">1 seed: one sample at each strength. Add a seed makes 4 '
        "more replies, one at each strength; on llama.cpp, 4 model starts.</span>"
    ) in fragment


def test_while_a_sweep_runs_views_wait_until_the_strengths_are_tried():
    """The same words for Try strengths, Add a seed and a /sweep typed in the terminal: the
    running args can't tell the last two apart."""
    for args in ("steering_scale", "steering_scale 0.0 2.0 6.0"):
        running = {"command": "sweep", "args": args, "k": 2, "n": 3}
        assert web.waits_words({"model": "ready", "running": running}) == (
            "Waits until the strengths are tried."
        )


def test_a_start_during_a_sweep_is_for_the_chat_s_own_profile():
    """The thread's start line names the profile while a sweep starts the model."""
    state = {
        "model": "starting",
        "running": {"command": "sweep", "args": "steering_scale", "k": 2, "n": 3},
        "profile": "steered",
        "log_id": "20261208-000000-000000",
    }
    row = {"name": "steered", "model_name": "tiny", "backend": "llama.cpp"}
    assert web.starting_profile(state, [row]) is row


def test_one_seed_at_four_strengths_is_still_the_same_seed():
    """After Use, the chat's strength can be one the defaults don't hold: four replies, one
    seed."""
    values = [(0.0, [7]), (0.75, [7]), (1.5, [7]), (2.25, [7])]
    assert line(panel(with_sweep(values))) == (
        "Answers your last message again at strength 0.0, 0.75, 1.5 and 2.25 with the same "
        "seed (4 replies), then opens Compare."
    )


def view_as_the_sweep_starts(
    monkeypatch, root, tiny_tokenizer, path: str, read_first: str, waits: bool = False
) -> Any:
    """`path`'s answer when the view reads `read_first` during a sweep's last reply, and the
    sweep's start back at 4.0 begins before its next read. A read queued then would wait until
    the sweep ends, so a view that waits fails here; with `waits`, a view that doesn't wait
    fails, and its answer comes once the sweep ends. `path` may name `{call}`, the chat's
    reply."""
    steer_root(root)
    model_like(root)
    seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    session = session_on(root, tiny_tokenizer)
    steered(root, backend="llama.cpp")
    in_reply, reply_gate = threading.Event(), threading.Event()
    back, start_gate = threading.Event(), threading.Event()
    read = threading.Event()
    finals: list[Any] = []

    def final(chunk: dict[str, Any]) -> None:
        finals.append(chunk)
        if len(finals) == 3:  # the sweep's last reply, before its start back at 4.0
            in_reply.set()
            reply_gate.wait(30)

    def during_start() -> None:
        if back.is_set() or not in_reply.is_set():
            return
        back.set()
        start_gate.wait(30)

    def held(real):
        async def ask(self, name: str, args: str) -> Any:
            answer = await real(self, name, args)
            if name == read_first and in_reply.is_set() and not read.is_set():
                read.set()  # read mid-reply; the start begins before the view's next read
                await asyncio.to_thread(back.wait, 30)
            return answer

        return ask

    monkeypatch.setattr(web.Worker, "ask", held(web.Worker.ask))
    monkeypatch.setattr(web.Worker, "ask_now", held(web.Worker.ask_now))
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        run(client, "profile", "steered")
        run(client, "say", "Hi")
        path = path.format(call=run(client, "state")["turns"][-1]["call_id"])
        seen["final"], seen["during_start"] = final, during_start
        answers: dict[str, Any] = {}

        def ask_for(what: str, send) -> threading.Thread:
            thread = threading.Thread(target=lambda: answers.update({what: send()}), daemon=True)
            thread.start()
            return thread

        swept = ask_for("sweep", lambda: command(client, "sweep", "steering_scale 0.0 2.0 6.0"))
        try:
            assert in_reply.wait(20), "the sweep's last reply never came"
            view = ask_for("view", lambda: client.get(path, headers=GET))
            assert read.wait(10), f"the view never read /{read_first}"
            reply_gate.set()
            assert back.wait(10), "the sweep never started back at 4.0"
            view.join(1 if waits else 5)
            if waits:
                assert "view" not in answers, f"{path} answered during the sweep's start"
            else:
                assert "view" in answers, f"{path} waited behind the sweep's start"
        finally:
            reply_gate.set()
            start_gate.set()
            swept.join(20)
        view.join(20)
        assert "result" in answers["sweep"].json()
        return answers["view"]


def test_the_picker_row_never_waits_behind_a_sweep_s_start(monkeypatch, root, tiny_tokenizer):
    """The row is drawn on every redraw. Its Settings count reads /settings, which runs at
    once during a reply but waits its turn once the sweep starts the model, until the sweep
    ends. Drawn then, the row leaves Settings out."""
    row = view_as_the_sweep_starts(monkeypatch, root, tiny_tokenizer, "/view/picker", "state")
    assert row.status_code == 200
    assert 'data-action="settings"' not in row.text


def test_the_picker_row_leaves_the_context_figure_out_if_it_would_wait(
    monkeypatch, root, tiny_tokenizer
):
    """Likewise when the start begins between the row's /settings and /prompt reads: Settings
    is drawn, the context figure isn't."""
    row = view_as_the_sweep_starts(monkeypatch, root, tiny_tokenizer, "/view/picker", "settings")
    assert row.status_code == 200
    assert 'data-action="settings"' in row.text
    assert 'class="ctx' not in row.text


@pytest.mark.parametrize(
    ("path", "read_first"),
    [
        ("/view/settings?redraw=1", "state"),
        ("/view/details?call={call}&redraw=1", "state"),
        ("/view/details?call={call}&redraw=1", "prompt"),
    ],
)
def test_a_panel_s_redraw_never_waits_behind_a_sweep_s_start(
    monkeypatch, root, tiny_tokenizer, path, read_first
):
    """Settings, open beside Compare, or Details is drawn again on every redraw. Its reads
    after /state would wait until the sweep ends: the redraw answers 204 instead, and the
    page keeps the panel as drawn until the next. Details reads /prompt, then /settings: a
    start between them answers 204 too."""
    panel = view_as_the_sweep_starts(monkeypatch, root, tiny_tokenizer, path, read_first)
    assert panel.status_code == 204


@pytest.mark.parametrize(
    ("path", "drawn"),
    [
        ("/view/settings", 'data-setting="steering_scale"'),
        ("/view/details?call={call}", "Details · this reply"),
    ],
)
def test_a_panel_you_open_during_a_sweep_s_start_waits_and_opens(
    monkeypatch, root, tiny_tokenizer, path, drawn
):
    """A panel you open asks without `redraw`: a 204 would draw nothing for the click. It
    waits until the sweep ends, then opens."""
    panel = view_as_the_sweep_starts(monkeypatch, root, tiny_tokenizer, path, "state", waits=True)
    assert panel.status_code == 200
    assert drawn in html.unescape(panel.text)
