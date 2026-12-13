"""Details' Track section, offline: a tracked reply's reading on the page. It sits after
"What the model got" and only on a tracked call. Its summary repeats the main reading; it
holds the bar, the reading before the reply with its arithmetic, each side, the reply's
mean, the try's line, a line for each further table, the steering line and a link.

On the fake Transformers backend, whose readings are made up, with made-up try records
(tests/test_track_try.py). The browser draws it in tests/test_browser_track.py. Made-up
text only.
"""

from __future__ import annotations

import html
import re
from statistics import fmean
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.backends import CHECK_HELP
from tests.test_track_profile import CALM, digest, other_vector, session, tracked
from tests.test_track_reading import CALM_AT_2, NO_TRY, PASSED_LABEL, call, strict
from tests.test_track_try import CONFIRM_FAILED, PASSED, write_tried
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command

__all__ = ["session"]  # the tiny model's project on a fake Transformers backend

PASSED_AT_2 = {"block": 2, "picked": True, "passed": True}
# PASSED's and CONFIRM_FAILED's pairs at block 2: the negative side reads -4 to 0 (mean
# -2), the positive 3 to 7 (mean 5); the spread is 4. The confirm read 6 higher in
# PASSED, 3 in CONFIRM_FAILED; a random direction 0.5.
SIDE_LINES = [
    "The negative side: the pairs' negative prompts read −2.00 on average, from −4.00 to 0.00.",
    "The positive side: the pairs' positive prompts read 5.00 on average, from 3.00 to 7.00.",
]
KEY = "Solid: before the reply. Hollow: the reply's mean, which wasn't tried on new messages."
LINK = "What a reading shows, in the guide"
DOT = (
    "It has a dot on the bar and no fraction: the try on new messages reads only where a reply "
    "starts, and in one of Clarity's tests the mean moved far less."
)


def details_of(session, tables=(CALM_AT_2,), steering="", cancel_after=None):
    """A tracked chat's one reply on the page: (its Details, its call record)."""
    name = tracked(session.root, list(tables), steering=steering)
    session.backend.cancel_after = cancel_after
    session.backend.replies = [" A made-up reply of some length."]
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", name).json()
        call_id = command(client, "say", "A made-up message.").json()["result"]["call"]["call_id"]
        response = client.get(f"/view/details?call={call_id}", headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    assert session.conversation is not None
    return response.text, session.conversation.calls[call_id]


def section(page: str) -> str | None:
    found = re.search(r'<details class="sec" data-key="track"[^>]*>.*?</details>', page, re.S)
    return found and found.group(0)


def text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def summary(page: str) -> str:
    found = section(page)
    assert found, "no Track section"
    heading = re.search(r'<span class="n">(.*?)</span>', found, re.S)
    assert heading, "no summary line"
    return text(heading[1])


def lines(page: str) -> list[str]:
    """The section's lines, in order, the bar's own labels left out."""
    found = section(page)
    assert found, "no Track section"
    return [text(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", found, re.S)]


def minus(x: float) -> str:
    """A number as the page's sentences give it, with a minus sign."""
    return f"{x:.2f}".replace("-", "\u2212")


def mean_line(record: dict[str, Any]) -> str:
    """The reply's mean as Details gives it; on a passed vector the next line says why it has
    no fraction."""
    values = record["track"][0]["values"]["2"]
    return f"The reply's mean: {minus(fmean(values))}, over its {len(values)} tokens."


def test_a_passed_reading_is_placed_and_shows_its_arithmetic(session):
    write_tried(session, PASSED, PASSED_AT_2)
    page, record = details_of(session)
    values = record["track"][0]["values"]["2"]
    before, fraction = values[0], (values[0] + 2.0) / 7.0
    assert re.search(
        r'data-key="prompt".*?</details>\n<details class="sec" data-key="track"', page, re.S
    ), "the section doesn't follow What the model got"
    assert summary(page) == (
        f"calm: {fraction:.2f} of the way from negative to positive before the reply (block 2); "
        f"reply mean {fmean(values):.2f}, not placed"
    )
    assert lines(page) == [
        KEY,
        f"Before the reply: {minus(before)}, at the prompt's last token, {minus(fraction)} of "
        "the way from the negative side to the positive.",
        f"({minus(before)} − (−2.00)) ÷ (5.00 − (−2.00)) = {minus(fraction)}",
        *SIDE_LINES,
        mean_line(record),
        DOT,
        "Passed on new messages. Under the first system pair whose sides differ, "
        "8 new messages read 6.00 higher on average under the positive one at block 2. That's "
        "more than the pairs' own spread, 4.00, and more than the largest difference along "
        "any of 20 random directions, 0.50.",
        LINK,
    ]


def test_the_bar_places_the_reading_between_the_sides_means(session):
    write_tried(session, PASSED, PASSED_AT_2)
    page, record = details_of(session)
    values = record["track"][0]["values"]["2"]
    bar = re.search(r"<svg[^>]*class=\"bar\".*?</svg>", section(page) or "", re.S)
    assert bar, "no bar"
    x = {
        kind: float(at)
        for kind, at in re.findall(r'<(?:circle|line) class="(\w+)" c?x1?="([\d.]+)"', bar[0])
    }
    negative, positive = (float(v) for v in re.findall(r'class="mean" x1="([\d.]+)"', bar[0]))
    fraction = (values[0] + 2.0) / 7.0
    assert (x["before"] - negative) / (positive - negative) == pytest.approx(fraction, abs=0.01)
    reply = (fmean(values) + 2.0) / 7.0
    assert (x["reply"] - negative) / (positive - negative) == pytest.approx(reply, abs=0.01)
    assert [text(t) for t in re.findall(r"<text[^>]*>.*?</text>", bar[0])] == [
        "negative",
        "positive",
    ]


def test_a_reading_whose_vector_didn_t_pass_isn_t_placed(session):
    write_tried(session, CONFIRM_FAILED, {"block": 2, "picked": True, "passed": False})
    page, record = details_of(session)
    values = record["track"][0]["values"]["2"]
    assert summary(page) == (
        f"calm: {values[0]:.2f} before the reply (block 2); reply mean {fmean(values):.2f}; "
        "didn't pass on new messages"
    )
    assert lines(page) == [
        f"Before the reply: {minus(values[0])}, at the prompt's last token.",
        *SIDE_LINES,
        mean_line(record),
        "Didn't pass on new messages, so this reading isn't placed between the sides. Under "
        "the first system pair whose sides differ, 8 new messages read 3.00 "
        "higher on average under the positive one at block 2. To pass, that must be more than "
        "the pairs' own spread there, 4.00, and more than the largest difference along any of "
        "20 random directions, 0.50.",
        LINK,
    ]
    assert "<svg" not in (section(page) or "")


def test_a_reading_whose_vector_wasn_t_tried_gives_the_reason(session):
    page, record = details_of(session)
    values = record["track"][0]["values"]["2"]
    assert lines(page) == [
        f"Before the reply: {minus(values[0])}, at the prompt's last token.",
        mean_line(record),
        "Not tried on new messages: no record of a try for this vector on this model.",
        LINK,
    ]
    assert "<svg" not in (section(page) or "")


def test_each_further_table_and_block_has_one_line(session):
    write_tried(session, PASSED, PASSED_AT_2)
    plain = other_vector(session.root)
    second = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1, 3]'
    page, record = details_of(session, (CALM_AT_2, second))
    later = lines(page)[-3:-1]
    assert [line.split(" before")[0] for line in later] == [
        f"plain: {record['track'][1]['values'][b][0]:.2f}" for b in ("1", "3")
    ]
    assert all(line.endswith(NO_TRY) for line in later)
    assert "<svg" in (section(page) or ""), "the bar is the passed table's"


def test_the_main_reading_is_the_first_table_whose_vector_passed(session):
    write_tried(session, PASSED, PASSED_AT_2)
    plain = other_vector(session.root)
    first = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1]'
    page, _ = details_of(session, (first, CALM_AT_2))
    assert summary(page).startswith("calm: ")
    assert lines(page)[-2].startswith("plain: ") and lines(page)[-2].endswith(NO_TRY)


STEERED = (
    "This call is steered at block 1, so part of this reading is the steering's own push. "
    "The vector was tried with steering off."
)


def test_a_reading_steered_at_or_below_its_block_says_so(session):
    write_tried(session, PASSED, PASSED_AT_2)
    steering = f'file = "{CALM}"\nsha256 = "{digest(session.root)}"\nlayers = [1]'
    page, _ = details_of(session, steering=steering)
    assert lines(page)[-2] == STEERED


def test_a_stopped_reply_s_section_says_so(session):
    page, _ = details_of(session, cancel_after=3)
    assert summary(page) == "No reading: the reply was stopped."
    assert lines(page) == [LINK]  # the heading says it once


def test_a_changed_call_s_section_says_so_once():
    section = web.track_section(call([0.5], track="changed"))
    assert section is not None
    assert section["summary"] == "No reading: this call's tracking isn't one Clarity writes."
    assert section["lines"] == []


def test_a_reading_that_isn_t_finite_says_so_and_the_page_stays_json(session):
    """A model can read NaN or infinity. The page says so, and its JSON has no such value."""
    write_tried(session, PASSED, PASSED_AT_2)
    session.backend.track_at = {1: "Infinity"}
    page, record = details_of(session)
    n = len(record["track"][0]["values"]["2"])
    assert f"The reply's mean: not a finite number (Infinity), over its {n} tokens." in lines(page)
    assert DOT not in lines(page)  # a mean that isn't finite has no dot on the bar
    drawn = web.track_section(record)
    assert drawn is not None and drawn["bar"] is not None and drawn["bar"]["reply"] is None
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        state = command(client, "state")
    assert state.status_code == 200, state.text
    strict(state.text)


def test_a_failed_call_s_section_says_so(session):
    name = tracked(session.root, [CALM_AT_2])
    session.backend.fail_with = "made-up failure"
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", name).json()
        assert command(client, "say", "A made-up message.").json()["type"] == "BackendError"
        failed = command(client, "prompt").json()["result"]["call"]["call_id"]
        page = client.get(f"/view/details?call={failed}", headers={**AUTH, **SAME})
    assert page.status_code == 200, page.text
    assert summary(page.text) == "No reading: the call failed."
    assert lines(page.text) == [LINK]


def test_a_failed_track_check_comes_first_in_the_section(session):
    write_tried(session, PASSED, PASSED_AT_2)
    session.backend.track_ok = False
    page, record = details_of(session)
    assert "check_failed:track" in record["flags"]
    assert lines(page)[0] == CHECK_HELP["track"][1]
    # the rest of the section is as on a call whose check passed
    assert lines(page)[1] == KEY


def test_an_untracked_reply_has_no_section(session):
    from tests.test_steering import steered

    steered(session.root, scale="0")
    session.backend.replies = [" A made-up reply."]
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", "steered").json()
        call_id = command(client, "say", "A made-up message.").json()["result"]["call"]["call_id"]
        page = client.get(f"/view/details?call={call_id}", headers={**AUTH, **SAME}).text
    assert 'data-key="prompt"' in page
    assert section(page) is None


def test_the_link_names_the_guide_s_section_on_what_a_reading_shows():
    from pathlib import Path

    guides = (Path(__file__).parents[1] / "docs" / "guides.md").read_text(encoding="utf-8")
    template = (Path(web.__file__).parent / "web_templates" / "details.html").read_text()
    track = template.split('data-key="track"', 1)[1]
    assert re.findall(r'data-docs="([^"]+)"', track)[0] == "guides.md#what-a-reading-shows"
    assert "\n### What a reading shows\n" in guides
    assert "reference.md#a-replys-reading" not in template


@pytest.mark.parametrize("before", [-30.0, 40.0])
def test_a_reading_past_the_sides_stays_on_the_bar(before):
    drawn = web.track_section(call([before, 1.0]))
    assert drawn is not None and drawn["bar"] is not None
    bar = drawn["bar"]
    assert all(0 <= x <= bar["width"] for x in (bar["before"], bar["reply"]))
    assert bar["negative"]["mean"] < bar["positive"]["mean"]


# --- Settings' Track group and the new chat's line


def opened(session, profile: str) -> tuple[str, str]:
    """A chat on `profile` before any message: (its Settings panel, its thread)."""
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", profile).json()
        views = [client.get(f"/view/{v}", headers={**AUTH, **SAME}) for v in ("settings", "thread")]
    assert all(view.status_code == 200 for view in views), [view.text for view in views]
    return views[0].text, views[1].text


def track_group(panel: str) -> list[tuple[str, str]] | None:
    """Settings' Track group: each vector's name and what follows it."""
    found = re.search(r'<h3 class="sh">Track</h3>\n<dl class="kv">(.*?)</dl>', panel, re.S)
    return found and [
        (text(name), text(rest))
        for name, rest in re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", found[1])
    ]


def intro(thread: str) -> str:
    found = re.search(r'<div class="center intro">.*?<p class="d2">(.*?)</p>', thread, re.S)
    assert found, "no new chat's line"
    return text(found[1])


def test_settings_names_each_tracked_vector_its_blocks_and_its_label(session):
    write_tried(session, PASSED, PASSED_AT_2)
    plain = other_vector(session.root)
    second = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1, 3]'
    panel, _ = opened(session, tracked(session.root, [CALM_AT_2, second]))
    assert track_group(panel) == [
        ("calm", f"block 2, passed on new messages · sha256 {digest(session.root)[:12]}…"),
        ("plain", f"blocks 1, 3, {NO_TRY} · sha256 {digest(session.root, plain)[:12]}…"),
    ]


def test_settings_shows_a_vector_that_didn_t_pass_before_any_reply(session):
    write_tried(session, CONFIRM_FAILED, {**PASSED_AT_2, "passed": False})
    panel, _ = opened(session, tracked(session.root, [CALM_AT_2]))
    group = track_group(panel)
    assert group, "no Track group"
    assert group[0][1].startswith("block 2, didn't pass on new messages · ")


def test_the_new_chat_s_line_says_what_it_tracks(session):
    plain = other_vector(session.root)
    second = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1]'
    _, thread = opened(session, tracked(session.root, [CALM_AT_2, second]))
    assert intro(thread).endswith(" · runs on transformers · tracking calm, plain")


def test_a_steered_new_chat_says_its_steering_then_what_it_tracks(session):
    steering = f'file = "{CALM}"\nsha256 = "{digest(session.root)}"\nlayers = [1]'
    _, thread = opened(session, tracked(session.root, [CALM_AT_2], steering=steering))
    assert intro(thread).endswith(" · runs on transformers · steered ×4.0 · tracking calm")


def test_an_untracked_chat_has_no_track_group_and_no_tracking_words(session):
    from tests.test_steering import steered

    steered(session.root, scale="0")
    panel, thread = opened(session, "steered")
    assert '<h3 class="sh">Steering</h3>' in panel
    assert track_group(panel) is None
    assert "tracking" not in intro(thread)


def test_the_key_names_a_hollow_dot_only_when_one_is_drawn():
    """A reply that is all reasoning has no mean, so no hollow dot."""
    spans = [
        {"kind": "marker", "tokens": [0, 1], "text": "<think>"},
        {"kind": "reasoning", "tokens": [1, 3], "text": "Made up."},
    ]
    drawn = web.track_section(call([1.0, 9.0, 9.0], output_spans=spans))
    assert drawn is not None and drawn["bar"] is not None and drawn["bar"]["reply"] is None
    assert drawn["key"] == "Solid: before the reply."


def test_a_failed_track_check_logged_without_its_flag_still_comes_first():
    """Details' list of checks counts a check failed by its flag or its entry; so does the
    section."""
    drawn = web.track_section(call([1.0, 1.0], checks={"track": {"ok": False}}))
    assert drawn is not None and drawn["check"] == CHECK_HELP["track"][1]


# --- The bar's marks: this chat's earlier replies


def chat_of(session, replies: int, tables=(CALM_AT_2,)) -> list[tuple[str, dict[str, Any]]]:
    """A tracked chat's replies on one branch, each one's Details read after the last."""
    name = tracked(session.root, list(tables))
    session.backend.replies = [" A made-up reply of some length."] * replies
    app = web.make_app(session, SECRET.encode(), port=PORT)
    with TestClient(app, base_url=ORIGIN) as client:
        assert "result" in command(client, "profile", name).json()
        ids = [
            command(client, "say", f"Made-up message {n}.").json()["result"]["call"]["call_id"]
            for n in range(replies)
        ]
        pages = [client.get(f"/view/details?call={i}", headers={**AUTH, **SAME}) for i in ids]
    assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
    assert session.conversation is not None
    return [(page.text, session.conversation.calls[i]) for page, i in zip(pages, ids, strict=True)]


def fraction_of(record: dict[str, Any]) -> float:
    return (record["track"][0]["values"]["2"][0] + 2.0) / 7.0  # PASSED's sides at block 2


def marks(page: str) -> list[float]:
    return [float(x) for x in re.findall(r'<line class="mark" x1="([\d.]+)"', section(page) or "")]


def test_the_bar_marks_each_earlier_reply_and_lists_its_numbers(session):
    write_tried(session, PASSED, PASSED_AT_2)
    (first, one), (_, two), (third, _) = chat_of(session, 3)
    assert marks(first) == [] and not any("Faint" in line for line in lines(first))
    so_far = [line for line in lines(third) if line.startswith("Faint: ")]
    assert so_far == [
        "Faint: the replies before this one, oldest first: "
        f"{minus(fraction_of(one))} · {minus(fraction_of(two))} of the way."
    ]
    bar = re.search(r"<svg[^>]*>.*?</svg>", section(third) or "", re.S)
    assert bar, "no bar"
    negative, positive = (float(v) for v in re.findall(r'class="mean" x1="([\d.]+)"', bar[0]))
    placed = [(x - negative) / (positive - negative) for x in marks(third)]
    assert placed == pytest.approx([fraction_of(one), fraction_of(two)], abs=0.01)


def test_a_reading_that_isn_t_placed_has_no_marks(session):
    write_tried(session, CONFIRM_FAILED, {**PASSED_AT_2, "passed": False})
    _, (second, _) = chat_of(session, 2)
    assert marks(second) == []
    assert not any("Faint" in line for line in lines(second))


def test_an_earlier_reply_whose_vector_wasn_t_tried_yet_has_no_mark():
    """A reply sent before the try has no fraction, so nothing to place."""
    first = call([1.0, 1.0], held={"unavailable": "no record of a try for this vector"})
    now = {**call([1.0, 1.0]), "call_id": "c2"}
    turns = [
        {"role": "assistant", "call_id": "c1", "track": web.tracking.summary(first)},
        {"role": "assistant", "call_id": "c2", "track": web.tracking.summary(now)},
    ]
    drawn = web.track_section(now, turns)
    assert drawn is not None and drawn["bar"] is not None
    assert drawn["bar"]["marks"] == [] and drawn["so_far"] is None


@pytest.mark.parametrize("earlier", [-30.0, 40.0])
def test_an_earlier_reading_past_the_sides_stays_on_the_bar(earlier):
    first, now = call([earlier, 1.0]), {**call([1.0, 1.0]), "call_id": "c2"}
    turns = [
        {"role": "assistant", "call_id": "c1", "track": web.tracking.summary(first)},
        {"role": "assistant", "call_id": "c2", "track": web.tracking.summary(now)},
    ]
    drawn = web.track_section(now, turns)
    assert drawn is not None and drawn["bar"] is not None
    bar = drawn["bar"]
    assert bar.get("marks"), "no marks"
    assert all(0 <= x <= bar["width"] for x in bar["marks"])


def two_tables(first: float, second: float, call_id: str) -> dict[str, Any]:
    """A call tracking calm and plain, both passed at block 2 with other sides: plain's
    negative side is calm's, its positive 10 higher."""
    plain_sides = {
        "positive": {"mean": 14.0, "lowest": 13.0, "highest": 15.0},
        "negative": {"mean": -1.0, "lowest": -2.0, "highest": 0.0},
    }
    plain_label = {
        **PASSED_LABEL,
        "record": "local/vectors/plain.held-out.json",
        "blocks": {"2": {"spread": 2.0, "difference": 5.0, "largest_random": 0.5, **plain_sides}},
    }
    c = call([first, 1.0])
    c["request"]["track"].append(
        {
            "file": "local/vectors/plain.gguf",
            "sha256": "1" * 64,
            "layers": [2],
            "held_out": plain_label,
        }
    )
    c["track"].append({"values": {"2": [second, 1.0]}})
    return {**c, "call_id": call_id}


def test_the_marks_and_their_line_are_the_main_table_s_alone():
    """Each earlier reply is marked on the main reading's table and block: a second passed
    table at the same block adds no mark and no number."""
    turns = [
        {"role": "assistant", "call_id": c["call_id"], "track": web.tracking.summary(c)}
        for c in (two_tables(0.0, 6.5, "c1"), two_tables(1.5, 9.0, "c2"))
    ]
    now = {**two_tables(1.0, 4.0, "c3")}
    turns.append({"role": "assistant", "call_id": "c3", "track": web.tracking.summary(now)})
    drawn = web.track_section(now, turns)
    assert drawn is not None and drawn["bar"] is not None
    assert len(drawn["bar"]["marks"]) == 2, "a mark per earlier reply, calm's only"
    assert drawn["so_far"] == (
        "Faint: the replies before this one, oldest first: 0.20 · 0.50 of the way."
    )
