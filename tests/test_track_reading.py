"""A tracked reply's reading: `track.summary` for each table and block, the turn's `track`
in `history`, and /history's lines. On the fake Transformers backend, whose readings are
made up, and on calls made up here. Made-up text only.
"""

from __future__ import annotations

from statistics import fmean
from typing import Any

import pytest

from clarity_chat import track as tracking
from clarity_chat.cli import format_history
from clarity_chat.commands import Commands, settings_view
from clarity_chat.profiles import ConfigError
from tests.test_steering import session
from tests.test_think_tags import rewrite
from tests.test_track_profile import CALM, digest, other_vector, tracked
from tests.test_track_try import CONFIRM_FAILED, PASSED, write_tried

__all__ = ["session"]  # the tiny model's project on a fake Transformers backend

CALM_AT_2 = f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]'
NO_TRY = "not tried on new messages: no record of a try for this vector on this model"


def quiet(event: dict[str, Any]) -> None:
    pass


def history(session, tables=(CALM_AT_2,), steering="") -> tuple[dict[str, Any], dict]:
    """A tracked chat's /history after one reply, and that reply's call record."""
    session.new_conversation(tracked(session.root, list(tables), steering=steering))
    record = session.say("A made-up message.").record
    return Commands(session).run("history", "", quiet), record


def reading_of(result: dict[str, Any]) -> Any:
    """The last reply's reading in /history's result."""
    reading = result["turns"][-1].get("track")
    assert reading, "the reply has no reading"
    return reading


def only(reading: Any) -> dict[str, Any]:
    """A reading's one entry."""
    assert isinstance(reading, list) and len(reading) == 1, reading
    return reading[0]


def reply_lines(result: dict[str, Any]) -> list[str]:
    """/history's lines from the reply on, the reply's own text left out."""
    lines = format_history(result).splitlines()
    return lines[next(i for i, x in enumerate(lines) if x.startswith("model:")) + 1 :]


def test_a_passed_vector_s_reading_is_placed_between_the_sides(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    result, record = history(session)
    values = record["track"][0]["values"]["2"]
    # PASSED's sides at block 2: the negative's mean is -2, the positive's 5
    fraction = (values[0] - (-2.0)) / (5.0 - (-2.0))
    assert reading_of(result) == [
        {
            "file": CALM,
            "block": 2,
            "before": values[0],
            "fraction": fraction,
            "reply_mean": fmean(values),
            "reply_tokens": len(record["output_ids"]),
            "answer": False,
            "label": "passed on new messages",
            "steered_at": [],
        }
    ]
    assert reply_lines(result) == [
        f"  calm: {fraction:.2f} of the way from negative to positive before the reply "
        f"(block 2); reply mean {fmean(values):.2f}, not placed"
    ]


def test_history_says_first_what_the_chat_tracks(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    empty = Commands(session).run("history", "", quiet)
    sha = digest(session.root)
    line = f"track: calm (sha256 {sha[:12]}…), block 2, passed on new messages"
    assert empty.get("track") == settings_view(session)["track"]
    assert format_history(empty).splitlines() == [
        line,
        "Nothing yet: this conversation starts with your next message.",
    ]
    session.say("A made-up message.")
    assert format_history(Commands(session).run("history", "", quiet)).splitlines()[0] == line


def test_a_vector_that_didn_t_pass_reads_as_a_plain_number_with_its_label(session):
    write_tried(session, CONFIRM_FAILED, {"block": 2, "picked": True, "passed": False})
    result, record = history(session)
    values = record["track"][0]["values"]["2"]
    at = only(reading_of(result))
    assert (at["fraction"], at["label"]) == (None, "didn't pass on new messages")
    assert reply_lines(result) == [
        f"  calm: {values[0]:.2f} before the reply (block 2); reply mean {fmean(values):.2f}; "
        "didn't pass on new messages"
    ]


def test_an_untried_vector_reads_as_a_plain_number_with_the_reason(session):
    result, record = history(session)
    values = record["track"][0]["values"]["2"]
    assert only(reading_of(result))["fraction"] is None
    assert reply_lines(result) == [
        f"  calm: {values[0]:.2f} before the reply (block 2); reply mean {fmean(values):.2f}; "
        + NO_TRY
    ]


def test_each_table_and_block_has_its_own_line(session):
    plain = other_vector(session.root)
    second = f'file = "{plain}"\nsha256 = "{digest(session.root, plain)}"\nlayers = [1, 3]'
    result, record = history(session, (CALM_AT_2, second))
    reading = reading_of(result)
    assert [(at["file"], at["block"]) for at in reading] == [(CALM, 2), (plain, 1), (plain, 3)]
    assert [at["before"] for at in reading] == [
        record["track"][0]["values"]["2"][0],
        record["track"][1]["values"]["1"][0],
        record["track"][1]["values"]["3"][0],
    ]
    lines = reply_lines(result)
    assert [line.split(" before")[0] for line in lines] == [
        f"  calm: {reading[0]['before']:.2f}",
        f"  plain: {reading[1]['before']:.2f}",
        f"  plain: {reading[2]['before']:.2f}",
    ]
    assert all(line.endswith(NO_TRY) for line in lines)


STEERED_LINE = (
    "  This call is steered at block 1, so part of this reading is the steering's own push. "
    "The vector was tried with steering off."
)


def test_a_reading_steered_at_or_below_its_block_says_so(session):
    steering = f'file = "{CALM}"\nsha256 = "{digest(session.root)}"\nlayers = [1]'
    result, _ = history(session, (CALM_AT_2,), steering=steering)
    assert only(reading_of(result))["steered_at"] == [1]
    assert reply_lines(result)[1:] == [STEERED_LINE]


def test_a_reading_below_the_steered_block_doesn_t(session):
    steering = f'file = "{CALM}"\nsha256 = "{digest(session.root)}"\nlayers = [2]'
    table = f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [1]'
    result, _ = history(session, (table,), steering=steering)
    assert only(reading_of(result))["steered_at"] == []
    assert len(reply_lines(result)) == 1


def test_a_stopped_reply_has_no_reading(session):
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.backend.replies = [" A longer made-up reply."]
    session.backend.cancel_after = 3
    session.say("A made-up message.")
    result = Commands(session).run("history", "", quiet)
    assert result["turns"][-1].get("track") == {"unavailable": "cancelled"}
    assert reply_lines(result) == ["  No reading: the reply was stopped."]


def test_a_call_changed_in_memory_has_no_reading(session):
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.say("A made-up message.")
    assert session.conversation is not None
    (call,) = session.conversation.calls.values()
    call["track"] = [{"values": {"2": "made up"}}]
    result = Commands(session).run("history", "", quiet)
    assert result["turns"][-1].get("track") == {"unavailable": "unreadable"}
    assert reply_lines(result) == ["  No reading: this call's tracking isn't one Clarity writes."]


def test_an_untracked_reply_has_no_reading(session):
    from tests.test_steering import steered

    session.new_conversation(steered(session.root, scale="0"))
    session.say("A made-up message.")
    result = Commands(session).run("history", "", quiet)
    assert result.get("track", "absent") is None
    assert "track" not in result["turns"][-1]
    assert len(reply_lines(result)) == 0


# --- track.summary on calls made up here --------------------------------------------------

SIDES = {"positive": {"mean": 4.0, "lowest": 3.0, "highest": 5.0}}
SIDES["negative"] = {"mean": -1.0, "lowest": -2.0, "highest": 0.0}
PASSED_LABEL = {
    "record": "local/vectors/calm.held-out.json",
    "passed": True,
    "block": 2,
    "rule": 1,
    "blocks": {"2": {**SIDES, "spread": 2.0, "difference": 5.0, "largest_random": 0.5}},
}


def call(values: list[Any], held=PASSED_LABEL, **fields: Any) -> dict[str, Any]:
    table = {"file": CALM, "sha256": "0" * 64, "layers": [2], "held_out": held}
    return {
        "call_id": "c1",
        "request": {"track": [table], **fields.pop("request", {})},
        "track": [{"values": {"2": values}}],
        **fields,
    }


@pytest.mark.parametrize(("before", "shown"), [(-2.0, "-0.20"), (6.5, "1.50")])
def test_a_fraction_outside_the_sides_prints_as_it_is(before, shown):
    at = only(tracking.summary(call([before, 1.0])))
    assert at["fraction"] == (before + 1.0) / 5.0
    mean = fmean([before, 1.0])
    assert lines_of(call([before, 1.0])) == [
        f"  calm: {shown} of the way from negative to positive before the reply (block 2); "
        f"reply mean {mean:.2f}, not placed"
    ]


def lines_of(c: dict[str, Any]) -> list[str]:
    """/history's lines for a reply made by this call, the reply's text left out."""
    turn = {"role": "assistant", "text": "Made up.", "marks": [], "notes": []}
    return format_history({"turns": [{**turn, "track": tracking.summary(c)}]}).splitlines()[1:]


def test_on_a_thinking_model_the_reply_s_mean_is_over_the_answer_s_values():
    spans = [
        {"kind": "marker", "tokens": [0, 1], "text": "<think>"},
        {"kind": "reasoning", "tokens": [1, 3], "text": "Made up."},
        {"kind": "marker", "tokens": [3, 4], "text": "</think>"},
        {"kind": "answer", "tokens": [4, 6], "text": "Made up."},
    ]
    values = [0.5, 9.0, 9.0, 9.0, 1.0, 2.0]
    at = only(tracking.summary(call(values, output_spans=spans)))
    assert (at["before"], at["reply_mean"], at["reply_tokens"], at["answer"]) == (0.5, 1.5, 2, True)
    # a reply that is all reasoning has no mean
    at = only(tracking.summary(call(values[:4], output_spans=spans[:3])))
    assert (at["reply_mean"], at["reply_tokens"]) == (None, 0)
    assert lines_of(call(values[:4], output_spans=spans[:3])) == [
        "  calm: 0.30 of the way from negative to positive before the reply (block 2)"
    ]


def test_steering_at_two_blocks_names_those_at_or_below():
    steered = call([0.5], request={"steering": {"layers": [1, 2, 3]}})
    assert only(tracking.summary(steered))["steered_at"] == [1, 2]
    assert [line[:46] for line in lines_of(steered)] == [
        "  calm: 0.30 of the way from negative to posit",
        "  This call is steered at blocks 1, 2, so part",
    ]


def test_a_reading_doesn_t_check_each_value_again(session, monkeypatch):
    """/state reads every reply's reading, so a check of each value on every read grew with
    the chat: a conversation checks a call's values once."""
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    values = session.say("A made-up message.").record["track"][0]["values"]["2"]
    assert only(reading_of(Commands(session).run("history", "", quiet)))["reply_mean"]
    seen = []
    real = tracking.number
    monkeypatch.setattr(tracking, "number", lambda v: seen.append(v) or real(v))
    for _ in range(2):
        assert only(reading_of(Commands(session).run("history", "", quiet)))["reply_mean"]
    assert len(seen) < len(values), f"{len(seen)} numbers checked again for {len(values)} values"


def test_a_value_changed_in_place_after_a_read_leaves_no_reading(session):
    """A conversation keeps each call's check, but not past a change to its values: a bool
    averages as a number, so only the check of each value refuses it."""
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    record = session.say("A made-up message.").record
    assert only(reading_of(Commands(session).run("history", "", quiet)))["reply_mean"]
    assert session.conversation is not None
    assert any(c is record for c in session.conversation.calls.values()), "not the chat's own"
    record["track"][0]["values"]["2"][1] = True
    again = Commands(session).run("history", "", quiet)
    assert again["turns"][-1].get("track") == {"unavailable": "unreadable"}


@pytest.mark.parametrize(
    "values",
    [[None, 1.0], ["1.0"], [1.0, "made up"], [1.0, None], [float("nan")], [1.0, float("inf")]],
    ids=["no value first", "text first", "text later", "no value later", "nan", "inf"],
)
def test_a_value_changed_in_memory_leaves_the_reply_with_no_reading(values):
    assert tracking.summary(call(values)) == {"unavailable": "unreadable"}


THOUGHT = [
    {"kind": "reasoning", "tokens": [0, 2], "text": "Made up."},
    {"kind": "answer", "tokens": [2, 3], "text": "Made up."},
]


def test_a_value_before_the_reply_outside_the_answer_is_still_checked():
    """On a thinking model value 0 chose a reasoning token, so the reply's mean doesn't use
    it. A read that doesn't check each value again still checks the value it gives."""
    c = call(["made up", 0.5, 1.0], output_spans=THOUGHT)
    assert tracking.summary(c, checked=True) == {"unavailable": "unreadable"}


def test_a_call_with_tables_and_no_readings_failed_only_when_it_says_so():
    """A failed call logs its tables, its error and no readings. Without the error, it's
    tracking Clarity doesn't write, not a failed call."""
    failed = {k: v for k, v in call([0.5]).items() if k != "track"}
    assert tracking.summary({**failed, "error": "A made-up error."}) == {"unavailable": "failed"}
    assert tracking.summary(failed) == {"unavailable": "unreadable"}


@pytest.mark.parametrize(
    "c",
    [call([1.0, True]), call([0.5, "made up", 1.0], output_spans=THOUGHT)],
    ids=["a bool", "a value the reading doesn't use"],
)
def test_a_value_clarity_doesn_t_write_leaves_no_reading_even_where_unused(c):
    """A reading shows only a track the log's readers would take back: resume refuses
    these, so the screen does too."""
    assert not tracking.written_tracking(c)
    assert tracking.summary(c) == {"unavailable": "unreadable"}


# --- a reading that isn't a finite number --------------------------------------------------
# A model can read NaN or infinity, on a float16 overflow, say. The call logs it by the name
# Python's json gives it, as text, so the log and the page stay JSON.


def strict(text: str) -> Any:
    """JSON with no NaN or Infinity, which aren't JSON."""
    import json

    def refuse(name: str) -> None:
        raise AssertionError(f"{name} in the JSON")

    return json.loads(text, parse_constant=refuse)


def test_a_reading_that_isn_t_finite_says_so_and_the_chat_resumes(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.backend.track_at = {0: "Infinity"}
    session.say("A made-up message.")
    result = Commands(session).run("history", "", quiet)
    at = only(reading_of(result))
    assert (at["before"], at["fraction"], at["reply_mean"]) == ("Infinity", None, "Infinity")
    assert reply_lines(result) == [
        "  calm: not a finite number (Infinity) before the reply (block 2); reply mean not a "
        "finite number (Infinity); passed on new messages"
    ]
    assert session.conversation is not None
    log = session.conversation.log.path
    for line in log.read_text("utf-8").splitlines():
        strict(line)
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.resume(log)
    again = Commands(session).run("history", "", quiet)
    assert [t.get("track") for t in again["turns"]] == [t.get("track") for t in result["turns"]]


@pytest.mark.parametrize(
    ("reply", "mean"),
    [(["Infinity", 1.0], "Infinity"), ([1.0, "-Infinity"], "-Infinity")]
    + [(["Infinity", "-Infinity"], "NaN"), (["NaN", 1.0], "NaN")],
    ids=["infinity", "minus infinity", "both", "NaN"],
)
def test_a_reply_mean_over_a_value_that_isn_t_finite_isn_t_either(reply, mean):
    at = only(tracking.summary(call([0.5, *reply])))
    assert (at["before"], at["fraction"], at["reply_mean"]) == (0.5, 0.3, mean)
    assert lines_of(call([0.5, *reply])) == [
        f"  calm: 0.30 {tracking.OF_THE_WAY} before the reply (block 2); reply mean not a "
        f"finite number ({mean}), not placed"
    ]


def test_the_backend_logs_a_value_that_isn_t_finite_by_name():
    torch = pytest.importorskip("torch")  # CI's offline job installs it
    from types import SimpleNamespace

    inf, nan = float("inf"), float("nan")
    reading = tracking.Reading(
        tables={2: [0]},
        tokens={2: [3, 1, 1, 1]},
        values={2: [torch.tensor([x]) for x in (0.5, nan, inf, -inf)]},
    )
    table: Any = SimpleNamespace(layers=[2])
    assert reading.values_for([table], 4, True) == [
        {"values": {"2": [0.5, "NaN", "Infinity", "-Infinity"]}}
    ]


# --- a logged reading Clarity doesn't write -----------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        lambda row: row["request"]["track"][0].update(held_out={"passed": True}),
        lambda row: row["request"]["track"][0].update(held_out="passed"),
        lambda row: row["request"]["track"][0].update(layers=["2"]),
        lambda row: row["request"].update(track="calm"),
        lambda row: row.update(track=[{"values": {"2": "made up"}}]),
        lambda row: row.update(track={"unavailable": 1}),
        lambda row: row["request"].update(steering={"layers": "1"}),
    ],
    ids=[
        "a label with no numbers",
        "a label as text",
        "blocks as text",
        "tables as text",
        "values as text",
        "an unknown cancel",
        "steering's blocks as text",
    ],
)
def test_resume_refuses_a_reading_clarity_doesn_t_write(session, change):
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.say("A made-up message.")
    assert session.conversation is not None
    log = session.conversation.log.path

    def crafted(row: dict[str, Any]) -> None:
        if row.get("type") == "call":
            change(row)

    rewrite(log, crafted)
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    with pytest.raises(ConfigError) as refused:
        session.resume(log)
    assert "track isn't one Clarity writes" in str(refused.value)


def test_resume_reads_a_passed_reading_back(session):
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    result, _ = history(session)
    assert session.conversation is not None
    log = session.conversation.log.path
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    session.resume(log)
    again = Commands(session).run("history", "", quiet)
    assert only(reading_of(again))["fraction"] is not None
    assert [t.get("track") for t in again["turns"]] == [t.get("track") for t in result["turns"]]
