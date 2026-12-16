"""A tracked chat's record: each call logs its [[track]] tables and what it read, a replay
reads them again and compares, a cancel records no reading, and the export carries them.
On the fake Transformers backend, whose readings are made up. Made-up text only.
"""

from __future__ import annotations

import json
import threading

import pytest

from clarity_chat.cli import format_replay
from clarity_chat.export import export_log
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import CancelledBeforeReply, Session
from clarity_chat.track import written_label as written_label_shape
from tests.fakes import FakeBackend
from tests.test_steering import change_vector, directions, doctor, steered, write
from tests.test_track_profile import CALM, digest, other_vector, session, tracked
from tests.test_track_try import PASSED, write_tried

__all__ = ["session"]  # the tiny model's project on a fake Transformers backend

NO_RECORD = {"unavailable": "no record of a try for this vector on this model"}

# Numbers JSON can hold that Clarity never logs: an int past a float's range, one past the
# ints a float holds exactly, NaN and infinity
NOT_WRITTEN = [10**400, 2**53 + 1, float("nan"), float("inf")]
NOT_WRITTEN_IDS = ["10**400", "2**53 + 1", "NaN", "Infinity"]


def tables(root, *blocks):
    """calm.gguf at `blocks`, and plain.gguf at block 3 when given two lists."""
    out = [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = {list(blocks[0])}']
    if len(blocks) > 1:
        plain = other_vector(root)
        out.append(f'file = "{plain}"\nsha256 = "{digest(root, plain)}"\nlayers = {blocks[1]}')
    return out


def tracked_call(session, *blocks):
    """A tracked chat's first reply: its log and call record."""
    session.new_conversation(tracked(session.root, tables(session.root, *(blocks or ([2],)))))
    record = session.say("A made-up message.").record
    assert session.conversation is not None
    return session.conversation.log.path, record


def tables_of(row):
    """A call record's logged [[track]] tables: a test that changes them needs them there."""
    assert "track" in row["request"], "the call logged no [[track]] tables"
    return row["request"]["track"]


def readings_of(row):
    """A call record's readings, which a test that changes them needs there."""
    assert isinstance(row.get("track"), list), "the call logged no readings"
    return row["track"]


def fresh(session):
    """A session with no chat open, as `clarity replay` runs, whose fake replies the same."""
    backend = FakeBackend([" Hi."], tokenizer=session.backend.tokenizer)
    backend.name = "transformers"
    loader = session.tokenizer_loader
    return Session(session.root, backend=backend, tokenizer_loader=loader)


def test_a_tracked_call_logs_its_tables_and_its_readings(session):
    root = session.root
    _, record = tracked_call(session, [2], [1, 3])
    sent = session.backend.calls[-1]["track"]
    assert [(t.file, t.layers) for t in sent or []] == [
        (CALM, [2]),
        ("local/vectors/plain.gguf", [1, 3]),
    ]
    assert record["request"].get("track") == [
        {"file": CALM, "sha256": digest(root), "layers": [2], "held_out": NO_RECORD},
        {
            "file": "local/vectors/plain.gguf",
            "sha256": digest(root, "local/vectors/plain.gguf"),
            "layers": [1, 3],
            "held_out": NO_RECORD,
        },
    ]
    n = len(record["output_ids"])
    assert [sorted(t["values"]) for t in readings_of(record)] == [["2"], ["1", "3"]]
    assert all(len(v) == n for t in record["track"] for v in t["values"].values())
    assert (
        record["checks"].get("track", {}).get("ok") and "check_failed:track" not in record["flags"]
    )
    logged = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"]
    assert logged[-1].get("track") == record["track"]


def test_an_untracked_call_logs_no_track(session):
    session.new_conversation(steered(session.root, scale="0"))
    record = session.say("A made-up message.").record
    assert session.backend.calls[-1]["track"] is None
    assert "track" not in record and "track" not in record["request"]
    assert "track" not in record["checks"]


def test_a_call_stopped_before_its_reply_records_no_reading(session):
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.cancel_after = 0
    with pytest.raises(CancelledBeforeReply):
        session.say("A made-up message.")
    assert session.conversation is not None
    call = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"][-1]
    assert call.get("track") == {"unavailable": "cancelled"}
    assert "track" not in call["checks"]


def test_a_call_stopped_while_its_prompt_is_built_records_no_reading(session):
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    stop = threading.Event()
    stop.set()
    with pytest.raises(CancelledBeforeReply):
        session.say("A made-up message.", cancel=stop)
    assert session.conversation is not None
    call = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"][-1]
    # Sent nothing, so it tracked nothing: neither field, as for an untracked call.
    assert "track" not in call and "track" not in (call.get("request") or {})


def test_a_reply_stopped_part_way_records_no_reading(session):
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.replies = [" A longer made-up reply."]
    session.backend.cancel_after = 3
    record = session.say("A made-up message.").record
    assert record["stop_type"] == "cancelled" and record["output_ids"]
    assert record.get("track") == {"unavailable": "cancelled"}
    assert tables_of(record)[0]["held_out"] == NO_RECORD


def test_a_replay_reads_again_and_says_its_readings_are_the_same(session):
    path, record = tracked_call(session, [2], [1, 3])
    again = fresh(session)
    replay = again.replay(path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is True
    assert replay.get("track") == record.get("track")
    assert [(t.file, t.layers) for t in again.backend.calls[-1]["track"] or []] == [
        (CALM, [2]),
        ("local/vectors/plain.gguf", [1, 3]),
    ]
    assert "Its readings are the same too." in format_replay(replay, record["settings"])


def test_a_replay_whose_readings_differ_says_by_how_much(session):
    path, record = tracked_call(session)
    values = readings_of(record)[0]["values"]["2"]
    changed = [values[0] + 0.5, *values[1:]]
    doctor(path, record["call_id"], lambda row: row["track"][0]["values"].update({"2": changed}))
    replay = fresh(session).replay(path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is False
    assert replay.get("track_largest_difference") == pytest.approx(0.5)
    assert (
        "The reply is identical, but its readings differ: the largest difference is 0.5."
        in format_replay(replay, record["settings"])
    )


def replayed(session, path, call_id):
    """A replay that must not be refused."""
    try:
        return session.replay(path, call_id)
    except ConfigError as e:
        raise AssertionError(f"refused: {e}") from None


def test_a_replay_whose_reading_isn_t_finite_on_one_side_says_where(session):
    """A difference against a value that isn't a finite number isn't a number either: the
    replay names the first such place."""
    path, record = tracked_call(session)
    now = readings_of(record)[0]["values"]["2"][0]
    doctor(
        path, record["call_id"], lambda row: row["track"][0]["values"]["2"].__setitem__(0, "NaN")
    )
    replay = replayed(fresh(session), path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is False
    assert "track_largest_difference" not in replay
    assert replay.get("track_not_finite") == {"block": 2, "logged": "NaN", "now": now}
    assert (
        f"The reply is identical, but its readings differ at block 2, where one isn't a finite "
        f"number: NaN logged, {now} now." in format_replay(replay, record["settings"])
    )


def test_a_replay_whose_reading_isn_t_finite_on_both_sides_is_the_same(session):
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.track_at = {0: "NaN", 1: "-Infinity"}
    record = session.say("A made-up message.").record
    assert session.conversation is not None
    again = fresh(session)
    again.backend.track_at = {0: "NaN", 1: "-Infinity"}
    replay = replayed(again, session.conversation.log.path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is True


def test_a_replay_past_a_value_that_isn_t_finite_on_both_sides_gives_the_difference(session):
    """The same name on both sides isn't a difference, so the finite values after it are
    still compared."""
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.track_at = {0: "NaN"}
    record = session.say("A made-up message.").record
    assert session.conversation is not None
    path = session.conversation.log.path
    values = readings_of(record)[0]["values"]["2"]
    doctor(
        path,
        record["call_id"],
        lambda row: row["track"][0]["values"]["2"].__setitem__(1, values[1] + 0.1),
    )
    again = fresh(session)
    again.backend.track_at = {0: "NaN"}
    replay = replayed(again, path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is False
    assert "track_not_finite" not in replay
    assert replay.get("track_largest_difference") == pytest.approx(0.1)


def test_a_replay_whose_readings_differ_in_number_says_so(session):
    """Say the call failed its check on MPS and kept a row more than the replay reads."""
    path, record = tracked_call(session)
    values = readings_of(record)[0]["values"]["2"]
    doctor(
        path, record["call_id"], lambda row: row["track"][0]["values"].update({"2": [*values, 0.5]})
    )
    replay = fresh(session).replay(path, record["call_id"])
    assert replay["identical"] and replay.get("track_identical") is False
    assert "track_largest_difference" not in replay
    n = len(values)
    assert replay.get("track_counts") == {"block": 2, "logged": n + 1, "now": n}
    assert (
        f"The reply is identical, but its readings differ in number at block 2: {n + 1} "
        f"logged, {n} now." in format_replay(replay, record["settings"])
    )


@pytest.mark.parametrize("reply", [" Something else.", " Ho."], ids=["longer", "as long"])
def test_a_different_reply_s_readings_are_kept_and_not_compared(session, reply):
    path, record = tracked_call(session)
    again = fresh(session)
    again.backend.replies = [reply]
    replay = again.replay(path, record["call_id"])
    assert not replay["identical"]
    if reply == " Ho.":  # the fake reads the same values for a reply of the same length
        assert replay.get("track") == record.get("track")
    assert "track" in replay and "track_identical" not in replay
    assert "readings" not in format_replay(replay, record["settings"])


GONE = (
    "The readings weren't taken again: {files} there, so the replay read none of the call's "
    "vectors."
)


def test_a_replay_whose_vector_is_gone_runs_untracked_and_says_so(session):
    path, record = tracked_call(session)
    (session.root / CALM).unlink()
    again = fresh(session)
    replay = again.replay(path, record["call_id"])
    assert replay["identical"] and again.backend.calls[-1]["track"] is None
    assert replay.get("track_missing") == [CALM]
    assert "track" not in replay and "track_identical" not in replay
    assert GONE.format(files=f"{CALM} isn't") in format_replay(replay, record["settings"])


EDITED = {
    "path": CALM,
    "logged": "passed on new messages",
    "now": "not tried on new messages: its record doesn't add up",
}


def edited_since(session):
    """A call tracking calm.gguf after its try passed, whose try record was then edited
    so that its verdict no longer follows from its numbers."""
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": True})
    path, record = tracked_call(session)
    assert tables_of(record)[0]["held_out"].get("passed") is True
    write_tried(session, PASSED, {"block": 2, "picked": True, "passed": False})
    return path, record


def test_a_replay_lists_a_try_record_edited_since_the_call(session):
    path, record = edited_since(session)
    replay = fresh(session).replay(path, record["call_id"])
    assert replay["identical"]
    assert replay["differences"].get("held_out") == [EDITED]
    lines = format_replay(replay, record["settings"]).splitlines()
    assert lines[1:3] == [
        "Differs from the logged call:",
        f"  held_out: {CALM}: 'passed on new messages' -> \"not tried on new messages: its "
        "record doesn't add up\"",
    ]


def test_a_try_record_edited_since_can_t_explain_a_different_reply(session):
    path, record = edited_since(session)
    again = fresh(session)
    again.backend.replies = [" Something else."]
    replay = again.replay(path, record["call_id"])
    assert not replay["identical"] and replay["differences"].get("held_out") == [EDITED]
    assert replay["unexplained_difference"]


def test_a_replay_whose_vector_is_gone_says_so_before_what_else_matched(session):
    """The missing vector is a difference, so the line that nothing differs follows it and
    says "else": the two don't read as opposite."""
    path, record = tracked_call(session)
    (session.root / CALM).unlink()
    replay = fresh(session).replay(path, record["call_id"])
    lines = format_replay(replay, record["settings"]).splitlines()
    assert lines[1:] == [  # the whole list: the gone line once, not again among the notes
        GONE.format(files=f"{CALM} isn't"),
        "Nothing else recorded differs: build, flags, /props, environment, machine, model "
        "file, client.",
    ]


def test_a_replay_with_a_vector_gone_names_it_and_reads_none(session):
    path, record = tracked_call(session, [2], [1, 3])
    (session.root / CALM).unlink()
    again = fresh(session)
    replay = again.replay(path, record["call_id"])
    assert again.backend.calls[-1]["track"] is None
    assert replay.get("track_missing") == [CALM]
    assert GONE.format(files=f"{CALM} isn't") in format_replay(replay, record["settings"])


def test_a_replay_with_one_vector_gone_still_refuses_one_that_changed(session):
    path, record = tracked_call(session, [2], [1, 3])
    plain = "local/vectors/plain.gguf"
    sha256 = tables_of(record)[1]["sha256"]
    (session.root / CALM).unlink()
    write(session.root / plain, directions(1, 2, 3, width=8, seed=9))
    with pytest.raises(ConfigError) as refused:
        fresh(session).replay(path, record["call_id"])
    assert str(refused.value).startswith(
        f"Call {record['call_id']} tracked {plain} (sha256 {sha256}), and it can't be used now: "
    )


def test_a_replay_whose_vector_changed_is_refused(session):
    path, record = tracked_call(session)
    sha256 = tables_of(record)[0]["sha256"]
    change_vector(session.root)
    with pytest.raises(ConfigError) as refused:
        fresh(session).replay(path, record["call_id"])
    assert str(refused.value).startswith(
        f"Call {record['call_id']} tracked {CALM} (sha256 {sha256}), and it can't be used now: "
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"file": "/etc/hosts"}, "outside the project folder"),
        ({"file": "local\\vectors\\calm.gguf"}, "with / between folders"),
        ({"extra": 1}, "unknown key extra in [[track]]"),
        ({"layers": [9]}, "Block 9 doesn't exist"),
        ({"layers": "2"}, "layers must be a list"),
    ],
)
def test_a_doctored_logged_table_is_refused_by_the_profile_s_checks(session, change, message):
    path, record = tracked_call(session)
    doctor(path, record["call_id"], lambda row: tables_of(row)[0].update(change))
    with pytest.raises(ConfigError) as refused:
        fresh(session).replay(path, record["call_id"])
    assert str(refused.value).startswith(f"Call {record['call_id']}")
    assert message in str(refused.value)


def test_a_replay_refuses_a_logged_vector_with_a_direction_of_zeros(session):
    from tests.test_track_profile import flat_vector

    path, record = tracked_call(session)
    flat = flat_vector(session.root)
    sha256 = digest(session.root, flat)
    doctor(path, record["call_id"], lambda row: tables_of(row)[0].update(file=flat, sha256=sha256))
    with pytest.raises(ConfigError) as refused:
        fresh(session).replay(path, record["call_id"])
    assert str(refused.value).endswith(
        f"{flat}: direction.2 is all zeros, so there's no direction to read along."
    )


@pytest.mark.parametrize(
    "track",
    [[], "calm", ["calm"], [{"file": CALM, "sha256": None, "layers": [2]}]],
    ids=["empty", "text", "not a table", "no sha256"],
)
def test_a_logged_request_track_clarity_doesnt_write_is_refused(session, track):
    path, record = tracked_call(session)
    tables_of(record)
    doctor(path, record["call_id"], lambda row: row["request"].update(track=track))
    with pytest.raises(ConfigError) as refused:
        fresh(session).replay(path, record["call_id"])
    assert str(refused.value).startswith(
        f"Call {record['call_id']}'s logged request.track isn't one Clarity writes: "
    )


@pytest.mark.parametrize(
    "readings",
    [
        None,
        "made up",
        [],
        [{"values": {"1": [0.5]}}],
        [{"values": {"2": ["a"]}}],
        [{"values": {"2": [True]}}],
        [{"values": {"2": ["nan"]}}],
        [{"values": {"2": ["inf"]}}],
        *([{"values": {"2": [x]}}] for x in NOT_WRITTEN),
    ],
    ids=[
        "none",
        "text",
        "empty",
        "another block",
        "not numbers",
        "true",
        "a name Clarity doesn't write",
        "another",
        *NOT_WRITTEN_IDS,
    ],
)
def test_doctored_logged_readings_are_refused(session, readings):
    path, record = tracked_call(session)
    readings_of(record)
    doctor(path, record["call_id"], lambda row: row.update(track=readings))
    with pytest.raises(Exception) as refused:  # a refusal, not a crash
        fresh(session).replay(path, record["call_id"])
    assert refused.type is ConfigError, refused.exconly()
    assert str(refused.value).startswith(
        f"Call {record['call_id']}'s logged track isn't one Clarity writes: "
    )


@pytest.mark.parametrize("number", NOT_WRITTEN, ids=NOT_WRITTEN_IDS)
def test_a_logged_reading_that_isn_t_a_number_clarity_writes_is_refused_in_words(session, number):
    """Resumed, a reading past a float's range stopped Clarity at /history, /state and
    Details; NaN and infinity reached the page's JSON."""
    path, record = tracked_call(session)
    doctor(path, record["call_id"], lambda row: readings_of(row)[0]["values"]["2"].append(number))
    session.new_conversation(steered(session.root, scale="0"))
    for step in (lambda: session.resume(path), lambda: export_log(session, path)):
        with pytest.raises(Exception) as refused:  # a refusal, not a crash
            step()
        assert refused.type is ConfigError, refused.exconly()
        assert f"(TypeError: call {record['call_id']}'s track isn't one Clarity writes)" in str(
            refused.value
        )


def written_label(**changes):
    """A label Clarity writes for a table at block 2, changed."""
    side = {"mean": 1.0, "lowest": 0.0, "highest": 2.0}
    at = {"positive": side, "negative": side, "spread": 2.0, "difference": 0.0}
    label = {"record": "a.held-out.json", "passed": False, "block": 2, "rule": 1}
    return {**label, "blocks": {"2": {**at, "largest_random": 0.5}}, **changes}


def test_a_logged_label_whose_block_isn_t_a_whole_number_is_refused(session):
    path, record = tracked_call(session)

    def change(row):
        row["request"]["track"][0]["held_out"] = written_label(block="2")

    doctor(path, record["call_id"], change)
    session.new_conversation(steered(session.root, scale="0"))
    for step in (lambda: session.resume(path), lambda: export_log(session, path)):
        with pytest.raises(Exception) as refused:  # a refusal, not a crash
            step()
        assert refused.type is ConfigError, refused.exconly()
        assert f"(TypeError: call {record['call_id']}'s track isn't one Clarity writes)" in str(
            refused.value
        )


def test_a_logged_file_tracked_twice_is_refused(session):
    """Details took the first table's label for the second's reading."""
    path, record = tracked_call(session, [2], [1, 3])

    def change(row):
        row["request"]["track"][1]["file"] = CALM

    doctor(path, record["call_id"], change)
    session.new_conversation(steered(session.root, scale="0"))
    for step in (lambda: session.resume(path), lambda: export_log(session, path)):
        with pytest.raises(Exception) as refused:  # a refusal, not a crash
            step()
        assert refused.type is ConfigError, refused.exconly()
        assert f"(TypeError: call {record['call_id']}'s track isn't one Clarity writes)" in str(
            refused.value
        )


@pytest.mark.parametrize(
    "label",
    [
        "made up",
        written_label(block="2"),
        written_label(note="A made-up note."),
        written_label(passed=1),
        written_label(record=1),
        written_label(rule="1"),
    ],
    ids=["text", "block 2 as text", "an extra key", "passed 1", "record 1", "rule as text"],
)
def test_a_replay_refuses_a_logged_label_clarity_doesn_t_write(session, label):
    """The replay's record had copied it."""
    path, record = tracked_call(session)
    assert written_label_shape(written_label(), [2])  # unchanged, it's one Clarity writes

    def change(row):
        row["request"]["track"][0]["held_out"] = label

    doctor(path, record["call_id"], change)
    with pytest.raises(Exception) as refused:  # a refusal, not a crash
        fresh(session).replay(path, record["call_id"])
    assert refused.type is ConfigError, refused.exconly()
    assert str(refused.value).startswith(
        f"Call {record['call_id']}'s logged request.track isn't one Clarity writes: "
    )


def test_a_tracked_chat_resumes_tracking_and_won_t_open_with_its_vector_gone(session):
    path, _ = tracked_call(session)
    session.new_conversation(steered(session.root, scale="0"))
    session.resume(path)
    session.say("One more made-up message.")
    assert [t.file for t in session.backend.calls[-1]["track"] or []] == [CALM]
    change_vector(session.root)
    with pytest.raises(ConfigError, match="sha256"):
        session.resume(path)
    (session.root / CALM).unlink()
    with pytest.raises(ConfigError) as error:
        session.resume(path)
    assert str(error.value) == (
        f"This chat's [[track]] table reads {CALM}, which doesn't exist. Put the file back "
        "to resume the chat."
    )


def test_a_failed_tracked_call_logs_its_tables_labelled(session):
    from clarity_chat.backends import BackendError

    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.fail_with = "made-up failure"
    with pytest.raises(BackendError):
        session.say("A made-up message.")
    assert session.conversation is not None
    call = [r for r in read_records(session.conversation.log.path) if r["type"] == "call"][-1]
    assert call["error"] == "BackendError: made-up failure"
    assert [t.get("held_out") for t in tables_of(call)] == [NO_RECORD]


def test_a_tracked_chat_with_a_failed_call_resumes_and_exports(session):
    from clarity_chat.backends import BackendError

    path, record = tracked_call(session)
    session.backend.fail_with = "made-up failure"
    with pytest.raises(BackendError):
        session.say("Another made-up message.")
    session.backend.fail_with = None
    failed = [r for r in read_records(path) if r["type"] == "call"][-1]
    assert failed["error"] and "track" not in failed and tables_of(failed)
    session.new_conversation(steered(session.root, scale="0"))
    refused = []
    for step in (lambda: session.resume(path), lambda: export_log(session, path)):
        try:
            step()
        except ConfigError as e:
            refused.append(str(e))
    assert refused == []
    assert session.conversation is not None and failed["call_id"] in session.conversation.calls
    assert exported(session, path, record["call_id"])["track"] == [
        {**tables_of(record)[0], "values": readings_of(record)[0]["values"]}
    ]


@pytest.mark.parametrize("request_", [None, "gone"], ids=["null", "missing"])
def test_readings_logged_without_a_request_are_refused_in_words(session, request_):
    path, record = tracked_call(session)
    if request_ is None:
        doctor(path, record["call_id"], lambda row: row.update(request=None))
    else:
        doctor(path, record["call_id"], lambda row: row.pop("request"))
    session.new_conversation(steered(session.root, scale="0"))
    for step in (lambda: session.resume(path), lambda: export_log(session, path)):
        with pytest.raises(Exception) as refused:  # a refusal, not a crash
            step()
        assert refused.type is ConfigError
        assert f"(TypeError: call {record['call_id']}'s track isn't one Clarity writes)" in str(
            refused.value
        )


def test_a_logged_tracked_call_is_refused_on_llama_cpp(session):
    path, record = tracked_call(session)
    with pytest.raises(ConfigError) as refused:
        session.logged_track(record, "llama.cpp", session.root / "unused")
    assert str(refused.value).startswith(
        f"Call {record['call_id']}'s logged request.track isn't one Clarity writes: "
    )


def exported(session, log, call_id):
    text = open(export_log(session, log)["path"], encoding="utf-8").read()
    return next(r for r in map(json.loads, text.splitlines()) if r.get("call_id") == call_id)


def test_the_export_gives_a_stopped_tracked_reply_s_reason(session):
    session.new_conversation(tracked(session.root, tables(session.root, [2])))
    session.backend.replies = [" A longer made-up reply."]
    session.backend.cancel_after = 3
    record = session.say("A made-up message.").record
    assert session.conversation is not None
    path = session.conversation.log.path
    assert exported(session, path, record["call_id"]).get("track") == {"unavailable": "cancelled"}


def test_the_export_refuses_a_log_with_a_reading_for_each_table_but_one(session):
    path, record = tracked_call(session, [2], [1, 3])
    doctor(path, record["call_id"], lambda row: row.update(track=readings_of(row)[:1]))
    with pytest.raises(Exception) as refused:  # a refusal, not a crash
        export_log(session, path)
    assert refused.type is ConfigError
    assert f"(TypeError: call {record['call_id']}'s track isn't one Clarity writes)" in str(
        refused.value
    )


def test_the_export_carries_each_table_with_its_readings(session):
    path, record = tracked_call(session, [2], [1, 3])
    session.backend.replies = [" More."]
    session.new_conversation(steered(session.root, scale="0"))
    untracked = session.say("An untracked made-up message.").record
    assert session.conversation is not None
    log = session.conversation.log.path
    assert exported(session, log, untracked["call_id"]).get("track") == "none"
    assert exported(session, path, record["call_id"]).get("track") == [
        {**t, "values": v["values"]}
        for t, v in zip(tables_of(record), readings_of(record), strict=True)
    ]
