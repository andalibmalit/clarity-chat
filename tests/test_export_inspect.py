"""Export for Inspect: a finished run as one Inspect log per profile, read back
with inspect_ai's own reader. Every text is made up."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import cli, export_inspect
from clarity_chat.batch import run_batch
from clarity_chat.export import run_conversations
from clarity_chat.export_inspect import INSPECT_NOTE, export_run
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.inspect_gate_logs import NOTE

pytest.importorskip("inspect_ai")

OPENINGS = "The kettle sang twice.\n---\n  Ask me about otters.  \n"
WHOLE_TEXT = "text mode: the template has no message roles"
Records = list[dict[str, Any]]


def batch(root: Path, tokenizer, profiles: list[str]) -> tuple[Session, Path]:
    """A finished run of `profiles`, two openings, two seeds."""
    (root / "openings.txt").write_text(OPENINGS, encoding="utf-8")
    run_dir = root / "runs" / "run-test"
    backend = FakeBackend(None, n_ctx=512, tokenizer=tokenizer)
    session = Session(
        root, backend=backend, logs_dir=run_dir, tokenizer_loader=lambda r, v: tokenizer
    )
    run_batch(session, "run-test", run_dir, root / "openings.txt", profiles, 2, lambda line: None)
    return session, run_dir


@pytest.fixture
def run(fetched_root, chat_tokenizer):
    """A finished run of the chat and text profiles, two openings, two seeds."""
    return batch(fetched_root, chat_tokenizer, ["chat", "text"])


def records_of(run_dir: Path) -> Records:
    return list(read_records(run_dir / "calls.jsonl"))


def calls_of(run_dir: Path, profile: str | None = None) -> Records:
    return [
        r
        for r in records_of(run_dir)
        if r["type"] == "call" and profile in (None, r["profile"]["name"])
    ]


def rewrite(run_dir: Path, records: Records) -> None:
    text = "".join(json.dumps(r) + "\n" for r in records)
    (run_dir / "calls.jsonl").write_text(text, encoding="utf-8")


def read(path: Path | str):
    from inspect_ai.log import read_eval_log

    assert Path(path).is_file(), f"the export wrote no {path}"
    return read_eval_log(str(path))


def rows_of(session: Session, run_dir: Path) -> dict[str, dict[str, Any]]:
    """The plain export's row for every call, with its `run`: what each sample's metadata is."""
    _, conversations = run_conversations(session, run_dir)
    return {row["call_id"]: row for c in conversations for row in c.rows}


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def test_a_run_gives_one_log_per_profile_in_the_runs_order(run):
    session, run_dir = run
    result = export_run(session, run_dir)
    folder = run_dir / "inspect"
    assert [f["path"] for f in result["files"]] == [
        str(folder / "1-chat.eval"),
        str(folder / "2-text.eval"),
    ]
    assert [(f["replaced"], f["calls"]) for f in result["files"]] == [(False, 4), (False, 4)]
    assert sorted(p.name for p in folder.iterdir()) == ["1-chat.eval", "2-text.eval"]
    if os.name != "nt":
        assert {(folder / n).stat().st_mode & 0o777 for n in ("1-chat.eval", "2-text.eval")} == {
            0o600
        }


def test_two_profiles_with_one_name_keep_their_own_calls(fetched_root, chat_tokenizer):
    """Two profiles, profiles/chat.toml and alt/chat.toml, share a name, and the run calls them
    by model group (text, chat, alt), not in --profiles' order."""
    alt = fetched_root / "alt" / "chat.toml"
    alt.parent.mkdir()
    chat = (fetched_root / "profiles" / "chat.toml").read_text(encoding="utf-8")
    alt.write_text("ctx_size = 400\n" + chat, encoding="utf-8")
    session, run_dir = batch(fetched_root, chat_tokenizer, ["text", str(alt), "chat"])
    paths = {r["call_id"]: r["profile"]["path"] for r in calls_of(run_dir)}
    in_log_order = list(dict.fromkeys(paths.values()))
    assert in_log_order[2] == alt.as_posix()  # the log's order isn't --profiles'
    result = export_run(session, run_dir)
    names = [Path(f["path"]).name for f in result["files"]]
    assert names == ["1-text.eval", "2-chat.eval", "3-chat.eval"]
    logs = [read(f["path"]) for f in result["files"]]
    held = [{paths[s.metadata["call_id"]] for s in log.samples} for log in logs]
    assert held == [{in_log_order[0]}, {alt.as_posix()}, {in_log_order[1]}]


def test_each_sample_is_its_calls_row_and_its_messages_are_slices_of_the_prompt(run):
    session, run_dir = run
    export_run(session, run_dir)
    rows = rows_of(session, run_dir)
    chat, text = (
        read(run_dir / "inspect" / "1-chat.eval"),
        read(run_dir / "inspect" / "2-text.eval"),
    )
    assert len(chat.samples) == len(text.samples) == 4
    for log in (chat, text):
        for sample in log.samples:
            row = rows[sample.metadata["call_id"]]
            assert sample.metadata == row  # flat: the plain export's row plus `run`
            assert (sample.id, sample.epoch) == (
                row["run"]["opening"],
                row["settings"]["seed"]["value"] - 41,
            )
            reply = sample.messages[-1]
            assert (reply.role, reply.text) == ("assistant", row["output_text"])
            assert sample.output.completion == row["output_text"]
            assert sample.output.model == log.eval.model
            assert sample.events == [] and sample.target == ""
        assert {(s.id, s.epoch) for s in log.samples} == {(1, 1), (1, 2), (2, 1), (2, 2)}
        assert log.eval.config.epochs == 2
    for sample in chat.samples:
        row = rows[sample.metadata["call_id"]]
        spans = [s for s in row["message_spans"] if s["kind"] == "message"]
        assert [m.role for m in sample.messages[:-1]] == [s["role"] for s in spans]
        for message, span in zip(sample.messages[:-1], spans, strict=True):
            start, end = span["chars"]
            assert message.text == row["prompt_text"][start:end]
            assert message.metadata == {"clarity": span}
    for sample in text.samples:
        row = rows[sample.metadata["call_id"]]
        [message, _] = sample.messages
        assert (message.role, message.text) == ("user", row["prompt_text"])
        assert message.metadata == {"clarity": {"whole_prompt": WHOLE_TEXT}}
    # Input is the opening's span in both modes, so one opening's rows match.
    inputs = {(s.id, s.input) for s in chat.samples}
    assert inputs == {(s.id, s.input) for s in text.samples}
    assert inputs == {(1, "The kettle sang twice."), (2, "Ask me about otters.")}


def test_the_log_says_clarity_made_the_calls_and_carries_the_header(run):
    from inspect_ai.model import GenerateConfig

    session, run_dir = run
    export_run(session, run_dir)
    run_record, conversations = run_conversations(session, run_dir)
    records = records_of(run_dir)
    for n, profile in enumerate(("chat", "text"), 1):
        log = read(run_dir / "inspect" / f"{n}-{profile}.eval")
        calls = calls_of(run_dir, profile)
        ids = [c["call_id"] for c in calls]
        headers = [c.header for c in conversations if c.rows[0]["call_id"] in ids]
        groups: dict[str, list[str]] = {}
        for header in headers:
            for group in header["conditions"]:
                key = json.dumps(group["conditions"], sort_keys=True)
                groups.setdefault(key, []).extend(group["call_ids"])
        first = {k: v for k, v in headers[0].items() if k != "conversation_id"}
        assert log.eval.metadata == {
            "inspect_note": INSPECT_NOTE,  # top level, so the viewer's Info tab shows it
            "clarity": {
                **first,
                "run": run_record,
                "calls": 4,
                "conditions": [
                    {"conditions": json.loads(k), "call_ids": v} for k, v in groups.items()
                ],
                "inspect_format_version": 1,
            },
        }
        assert sorted(i for v in groups.values() for i in v) == sorted(ids)
        assert log.status == "success"
        assert log.eval.model == f"clarity/{profile}"
        assert log.eval.model_generate_config == GenerateConfig()
        assert log.eval.tags == ["clarity", "not-run-by-inspect"]
        assert (log.eval.task, log.eval.run_id) == ("clarity-run", "run-test")
        assert utc(log.eval.created) == utc(records[0]["time"])
        assert (log.eval.revision, log.eval.solver, log.eval.task_file) == (None, None, None)
        assert log.eval.scorers is None
        assert (log.results.total_samples, log.results.completed_samples) == (4, 4)
        assert log.results.scores == []
        # The times are the calls', so the viewer shows no 1969 and no NaN.
        assert utc(log.stats.started_at) == utc(records[0]["time"])
        assert utc(log.stats.completed_at) == utc(calls[-1]["time"])
    assert INSPECT_NOTE == NOTE  # the note as the gate showed it; the docs point to it


def test_a_runs_logs_ask_the_viewer_to_show_their_text_as_written(run):
    """Not as Markdown: Inspect's viewer shows an untrusted log's text as its source, as
    Clarity's page shows replies."""
    session, run_dir = run
    export_run(session, run_dir)
    for n, profile in enumerate(("chat", "text"), 1):
        viewer = read(run_dir / "inspect" / f"{n}-{profile}.eval").eval.viewer
        assert viewer is not None and viewer.trust_content is False, (profile, viewer)


def test_two_exports_of_one_run_read_back_equal_and_the_second_replaces(run, tmp_path):
    session, run_dir = run
    folder = run_dir / "inspect"
    export_run(session, run_dir)
    first = {n: read(folder / n) for n in ("1-chat.eval", "2-text.eval")}
    again = export_run(session, run_dir)
    assert [f["replaced"] for f in again["files"]] == [True, True]
    assert sorted(p.name for p in folder.iterdir()) == ["1-chat.eval", "2-text.eval"]
    for name, log in first.items():
        assert read(folder / name).model_dump() == log.model_dump()  # ids and uuids too
    ids = [s.uuid for log in first.values() for s in log.samples]
    ids += [m.id for log in first.values() for s in log.samples for m in s.messages]
    ids += [log.eval.eval_id for log in first.values()]
    assert len(set(ids)) == len(ids)


def test_marks_and_notes_become_the_mark_score(run):
    session, run_dir = run
    log_path = str(run_dir / "calls.jsonl")
    marked, noted, *_ = calls_of(run_dir, "chat")
    for label in ("too long", "landed"):
        assert cli.main(["mark", log_path, marked["call_id"], label]) == 0
    assert cli.main(["note", log_path, marked["call_id"], "made-up note two"]) == 0
    # A note replaces the reply's current one; notes from before note IDs all show.
    records = records_of(run_dir)
    note = next(r for r in records if r["type"] == "note")
    older = {k: v for k, v in note.items() if k != "note_id"}
    records.insert(records.index(note), {**older, "text": "made-up note one"})
    rewrite(run_dir, records)
    assert cli.main(["note", log_path, noted["call_id"], "made-up note three"]) == 0
    export_run(session, run_dir)
    rows = rows_of(session, run_dir)
    scores = {}
    for name in ("1-chat.eval", "2-text.eval"):
        for sample in read(run_dir / "inspect" / name).samples:
            row = rows[sample.metadata["call_id"]]
            [score] = sample.scores.values()
            assert list(sample.scores) == ["mark"]
            assert score.answer == row["output_text"]
            assert score.metadata == {"marks": row["marks"], "notes": row["notes"]}
            scores[row["call_id"]] = (score.value, score.explanation)
    assert scores.pop(marked["call_id"]) == (
        "landed, too long",
        "made-up note one\n\nmade-up note two",
    )
    assert scores.pop(noted["call_id"]) == ("unmarked", "made-up note three")
    assert set(scores.values()) == {("unmarked", None)}


def test_a_label_like_the_value_unmarked_or_with_a_comma_stays_exact(run):
    """The value can be ambiguous; the metadata never is."""
    session, run_dir = run
    log_path = str(run_dir / "calls.jsonl")
    one, two, *_ = calls_of(run_dir, "chat")
    assert cli.main(["mark", log_path, one["call_id"], "unmarked"]) == 0
    assert cli.main(["mark", log_path, two["call_id"], "short, plain"]) == 0
    export_run(session, run_dir)
    scores = {
        s.metadata["call_id"]: s.scores["mark"]
        for s in read(run_dir / "inspect" / "1-chat.eval").samples
    }
    values = {call_id: score.value for call_id, score in scores.items()}
    assert values.pop(one["call_id"]) == "unmarked"
    assert values.pop(two["call_id"]) == "short, plain"
    assert set(values.values()) == {"unmarked"}  # unmarked replies read the same
    for call_id, label in ((one["call_id"], "unmarked"), (two["call_id"], "short, plain")):
        assert [m["label"] for m in scores[call_id].metadata["marks"]] == [label]
    assert all(
        score.metadata["marks"] == []
        for call_id, score in scores.items()
        if call_id not in (one["call_id"], two["call_id"])
    )


def test_every_conversations_facts_read_the_server_it_used(run):
    """A run logs each server start once, under its first conversation; every conversation's
    rows read it."""
    session, run_dir = run
    records = records_of(run_dir)
    for record in records:
        if record["type"] == "server_start":
            record["flags"] = ["--made-up-flag", record["server_id"]]
    rewrite(run_dir, records)
    flags = {r["server_id"]: r["flags"] for r in records if r["type"] == "server_start"}
    expected = {r["call_id"]: flags[r["backend"]["server_id"]] for r in calls_of(run_dir)}
    export_run(session, run_dir)
    seen = {}
    for name in ("1-chat.eval", "2-text.eval"):
        for sample in read(run_dir / "inspect" / name).samples:
            seen[sample.metadata["call_id"]] = sample.metadata["facts"]["flags"]
    assert seen == expected and len(seen) == 8


GLOSSARY = b"## Kettle\nA kettle sings when its water boils.\n"


def test_a_searched_openings_input_holds_the_parts_search_added(fetched_root, chat_tokenizer):
    """The input is the opening's message as the model got it: with a search, the found
    block is part of it, so it isn't the turn's text."""
    from clarity_chat.documents import library_add, reading

    reading._last = None
    library_add(fetched_root, GLOSSARY, "glossary.md")
    chat = fetched_root / "profiles" / "chat.toml"
    searching = chat.read_text(encoding="utf-8").replace(
        "[documents]\n", '[documents]\nsearch = ["glossary"]\n'
    )
    chat.write_text(searching, encoding="utf-8")
    session, run_dir = batch(fetched_root, chat_tokenizer, ["chat", "text"])
    result = export_run(session, run_dir)
    assert result["found"]
    rows = rows_of(session, run_dir)
    turns = {r["turn_id"]: r for r in records_of(run_dir) if r["type"] == "turn"}
    kettle = [s for s in read(run_dir / "inspect" / "1-chat.eval").samples if s.id == 1]
    assert kettle
    for sample in kettle:
        row = rows[sample.metadata["call_id"]]
        [span] = [s for s in row["message_spans"] if s.get("turn_id") == row["parent_id"]]
        start, end = span["chars"]
        assert sample.input == row["prompt_text"][start:end]
        assert "A kettle sings when its water boils." in sample.input
        assert sample.input != turns[row["parent_id"]]["text"] == "The kettle sang twice."


def test_unavailable_spans_give_one_whole_prompt_message_and_the_turns_text(run):
    session, run_dir = run
    records = records_of(run_dir)
    call = next(r for r in records if r["type"] == "call" and r["profile"]["name"] == "chat")
    call["message_spans"] = {"unavailable": "made-up reason"}
    rewrite(run_dir, records)
    export_run(session, run_dir)
    log = read(run_dir / "inspect" / "1-chat.eval")
    sample = next(s for s in log.samples if s.metadata["call_id"] == call["call_id"])
    [message, _] = sample.messages
    assert (message.role, message.text) == ("user", call["prompt_text"])
    assert message.metadata == {
        "clarity": {"whole_prompt": "the message spans are unavailable: made-up reason"}
    }
    assert sample.input == "The kettle sang twice."  # the turn's logged text


def test_stop_types_become_stop_reasons_and_a_limit_is_keyed_on_its_flag(run):
    session, run_dir = run
    records = records_of(run_dir)
    calls = [r for r in records if r["type"] == "call"]  # four chat, then four text
    changes = [
        ("word", []),
        ("none", []),
        ("limit", ["length"]),  # max_tokens reached
        ("limit", ["context_full"]),  # llama-server's `truncated`: the context filled
        ("limit", []),  # neither flag: not one Clarity logs
        ("cancelled", []),
    ]
    for call, (stop_type, flags) in zip(calls, changes, strict=False):
        call["stop_type"], call["flags"] = stop_type, flags
    rewrite(run_dir, records)
    export_run(session, run_dir)
    reasons = {
        s.metadata["call_id"]: s.output.choices[0].stop_reason
        for name in ("1-chat.eval", "2-text.eval")
        for s in read(run_dir / "inspect" / name).samples
    }
    assert [reasons[c["call_id"]] for c in calls] == [
        "stop",
        "unknown",
        "max_tokens",
        "model_length",
        "unknown",
        "unknown",
        "stop",  # eos, as the run left them
        "stop",
    ]


def test_the_file_is_private_from_birth_and_a_failed_write_leaves_nothing(run, monkeypatch):
    import inspect_ai.log

    session, run_dir = run
    folder = run_dir / "inspect"
    real = inspect_ai.log.write_eval_log
    seen: list[tuple[Path, int, list[str]]] = []

    def watched(log, location, *args, **kwargs):
        target = Path(location)
        real(log, location, *args, **kwargs)
        seen.append((target.parent, target.parent.stat().st_mode & 0o777, os.listdir(folder)))

    monkeypatch.setattr(inspect_ai.log, "write_eval_log", watched)
    export_run(session, run_dir)
    assert len(seen) == 2
    for parent, mode, present in seen:
        assert parent.parent == folder and parent.name not in ("1-chat.eval", "2-text.eval")
        assert parent.name in present and not parent.exists()  # made, used, removed
        if os.name != "nt":
            assert mode == 0o700

    assert len({parent for parent, _, _ in seen}) == 1  # one folder for the run's logs
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    writes: list[str] = []

    def second_fails(log, location, *args, **kwargs):
        writes.append(location)
        if len(writes) == 1:
            return real(log, location, *args, **kwargs)
        Path(location).write_bytes(b"half a file")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(inspect_ai.log, "write_eval_log", second_fails)
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        f"Can't write the export to {folder / '2-text.eval'}: No space left on device."
    )
    # Neither file was replaced, so the folder holds no mix of two exports, and no
    # temporary folder.
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_a_failed_move_names_the_logs_already_moved(run, monkeypatch):
    """No order of renames makes two files one step, so the refusal says which logs hold the
    new export. Inspect's writer renames too, so only moves into
    inspect/ fail."""
    session, run_dir = run
    folder = run_dir / "inspect"
    export_run(session, run_dir)
    before = (folder / "2-text.eval").read_bytes()
    real = os.replace

    def second_fails(source, target, *args, **kwargs):
        if Path(target) == folder / "2-text.eval":
            raise PermissionError(13, "Permission denied")
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(export_inspect.os, "replace", second_fails)
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        f"Can't write the export to {folder / '2-text.eval'}: Permission denied. "
        "1-chat.eval was already written, so export again to bring the logs back in step."
    )
    assert (folder / "2-text.eval").read_bytes() == before
    assert sorted(p.name for p in folder.iterdir()) == ["1-chat.eval", "2-text.eval"]


def test_three_logs_already_moved_are_named_in_words(tmp_path, monkeypatch):
    """Three or more logs moved before a failed one are listed as "a, b and c"."""
    folder = tmp_path / "inspect"
    names = ["1-a.eval", "2-b.eval", "3-c.eval", "4-d.eval"]
    real = os.replace

    def last_fails(source, target, *args, **kwargs):
        if Path(target) == folder / "4-d.eval":
            raise PermissionError(13, "Permission denied")
        return real(source, target, *args, **kwargs)

    from inspect_ai.log import EvalLog

    log = EvalLog.model_construct()  # write_privately hands it to `write`, which ignores it
    monkeypatch.setattr(export_inspect.os, "replace", last_fails)
    with pytest.raises(ConfigError) as e:
        export_inspect.write_privately(
            lambda log, path: Path(path).write_text("made up", encoding="utf-8"),
            [(log, folder / name) for name in names],
            folder,
        )
    assert str(e.value) == (
        f"Can't write the export to {folder / '4-d.eval'}: Permission denied. "
        "1-a.eval, 2-b.eval and 3-c.eval were already written, so export again to bring the "
        "logs back in step."
    )


def mkdir_on_a_file(path: Path) -> str:
    """The OS's own words for making a folder where a file is, as the export does: macOS says "File
    exists", Windows "Cannot create a file when that file already exists"."""
    with pytest.raises(FileExistsError) as e:
        path.mkdir(parents=True, exist_ok=True)
    return e.value.strerror or str(e.value)  # as the export says it


def test_an_inspect_entry_that_is_a_file_is_refused(run):
    """mkdir's error is a refusal, not a traceback."""
    session, run_dir = run
    (run_dir / "inspect").write_text("not a folder", encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    said = mkdir_on_a_file(run_dir / "inspect")
    assert str(e.value) == f"Can't write the export to {run_dir / 'inspect'}: {said}."
    assert (run_dir / "inspect").read_text(encoding="utf-8") == "not a folder"


@pytest.mark.parametrize("name", ["../text", "a/b", "text/../../x"])
def test_a_profile_name_that_cant_name_a_file_is_refused_before_any_file(run, name):
    """The whole name must be one Clarity writes: `a/b` starts like one."""
    session, run_dir = run
    records = records_of(run_dir)
    for record in records:
        if record["type"] == "call" and record["profile"]["name"] == "text":
            record["profile"]["name"] = name
    rewrite(run_dir, records)
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        f"{name!r}, a profile name in {run_dir / 'calls.jsonl'}, isn't one Clarity writes, "
        "so it can't name the export's file."
    )
    assert not (run_dir / "inspect").exists()


def test_a_symlinked_inspect_folder_is_refused(run, tmp_path):
    """A run folder from someone else could carry the link."""
    session, run_dir = run
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    try:
        (run_dir / "inspect").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks need privileges on Windows")
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        f"{run_dir / 'inspect'} is a link, and the export writes only into the run's own "
        "folder. Remove the link, then export again."
    )
    assert list(elsewhere.iterdir()) == []


def test_two_calls_with_one_opening_and_seed_are_refused(run):
    """Inspect keeps one sample per (id, epoch), so one would be lost."""
    session, run_dir = run
    records = records_of(run_dir)
    for record in records:
        if record["type"] == "call":
            record["settings"]["seed"]["value"] = 42
    rewrite(run_dir, records)
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value).startswith(
        f"Can't read the records of {run_dir / 'calls.jsonl'} and its key.json ("
    )
    assert "opening 1 and seed 42" in str(e.value)
    assert not (run_dir / "inspect").exists()


def listed_but_never_called(run_dir: Path) -> None:
    records = records_of(run_dir)
    records[0]["profiles"].append("ghost")
    rewrite(run_dir, records)


def a_conversation_without_its_call(run_dir: Path) -> None:
    records = records_of(run_dir)
    first = next(r for r in records if r["type"] == "call")
    rewrite(run_dir, [r for r in records if r is not first])


def a_key_naming_another_profile(run_dir: Path) -> None:
    key = json.loads((run_dir / "key.json").read_text(encoding="utf-8"))
    next(iter(key["openings"][0]["labels"].values()))["profile"] = "stranger"
    (run_dir / "key.json").write_text(json.dumps(key), encoding="utf-8")


def a_key_with_its_profiles_swapped(run_dir: Path) -> None:
    """Every label's chat for text and back: names alone don't catch it."""
    key = json.loads((run_dir / "key.json").read_text(encoding="utf-8"))
    for opening in key["openings"]:
        for label in opening["labels"].values():
            label["profile"] = {"chat": "text", "text": "chat"}[label["profile"]]
    (run_dir / "key.json").write_text(json.dumps(key), encoding="utf-8")


def a_log_missing_a_conversation_key_json_names(run_dir: Path) -> None:
    """Without the check, one sample is missing, silently."""
    records = records_of(run_dir)
    gone = next(r["conversation_id"] for r in records if r["type"] == "conversation")
    rewrite(run_dir, [r for r in records if r.get("conversation_id") != gone])


@pytest.mark.parametrize(
    "edit",
    [
        listed_but_never_called,
        a_conversation_without_its_call,
        a_key_naming_another_profile,
        a_key_with_its_profiles_swapped,
        a_log_missing_a_conversation_key_json_names,
    ],
)
def test_a_run_whose_records_dont_agree_is_refused_as_unreadable(run, edit):
    """Each of these edits is refused as unreadable, never a traceback or an export of the wrong
    calls, and nothing is written."""
    session, run_dir = run
    edit(run_dir)
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value).startswith(
        f"Can't read the records of {run_dir / 'calls.jsonl'} and its key.json ("
    )
    assert not (run_dir / "inspect").exists()


def test_a_conversation_key_json_names_but_the_log_lacks_is_named_in_words(run):
    session, run_dir = run
    records = records_of(run_dir)
    gone = next(r["conversation_id"] for r in records if r["type"] == "conversation")
    rewrite(run_dir, [r for r in records if r.get("conversation_id") != gone])
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert f"key.json names conversations it doesn't hold: {gone})" in str(e.value)


DEEP = "x = " + "[" * 2000 + "]" * 2000  # tomllib raises RecursionError here


def test_a_logged_profile_nested_too_deeply_is_refused_as_unreadable(run):
    """A shared run's logged profile TOML is read for each sample."""
    session, run_dir = run
    records = records_of(run_dir)
    for r in records:
        if r["type"] == "call":
            r["profile"]["toml"] = DEEP
    rewrite(run_dir, records)
    try:
        got = export_run(session, run_dir)
    except Exception as e:
        got = e
    assert isinstance(got, ConfigError), f"not refused: {got!r}"
    assert str(got).startswith(f"Can't read the records of {run_dir / 'calls.jsonl'} and its")
    assert not (run_dir / "inspect").exists()


def test_without_the_extra_or_with_another_version_the_export_is_refused(run, monkeypatch):
    session, run_dir = run
    for name in ("inspect_ai", "inspect_ai.log"):
        monkeypatch.setitem(sys.modules, name, None)  # the import fails
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        "Export for Inspect needs the inspect extra: run uv sync --extra inspect (add --extra "
        "hf if you use the Transformers backend), then try again."
    )
    monkeypatch.undo()
    monkeypatch.setattr(export_inspect, "INSPECT_AI", "0.0.1")
    with pytest.raises(ConfigError) as e:
        export_run(session, run_dir)
    assert str(e.value) == (
        "Export for Inspect is pinned to inspect_ai 0.0.1, and 0.3.291 is installed. Run uv "
        "sync --extra inspect to install the pinned version."
    )
    assert not (run_dir / "inspect").exists()


def test_the_pin_constant_is_the_extras_pin():
    import tomllib

    from tests.conftest import REPO

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["inspect"]
    assert extra == [f"inspect-ai=={export_inspect.INSPECT_AI}"]


# --- `clarity export … --format inspect` for a run

NOTE_LINE = (
    "Inspect didn't make these calls: running them again in Inspect won't send the same "
    "prompts. Each sample's metadata holds what the model got."
)


def export(root: Path, *args: str) -> int:
    return cli.main(["--root", str(root), "export", *args])


def test_one_log_of_one_call_is_said_in_the_singular(run, tmp_path):
    """No "1 Inspect logs" or "(1 calls", and no unread fields."""
    session, run_dir = run
    assert set(export_run(session, run_dir)) == {"files", "attachments", "found", "unavailable"}
    path = tmp_path / "inspect" / "1-chat.eval"
    one = {
        "files": [{"path": str(path), "replaced": False, "calls": 1}],
        "attachments": False,
        "found": False,
        "unavailable": [],
    }
    assert cli.format_inspect(one).splitlines()[0] == (
        f"Wrote 1 Inspect log to {path.parent}{os.sep}: 1-chat.eval (1 call)."
    )


def test_clarity_export_takes_a_runs_folder_or_its_calls_jsonl(run, capsys):
    _, run_dir = run
    root, folder = run_dir.parent.parent, run_dir / "inspect"
    given = [str(run_dir), str(run_dir / "calls.jsonl")]
    for n, target in enumerate(given):
        assert export(root, target, "--format", "inspect") == 0, capsys.readouterr().err
        replaced = "; replaced the earlier export" if n else ""
        assert capsys.readouterr().out.splitlines() == [
            f"Wrote 2 Inspect logs to {folder}{os.sep}: 1-chat.eval (4 calls{replaced}), "
            f"2-text.eval (4 calls{replaced}).",
            NOTE_LINE,
        ]
    assert sorted(p.name for p in folder.iterdir()) == ["1-chat.eval", "2-text.eval"]


def test_the_terminal_says_whose_text_the_logs_hold(run, capsys, monkeypatch):
    """A run's openings can't attach documents, but its profiles can search them."""
    _, run_dir = run
    real = export_inspect.export_run

    def found(session, run_dir):
        return {**real(session, run_dir), "found": True}

    monkeypatch.setattr(export_inspect, "export_run", found)
    assert export(run_dir.parent.parent, str(run_dir), "--format", "inspect") == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "It holds the text of the parts search added from your documents."
    ]


def refused(root: Path, capsys, *args: str) -> str:
    assert export(root, *args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err.removeprefix("clarity: ").rstrip("\n")


def test_an_id_names_a_conversation_never_a_run(run, capsys):
    """A run is named by its path,
    so an ID is only ever a conversation's, and no ID can name both."""
    _, run_dir = run
    root = run_dir.parent.parent
    for given in ("run-test", "no-such-id"):
        for fmt in ("inspect", "jsonl"):
            assert refused(root, capsys, given, "--format", fmt) == (
                f"No conversation or log file {given}. `clarity chats` lists conversations; "
                "name a run by its folder, runs/RUN_ID."
            )
    assert not (run_dir / "inspect").exists()


def test_a_folder_without_calls_jsonl_is_no_run(run, capsys):
    """A folder is a run only if it holds calls.jsonl: neither export takes any other folder for a
    run."""
    _, run_dir = run
    root = run_dir.parent.parent
    empty = root / "runs" / "half"
    empty.mkdir()
    for fmt in ("inspect", "jsonl"):
        assert refused(root, capsys, str(empty), "--format", fmt) == (
            f"No conversation or log file {empty}. `clarity chats` lists conversations; "
            "name a run by its folder, runs/RUN_ID."
        )
    assert not (empty / "inspect").exists()


def test_the_terminal_names_the_folder_in_full(run, capsys, monkeypatch):
    """A relative path given is printed resolved, so the line says where the logs are."""
    _, run_dir = run
    root = run_dir.parent.parent
    monkeypatch.chdir(root)
    assert export(root, "runs/run-test", "--format", "inspect") == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith(f"Wrote 2 Inspect logs to {(run_dir / 'inspect').resolve()}{os.sep}: ")


def test_a_folder_named_like_a_conversation_doesnt_hide_its_log(
    fetched_root, chat_tokenizer, tmp_path, monkeypatch
):
    """An ID falls back to logs/ID.jsonl unless it names a file, so a folder of that name where
    you stand is no reason to refuse."""
    session = Session(
        fetched_root,
        backend=FakeBackend(None, n_ctx=512, tokenizer=chat_tokenizer),
        tokenizer_loader=lambda r, v: chat_tokenizer,
    )
    session.new_conversation("chat")
    session.say("Hi")
    assert session.conversation is not None
    conversation_id = session.conversation.conversation_id
    here = tmp_path / "elsewhere"
    (here / conversation_id).mkdir(parents=True)
    monkeypatch.chdir(here)
    for fmt, suffix in (("jsonl", ".jsonl"), ("inspect", ".eval")):
        assert export(fetched_root, conversation_id, "--format", fmt) == 0, fmt
        assert (fetched_root / "logs" / "exports" / f"{conversation_id}{suffix}").is_file()


def test_format_inspect_takes_no_out(run, capsys, tmp_path):
    _, run_dir = run
    root = run_dir.parent.parent
    out = str(tmp_path / "x.eval")
    assert refused(root, capsys, str(run_dir), "--format", "inspect", "--out", out) == (
        "--format inspect takes no --out: a run's logs go in runs/RUN_ID/inspect/, and a "
        "chat's in logs/exports/."
    )
    assert not (run_dir / "inspect").exists()


def test_the_plain_export_of_a_run_names_format_inspect(run, capsys):
    _, run_dir = run
    root = run_dir.parent.parent
    for given in (str(run_dir), str(run_dir / "calls.jsonl")):
        assert refused(root, capsys, given) == (
            f"{given} is a batch run, and the plain export takes one conversation. Export a "
            "run for Inspect with --format inspect."
        )
    assert not (root / "logs" / "exports").exists()


def test_resuming_a_runs_calls_jsonl_says_it_isnt_a_chat(run):
    session, run_dir = run
    with pytest.raises(ConfigError) as e:
        session.resume(run_dir / "calls.jsonl")
    assert str(e.value) == (
        f"{run_dir / 'calls.jsonl'} starts with run, not a conversation record. A batch run's "
        "calls.jsonl can't be resumed, or exported as a chat."
    )


def test_a_runs_template_that_can_t_be_rendered_is_said_on_the_terminal(
    fetched_root, chat_tokenizer, monkeypatch
):
    """A run's export, as a chat's, says which calls' samples have no system message for
    their template's own text, and why: in the result and on the terminal, not only in the
    file."""
    from tests.conftest import CHAT_PROFILE

    bare = CHAT_PROFILE.replace('system = "Be brief."\n', "")
    assert bare != CHAT_PROFILE
    (fetched_root / "profiles" / "bare.toml").write_text(bare, encoding="utf-8")
    session, run_dir = batch(fetched_root, chat_tokenizer, ["bare"])

    def missing(session, call, pinned):
        raise OSError("no tokenizer in the cache")

    # raising=False: if the name goes, the gap goes and the asserts below fail
    monkeypatch.setattr(export_inspect, "logged_template", missing, raising=False)
    result = export_run(session, run_dir)
    ids = [c["call_id"] for c in calls_of(run_dir)]
    assert len(ids) == 4
    assert result["unavailable"] == [
        {"call_id": i, "field": "template_own_text", "reason": "OSError: no tokenizer in the cache"}
        for i in ids
    ]
    said = cli.format_inspect(result).splitlines()
    assert said[-1].startswith("The samples of calls ") and said[-1].endswith(
        " have no system message for the text their templates wrote of their own: "
        "OSError: no tokenizer in the cache."
    ), said
