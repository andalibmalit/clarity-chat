"""The setting `label_set`, and its restore on resume (v0.4.8 S1; decisions 2 to 7; states 1
to 4, 7 to 9, 11, 15 and 16).

A label set is read from `local/labels.toml` when a chat starts on a profile that names one,
and at `/set label_set NAME`; the chat logs it as a snapshot and resumes it from the log
alone. Every set, label and definition here is made up.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.batch import run_batch
from clarity_chat.cli import ChatLoop, cmd_annotate, format_resume, format_settings
from clarity_chat.commands import Commands, settings_view
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError, label_sets, profile_path
from clarity_chat.resume import label_set_file, what_differs
from clarity_chat.session import Session
from tests.conftest import TEXT_PROFILE
from tests.fakes import FakeBackend
from tests.test_labels import RULE
from tests.test_meaning import raised

LABELS = """\
[weather]
sunny = "No cloud in the made-up sky."
cloudy = ""
windy = "Air moving fast."

[true]
yes = "A made-up yes."

[rating]
1 = "Lowest."
2 = "Highest."
"""
WEATHER = {
    "name": "weather",
    "labels": [
        {"label": "sunny", "definition": "No cloud in the made-up sky."},
        {"label": "cloudy", "definition": ""},
        {"label": "windy", "definition": "Air moving fast."},
    ],
}
RATING = {
    "name": "rating",
    "labels": [{"label": "1", "definition": "Lowest."}, {"label": "2", "definition": "Highest."}],
}
WEATHER_LINES = "  sunny   No cloud in the made-up sky.\n  cloudy\n  windy   Air moving fast.\n"
NOT_A_SET = "label_set {name} isn't a set in local/labels.toml. Its sets: weather, true, rating."
NO_FILE = (
    "label_set needs local/labels.toml, and there isn't one. It holds one table per set, "
    "with a line for each label and its definition."
)
NONE = {"value": None, "origin": "default"}


def labels(root: Path, text: str = LABELS) -> None:
    (root / "local").mkdir(exist_ok=True)
    (root / "local" / "labels.toml").write_text(text, encoding="utf-8")


def profile(root: Path, name: str, text: str) -> str:
    (root / "profiles" / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")
    return str(profile_path(root, name))


def session_on(root: Path, tokenizer: Any, name: str = "text") -> tuple[Session, FakeBackend]:
    backend = FakeBackend([f" R{i}." for i in range(20)], tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    refused = raised(lambda: session.new_conversation(name))
    assert refused is None, f"the chat on {name} didn't start: {refused}"
    return session, backend


def records(session: Session, kind: str) -> list[dict[str, Any]]:
    assert session.conversation is not None
    return [r for r in read_records(session.conversation.log.path) if r["type"] == kind]


def view(session: Session) -> Any:
    """/settings' label_set without P2's `sets` and `problem`, the file's, read each time."""
    found = settings_view(session).get("label_set", "missing")
    return found if found == "missing" else {k: found[k] for k in found if k not in FILE_KEYS}


FILE_KEYS = ("sets", "problem")


def setting(session: Session, text: str) -> BaseException | None:
    name, _, value = text.partition(" ")
    return raised(lambda: session.set_setting(name, value))


@pytest.fixture
def text_chat(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    return session_on(fetched_root, tiny_tokenizer)


@pytest.fixture(params=["text", "chat"])
def either_chat(request, fetched_root):
    labels(fetched_root)
    tokenizer = request.getfixturevalue(
        "tiny_tokenizer" if request.param == "text" else "chat_tokenizer"
    )
    return session_on(fetched_root, tokenizer, request.param)[0]


def test_a_chat_sets_changes_and_resets_a_set_in_either_mode(either_chat):
    session = either_chat
    assert setting(session, "label_set weather") is None
    assert setting(session, "label_set rating") is None
    assert setting(session, "label_set") is None
    logged = [r for r in records(session, "settings") if r["name"] == "label_set"]
    assert [(r["value"], r.get("label_set", "missing")) for r in logged] == [
        ("weather", WEATHER),
        ("rating", RATING),
        (None, None),
    ]
    assert [r["chat_settings"] for r in logged] == [
        {"label_set": "weather"},
        {"label_set": "rating"},
        {},
    ]


def test_another_set_writes_no_label_set_key(text_chat):
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    assert setting(session, "temperature 0.3") is None
    last = records(session, "settings")[-1]
    assert last["name"] == "temperature" and "label_set" not in last, last
    assert last["chat_settings"] == {"label_set": "weather", "temperature": 0.3}


def test_a_profile_s_set_is_logged_when_the_chat_starts(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    assert records(session, "conversation")[0].get("label_set", "missing") == WEATHER
    assert view(session) == {**WEATHER_VIEW, "origin": "profile", "base": PROFILE_BASE}
    session.new_conversation("text")
    assert records(session, "conversation")[0].get("label_set", "missing") is None
    assert view(session) == {**NONE, "base": NONE, "labels": []}


WEATHER_VIEW = {"value": "weather", "labels": WEATHER["labels"]}
PROFILE_BASE = {"value": "weather", "origin": "profile"}


@pytest.mark.parametrize("file", ["has no such set", "none", "broken"])
def test_a_profile_whose_set_cant_be_read_is_refused_before_the_model(text_chat, file):
    session, backend = text_chat
    path = profile(session.root, "missing", 'label_set = "nope"\n' + TEXT_PROFILE)
    expected = f"{path}: {NOT_A_SET.format(name='nope')}"
    if file == "none":
        (session.root / "local" / "labels.toml").unlink()
        expected = f"{path}: {NO_FILE}"
    elif file == "broken":
        labels(session.root, "[weather\n")
    running, started = session.conversation, list(backend.started)
    error = raised(lambda: session.new_conversation("missing"))
    if file == "broken":
        assert str(error).startswith("local/labels.toml isn't a label file Clarity can read: ")
    else:
        assert str(error) == expected
    assert isinstance(error, ConfigError)
    assert (session.conversation, backend.started) == (running, started)  # the chat goes on
    assert not (session.root / "local" / "labels.toml").is_file() or file != "none"


@pytest.mark.parametrize("value", ['"Weather"', "3", '""', '"call-0123456789ab "'])
def test_a_profile_whose_label_set_isnt_a_name_is_refused_when_it_loads(text_chat, value):
    session, _ = text_chat
    path = profile(session.root, "bad", f"label_set = {value}\n" + TEXT_PROFILE)
    error = raised(lambda: session.new_conversation("bad"))
    assert str(error) == f"{path}: label_set must be a set's name. {RULE}"


def test_new_reads_the_file_again(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    labels(fetched_root, '[weather]\nhail = "Made-up ice."\n')
    session.new_conversation("labelled")
    hail = {"name": "weather", "labels": [{"label": "hail", "definition": "Made-up ice."}]}
    assert records(session, "conversation")[0].get("label_set", "missing") == hail


def batch(
    root: Path,
    tokenizer: Any,
    names: list[str],
    write: Callable[[str], None] = lambda _: None,
    n_seeds: int = 1,
) -> tuple[Any, FakeBackend, Path]:
    (root / "openings.txt").write_text("A made-up opening.\n", encoding="utf-8")
    backend = FakeBackend([" R."] * 4, tokenizer=tokenizer)
    run_dir = root / "runs" / "run-test"
    session = Session(
        root, backend=backend, logs_dir=run_dir, tokenizer_loader=lambda r, v: tokenizer
    )
    error = raised(
        lambda: run_batch(
            session, "run-test", run_dir, root / "openings.txt", names, n_seeds, write
        )
    )
    return error, backend, run_dir


def test_a_run_checks_each_profile_s_set_before_any_model_loads(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "text-a", 'label_set = "weather"\n' + TEXT_PROFILE)
    path = profile(
        fetched_root, "text-b", 'label_set = "nope"\n' + TEXT_PROFILE.replace("A conv", "Conv")
    )
    error, backend, _ = batch(fetched_root, tiny_tokenizer, ["text-a", "text-b"])
    assert str(error) == f"{path}: {NOT_A_SET.format(name='nope')}"
    assert backend.started == []


def test_a_run_logs_each_profile_s_set(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "text-a", 'label_set = "weather"\n' + TEXT_PROFILE)
    profile(fetched_root, "text-b", TEXT_PROFILE.replace("A conv", "Conv"))
    error, _, run_dir = batch(fetched_root, tiny_tokenizer, ["text-a", "text-b"])
    assert error is None, error
    starts = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "conversation"]
    got = {r["profile"]["name"]: r.get("label_set", "missing") for r in starts}
    assert got == {"text-a": WEATHER, "text-b": None}


@pytest.mark.parametrize(
    "text",
    [LABELS.replace("Air moving fast.", "Changed since."), "[weather\n"],
    ids=["edited", "broken"],
)
def test_a_run_logs_the_set_it_checked_in_every_conversation(fetched_root, tiny_tokenizer, text):
    labels(fetched_root)
    profile(fetched_root, "text-a", 'label_set = "weather"\n' + TEXT_PROFILE)

    def edit_once_started(line: str) -> None:  # after the check, before any conversation
        if line.startswith("Run "):
            labels(fetched_root, text)

    error, _, run_dir = batch(fetched_root, tiny_tokenizer, ["text-a"], edit_once_started, 2)
    assert error is None, error
    starts = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "conversation"]
    assert [r.get("label_set", "missing") for r in starts] == [WEATHER, WEATHER]


def test_a_reset_goes_back_to_the_logged_set_after_the_file_changed(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    labels(fetched_root, LABELS.replace("Air moving fast.", "Changed since."))
    assert setting(session, "label_set rating") is None
    assert setting(session, "label_set") is None
    assert records(session, "settings")[-1].get("label_set", "missing") == WEATHER  # as logged
    assert view(session) == {**WEATHER_VIEW, "origin": "profile", "base": PROFILE_BASE}
    assert setting(session, "label_set weather") is None  # the one way to take the file's
    assert "Changed since." in json.dumps(records(session, "settings")[-1].get("label_set"))


def terminal(session: Session, line: str) -> str:
    output: list[str] = []
    assert session.conversation is not None
    mode = session.conversation.profile.mode
    loop = ChatLoop(session, mode, read=lambda d: "", write=output.append)
    loop.handle(line)
    return "".join(output)


def test_the_terminal_says_the_set_and_its_labels_and_a_reset_to_none(text_chat):
    session, _ = text_chat
    said = terminal(session, "/set label_set weather")
    assert said == "label_set = 'weather' for this chat.\n" + WEATHER_LINES
    assert terminal(session, "/set label_set") == (
        "label_set is back to none: this chat has no label set.\n"
    )


def test_the_terminal_says_a_reset_to_the_profile_s_set(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    assert setting(session, "label_set rating") is None
    said = terminal(session, "/set label_set")
    assert said == "label_set is back to 'weather' (profile).\n" + WEATHER_LINES


def test_the_terminal_s_settings_show_the_set_and_its_labels(text_chat):
    session, _ = text_chat
    assert "\nlabel_set none (default)\n" in format_settings(settings_view(session)) + "\n"
    assert setting(session, "label_set weather") is None
    shown = format_settings(settings_view(session)) + "\n"
    assert "\nlabel_set 'weather' (chat)\n" + WEATHER_LINES in shown, shown


def test_a_reset_with_nothing_chosen_is_today_s_refusal(text_chat):
    session, _ = text_chat
    assert str(setting(session, "label_set")) == (
        "label_set isn't set in this chat. Usage: /set NAME VALUE"
    )


def test_a_set_named_true_is_taken_as_typed_and_a_quoted_name_is_refused(text_chat):
    session, _ = text_chat
    assert setting(session, "label_set true") is None
    last = records(session, "settings")[-1]
    assert (last["value"], last.get("label_set", {}).get("name")) == ("true", "true")
    assert str(setting(session, 'label_set "weather"')) == "/set: " + NOT_A_SET.format(
        name='"weather"'
    )


@pytest.mark.parametrize("file", ["has no such set", "none", "broken"])
def test_set_refuses_a_set_it_cant_read_and_keeps_the_chat_s(text_chat, file):
    session, _ = text_chat
    assert setting(session, "label_set rating") is None
    if file == "none":
        shutil.rmtree(session.root / "local")
    elif file == "broken":
        labels(session.root, "[weather\n")
    error = str(setting(session, "label_set nope"))
    if file == "has no such set":
        assert error == "/set: " + NOT_A_SET.format(name="nope")
    elif file == "none":
        assert error == f"/set: {NO_FILE}"
        assert not (session.root / "local").exists()
    else:
        assert error.startswith("local/labels.toml isn't a label file Clarity can read: "), error
    assert view(session) == {**RATING_VIEW, "origin": "chat", "base": NONE}


RATING_VIEW = {"value": "rating", "labels": RATING["labels"]}


def test_no_call_holds_the_set_and_the_prompt_is_the_same(text_chat):
    session, _ = text_chat
    session.say("Hi")
    session.undo()
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    first, second = records(session, "call")
    assert first["prompt_ids"] == second["prompt_ids"]
    for call in (first, second):
        assert "label_set" not in call["settings"]
        assert "label_set" not in json.dumps(call["request"])


def test_settings_reads_the_set_in_force_from_no_file(text_chat):
    """Only P2's `sets` and `problem` come from the file (decision 11)."""
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    before = view(session)
    assert before == {**WEATHER_VIEW, "origin": "chat", "base": NONE}
    shutil.rmtree(session.root / "local")
    assert view(session) == before


# --- resume


def resumed(root: Path, tokenizer: Any, path: Path) -> tuple[Session, FakeBackend, Any]:
    backend = FakeBackend([" R."], tokenizer=tokenizer)
    fresh = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    return fresh, backend, raised(lambda: fresh.resume(path))


@pytest.mark.parametrize("file", ["unchanged", "changed", "deleted", "broken"])
@pytest.mark.parametrize("chose", [True, False])
def test_a_resumed_chat_has_the_live_chat_s_set_whatever_the_file(
    fetched_root, tiny_tokenizer, file, chose
):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    if chose:
        assert setting(session, "label_set rating") is None
    session.say("Hi")
    live = view(session)
    assert session.conversation is not None
    path = session.conversation.log.path
    if file == "changed":
        labels(fetched_root, LABELS.replace("Lowest.", "Changed.").replace("Air", "Changed"))
    elif file == "deleted":  # the file only: local/ holds the fetched model's lock too
        (fetched_root / "local" / "labels.toml").unlink()
    elif file == "broken":
        labels(fetched_root, "[weather\n")
    fresh, _, error = resumed(fetched_root, tiny_tokenizer, path)
    assert error is None, error
    expected = {**live, "base": {"value": "weather", "origin": "log"}}
    if not chose:
        expected["origin"] = "log"
    assert view(fresh) == expected
    if chose:  # a reset goes to the logged base
        assert setting(fresh, "label_set") is None
        assert records(fresh, "settings")[-1].get("label_set", "missing") == WEATHER
        assert view(fresh) == {**WEATHER_VIEW, "origin": "log", "base": expected["base"]}


def test_a_text_mode_chat_that_set_a_set_resumes(text_chat, tiny_tokenizer):
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    assert session.conversation is not None
    fresh, _, error = resumed(session.root, tiny_tokenizer, session.conversation.log.path)
    assert error is None, error
    assert view(fresh) == {**WEATHER_VIEW, "origin": "chat", "base": NONE}


def bad_snapshot(snapshot: Any):
    def change(rows: list[dict[str, Any]]) -> None:
        rows[0]["label_set"] = snapshot

    return change


def no_key(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["type"] == "settings" and row["name"] == "label_set":
            del row["label_set"]


def other_name(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["type"] == "settings":
            row["chat_settings"]["label_set"] = "weather"  # its snapshot is rating's


def bad_settings_snapshot(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["type"] == "settings" and row["name"] == "label_set":
            row["label_set"] = {"name": "rating", "labels": [{"label": 1, "definition": ""}]}


ONE = [{"label": "sunny", "definition": ""}]
STATE_16 = {
    "a name alone": bad_snapshot("weather"),
    "no labels key": bad_snapshot({"name": "weather"}),
    "another key": bad_snapshot({"name": "weather", "labels": ONE, "more": 1}),
    "a name off the rule": bad_snapshot({"name": "Weather", "labels": ONE}),
    "no labels": bad_snapshot({"name": "weather", "labels": []}),
    "labels not a list": bad_snapshot({"name": "weather", "labels": {"sunny": ""}}),
    "a label off the rule": bad_snapshot(
        {"name": "weather", "labels": [{"label": "Sunny", "definition": ""}]}
    ),
    "a label that is a call ID": bad_snapshot(
        {"name": "weather", "labels": [{"label": "call-0123456789ab", "definition": ""}]}
    ),
    "no definition": bad_snapshot({"name": "weather", "labels": [{"label": "sunny"}]}),
    "a number": bad_snapshot({"name": "weather", "labels": [{"label": "sunny", "definition": 3}]}),
    "two lines": bad_snapshot(
        {"name": "weather", "labels": [{"label": "sunny", "definition": "a\nb"}]}
    ),
    "a settings record without the key": no_key,
    "a settings record's bad snapshot": bad_settings_snapshot,
    "chat_settings names another set": other_name,
}


@pytest.mark.parametrize("change", list(STATE_16.values()), ids=list(STATE_16))
def test_a_log_whose_set_isnt_as_clarity_writes_it_is_refused(fetched_root, tiny_tokenizer, change):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    assert setting(session, "label_set rating") is None
    session.say("Hi")
    assert session.conversation is not None
    path = session.conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fresh, backend, error = resumed(fetched_root, tiny_tokenizer, path)
    assert str(error).startswith(f"Can't read the records of {path}"), error
    assert backend.started == [] and fresh.conversation is None


# --- resume compares the logged set with the file (S2)

CHANGED = (
    "The label set {name} has changed in local/labels.toml since this chat took it. The chat "
    "keeps the labels it logged; set label_set to {name} again to use the file's."
)
GONE = (
    "local/labels.toml has no set {name} that Clarity can read today. The chat keeps the "
    "labels it logged."
)
REORDERED = LABELS.replace(
    'sunny = "No cloud in the made-up sky."\ncloudy = ""\n',
    'cloudy = ""\nsunny = "No cloud in the made-up sky."\n',
).replace('1 = "Lowest."\n2 = "Highest."\n', '2 = "Highest."\n1 = "Lowest."\n')
FILES = {  # the file at resume: its text (None: as logged; "": no file), the field, the line
    "unchanged": (None, "same", None),
    "changed": (
        LABELS.replace("Lowest.", "Changed.").replace("Air", "Changed"),
        "changed",
        CHANGED,
    ),
    "reordered": (REORDERED, "changed", CHANGED),
    "deleted": ("", "missing", GONE),
    "without the set": ('[other]\nyes = ""\n', "missing", GONE),
    "broken": ("[weather\n", "unreadable", GONE),
    "too big": (LABELS + "#" * (64 * 1024) + "\n", "unreadable", GONE),
}


def resume_command(root: Path, tokenizer: Any, path: Path) -> tuple[Session, dict[str, Any]]:
    """`/resume` as the terminal runs it (`--resume`, a path)."""
    backend = FakeBackend([" R."], tokenizer=tokenizer)
    fresh = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    result = Commands(fresh).run("resume", str(path), lambda event: None, paths=True)
    return fresh, result


@pytest.mark.parametrize("file", list(FILES))
@pytest.mark.parametrize("chose", [True, False])
def test_resume_compares_the_set_in_force_with_the_file_and_says_a_change_once(
    fetched_root, tiny_tokenizer, file, chose
):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    name = "rating" if chose else "weather"
    if chose:
        assert setting(session, "label_set rating") is None
    session.say("Hi")
    live = view(session)
    assert session.conversation is not None
    path = session.conversation.log.path
    text, field, line = FILES[file]
    if text == "":
        (fetched_root / "local" / "labels.toml").unlink()
    elif text is not None:
        labels(fetched_root, text)
    fresh, result = resume_command(fetched_root, tiny_tokenizer, path)
    assert result["resume"].get("label_set_file", "absent") == field
    said = [item for item in result["differ"]["items"] if "labels.toml" in item["text"]]
    expected = [] if line is None else [{"text": line.format(name=name), "count": 1}]
    assert said == expected
    others = sum(item["count"] for item in result["differ"]["items"] if item not in said)
    assert result["differ"]["count"] == others + len(expected)
    printed = format_resume(result)
    bangs = [s for s in printed.splitlines() if s.startswith("! ") and "labels.toml" in s]
    assert bangs == [f"! {s['text']}" for s in said]
    assert view(fresh)["labels"] == live["labels"]  # the chat keeps the labels it logged
    if field in ("same", "changed"):  # choosing the set again takes the file's
        assert setting(fresh, f"label_set {name}") is None
        assert view(fresh)["labels"] == label_sets(fetched_root, "test")[name]


@pytest.mark.parametrize("how", ["never set", "set, then reset to none"])
def test_resume_of_a_chat_with_no_set_compares_nothing(text_chat, tiny_tokenizer, how):
    session, _ = text_chat
    if how != "never set":
        assert setting(session, "label_set rating") is None
        assert setting(session, "label_set") is None
    session.say("Hi")
    assert session.conversation is not None
    (session.root / "local" / "labels.toml").unlink()
    _, result = resume_command(session.root, tiny_tokenizer, session.conversation.log.path)
    assert result["resume"].get("label_set_file", "absent") is None
    assert not [item for item in result["differ"]["items"] if "labels.toml" in item["text"]]


def test_a_resume_record_from_before_label_sets_adds_no_line():
    record = {
        "profile_file": "same",
        "ctx_size": {"value": 8192, "origin": "log"},
        "model_entry": [],
        "settings_differ_today": [],
        "differences": [],
        "render": None,
    }  # no label_set_file
    assert what_differs(record) == []


# --- the warning (W1)

MARK_KEYS = {
    "schema_version", "time", "type", "conversation_id", "call_id", "turn_id", "origin",
    "mark_id", "label",
}  # fmt: skip


def outside(label: str, name: str = "weather", labels: str = "sunny, cloudy, windy") -> str:
    return f"{label} isn't in the label set {name} ({labels}). The mark is made."


def quiet(event: dict[str, Any]) -> None:
    pass


def marked(session: Session, kind: str, args: str) -> dict[str, Any]:
    return Commands(session).run(kind, args, quiet)


LIVE = {  # the command, its args, the set (None: no set), the warning (None: no warning)
    "a label in the set": ("mark", "sunny", "weather", None),
    "a label outside it": ("mark", "hail", "weather", outside("hail")),
    "a bare mark": ("mark", "", "weather", outside("interesting")),
    "another set": ("mark", "sunny", "rating", outside("sunny", "rating", "1, 2")),
    "no set": ("mark", "hail", None, None),
    "a bare mark, no set": ("mark", "", None, None),
    "unmark": ("unmark", "", "rating", None),
    "note": ("note", "A made-up note.", "rating", None),
}


@pytest.mark.parametrize("case", list(LIVE))
def test_a_mark_outside_the_set_in_force_is_made_with_one_warning(text_chat, case):
    session, _ = text_chat
    kind, args, chosen, warning = LIVE[case]
    if chosen:
        assert setting(session, f"label_set {chosen}") is None
    session.say("Hi")
    if kind == "unmark":
        marked(session, "mark", "sunny")
    result = marked(session, kind, args)
    assert result.get("warnings", "absent") == ([warning] if warning else "absent")
    (record,) = result["records"]
    assert records(session, kind)[-1] == record
    if kind == "mark":
        assert set(record) == MARK_KEYS


def test_the_terminal_says_the_warning_after_the_marked_line(text_chat):
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    call_id = records(session, "call")[-1]["call_id"]
    said = terminal(session, "/mark hail")
    assert said == f"Marked {call_id} hail.\n! {outside('hail')}\n"
    assert terminal(session, "/mark sunny") == f"Marked {call_id} sunny.\n"


def test_after_a_resume_the_logged_set_counts_until_it_is_chosen_again(
    fetched_root, tiny_tokenizer
):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    session.say("Hi")
    assert session.conversation is not None
    labels(fetched_root, LABELS.replace('windy = "Air moving fast."', 'hail = "Made up."'))
    fresh, _, error = resumed(fetched_root, tiny_tokenizer, session.conversation.log.path)
    assert error is None, error
    assert marked(fresh, "mark", "hail").get("warnings", "absent") == [outside("hail")]
    assert setting(fresh, "label_set weather") is None
    assert marked(fresh, "mark", "hail").get("warnings", "absent") == "absent"
    assert marked(fresh, "mark", "windy").get("warnings", "absent") == [
        outside("windy", labels="sunny, cloudy, hail")
    ]


def review(path: Path, call_id: str, label: str, capsys: Any) -> list[str]:
    """`clarity mark LOG CALL_ID LABEL`'s printed lines and exit code."""
    code = cmd_annotate(path, "mark", call_id, label)
    assert code == 0
    return capsys.readouterr().out.splitlines()


def no_file_read(*args: Any) -> Any:
    raise AssertionError("clarity mark read local/labels.toml")


@pytest.mark.parametrize("case", [c for c in LIVE if LIVE[c][0] == "mark"])
def test_clarity_mark_warns_from_the_log_alone(text_chat, tmp_path, monkeypatch, capsys, case):
    session, _ = text_chat
    _, label, chosen, warning = LIVE[case]
    if chosen:
        assert setting(session, f"label_set {chosen}") is None
    session.say("Hi")
    assert session.conversation is not None
    call_id = records(session, "call")[-1]["call_id"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    path = Path(shutil.copy(session.conversation.log.path, elsewhere / "chat.jsonl"))
    labels(session.root, LABELS.replace('windy = "Air moving fast."', 'hail = "Made up."'))
    monkeypatch.chdir(elsewhere)  # no project folder
    monkeypatch.setattr("clarity_chat.profiles.label_sets", no_file_read)
    lines = review(path, call_id, label, capsys)
    assert lines[1:] == ([f"! {warning}"] if warning else [])
    (record,) = [r for r in read_records(path) if r["type"] == "mark"]
    assert set(record) == MARK_KEYS and record["origin"] == "review"


def test_clarity_mark_takes_the_later_of_two_sets(text_chat, capsys):
    session, _ = text_chat
    assert setting(session, "label_set rating") is None
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    assert session.conversation is not None
    path, call_id = session.conversation.log.path, records(session, "call")[-1]["call_id"]
    assert review(path, call_id, "sunny", capsys)[1:] == []
    assert review(path, call_id, "1", capsys)[1:] == [f"! {outside('1')}"]


def test_clarity_mark_on_a_run_takes_each_call_s_own_conversation_s_set(
    fetched_root, tiny_tokenizer, capsys
):
    labels(fetched_root)
    profile(fetched_root, "text-a", 'label_set = "weather"\n' + TEXT_PROFILE)
    profile(
        fetched_root, "text-b", 'label_set = "rating"\n' + TEXT_PROFILE.replace("A conv", "Conv")
    )
    error, _, run_dir = batch(fetched_root, tiny_tokenizer, ["text-a", "text-b"])
    assert error is None, error
    path = run_dir / "calls.jsonl"
    rows = list(read_records(path))
    names = {
        r["conversation_id"]: r["profile"]["name"] for r in rows if r["type"] == "conversation"
    }
    calls = {names[r["conversation_id"]]: r["call_id"] for r in rows if r["type"] == "call"}
    assert review(path, calls["text-a"], "1", capsys)[1:] == [f"! {outside('1')}"]
    assert review(path, calls["text-b"], "1", capsys)[1:] == []
    assert review(path, calls["text-b"], "sunny", capsys)[1:] == [
        f"! {outside('sunny', 'rating', '1, 2')}"
    ]


SHAPES = {k: v for k, v in STATE_16.items() if k != "chat_settings names another set"}


@pytest.mark.parametrize("change", list(SHAPES.values()), ids=list(SHAPES))
def test_clarity_mark_refuses_a_log_whose_set_isnt_as_clarity_writes_it(
    fetched_root, tiny_tokenizer, change
):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    assert setting(session, "label_set rating") is None
    session.say("Hi")
    assert session.conversation is not None
    path, call_id = session.conversation.log.path, records(session, "call")[-1]["call_id"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = path.read_bytes()
    error = raised(lambda: cmd_annotate(path, "mark", call_id, "sunny"))
    assert str(error).startswith(f"Can't read the records of {path}"), error
    assert path.read_bytes() == before


# --- a definition reaches the terminal escaped (checkpoint 1, should 3)

HOSTILE = "\x1b[2Jx\u202e"  # clears the screen, then reverses the text after it


def test_a_definition_reaches_the_terminal_escaped_from_the_file_and_from_a_log(
    fetched_root, tiny_tokenizer
):
    labels(fetched_root, '[weather]\nsunny = "\\u001b[2Jx\\u202e"\n')  # TOML's escapes
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    assert records(session, "conversation")[0]["label_set"]["labels"][0]["definition"] == HOSTILE
    said = {"/set": terminal(session, "/set label_set weather")}
    session.say("Hi")
    assert session.conversation is not None
    labels(fetched_root)  # the log alone now holds the hostile definition
    fresh, _, error = resumed(fetched_root, tiny_tokenizer, session.conversation.log.path)
    assert error is None, error
    said["/settings after resume"] = terminal(fresh, "/settings")
    for where, text in said.items():
        assert "\x1b" not in text and "\u202e" not in text, where
        assert r"\x1b[2Jx\u202e" in text, where


# --- the guide's lines read each mark's set from a log (P1, T3)


def test_the_guide_s_lines_print_the_set_each_mark_was_made_under(
    fetched_root, tiny_tokenizer, capsys
):
    guide = (Path(__file__).parents[1] / "docs" / "guides.md").read_text(encoding="utf-8")
    assert "## Label replies with your own labels\n" in guide
    section = guide.split("## Label replies with your own labels\n", 1)[1].split("\n## ", 1)[0]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(fetched_root, tiny_tokenizer, "labelled")
    call = session.say("Hi").record["call_id"]
    marked(session, "mark", "sunny")
    assert setting(session, "label_set rating") is None
    marked(session, "mark", "1")
    assert session.conversation is not None
    path = str(session.conversation.log.path)
    with open(path, "a", encoding="utf-8") as log:  # a torn line, cut off mid-write (could 3)
        log.write('{"type": "mark", "conversation_id": "')
    assert raised(lambda: exec(code.replace("logs/CONVERSATION_ID.jsonl", path), {})) is None
    assert capsys.readouterr().out == f"{call} sunny {WEATHER}\n{call} 1 {RATING}\n"


def unsearchable(monkeypatch) -> None:
    """local/ can't be searched (whole-branch could 2): stat raises PermissionError on
    labels.toml. is_file says False, as Python 3.14 does there; 3.13 raises instead (fix
    review should 1), so a check through is_file is wrong on one version or the other."""
    real_stat, real_is_file = Path.stat, Path.is_file

    def stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "labels.toml":
            raise PermissionError(13, "Permission denied")
        return real_stat(self, *args, **kwargs)

    def is_file(self: Path, *args: Any, **kwargs: Any) -> bool:
        return False if self.name == "labels.toml" else real_is_file(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "is_file", is_file)


DENIED = "local/labels.toml isn't a label file Clarity can read: Permission denied."


def test_settings_gives_a_local_folder_it_can_t_search_as_its_problem(text_chat, monkeypatch):
    """Whole-branch could 2: the page asks for /settings on each redraw, and an error there
    would end the page's session."""
    session, _ = text_chat
    unsearchable(monkeypatch)
    found = raised(lambda: settings_view(session))
    assert found is None, f"/settings raised {found!r}"
    shown = settings_view(session)["label_set"]
    assert (shown["sets"], shown["problem"]) == ([], DENIED)


def test_set_refuses_a_set_in_a_local_folder_it_can_t_search(text_chat, monkeypatch):
    session, _ = text_chat
    unsearchable(monkeypatch)
    assert str(setting(session, "label_set weather")) == DENIED
    assert view(session)["value"] is None


def test_resume_says_a_local_folder_it_can_t_search_is_unreadable(fetched_root, monkeypatch):
    unsearchable(monkeypatch)
    try:
        said = label_set_file(fetched_root, WEATHER)
    except OSError as e:
        said = f"raised {e!r}"
    assert said == "unreadable"


def opens_of_the_file(monkeypatch) -> list[str]:
    opened: list[str] = []
    real = Path.open

    def counted(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "labels.toml":
            opened.append(str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    return opened


def test_set_reads_the_file_once_and_answers_from_the_chat_s_set(text_chat, monkeypatch):
    """Whole-branch could 5: /set label_set NAME answers with the set it took, not a second
    read of the file."""
    session, _ = text_chat
    opened = opens_of_the_file(monkeypatch)
    answer = marked(session, "set", "label_set weather")
    assert len(opened) == 1
    assert answer["setting"] == {"value": "weather", "origin": "chat"}
    assert answer["labels"] == WEATHER["labels"]
    answer = marked(session, "set", "label_set")
    assert len(opened) == 1
    assert (answer["setting"], answer["labels"]) == (NONE, [])


ONE_NAME = "/set: label_set takes one name, so 'extra' is left over. Usage: /set label_set [NAME]"


def test_a_second_word_after_the_set_s_name_is_refused_for_itself(text_chat):
    """QA's finding 6: "tone extra" isn't read as one name the file lacks."""
    session, _ = text_chat
    assert str(setting(session, "label_set weather extra")) == ONE_NAME
    assert view(session)["value"] is None


@pytest.mark.parametrize("line", ["/help", "/help set"])
def test_help_says_set_takes_label_set(text_chat, line):
    """QA's finding 7."""
    session, _ = text_chat
    said = terminal(session, line)
    usage = [row for row in said.splitlines() if row.startswith("  /set NAME [VALUE]")]
    assert len(usage) == 1 and "label_set NAME" in usage[0], usage


def test_history_quotes_a_label_with_a_space_or_a_comma(text_chat):
    """QA's finding 3: one mark "sunny cloudy" doesn't read as two."""
    session, _ = text_chat
    session.say("Hi")
    for line in ("/mark sunny cloudy", "/mark a,b", "/mark windy", "/mark it's"):
        terminal(session, line)
    marks = [row for row in terminal(session, "/history").splitlines() if "marked:" in row]
    assert marks == ["  marked: 'sunny cloudy', 'a,b', windy, \"it's\""]


def marked_twice(session: Session) -> str:
    """A reply marked "sunny cloudy" (one label) and windy; its call ID."""
    session.say("Hi")
    for line in ("/mark sunny cloudy", "/mark windy"):
        terminal(session, line)
    return records(session, "call")[-1]["call_id"]


def test_the_unmark_refusal_quotes_a_label_with_a_space(text_chat):
    """Fix review could 1: "sunny cloudy, windy" read as three marks, so /unmark sunny
    then failed."""
    session, _ = text_chat
    marked_twice(session)
    said = terminal(session, "/unmark")
    assert said == "! This reply has marks 'sunny cloudy', windy. Name the one to remove.\n"


def test_compare_quotes_a_label_with_a_space(text_chat):
    """Fix review could 1."""
    session, _ = text_chat
    call = marked_twice(session)
    terminal(session, "/regen")
    (row,) = [line for line in terminal(session, "/compare").splitlines() if call in line]
    assert "marked 'sunny cloudy', windy: " in row, row


def test_branches_all_quotes_a_label_with_a_space(text_chat):
    """Fix review could 1: the marked replies under /branches all."""
    session, _ = text_chat
    marked_twice(session)
    terminal(session, "/regen")
    shown = terminal(session, "/branches all").splitlines()
    marked = shown[shown.index("Marked replies, newest mark first:") + 1 :]
    assert [line.split("  ", 2)[-1] for line in marked] == ["'sunny cloudy', windy: ' R0.'"]


def test_marked_and_unmarked_quote_a_label_with_a_space(text_chat):
    """Fix review could 1: the confirmations, which `clarity mark` prints too."""
    session, _ = text_chat
    session.say("Hi")
    call = records(session, "call")[-1]["call_id"]
    said = [terminal(session, f"/{kind} sunny cloudy") for kind in ("mark", "unmark")]
    assert said == [f"Marked {call} 'sunny cloudy'.\n", f"Unmarked {call} 'sunny cloudy'.\n"]


def test_the_mark_s_warning_quotes_a_label_with_a_space_as_the_marked_line_does(text_chat):
    """v0.4.9 tidy-up: the warning said "sunny cloudy isn't in the label set", which reads
    as two labels; it quotes the label with as_listed, as the line above it does."""
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    call = records(session, "call")[-1]["call_id"]
    said = terminal(session, "/mark sunny cloudy")
    quoted = "'sunny cloudy'"
    assert said == f"Marked {call} {quoted}.\n! {outside(quoted)}\n", said


def test_a_quoted_label_keeps_its_backslash(text_chat):
    """Fix review could 2: quoted, not escaped; repr doubled the backslash."""
    session, _ = text_chat
    session.say("Hi")
    terminal(session, "/mark back\\ x")
    marks = [row for row in terminal(session, "/history").splitlines() if "marked:" in row]
    assert marks == ["  marked: 'back\\ x'"]


def test_a_quoted_label_shows_a_control_character_as_the_reference_says(text_chat):
    """Fix review could 2: ⟨U+001B⟩, as /prompt and /history show one, not repr's \\x1b."""
    session, _ = text_chat
    session.say("Hi")
    terminal(session, "/mark a\x1b b")
    marks = [row for row in terminal(session, "/history").splitlines() if "marked:" in row]
    assert marks == ["  marked: 'a⟨U+001B⟩ b'"]


def test_help_s_set_line_says_no_value_before_label_set(text_chat):
    """Fix review could 3: "no value: back to the profile's" isn't label_set's rule, which
    goes back to the set the chat started with."""
    session, _ = text_chat
    (line,) = [r for r in terminal(session, "/help").splitlines() if r.startswith("  /set NAME")]
    assert line.index("(no value: back to the profile's)") < line.index("label_set NAME"), line


def test_help_s_mark_line_says_what_a_label_outside_the_set_does_and_it_does(text_chat):
    """v0.4.9 tidy-up: "default interesting" alone hid that, under a set without it, a bare
    /mark is still made, with the warning. The line says so, and the chat does it."""
    session, _ = text_chat
    (line,) = [r for r in terminal(session, "/help").splitlines() if r.startswith("  /mark ")]
    assert line.endswith(
        "(for example landed; default interesting; a label outside the label set is still "
        "marked, with a warning)"
    ), line
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    call_id = records(session, "call")[-1]["call_id"]
    said = terminal(session, "/mark")
    assert said == f"Marked {call_id} interesting.\n! {outside('interesting')}\n", said


def test_the_reference_s_mark_row_says_a_call_id_first_word_names_a_call(text_chat):
    """QA's finding 5: `/mark call-0123456789ab` is refused as no call of this conversation,
    and the reference says so where `/mark` is, not only in the label rule."""
    session, _ = text_chat
    session.say("Hi")
    said = terminal(session, "/mark call-0123456789ab")
    assert "call-0123456789ab isn't a call in this conversation" in said, said
    reference = (Path(__file__).parents[1] / "docs" / "reference.md").read_text(encoding="utf-8")
    (row,) = [line for line in reference.splitlines() if line.startswith("| `/mark ")]
    assert "A first word shaped like a call ID names a call" in row, row


# --- a label's control characters reach the terminal as ⟨U+001B⟩ (close-wave ruling)

ESC = "a\x1b b"  # a mark's label holding ESC, which a log can carry into a resumed chat
SHOWN_ESC = "'a⟨U+001B⟩ b'"


def resumed_with_esc(root: Path, tokenizer: Any) -> tuple[Session, str]:
    """A weather chat whose reply is marked ESC and windy, resumed from its log alone."""
    labels(root)
    profile(root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    session, _ = session_on(root, tokenizer, "labelled")
    session.say("Hi")
    for line in (f"/mark {ESC}", "/mark windy"):
        terminal(session, line)
    assert session.conversation is not None
    call_id = records(session, "call")[-1]["call_id"]
    fresh, _, error = resumed(root, tokenizer, session.conversation.log.path)
    assert error is None, error
    return fresh, call_id


def after_regen(session: Session, line: str) -> str:
    terminal(session, "/regen")
    return terminal(session, line)


ESCAPED = {  # the line typed in the resumed chat, how it's run, and what the terminal says
    "/unmark's refusal": (
        "/unmark",
        terminal,
        f"! This reply has marks {SHOWN_ESC}, windy. Name the one to remove.\n",
    ),
    "Unmarked": (f"/unmark {ESC}", terminal, "Unmarked {call} " + SHOWN_ESC + ".\n"),
    "Marked, and the warning": (  # one notation in both (v0.4.9 tidy-up)
        "/mark a\x1b c",
        terminal,
        "Marked {call} 'a⟨U+001B⟩ c'.\n! " + outside("'a⟨U+001B⟩ c'") + "\n",
    ),
    "/compare": ("/compare", after_regen, f"marked {SHOWN_ESC}, windy: "),
    "/branches all": ("/branches all", after_regen, f"{SHOWN_ESC}, windy: ' R0.'"),
}


@pytest.mark.parametrize("where", list(ESCAPED))
def test_a_label_s_control_character_reaches_the_chat_s_terminal_escaped(
    fetched_root, tiny_tokenizer, where
):
    fresh, call_id = resumed_with_esc(fetched_root, tiny_tokenizer)
    line, run, expected = ESCAPED[where]
    said = run(fresh, line)
    assert expected.format(call=call_id) in said, said
    assert "\x1b" not in said


def test_clarity_mark_prints_a_label_s_control_character_escaped(text_chat, capsys):
    """The Marked line and its warning, as `clarity mark` prints them."""
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    assert session.conversation is not None
    path = session.conversation.log.path
    call_id = records(session, "call")[-1]["call_id"]
    lines = review(path, call_id, ESC, capsys)
    turn_id = records(session, "call")[-1]["turn_id"]
    assert lines == [
        f"Marked {call_id} {SHOWN_ESC} ({turn_id}) in {path}.",
        f"! {outside(SHOWN_ESC)}",
    ]


def test_the_mark_s_warning_holds_the_label_exactly_for_json(text_chat):
    """The terminal shows ⟨U+001B⟩ at its writers; `--json` and `POST /command` get the
    label as typed, quoted as on the Marked line (v0.4.9 tidy-up)."""
    session, _ = text_chat
    assert setting(session, "label_set weather") is None
    session.say("Hi")
    assert marked(session, "mark", ESC)["warnings"] == [outside(f"'{ESC}'")]


def test_clarity_mark_s_refusal_shows_a_logged_label_s_control_character_escaped(text_chat, capsys):
    """`clarity mark --remove` names the log's labels when it can't tell which to remove."""
    from clarity_chat import cli

    session, _ = text_chat
    session.say("Hi")
    for line in (f"/mark {ESC}", "/mark windy"):
        terminal(session, line)
    assert session.conversation is not None
    call_id = records(session, "call")[-1]["call_id"]
    capsys.readouterr()
    assert cli.main(["mark", "--remove", str(session.conversation.log.path), call_id]) == 1
    err = capsys.readouterr().err
    assert f"has marks {SHOWN_ESC}, windy." in err, err
    assert "\x1b" not in err
