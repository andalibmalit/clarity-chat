"""`/track NAME TARGET`: the vector made from pairs NAME on TARGET's model is tried on new
messages, its record is written beside it, and a tracked copy of TARGET opens. The try reads
the tiny Llama on the CPU for real; a chat on llama.cpp runs on the fake server. Every pair
and every number here is made up."""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from clarity_chat import track as tracking
from clarity_chat.backends import BackendError
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands, settings_view
from clarity_chat.json_chat import JsonChat
from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from tests import test_vector_make
from tests.test_maker_render import HF_CHAT, PAIRS
from tests.test_pairs_command import NAME_RULE
from tests.test_track_try import CONFIRM_FAILED, NONE_PICKED, PASSED
from tests.test_vector_make import GGUF, RECORD
from tests.test_vector_make_command import chat_state, ended_line, mixed, quiet

project = test_vector_make.project  # the tiny Llama's project: hf-chat on the CPU

FOUR = ["check", "held_out", "profile", "open"]
FIELDS = {"name", "vector", "record", "passed", "block", "profile", "conversation_id"}
FIELDS |= {"ended", "warnings"}
TRIED = "local/vectors/brief-hf-chat.held-out.json"
TRACKED = "local/profiles/brief-hf-chat-tracked.toml"
USING = f"Using {GGUF}: it was made from these pairs on this model."
# What the try reads, said once: the vector's own prompts again, then each new message under
# each side of the system pair.
TRYING = (
    "Trying it on new messages: reading the vector's 16 prompts again, then 16 new messages "
    "under each side, 48 prompts, about as long as the make."
)
NOTHING_TRACKED = "Stopped: nothing is tracked."


@pytest.fixture
def made(project, chat_tokenizer):
    """The tiny Llama's project with brief.toml's vector made on hf-chat."""
    test_vector_make.made(project, chat_tokenizer)
    return project


def track(c: Commands, args: str, emit: Any = quiet) -> dict[str, Any]:
    assert "track" in COMMANDS, "no /track command"
    try:
        return c.run("track", args, emit)
    except (ConfigError, BackendError) as e:
        pytest.fail(f"/track refused: {e}")


def refused(c: Commands, args: str, emit: Any = quiet) -> str:
    assert "track" in COMMANDS, "no /track command"
    with pytest.raises(Exception) as e:
        c.run("track", args, emit)
    assert e.type in (ConfigError, BackendError), f"not refused in words: {e.exconly()}"
    return str(e.value)


def digest(root: Path) -> str:
    return json.loads((root / RECORD).read_text("utf-8"))["vector"]["sha256"]


def nothing_written(root: Path) -> bool:
    return not (root / TRIED).exists() and not (root / TRACKED).exists()


def tried(blocks: dict[str, Any], verdict: dict[str, Any]) -> Any:
    """A try that returns a made-up record, whose numbers give its verdict, for the vector
    and model it is given."""

    def run(model, prepared, ctx_size, file, vector, made, on_progress=None, cancel=None):
        return {
            "clarity": {"version": "0.5.3"},
            "rule": {"version": 1, "text": tracking.RULE, "random_directions": 20, "seed": 7},
            "vector": {"file": file, "sha256": vector.sha256},
            "pairs": {"sha256": made["pairs"]["sha256"]},
            "model": {k: getattr(prepared.model, k) for k in tracking.MADE_ON},
            "blocks": blocks,
            "verdict": verdict,
        }

    return run


# --- the steps -----------------------------------------------------------------------------


def test_track_runs_four_steps_in_order_and_state_names_each(made, chat_tokenizer):
    c, _ = mixed(made, chat_tokenizer)
    events: list[dict[str, Any]] = []
    running: list[Any] = []

    def emit(event: dict[str, Any]) -> None:
        events.append(event)
        if event["event"] == "track":
            running.append(c.run("state", "", quiet)["running"])

    try:
        c.run("profile", "chat", quiet)
        chat = c.session.conversation
        assert chat is not None
        log_id = chat.log.path.stem
        result = track(c, "brief hf-chat", emit)
        assert c.session.conversation is not None
        assert c.session.conversation.profile.name == "brief-hf-chat-tracked"
        assert result["conversation_id"] == c.session.conversation.conversation_id
    finally:
        c.session.close()
    assert [e["step"] for e in events if e["event"] == "track"] == FOUR
    assert [(r["command"], r["step"]) for r in running] == [("track", s) for s in FOUR]
    assert set(result) == FIELDS
    record = json.loads((made / TRIED).read_text("utf-8"))
    found = record["verdict"]
    assert (result["name"], result["vector"], result["record"]) == ("brief", GGUF, TRIED)
    assert (result["block"], result["passed"]) == (found["block"], found["passed"])
    assert result["profile"] == "brief-hf-chat-tracked" and result["warnings"] == []
    assert result["ended"]["log_id"] == log_id
    making = [(e["done"], e["total"]) for e in events if e["event"] == "making"]
    assert len(making) == 10 and making[-1] == (48, 48), making
    didnt = "" if found["passed"] else " Its readings will say it didn't pass."
    notices = [e["text"] for e in events if e["event"] == "notice"]
    assert notices == [
        USING,
        TRYING,
        ended_line(log_id).replace("making a vector", "trying a vector"),
        tracking.outcome(record),
        f"Wrote {TRIED}.",
        f"Wrote {TRACKED}: hf-chat, tracking block {found['block']}.{didnt}",
    ]


def test_the_terminal_prints_the_steps_and_the_done_line(made, chat_tokenizer):
    c, _ = mixed(made, chat_tokenizer)
    output: list[str] = []
    try:
        assert "track" in COMMANDS, "no /track command"
        ChatLoop(c.session, "chat", read=lambda d: "", write=output.append).handle(
            "/track brief hf-chat"
        )
    finally:
        c.session.close()
    assert (made / TRIED).exists(), "no record of the try"
    record = json.loads((made / TRIED).read_text("utf-8"))
    lines = "".join(output).splitlines()
    assert lines[:2] == [USING, TRYING]
    assert len(lines) == 2 + 10 + 4 and lines[11] == "48 of 48", lines
    assert lines[12:15] == [tracking.outcome(record), f"Wrote {TRIED}.", lines[14]]
    assert lines[14].startswith(f"Wrote {TRACKED}: hf-chat, tracking block ")
    assert lines[15] == "Tracked chat open on brief-hf-chat-tracked."


def test_json_ends_with_the_result(made, chat_tokenizer):
    assert "track" in COMMANDS, "no /track command"
    c, _ = mixed(made, chat_tokenizer)
    stdout = io.StringIO()
    try:
        JsonChat(c.session, io.BytesIO(), stdout).execute(
            {"command": "track", "args": "brief hf-chat"}
        )
    finally:
        c.session.close()
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert events[-1]["event"] == "result", events[-1]
    assert set(events[-1]["result"]) == FIELDS


def test_help_has_the_track_line(made, chat_tokenizer):
    c, _ = mixed(made, chat_tokenizer)
    lines = {x["usage"]: x["help"] for x in c.run("help", "", quiet)["commands"]}
    c.session.close()
    assert lines.get("/track NAME TARGET") == (
        "try the vector made from pairs NAME on new messages and open a chat that tracks it; "
        "it ends the open chat"
    )


# --- what it writes ------------------------------------------------------------------------


def table(root: Path, block: int, file: str = GGUF) -> str:
    sha = json.loads((root / file).with_suffix(".json").read_text("utf-8"))["vector"]["sha256"]
    return f'\n[[track]]\nfile = "{file}"\nsha256 = "{sha}"\nlayers = [{block}]\n'


@pytest.mark.parametrize(
    ("blocks", "verdict", "said", "after"),
    [
        (
            PASSED,
            {"block": 2, "picked": True, "passed": True},
            "Under the first system pair whose sides differ, 8 new messages read "
            "6.00 higher on average under the positive one at block 2. That's more than the "
            "pairs' own spread, 4.00, and more than the largest difference along any of 20 "
            "random directions, 0.50.",
            "",
        ),
        (
            CONFIRM_FAILED,
            {"block": 2, "picked": True, "passed": False},
            "Block 2 passed on the first 8 messages and not on the second 8. Under the first "
            "system pair whose sides differ, the second 8 read 3.00 higher on "
            "average under the positive one at block 2. To pass, that must be more than the "
            "pairs' own spread there, 4.00, and more than the largest difference along any of "
            "20 random directions, 0.50.",
            " Its readings will say it didn't pass.",
        ),
        (
            NONE_PICKED,
            {"block": 2, "picked": False, "passed": False},
            "On new messages no block passed; the closest was block 2. Under the first "
            "system pair whose sides differ, 8 new messages read 3.00 higher on average "
            "under the positive one at block 2. To pass, that must be more than the pairs' own "
            "spread there, 4.00, and more than the largest difference along any of 20 random "
            "directions, 0.50.",
            " Its readings will say it didn't pass.",
        ),
    ],
    ids=["passed", "not confirmed", "none picked"],
)
def test_the_profile_is_written_at_the_try_s_block_whether_or_not_it_passed(
    made, chat_tokenizer, monkeypatch, blocks, verdict, said, after
):
    """The copy differs from its target only by its description and the [[track]] table,
    at the block the try picked or came closest at; the chat's label says how it did."""
    monkeypatch.setattr(tracking, "try_vector", tried(blocks, verdict))
    c, _ = mixed(made, chat_tokenizer)
    events: list[dict[str, Any]] = []
    try:
        result = track(c, "brief hf-chat", events.append)
        assert c.session.conversation is not None, "no tracked chat opened"
        held = settings_view(c.session)["track"][0]["held_out"]
    finally:
        c.session.close()
    notices = [e["text"] for e in events if e["event"] == "notice"]
    assert notices[-3:] == [
        said,
        f"Wrote {TRIED}.",
        f"Wrote {TRACKED}: hf-chat, tracking block 2.{after}",
    ]
    assert (result["block"], result["passed"]) == (2, verdict["passed"])
    assert (held["passed"], held["block"]) == (verdict["passed"], 2)
    target = (made / "profiles" / "hf-chat.toml").read_text("utf-8")
    described = f'description = "Tracking {GGUF} at block 2."\n'
    assert (made / TRACKED).read_text("utf-8") == described + target + table(made, 2)


@pytest.mark.parametrize(
    ("blocks", "verdict"),
    [
        (PASSED, {"block": 2, "picked": True, "passed": True}),
        (CONFIRM_FAILED, {"block": 2, "picked": True, "passed": False}),
        (NONE_PICKED, {"block": 2, "picked": False, "passed": False}),
    ],
    ids=["passed", "not confirmed", "none picked"],
)
def test_what_the_try_found_is_said_in_track_help_s_sentences(monkeypatch, blocks, verdict):
    """/track's last word on the try is made of TRACK_HELP's sentences, the one place for
    them, so it can't drift from what Details says."""
    marked = {name: f"<{sentence}>" for name, sentence in tracking.TRACK_HELP.items()}
    monkeypatch.setattr(tracking, "TRACK_HELP", marked)
    said = tracking.outcome({"blocks": blocks, "verdict": verdict})
    assert re.fullmatch(r"<[^<>]+>( <[^<>]+>)+", said), said


def test_a_steered_target_keeps_its_steering_and_is_tried_unsteered(made, chat_tokenizer):
    """The try reads the target's model unsteered, so its record is the same bytes as the
    unsteered target's, and it replaces the earlier one; the copy keeps [steering]."""
    steered = HF_CHAT.format(extra="ctx_size = 256") + (
        f'steering_scale = 1.0\n\n[steering]\nfile = "{GGUF}"\nsha256 = "{digest(made)}"\n'
        "layers = [2]\n"
    )
    (made / "profiles" / "hf-steered.toml").write_text(steered, "utf-8", newline="\n")
    c, _ = mixed(made, chat_tokenizer)
    events: list[dict[str, Any]] = []
    try:
        first = track(c, "brief hf-chat")
        assert (made / TRIED).exists(), "no record of the try"
        unsteered = (made / TRIED).read_bytes()
        result = track(c, "brief hf-steered", events.append)
        chat = c.session.conversation
        assert chat is not None and chat.profile.name == "brief-hf-steered-tracked"
        assert chat.profile.steering is not None
    finally:
        c.session.close()
    assert (made / TRIED).read_bytes() == unsteered
    assert f"Wrote {TRIED}, in place of the earlier try." in [e.get("text") for e in events]
    b = result["block"]
    assert b == first["block"]
    copy = (made / "local" / "profiles" / "brief-hf-steered-tracked.toml").read_text("utf-8")
    assert copy == f'description = "Tracking {GGUF} at block {b}."\n' + steered + table(made, b)


def test_a_copy_steered_by_the_vector_it_tracks_says_so_once_in_its_name(made, chat_tokenizer):
    """One click names its steered copy VECTOR-TARGET, so /track VECTOR on that copy would
    write VECTOR-VECTOR-TARGET-tracked. The new name says "steered" instead, which can't
    clash with /track VECTOR on the unsteered TARGET."""
    steered = HF_CHAT.format(extra="ctx_size = 256") + (
        f'steering_scale = 1.0\n\n[steering]\nfile = "{GGUF}"\nsha256 = "{digest(made)}"\n'
        "layers = [2]\n"
    )
    (made / "local" / "profiles").mkdir(parents=True, exist_ok=True)
    (made / "local" / "profiles" / "brief-hf-chat.toml").write_text(steered, "utf-8", newline="\n")
    c, _ = mixed(made, chat_tokenizer)
    try:
        result = track(c, "brief brief-hf-chat")
        unsteered = track(c, "brief hf-chat")
    finally:
        c.session.close()
    assert result["profile"] == "brief-hf-chat-steered-tracked"
    assert unsteered["profile"] == "brief-hf-chat-tracked"
    assert (made / "local" / "profiles" / "brief-hf-chat-steered-tracked.toml").exists()


def test_an_unsteered_copy_named_after_the_vector_keeps_the_vector_s_name(made, chat_tokenizer):
    """Only a steered copy says "steered": an unsteered NAME-TARGET becomes
    NAME-NAME-TARGET-tracked, so its name never claims steering it doesn't have."""
    (made / "local" / "profiles").mkdir(parents=True, exist_ok=True)
    plain = HF_CHAT.format(extra="ctx_size = 256")
    (made / "local" / "profiles" / "brief-plain.toml").write_text(plain, "utf-8", newline="\n")
    c, _ = mixed(made, chat_tokenizer)
    try:
        result = track(c, "brief brief-plain")
    finally:
        c.session.close()
    assert result["profile"] == "brief-brief-plain-tracked"


def test_a_tracked_profile_tracks_a_second_vector_without_a_second_suffix(made, chat_tokenizer):
    terse = PAIRS.replace("Boil an egg?", "Fold a shirt?")
    (made / "terse.toml").write_text(terse, encoding="utf-8", newline="\n")
    test_vector_make.made(made, chat_tokenizer, pairs="terse.toml")
    c, _ = mixed(made, chat_tokenizer)
    try:
        first = track(c, "brief hf-chat")
        second = track(c, "terse brief-hf-chat-tracked")
        again = refused(c, "brief brief-hf-chat-tracked")
    finally:
        c.session.close()
    assert second["profile"] == "terse-brief-hf-chat-tracked"
    defaults = load_defaults(made)
    both = load_profile(made, "terse-brief-hf-chat-tracked", defaults).track
    terse_gguf = "local/vectors/terse-hf-chat.gguf"
    assert [(t.file, t.layers) for t in both] == [
        (GGUF, [first["block"]]),
        (terse_gguf, [second["block"]]),
    ]
    assert again == (
        f"brief-hf-chat-tracked can't be copied into a tracked profile: it tracks {GGUF} already."
    )


# --- refused before the model loads: nothing changes -----------------------------------------


def two_made(root: Path) -> None:
    for suffix in (".gguf", ".json"):
        other = (root / GGUF.replace("hf-chat", "hf-other")).with_suffix(suffix)
        shutil.copy((root / GGUF).with_suffix(suffix), other)


def taken(root: Path) -> None:
    (root / "local" / "profiles").mkdir(parents=True)
    (root / TRACKED).write_text(HF_CHAT.format(extra=""), "utf-8")


def pairs_text(root: Path, change: Any) -> None:
    """The make record's pairs text, changed: the try reads its setup from the record."""
    record = json.loads((root / RECORD).read_text("utf-8"))
    record["pairs"]["text"] = change(record["pairs"]["text"])
    (root / RECORD).write_text(json.dumps(record), "utf-8")


def message_only(root: Path) -> None:
    sunny = '[[pair]]\nmessage = { positive = "A sunny day!", negative = "A grey day." }\n'
    moods = 'description = "Two moods."\nauthor = "me"\n' + sunny + sunny.replace("day", "dawn")
    pairs_text(root, lambda text: moods)


def among(root: Path) -> None:
    pairs_text(root, lambda text: text.replace("Boil an egg?", tracking.MESSAGES[1][2]))


def gone(root: Path) -> None:
    (root / GGUF).unlink()


def unreadable(root: Path) -> None:
    (root / RECORD).unlink()
    (root / RECORD).mkdir()


def make_record(change: Any) -> Any:
    """A change to the make record's fields, which /track reads as a file Clarity didn't
    write: refused in words before the model loads."""

    def edit(root: Path) -> None:
        record = json.loads((root / RECORD).read_text("utf-8"))
        change(record)
        (root / RECORD).write_text(json.dumps(record), "utf-8")

    return edit


def side_only(record: dict[str, Any]) -> None:
    record["prompts"] = [p for p in record["prompts"] if p["side"] == "negative"]


def too_long(record: dict[str, Any]) -> None:
    record["prompts"][1]["ids"] = record["prompts"][1]["ids"][:1] * 9000  # past server.toml's


READOUT = "its readout's blocks aren't each a block number and a gap"
PROMPTS = "its prompts aren't each a pair number, a side and a list of token IDs"


def can_t_use(reason: str) -> str:
    return f"{RECORD} isn't a make record Clarity can use: {reason}."


def none_usable(reason: str) -> str:
    return (
        f"No vector named brief was made on tiny that Clarity can use: {reason}. Make one "
        "with /steer, then run this again."
    )


def can_t_be_tried(root: Path, reason: str) -> str:
    return (
        f"{reason} Nothing is tracked. To read it anyway, add this to a Transformers profile; "
        f"its readings will say they weren't tried:{table(root, 2).rstrip()}"
    )


def steered_by(file: str) -> Any:
    """hf-steered: hf-chat steered by `file`, pinned to the made vector's bytes, which
    isn't there. /track checks a target's vectors before the model loads, as a chat start
    does, so the try never runs for a profile that can't open."""

    def write(root: Path) -> None:
        text = HF_CHAT.format(extra="ctx_size = 256") + (
            f'steering_scale = 1.0\n\n[steering]\nfile = "{file}"\nsha256 = "{digest(root)}"\n'
            "layers = [2]\n"
        )
        (root / "profiles" / "hf-steered.toml").write_text(text, "utf-8", newline="\n")

    return write


def tracking_gone(root: Path) -> None:
    """hf-tracked: hf-chat tracking a vector that isn't there."""
    text = HF_CHAT.format(extra="ctx_size = 256") + (
        f'\n[[track]]\nfile = "local/vectors/other.gguf"\nsha256 = "{"a" * 64}"\nlayers = [2]\n'
    )
    (root / "profiles" / "hf-tracked.toml").write_text(text, "utf-8", newline="\n")


def tracking_flat(root: Path) -> None:
    """hf-flat: hf-chat tracking a vector whose direction at block 2 is all zeros."""
    from tests.test_track_profile import digest as pinned
    from tests.test_track_profile import flat_vector

    flat = flat_vector(root)
    text = HF_CHAT.format(extra="ctx_size = 256") + (
        f'\n[[track]]\nfile = "{flat}"\nsha256 = "{pinned(root, flat)}"\nlayers = [2]\n'
    )
    (root / "profiles" / "hf-flat.toml").write_text(text, "utf-8", newline="\n")


def only_twin_tracked(root: Path) -> None:
    """hf-chat, the one Transformers profile that reads chat's prompt, with a [[track]]
    table: it is still the profile to track."""
    path = root / "profiles" / "hf-chat.toml"
    table = f'\n[[track]]\nfile = "{GGUF}"\nsha256 = "{digest(root)}"\nlayers = [2]\n'
    path.write_text(path.read_text("utf-8") + table, "utf-8", newline="\n")


def tracked_copy(root: Path) -> None:
    """local/profiles/calm-hf-chat-tracked.toml: hf-chat with a [[track]] table, as /track
    writes it. It reads hf-chat's prompt, but it copies hf-chat; it isn't a second maker."""
    text = HF_CHAT.format(extra="ctx_size = 256") + (
        f'\n[[track]]\nfile = "{GGUF}"\nsha256 = "{digest(root)}"\nlayers = [2]\n'
    )
    folder = root / "local" / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "calm-hf-chat-tracked.toml").write_text(text, "utf-8", newline="\n")


def other_width(root: Path) -> None:
    """The made vector replaced by one 5 wide, its record pinned to it: the tiny Llama is
    8 wide."""
    from clarity_chat import steering

    data = steering.encode({1: np.ones(5, np.float32), 2: np.ones(5, np.float32)}, "llama")
    (root / GGUF).write_bytes(data)
    make_record(lambda r: r["vector"].update(sha256=hashlib.sha256(data).hexdigest()))(root)


def flat_made(root: Path) -> None:
    """The made vector replaced by one whose direction at block 2 is all zeros, its record
    pinned to it: there's nothing to read along there."""
    from clarity_chat import steering

    data = steering.encode({1: np.ones(8, np.float32), 2: np.zeros(8, np.float32)}, "llama")
    (root / GGUF).write_bytes(data)
    make_record(lambda r: r["vector"].update(sha256=hashlib.sha256(data).hexdigest()))(root)


REFUSALS: dict[str, tuple[str, Any, Any]] = {
    "a steered target whose vector is gone": (
        "brief hf-steered",
        steered_by("local/vectors/other.gguf"),
        lambda root: (
            "hf-steered's [steering] table reads local/vectors/other.gguf, which doesn't exist. "
            "Put the file back, or take the [steering] table and its steering_scale out of "
            f"{root / 'profiles/hf-steered.toml'} to chat unsteered."
        ),
    ),
    "a tracked target whose vector is gone": (
        "brief hf-tracked",
        tracking_gone,
        lambda root: (
            "hf-tracked's [[track]] table reads local/vectors/other.gguf, which doesn't exist. "
            f"Put the file back, or take the table out of {root / 'profiles/hf-tracked.toml'} "
            "to chat without tracking it."
        ),
    ),
    "a tracked target with a direction of zeros": (
        "brief hf-flat",
        tracking_flat,
        "local/vectors/flat.gguf: direction.2 is all zeros, so there's no direction to read along.",
    ),
    "a vector of another width": (
        "brief hf-chat",
        other_width,
        lambda root: f"{root / GGUF} has width 5; this model's hidden size is 8.",
    ),
    "a made vector with a direction of zeros": (
        "brief hf-chat",
        flat_made,
        f"{GGUF}: direction.2 is all zeros, so there's no direction to read along.",
    ),
    "no arguments": ("", None, "Usage: /track NAME TARGET"),
    "one word": ("brief", None, "Usage: /track NAME TARGET"),
    "one word more": ("brief hf-chat more", None, "Usage: /track NAME TARGET"),
    "a name with a slash": ("../brief hf-chat", None, NAME_RULE),
    "a profile path": (
        "brief profiles/hf-chat",
        None,
        "/track takes a profile name from profiles/ or local/profiles/, not a path.",
    ),
    "no such profile": (
        "brief nothere",
        None,
        "Profile 'nothere' not found in profiles/ or local/profiles/.",
    ),
    "a text-mode profile": (
        "brief text",
        None,
        "text is in text mode; /track tries a vector on a chat-mode profile.",
    ),
    "a llama.cpp profile": (
        "brief chat",
        None,
        "chat runs on llama.cpp, which can't be tracked. Track hf-chat, the Transformers "
        "profile that reads the same prompt.",
    ),
    "a llama.cpp profile after a /track": (
        "brief chat",
        tracked_copy,
        "chat runs on llama.cpp, which can't be tracked. Track hf-chat, the Transformers "
        "profile that reads the same prompt.",
    ),
    "a llama.cpp profile whose only twin is tracked": (
        "brief chat",
        only_twin_tracked,
        "chat runs on llama.cpp, which can't be tracked. Track hf-chat, the Transformers "
        "profile that reads the same prompt.",
    ),
    "no vector": (
        "terse hf-chat",
        None,
        "No vector named terse was made on tiny. Make one with /steer, then run this again.",
    ),
    "the vector gone": (
        "brief hf-chat",
        gone,
        none_usable(
            f"{RECORD} says it was made from these pairs on this model, but {GGUF} isn't there"
        ),
    ),
    "its record unreadable": (
        "brief hf-chat",
        unreadable,
        none_usable(f"{RECORD} isn't a regular file"),
    ),
    "two vectors": (
        "brief hf-chat",
        two_made,
        f"2 vectors were made from brief on tiny: {GGUF} and "
        "local/vectors/brief-hf-other.gguf. Clarity needs exactly one, so move the others out "
        "of local/vectors/.",
    ),
    "the profile exists": (
        "brief hf-chat",
        taken,
        f"{TRACKED} exists. Choose another name: one click never replaces a file.",
    ),
    "no system pair": (
        "brief hf-chat",
        message_only,
        lambda root: can_t_be_tried(root, tracking.NO_SETUP),
    ),
    "a make record with no vector": (
        "brief hf-chat",
        make_record(lambda r: r.pop("vector")),
        can_t_use("its vector's sha256 isn't text"),
    ),
    "pairs text that isn't text": (
        "brief hf-chat",
        make_record(lambda r: r["pairs"].update(text=5)),
        can_t_use("its pairs' file, sha256 and text aren't all text"),
    ),
    "prompts that aren't prompts": (
        "brief hf-chat",
        make_record(lambda r: r.update(prompts=[1, 2])),
        can_t_use(PROMPTS),
    ),
    "a token ID that isn't a number": (
        "brief hf-chat",
        make_record(lambda r: r["prompts"][0]["ids"].append("7")),
        can_t_use(PROMPTS),
    ),
    "a prompt with no pair number": (
        "brief hf-chat",
        make_record(lambda r: r["prompts"][0].pop("pair")),
        can_t_use(PROMPTS),
    ),
    "no positive prompts": (
        "brief hf-chat",
        make_record(side_only),
        can_t_use("it has no positive prompts"),
    ),
    "a token ID past the vocabulary": (
        "brief hf-chat",
        make_record(lambda r: r["prompts"][0]["ids"].append(10**6)),
        can_t_use("prompt 1 has token ID 1000000, which this model's tokenizer doesn't have"),
    ),
    "a block with no gap": (
        "brief hf-chat",
        make_record(lambda r: r["readout"]["blocks"].pop(0)),
        can_t_use("it has no finite gap for block 1"),
    ),
    "a gap that isn't finite": (
        "brief hf-chat",
        make_record(lambda r: r["readout"]["blocks"][1].update(gap=float("nan"))),
        can_t_use("it has no finite gap for block 2"),
    ),
    "a readout row with no gap": (
        "brief hf-chat",
        make_record(lambda r: r["readout"]["blocks"].append({"block": 99})),
        can_t_use(READOUT),
    ),
    "a readout row that isn't a row": (
        "brief hf-chat",
        make_record(lambda r: r["readout"]["blocks"].append("x")),
        can_t_use(READOUT),
    ),
    "a readout that isn't a list": (
        "brief hf-chat",
        make_record(lambda r: r["readout"].update(blocks=5)),
        can_t_use(READOUT),
    ),
    "a readout block that isn't a number": (
        "brief hf-chat",
        make_record(lambda r: r["readout"]["blocks"][0].update(block=[1])),
        can_t_use(READOUT),
    ),
    "a prompt with no token IDs": (
        "brief hf-chat",
        make_record(lambda r: r["prompts"][1].update(ids=[])),
        can_t_use("prompt 2 has no token IDs"),
    ),
    "a message among the pairs' own": (
        "brief hf-chat",
        among,
        lambda root: can_t_be_tried(root, "Message 11 of the try is among these pairs' own."),
    ),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_refused_track_changes_nothing(made, chat_tokenizer, case):
    args, change, said = REFUSALS[case]
    if change is not None:
        change(made)
    c, server = mixed(made, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before = chat_state(c, server)
        assert refused(c, args) == (said(made) if callable(said) else said)
        assert chat_state(c, server) == before
    finally:
        c.session.close()
    if case != "the profile exists":
        assert nothing_written(made)


def test_a_make_record_s_prompt_past_the_context_is_refused_before_the_model_loads(
    made, chat_tokenizer
):
    make_record(too_long)(made)
    n = len(json.loads((made / RECORD).read_text("utf-8"))["prompts"][1]["ids"])
    c, server = mixed(made, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        before = chat_state(c, server)
        said = refused(c, "brief hf-chat")
        assert chat_state(c, server) == before
    finally:
        c.session.close()
    # an honest record made at a larger context: the record is fine, the profile's too small
    found = re.fullmatch(
        rf"Pair 1's negative prompt in {RECORD} is {n} tokens, more than hf-chat's context "
        r"size, (\d+)\. Raise ctx_size in hf-chat\.",
        said,
    )
    assert found and int(found[1]) < n, said
    assert nothing_written(made)


def test_the_untried_table_names_the_block_steer_steers_on_an_odd_block_count(
    project, chat_tokenizer
):
    import torch
    import transformers

    weights = project / "models" / "tiny-hf"
    config = transformers.LlamaConfig.from_pretrained(weights)
    config.num_hidden_layers = 5  # a make reads blocks 1 to 4
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).save_pretrained(weights)
    test_vector_make.made(project, chat_tokenizer)
    message_only(project)  # no system pair: the try can't run, so /track shows the table
    c, _ = mixed(project, chat_tokenizer)
    try:
        said = refused(c, "brief hf-chat")
    finally:
        c.session.close()
    # /steer, and the make's own snippet, steer block 5 // 2
    assert said == can_t_be_tried(project, tracking.NO_SETUP)


def test_a_new_message_s_prompt_past_the_context_is_refused_before_the_model_loads(
    made, chat_tokenizer
):
    """The make record's prompts fit in 16 tokens; the try's new messages don't. They're
    Clarity's own, so the refusal names them, not a pair."""

    def short(record: dict[str, Any]) -> None:
        for p in record["prompts"]:
            p["ids"] = p["ids"][:2]

    make_record(short)(made)
    (made / "profiles" / "hf-chat.toml").write_text(
        HF_CHAT.format(extra="ctx_size = 16"), encoding="utf-8", newline="\n"
    )
    c, server = mixed(made, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        before = chat_state(c, server)
        said = refused(c, "brief hf-chat")
        assert chat_state(c, server) == before
    finally:
        c.session.close()
    assert re.fullmatch(
        r"The try's new message 1 of 16, under the positive side of the first system pair whose "
        r"sides differ, is \d+ tokens, more than hf-chat's context size, 16\. Raise ctx_size in "
        r"hf-chat\.",
        said,
    ), said
    assert nothing_written(made)


@pytest.mark.parametrize("kind", ["a folder", "a link"])
def test_a_try_s_record_that_isn_t_a_plain_file_is_refused_before_the_model_loads(
    made, chat_tokenizer, tmp_path_factory, kind
):
    """A folder there ended the session after the whole try, and its numbers were lost."""
    if kind == "a folder":
        (made / TRIED).mkdir()
    else:
        outside = tmp_path_factory.mktemp("elsewhere") / "tried.json"
        outside.write_text("{}", "utf-8")
        try:
            (made / TRIED).symlink_to(outside)
        except OSError:
            pytest.skip("this system can't make a symbolic link")
    c, server = mixed(made, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        before = chat_state(c, server)
        said = refused(c, "brief hf-chat")
        assert chat_state(c, server) == before
    finally:
        c.session.close()
    assert said == f"{TRIED} is a link or isn't a plain file, so Clarity doesn't replace it."
    assert not (made / TRACKED).exists()


def test_a_try_s_record_isn_t_written_through_a_linked_folder(tmp_path):
    root, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (root / "local").mkdir(parents=True)
    elsewhere.mkdir()
    try:
        (root / "local" / "vectors").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this system can't make a symbolic link")
    with pytest.raises(Exception) as e:
        tracking.write_try(root, "local/vectors/a.gguf", {"made": "up"})
    assert e.type is ConfigError, e.exconly()
    assert (
        str(e.value) == "local/vectors is a link or isn't a folder, so Clarity doesn't write there."
    )
    assert list(elsewhere.iterdir()) == []


def test_a_try_s_record_that_can_t_be_written_is_refused_in_words(tmp_path, monkeypatch):
    (tmp_path / "local" / "vectors").mkdir(parents=True)

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tracking, "write_text_atomic", full)
    with pytest.raises(Exception) as e:
        tracking.write_try(tmp_path, "local/vectors/a.gguf", {"made": "up"})
    assert e.type is ConfigError, e.exconly()
    assert str(e.value) == "Can't write local/vectors/a.held-out.json: No space left on device."


def test_what_the_try_found_is_said_before_a_write_that_fails(made, chat_tokenizer, monkeypatch):
    """A try's record that can't be written doesn't lose what the try found."""
    verdict = {"block": 2, "picked": True, "passed": True}
    monkeypatch.setattr(tracking, "try_vector", tried(PASSED, verdict))

    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(tracking, "write_text_atomic", full)
    c, _ = mixed(made, chat_tokenizer)
    events: list[dict[str, Any]] = []
    try:
        said = refused(c, "brief hf-chat", events.append)
    finally:
        c.session.close()
    assert said == f"Can't write {TRIED}: No space left on device."
    notices = [e["text"] for e in events if e["event"] == "notice"]
    assert notices[-1] == tracking.outcome({"blocks": PASSED, "verdict": verdict})


def test_pairs_that_read_differently_now_stop_after_the_model_loads(made, chat_tokenizer):
    record = json.loads((made / RECORD).read_text("utf-8"))
    record["readout"]["blocks"][1]["gap"] *= 1.01  # as if made on another model
    (made / RECORD).write_text(json.dumps(record), "utf-8")
    c, _ = mixed(made, chat_tokenizer)
    try:
        said = refused(c, "brief hf-chat")
    finally:
        c.session.close()
    assert said.startswith("These pairs read differently than when the vector was made (block 2")
    assert said.endswith("Nothing is tracked.")
    assert nothing_written(made)


def test_a_profile_that_appears_during_the_try_is_left_and_the_record_named(made, chat_tokenizer):
    def appear(event: dict[str, Any]) -> None:
        if event == {"event": "track", "step": "profile"}:
            (made / TRACKED).parent.mkdir(parents=True, exist_ok=True)
            (made / TRACKED).write_text("# made up\n", "utf-8")

    c, _ = mixed(made, chat_tokenizer)
    try:
        said = refused(c, "brief hf-chat", appear)
    finally:
        c.session.close()
    assert said == (
        f"Didn't write the profile: {TRACKED} appeared while the vector was tried. The try's "
        f"record is {TRIED}."
    )
    assert (made / TRACKED).read_text("utf-8") == "# made up\n"


# --- a stop at each step ---------------------------------------------------------------------


def stop_at(c: Commands, kind: str, step: str | None = None) -> Any:
    def emit(event: dict[str, Any]) -> None:
        if event["event"] == kind and event.get("step", step) == step:
            if c.cancel_event is not None and not c.cancel_event.is_set():
                c.run("cancel", "", quiet)

    return emit


STOPS = {
    "check": (("track", "check"), NOTHING_TRACKED, True),
    "held_out, before the model": (("track", "held_out"), NOTHING_TRACKED, True),
    "held_out, reading": (("making", None), NOTHING_TRACKED, False),
    "profile": (
        ("track", "profile"),
        f"Stopped before the profile was written: nothing is tracked. The try's record is {TRIED}.",
        False,
    ),
    "open": (
        ("track", "open"),
        f"Stopped before the chat opened: {TRACKED} is written; choose it in the picker to "
        "open it.",
        False,
    ),
}


@pytest.mark.parametrize("case", list(STOPS))
def test_a_stop_at_each_step_says_what_is_kept(made, chat_tokenizer, case):
    (kind, step), said, chat_kept = STOPS[case]
    c, _ = mixed(made, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        chat = c.session.conversation
        assert refused(c, "brief hf-chat", stop_at(c, kind, step)) == said
        assert (c.session.conversation is chat) == chat_kept
    finally:
        c.session.close()
    written = [(made / TRIED).exists(), (made / TRACKED).exists()]
    assert written == {"profile": [True, False], "open": [True, True]}.get(case, [False, False])


def test_a_stop_kept_while_it_waited_its_turn_loads_nothing(made, chat_tokenizer):
    c, server = mixed(made, chat_tokenizer)
    kept = threading.Event()
    kept.set()
    try:
        with pytest.raises(ConfigError) as e:
            c.run("track", "brief hf-chat", quiet, cancel=kept)
    finally:
        c.session.close()
    assert str(e.value) == NOTHING_TRACKED
    assert nothing_written(made)
