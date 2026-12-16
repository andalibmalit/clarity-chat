"""Resume: a conversation rebuilt from its log continues as it was logged."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from clarity_chat.cli import ChatLoop
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_meaning import raised

GOLDEN = Path(__file__).parent / "fixtures" / "golden" / "v0.1.0.jsonl"


@pytest.fixture
def new_session(fetched_root, tiny_tokenizer):
    def make(replies=None):
        backend = FakeBackend(replies, tokenizer=tiny_tokenizer)
        session = Session(
            fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer
        )
        return session, backend

    return make


def kinds(path, kind):
    return [r for r in read_records(path) if r["type"] == kind]


def test_a_resumed_chat_continues_where_it_was(new_session):
    session, _ = new_session([" one", " two", " three"])
    session.new_conversation("text")
    first = session.say("a")
    session.say("b")
    session.regen()
    session.set_setting("temperature", "0.9")
    session.undo()  # back to the reply to "a"
    path = session.conversation.log.path
    before = path.read_bytes()

    resumed, backend = new_session([" four"])
    record = resumed.resume(path)
    conversation = resumed.conversation
    assert path.read_bytes().startswith(before)  # appended to the same log
    assert conversation.conversation_id == session.conversation.conversation_id
    assert conversation.head == record["head"] == first.turn.turn_id
    assert conversation.turns.keys() == session.conversation.turns.keys()
    assert conversation.chat_settings == record["chat_settings"] == {"temperature": 0.9}
    assert conversation.last_call["call_id"] == first.record["call_id"]
    assert record["head_guessed"] is False and record["profile_file"] == "same"
    assert record["render"] == {"call_id": first.record["call_id"], "identical": True}
    assert record["ctx_size"] == {"value": 8192, "origin": "log"}
    nxt = resumed.say("c")
    assert nxt.turn.parent_id is not None
    assert conversation.turns[nxt.turn.parent_id].parent_id == first.turn.turn_id
    assert nxt.record["settings"]["temperature"] == {"value": 0.9, "origin": "chat"}
    assert backend.ctx_sizes == [8192]


def test_a_resume_after_a_reworded_description_says_the_profile_s_file_changed(
    new_session, fetched_root
):
    """A profile whose description alone was reworded since the chat started still counts as
    changed: the resume says so, though no setting differs."""
    from clarity_chat.resume import what_differs

    profile = fetched_root / "profiles" / "text.toml"
    text = profile.read_text(encoding="utf-8")
    profile.write_text('description = "Made up."\n' + text, encoding="utf-8")
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path
    profile.write_text('description = "Made up, reworded."\n' + text, encoding="utf-8")
    resumed, _ = new_session([" two"])
    record = resumed.resume(path)
    assert record["profile_file"] == "changed"
    assert record["settings_differ_today"] == []
    said = [item["text"] for item in what_differs(record)]
    assert "The profile's file has changed since; this chat uses the profile as logged." in said


def test_resume_uses_the_logged_profile_and_settings_not_todays(new_session, fetched_root):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path
    profile = fetched_root / "profiles" / "text.toml"
    profile.write_text(
        profile.read_text(encoding="utf-8").replace("temperature = 0.6", "temperature = 0.7"),
        encoding="utf-8",
    )
    resumed, _ = new_session([" two"])
    record = resumed.resume(path)
    assert record["profile_file"] == "changed"
    assert record["settings_differ_today"] == [
        {
            "name": "temperature",
            "logged": {"value": 0.6, "origin": "profile"},
            "today": {"value": 0.7, "origin": "profile"},
        }
    ]
    assert resumed.say("b").record["settings"]["temperature"]["value"] == 0.6


def test_an_old_chat_whose_seed_was_random_by_default_shows_the_new_default(
    new_session, fetched_root
):
    """Before v0.2.3 the default seed was "random"; a chat made then resumes on its own."""
    (fetched_root / "profiles" / "noseed.toml").write_text(
        'backend = "llama.cpp"\nmodel = "tiny"\nmode = "text"\nuser_name = "U"\n'
        'assistant_name = "A"\n',
        encoding="utf-8",
    )
    defaults = fetched_root / "defaults.toml"
    today = defaults.read_text(encoding="utf-8")
    defaults.write_text(today.replace("seed = 42 ", 'seed = "random" '), encoding="utf-8")
    session, _ = new_session([" one"])
    session.new_conversation("noseed")
    assert session.say("a").record["seed_drawn"] is True
    defaults.write_text(today, encoding="utf-8")
    resumed, _ = new_session([" two"])
    record = resumed.resume(session.conversation.log.path)
    assert {
        "name": "seed",
        "logged": {"value": "random", "origin": "default"},
        "today": {"value": 42, "origin": "default"},
    } in record["settings_differ_today"]


def test_a_message_whose_call_never_finished_resumes_before_it(new_session):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    first = session.say("a")
    session.conversation.add_turn("user", "user", "lost", first.turn.turn_id)  # then a crash
    resumed, _ = new_session()
    assert resumed.resume(session.conversation.log.path)["head"] == first.turn.turn_id


def test_a_changed_rendering_is_shown_and_checked_again_on_switch(new_session, tmp_path):
    session, _ = new_session([" one", " two"])
    session.new_conversation("text")
    first = session.say("a")
    second = session.say("b")
    path = session.conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:  # as if the template had rendered "b" differently back then
        if row.get("call_id") == second.record["call_id"] and row["type"] == "call":
            row["prompt_ids"] = row["prompt_ids"][:-1]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    resumed, _ = new_session()
    render = resumed.resume(path)["render"]
    assert render["identical"] is False and render["n_ids"]["now"] == render["n_ids"]["logged"] + 1
    _, render = resumed.switch(first.turn.turn_id)  # the newest reply on that branch: " two"
    assert render["identical"] is False
    assert kinds(path, "head")[-1]["render"] == render  # logged, too
    resumed.undo()
    assert resumed.switch(first.turn.parent_id)[1]["call_id"] == second.record["call_id"]


def test_a_batch_runs_calls_file_is_refused(new_session, tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text('{"schema_version": 1, "type": "run", "time": "t"}\n', encoding="utf-8")
    session, _ = new_session()
    with pytest.raises(ConfigError, match="A batch run's calls.jsonl can't be resumed"):
        session.resume(path)


def test_the_v0_1_0_golden_log_resumes(new_session, tmp_path):
    path = Path(shutil.copy(GOLDEN, tmp_path / GOLDEN.name))
    session, _ = new_session([" Sure."])
    record = session.resume(path)
    assert record["head_guessed"] is True
    # The log ends with a failed call on "Are you there?": it continues before that message.
    assert record["head"] == "turn-04fa9a616f6a"
    assert record["unanswered"] == {"turn_id": "turn-5240b0f5bec7", "text": "Are you there?"}
    # Logged at /project/profiles/text.toml; this project's "text" profile has the same text.
    assert record["profile_file"] == "same"
    assert record["render"] == {"call_id": "call-78a5a5886108", "identical": True}
    assert session.say("Still there?").turn.text == " Sure."
    assert kinds(path, "resume")[0]["compared_with_call"] == "call-78a5a5886108"


def test_a_v0_1_0_head_is_a_guess_only_until_a_newer_clarity_moves_it(new_session, tmp_path):
    path = Path(shutil.copy(GOLDEN, tmp_path / GOLDEN.name))
    session, _ = new_session()
    session.resume(path)
    session.close()
    session, _ = new_session([" Sure."])
    assert session.resume(path)["head_guessed"] is True  # resumed, but nothing moved the head
    session.say("Still there?")  # logs turn records: the head is exact from here
    session.close()
    session, _ = new_session()
    assert session.resume(path)["head_guessed"] is False


def test_the_terminal_resumes_and_says_what_differs(new_session, fetched_root, tmp_path):
    path = Path(shutil.copy(GOLDEN, tmp_path / GOLDEN.name))
    session, _ = new_session()
    output: list[str] = []
    ChatLoop(session, "", read=lambda d: "", write=output.append, resume=str(path)).start()
    text = "".join(output)
    assert "Resumed 20261110-154328-2b2bb5 with profile text" in text
    assert "This log is from v0.1.0" in text
    assert (
        "Your last message got no reply (its call failed or was cut off): 'Are you there?'" in text
    )
    assert "Changed since its last call (call-78a5a5886108)" in text
    assert "renders to the same token IDs today" in text


def test_resume_takes_a_conversation_id_from_the_chat_list(new_session):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    conversation_id = session.conversation.conversation_id
    resumed, _ = new_session()
    assert resumed.log_for(conversation_id) == session.conversation.log.path
    assert resumed.resume(resumed.log_for(conversation_id))["conversation_id"] == conversation_id


def test_resume_checks_restored_set_values(new_session):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    session.conversation.log.append(
        {"type": "settings", "conversation_id": "c", "name": "top_k", "value": -1,
         "chat_settings": {"top_k": -1}}
    )  # fmt: skip
    resumed, backend = new_session()
    with pytest.raises(ConfigError, match="top_k must be"):
        resumed.resume(session.conversation.log.path)
    assert backend.ctx_sizes == []  # refused before any model started


def test_a_log_that_cant_be_rebuilt_leaves_the_running_chat_alone(new_session, tmp_path):
    session, backend = new_session([" one", " two"])
    session.new_conversation("text")
    session.say("a")
    running = session.conversation
    other, _ = new_session([" x"])
    other.new_conversation("text")
    other.say("b")
    path = other.conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            del row["settings"]["seed"]  # a log Clarity didn't write
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        session.resume(path)
    # One honest sentence, as for every read.
    assert str(refused.value) == (
        f"Can't read the records of {path} (KeyError: 'seed'). A log another program wrote "
        "or edited can cause this; if not, it's a bug in Clarity."
    )
    assert session.conversation is running and backend.ctx_sizes == [8192]  # not restarted


def test_resume_lists_what_it_takes_from_today(new_session, fetched_root):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    del rows[0]["settings"]["repeat_last_n"]  # as if the setting were added after this log
    rows[0]["model"]["tokenizer_revision"] = "f" * 40  # as if models.toml changed since
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    resumed, _ = new_session()
    record = resumed.resume(path)
    assert {
        "name": "repeat_last_n",
        "logged": None,
        "today": {"value": 64, "origin": "default"},
    } in record["settings_differ_today"]
    assert [d["path"] for d in record["model_entry"]] == ["tokenizer_revision"]
    assert record["not_recorded"] is not None


def test_a_resume_that_fails_late_leaves_the_running_chat_on_its_model(new_session, tmp_path):
    import os

    session, backend = new_session([" one", " two"])
    session.new_conversation("text")
    session.say("a")
    running = session.conversation
    other, _ = new_session([" x"])
    other.new_conversation("text")
    other.say("b")
    path = other.conversation.log.path
    original = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in original.splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["n_ctx"] = 4096  # another size, so a restart would show
            del row["prompt_ids"]  # found only when the prompt is checked
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ConfigError):
        session.resume(path)
    assert session.conversation is running and backend.ctx_sizes == [8192]
    path.write_text(original, encoding="utf-8")
    os.chmod(path, 0o444)  # a log you can't write to
    try:
        with pytest.raises(ConfigError, match="can't write"):
            session.resume(path)
    finally:
        os.chmod(path, 0o644)
    assert session.conversation is running and backend.ctx_sizes == [8192]


def test_after_a_failed_message_resume_shows_the_same_call_as_the_live_chat(new_session):
    from clarity_chat.backends import BackendError

    session, backend = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    backend.fail_with = "server gone"
    with pytest.raises(BackendError):
        session.say("c")
    live = session.conversation.last_call["call_id"]
    resumed, _ = new_session()
    resumed.resume(session.conversation.log.path)
    assert resumed.conversation.last_call["call_id"] == live


def test_resume_shows_the_conversations_warnings(new_session, fetched_root):
    from clarity_chat.commands import Commands

    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    resumed, backend = new_session()
    backend.start_warnings = []
    resumed.prepare = lambda name, logged=None, recheck=False, _p=resumed.prepare, **kw: (
        _with_unread(_p(name, logged, recheck, **kw))
    )
    result = Commands(resumed).run("resume", session.conversation.log.path.stem, lambda e: None)
    assert any("never reads template_kwargs" in w for w in result["warnings"])


def _with_unread(prepared):
    prepared.unread_kwargs = ["made_up_kwarg"]
    return prepared


def test_resume_refuses_logprobs_on_a_llama_cpp_conversation(new_session):
    """A hand-edited log can't make a llama.cpp chat claim logprobs it never records: on
    llama.cpp the setting would be ignored silently."""
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    session.conversation.log.append(
        {"type": "settings", "conversation_id": "c", "name": "logprobs", "value": 5,
         "chat_settings": {"logprobs": 5}}
    )  # fmt: skip
    resumed, backend = new_session()
    with pytest.raises(ConfigError, match="on the Transformers backend only"):
        resumed.resume(session.conversation.log.path)
    assert backend.ctx_sizes == []


def test_a_logged_profile_path_outside_the_project_isnt_read(new_session, fetched_root, tmp_path):
    """A log is untrusted: its profile path mustn't make resume read a file elsewhere."""
    session, _ = new_session([" Hello!"])
    session.new_conversation("text")
    session.say("Hi")
    assert session.conversation is not None
    log = session.conversation.log.path
    outside = tmp_path.parent / f"{tmp_path.name}-outside.toml"
    outside.write_text("not = 'a profile Clarity should open'\n", encoding="utf-8")
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    rows[0]["profile"]["path"] = outside.as_posix()
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    resumed, _ = new_session([" Again."])
    record = resumed.resume(log)
    assert record["profile_file"] == "outside the project folder"


def test_a_resumed_call_records_the_logged_recommended_values_after_a_failed_start(
    new_session, fetched_root
):
    """The only call before resuming failed, so no completed call holds `recommended`."""
    from clarity_chat.models import read_lock, write_lock_entry

    text = (fetched_root / "profiles" / "text.toml").read_text(encoding="utf-8")
    (fetched_root / "profiles" / "rec.toml").write_text(
        "use_recommended = true\n" + text, encoding="utf-8"
    )
    session, backend = new_session([" Hello!"])
    session.new_conversation("rec")
    backend.fail_with = "server gone"
    with pytest.raises(Exception, match="server gone"):
        session.say("Hi")
    assert session.conversation is not None
    log = session.conversation.log.path
    logged = next(r for r in read_records(log) if r["type"] == "call")["recommended"]
    entry = read_lock(fetched_root)["models"]["tiny"]
    entry["recommended"] = {**entry["recommended"], "values": {"temperature": 0.1}}
    write_lock_entry(fetched_root, "tiny", entry)  # a later fetch changed it
    resumed, _ = new_session([" Again."])
    resumed.resume(log)
    assert resumed.say("Hi again").record["recommended"] == logged


def recommended_chat(new_session, fetched_root, said=True):
    """A chat on a use_recommended profile whose model recommends min_p 0.07, then the
    lock's recommended record gone (a hand edit, or a lock from before the key). `said`:
    the chat made a call, which logged the recommended values."""
    from clarity_chat.models import read_lock, write_lock_entry

    text = (fetched_root / "profiles" / "text.toml").read_text(encoding="utf-8")
    (fetched_root / "profiles" / "rec.toml").write_text(
        "use_recommended = true\n" + text, encoding="utf-8"
    )
    entry = read_lock(fetched_root)["models"]["tiny"]
    entry["recommended"] = {**entry["recommended"], "values": {"min_p": 0.07}}
    write_lock_entry(fetched_root, "tiny", entry)
    session, _ = new_session([" Hello!"])
    session.new_conversation("rec")
    if said:
        session.say("Hi")
    assert session.conversation is not None
    log = session.conversation.log.path
    session.close()
    del entry["recommended"]
    write_lock_entry(fetched_root, "tiny", entry)
    return log


def test_a_resume_keeps_the_recommended_values_its_chat_logged(new_session, fetched_root):
    log = recommended_chat(new_session, fetched_root)
    resumed, _ = new_session([" Again."])
    try:
        resumed.resume(log)
    except ConfigError as e:
        pytest.fail(f"the resume was refused: {e}")
    settings = resumed.say("Hi again").record["settings"]
    assert settings["min_p"] == {"value": 0.07, "origin": "model"}


def test_a_resume_of_a_chat_with_no_call_needs_the_recommended_values(new_session, fetched_root):
    """Only a call logs the recommended values. Without one, the next call's record would
    have nothing to name where its settings came from, so the resume is refused, as a new
    chat is."""
    from clarity_chat.profiles import fetch_hint

    log = recommended_chat(new_session, fetched_root, said=False)
    resumed, _ = new_session([" Again."])
    refused = raised(lambda: resumed.resume(log))
    assert isinstance(refused, ConfigError), f"not refused: {refused!r}"
    assert str(refused) == (
        f"local/models.lock has no recommended settings for tiny. {fetch_hint('tiny')}"
    )


def test_a_resume_needs_the_recommended_values_only_for_a_setting_it_didn_t_log(
    new_session, fetched_root
):
    """A setting added since the chat was logged comes from the model's recommended values
    on a use_recommended profile, so with none in the lock the resume is refused."""
    from clarity_chat.profiles import fetch_hint

    log = recommended_chat(new_session, fetched_root)
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for record in records:
        if record["type"] == "conversation":
            del record["settings"]["min_p"]
            del record["settings"]["repeat_penalty"]
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    resumed, _ = new_session([" Again."])
    with pytest.raises(ConfigError) as refused:
        resumed.resume(log)
    assert str(refused.value) == (
        "local/models.lock has no recommended settings for tiny, and this chat's log has no "
        f"value for min_p and repeat_penalty. {fetch_hint('tiny')}"
    )


def without_logged(log: Path, *names: str) -> None:
    """The chat's log, as if it had been logged before these settings were added."""
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for record in records:
        if record["type"] == "conversation":
            for name in names:
                del record["settings"][name]
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_the_resume_s_refusal_names_only_settings_a_model_recommends(new_session, fetched_root):
    """generation_config.json gives only five settings, so the recommended values can't
    supply the others: the refusal names only those the lock would."""
    from clarity_chat.profiles import fetch_hint

    log = recommended_chat(new_session, fetched_root)
    without_logged(log, "min_p", "presence_penalty", "repeat_last_n")
    resumed, _ = new_session([" Again."])
    with pytest.raises(ConfigError) as refused:
        resumed.resume(log)
    assert str(refused.value) == (
        "local/models.lock has no recommended settings for tiny, and this chat's log has no "
        f"value for min_p. {fetch_hint('tiny')}"
    )


def test_a_resume_needs_no_recommended_values_for_a_setting_no_model_recommends(
    new_session, fetched_root
):
    """A setting generation_config.json never gives comes from the profile or Clarity's
    defaults, with or without the recommended values, so lacking it in the log isn't a
    reason to refuse."""
    log = recommended_chat(new_session, fetched_root)
    without_logged(log, "presence_penalty", "repeat_last_n")
    resumed, _ = new_session([" Again."])
    try:
        resumed.resume(log)
    except ConfigError as e:
        pytest.fail(f"the resume was refused: {e}")


def test_the_differ_count_counts_each_changed_models_toml_key():
    """One sentence, as many things as it names."""
    from clarity_chat.resume import what_differs

    record = {
        "profile_file": "same",
        "ctx_size": {"value": 8192, "origin": "log"},
        "model_entry": [{"path": "revision"}, {"path": "tokenizer_revision"}],
        "settings_differ_today": [],
        "differences": [],
        "render": None,
    }
    (item,) = what_differs(record)
    assert item["count"] == 2 and "revision, tokenizer_revision" in item["text"]


def test_the_differ_count_counts_each_changed_fact():
    from clarity_chat.resume import what_differs

    record = {
        "profile_file": "same",
        "ctx_size": {"value": 8192, "origin": "log"},
        "model_entry": [],
        "settings_differ_today": [],
        "differences": ["machine", "libraries"],
        "compared_with_call": "call-000000000000",
        "render": None,
    }
    (item,) = what_differs(record)
    assert item["count"] == 2


def test_the_terminal_says_when_nothing_differs(new_session):
    """The terminal says "Nothing differs" when nothing differs, as the web UI does."""
    from clarity_chat.cli import ChatLoop

    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    resumed, _ = new_session()
    output: list[str] = []
    path = str(session.conversation.log.path)
    ChatLoop(resumed, "", read=lambda d: "", write=output.append, resume=path).start()
    assert "Nothing Clarity checks differs from when this chat was written." in "".join(output)


def test_a_failed_restart_of_the_open_chat_keeps_it_to_try_again(new_session):
    """ "Start the model again" (/resume of the open chat after its server
    stopped) that fails leaves the chat open with its model stopped, so it can be tried
    again; the sentence is the backend's, once, not a second identical start's as well."""
    from clarity_chat.backends import BackendError

    session, backend = new_session([" one", " two"])
    session.new_conversation("text")
    session.say("a")
    conversation = session.conversation
    backend.stopped = True
    real = backend.start

    def refused(*args):
        raise BackendError("llama-server failed to start: exited with code 1:\nline one")

    backend.start = refused
    with pytest.raises(BackendError) as caught:
        session.resume(conversation.log.path)
    assert str(caught.value) == "llama-server failed to start: exited with code 1:\nline one"
    assert session.conversation is conversation and backend.stopped
    with pytest.raises(BackendError, match="has stopped|stopped"):  # as on any stopped server
        session.say("b")
    backend.start = real
    session.resume(conversation.log.path)
    assert session.say("b").record["output_text"] == " two"


def differ_record(setting: dict) -> dict:
    return {
        "profile_file": "same",
        "ctx_size": {"value": 8192, "origin": "log"},
        "model_entry": [],
        "settings_differ_today": [setting],
        "differences": [],
        "render": None,
    }


@pytest.mark.parametrize(
    ("logged", "today", "said"),
    [
        (
            None,
            {"value": ["\nUser:"], "origin": "profile"},
            'The log has no stop: this chat uses ["\\nUser:"] (profile).',
        ),
        (
            {"value": ["\nUser:"], "origin": "profile"},
            {"value": ["</s>"], "origin": "default"},
            'Today\'s files would set stop = ["</s>"] (default); '
            'this chat keeps ["\\nUser:"] (profile).',
        ),
        (
            {"value": ["\nUser:"], "origin": "profile"},
            None,
            "Today's files don't set stop; this chat keeps [\"\\nUser:\"] (profile).",
        ),
    ],
)
def test_a_setting_that_differs_today_is_written_as_a_profile_would(logged, today, said):
    from clarity_chat.resume import what_differs

    setting = {"name": "stop", "logged": logged, "today": today}
    assert what_differs(differ_record(setting)) == [{"text": said, "count": 1}]


def test_restored_set_values_are_written_as_a_profile_would():
    from clarity_chat.cli import format_resume

    result = {
        "resume": {
            "conversation_id": "c1",
            "unanswered": None,
            "head_guessed": False,
            "chat_settings": {"samplers": ["top_k", "temperature"], "seed": "random"},
            "not_recorded": [],
            "render": None,
        },
        "head_text": None,
        "profile": "text",
        "model": "tiny",
        "mode": "text",
        "warnings": [],
        "differ": {"items": [], "count": 0},
    }
    restored = 'Restored /set values: samplers = ["top_k", "temperature"], seed = "random".'
    assert restored in format_resume(result).splitlines()


def test_an_earlier_render_error_reads_as_it_was_logged():
    """A resume record from an earlier release keeps the render error it logged, in that
    release's words, and its line quotes them as they are."""
    from clarity_chat.resume import render_line

    old = (
        "Tokenizer test/made-up: tokenizer_config.json says add_bos_token = True, but the "
        "tokenizer does not add BOS. Can't decide BOS handling safely."
    )
    line = render_line({"identical": False, "error": old})
    assert line == f"The current reply's prompt no longer renders: {old}"


def test_a_bug_after_the_switch_isn_t_said_as_a_log_that_can_t_be_read(new_session, monkeypatch):
    """Once the model has started on the log's chat, a KeyError is Clarity's own, not the
    log's: it isn't reworded as a log that can't be read."""
    from clarity_chat import session as session_module

    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path

    def bug(*args, **kwargs):
        raise KeyError("a made-up bug")

    monkeypatch.setattr(session_module, "what_differs", bug)
    resumed, _ = new_session([" two"])
    with pytest.raises(Exception) as raised_:
        resumed.resume(path)
    assert type(raised_.value) is KeyError, str(raised_.value)


FALSY = [0, False, ""]  # logged, so checked: not read as a size that isn't there


@pytest.mark.parametrize(
    "value",
    [True, "4096", -5, *FALSY],
    ids=["true", "a string", "negative", "zero", "false", "empty"],
)
def test_a_logged_context_size_is_checked_before_the_model_starts(new_session, value):
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path
    records = list(read_records(path))
    for record in records:
        if record["type"] == "conversation":
            record["ctx_size"]["value"] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    resumed, backend = new_session([" two"])
    with pytest.raises(ConfigError, match="ctx_size must be a positive integer"):
        resumed.resume(path)
    assert backend.started == []


@pytest.mark.parametrize("value", FALSY, ids=["zero", "false", "empty"])
def test_a_call_s_logged_context_size_is_checked_when_the_chat_s_isn_t_logged(new_session, value):
    """A log from before the conversation record held its size: the last call's."""
    session, _ = new_session([" one"])
    session.new_conversation("text")
    session.say("a")
    path = session.conversation.log.path
    records = list(read_records(path))
    for record in records:
        if record["type"] == "conversation":
            del record["ctx_size"]
        elif record["type"] == "call":
            record["n_ctx"] = value
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    resumed, backend = new_session([" two"])
    with pytest.raises(ConfigError, match="ctx_size must be a positive integer"):
        resumed.resume(path)
    assert backend.started == []
