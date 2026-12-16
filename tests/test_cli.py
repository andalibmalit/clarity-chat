from __future__ import annotations

import re
from pathlib import Path

import pytest

from clarity_chat.cli import ChatLoop, visible_lines
from clarity_chat.session import Session
from tests.fakes import FakeBackend


@pytest.fixture
def loop(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!", " Again."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    output: list[str] = []
    chat = ChatLoop(session, "text", read=lambda default: "", write=output.append)
    chat.start()
    output.clear()
    return chat, output, backend


def test_message_streams_the_reply_and_a_status_line(loop):
    chat, output, _ = loop
    assert chat.handle("Hi")
    text = "".join(output)
    assert " Hello!" in text
    assert "stop eos" in text
    assert "seed 42" in text
    assert "context 44 of 8,192" in text  # 36 prompt tokens (one per byte) + 7 reply + end


def test_a_replay_says_its_flags_in_the_page_s_words(loop):
    """The replay ran with the call's settings, so its token limit is the call's."""
    chat, output, backend = loop
    backend.replies = [" one two three four five six seven eight nine ten eleven twelve" * 2] * 2
    chat.handle("Hi")
    assert "! stopped at the token limit (max_tokens 16)" in "".join(output)
    output.clear()
    chat.handle("/replay")
    text = "".join(output)
    assert "! stopped at the token limit (max_tokens 16)" in text
    assert "! flags:" not in text


def test_prompt_shows_text_ids_and_count(loop):
    chat, output, backend = loop
    chat.handle("Hi")
    output.clear()
    chat.handle("/prompt")
    text = "".join(output)
    assert "A conversation.\n\nUser: Hi\nAssistant:" in text
    assert str(backend.calls[0]["token_ids"]) in text
    assert f"{len(backend.calls[0]['token_ids'])} tokens" in text


def test_prompt_repr_makes_whitespace_visible(loop):
    chat, output, _ = loop
    chat.handle("Hi")
    output.clear()
    chat.handle("/prompt repr")
    assert "'A conversation.\\n'" in "".join(output)


def test_settings_lists_values_and_origins(loop):
    chat, output, _ = loop
    chat.handle("/settings")
    text = "".join(output)
    assert "temperature" in text and "profile" in text
    assert "repeat_penalty" in text and "default" in text
    assert "mirostat = 0" in text


def test_settings_lists_the_end_of_reply_tokens(loop):
    chat, output, backend = loop
    backend.record = {**backend.record, "model_file": {"eog_tokens": [{"id": 2, "text": "</s>"}]}}
    chat.handle("/settings")
    assert 'end-of-reply tokens (from the model file): 2 "</s>"' in "".join(output)
    output.clear()
    backend.name = "llama.cpp"
    backend.record = {**backend.record, "model_file": {"eog_tokens": None}}
    chat.handle("/settings")
    assert "end-of-reply tokens: not found in llama-server's startup log" in "".join(output)


def test_settings_shows_where_the_transformers_end_tokens_came_from(loop):
    chat, output, backend = loop
    backend.name = "transformers"
    origin = "tokenizer (generation_config.json has none)"
    backend.record = {**backend.record, "eos_token_id": [257], "eos_token_id_from": origin}
    chat.handle("/settings")
    assert f"eos_token_id = [257]  {origin}" in "".join(output)


def test_settings_gives_the_reason_a_setting_was_not_applied(loop):
    """The print; where the list comes from is in test_screen_fields.py."""
    from clarity_chat.cli import format_settings

    chat, _, _ = loop
    result = chat.commands.run("settings", "", lambda e: None)
    result["not_applied"] = [
        {
            "name": "presence_penalty",
            "value": 0.5,
            "reason": "no equivalent",
            "affects_output": True,
        }
    ]
    assert "  presence_penalty: no equivalent" in format_settings(result)


def test_slash_slash_sends_a_literal_slash(loop):
    chat, _, backend = loop
    chat.handle("//not a command")
    assert backend.calls


def test_new_and_quit(loop):
    chat, output, _ = loop
    first = chat.session.conversation.conversation_id
    assert chat.handle("/new")
    assert chat.session.conversation.conversation_id != first
    assert chat.handle("/quit") is False


def test_unknown_command(loop):
    chat, output, backend = loop
    assert chat.handle("/bogus")
    assert "Unknown command" in "".join(output)
    assert not backend.calls


def test_visible_lines():
    assert visible_lines("a \n\tb\n") == ["'a \\n'", "'\\tb\\n'"]
    assert visible_lines("x") == ["'x'"]


def test_new_reloads_a_profile_given_as_a_path(fetched_root, tiny_tokenizer, tmp_path):
    outside = tmp_path / "elsewhere" / "exp.toml"
    outside.parent.mkdir()
    outside.write_text(
        (fetched_root / "profiles" / "text.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    backend = FakeBackend([" Hi"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    output: list[str] = []
    chat = ChatLoop(session, str(outside), read=lambda default: "", write=output.append)
    chat.start()
    assert chat.handle("/new")
    assert session.conversation is not None
    assert session.conversation.profile.path == outside
    assert "New conversation" in "".join(output)


def test_a_failing_new_keeps_the_chat_running(loop):
    chat, output, _ = loop
    first = chat.session.conversation
    (first.profile.path).write_text("not = [valid", encoding="utf-8")
    assert chat.handle("/new")
    assert "! " in "".join(output)
    assert chat.session.conversation is first


def test_server_warnings_show_once_per_server(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hi"], tokenizer=tiny_tokenizer)
    backend.start_warnings = ["llama-server inherits ['GGML_X']"]
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    output: list[str] = []
    chat = ChatLoop(session, "text", read=lambda default: "", write=output.append)
    chat.start()
    assert "! llama-server inherits" in "".join(output)
    output.clear()
    chat.handle("/new")  # same model, same server: no repeat
    assert "inherits" not in "".join(output)


def test_an_early_cancel_offers_the_message_back(loop):
    chat, output, backend = loop
    backend.cancel_after = 0  # Ctrl-C before the first token
    chat.handle("Hi there")
    text = "".join(output)
    assert "Stopped before the reply started. No reply was added." in text
    assert "Your message is back in the input" in text
    assert chat.draft == "Hi there"


@pytest.mark.parametrize("line", ["/edit  ", "/edit \n\n", "  ", " \n\t", "/say  "])
def test_a_message_of_only_whitespace_is_refused(loop, line):
    """One sentence on every front end; an empty Enter still does nothing."""
    chat, output, backend = loop
    chat.handle("Hi")
    output.clear()
    chat.handle(line)
    assert "".join(output) == "! Type a message to send.\n"
    assert len(backend.calls) == 1


def test_an_empty_line_or_a_cleared_edit_does_nothing(loop):
    chat, output, backend = loop
    chat.handle("Hi")
    output.clear()
    chat.handle("")
    assert output == []
    chat.handle("/edit")  # the prefill, cleared: loop's read gives ""
    assert "".join(output) == "Edit cancelled.\n"
    assert len(backend.calls) == 1


def test_cancel_between_calls_says_there_is_nothing_to_cancel(loop):
    chat, output, _ = loop
    chat.handle("/cancel")
    assert "Nothing to cancel." in "".join(output)


def test_the_chat_says_when_it_ends_a_torn_line(loop):
    chat, output, _ = loop
    chat.handle("a")
    with chat.session.conversation.log.path.open("ab") as f:
        f.write(b'{"type": "no')
    chat.handle("b")
    text = "".join(output)
    assert "Line 6 of this conversation's log has no line end, so it was cut off" in text


def test_set_in_the_terminal_and_in_settings(loop):
    chat, output, _ = loop
    chat.handle("/set temperature 0.9")
    chat.handle("/settings")
    chat.handle("/set temperature")
    text = "".join(output)
    assert "temperature = 0.9 for this chat." in text
    assert "temperature is back to 0.6 (profile)." in text
    assert any("temperature" in line and "chat" in line for line in text.splitlines())


def test_a_search_key_in_the_terminal_and_in_settings(fetched_root, chat_tokenizer):
    """/settings lists the search keys apart from the call's settings."""
    backend = FakeBackend([" Hello!"], tokenizer=chat_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    output: list[str] = []
    chat = ChatLoop(session, "chat", read=lambda default: "", write=output.append)
    chat.start()
    chat.handle("/set budget 800")
    chat.handle("/settings")
    text = "".join(output)
    assert "budget = 800 for this chat." in text
    assert "search, for each message you send:\n" in text
    search = text.split("search, for each message you send:\n", 1)[1].splitlines()
    assert any(line.split()[:2] == ["budget", "800"] and "chat" in line for line in search[:3])


def test_title_and_chats_in_the_terminal(loop, fetched_root, capsys):
    from clarity_chat import cli

    chat, output, _ = loop
    chat.handle("Hi")
    chat.handle("/title Made-up greeting")
    chat.handle("/chats")
    text = "".join(output)
    assert "Titled 'Made-up greeting'." in text
    assert f"{chat.session.conversation.conversation_id}  text  Made-up greeting" in text
    assert cli.main(["--root", str(fetched_root), "chats"]) == 0
    assert "Made-up greeting" in capsys.readouterr().out


def test_clarity_chats_shows_a_title_s_control_character_escaped(loop, fetched_root, capsys):
    """A log's title (here a /title; a first message is the same) shows in the terminal with its
    control characters escaped."""
    from clarity_chat import cli

    chat, _, _ = loop
    chat.handle("Hi")
    chat.handle("/title a\x1b b")
    capsys.readouterr()
    assert cli.main(["--root", str(fetched_root), "chats"]) == 0
    out = capsys.readouterr().out
    assert "a⟨U+001B⟩ b" in out, out
    assert "\x1b" not in out


def test_clarity_chats_shows_a_description_s_control_character_escaped(
    fetched_root, tiny_tokenizer, capsys
):
    """The logged profile's description shows in the terminal with its control characters
    escaped."""
    from clarity_chat import cli
    from clarity_chat.session import Session
    from tests.conftest import TEXT_PROFILE
    from tests.fakes import FakeBackend

    toml = 'description = "made \\u001b up"\n' + TEXT_PROFILE
    (fetched_root / "profiles" / "described.toml").write_text(toml, encoding="utf-8")
    backend = FakeBackend([" R."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("described")
    session.say("Hi")
    session.close()
    assert cli.main(["--root", str(fetched_root), "chats"]) == 0
    out = capsys.readouterr().out
    assert "described: made ⟨U+001B⟩ up" in out, out
    assert "\x1b" not in out


def test_redirected_output_is_utf8_whatever_the_locale(loop, fetched_root, monkeypatch):
    """Windows writes pipes and files in its ANSI code page, which can't hold every title."""
    import io
    import sys

    from clarity_chat import cli

    chat, _, _ = loop
    chat.handle("Hi")
    chat.handle("/title 日本語 → made-up 🙂")
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out, encoding="cp1252"))
    assert cli.main(["--root", str(fetched_root), "chats"]) == 0
    sys.stdout.flush()
    assert "日本語 → made-up 🙂".encode() in out.getvalue()


def test_ctrl_c_during_a_call_cancels_it_and_the_chat_goes_on(loop):
    """Ctrl-C anywhere in a call, not only while the stream is read, cancels the call
    (docs/reference.md): the chat keeps running and the log keeps the call."""
    import signal

    from clarity_chat.logs import read_records

    chat, output, backend = loop
    backend.on_call = lambda: signal.raise_signal(signal.SIGINT)
    try:
        keep_going = chat.handle("Hi")
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C escaped the call and would quit the chat")
    assert keep_going is True
    assert "No reply was added" in "".join(output)
    conversation = chat.session.conversation
    assert conversation is not None
    calls = [r for r in read_records(conversation.log.path) if r["type"] == "call"]
    assert calls and calls[-1]["stop_type"] == "cancelled"
    backend.on_call = None
    output.clear()
    assert chat.handle("Again") is True and "! " not in "".join(output)


def test_ctrl_c_while_a_streamed_piece_is_recorded_still_cancels(loop):
    """The terminal records each streamed piece holding the command's progress lock, on the
    thread Ctrl-C's handler runs on; the handler's /cancel takes the same lock. A thread
    stands in for the main thread, so a hang shows as a thread still waiting."""
    import signal
    import threading

    chat, output, backend = loop
    progress = chat.commands.progress
    ended: list[str] = []

    def ctrl_c_mid_piece(handler) -> None:
        try:
            with progress:  # as `tracked` holds it while a piece is recorded
                handler(signal.SIGINT, None)
            ended.append("cancelled")
        except RuntimeError:  # the lock released below, to end the stuck thread
            ended.append("released")

    def on_call() -> None:
        worker = threading.Thread(
            target=ctrl_c_mid_piece, args=(signal.getsignal(signal.SIGINT),), daemon=True
        )
        worker.start()
        worker.join(timeout=5)
        if worker.is_alive():
            progress.release()
            worker.join(timeout=5)
            ended.append("hung")

    backend.on_call = on_call
    assert chat.handle("Hi") is True
    assert ended == ["cancelled"]
    assert "No reply was added" in "".join(output)


def test_ctrl_c_during_a_command_that_cant_be_cancelled_still_stops_clarity(loop, fetched_root):
    """A model start can't be cancelled, so Ctrl-C keeps its old effect there."""
    import signal

    chat, _, backend = loop
    text = (fetched_root / "profiles" / "text.toml").read_text(encoding="utf-8")
    (fetched_root / "profiles" / "big.toml").write_text("ctx_size = 4096\n" + text, "utf-8")
    original = backend.start

    def start(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return original(*args, **kwargs)

    backend.start = start
    with pytest.raises(KeyboardInterrupt):
        chat.handle("/profile big")


def test_say_sends_its_text_exactly_like_a_plain_line(loop, tiny_tokenizer):
    """Only the one space after /say is dropped."""
    chat, _, backend = loop
    chat.handle("/say  hi  ")
    sent = tiny_tokenizer.decode(backend.calls[-1]["token_ids"])
    assert sent.endswith("User:  hi  \nAssistant:")


def test_the_terminal_starts_from_a_profile_path(fetched_root, tiny_tokenizer):
    """--profile PATH and --resume PATH come from the command line, which you type."""
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    path = str(fetched_root / "profiles" / "text.toml")
    output: list[str] = []
    chat = ChatLoop(session, path, read=lambda default: "", write=output.append)
    chat.start()
    assert "Ready:" in "".join(output)
    chat.handle("Hi")
    assert session.conversation is not None
    log = str(session.conversation.log.path)
    again = ChatLoop(session, "text", read=lambda default: "", write=output.append, resume=log)
    again.start()
    assert session.conversation is not None
    assert session.conversation.conversation_id == Path(log).stem


def test_a_reply_with_no_timings_says_time_unknown_not_zero(loop):
    """llama.cpp writes no timings for a reply cancelled mid-stream (backend_shapes.json)."""
    chat, output, backend = loop
    backend.cancel_after = 3
    chat.handle("Hi")
    status = [line for line in "".join(output).splitlines() if line.startswith("[stop")][-1]
    assert "time unknown" in status and "0.0 s" not in status


def test_prompt_of_a_call_that_failed_before_its_prompt_says_so():
    """/prompt CALL_ID can name such a call, and shows its failure instead of "No call yet."."""
    from clarity_chat.cli import format_prompt

    record = {"call_id": "call-000000000000", "error": "ConfigError: a made-up template error"}
    text = format_prompt(record, as_repr=False)
    assert "call-000000000000" in text and "a made-up template error" in text


# --- a cancelled message that starts with "/" comes back escaped


def cancelled_draft(chat, backend, line: str) -> str:
    """The draft a message comes back as when it's cancelled before its first token."""
    backend.cancel_after = 0
    assert chat.handle(line)
    backend.cancel_after = None
    return chat.draft


def last_message(chat) -> str | None:
    said = [t["text"] for t in chat.session.history() if t["role"] == "user"]
    return said[-1] if said else None


@pytest.mark.parametrize("line", ["//quit", "/say /quit"])
def test_a_cancelled_slash_message_comes_back_as_a_message(loop, line):
    chat, _, backend = loop
    backend.replies = [" Hi."] * 4
    draft = cancelled_draft(chat, backend, line)
    assert draft == "//quit"
    assert chat.handle(draft)  # sent, not run: the chat goes on
    assert last_message(chat) == "/quit"


def test_a_restored_attach_line_with_more_text_stays_a_message(loop):
    chat, _, backend = loop
    backend.replies = [" Hi."] * 4
    draft = cancelled_draft(chat, backend, "//attach OUTSIDE")
    assert chat.handle(draft + " and what it says")  # typed after the restored draft
    assert last_message(chat) == "/attach OUTSIDE and what it says"
    assert chat.session.conversation.pending == []


def test_a_cancelled_edit_to_a_slash_message_comes_back_with_two_slashes(loop):
    chat, _, backend = loop
    backend.replies = [" Hi."] * 4
    assert chat.handle("Hi")
    draft = cancelled_draft(chat, backend, "/edit /notes for later")
    assert draft == "/edit /notes for later"  # the edit again, not a new message
    assert chat.handle(draft)
    assert last_message(chat) == "/notes for later"


def test_settings_write_each_value_as_a_profile_would(loop):
    """Rows, the backend's values, the model's recommendations and the stop line write a
    value as a profile does: "text", [1, 2], none."""
    from clarity_chat.cli import format_settings

    chat, _, _ = loop
    view = chat.commands.run("settings", "", lambda e: None)
    view["settings"]["seed"] = {"value": "random", "origin": "chat"}
    view["documents"] = {"min_similarity": {"value": None, "origin": "default"}}
    view["backend_settings"] = {"grammar": {"value": "", "origin": "backend"}}
    view["recommended"] = {
        "source": {"file": "generation_config.json", "revision": "0123456789"},
        "used": False,
        "values": {"top_k": 20, "stop": ["</s>"]},
        "not_applied": {"suppress_tokens": [1, 2], "pad_token_id": None},
    }
    view["stop"], view["stop_origin"] = ["\nUser:"], "profile"
    lines = format_settings(view).splitlines()
    rows = [line.split() for line in lines]
    assert ["seed", '"random"', "chat"] == rows[[r[:1] for r in rows].index(["seed"])][:3]
    assert ["min_similarity", "none", "default"] in rows
    assert '  grammar = ""' in lines
    assert (
        "model recommends (generation_config.json@0123456; not used: set use_recommended = "
        'true): top_k 20, stop ["</s>"]'
    ) in lines
    assert "  not applied: suppress_tokens = [1, 2] and pad_token_id = none" in lines
    context = [line for line in lines if line.startswith("context ")][0]
    assert context.endswith('stop ["\\nUser:"] (profile)')
    view["stop"], view["stop_origin"] = [], "default"
    stop = [line for line in format_settings(view).splitlines() if line.startswith("context ")]
    assert stop[0].endswith("; stop [] (default)")


def test_settings_say_the_model_has_no_generation_config(loop):
    """A model without generation_config.json recommends nothing, which /settings says,
    rather than a file that recommends no value. The lock's other notes are shown too."""
    from clarity_chat.cli import format_settings

    chat, _, _ = loop
    view = chat.commands.run("settings", "", lambda e: None)
    source = {"file": "generation_config.json", "revision": "0123456789"}
    view["recommended"] = {
        "source": source,
        "used": True,
        "values": {},
        "not_applied": {},
        "notes": ["no such file"],
    }
    lines = format_settings(view).splitlines()
    assert (
        "model recommends nothing: there's no generation_config.json at 0123456, so "
        "use_recommended = true changes no setting"
    ) in lines
    view["recommended"] = {
        "source": source,
        "used": False,
        "values": {"temperature": 0.0},
        "not_applied": {},
        "notes": ["do_sample is false: greedy decoding, so temperature 0"],
    }
    lines = format_settings(view).splitlines()
    assert "  note: do_sample is false: greedy decoding, so temperature 0" in lines


def test_set_writes_the_value_as_a_profile_would(loop):
    chat, output, _ = loop
    chat.handle("/set samplers top_p top_k min_p temperature")
    assert (
        "".join(output).splitlines()[0]
        == 'samplers = ["top_p", "top_k", "min_p", "temperature"] for this chat.'
    )
    output.clear()
    chat.handle("/set samplers")
    back = "".join(output).splitlines()[0]
    assert re.fullmatch(r'samplers is back to \["\w+"(, "\w+")*\] \(\w+\)\.', back), back
