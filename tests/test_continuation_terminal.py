"""Continuation mode in a terminal chat and under `--json`: a bare Enter continues, `/say`
with no text is the empty send, the tags name the mode, `/prompt` lists the parts and says
which of the model's were tokenized differently, and an empty part reads "(nothing added)".

The words are made up.
"""

from __future__ import annotations

from clarity_chat.cli import ChatLoop, format_branches, format_history, format_prompt, profile_tags
from clarity_chat.commands import Commands
from clarity_chat.models import profiles_result
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_continuation import merging, send, started, write  # noqa: F401
from tests.test_json_chat import line
from tests.test_json_chat import run as run_json
from tests.test_shortlist import shipped_root
from tests.test_thinking_call import quiet, records

RETOKENIZED = "(tokenized differently from the tokens the model wrote)"


def chat_on(root, tokenizer, profile: str, replies: list[str]):
    backend = FakeBackend(replies, tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    output: list[str] = []
    chat = ChatLoop(session, profile, read=lambda default: "", write=output.append)
    chat.start()
    output.clear()
    return chat, output, backend


# --- sending


def test_a_bare_enter_continues_the_document(fetched_root, tiny_tokenizer):
    replies = [" ab", " cd"]
    chat, output, backend = chat_on(fetched_root, tiny_tokenizer, write(fetched_root), replies)
    chat.handle("Once")
    output.clear()
    assert chat.handle("")
    assert len(backend.calls) == 2
    assert backend.calls[-1]["token_ids"] == tiny_tokenizer.encode("Once ab")
    assert "".join(output).startswith(" cd")


def test_spaces_alone_are_your_part_in_continuation_mode(fetched_root, tiny_tokenizer):
    chat, output, backend = chat_on(fetched_root, tiny_tokenizer, write(fetched_root), [" ab"])
    chat.handle("Once")
    output.clear()
    chat.handle("  ")
    assert "Type a message to send." not in "".join(output)
    assert backend.calls[-1]["token_ids"] == tiny_tokenizer.encode("Once ab  ")


def test_a_part_can_end_with_a_line_break(fetched_root, tiny_tokenizer):
    chat, _, backend = chat_on(fetched_root, tiny_tokenizer, write(fetched_root), [" ab"])
    chat.handle("Once\n")
    assert backend.calls[-1]["token_ids"] == tiny_tokenizer.encode("Once\n")


def test_a_bare_enter_still_does_nothing_in_text_mode(fetched_root, tiny_tokenizer):
    chat, output, backend = chat_on(fetched_root, tiny_tokenizer, "text", [" ab"])
    chat.handle("Once")
    output.clear()
    chat.handle("")
    assert output == []
    assert len(backend.calls) == 1


def test_say_with_no_text_continues_under_json(fetched_root, tiny_tokenizer):
    write(fetched_root)
    backend = FakeBackend([" ab", " cd"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    events = run_json(
        session,
        [line("say", "Once", id=1), line("say", "", id=2), line("quit")],
        first=[{"command": "profile", "args": "cont"}],
    )
    ended = [e["event"] for e in events if e.get("id") == 2 and e["event"] in ("result", "error")]
    assert ended == ["result"], events
    assert backend.calls[-1]["token_ids"] == tiny_tokenizer.encode("Once ab")


# --- the tags


def test_the_mode_tags_read_continuation_and_transcript(fetched_root):
    write(fetched_root)
    rows = {r["name"]: r for r in profiles_result(fetched_root)["profiles"]}
    assert ("mode", "continuation") in profile_tags(rows["cont"], False)
    assert ("mode", "transcript") in profile_tags(rows["text"], False)


def test_a_continuation_profile_on_a_thinking_model_has_no_thinking_tag(tmp_path):
    root = shipped_root(tmp_path)
    text = 'backend = "llama.cpp"\nmodel = "qwen3-8b"\nmode = "continuation"\n'
    (root / "profiles" / "qwen-document.toml").write_text(text, encoding="utf-8")
    rows = {r["name"]: r for r in profiles_result(root)["profiles"]}
    assert rows["qwen-document"]["error"] is None, rows["qwen-document"]
    assert rows["qwen-document"]["thinking"] is None
    assert rows["qwen3-8b"]["thinking"] is not None  # the chat profile keeps its switch


# --- /prompt, /history and /branches


def test_prompt_lists_the_parts_and_the_one_tokenized_differently(fetched_root, merging):  # noqa: F811
    session, _ = started(fetched_root, merging, [" a", " cd"], extra='priming = "Tale: "\n')
    send(session, "Once")
    call = send(session, "b then")
    assert call["prompt_text"] == "Tale: Once ab then"
    shown = format_prompt(call, False)
    assert "--- parts ---" in shown, shown
    parts = shown[shown.index("--- parts ---") :].splitlines()
    assert parts == [
        "--- parts ---",
        "  priming: 'Tale: '",
        "  you: 'Once'",
        f"  model: ' a' {RETOKENIZED}",
        "  you: 'b then'",
    ]
    session.close()


def test_prompt_shows_an_empty_part_as_nothing_added(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, "")
    shown = format_prompt(call, False)
    assert shown.endswith("--- parts ---\n  you: 'Once'\n  model: ' ab'\n  you: (nothing added)")
    session.close()


def test_prompt_under_json_gives_as_written_on_each_model_part(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    send(session, " upon")
    result = Commands(session).run("prompt", "", quiet)
    assert [s.get("as_written") for s in result["call"]["message_spans"]] == [
        None,
        "end token",
        None,
    ]
    session.close()


def test_a_chat_mode_prompt_has_no_parts_list(fetched_root, tiny_tokenizer):
    chat, output, _ = chat_on(fetched_root, tiny_tokenizer, "text", [" ab"])
    chat.handle("Once")
    output.clear()
    chat.handle("/prompt")
    assert "--- parts ---" not in "".join(output)


def test_history_and_branches_show_an_empty_part_as_nothing_added(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, "")
    Commands(session).run("edit", " upon", quiet)
    history = format_history(Commands(session).run("history", "", quiet))
    assert history.splitlines()[:3] == ["you: 'Once'", "model: ' ab'", "you: ' upon'"]
    Commands(session).run("switch", records(session, "turn")[3]["turn_id"], quiet)
    history = format_history(Commands(session).run("history", "", quiet))
    assert history.splitlines()[2] == "you: (nothing added)"
    branches = format_branches(Commands(session).run("branches", "", quiet))
    assert "message 1 of 2: (nothing added)" in branches, branches
    session.close()
