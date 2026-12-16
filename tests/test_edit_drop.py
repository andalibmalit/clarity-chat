"""An × on Edit's "Keeps" line takes an attachment out of the
edited message: `/edit --drop N TEXT`, N the attachment's place in the message (1 to n).
The edited turn holds fewer attachments; no record field changes. Made-up documents only."""

from __future__ import annotations

import pytest

from tests.test_attach_lines import make, sent  # noqa: F401
from tests.test_web import command
from tests.test_web_upload import upload

OTHER = b"Other one.\nOther two.\n"


def attach(client, data: bytes, name: str) -> None:
    upload_id = upload(client, data, name).json()["upload"]
    assert "error" not in command(client, "attach", upload_id).json()


def edited(client) -> dict:
    turns = command(client, "history").json()["result"]["turns"]
    return [t for t in turns if t["role"] == "user"][-1]


def test_drop_takes_an_attachment_out_of_the_edit(make):  # noqa: F811
    client, _, _ = make()
    attach(client, OTHER, "other.md")
    sent(client)  # other.md, then notes.md
    answer = command(client, "edit", "--drop 1 What does it say?").json()
    assert "error" not in answer, answer
    turn = edited(client)
    assert turn["text"] == "What does it say?"
    assert [a["name"] for a in turn.get("attachments", [])] == ["notes.md"]
    prompt = command(client, "prompt").json()["result"]["call"]["prompt_text"]
    assert "Other one." not in prompt and "Line one." in prompt


def test_drop_every_attachment(make):  # noqa: F811
    client, _, _ = make()
    sent(client)
    assert "error" not in command(client, "edit", "--drop 1 Plain now").json()
    assert "attachments" not in edited(client)
    prompt = command(client, "prompt").json()["result"]["call"]["prompt_text"]
    assert "Line one." not in prompt


def test_drop_out_of_range_is_refused_and_nothing_is_sent(make):  # noqa: F811
    client, _, backend = make()
    sent(client)
    calls = len(backend.calls)
    answer = command(client, "edit", "--drop 2 What does it say?").json()
    assert answer.get("error") == (
        "--drop 2: this message has 1 attachment. Use a number from 1 to 1."
    )
    assert len(backend.calls) == calls


def test_drop_on_a_message_without_attachments_is_refused(make):  # noqa: F811
    client, _, _ = make()
    command(client, "say", "Hello")
    answer = command(client, "edit", "--drop 1 Hi").json()
    assert answer.get("error") == "--drop 1: this message has no attachments."


def test_edit_text_that_starts_with_two_dashes_is_kept(make):  # noqa: F811
    client, _, _ = make()
    command(client, "say", "Hello")
    assert "error" not in command(client, "edit", "--dropped hints").json()
    assert edited(client)["text"] == "--dropped hints"


# --- the page's × and the terminal's prefill


def edit_form(client) -> str:
    import re

    from tests.test_attach_lines import shown

    form = re.search(r'<form class="editbox".*?</form>', shown(client, "thread"), re.S)
    assert form, "no edit form"
    return form.group(0)


def test_the_keeps_sentence_says_an_edit_can_t_add():
    from clarity_chat.documents import SENTENCES

    assert SENTENCES["keeps"] == "Keeps: {names}. An edit can't add attachments."


def test_edit_s_kept_attachments_are_chips_with_an_x(make):  # noqa: F811
    from tests.test_web_search_it import text_of  # tags read as spaces

    client, _, _ = make()
    attach(client, OTHER, "other.md")
    sent(client)
    form = edit_form(client)
    assert 'role="group" aria-label="Attachments this edit keeps"' in form
    assert (
        'data-action="edit-drop" data-n="1" aria-label="Remove other.md from the edited message"'
        in form
    )
    assert (
        'data-action="edit-drop" data-n="2" aria-label="Remove notes.md from the edited message"'
        in form
    )
    said = " ".join(text_of(form).split())
    assert "Keeps: other.md · whole · " in said and "An edit can't add attachments." in said
    assert 'data-none="Keeps no attachments."' in form


def test_the_terminal_s_edit_drop_prefills_your_message(root_and_tokenizer):
    from tests.test_attach_exit_and_refusals import chat_loop

    root, tokenizer, notes = root_and_tokenizer
    loop, output, _ = chat_loop(root, tokenizer)
    asked = []
    loop.read = lambda default: asked.append(default) or "Plain now"
    loop.start()
    loop.handle(f"/attach {notes}")
    loop.handle("Summarize")
    loop.handle("/edit --drop 1")
    assert asked == ["Summarize"]
    conversation = loop.session.conversation
    users = [t for t in conversation.path_to(conversation.head) if t.role == "user"]
    assert (users[-1].text, users[-1].attachments) == ("Plain now", [])


@pytest.fixture
def root_and_tokenizer(fetched_root, chat_tokenizer, tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_bytes(b"Line one.\n")
    return fetched_root, chat_tokenizer, notes


USAGE = "Usage: /edit [--drop N]... [--] TEXT"


# --- --drop's parsing


def edited_text(client) -> str:
    turns = command(client, "history").json()["result"]["turns"]
    return [t for t in turns if t["role"] == "user"][-1]["text"]


def test_drop_keeps_the_spaces_your_text_starts_with(make):  # noqa: F811
    client, _, _ = make()
    sent(client)
    assert "error" not in command(client, "edit", "--drop 1   indented text").json()
    assert edited_text(client) == "  indented text"


@pytest.mark.parametrize("args", ["--drop one Fixed", "--drop -1 Fixed", "--drop 1234567890 Fixed"])
def test_a_drop_that_isn_t_a_number_is_refused_not_sent(make, args):  # noqa: F811
    client, _, backend = make()
    sent(client)
    calls = len(backend.calls)
    assert command(client, "edit", args).json().get("error") == USAGE
    assert len(backend.calls) == calls


@pytest.mark.parametrize("args", ["", "--", "-- ", "--drop 1 --"])
def test_an_edit_with_no_text_is_refused_not_sent(make, args):  # noqa: F811
    """`--` alone ends the drops before an empty message: it isn't the message."""
    client, _, backend = make()
    sent(client)
    calls = len(backend.calls)
    assert command(client, "edit", args).json().get("error") == USAGE
    assert len(backend.calls) == calls


def test_text_after_the_end_marker_is_your_message_as_typed(make):  # noqa: F811
    """`--` ends the drops, so a message may itself start with `--drop 1`."""
    client, _, _ = make()
    sent(client)
    assert "error" not in command(client, "edit", "-- --drop 1 keep this").json()
    assert (edited_text(client), [a["name"] for a in edited(client)["attachments"]]) == (
        "--drop 1 keep this",
        ["notes.md"],
    )
    assert "error" not in command(client, "edit", "--drop 1 -- -- two dashes").json()
    assert (edited_text(client), "attachments" in edited(client)) == ("-- two dashes", False)


def test_the_page_s_edit_ends_its_drops_with_the_marker():
    from pathlib import Path

    from clarity_chat import web

    code = (Path(web.__file__).parent / "web_static" / "app.js").read_text(encoding="utf-8")
    sends = [line for line in code.splitlines() if 'write("edit"' in line]
    assert ['[...dropped, "--", text].join(" ")' in line for line in sends] == [True]


@pytest.mark.parametrize("typed", ["/edit -- --drop 1 keep this", "/edit"])
def test_the_terminal_s_edit_keeps_text_that_starts_with_a_drop(root_and_tokenizer, typed):
    """Typed after `--`, or written into the prefill, `--drop 1` is your text."""
    from tests.test_attach_exit_and_refusals import chat_loop

    root, tokenizer, notes = root_and_tokenizer
    loop, output, _ = chat_loop(root, tokenizer)
    loop.read = lambda default: "--drop 1 keep this"
    loop.start()
    loop.handle(f"/attach {notes}")
    loop.handle("Summarize")
    loop.handle(typed)
    conversation = loop.session.conversation
    users = [t for t in conversation.path_to(conversation.head) if t.role == "user"]
    assert (users[-1].text, len(users[-1].attachments)) == ("--drop 1 keep this", 1)


def test_the_same_drop_twice_is_refused(make):  # noqa: F811
    client, _, _ = make()
    sent(client)
    answer = command(client, "edit", "--drop 1 --drop 1 Fixed").json()
    assert answer.get("error") == "Drop each attachment once."


def test_the_terminal_refuses_a_drop_that_isn_t_a_number(root_and_tokenizer):
    from tests.test_attach_exit_and_refusals import chat_loop

    root, tokenizer, notes = root_and_tokenizer
    loop, output, _ = chat_loop(root, tokenizer)
    loop.start()
    loop.handle(f"/attach {notes}")
    loop.handle("Summarize")
    output.clear()
    loop.handle("/edit --drop one")
    assert f"! {USAGE}\n" in "".join(output)


def test_drop_zero_is_out_of_range(make):  # noqa: F811
    client, _, backend = make()
    sent(client)
    calls = len(backend.calls)
    answer = command(client, "edit", "--drop 0 What does it say?").json()
    assert answer.get("error") == (
        "--drop 0: this message has 1 attachment. Use a number from 1 to 1."
    )
    assert len(backend.calls) == calls
