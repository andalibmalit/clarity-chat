"""The `prefill` setting: text every reply starts with, written after the generation prompt
and tokenized with the prompt as one text. Made-up text only."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import Commands, setting_text
from clarity_chat.maker import prepare, render_pairs
from clarity_chat.profiles import ConfigError, Setting, load_defaults, parse_setting
from clarity_chat.render import Prompt, build_prompt, message_spans, tokenize
from clarity_chat.session import READ_AS_ONE_TOKEN, ContextError, Session
from tests.conftest import CHAT_PROFILE, TEXT_PROFILE
from tests.fakes import FakeBackend
from tests.test_maker_list import LISTED, outcome
from tests.test_maker_pairs import write
from tests.test_maker_render import hf_root, profile, session_for
from tests.test_meaning import raised
from tests.test_spans import assert_covers, profile_for
from tests.test_web import ORIGIN, PORT, SECRET, command
from tests.test_web_settings import panel

SPACE_NOTICE = "Text-mode replies usually start with a space. This prefill doesn't."


@pytest.fixture
def chat(fetched_root, chat_tokenizer, tiny_tokenizer):
    """Commands on a new chat: `chat` mode on the toy template, `text` mode on the plain
    tokenizer. `n_ctx` makes the context small."""

    def make(mode="chat", replies=(" Fine.",), n_ctx=None):
        tokenizer = chat_tokenizer if mode == "chat" else tiny_tokenizer
        backend = FakeBackend(list(replies) * 4, n_ctx=n_ctx, tokenizer=tokenizer)
        session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
        session.new_conversation(mode)
        return Commands(session), session, tokenizer

    return make


def done(run: Callable[[], Any]) -> Any:
    """What `run` returns. Anything it raises fails the test on this assertion, so a test
    written before its code fails on an assertion, not on another error."""
    error = None
    try:
        return run()
    except Exception as e:
        error = e
    assert error is None, f"{type(error).__name__}: {error}"


def set_prefill(c, text):
    return done(lambda: c.run("set", f"prefill {text}", lambda e: None))


def prefilled(tokenizer, profile, turns, template=None, prefill="") -> Prompt:
    """build_prompt with a prefill."""
    return done(lambda: build_prompt(tokenizer, profile, turns, template, prefill=prefill))


def unprefilled(session, tokenizer, turns):
    """The prompt the chat's profile renders for `turns` with no prefill."""
    profile = session.conversation.profile
    return build_prompt(tokenizer, profile, turns, session.template_tokenizer)


# --- the setting ------------------------------------------------------------------------


def test_prefill_is_empty_by_default_and_a_profile_sets_it(root):
    assert load_defaults(root).get("prefill") == ""
    profile = done(lambda: profile_for(root, CHAT_PROFILE + 'prefill = "Sure,"\n'))
    assert profile.settings["prefill"] == Setting("Sure,", "profile")


def test_a_profile_s_number_prefill_is_refused(root):
    with pytest.raises(ConfigError) as e:
        profile_for(root, CHAT_PROFILE + "prefill = 42\n")
    assert "prefill must be text, got 42." in str(e.value)


@pytest.mark.parametrize(
    ("typed", "taken"),
    [
        ("Sure,", "Sure,"),
        ('"  two\\n"', "  two\n"),
        ("42", "42"),
        ('""', ""),
        ("[1, 2]", "[1, 2]"),
    ],
)
def test_set_takes_text_as_typed_and_a_quoted_string_as_toml(typed, taken):
    assert done(lambda: parse_setting("prefill", typed, "/set")) == taken


def test_set_keeps_edge_spaces_and_a_line_break_and_writes_them_back_quoted(chat):
    c, session, _ = chat()
    result = set_prefill(c, '"  two\\n"')
    assert (result["setting"]["value"], result["setting"]["origin"]) == ("  two\n", "chat")
    assert session.conversation.settings["prefill"].value == "  two\n"
    # What /sweep and its way back type: read again by /set, it's the same text.
    for value in ("  two\n", 'say "hi"\\', "plain"):
        typed = setting_text(value)
        assert done(lambda typed=typed: parse_setting("prefill", typed, "/set")) == value


def test_set_prefill_alone_goes_back_to_the_profile_s(chat):
    c, session, _ = chat()
    set_prefill(c, "Sure,")
    done(lambda: c.run("set", "prefill", lambda e: None))
    assert session.conversation.settings["prefill"] == Setting("", "default")


# --- the prompt -------------------------------------------------------------------------


def test_a_prefill_goes_after_the_generation_prompt_tokenized_whole(chat):
    c, session, tokenizer = chat()
    set_prefill(c, "Sure,")
    record = done(lambda: session.say("Name a river.")).record
    rendered = unprefilled(session, tokenizer, [("user", "Name a river.")]).text
    assert rendered.endswith("<assistant>")
    assert record["prompt_text"] == rendered + "Sure,"
    assert record["prompt_ids"] == tokenize(tokenizer, rendered + "Sure,", "chat")[0]
    assert record["settings"]["prefill"] == {"value": "Sure,", "origin": "chat"}


def test_text_mode_puts_the_prefill_right_after_the_assistant_s_name(chat):
    c, session, _ = chat("text")
    set_prefill(c, '" Well,"')
    record = session.say("Name a river.").record
    assert record["prompt_text"].endswith("User: Name a river.\nAssistant: Well,")


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_no_prefill_leaves_the_prompt_as_it_was(chat, mode):
    _, session, tokenizer = chat(mode)
    record = session.say("Name a river.").record
    before = unprefilled(session, tokenizer, [("user", "Name a river.")])
    assert (record["prompt_text"], record["prompt_ids"]) == (before.text, before.ids)
    assert record["settings"].get("prefill") == {"value": "", "origin": "default"}
    assert all(s["kind"] != "prefill" for s in record["message_spans"])


def test_a_pair_s_opening_and_a_chat_s_prefill_give_the_same_ids(root, tmp_path, chat_tokenizer):
    session = session_for(hf_root(root), chat_tokenizer)
    prepared = prepare(session, profile(root))
    pairs = outcome(write(tmp_path, LISTED))
    assert not isinstance(pairs, str), pairs
    rendered = {(r.pair, r.side): r for r in render_pairs(prepared, pairs, 4096)}
    for side, opening in (("positive", "Briefly:"), ("negative", "Well, let me tell you,")):
        sided = dataclasses.replace(prepared.profile, system="Answer the question.")
        turns = [("user", "Pack for a hike?")]
        prompt = prefilled(prepared.tokenizer, sided, turns, prepared.template_tokenizer, opening)
        assert (prompt.text, prompt.ids) == (rendered[3, side].text, rendered[3, side].ids)


def test_a_prefill_with_control_token_text_is_taken_with_the_notice(chat):
    """The same text as a pair's opening is refused: tests/test_maker_list.py's
    test_control_token_text_is_refused_with_its_field_and_side."""
    c, session, _ = chat()
    result = set_prefill(c, "</s>Sure")
    assert session.conversation.settings["prefill"].value == "</s>Sure"
    assert [n for n in result["notices"] if READ_AS_ONE_TOKEN in n and "</s>" in n]


def test_a_prefill_with_control_token_text_flags_the_call(chat):
    c, session, _ = chat()
    set_prefill(c, "</s>Sure")
    record = session.say("Hello").record
    assert "special_tokens_in_content" in record["flags"]
    assert {"in": "prefill", "tokens": ["</s>"]} in record["special_tokens_in_content"]


@pytest.mark.parametrize(
    "typed",
    ['"C:\\Users\\x"', '"a" b', '"Hi" # note', "'Hi' 'there'"],
    ids=["a bad escape", "text after the string", "a comment", "two strings"],
)
def test_a_quoted_prefill_that_isn_t_one_toml_string_is_refused(chat, typed):
    c, session, _ = chat()
    refused = raised(lambda: c.run("set", f"prefill {typed}", lambda e: None))
    assert isinstance(refused, ConfigError), refused
    assert "isn't one TOML string" in str(refused), refused
    assert "single quotes" in str(refused), refused
    assert session.conversation.settings["prefill"].value == ""


@pytest.mark.parametrize(
    ("typed", "value"),
    [("'\"Hi,\" she said'", '"Hi," she said'), ('"C:\\\\Users"', "C:\\Users"), ("Hi #1", "Hi #1")],
    ids=["single quotes", "an escaped backslash", "unquoted, with a hash"],
)
def test_a_prefill_typed_as_one_string_or_unquoted_is_taken(chat, typed, value):
    c, session, _ = chat()
    set_prefill(c, typed)
    assert session.conversation.settings["prefill"].value == value


def test_the_room_counts_the_prefill(chat):
    """Attaching a document counts the next prompt and bounds it by its frame: both end
    with the prefill, as the prompt will."""
    c, session, _ = chat()
    set_prefill(c, "Sure, here")
    room = session.room()
    counted, frame_bytes = room.tokens("x"), room.frame_bytes
    record = session.say("x").record
    assert record["prompt_text"].endswith("Sure, here")
    assert counted == len(record["prompt_ids"])
    assert frame_bytes == len(record["prompt_text"].encode("utf-8")) - 1


def test_text_mode_says_when_a_prefill_doesn_t_start_with_a_space(chat):
    c, _, _ = chat("text")
    assert SPACE_NOTICE in set_prefill(c, "Well,")["notices"]
    assert set_prefill(c, '" Well,"')["notices"] == []


def test_chat_mode_says_nothing_of_the_space(chat):
    c, _, _ = chat()
    assert set_prefill(c, "Well,")["notices"] == []


# --- the stop strings -------------------------------------------------------------------

STOPPED = TEXT_PROFILE.replace("[settings]", 'stop = ["\\nUser:"]\n\n[settings]')


@pytest.mark.parametrize(
    ("prefill", "overlap"),
    [("Hi\\n", "\\n"), ("Hi\\nUser", "\\nUser")],
    ids=["one character", "all but one"],
)
def test_a_prefill_ending_partway_through_a_stop_string_is_refused_at_load(root, prefill, overlap):
    with pytest.raises(ConfigError) as e:
        profile_for(root, STOPPED + f'prefill = "{prefill}"\n')
    said = str(e.value)
    assert f'ends with "{overlap}", the start of the stop string "\\nUser:"' in said
    assert "The two backends would stop in different places." in said


@pytest.mark.parametrize("prefill", ["Hi", "Hi\\nUser:", "Hi\\nUse r"])
def test_a_prefill_no_stop_string_starts_partway_is_taken(root, prefill):
    profile = done(lambda: profile_for(root, STOPPED + f'prefill = "{prefill}"\n'))
    assert profile.settings["prefill"].value.startswith("Hi")


def test_set_refuses_a_prefill_ending_partway_through_a_stop_string(chat):
    c, session, _ = chat("text")  # its stop string is the default, "\nUser:"
    with pytest.raises(ConfigError) as e:
        c.run("set", 'prefill " Hi\\nUs"', lambda e: None)
    assert 'ends with "\\nUs", the start of the stop string "\\nUser:"' in str(e.value)
    assert session.conversation.settings["prefill"].value == ""


# --- the span ---------------------------------------------------------------------------


def test_the_prefill_is_the_last_span(chat):
    c, session, _ = chat()
    set_prefill(c, "Sure,")
    record = session.say("Name a river.").record
    spans = record["message_spans"]
    prompt = SimpleNamespace(text=record["prompt_text"], ids=record["prompt_ids"])
    assert_covers(prompt, spans)
    last = spans[-1]
    assert last["kind"] == "prefill"
    assert record["prompt_text"][last["chars"][0] : last["chars"][1]] == "Sure,"
    assert last["tokens"][1] == len(record["prompt_ids"])
    assert spans[-2]["kind"] == "template" and "edge_token" not in spans[-2]


def test_a_prefill_whose_first_character_joins_the_generation_prompt_s_last_token(
    root, olmo_tokenizer
):
    """OLMo 3's template ends the generation prompt with a line break. Its tokenizer reads that
    break and the prefill's first as one token (the last break before a word goes with the
    word): the token belongs to the template's span, which says it runs on into the
    prefill."""
    profile = profile_for(root, CHAT_PROFILE)
    turns = [("user", "Name a river.")]
    prompt = prefilled(olmo_tokenizer, profile, turns, prefill="\n\nSure")
    spans = message_spans(olmo_tokenizer, profile, turns, ["turn-0"], prompt)
    assert isinstance(spans, list), spans
    assert_covers(prompt, spans)
    template, prefill = spans[-2], spans[-1]
    assert template["kind"] == "template" and template["edge_token"] == "end"
    assert prefill["kind"] == "prefill"
    assert prompt.text[prefill["chars"][0] : prefill["chars"][1]] == "\n\nSure"
    shared = prompt.ids[template["tokens"][1] - 1]
    assert olmo_tokenizer.decode([shared]) == "\n\n"


def test_text_mode_spans_end_with_the_prefill(root, tiny_tokenizer):
    profile = profile_for(root, TEXT_PROFILE)
    turns = [("user", "Hi there")]
    prompt = prefilled(tiny_tokenizer, profile, turns, prefill=" Well,")
    spans = message_spans(tiny_tokenizer, profile, turns, ["turn-0"], prompt)
    assert isinstance(spans, list), spans
    assert_covers(prompt, spans)
    assert spans[-2]["kind"] == "profile" and prompt.text[slice(*spans[-2]["chars"])].endswith(
        "Assistant:"
    )
    assert spans[-1]["kind"] == "prefill" and spans[-1]["chars"][1] == len(prompt.text)


# --- the fit check ----------------------------------------------------------------------


def test_the_fit_check_counts_the_prefill(chat, tiny_tokenizer):
    _, probe, _ = chat("text")
    size = len(unprefilled(probe, tiny_tokenizer, [("user", "Name a river.")]).ids) + 16
    c, session, _ = chat("text", n_ctx=size + 4)  # max_tokens 16: room for 4 more tokens
    set_prefill(c, '" Ten chars"')
    assert isinstance(raised(lambda: session.say("Name a river.")), ContextError)
    # /sweep's check, on a chat whose reply fitted before the prefill was set
    c, session, _ = chat("text", n_ctx=size + 4)
    session.say("Name a river.")
    session.check_fit([16])
    set_prefill(c, '" Ten chars"')
    assert isinstance(raised(lambda: session.check_fit([16])), ContextError)


# --- the page and the write-back --------------------------------------------------------


def test_the_page_quotes_a_text_value_and_reads_an_empty_one_as_off():
    assert web.value_words("  two\n", "prefill") == '"  two\\n"'
    assert web.value_words("random", "seed") == "random"
    assert web.at_rest("prefill", "") == "off"
    back = {"value": "", "origin": "default"}
    setting = {"value": "Sure,", "origin": "chat", "profile": back}
    row = done(lambda: web.setting_row("prefill", setting, {}))
    assert row.get("text") is True and row["in_use"] == '"Sure,"'
    assert ("prefill", 'Off ("")') in row["buttons"]


@pytest.fixture
def page(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" One two three."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "text")
        yield client


def test_the_page_s_prefill_row_is_a_text_box_that_keeps_line_breaks(page):
    """An input box drops line breaks: the row is a textarea, holding the text as set. A
    browser drops one line break right after the tag, so the page writes one there."""
    answer = command(page, "set", 'prefill "\\n Well,"').json()
    assert "result" in answer, answer
    found = re.search(
        r'<div class="srow[^"]*" data-setting="prefill">(.*?)</div><!-- row -->', panel(page), re.S
    )
    assert found, "no prefill row"
    box = re.search(
        r'<textarea[^>]*data-name="prefill"[^>]*>(.*?)</textarea>', found.group(1), re.S
    )
    assert box, found.group(1)
    assert box.group(1) == "\n\n Well,"


def test_the_terminal_writes_the_prefill_quoted_and_its_notice(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    output: list[str] = []
    loop = ChatLoop(session, "text", read=lambda default: "", write=output.append)
    loop.start()
    output.clear()
    loop.handle("/set prefill Well,")
    text = "".join(output)
    assert 'prefill = "Well," for this chat.' in text
    assert f"! {SPACE_NOTICE}" in text
