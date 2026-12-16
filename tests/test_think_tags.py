"""Replies that reason between `<think>` and `</think>`: the think-tags format.

Made-up tokenizers, one per shape: each tag one ordinary token, as Qwen3's tokenizer has
them; the tags as plain text over several tokens, with the closing tag sharing a token with
the newlines after it, as OLMo 3 Think's; the tags marked special, which gets no format; and
a tag whose characters share tokens with the words around it. The fake streams each reply as
llama-server does (each ID with its text) and as Transformers does (decoded as it grows).
The words are made up.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from clarity_chat import session as session_module
from clarity_chat import thinking
from clarity_chat.cli import format_settings
from clarity_chat.commands import Commands, settings_view
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.conftest import FIXTURES, TOY_TEMPLATE, build_tokenizer
from tests.fakes import FakeBackend
from tests.test_olmo3_think_entry import shipped_profile
from tests.test_session_attach import doc
from tests.test_thinking_call import (
    LIMIT,
    NO_ANSWER,
    chat,
    kinds,
    quiet,
    records,
    terminal,
    text_chat,
)
from tests.test_thinking_stream import by_part, texts

# The toy template, with the prompt ending inside an open block, as OLMo 3 Think's does; and
# ending after an empty block, as Qwen3's does with thinking off.
OPENS = TOY_TEMPLATE.replace("<assistant>{% endif %}", "<assistant><think>{% endif %}")
CLOSED = TOY_TEMPLATE.replace(
    "<assistant>{% endif %}", "<assistant><think>\n\n</think>\n\n{% endif %}"
)
SHAPES: dict[str, dict[str, Any]] = {
    "single": {"words": ("<think>", "</think>", "\n\n")},
    "plain": {"words": ("</", "think", ">\n\n", ".\n", "{\n")},
    "special": {"special": ("<think>", "</think>")},
    "shared": {"words": (".</", "think", ">{", ">\n\nWord")},
}
# Qwen3's shape: the reply opens its own block. OLMo 3 Think's: the prompt opened it.
QWEN = "<think>\nMade-up musing.\n</think>\n\nMade-up answer."
OLMO = 'Made-up musing.\n</think>\n\n{\n"word": 1\n}'
QWEN_SPLIT = [
    ("marker", "<think>\n"),
    ("reasoning", "Made-up musing.\n"),
    ("marker", "</think>\n\n"),
    ("answer", "Made-up answer."),
    ("marker", "</s>"),
]
OLMO_SPLIT = [
    ("reasoning", "Made-up musing.\n"),
    ("marker", "</think>\n\n"),
    ("answer", '{\n"word": 1\n}'),
    ("marker", "</s>"),
]
SPLIT_DIFFERS = (
    "! The output IDs match, but the replay splits them into reasoning and answer "
    "differently from the call. Its prompt_text or message_spans may have been edited."
)
MODES = ["ids", "decoded"]  # llama-server's texts beside each ID; Transformers' decoded text
NOT_SPLIT = (
    "! Clarity couldn't tell where this prompt's messages end, so this reply isn't split "
    "into reasoning and answer."
)


@pytest.fixture(scope="session")
def tokenizers(tmp_path_factory):
    """A made-up tokenizer of each shape, on each template, made once."""
    made: dict[tuple[str, str], Any] = {}

    def make(shape: str, template: str = TOY_TEMPLATE):
        if (shape, template) not in made:
            folder = tmp_path_factory.mktemp(f"tok-{shape}")
            made[shape, template] = build_tokenizer(folder, True, True, template, **SHAPES[shape])
        return made[shape, template]

    return make


def run(root, tokenizer, replies: list[str], mode: str = "ids"):
    """A chat whose fake sends each ID's text (llama-server), or none (Transformers)."""
    backend = FakeBackend(replies, tokenizer=tokenizer)
    backend.by_id = True
    backend.texts_by_id = mode == "ids"
    return chat(root, tokenizer, replies, backend)


def said(session: Session, text: str) -> tuple[Any, list[dict[str, Any]]]:
    """The call's outcome and its stream's events."""
    events: list[dict[str, Any]] = []
    Commands(session).run("say", text, events.append)
    return records(session, "call")[-1], events


def turn_of(session: Session) -> tuple[str, str | None]:
    turn = records(session, "turn")[-1]
    return turn["text"], turn.get("reasoning")


def streamed_as_turned(session: Session, events: list[dict[str, Any]]) -> None:
    """The stream's events, joined by part, are the turn's answer and reasoning, and no
    event holds a tag's text or any of its characters."""
    answer, reasoning = turn_of(session)
    assert (by_part(events, "answer"), by_part(events, "reasoning")) == (answer, reasoning or "")
    assert not [e["text"] for e in texts(events) if "<" in e["text"] or ">" in e["text"]]
    assert all(e["text"] for e in texts(events))


# --- a reply with reasoning and an answer


@pytest.mark.parametrize("mode", MODES)
def test_a_reply_that_opens_its_own_block_is_split(fetched_root, tokenizers, mode):
    session, _ = run(fetched_root, tokenizers("single"), [QWEN], mode)
    call, events = said(session, "Hello")
    assert call.get("thinking_format") == "think_tags"
    assert kinds(call) == QWEN_SPLIT
    assert turn_of(session) == ("Made-up answer.", "Made-up musing.\n")
    assert call["flags"] == []
    streamed_as_turned(session, events)


@pytest.mark.parametrize("shape", ["single", "plain"])
@pytest.mark.parametrize("mode", MODES)
def test_a_reply_to_a_prompt_that_opened_a_block_starts_in_reasoning(
    fetched_root, tokenizers, shape, mode
):
    session, _ = run(fetched_root, tokenizers(shape, OPENS), [OLMO, "Made-up more."], mode)
    call, events = said(session, "Hello")
    assert call.get("thinking_format") == "think_tags"
    assert kinds(call) == OLMO_SPLIT
    assert turn_of(session) == ('{\n"word": 1\n}', "Made-up musing.\n")
    assert call["flags"] == []
    streamed_as_turned(session, events)
    again = session.say("And?").record
    assert '<assistant>{\n"word": 1\n}</s>' in again["prompt_text"]
    assert "musing" not in again["prompt_text"]


def test_a_closing_tag_s_newlines_in_its_token_are_the_marker_s(fetched_root, tokenizers):
    """OLMo 3 Think's shape: `</`, `think`, `>\\n\\n` are the marker, and the answer starts at
    the next token."""
    tokenizer = tokenizers("plain", OPENS)
    session, _ = run(fetched_root, tokenizer, [OLMO])
    call = session.say("Hello").record
    assert call.get("thinking_format") == "think_tags"
    ids, marker = call["output_ids"], call["output_spans"][1]
    assert [tokenizer.decode([i]) for i in ids[slice(*marker["tokens"])]] == [
        "</",
        "think",
        ">\n\n",
    ]
    assert tokenizer.decode(ids[marker["tokens"][1] : marker["tokens"][1] + 1]) == "{\n"
    assert tokenizer.decode(ids[marker["tokens"][0] - 1 : marker["tokens"][0]]) == ".\n"


@pytest.mark.parametrize("written", [True, False], ids=["tags sent as text", "tags sent empty"])
def test_a_tag_token_s_text_is_the_tag_whatever_the_backend_sent(fetched_root, tokenizers, written):
    """Each tag is one token; its marker is that token and the newline token after it."""
    tokenizer = tokenizers("single")
    backend = FakeBackend([QWEN], tokenizer=tokenizer)
    backend.by_id = True
    if not written:
        backend.textless |= {"<think>", "</think>"}
    session, _ = chat(fetched_root, tokenizer, [], backend)
    call, events = said(session, "Hello")
    assert kinds(call) == QWEN_SPLIT
    markers = [s["tokens"] for s in call["output_spans"] if s["kind"] == "marker"]
    ids = call["output_ids"]
    assert [[tokenizer.decode([i]) for i in ids[slice(*m)]] for m in markers] == [
        ["<think>", "\n"],
        ["</think>", "\n\n"],
        ["</s>"],
    ]
    streamed_as_turned(session, events)


def test_plain_tags_in_a_prompt_that_opened_no_block_are_text(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("plain"), [QWEN])
    call = session.say("Hello").record
    assert not {"thinking_format", "output_spans"} & set(call)
    assert turn_of(session) == (QWEN, None)


# --- thinking off


def test_a_reply_with_no_tag_is_one_answer_span(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single", CLOSED), ["Made-up answer."])
    call = session.say("Hello").record
    assert call.get("thinking_format") == "think_tags"
    assert kinds(call) == [("answer", "Made-up answer."), ("marker", "</s>")]
    assert turn_of(session) == ("Made-up answer.", None)
    assert call["flags"] == []


def test_a_reply_that_opens_a_block_after_an_empty_one_is_split(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single", CLOSED), [QWEN, "Made-up more."])
    call = session.say("Hello").record
    assert kinds(call) == QWEN_SPLIT
    again = session.say("And?").record
    assert "<assistant>Made-up answer.</s>" in again["prompt_text"]
    assert "musing" not in again["prompt_text"]


# --- stray tags

STRAY_OPEN = "<think>\nA.<think>B.\n</think>\n\nAnswer."
STRAY = {
    "a closing tag in the answer": (
        "single",
        TOY_TEMPLATE,
        "Made-up answer.</think>More.",
        [("answer", "Made-up answer."), ("other", "</think>"), ("answer", "More.")],
    ),
    "a second block": (
        "single",
        TOY_TEMPLATE,
        "<think>\nA.\n</think>\n\nB.<think>\nC.\n</think>\n\nD.",
        [
            ("marker", "<think>\n"),
            ("reasoning", "A.\n"),
            ("marker", "</think>\n\n"),
            ("answer", "B."),
            ("other", "<think>\n"),
            ("answer", "C.\n"),
            ("other", "</think>\n\n"),
            ("answer", "D."),
        ],
    ),
    "an opening tag in the reasoning": (
        "single",
        TOY_TEMPLATE,
        STRAY_OPEN,
        [
            ("marker", "<think>\n"),
            ("reasoning", "A."),
            ("other", "<think>"),
            ("reasoning", "B.\n"),
            ("marker", "</think>\n\n"),
            ("answer", "Answer."),
        ],
    ),
    "a closing tag after the first, plain tags": (
        "plain",
        OPENS,
        "M.\n</think>\n\nA.</think>B.",
        [
            ("reasoning", "M.\n"),
            ("marker", "</think>\n\n"),
            ("answer", "A."),
            ("other", "</think>"),
            ("answer", "B."),
        ],
    ),
}


@pytest.mark.parametrize("case", list(STRAY))
def test_a_stray_tag_is_other_and_its_text_after_is_answer(fetched_root, tokenizers, case):
    shape, template, reply, split = STRAY[case]
    session, _ = run(fetched_root, tokenizers(shape, template), [reply, "Made-up more."])
    call = session.say("Hello").record
    assert kinds(call) == [*split, ("marker", "</s>")]
    assert call["flags"] == ["unplaced_output"]
    answer = "".join(text for kind, text in split if kind == "answer")
    assert turn_of(session)[0] == answer
    assert f"<assistant>{answer}</s>" in session.say("And?").record["prompt_text"]


@pytest.mark.parametrize("mode", MODES)
def test_reasoning_around_a_stray_opening_tag_is_one_text(fetched_root, tokenizers, mode):
    """The runs on either side of the tag come from one block, so the turn joins them as the
    stream showed them, with nothing between."""
    session, _ = run(fetched_root, tokenizers("single"), [STRAY_OPEN], mode)
    _, events = said(session, "Hello")
    assert turn_of(session) == ("Answer.", "A.B.\n")
    streamed_as_turned(session, events)


@pytest.mark.parametrize("shape", ["single", "plain"])
def test_a_reply_that_opens_a_block_the_prompt_opened_goes_on_reasoning(
    fetched_root, tokenizers, shape
):
    session, _ = run(fetched_root, tokenizers(shape, OPENS), [QWEN])
    call = session.say("Hello").record
    assert kinds(call) == QWEN_SPLIT
    assert call["flags"] == []


def test_a_reply_of_many_stray_tags_is_cut_in_linear_time(tokenizers):
    """OLMo 3 Think's 12,288 tokens of alternating stray `</think>` and a letter: one run
    each. Counting each run's IDs once takes about 0.03 s of CPU; counting them run by run,
    about 1 to 2 s. The test reads this thread's CPU time, not the clock, so a loaded
    machine that pauses the thread doesn't fail it."""
    import time

    tokenizer = tokenizers("single")
    fmt = thinking.format_of(tokenizer)
    assert fmt is not None
    close, letter = tokenizer.encode("</think>")[0], tokenizer.encode("a")[0]
    ids, sent = [close, letter] * 6144, ["</think>", "a"] * 6144
    began = time.thread_time()
    _, cut = thinking.cut(fmt, tokenizer, ids, sent)
    took = time.thread_time() - began
    assert len(cut) == len(ids)
    assert took < 0.5, f"{took:.2f} s"


# --- no answer


def test_a_reply_that_hit_the_limit_in_its_reasoning_says_so(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single"), [QWEN])
    session.set_setting("max_tokens", "8")
    outcome = session.say("Hello")
    assert outcome.record["stop_type"] == "limit"
    assert outcome.turn.text == ""
    assert outcome.turn.reasoning and "Made-up musing.".startswith(outcome.turn.reasoning)
    assert LIMIT in outcome.warnings
    assert "empty_reply" in outcome.record["flags"]


@pytest.mark.parametrize("mode", MODES)
def test_a_reply_that_ends_in_its_reasoning_says_so(fetched_root, tokenizers, mode):
    session, _ = run(fetched_root, tokenizers("plain", OPENS), ["Made-up musing."], mode)
    outcome = session.say("Hello")
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up musing.")
    assert outcome.record["flags"] == ["empty_reply"]
    assert outcome.warnings == [NO_ANSWER]


def test_a_reply_cancelled_in_its_reasoning_keeps_it(fetched_root, tokenizers):
    session, backend = run(fetched_root, tokenizers("single"), [QWEN])
    backend.cancel_after = len("<think>\nMade-up")
    outcome = session.say("Hello")
    assert outcome.record["stop_type"] == "cancelled"
    assert (outcome.turn.text, outcome.turn.reasoning) == ("", "Made-up")
    assert outcome.warnings == []


# --- text mode


@pytest.mark.parametrize("shape", ["single", "plain"])
def test_a_text_mode_reply_keeps_its_tags(fetched_root, tokenizers, shape):
    reply = " upon <think>\na time\n</think>\n\nthere was a fox."
    session, _ = text_chat(fetched_root, tokenizers(shape, OPENS), [reply])
    session.say("Once")
    call = records(session, "call")[-1]
    assert not {"thinking_format", "output_spans"} & set(call)
    assert turn_of(session) == (reply, None)


# --- calls logged before think-tag splitting (0.5.0 and earlier)


def rewrite(log, change) -> None:
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        change(row)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def unsplit(row: dict[str, Any]) -> None:
    """A think-tag model's row as 0.5.0 wrote it, before `thinking_format = "think_tags"`: the
    call has no `thinking_format` or `output_spans`, and its turn holds reasoning and answer."""
    if row.get("type") == "call":
        row.pop("thinking_format", None)
        row.pop("output_spans", None)
    if row.get("type") == "turn" and row["role"] == "assistant":
        row["text"] = QWEN
        row.pop("reasoning", None)


def test_replay_of_a_call_logged_unsplit_is_identical_and_leaves_it_as_logged(
    fetched_root, tokenizers
):
    """As a Gemma 4 call logged before its format existed: replay sends the logged IDs and
    compares the output IDs; the logged call is never relabelled."""
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [QWEN])
    call_id = session.say("Hello").record["call_id"]
    assert session.conversation is not None
    log = session.conversation.log.path
    rewrite(log, unsplit)
    backend = FakeBackend([QWEN], tokenizer=tokenizer)
    backend.by_id = True
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    replayed = fresh.replay(log, call_id)
    assert replayed["identical"]
    assert replayed.get("thinking_format") == "think_tags"  # the replay's own reply, split
    logged = [r for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())]
    call = next(r for r in logged if r.get("call_id") == call_id and r["type"] == "call")
    assert not {"thinking_format", "output_spans"} & set(call)


MALFORMED = {  # a call field as a hand-edited log might hold it, and the field
    "a span that isn't a table": ("message_spans", ["x"]),
    "a span with no characters": ("message_spans", [{"kind": "message"}]),
    "characters that aren't a pair": ("message_spans", [{"kind": "message", "chars": "x"}]),
    "characters with text": ("message_spans", [{"kind": "message", "chars": [0, "5"]}]),
    "characters with a fraction": ("message_spans", [{"kind": "message", "chars": [0, 1.5]}]),
    "characters with true": ("message_spans", [{"kind": "message", "chars": [0, True]}]),
    "characters backwards": ("message_spans", [{"kind": "message", "chars": [5, 1]}]),
    "a span list that isn't one": ("message_spans", "made up"),
    "a prompt that isn't text": ("prompt_text", 5),
    "a BOS record that isn't a table": ("bos", "chat"),
    "a stop string in a chat call": ("stop", ["Made-up"]),  # chat mode sends none
}


@pytest.mark.parametrize("case", list(MALFORMED))
def test_a_replay_refuses_call_fields_clarity_doesn_t_write_before_the_model_runs(
    fetched_root, tokenizers, case
):
    field, value = MALFORMED[case]
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [QWEN])
    call_id = session.say("Hello").record["call_id"]
    assert session.conversation is not None
    log = session.conversation.log.path

    def crafted(row: dict[str, Any]) -> None:
        if row.get("type") == "call":
            row[field] = value

    rewrite(log, crafted)
    backend = FakeBackend([QWEN], tokenizer=tokenizer)
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    with pytest.raises(ConfigError) as refused:
        fresh.replay(log, call_id)
    assert (
        str(refused.value)
        == f"Call {call_id} can't be replayed: its {field} isn't one Clarity writes."
    )
    assert (backend.started, backend.calls) == ([], [])


def test_a_replay_of_a_call_with_no_prompt_text_can_t_tell_a_block_is_open(
    fetched_root, tokenizers
):
    """On plain tags, a call without its prompt's text can't show where the messages end, so
    the replay's reply isn't split, and is flagged."""
    tokenizer = tokenizers("plain", OPENS)
    session, _ = run(fetched_root, tokenizer, [OLMO])
    call_id = session.say("Hello").record["call_id"]
    assert session.conversation is not None
    log = session.conversation.log.path
    rewrite(log, lambda row: row.pop("prompt_text", None) if row.get("type") == "call" else None)
    backend = FakeBackend([OLMO], tokenizer=tokenizer)
    backend.by_id = True
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    replayed = fresh.replay(log, call_id)
    assert "reply_not_split" in replayed["flags"]
    assert "thinking_format" not in replayed


def test_a_resumed_chat_logged_unsplit_keeps_its_turns_and_splits_new_replies(
    fetched_root, tokenizers
):
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [QWEN])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path
    rewrite(log, unsplit)
    backend = FakeBackend([QWEN], tokenizer=tokenizer)
    backend.by_id = True
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    fresh.new_conversation("chat")
    fresh.resume(log)
    fresh.set_setting("max_tokens", "400")
    outcome = fresh.say("And?")
    assert outcome.turn is not None
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", "Made-up musing.\n")
    replies = [t for t in fresh.history() if t["role"] == "assistant"]
    assert replies[0]["text"] == QWEN


# --- tags in your text

WARNING = (
    "Your message contains <think>: the tokenizer reads each of these as a single token, "
    "not as text. The prompt's token IDs, in the call's details, show them."
)


def entry(call: dict[str, Any], where: str = "turn 1 (user)") -> dict[str, Any] | None:
    return next((e for e in call.get("special_tokens_in_content", []) if e["in"] == where), None)


def test_a_tag_in_your_message_is_flagged_on_the_call(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single"), ["Made-up answer."])
    call = session.say("Say <think> here.").record
    assert "special_tokens_in_content" in call["flags"]
    assert entry(call) == {"in": "turn 1 (user)", "tokens": ["<think>"]}


def test_send_warns_of_a_tag_in_your_message(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single"), ["Made-up answer."])
    assert WARNING in session.say("Say <think> here.").warnings


def test_a_tag_in_an_attachment_is_scanned_and_named_on_the_call(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single"), ["Made-up answer."])
    session.attach(doc("Made-up </think> text.\n"))
    assert session.conversation is not None
    assert session.conversation.pending[0]["control_tokens"] == ["</think>"]
    outcome = session.say("a")
    assert entry(outcome.record) == {
        "in": "turn 1 (user)",
        "tokens": ["</think>"],
        "attachments": [{"index": 0, "name": "notes.md", "tokens": ["</think>"]}],
    }
    assert any("notes.md" in w and "</think>" in w for w in outcome.warnings)


@pytest.mark.parametrize("where", ["message", "attachment"])
def test_tokens_in_your_text_get_one_warning_under_the_reply(fetched_root, tokenizers, where):
    """The call's sentence names the tokens and where they are, so the facts line and the
    terminal leave out the flag's shorter words for the same thing."""
    from clarity_chat.cli import flag_lines
    from clarity_chat.web import facts_line

    session, _ = run(fetched_root, tokenizers("single"), ["Made-up answer."])
    if where == "attachment":
        session.attach(doc("Made-up </think> text.\n"))
    call = session.say("Say <think> here." if where == "message" else "a").record
    assert "special_tokens_in_content" in call["flags"]
    sentence = [w for w in call["warnings"] if "a single token" in w]
    assert len(sentence) == 1
    assert [w["text"] for w in facts_line(call, steerable=False)["warn"]] == [f"! {sentence[0]}"]
    assert flag_lines(call) == []


def test_tokens_elsewhere_in_the_prompt_keep_the_flag_s_words():
    """A control token in the system prompt or an earlier reply gets no sentence at the
    send, so the flag's words say it."""
    from clarity_chat.cli import flag_lines
    from clarity_chat.web import facts_line

    call = {"flags": ["special_tokens_in_content"], "warnings": []}
    assert [w["text"] for w in facts_line(call, steerable=False)["warn"]] == [
        "! text read as a single token"
    ]
    assert flag_lines(call) == ["! text read as a single token"]


def test_a_found_part_is_refused_for_special_tokens_only(tokenizers):
    from clarity_chat.documents.refused import control_token_problem

    part = {"document": "notes", "ordinal": 1, "title": "Made-up", "page": None}
    tokenizer = tokenizers("single")
    assert control_token_problem({**part, "text": "A <think> b </think>."}, tokenizer) is None
    assert control_token_problem({**part, "text": "A </s> b."}, tokenizer) is not None


def test_a_pairs_file_is_refused_for_special_tokens_only(root, tmp_path, tokenizers):
    from clarity_chat.maker import render_pairs
    from tests.test_maker_render import PAIRS, hf_root, pairs_file, prepare, profile, session_for

    session = session_for(hf_root(root), tokenizers("single"))
    prepared = prepare(session, profile(root))
    pairs = pairs_file(tmp_path, PAIRS.replace('"Well,"', '"Well, <think>"'))
    assert render_pairs(prepared, pairs, 4096)


def test_plain_tags_in_your_text_are_never_flagged(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("plain", OPENS), [OLMO, OLMO])
    session.attach(doc("Made-up </think> text.\n"))
    assert session.conversation is not None
    assert session.conversation.pending[0]["control_tokens"] == []
    outcome = session.say("Say <think> here.")
    assert "special_tokens_in_content" not in outcome.record["flags"]
    assert not [w for w in outcome.warnings if "control token" in w]


# --- replay


@pytest.mark.parametrize("shape", ["single", "plain"])
def test_a_replay_s_spans_are_the_call_s(fetched_root, tokenizers, shape):
    session, _ = run(fetched_root, tokenizers(shape, OPENS), [OLMO, OLMO])
    call = session.say("Hello").record
    replayed = session.replay_current()
    assert replayed["identical"]
    assert replayed.get("thinking_format") == call.get("thinking_format") == "think_tags"
    assert replayed.get("output_spans") == call["output_spans"]
    assert "split_differs" not in replayed["flags"]


@pytest.mark.parametrize("shape", ["single", "plain"])
def test_a_replay_that_splits_the_same_ids_differently_says_so(fetched_root, tokenizers, shape):
    """A prompt_text edited to close no block: the replay's IDs match, but its reply is no
    longer split as the call's was."""
    from clarity_chat.cli import flag_lines

    tokenizer = tokenizers(shape, OPENS)
    session, _ = run(fetched_root, tokenizer, [OLMO])
    call_id = session.say("Hello").record["call_id"]
    assert session.conversation is not None
    log = session.conversation.log.path

    def edited(row: dict[str, Any]) -> None:
        if row.get("type") == "call":
            assert row["prompt_text"].endswith("<assistant><think>")
            row["prompt_text"] = row["prompt_text"].removesuffix("<think>")

    rewrite(log, edited)
    backend = FakeBackend([OLMO], tokenizer=tokenizer)
    backend.by_id = True
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    replayed = fresh.replay(log, call_id)
    assert replayed["identical"]
    assert "split_differs" in replayed["flags"]
    assert SPLIT_DIFFERS in flag_lines(replayed)


def test_regen_splits_its_reply(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("single"), ["Made-up answer.", QWEN])
    session.say("Hello")
    Commands(session).run("regen", "", quiet)
    call = records(session, "call")[-1]
    assert kinds(call) == QWEN_SPLIT
    assert turn_of(session) == ("Made-up answer.", "Made-up musing.\n")


# --- messages that can't be placed


def unplaced(monkeypatch) -> None:
    monkeypatch.setattr(session_module, "message_spans", lambda *a: {"unavailable": "made up"})


def test_with_no_message_spans_single_token_tags_start_in_the_answer(
    fetched_root, tokenizers, monkeypatch
):
    unplaced(monkeypatch)
    session, _ = run(fetched_root, tokenizers("single", OPENS), [OLMO])
    call = session.say("Hello").record
    assert call.get("thinking_format") == "think_tags"
    assert kinds(call) == [
        ("answer", "Made-up musing.\n"),
        ("other", "</think>\n\n"),
        ("answer", '{\n"word": 1\n}'),
        ("marker", "</s>"),
    ]
    assert call["flags"] == ["unplaced_output"]


def test_with_no_message_spans_plain_tags_leave_the_reply_unsplit_and_say_so(
    fetched_root, tokenizers, monkeypatch
):
    unplaced(monkeypatch)
    session, _ = run(fetched_root, tokenizers("plain", OPENS), [OLMO])
    loop, output = terminal(session)
    loop.handle("Hello")
    call = records(session, "call")[-1]
    assert not {"thinking_format", "output_spans"} & set(call)
    assert call["flags"] == ["reply_not_split"]
    assert turn_of(session) == (OLMO, None)
    assert NOT_SPLIT in "".join(output).splitlines()


# --- tags marked special


@pytest.mark.parametrize("template", [TOY_TEMPLATE, OPENS], ids=["no block", "an open block"])
def test_special_tags_get_no_format(fetched_root, tokenizers, template):
    session, _ = run(fetched_root, tokenizers("special", template), [QWEN])
    call = session.say("Hello").record
    assert not {"thinking_format", "output_spans"} & set(call)
    assert "control_tokens_in_output" in call["flags"]


# --- the settings' earlier-reasoning line


def test_the_earlier_reasoning_line_shows_where_the_tokenizer_alone_gives_the_format(
    fetched_root, tokenizers
):
    session, _ = run(fetched_root, tokenizers("single"), [])
    assert "Earlier replies' reasoning" in format_settings(settings_view(session))
    session, _ = run(fetched_root, tokenizers("plain", OPENS), [])
    assert "Earlier replies' reasoning" not in format_settings(settings_view(session))


# --- a tag that shares tokens with its neighbours

SHARED = {  # the reply, then its reasoning, closing marker and answer
    "the tag's start with the reasoning's end": (
        "Made-up musing.</think>Made-up answer.",
        ("Made-up musing.", "</think>", "Made-up answer."),
    ),
    "the tag's end with the answer's start": (
        "Made-up musing</think>{1}",
        ("Made-up musing", "</think>", "{1}"),
    ),
    "the tag's end with its newlines and a word": (
        "Made-up musing</think>\n\nWord up.",
        ("Made-up musing", "</think>\n\n", "Word up."),
    ),
    "both ends": ("Made-up musing.</think>{1}", ("Made-up musing.", "</think>", "{1}")),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", list(SHARED))
def test_a_tag_sharing_tokens_is_cut_by_character(fetched_root, tokenizers, case, mode):
    reply, (reasoning, marker, answer) = SHARED[case]
    tokenizer = tokenizers("shared", OPENS)
    session, _ = run(fetched_root, tokenizer, [reply, "Made-up more."], mode)
    call, events = said(session, "Hello")
    assert kinds(call) == [
        ("reasoning", reasoning),
        ("marker", marker),
        ("answer", answer),
        ("marker", "</s>"),
    ]
    assert "".join(s["text"] for s in call["output_spans"]) == tokenizer.decode(call["output_ids"])
    spans = call["output_spans"]
    assert all(a["tokens"][1] == b["tokens"][0] for a, b in zip(spans, spans[1:], strict=False))
    assert (spans[0]["tokens"][0], spans[-1]["tokens"][1]) == (0, len(call["output_ids"]))
    assert call["flags"] == []
    streamed_as_turned(session, events)
    assert f"<assistant>{answer}</s>" in session.say("And?").record["prompt_text"]


# --- a character split across tokens at a tag's edge

SPLIT_CHARACTER = {
    "single": (TOY_TEMPLATE, "<think>\nMade-up café</think>\n\nélan."),
    "plain": (OPENS, "Made-up café</think>\n\nélan."),
}


@pytest.mark.parametrize("sent", ["ids", "ids, characters whole", "decoded"])
@pytest.mark.parametrize("shape", list(SPLIT_CHARACTER))
def test_a_character_split_across_tokens_at_a_tag_reads_whole(
    fetched_root, tokenizers, shape, sent
):
    template, reply = SPLIT_CHARACTER[shape]
    mode = "decoded" if sent == "decoded" else "ids"
    session, backend = run(fetched_root, tokenizers(shape, template), [reply], mode)
    backend.split_characters = sent == "ids, characters whole"
    call, events = said(session, "Hello")
    assert turn_of(session) == ("élan.", "Made-up café")
    # The ID the whole character's chunk leaves out is missing, as on llama-server.
    missing = ["incomplete_output_ids"] if sent == "ids, characters whole" else []
    assert call["flags"] == missing
    streamed_as_turned(session, events)


# --- the open-block test


def made_call(tmp_path, model: str, profile_name: str, turns: list[tuple[str, str]]):
    """A call's prompt_text and message_spans on a real template, its tags not special."""
    from clarity_chat.render import build_prompt, message_spans

    template = (FIXTURES / model / "chat_template.jinja").read_text(encoding="utf-8")
    special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
    tokenizer = build_tokenizer(tmp_path, None, False, template, special, "<|endoftext|>")
    profile = shipped_profile(profile_name)
    prompt = build_prompt(tokenizer, profile, turns)
    ids = [f"turn-{i}" for i in range(len(turns))]
    spans = message_spans(tokenizer, profile, turns, ids, prompt)
    assert isinstance(spans, list), spans
    return {"prompt_text": prompt.text, "message_spans": spans}


def test_olmo_3_think_s_template_leaves_a_block_open(tmp_path):
    call = made_call(tmp_path, "olmo3-think", "olmo-3-7b-think", [("user", "Name a river.")])
    assert thinking.open_block(call) is True


def test_qwen3_s_template_with_thinking_off_closes_its_block(tmp_path):
    call = made_call(tmp_path, "qwen3-8b", "qwen3-8b", [("user", "Name a river.")])
    assert call["prompt_text"].endswith("<think>\n\n</think>\n\n")
    assert thinking.open_block(call) is False


def test_a_tag_in_a_message_leaves_no_block_open(fetched_root, tokenizers):
    session, _ = run(fetched_root, tokenizers("plain"), ["Made-up answer."])
    call = session.say("Say <think> here.").record
    assert isinstance(call["message_spans"], list)
    assert thinking.open_block(call) is False
    assert "thinking_format" not in call


UNAVAILABLE = {  # the prompt's text, and the test's answer with no message spans
    "an open block": ("<user>Hi</s><assistant><think>", None),
    "no tag": ("<user>Hi</s><assistant>", False),
    "a closed block": ("<user>Hi</s><assistant><think>\n\n</think>\n\n", False),
}


@pytest.mark.parametrize("case", list(UNAVAILABLE))
def test_with_no_message_spans_the_test_answers_only_where_it_s_sure(case):
    """With no `<think>` in the prompt, or the last one closed, no block is open wherever
    the messages end; otherwise it can't be told."""
    text, expected = UNAVAILABLE[case]
    call = {"prompt_text": text, "message_spans": {"unavailable": "made up"}}
    assert thinking.open_block(call) is expected


def test_with_no_message_spans_the_test_reads_the_prompt_before_its_prefill():
    """The prefill is the reply's start, so a `</think>` in it closes no block the prompt
    left open: whether one is open still can't be told."""
    prefill = "Made-up musing.</think>\n\n"
    call = {
        "prompt_text": "<user>Hi</s><assistant><think>" + prefill,
        "message_spans": {"unavailable": "made up"},
        "settings": {"prefill": {"value": prefill}},
    }
    assert thinking.open_block(call) is None


def test_a_prefill_s_line_breaks_after_the_closing_tag_go_with_it(fetched_root, tokenizers):
    """As in a reply the model writes, the line breaks after `</think>` are the tag's, so
    an answer the prefill starts with a line break shows without it."""
    session, _ = run(fetched_root, tokenizers("single", OPENS), ["Made-up."])
    Commands(session).run("set", 'prefill "Made-up musing.</think>\\nSure, "', lambda e: None)
    call = session.say("Hello").record
    assert [(p["kind"], p["text"]) for p in call["prefill_parts"]] == [
        ("reasoning", "Made-up musing."),
        ("marker", "</think>\n"),
        ("answer", "Sure, "),
    ]
    assert turn_of(session) == ("Sure, Made-up.", "Made-up musing.")


# --- no tokenizer used before gains a format


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("tiny_tokenizer", None),
        ("bos_tokenizer", None),
        ("chat_tokenizer", None),
        ("harmony_tokenizer", "harmony"),
        ("harmony_dated_tokenizer", "harmony"),
        ("gemma_tokenizer", "gemma4"),
        ("olmo_tokenizer", None),
        ("think_tokenizer", "think_tags"),
    ],
)
def test_each_tokenizer_keeps_its_format(request, fixture, expected):
    fmt = thinking.format_of(request.getfixturevalue(fixture))
    assert (fmt.name if fmt else None) == expected


def test_olmo_3_instruct_s_reply_is_not_split(fetched_root, olmo_tokenizer):
    """Its tags are plain text, and its template opens no block."""
    session, _ = run(fetched_root, olmo_tokenizer, ["Made-up <think>a</think> answer."])
    call = session.say("Hello").record
    assert not {"thinking_format", "output_spans"} & set(call)


# --- resume


def test_resume_reads_a_log_whose_spans_share_tokens(fetched_root, tokenizers):
    tokenizer = tokenizers("shared", OPENS)
    session, _ = run(fetched_root, tokenizer, [SHARED["both ends"][0]])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path
    session.new_conversation("chat")
    session.resume(log)
    replies = [t for t in session.history() if t["role"] == "assistant"]
    assert (replies[0]["text"], replies[0].get("reasoning")) == ("{1}", "Made-up musing.")


def test_resume_reads_a_think_tags_call_with_no_output_ids(fetched_root, tokenizers):
    """llama-server sends no ID for a token that ends mid-character, and still stops at the
    limit, so a reply cut there has no output IDs and no spans."""
    session, backend = run(fetched_root, tokenizers("single"), ["élan."])
    backend.split_characters = True
    session.set_setting("max_tokens", "1")
    session.say("Hello")
    call = records(session, "call")[-1]
    assert (call["output_ids"], call["output_spans"], call["thinking_format"]) == (
        [],
        [],
        "think_tags",
    )
    assert session.conversation is not None
    log = session.conversation.log.path
    session.new_conversation("chat")
    session.resume(log)
    assert [t["text"] for t in session.history() if t["role"] == "assistant"] == [""]


CRAFTED = {  # a change to a logged call's output spans that Clarity never writes
    "an unknown kind": lambda spans: spans[0].update(kind="thought"),
    "a range backwards": lambda spans: spans[1].update(tokens=[9, -100000]),
    "a range past the reply": lambda spans: spans[-1].update(
        tokens=[spans[-1]["tokens"][0], spans[-1]["tokens"][1] + 1]
    ),
    "a gap": lambda spans: spans[1].update(
        tokens=[spans[1]["tokens"][0] + 1, spans[1]["tokens"][1]]
    ),
}


@pytest.mark.parametrize("case", list(CRAFTED))
def test_resume_refuses_a_think_tags_span_clarity_doesn_t_write(fetched_root, tokenizers, case):
    session, _ = run(fetched_root, tokenizers("single"), [QWEN])
    session.say("Hello")
    assert session.conversation is not None
    log = session.conversation.log.path

    def crafted(row: dict[str, Any]) -> None:
        if row.get("type") == "call" and "output_spans" in row:
            CRAFTED[case](row["output_spans"])

    rewrite(log, crafted)
    assert records(session, "call")[-1].get("thinking_format") == "think_tags"
    session.new_conversation("chat")
    with pytest.raises(ConfigError) as refused:
        session.resume(log)
    assert "output_spans isn't one Clarity writes" in str(refused.value)
