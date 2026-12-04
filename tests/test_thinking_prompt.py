"""The next prompt on a thinking model: each earlier reply's reasoning goes to the chat
template as `reasoning_content`, and the template decides what to render. When a chat starts,
Clarity renders a probe to say what the template does with it.

The real templates are gpt-oss's and Gemma 4's (tests/fixtures), on made-up tokenizers that
hold each format's markers; the replies' words are made up.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from clarity_chat.cli import format_settings
from clarity_chat.commands import settings_view
from clarity_chat.profiles import ConfigError
from clarity_chat.render import Tokenizer, chat_messages, render_chat
from clarity_chat.session import Session
from tests.conftest import (
    CHAT_PROFILE,
    FIXTURES,
    GEMMA_MARKERS,
    HARMONY_MARKERS,
    TOY_TEMPLATE,
    build_tokenizer,
)
from tests.fakes import FakeBackend
from tests.test_thinking_call import GEMMA_REPLY, HARMONY_REPLY

DROPPED = (
    "Earlier replies' reasoning: left out of the prompt by this model's chat template, "
    "in a plain chat."
)
KEPT = (
    "Earlier replies' reasoning: kept in the prompt by this model's chat template, in a plain chat."
)
REJECT = "A made-up rule: a system message comes first."

# Made-up templates on the toy's shape: one renders each message's reasoning before its
# content; one refuses messages that don't start with a system message.
KEEPING = (
    "{% for m in messages %}<{{ m.role }}>"
    "{% if m.reasoning_content %}[{{ m.reasoning_content }}]{% endif %}{{ m.content }}</s>"
    "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
)
REJECTING = (
    f"{{% if messages[0].role != 'system' %}}{{{{ raise_exception('{REJECT}') }}}}{{% endif %}}"
    + TOY_TEMPLATE
)
# Says whether a message came with the field at all, even empty.
FIELD = (
    "{% for m in messages %}<{{ m.role }}>"
    "{% if 'reasoning_content' in m %}(field){% endif %}{{ m.content }}</s>"
    "{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
)


def real(folder: Path, model: str) -> Tokenizer:
    template = (FIXTURES / model / "chat_template.jinja").read_text(encoding="utf-8")
    if model == "gpt-oss-20b":
        return build_tokenizer(folder, None, False, template, HARMONY_MARKERS, "<|return|>")
    return build_tokenizer(folder, None, False, template, GEMMA_MARKERS, "<turn|>")


def made_up(folder: Path, template: str) -> Tokenizer:
    return build_tokenizer(folder, True, True, template, GEMMA_MARKERS, "<turn|>")


REPLY = {"gpt-oss-20b": HARMONY_REPLY, "gemma-4-e4b": GEMMA_REPLY}


def chat(root: Path, tokenizer: Tokenizer, replies: list[str], backend: FakeBackend | None = None):
    """A chat on "dated", the test profile with a pinned date, since gpt-oss's template
    writes one."""
    text = 'template_date = "2026-11-30"\n' + CHAT_PROFILE.replace("16", "400")
    (root / "profiles" / "dated.toml").write_text(text, encoding="utf-8")
    backend = backend or FakeBackend(replies, tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    session.new_conversation("dated")
    return session, backend


def conversation_record(session: Session) -> dict[str, Any]:
    assert session.conversation is not None
    lines = session.conversation.log.path.read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r.get("type") == "conversation"][-1]


class Untexted(FakeBackend):
    """Sends no text beside its IDs, so each span's text is decoded."""

    def complete(self, *args, **kwargs):
        result = super().complete(*args, **kwargs)
        result.token_texts = []
        return result


class Marked(FakeBackend):
    """Writes the text of a harmony channel marker at the start of the reasoning or the
    answer, beside an ordinary ID."""

    def __init__(self, part: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.part = part

    def complete(self, *args, **kwargs):
        result = super().complete(*args, **kwargs)
        starts = [i for i, text in enumerate(result.token_texts) if text == "M"]  # "Made-up"
        at = starts[0 if self.part == "reasoning" else 1]
        result.token_texts[at] = "<|channel|>final<|message|>M"
        result.text = "".join(result.token_texts)
        return result


class InReasoning(FakeBackend):
    """Writes Gemma's channel marker as text at the reasoning's start, beside an ordinary ID,
    as llama-server's chunk text can."""

    def complete(self, *args, **kwargs):
        result = super().complete(*args, **kwargs)
        if "M" in result.token_texts:  # "Made-up", the reasoning's first word
            result.token_texts[result.token_texts.index("M")] = "<|channel>M"
            result.text = "".join(result.token_texts)
        return result


# --- the two real templates


@pytest.mark.parametrize("model", ["gpt-oss-20b", "gemma-4-e4b"])
@pytest.mark.parametrize("backend", [FakeBackend, Untexted], ids=["ids' texts", "decoded"])
def test_each_real_template_leaves_earlier_reasoning_out(fetched_root, tmp_path, model, backend):
    tokenizer = real(tmp_path, model)
    replies = [REPLY[model], "Made-up again."]
    session, fake = chat(fetched_root, tokenizer, [], backend(replies, tokenizer=tokenizer))
    first = session.say("Hello").turn
    assert (first.text, first.reasoning) == ("Made-up answer.", "Made-up reasoning.")
    record = session.say("And?").record
    assert session.conversation is not None
    profile = session.conversation.profile
    turns = [("user", "Hello"), ("assistant", "Made-up answer."), ("user", "And?")]
    assert record["prompt_text"] == render_chat(tokenizer, profile, turns)  # no field
    assert "Made-up reasoning." not in record["prompt_text"]
    spans = record["message_spans"]
    assert isinstance(spans, list), spans
    if model == "gpt-oss-20b":  # the earlier reply ends as a message, not a reply
        reply = [s for s in spans if s.get("role") == "assistant"][0]
        ids = record["prompt_ids"]
        assert ids[reply["tokens"][1]] == tokenizer.tok.convert_tokens_to_ids("<|end|>")
        assert tokenizer.tok.convert_tokens_to_ids("<|return|>") not in ids
    assert conversation_record(session).get("earlier_reasoning") == "dropped"
    assert DROPPED in format_settings(settings_view(session))


def test_gemma_with_thinking_off_still_splits_a_reply_that_thinks(fetched_root, tmp_path):
    """Gemma 4 with `enable_thinking = false` can think anyway: its calls still carry the
    format and spans, and such a reply's reasoning is off its turn and out of the next prompt."""
    tokenizer = real(tmp_path, "gemma-4-e4b")
    off = CHAT_PROFILE.replace("16", "400").replace(
        "[settings]", "template_kwargs = { enable_thinking = false }\n\n[settings]"
    )
    (fetched_root / "profiles" / "think-off.toml").write_text(off, encoding="utf-8")
    backend = FakeBackend([GEMMA_REPLY, "Made-up again."], tokenizer=tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    session.new_conversation("think-off")
    assert session.conversation is not None
    assert session.conversation.profile.template_kwargs == {"enable_thinking": False}
    outcome = session.say("Hello")
    assert outcome.turn is not None
    assert (outcome.turn.text, outcome.turn.reasoning) == ("Made-up answer.", "Made-up reasoning.")
    record = session.say("And?").record
    for call in (outcome.record, record):
        assert call.get("thinking_format") == "gemma4" and call.get("output_spans"), call
    assert "<|think|>" not in record["prompt_text"]  # the template took thinking off
    assert "Made-up reasoning." not in record["prompt_text"]
    assert "Made-up answer." in record["prompt_text"]


@pytest.mark.parametrize("part", ["reasoning", "answer"])
def test_gpt_oss_s_template_stops_on_a_channel_marker_in_an_earlier_reply(
    fetched_root, tmp_path, part
):
    """The template reads the reasoning as `thinking`, the name Transformers gives it too,
    and refuses the marker's text there as it does in the content."""
    tokenizer = real(tmp_path, "gpt-oss-20b")
    backend = Marked(part, [HARMONY_REPLY, "Made-up again."], tokenizer=tokenizer)
    session, _ = chat(fetched_root, tokenizer, [], backend)
    turn = session.say("Hello").turn
    assert "<|channel|>final<|message|>" in (turn.reasoning if part == "reasoning" else turn.text)
    with pytest.raises(ConfigError, match="the chat template failed: TemplateError: You have"):
        session.say("And?")


def test_an_answer_cut_off_while_reasoning_renders_empty(fetched_root, tmp_path):
    tokenizer = real(tmp_path, "gpt-oss-20b")
    session, _ = chat(fetched_root, tokenizer, [HARMONY_REPLY, "Made-up again."])
    session.set_setting("max_tokens", "40")
    turn = session.say("Hello").turn
    assert turn.text == "" and turn.reasoning
    session.set_setting("max_tokens", "400")
    record = session.say("And?").record
    assert "<|start|>assistant<|channel|>final<|message|><|end|>" in record["prompt_text"]
    assert turn.reasoning not in record["prompt_text"]


# --- made-up templates


def test_a_template_that_keeps_the_reasoning_renders_it(fetched_root, tmp_path):
    tokenizer = made_up(tmp_path, KEEPING)
    session, _ = chat(fetched_root, tokenizer, [GEMMA_REPLY, "Made-up again."])
    session.say("Hello")
    record = session.say("And?").record
    assert "<assistant>[Made-up reasoning.]Made-up answer.</s>" in record["prompt_text"]
    assert record["message_spans"] == {
        "unavailable": "the chat template writes message 3's reasoning into the prompt"
    }
    assert conversation_record(session).get("earlier_reasoning") == "kept"
    assert KEPT in format_settings(settings_view(session))


def test_the_room_counts_the_reasoning_a_template_keeps(fetched_root, tmp_path):
    """Attaching a document counts the next prompt, and bounds it by its frame, before any
    send: both must hold the earlier reasoning the prompt will hold."""
    tokenizer = made_up(tmp_path, KEEPING)
    session, _ = chat(fetched_root, tokenizer, [GEMMA_REPLY, "Made-up again."])
    session.say("Hello")
    room = session.room()
    counted, frame_bytes = room.tokens("x"), room.frame_bytes
    record = session.say("x").record
    assert "[Made-up reasoning.]" in record["prompt_text"]
    assert counted == len(record["prompt_ids"])
    # The frame is the prompt with an empty message, so its bytes are the prompt's less "x".
    assert frame_bytes == len(record["prompt_text"].encode("utf-8")) - 1


@pytest.mark.parametrize("keeps", [True, False], ids=["kept", "dropped"])
def test_control_token_text_in_reasoning_the_template_keeps_is_flagged(
    fetched_root, tmp_path, keeps
):
    tokenizer = made_up(tmp_path, KEEPING if keeps else TOY_TEMPLATE)
    backend = InReasoning([GEMMA_REPLY, "Made-up again."], tokenizer=tokenizer)
    session, _ = chat(fetched_root, tokenizer, [], backend)
    assert session.say("Hello").turn.reasoning == "<|channel>Made-up reasoning."
    record = session.say("And?").record
    assert ("[<|channel>Made-up reasoning.]" in record["prompt_text"]) is keeps
    found = {"in": "turn 2 (reasoning)", "tokens": ["<|channel>"]}
    assert (found in record["special_tokens_in_content"]) is keeps, record
    assert ("special_tokens_in_content" in record["flags"]) is keeps, record["flags"]


def test_the_probe_gives_an_undated_log_s_profile_a_date(fetched_root, tmp_path):
    """A log's profile from before Clarity pinned the date is prepared without one, and the
    probe still renders a template that writes the date."""
    tokenizer = made_up(tmp_path, '{{ strftime_now("%Y") }}' + KEEPING)
    backend = FakeBackend([], tokenizer=tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    profile = session.prepare("chat", refuse_undated=False).profile
    assert (profile.date, profile.writes_date) == (None, True)
    assert profile.earlier_reasoning == "kept"


def test_a_template_that_rejects_the_probe_still_starts_the_chat(fetched_root, tmp_path):
    tokenizer = made_up(tmp_path, REJECTING)
    session, _ = chat(fetched_root, tokenizer, [GEMMA_REPLY])
    assert session.say("Hello").turn.text == "Made-up answer."
    reason = f"TemplateError: {REJECT}"
    assert conversation_record(session).get("earlier_reasoning") == {"unknown": reason}
    line = f"Earlier replies' reasoning: Clarity couldn't tell ({reason})."
    assert line in format_settings(settings_view(session))


def test_a_turn_with_no_reasoning_sends_no_field(fetched_root, tmp_path):
    tokenizer = made_up(tmp_path, FIELD)
    session, _ = chat(fetched_root, tokenizer, ["Made-up, no thought.", GEMMA_REPLY, "Again."])
    session.say("Hello")
    session.say("And?")
    record = session.say("Then?").record
    assert record["prompt_text"].count("(field)") == 1
    assert "<assistant>(field)Made-up answer.</s>" in record["prompt_text"]


def test_messages_with_no_reasoning_are_today_s(fetched_root, tmp_path):
    session, _ = chat(fetched_root, made_up(tmp_path, FIELD), [])
    assert session.conversation is not None
    turns = [("user", "Hi"), ("assistant", "Hello.")]
    assert chat_messages(session.conversation.profile, turns) == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
    ]


def test_a_resumed_chat_renders_its_earlier_reasoning_again(fetched_root, tmp_path):
    tokenizer = made_up(tmp_path, KEEPING)
    session, _ = chat(fetched_root, tokenizer, [GEMMA_REPLY, "Made-up again."])
    session.say("Hello")
    session.say("And?")
    assert session.conversation is not None
    log = session.conversation.log.path
    session.new_conversation("dated")
    record = session.resume(log)
    assert record["render"] is not None and record["render"]["identical"], record["render"]


def test_no_probe_without_a_format_or_in_text_mode(fetched_root, chat_tokenizer, tmp_path):
    session, _ = chat(fetched_root, chat_tokenizer, [" R1."])
    assert "earlier_reasoning" not in conversation_record(session)
    assert "Earlier replies' reasoning" not in format_settings(settings_view(session))
    gemma = made_up(tmp_path, KEEPING)
    backend = FakeBackend([" R1."], tokenizer=gemma)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: gemma)
    session.new_conversation("text")
    assert "earlier_reasoning" not in conversation_record(session)
