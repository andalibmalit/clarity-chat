"""The reply to a prefilled call: its text, its split, its stream, its checks and Compare.

The split at every token boundary is tests/test_prefill_oracle.py. The words are made up.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from clarity_chat.commands import Commands
from clarity_chat.session import CancelledBeforeReply, Session
from tests.fakes import FakeBackend
from tests.test_compare import again_with_seed
from tests.test_logprobs import SETTINGS, stand_in_backend
from tests.test_meaning import raised
from tests.test_prefill import done
from tests.test_think_tags import OPENS, run, streamed_as_turned, tokenizers  # noqa: F401
from tests.test_thinking_call import HARMONY_REPLY, chat, quiet, records
from tests.test_thinking_stream import HARMONY_SHAPES, by_part, texts

UNPLACED = (
    "This model's replies don't start this way: part of the prefill is outside its answer "
    "and reasoning."
)


def prefill(session, text: str) -> dict[str, Any]:
    """`/set prefill`, the text read as a TOML string so its edge spaces stay."""
    return done(lambda: Commands(session).run("set", f"prefill {json.dumps(text)}", quiet))


def said(session, text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    Commands(session).run("say", text, events.append)
    return records(session, "call")[-1], events


def turn(session) -> tuple[str, str | None]:
    last = records(session, "turn")[-1]
    return last["text"], last.get("reasoning")


# --- the turn


def test_the_turn_is_the_prefill_then_the_model_s_part(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine.", " Sure."])
    prefill(session, " Well,")
    call, _ = said(session, "Hello")
    assert turn(session) == (" Well, fine.", None)
    assert call["output_text"] == " fine."
    assert call.get("prefill_parts") == [{"kind": "answer", "chars": [0, 6], "text": " Well,"}]
    prefill(session, "")
    call, _ = said(session, "And then?")
    assert " Well, fine." in call["prompt_text"]
    assert "prefill_parts" not in call
    session.close()


def test_a_text_mode_turn_is_the_prefill_then_the_model_s_part(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" up the hill."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    prefill(session, " Jack went")
    said(session, "Once,")
    assert turn(session)[0] == " Jack went up the hill."
    session.close()


# --- a block or channel the prefill opens


@pytest.mark.parametrize("mode", ["ids", "decoded"])
def test_a_think_block_the_prefill_opens_stays_open(fetched_root, tokenizers, mode):  # noqa: F811
    session, _ = run(fetched_root, tokenizers("single"), [" musing.\n</think>\n\nMade-up."], mode)
    prefill(session, "<think>\nMade-up")
    call, events = said(session, "Hello")
    assert turn(session) == ("Made-up.", "Made-up musing.\n")
    assert [p["kind"] for p in call.get("prefill_parts", [])] == ["marker", "reasoning"]
    streamed_as_turned(session, events)
    session.close()


def test_a_harmony_channel_the_prefill_opens_labels_the_model_s_part(
    fetched_root, harmony_tokenizer
):
    model = HARMONY_REPLY.removeprefix("<|channel|>analysis<|message|>")
    session, backend = chat(fetched_root, harmony_tokenizer, [model])
    backend.end = "<|return|>"
    prefill(session, "<|channel|>analysis<|message|>")
    call, events = said(session, "Hello")
    assert turn(session) == ("Made-up answer.", "Made-up reasoning.")
    assert call["checks"].get("prefill_placed") == {"ok": True}
    assert by_part(events, "reasoning") == "Made-up reasoning."
    session.close()


def test_a_gemma4_block_the_prefill_opens_labels_the_model_s_part(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, ["Made-up reasoning.<channel|>Made-up."])
    prefill(session, "<|channel>thought\n")
    said(session, "Hello")
    assert turn(session) == ("Made-up.", "Made-up reasoning.")
    session.close()


# --- the stream


def test_the_stream_starts_with_the_prefill(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    prefill(session, " Well,")
    _, events = said(session, "Hello")
    assert [e["text"] for e in texts(events)][:1] == [" Well,"]
    assert "".join(e["text"] for e in texts(events)) == " Well, fine."
    session.close()


def test_the_stream_gives_the_prefill_s_parts_then_the_model_s(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [" thought.<channel|>Made-up answer."])
    prefill(session, "<|channel>thought\nMade-up")
    _, events = said(session, "Hello")
    first = texts(events)[:1]
    assert [(e["text"], e.get("part")) for e in first] == [("Made-up", "reasoning")]
    answer, reasoning = turn(session)
    assert (by_part(events, "answer"), by_part(events, "reasoning")) == (answer, reasoning)
    assert reasoning == "Made-up thought."
    session.close()


# --- checks.prefill_placed


def test_a_prefill_the_format_can_t_place_is_flagged_and_set_warns(fetched_root, harmony_tokenizer):
    session, backend = chat(fetched_root, harmony_tokenizer, [HARMONY_REPLY])
    backend.end = "<|return|>"
    assert UNPLACED in prefill(session, "Sure.")["notices"]
    call, _ = said(session, "Hello")
    assert call["checks"].get("prefill_placed") == {"ok": False}
    assert "check_failed:prefill_placed" in call["flags"]
    assert UNPLACED not in prefill(session, "<|channel|>final<|message|>Sure.")["notices"]
    session.close()


def test_a_model_with_no_format_places_any_prefill(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    assert UNPLACED not in prefill(session, "<b>Well,")["notices"]
    call, _ = said(session, "Hello")
    assert call["checks"].get("prefill_placed") == {"ok": True}
    assert not [f for f in call["flags"] if "prefill_placed" in f]
    session.close()


def test_set_places_a_prefill_in_a_block_the_template_opens(fetched_root, tokenizers):  # noqa: F811
    """The notice reads the next prompt as the call will, its messages placed, so a
    prefill that closes the template's block is reasoning, then the answer."""
    session, _ = run(fetched_root, tokenizers("single", OPENS), [" Made-up."])
    assert UNPLACED not in prefill(session, "Made-up musing.</think>\n\nSure,")["notices"]
    call, _ = said(session, "Hello")
    assert call["checks"].get("prefill_placed") == {"ok": True}
    session.close()


def test_set_leaves_a_prefill_ending_inside_a_block_s_label_to_the_reply(
    fetched_root, gemma_tokenizer
):
    """The reply's first IDs decide whether a Gemma block starts with its label, so a
    prefill that ends partway through it isn't yet outside the answer and reasoning."""
    session, _ = chat(fetched_root, gemma_tokenizer, ["ght\nMade-up.<channel|>Sure."])
    assert UNPLACED not in prefill(session, "<|channel>thou")["notices"]
    assert UNPLACED in prefill(session, "<|channel>notes\nZorp")["notices"]
    session.close()


def test_an_empty_model_part_after_a_prefill_isn_t_an_empty_reply(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" "])
    prefill(session, " Well,")
    call, _ = said(session, "Hello")
    assert turn(session) == (" Well, ", None)
    assert "empty_reply" not in call["flags"]
    session.close()


@pytest.mark.parametrize("tokenizer", ["chat_tokenizer", "gemma_tokenizer"])
def test_a_cancel_before_the_first_token_shows_no_prefill(fetched_root, request, tokenizer):
    session, backend = chat(fetched_root, request.getfixturevalue(tokenizer), [" fine."])
    prefill(session, " Well,")
    cancel = threading.Event()
    backend.on_call = cancel.set
    shown: list[str] = []

    def on_text(text: str, part: str | None) -> None:
        shown.append(text)

    refused = raised(lambda: session.say("Hello", on_text=on_text, cancel=cancel))
    assert isinstance(refused, CancelledBeforeReply), refused
    assert shown == []
    session.close()


# --- checks.reply_seam, on Transformers


class DropsALeadingSpace:
    """A tokenizer whose decode drops the leading space of the text it gives, as some do."""

    def __init__(self, tok):
        self.tok = tok

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def decode(self, ids, **kwargs):
        text = self.tok.decode(ids, **kwargs)
        return text.removeprefix(" ")


def seam_call(tiny_tokenizer, stop=(), drops=False):
    torch = pytest.importorskip("torch")
    backend = stand_in_backend(torch, tiny_tokenizer)
    model = tiny_tokenizer.encode(" fine. Then more.")
    backend.model.steps = [*model, 257]
    if drops:
        backend.tokenizer = DropsALeadingSpace(backend.tokenizer)
    prompt = tiny_tokenizer.encode("Say: Well,")
    settings = {**SETTINGS, "logprobs": 0, "max_tokens": 32, "prefill": " Well,"}
    return backend.complete(prompt, settings, list(stop))


def test_the_seam_check_passes_when_the_reply_joins_the_prompt(tiny_tokenizer):
    result = seam_call(tiny_tokenizer)
    assert result.checks.get("reply_seam", {}).get("ok") is True
    assert not [f for f in result.flags if "reply_seam" in f]


def test_the_seam_check_fails_when_decoding_drops_the_reply_s_space(tiny_tokenizer):
    result = seam_call(tiny_tokenizer, drops=True)
    assert result.checks.get("reply_seam", {}).get("ok") is False
    assert "check_failed:reply_seam" in result.flags


def test_the_seam_check_reads_the_reply_before_a_stop_string_cuts_it(tiny_tokenizer):
    result = seam_call(tiny_tokenizer, stop=["en m"])
    assert result.text == " fine. Th"
    assert result.checks.get("reply_seam", {}).get("ok") is True


# --- Compare


def pair_of(session) -> dict[str, Any]:
    result = Commands(session).run("compare", "", quiet)
    (pair,) = result["pairs"]
    return {**pair, "groups": [g["settings"] for g in result["groups"]]}


def same_seed(session, temperature: str | None = None, text: str | None = None):
    if temperature is not None:
        session.set_setting("temperature", temperature)
    if text is not None:
        prefill(session, text)
    again_with_seed(session, 42)


def test_compare_counts_the_shared_prefill_in_the_place(fetched_root, chat_tokenizer):
    plain, _ = chat(fetched_root, chat_tokenizer, ["Abcdefgh.", "AbcdeXgh."])
    plain.say("Hello")
    same_seed(plain, temperature="0.9")
    base = pair_of(plain)
    plain.close()
    session, _ = chat(fetched_root, chat_tokenizer, ["Abcdefgh.", "AbcdeXgh."])
    prefill(session, " Well,")
    session.say("Hello")
    same_seed(session, temperature="0.9")
    pair = pair_of(session)
    first = records(session, "call")[-2]
    start, end = first["message_spans"][-1]["tokens"]
    assert pair["first_different_char"] == base["first_different_char"] + len(" Well,")
    assert pair["first_different_token"] == base["first_different_token"] + end - start
    session.close()


def test_compare_puts_two_prefills_in_two_groups_and_finds_where_they_part(
    fetched_root, chat_tokenizer
):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine.", " fine."])
    prefill(session, " Very")
    session.say("Hello")
    same_seed(session, text=" Quite")
    pair = pair_of(session)
    assert pair["groups"] == [{"prefill": " Very"}, {"prefill": " Quite"}]
    assert pair["first_different_token"] is not None
    assert (pair["first_different_char"], pair["prefix"]) == (1, False)
    session.close()


# --- prefilled


def test_prefilled_counts_two_reasoning_messages_as_the_turn_joins_them(
    fetched_root, harmony_tokenizer
):
    whole = HARMONY_SHAPES["two reasoning messages"]
    session, backend = chat(fetched_root, harmony_tokenizer, ["ne."])
    backend.end = "<|return|>"
    prefill(session, whole.removesuffix("ne."))
    said(session, "Hello")
    assert turn(session) == ("Done.", "First.\n\nSecond.")
    assert session.history()[-1].get("prefilled") == {"answer": 2, "reasoning": 15}
    session.close()


def test_history_and_compare_rows_count_the_characters_you_supplied(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [", made-up answer."])
    prefill(session, "<|channel>thought\nMade-up thought.<channel|>Sure")
    said(session, "Hello")
    rows = session.history()
    assert rows[-1].get("prefilled") == {"answer": 4, "reasoning": 16}
    assert "prefilled" not in rows[0]
    replies = Commands(session).run("compare", "", quiet)["replies"]
    assert replies[-1].get("prefilled") == {"answer": 4, "reasoning": 16}
    session.close()


def test_a_reply_with_no_prefill_has_no_prefilled_count(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine.", " fine."])
    said(session, "Hello")
    prefill(session, " Well,")
    said(session, "And then?")
    rows = session.history()
    assert [r.get("prefilled") for r in rows if r["role"] == "assistant"] == [
        None,
        {"answer": 6, "reasoning": 0},
    ]
    session.close()


def test_a_think_tag_split_across_the_seam_is_read_as_one(fetched_root, tokenizers):  # noqa: F811
    """Think tags are cut by character, so a tag begun in the prefill and ended by the
    model is a marker. The label formats read IDs, where it isn't."""
    session, _ = run(
        fetched_root, tokenizers("single"), ["nk>\nMade-up musing.\n</think>\n\nMade-up."]
    )
    prefill(session, "<thi")
    call, _ = said(session, "Hello")
    assert turn(session) == ("Made-up.", "Made-up musing.\n")
    assert [p["kind"] for p in call["prefill_parts"]] == ["marker"]
    session.close()
