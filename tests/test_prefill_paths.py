"""A prefilled call on the paths around it: replay, resume and a switch, /regen same,
/sweep, the plain and Inspect exports, `clarity run`, and a tracked call's reading.

The reply itself is tests/test_prefill_reply.py. The words are made up.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import web
from clarity_chat.commands import Commands
from clarity_chat.export import export_log
from clarity_chat.export_inspect import export_chat
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import ContextError, Session, prefill_ids
from tests.fakes import FakeBackend
from tests.test_batch import batch  # noqa: F401
from tests.test_export import read_export, without_spans
from tests.test_golden import golden, golden_tokenizer, steerable  # noqa: F401
from tests.test_meaning import raised
from tests.test_prefill import done
from tests.test_prefill_reply import prefill, said
from tests.test_steering import steer_root
from tests.test_think_tags import rewrite, run, tokenizers  # noqa: F401
from tests.test_thinking_call import chat, quiet, records
from tests.test_track_profile import tracked
from tests.test_track_reading import CALM_AT_2

SEAM = "<think>\nMade-up"  # a prefill that opens a think block
MODEL = " musing.\n</think>\n\nMade-up."  # the model's part after it
PREFILLED = "This call's prompt ends with its prefill, so that's the prefill's last token."


def log_of(session: Session) -> Path:
    assert session.conversation is not None
    return session.conversation.log.path


def resumed(root, tokenizer, log: Path) -> tuple[Session, dict[str, Any]]:
    """A new session on `log`, and what its resume returned."""
    backend = FakeBackend([" More."], tokenizer=tokenizer)
    fresh = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    return fresh, done(lambda: fresh.resume(log))


def prefill_span(spans: Any) -> list[dict[str, Any]]:
    return [s for s in spans if s.get("kind") == "prefill"] if isinstance(spans, list) else []


# --- replay


def test_a_prefilled_call_replays_its_ids_and_splits_the_same(fetched_root, tokenizers):  # noqa: F811
    tokenizer = tokenizers("single")
    session, _ = run(fetched_root, tokenizer, [MODEL])
    prefill(session, SEAM)
    call, _ = said(session, "Hello")
    backend = FakeBackend([MODEL], tokenizer=tokenizer)
    backend.by_id = backend.texts_by_id = True
    fresh = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    replayed = done(lambda: fresh.replay(log_of(session), call["call_id"]))
    assert backend.calls[-1]["token_ids"] == call["prompt_ids"]
    assert replayed["identical"]
    assert "split_differs" not in replayed["flags"]
    assert replayed["checks"]["prefill_placed"] == {"ok": True}
    assert replayed["output_spans"] == call["output_spans"]
    assert replayed.get("prefill_parts") == call["prefill_parts"]


# --- resume and a switch


def test_resume_re_renders_the_current_reply_with_its_own_prefill(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    prefill(session, " Well,")
    call, _ = said(session, "Hello")
    prefill(session, "")  # the chat's prefill now isn't the reply's
    session.close()
    _, record = resumed(fetched_root, chat_tokenizer, log_of(session))
    assert record["render"] == {"call_id": call["call_id"], "identical": True}


def test_a_switch_to_a_prefilled_reply_re_renders_it_with_its_prefill(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine.", " Sure."])
    prefill(session, " Well,")
    first, _ = said(session, "Hello")
    prefill(session, "")
    session.regen()
    session.close()
    fresh, record = resumed(fetched_root, chat_tokenizer, log_of(session))
    assert record["render"]["identical"]  # the reply with no prefill
    _, render = done(lambda: fresh.switch(first["turn_id"]))
    assert render == {"call_id": first["call_id"], "identical": True}


def test_resume_of_each_older_golden_log_lists_prefill_as_filled(
    golden,  # noqa: F811
    steerable,  # noqa: F811
    golden_tokenizer,  # noqa: F811
):
    start = next(read_records(golden))
    session = Session(
        steerable,
        backend=FakeBackend([" More."], tokenizer=golden_tokenizer),
        tokenizer_loader=lambda r, v: golden_tokenizer,
    )
    record = done(lambda: session.resume(golden))
    filled = [e for e in record["settings_differ_today"] if e["name"] == "prefill"]
    if "prefill" in start["settings"]:  # a log written since the setting
        assert filled == []
    else:
        assert [(e["logged"], e["today"]["value"]) for e in filled] == [(None, "")]


SPOILED = {  # prefill_parts as a hand-edited log might hold them
    "not a list": lambda parts: "made up",
    "a kind Clarity doesn't write": lambda parts: [{**parts[0], "kind": "made up"}],
    "characters past the prefill": lambda parts: [
        {**parts[0], "chars": [0, parts[0]["chars"][1] + 1]}
    ],
    "text that isn't the prefill's": lambda parts: [{**parts[0], "text": "Made up"}],
    "none for a prefill": lambda parts: [],
    "a part that starts past the last": lambda parts: [
        {**parts[0], "chars": [1, parts[0]["chars"][1]], "text": parts[0]["text"][1:]}
    ],
    "missing on a reply": lambda parts: MISSING,
}
MISSING = object()  # the field left out


@pytest.mark.parametrize("case", list(SPOILED))
def test_resume_refuses_prefill_parts_clarity_doesn_t_write(fetched_root, chat_tokenizer, case):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    prefill(session, " Well,")
    said(session, "Hello")
    session.close()

    def spoil(row: dict[str, Any]) -> None:
        if row.get("type") == "call" and "prefill_parts" in row:
            row["prefill_parts"] = SPOILED[case](row["prefill_parts"])
            if row["prefill_parts"] is MISSING:
                del row["prefill_parts"]

    rewrite(log_of(session), spoil)
    fresh = Session(
        fetched_root,
        backend=FakeBackend([" More."], tokenizer=chat_tokenizer),
        tokenizer_loader=lambda r, v: chat_tokenizer,
    )
    refused = raised(lambda: fresh.resume(log_of(session)))
    assert isinstance(refused, ConfigError), refused
    assert "prefill_parts isn't one Clarity writes" in str(refused)


# --- /regen same and /sweep


def test_regen_same_after_set_prefill_makes_one_reply_per_seed(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    c.run("regen", "", quiet)
    seeds = [call["settings"]["seed"]["value"] for call in records(session, "call")]
    prefill(session, " Well,")
    result = done(lambda: c.run("regen", "same", quiet))
    assert result["seeds"] == seeds
    made = records(session, "call")[-2:]
    assert [m["settings"]["seed"]["value"] for m in made] == seeds
    assert [m["settings"]["prefill"]["value"] for m in made] == [" Well,"] * 2
    assert all(m["prompt_text"].endswith(" Well,") for m in made)


def test_a_prefill_sweep_takes_quoted_values_and_puts_the_setting_back(
    fetched_root, chat_tokenizer
):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    had = session.conversation.settings["prefill"].to_json()  # type: ignore[union-attr]
    result = done(lambda: c.run("sweep", 'prefill "Well," " So, then"', quiet))
    assert [v["value"] for v in result["values"]] == ["Well,", " So, then"]
    made = records(session, "call")[-2:]
    assert [m["settings"]["prefill"]["value"] for m in made] == ["Well,", " So, then"]
    assert made[1]["prompt_text"].endswith(" So, then")
    assert result["setting"] == had
    assert session.conversation is not None
    assert "prefill" not in session.conversation.chat_settings


def test_an_unquoted_prefill_value_in_a_sweep_is_one_word(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    result = done(lambda: c.run("sweep", "prefill Well, So", quiet))
    assert [v["value"] for v in result["values"]] == ["Well,", "So"]


def test_a_prefill_sweep_reads_each_value_as_set_does(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    result = done(lambda: c.run("sweep", "prefill \"Sure.\\n\" 'C:\\x' Well,", quiet))
    assert [v["value"] for v in result["values"]] == ["Sure.\n", "C:\\x", "Well,"]


def test_a_prefill_sweep_refuses_a_value_that_isn_t_one_toml_string(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    refused = raised(lambda: c.run("sweep", 'prefill "C:\\Users" Well,', quiet))
    assert isinstance(refused, ConfigError), refused
    assert "isn't one TOML string" in str(refused)
    assert len(records(session, "call")) == 1


def test_a_prefill_sweep_with_a_quote_left_open_is_refused(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    refused = raised(lambda: c.run("sweep", 'prefill "Well, So', quiet))
    assert isinstance(refused, ConfigError), refused
    assert str(refused) == (
        '/sweep: a quote in the values isn\'t closed. Close it, as in /sweep prefill "Well," "So,".'
    )
    assert len(records(session, "call")) == 1


def test_a_prefill_sweep_value_can_hold_an_escaped_double_quote(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    result = done(lambda: c.run("sweep", 'prefill "He said \\"no\\"." Well,', quiet))
    assert [v["value"] for v in result["values"]] == ['He said "no".', "Well,"]


def test_a_prefill_sweep_takes_a_multi_line_string_as_set_does(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    result = done(lambda: c.run("sweep", "prefill \"\"\"x y\"\"\" '''a 'b' c'''", quiet))
    assert [v["value"] for v in result["values"]] == ["x y", "a 'b' c"]


@pytest.mark.parametrize("glued", ['"Well,"then', "'Well,'then", '"a""b"'])
def test_a_prefill_sweep_refuses_text_right_after_a_closing_quote(
    fetched_root, chat_tokenizer, glued
):
    """/set refuses more text after a quoted prefill, so /sweep does too, rather than
    splitting it into two values."""
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    said(session, "Hello")
    refused = raised(lambda: c.run("sweep", f"prefill {glued} So", quiet))
    assert isinstance(refused, ConfigError), refused
    assert str(refused) == (
        f"/sweep: {glued} has text right after its closing quote. Put a space between "
        'values, as in /sweep prefill "Well," "So,".'
    )
    assert len(records(session, "call")) == 1


def test_a_prefill_too_long_to_fit_stops_the_sweep_before_anything(fetched_root, chat_tokenizer):
    session, backend = chat(fetched_root, chat_tokenizer, [" fine."])
    c = Commands(session)
    call, _ = said(session, "Hello")
    room = backend.n_ctx - len(call["prompt_ids"]) - 1  # a call needs one token spare
    session.set_setting("max_tokens", str(room))  # fits with no prefill, and only so
    refused = raised(lambda: c.run("sweep", 'prefill "" "Well, then"', quiet))
    assert isinstance(refused, ContextError), refused
    assert len(records(session, "call")) == 1


# --- the exports


def test_an_export_row_carries_the_prefill_parts_and_span(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    prefill(session, " Well,")
    call, _ = said(session, "Hello")
    log = log_of(session)
    _, (row,) = read_export(Path(export_log(session, log)["path"]))
    assert row.get("prefill_parts") == call["prefill_parts"]
    assert prefill_span(row["message_spans"]) == prefill_span(call["message_spans"]) != []
    # a call logged with no message spans gets them derived, the prefill's too
    without_spans(log)
    _, (row,) = read_export(Path(export_log(session, log)["path"]))
    assert prefill_span(row["message_spans"]) == prefill_span(call["message_spans"]), row[
        "message_spans"
    ]


def the_sample(session: Session) -> Any:
    """The one sample of the chat's Inspect export."""
    from inspect_ai.log import read_eval_log

    samples = read_eval_log(export_chat(session, log_of(session))["path"]).samples
    assert samples is not None and len(samples) == 1, samples
    return samples[0]


def test_an_inspect_sample_has_the_prefill_as_its_last_input_message(
    fetched_root,
    chat_tokenizer,
):
    session, _ = chat(fetched_root, chat_tokenizer, [" fine."])
    prefill(session, " Well,")
    call, _ = said(session, "Hello")
    sample = the_sample(session)
    *asked, reply = sample.messages
    [span] = prefill_span(call["message_spans"])
    assert [(m.role, m.text) for m in asked[-2:]] == [("user", "Hello"), ("assistant", " Well,")]
    assert asked[-1].metadata == {"clarity": span}
    assert (reply.role, reply.text) == ("assistant", " fine.")  # the model's part
    assert sample.metadata["prefill_parts"] == call["prefill_parts"]


def test_an_inspect_sample_s_reply_is_the_model_s_part_of_its_reasoning_and_answer(
    fetched_root,
    tokenizers,  # noqa: F811
):
    from inspect_ai.model import ContentReasoning, ContentText

    session, _ = run(fetched_root, tokenizers("single"), [MODEL])
    prefill(session, SEAM)
    said(session, "Hello")
    *asked, reply = the_sample(session).messages
    assert asked[-1].text == SEAM
    reasoning, answer = reply.content
    assert isinstance(reasoning, ContentReasoning) and isinstance(answer, ContentText), (
        reply.content
    )
    assert (reasoning.reasoning, answer.text) == (" musing.\n", "Made-up.")


HARMONY_ONE = "<|channel|>analysis<|message|>Made-up one.<|end|><|start|>assistant"


@pytest.mark.parametrize(
    ("given", "model", "expected"),
    [
        (  # two reasoning messages and the answer's start are yours
            HARMONY_ONE + "<|channel|>analysis<|message|>Made-up two.<|end|><|start|>assistant"
            "<|channel|>final<|message|>So",
            " on.",
            [("text", " on.")],
        ),
        (  # the model goes on in your second reasoning message
            HARMONY_ONE + "<|channel|>analysis<|message|>Made-up",
            " two.<|end|><|start|>assistant<|channel|>final<|message|>Made-up answer.",
            [("reasoning", " two."), ("text", "Made-up answer.")],
        ),
    ],
    ids=["all your reasoning", "reasoning goes on"],
)
def test_an_inspect_sample_s_reply_is_the_model_s_part_of_two_reasoning_messages(
    fetched_root, harmony_tokenizer, given, model, expected
):
    session, _ = run(fetched_root, harmony_tokenizer, [model])
    prefill(session, given)
    said(session, "Hello")
    *_, reply = the_sample(session).messages
    content = [reply.content] if isinstance(reply.content, str) else reply.content
    shown = [("text", c) if isinstance(c, str) else (c.type, getattr(c, c.type)) for c in content]
    assert shown == expected


# --- clarity run


def with_prefill(root: Path, name: str, text: str, size: int | None = None) -> None:
    profile = root / "profiles" / f"{name}.toml"
    body = profile.read_text(encoding="utf-8").replace(
        "[settings]", f"[settings]\nprefill = {text}"
    )
    profile.write_text((f"ctx_size = {size}\n" if size else "") + body, encoding="utf-8")


def test_a_run_s_profile_prefill_is_in_every_call(batch, fetched_root):  # noqa: F811
    with_prefill(fetched_root, "text", '" Once"')
    _, run_dir, backend, _ = batch()
    calls = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "call"]
    on_text = [c for c in calls if c["profile"]["name"] == "text"]
    assert len(on_text) == 2
    for call in on_text:
        assert call["settings"]["prefill"] == {"value": " Once", "origin": "profile"}
        assert call["prompt_text"].endswith(" Once")
        assert call["prefill_parts"] == [{"kind": "answer", "chars": [0, 5], "text": " Once"}]


def test_a_run_s_fit_check_counts_the_prefill(batch, fetched_root):  # noqa: F811
    _, run_dir, _, _ = batch(profile_names=("text",))
    calls = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "call"]
    size = (
        max(len(c["prompt_ids"]) for c in calls) + 16 + 1
    )  # max_tokens 16, and the one token spare: just fits
    shutil.rmtree(fetched_root / "runs")
    with_prefill(fetched_root, "text", '" Once upon a time, long ago"', size)
    refused = raised(lambda: batch(profile_names=("text",), n_ctx=size))
    assert isinstance(refused, ConfigError), refused
    assert "with profile text is" in str(refused), refused
    assert not (fetched_root / "runs").exists()


# --- a tracked call


@pytest.fixture
def on_transformers(root, chat_tokenizer) -> Session:
    """The tiny model's project on a fake Transformers backend, as the tracking tests have it."""
    steer_root(root)
    backend = FakeBackend([" Hi."] * 4, tokenizer=chat_tokenizer)
    backend.name = "transformers"
    return Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)


def test_a_prefilled_tracked_call_reads_first_at_the_prefill_s_last_token(on_transformers):
    session = on_transformers
    session.new_conversation(tracked(session.root, [CALM_AT_2]))
    prefill(session, " Well,")
    record = session.say("A made-up message.").record
    given = prefill_ids(record, session.tokenizer)
    sent = session.backend.calls[-1]["token_ids"]
    # Value 0 is read at the prompt's last token, which is the prefill's.
    assert given and sent[-len(given) :] == given
    section = web.track_section(record)
    assert section is not None
    lines = section["lines"]
    assert lines[0].startswith("Before the reply:")
    assert lines[1] == PREFILLED
    # with no prefill, no such line
    prefill(session, "")
    record = session.say("Another made-up message.").record
    section = web.track_section(record)
    assert section is not None and PREFILLED not in section["lines"]


def test_resume_refuses_a_logged_prefill_ending_partway_through_a_stop_string(
    fetched_root, tiny_tokenizer
):
    backend = FakeBackend([" Fine."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")  # its stop string is the default, "\nUser:"
    prefill(session, " Hi")
    said(session, "Hello")
    session.close()

    def spoil(row: dict[str, Any]) -> None:
        if row.get("type") == "settings" and "prefill" in row["chat_settings"]:
            row["chat_settings"]["prefill"] = " Hi\nUs"
            if row["name"] == "prefill":
                row["value"] = " Hi\nUs"

    rewrite(log_of(session), spoil)
    fresh = Session(
        fetched_root,
        backend=FakeBackend([" More."], tokenizer=tiny_tokenizer),
        tokenizer_loader=lambda r, v: tiny_tokenizer,
    )
    refused = raised(lambda: fresh.resume(log_of(session)))
    assert isinstance(refused, ConfigError), refused
    assert 'ends with "\\nUs", the start of the stop string "\\nUser:"' in str(refused)
