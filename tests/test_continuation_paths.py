"""Continuation mode around the call: every command works on a part of the document as on a
reply. /regen, /sweep and Compare make other model parts for the same document; /edit and
/continue make a new part of yours; /undo, a chat's title, replay, resume and a switch, the
exports and `clarity run`.

The document itself is tests/test_continuation.py. The words are made up.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from clarity_chat.batch import RunError
from clarity_chat.commands import Commands
from clarity_chat.export import export_log
from clarity_chat.logs import chat_summary, read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_batch import batch  # noqa: F401
from tests.test_continuation import send, started, write
from tests.test_export import read_export
from tests.test_meaning import raised
from tests.test_prefill import done
from tests.test_prefill_paths import log_of
from tests.test_thinking_call import quiet, records


def run(session: Session, name: str, args: str = "") -> dict[str, Any]:
    return done(lambda: Commands(session).run(name, args, quiet))


def calls(session: Session) -> list[dict[str, Any]]:
    return records(session, "call")


def users(session: Session) -> list[dict[str, Any]]:
    return [t for t in records(session, "turn") if t["role"] == "user"]


# --- other model parts for the same document


def test_regen_makes_another_model_part_for_the_same_document(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    first = send(session, " upon")
    run(session, "regen")
    again = calls(session)[-1]
    assert again["prompt_text"] == first["prompt_text"] == "Once ab upon"
    assert again["prompt_ids"] == first["prompt_ids"]
    assert again["regen_of"] == first["call_id"]
    assert again["parent_id"] == first["parent_id"]
    session.close()


def test_regen_same_makes_a_part_at_each_seed_under_a_new_setting(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    first = send(session, "Once")
    session.set_setting("temperature", "0.3")
    result = run(session, "regen", "same")
    assert result["seeds"] == [first["settings"]["seed"]["value"]]
    again = calls(session)[-1]
    assert again["prompt_text"] == "Once"
    assert again["settings"]["temperature"]["value"] == 0.3
    session.close()


def test_sweep_makes_a_part_at_each_value(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    run(session, "sweep", "temperature 0.3 0.6")
    swept = calls(session)[1:]
    assert [c["settings"]["temperature"]["value"] for c in swept] == [0.3, 0.6]
    assert {c["prompt_text"] for c in swept} == {"Once"}
    session.close()


def test_compare_lists_the_model_parts_for_one_document(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    run(session, "regen")
    compared = run(session, "compare")
    texts = [r["text"] for r in compared["replies"]]
    assert sorted(texts) == [" ab", " cd"]
    session.close()


# --- a new part of yours


def test_edit_replaces_your_last_part_and_continues(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    old = users(session)[-1]
    run(session, "edit", " then")
    new = users(session)[-1]
    assert (new["text"], new.get("edit_of"), new["parent_id"]) == (
        " then",
        old["turn_id"],
        old["parent_id"],
    )
    assert calls(session)[-1]["prompt_text"] == "Once ab then"
    session.close()


def test_edit_with_no_text_continues_from_the_part_before(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    run(session, "edit", "")
    assert users(session)[-1]["text"] == ""
    assert calls(session)[-1]["prompt_text"] == "Once ab"
    session.close()


def test_edit_with_no_text_is_still_refused_in_text_mode(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" ab", " cd"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    send(session, "Once")
    refused = raised(lambda: Commands(session).run("edit", "", quiet))
    assert isinstance(refused, ConfigError), refused
    assert len(backend.calls) == 1
    session.close()


def test_continue_makes_your_earlier_part_plus_the_edited_text(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    old = users(session)[-1]
    run(session, "continue", " a time")
    new = users(session)[-1]
    assert (new["text"], new.get("edit_of"), new["parent_id"]) == (
        " upon a time",
        old["turn_id"],
        old["parent_id"],
    )
    call = calls(session)[-1]
    assert call["prompt_text"] == "Once ab upon a time"
    assert call["settings"]["prefill"]["value"] == ""
    assert "prefill_parts" not in call and "continues" not in records(session, "turn")[-1]
    session.close()


def test_undo_after_an_empty_send(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    first = send(session, "Once")
    send(session, "")
    head = done(session.undo)
    assert head is not None and head.turn_id == first["turn_id"]
    assert calls(session)[-1]["prompt_text"] != send(session, " upon")["prompt_text"]
    assert calls(session)[-1]["prompt_text"] == "Once ab upon"
    session.close()


def test_a_chat_whose_first_part_is_empty_gets_a_title(fetched_root, bos_tokenizer):
    session, _ = started(fetched_root, bos_tokenizer, [" The otters met at dawn."], max_tokens=64)
    send(session, "")
    assert chat_summary(log_of(session))["title"] == "The otters met at dawn."
    session.close()


def test_a_title_is_the_document_s_first_words(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, ["ce upon a time", " there was a river"])
    send(session, "On")
    send(session, ", by the sea")
    run(session, "regen")  # another branch, after the first
    title = chat_summary(log_of(session))["title"]
    assert title == "Once upon a time, by the sea there"
    session.close()


# --- replay, resume and a switch


def fresh_on(root, tokenizer, replies=(" gh",)) -> tuple[Session, FakeBackend]:
    backend = FakeBackend(list(replies), tokenizer=tokenizer)
    return Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer), backend


def test_a_continuation_call_replays_its_ids(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, "")
    session.close()
    fresh, backend = fresh_on(fetched_root, tiny_tokenizer, [" cd"])
    replayed = done(lambda: fresh.replay(log_of(session), call["call_id"]))
    assert backend.calls[-1]["token_ids"] == call["prompt_ids"]
    assert replayed["identical"]


def test_resume_re_renders_the_document_it_opens_on(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, " upon\n")
    session.close()
    fresh, _ = fresh_on(fetched_root, tiny_tokenizer)
    record = done(lambda: fresh.resume(log_of(session)))
    assert record["render"] == {"call_id": call["call_id"], "identical": True}
    assert send(fresh, "")["prompt_text"] == "Once ab upon\n cd"
    fresh.close()


def test_a_switch_re_renders_the_document_of_the_part_moved_to(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    first = send(session, "")
    run(session, "regen")
    session.close()
    fresh, _ = fresh_on(fetched_root, tiny_tokenizer)
    done(lambda: fresh.resume(log_of(session)))
    _, render = done(lambda: fresh.switch(first["turn_id"]))
    assert render == {"call_id": first["call_id"], "identical": True}
    fresh.close()


def test_a_transcript_chat_resumes_as_a_transcript_after_its_profile_changes_mode(
    fetched_root, tiny_tokenizer
):
    profile = fetched_root / "profiles" / "base.toml"
    text = (fetched_root / "profiles" / "text.toml").read_text(encoding="utf-8")
    profile.write_text(text, encoding="utf-8")
    backend = FakeBackend([" ab"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("base")
    before = send(session, "Once")
    session.close()
    write(fetched_root, name="base")  # the profile is in continuation mode now
    fresh, _ = fresh_on(fetched_root, tiny_tokenizer, [" cd"])
    record = done(lambda: fresh.resume(log_of(session)))
    assert record["render"]["identical"]
    assert fresh.conversation is not None and fresh.conversation.profile.mode == "text"
    after = send(fresh, "Twice")
    assert after["prompt_text"].startswith(before["prompt_text"])
    assert after["stop"] == before["stop"] != []
    fresh.close()


# --- the exports


def test_an_export_row_carries_the_spans_and_as_written(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, "")
    _, rows = read_export(Path(export_log(session, log_of(session))["path"]))
    row = next(r for r in rows if r["call_id"] == call["call_id"])
    assert row["message_spans"] == call["message_spans"]
    assert [s.get("as_written") for s in row["message_spans"] if s.get("role") == "assistant"] == [
        "end token"
    ]
    assert row["prompt_text"] == "Once ab"
    session.close()


def test_an_inspect_sample_s_input_is_the_document(fetched_root, tiny_tokenizer):
    from inspect_ai.log import read_eval_log

    from clarity_chat.export_inspect import export_chat

    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, " upon")
    samples = read_eval_log(export_chat(session, log_of(session))["path"]).samples
    assert samples is not None
    last = {s.metadata["call_id"]: s for s in samples}[call["call_id"]]
    assert last.input == "Once ab upon"
    *asked, reply = last.messages
    assert [(m.role, m.text) for m in asked] == [("user", "Once ab upon")]
    why = "continuation mode: the document, as the model got it"
    assert asked[0].metadata == {"clarity": {"whole_prompt": why}}
    assert reply.text == " cd"  # what the model added
    session.close()


# --- clarity run


def test_a_run_s_opening_is_the_start_of_a_document(batch, fetched_root):  # noqa: F811
    write(fetched_root, extra='priming = "A tale. "\n')
    _, run_dir, backend, _ = batch(profile_names=("cont",))
    run_calls = [r for r in read_records(run_dir / "calls.jsonl") if r["type"] == "call"]
    assert [c["prompt_text"] for c in run_calls] == [
        "A tale. The kettle sang twice.",
        "A tale.   Ask me about otters.  ",  # as written, less the file's last line break
    ]
    assert all(c["stop"] == [] for c in run_calls)
    assert all(req.get("stop") in (None, []) for req in backend.calls)


def test_a_run_s_fit_check_counts_the_priming(batch, fetched_root):  # noqa: F811
    write(fetched_root, extra=f'priming = "{"Long ago. " * 40}"\n')
    refused = raised(lambda: batch(profile_names=("cont",), n_ctx=120))
    assert isinstance(refused, RunError), refused
    assert "The prompt is 422 tokens" in str(refused), refused  # 400 of priming
