"""A thinking model's reply in both exports. The notebook export copies the call's split
(`thinking_format`, `output_spans`) and the reply's `reasoning`; the export for Inspect gives
the reply its reasoning, then its answer, and scores the answer. A model with no format
exports as before. The guide's lines read the reasoning and the answer from either.

The replies' words are made up; the tokenizers hold each format's markers (tests/conftest.py).
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
from pathlib import Path

import pytest

from clarity_chat.export import export_log
from clarity_chat.logs import read_records
from tests.test_export import GOLDEN, read_export
from tests.test_thinking_call import GEMMA_REPLY, HARMONY_REPLY, chat, records

REPLY = {
    "harmony_tokenizer": HARMONY_REPLY,
    "gemma_tokenizer": GEMMA_REPLY,
    "think_tokenizer": "<think>Made-up reasoning.</think>Made-up answer.",
}
# A reply with no reasoning: harmony's answer is a final message; the others need no marker.
PLAIN = {
    "harmony_tokenizer": "<|channel|>final<|message|>No thought.",
    "gemma_tokenizer": "No thought.",
    "think_tokenizer": "No thought.",
}
FORMAT = {
    "harmony_tokenizer": "harmony",
    "gemma_tokenizer": "gemma4",
    "think_tokenizer": "think_tags",
}
SPLIT = ("thinking_format", "output_spans", "reasoning")


def thinking_chat(root, request, tokenizer):
    """A reply with reasoning, then one with none."""
    session, _ = chat(
        root, request.getfixturevalue(tokenizer), [REPLY[tokenizer], PLAIN[tokenizer]]
    )
    session.say("Hello")
    session.say("And?")
    assert session.conversation is not None
    return session, session.conversation.log.path


@pytest.mark.parametrize("tokenizer", list(REPLY))
def test_the_notebook_export_copies_the_split(fetched_root, request, tokenizer):
    session, log = thinking_chat(fetched_root, request, tokenizer)
    calls = {c["call_id"]: c for c in records(session, "call")}
    _, rows = read_export(Path(export_log(session, log)["path"]))
    first, second = rows
    for row in rows:
        assert row.get("thinking_format") == FORMAT[tokenizer]
        assert row.get("output_spans") == calls[row["call_id"]]["output_spans"]
    assert first.get("reasoning") == "Made-up reasoning."
    assert "reasoning" not in second  # as its turn has none


def test_a_model_with_no_format_exports_as_before(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" Made-up answer."])
    session.say("Hello")
    assert session.conversation is not None
    _, rows = read_export(Path(export_log(session, session.conversation.log.path)["path"]))
    assert [key for key in SPLIT if key in rows[0]] == []


def read_inspect(session, log):
    pytest.importorskip("inspect_ai")
    from inspect_ai.log import read_eval_log

    from clarity_chat.export_inspect import export_chat

    return read_eval_log(export_chat(session, log)["path"]).samples


@pytest.mark.parametrize("tokenizer", list(REPLY))
def test_inspect_s_reply_is_the_reasoning_then_the_answer(fetched_root, request, tokenizer):
    session, log = thinking_chat(fetched_root, request, tokenizer)
    from inspect_ai.model import ContentReasoning, ContentText

    samples = {s.metadata["call_id"]: s for s in read_inspect(session, log)}
    first, second = (samples[c["call_id"]] for c in records(session, "call"))
    for sample in (first, second):
        reply = sample.messages[-1]
        assert sample.output.choices[0].message.content == reply.content
    content = first.messages[-1].content
    assert [type(part) for part in content] == [ContentReasoning, ContentText]
    assert content[0].reasoning == "Made-up reasoning." and content[1].text == "Made-up answer."
    assert first.scores is not None and first.scores["mark"].answer == "Made-up answer."
    assert first.metadata.get("reasoning") == "Made-up reasoning."
    # A reply with no reasoning holds its answer, as on any model.
    assert second.messages[-1].content == "No thought."
    assert second.scores is not None and second.scores["mark"].answer == "No thought."


def test_inspect_on_a_model_with_no_format_is_as_before(fetched_root, chat_tokenizer):
    session, _ = chat(fetched_root, chat_tokenizer, [" Made-up answer."])
    session.say("Hello")
    assert session.conversation is not None
    (sample,) = read_inspect(session, session.conversation.log.path)
    assert sample.messages[-1].content == " Made-up answer."
    assert sample.scores is not None and sample.scores["mark"].answer == " Made-up answer."
    assert [key for key in SPLIT if key in sample.metadata] == []


def guide_lines() -> str:
    """The guide's Python block that reads each reply's reasoning and answer."""
    guides = (Path(__file__).resolve().parent.parent / "docs" / "guides.md").read_text("utf-8")
    blocks = [b for b in re.findall(r"```python\n(.*?)```", guides, re.S) if "output_spans" in b]
    assert len(blocks) == 1, "the guide has one block that reads `output_spans`"
    return blocks[0]


def run_guide(export: Path) -> list[str]:
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(guide_lines().replace("logs/exports/ID.jsonl", str(export)), {})
    return printed.getvalue().splitlines()


def test_the_guide_s_lines_read_the_reasoning_and_the_answer(fetched_root, gemma_tokenizer):
    session, _ = chat(fetched_root, gemma_tokenizer, [GEMMA_REPLY, "No thought."])
    session.say("Hello")
    session.say("And?")
    assert session.conversation is not None
    export = Path(export_log(session, session.conversation.log.path)["path"])
    calls = [c["call_id"] for c in records(session, "call")]
    assert run_guide(export) == [
        f"{calls[0]} 'Made-up reasoning.' 'Made-up answer.'",
        f"{calls[1]} None 'No thought.'",
    ]


def test_the_guide_s_lines_run_on_the_golden_log(fetched_root, tiny_tokenizer, tmp_path):
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    session = Session(
        fetched_root,
        backend=FakeBackend(None, tokenizer=tiny_tokenizer),
        tokenizer_loader=lambda r, v: tiny_tokenizer,
    )
    log = Path(shutil.copy(GOLDEN / "v0.4.9.jsonl", tmp_path / "v0.4.9.jsonl"))
    export = Path(export_log(session, log)["path"])
    _, rows = read_export(export)
    assert run_guide(export) == [f"{r['call_id']} None {r['output_text']!r}" for r in rows]


def test_the_guide_s_lines_run_on_the_thinking_golden_log(
    fetched_root, harmony_dated_tokenizer, tmp_path
):
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    tokenizer = harmony_dated_tokenizer
    session = Session(
        fetched_root,
        backend=FakeBackend(None, tokenizer=tokenizer),
        tokenizer_loader=lambda r, v: tokenizer,
    )
    log = Path(shutil.copy(GOLDEN / "v0.5.0.jsonl", tmp_path / "v0.5.0.jsonl"))
    export = Path(export_log(session, log)["path"])
    calls = [r["call_id"] for r in read_records(log) if r["type"] == "call"]
    assert run_guide(export) == [
        f"{calls[0]} 'Made-up reasoning about wrens.' 'Wrens sing near water.'",
        f"{calls[1]} 'Made-up reasoning, then nothing.' ''",
        f"{calls[2]} 'Made-up reasoning, again.' 'Herons wade.'",
    ]
