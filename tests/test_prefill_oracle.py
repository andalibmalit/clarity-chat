"""A prefilled reply splits as if the model wrote it all.

For each reply the thinking tests use, and each token boundary in it, the tokens before the
boundary become the prefill and the rest the model's part. The turn's answer and reasoning
must equal those of the whole reply, sent with no prefill. This runs for the two label
formats, for think tags (both as llama-server sends texts and as Transformers decodes) and
for a model with no format. The tokenizers are the tests' made-up ones; the words are made up.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.fakes import FakeBackend
from tests.test_think_tags import OLMO, OPENS, QWEN, STRAY_OPEN, tokenizers  # noqa: F401
from tests.test_thinking_call import chat, records
from tests.test_thinking_stream import ENDS, GEMMA_SHAPES, HARMONY_SHAPES


class Given(FakeBackend):
    """The fake, sending the IDs it's given as the model's part, not the reply's own."""

    given: list[int] | None = None

    def _encode(self, text: str) -> list[int]:
        return list(self.given) if self.given is not None else super()._encode(text)


def turn(session) -> tuple[str, str | None]:
    last = records(session, "turn")[-1]
    return last["text"], last.get("reasoning")


PARTS = ("answer", "reasoning")


def streamed(shown: list[tuple[str, str]]) -> tuple[str, str]:
    """The stream's pieces joined by part: the answer, then the reasoning."""
    answer, reasoning = ("".join(t for p, t in shown if p == part) for part in PARTS)
    return answer, reasoning


def wrong_boundaries(root, tokenizer, reply: str, texts: bool = True, by_id: bool = False):
    """Each boundary whose prefilled turn differs from the whole reply's, or whose stream,
    joined by part, differs from its turn, with what each gave."""
    backend = Given([reply], tokenizer=tokenizer)
    backend.texts_by_id, backend.by_id, backend.end = texts, by_id, ENDS.get(reply)
    session, _ = chat(root, tokenizer, [reply], backend)
    session.set_setting("max_tokens", "150")
    session.say("Hello")
    whole, ids, wrong, tried = turn(session), tokenizer.encode(reply), [], 0
    for k in range(1, len(ids) + 1):
        prefill = tokenizer.decode(ids[:k])
        if prefill.endswith("�") or not reply.startswith(prefill):
            continue  # not a boundary between characters
        tried += 1
        session.set_setting("prefill", json.dumps(prefill))
        backend.given, backend.replies = ids[k:], [reply[len(prefill) :]]
        shown: list[tuple[str, str]] = []
        session.regen(
            on_text=lambda text, part, shown=shown: shown.append((part or "answer", text))
        )
        if turn(session) != whole or streamed(shown) != (whole[0], whole[1] or ""):
            wrong.append((prefill, turn(session), streamed(shown)))
    session.close()
    assert tried, "no boundary to try"
    return wrong


@pytest.mark.parametrize("reply", HARMONY_SHAPES.values(), ids=list(HARMONY_SHAPES))
def test_harmony_at_every_boundary(fetched_root, harmony_tokenizer, reply):
    assert wrong_boundaries(fetched_root, harmony_tokenizer, reply) == []


@pytest.mark.parametrize("reply", GEMMA_SHAPES.values(), ids=list(GEMMA_SHAPES))
def test_gemma4_at_every_boundary(fetched_root, gemma_tokenizer, reply):
    assert wrong_boundaries(fetched_root, gemma_tokenizer, reply) == []


@pytest.mark.parametrize(
    ("tokenizer", "reply"),
    [("harmony_tokenizer", HARMONY_SHAPES["two reasoning messages"])]
    + [("gemma_tokenizer", GEMMA_SHAPES["two blocks"])],
    ids=["harmony", "gemma4"],
)
def test_a_decoded_reply_at_every_boundary(fetched_root, request, tokenizer, reply):
    """As Transformers streams: no text beside each ID, each run decoded."""
    tok: Any = request.getfixturevalue(tokenizer)
    assert wrong_boundaries(fetched_root, tok, reply, texts=False) == []


@pytest.mark.parametrize("texts", [True, False], ids=["ids", "decoded"])
@pytest.mark.parametrize(
    ("shape", "template", "reply"),
    [
        ("single", None, QWEN),
        ("single", None, STRAY_OPEN),
        ("plain", OPENS, OLMO),
        ("single", OPENS, OLMO),
    ],
    ids=["reply opens", "a stray open tag", "prompt opens, plain tags", "prompt opens, single"],
)
def test_think_tags_at_every_boundary(fetched_root, tokenizers, shape, template, reply, texts):  # noqa: F811
    tokenizer = tokenizers(shape, template) if template else tokenizers(shape)
    assert wrong_boundaries(fetched_root, tokenizer, reply, texts, by_id=True) == []


def test_no_format_at_every_boundary(fetched_root, chat_tokenizer):
    assert wrong_boundaries(fetched_root, chat_tokenizer, " Made-up answer, café.") == []
