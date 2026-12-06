"""Helpers for the live tiers of the models with a thinking format: gpt-oss (`-m gptoss`),
Gemma 4 with thinking on (`-m gemma`, and `-m hf -k gemma`), Qwen3 with thinking on
(`-m qwen`) and OLMo 3 Think (`-m olmo`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from clarity_chat.session import Session
from tests import contract
from tests.fakes import FakeBackend


@dataclass
class Reply:
    """One reply: its call record and turn, the chunks the backend streamed as (text, IDs),
    and the text the session streamed for each part."""

    record: dict[str, Any]
    reasoning: str | None
    answer: str
    chunks: list[tuple[str, list[int]]]
    parts: dict[str, str] = field(default_factory=dict)

    @property
    def missing(self) -> int:
        """IDs the server generated but sent no chunk for (a character split across IDs)."""
        return (self.record["tokens_predicted"] or 0) - len(self.record["output_ids"])


def record_chunks(session: Session) -> list[tuple[str, list[int]]]:
    """From now on, each chunk the session's backend streams, as (text, IDs), is added to
    the list returned; a test clears it between replies."""
    chunks: list[tuple[str, list[int]]] = []
    backend = session.backend
    complete = backend.complete

    def wrapped(*args: Any, on_text: Any = None, **kwargs: Any) -> Any:
        def tee(text: str, new: list[int]) -> None:
            chunks.append((text, list(new)))
            if on_text is not None:
                on_text(text, new)

        return complete(*args, on_text=tee, **kwargs)

    setattr(backend, "complete", wrapped)  # noqa: B010 (an instance's method, replaced)
    return chunks


def say(session: Session, chunks: list[tuple[str, list[int]]], message: str) -> Reply:
    """Send `message`, keeping what was streamed. `chunks` is record_chunks' list, or an
    empty one on a backend that streams no IDs."""
    chunks.clear()
    parts: dict[str, str] = {}

    def on_text(piece: str, part: str | None) -> None:
        parts[str(part)] = parts.get(str(part), "") + piece

    outcome = session.say(message, on_text=on_text)
    turn = outcome.turn
    assert turn is not None, outcome.record.get("flags")
    return Reply(outcome.record, turn.reasoning, turn.text, list(chunks), parts)


def check_split(reply: Reply, opener: int) -> bool:
    """A reply with `opener` (the token that opens the reasoning) in its IDs splits into
    reasoning and an answer; one without has no reasoning. Either way nothing is flagged,
    and the parts the session streamed are the turn's. True if the reply reasoned."""
    record, text = reply.record, repr(reply.record["output_text"][:300])
    assert record["flags"] == [], (record["flags"], text)
    assert reply.answer.strip(), text
    reasoned = opener in record["output_ids"]
    if reasoned:
        assert reply.reasoning and reply.reasoning.strip(), text
    else:
        assert reply.reasoning is None, text
    assert reply.parts.get("answer", "") == reply.answer
    assert reply.parts.get("reasoning", "") == (reply.reasoning or "")
    assert set(reply.parts) <= {"reasoning", "answer"}, reply.parts
    return reasoned


def as_streamed_and_as_the_fake_sends(
    session: Session, reply: Reply
) -> tuple[tuple[list[int], list[str]], tuple[list[int], list[str]]]:
    """The reply's IDs and each one's text as llama-server streamed them, and as FakeBackend
    sends the same IDs with split_characters set (tests/contract.py, THINKING_LIVE). Only
    for a reply with no missing ID: the fake is given every ID, the server sends some
    without a chunk, so the two lists can be compared whole only when none is missing."""
    assert reply.missing == 0, f"{reply.missing} IDs came with no chunk: compare another reply"
    assert all(new for _, new in reply.chunks), "a chunk came with text but no ID"
    ids, texts = [], []
    for text, new in reply.chunks:
        ids += new
        texts += [""] * (len(new) - 1) + [text]
    assert ids == reply.record["output_ids"]
    fake = FakeBackend([], tokenizer=session.tokenizer)
    fake.split_characters = fake.by_id = True  # by_id: plain think tags have no format
    return (ids, texts), fake._pieces(ids)


def end_ids(session: Session) -> list[int]:
    """The IDs that end a reply on the session's backend: llama-server's end-of-generation
    tokens, or the end tokens Transformers was given."""
    backend: Any = session.backend
    if backend.name == "transformers":
        return list(backend.eos_ids)
    return [token["id"] for token in backend.server_record["model_file"]["eog_tokens"]]


def keeps_its_shape(session: Session, reply: Reply) -> None:
    """A think-tags reply's record has the shape fixtures/backend_shapes.json keeps for its
    backend: the same for every model whose reasoning is in `<think>` tags."""
    pieces = [reply.parts.get("reasoning", ""), reply.parts.get("answer", "")]
    backend: Any = session.backend
    shape = contract.shape(reply.record, pieces, end_ids(session))
    contract.check_or_write(f"{backend.name} think_tags", {"eos": shape})


def repeats_replays_and_leaves_out_its_reasoning(
    session: Session,
    chunks: list[tuple[str, list[int]]],
    profile: str,
    message: str,
    first: Reply,
) -> dict[str, Any]:
    """`message`, which `first` answered, gives the same IDs on a new chat of `profile`, and
    its replay is Identical. Then the next prompt holds the answer and not the reasoning.
    That next reply is cut at one token, since only its prompt is read. Returns its record."""
    assert first.reasoning and first.reasoning.strip(), "the first reply didn't reason"
    session.new_conversation(profile)
    again = say(session, chunks, message)
    assert again.record["output_ids"] == first.record["output_ids"]
    replayed = session.replay_current()
    assert replayed["identical"], replayed
    session.set_setting("max_tokens", "1")
    after = session.say("And what is that plus 8?").record
    assert first.answer.strip() in after["prompt_text"], after["prompt_text"][-500:]
    assert first.reasoning.strip() not in after["prompt_text"]
    return after


def memory(start: dict[str, Any]) -> list[str]:
    """The start record's memory figures, one line per device."""
    return [
        f"{m['device']}: {m['total_mib']:,.0f} MiB in all (model {m['model_mib']:,.0f}, "
        f"key-value cache {m['kv_mib']:,.0f}, compute {m['compute_mib']:,.0f}); "
        f"this Mac's limit {m['limit_mib']:,} MiB"
        for m in start["memory"]
    ]
