"""A thinking model's reply, split by its token IDs into markers, reasoning, answer and other.

Which format applies comes from the tokenizer's special tokens, not from a list of models:
harmony (gpt-oss) when it has `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>` and
`<|return|>`; gemma4 when it has `<|channel>` and `<channel|>`. The rule never fails: what it
can't place is `other`. The words for each span come from the backend, not from here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

MARKER, REASONING, ANSWER, OTHER = "marker", "reasoning", "answer", "other"
HARMONY = {"start": "<|start|>", "channel": "<|channel|>", "message": "<|message|>"}
HARMONY_ENDS = {"end": "<|end|>", "return": "<|return|>"}  # with `call` when it has one
GEMMA = {"open": "<|channel>", "close": "<channel|>"}
HARMONY_MORE = ("<|endoftext|>",)  # ends a gpt-oss reply on llama.cpp, as `<|return|>` does
GEMMA_ENDS = ("<turn|>", "<eos>", "<|tool_response>")  # what ends a Gemma 4 reply
THOUGHT = "thought\n"  # a Gemma block of reasoning starts with this label


@dataclass(frozen=True)
class Format:
    name: str  # "harmony" or "gemma4"
    ids: dict[str, int]  # each marker's ID, by the names above
    ends: frozenset[int]  # end tokens beyond `ids`: markers, as the reply ends
    special: frozenset[int]  # every special token's ID


def format_of(tokenizer: Any) -> Format | None:
    """The format whose markers are all special tokens of this tokenizer, or None."""
    special = {t.content: i for i, t in tokenizer.tok.added_tokens_decoder.items() if t.special}
    optional = {"constrain": "<|constrain|>", "call": "<|call|>"}
    for name, needed, more, ends in (
        ("harmony", {**HARMONY, **HARMONY_ENDS}, optional, HARMONY_MORE),
        ("gemma4", GEMMA, {}, GEMMA_ENDS),
    ):
        if all(text in special for text in needed.values()):
            ids = {
                key: special[text] for key, text in {**needed, **more}.items() if text in special
            }
            found = frozenset(special[text] for text in ends if text in special)
            return Format(name, ids, found, frozenset(special.values()))
    return None


class Labeller:
    """The labelling pass, fed one output ID at a time. `feed` returns the labels it has
    decided, in order: none while a Gemma block's first IDs wait to show whether it starts
    `thought` and a newline, several once they do. `finish` labels what is still held."""

    def __init__(self, fmt: Format, decode: Callable[[list[int]], str]) -> None:
        self.fmt, self.decode = fmt, decode
        self.markers = frozenset(fmt.ids.values()) | fmt.ends
        self.where = "outside" if fmt.name == "harmony" else "answer"
        self.kind = OTHER  # the open message's or block's kind
        self.held: list[int] = []  # harmony: the header's IDs; gemma4: a block's first IDs
        self.stray = False  # after a special token that isn't a marker, up to the next special

    def feed(self, token: int) -> list[str]:
        if token in self.fmt.special:
            self.stray = token not in self.markers
        if self.fmt.name == "harmony":
            return [OTHER] if self.stray else [self._harmony(token)]
        if self.stray:
            return [*self.finish(), OTHER]
        return self._gemma(token)

    def finish(self) -> list[str]:
        """Labels for a Gemma block's first IDs, decided on what came."""
        if self.where != "head":
            return []
        text, labels = self.decode(self.held), []
        self.kind = REASONING if text.startswith(THOUGHT) else OTHER
        for n in range(1, len(self.held) + 1):  # the label's IDs are markers
            label = self.kind == REASONING and len(self.decode(self.held[:n])) <= len(THOUGHT)
            labels.append(MARKER if label else self.kind)
        self.where, self.held = "block", []
        return labels

    def _harmony(self, token: int) -> str:
        ids = self.fmt.ids
        if token in (ids["start"], ids["channel"]):  # a header starts, or names its channel
            if self.where != "header":
                self.where, self.held = "header", []
        elif token == ids["message"]:
            self.where, self.kind = "body", self._channel()
            return MARKER
        elif token in (ids["end"], ids["return"], ids.get("call")) or token in self.fmt.ends:
            self.where = "outside"
            return MARKER
        if self.where == "header":
            self.held.append(token)
            return MARKER
        if token in self.markers:  # `<|constrain|>` out of place: its text is no one's words
            return MARKER
        return {"body": self.kind}.get(self.where, OTHER)

    def _channel(self) -> str:
        """A body's kind, from its header: `analysis` is reasoning and `final` the answer,
        each with no recipient; anything else is other."""
        header, channel = self.held if self.where == "header" else [], self.fmt.ids["channel"]
        if channel not in header or "to=" in self.decode(header):
            return OTHER
        name = self.decode(header[len(header) - header[::-1].index(channel) :]).strip()
        return {"analysis": REASONING, "final": ANSWER}.get(name, OTHER)

    def _gemma(self, token: int) -> list[str]:
        ids = self.fmt.ids
        if token in (ids["open"], ids["close"]) or token in self.fmt.ends:
            labels = self.finish()
            self.where = {ids["open"]: "head", ids["close"]: "answer"}.get(token, "ended")
            return [*labels, MARKER]
        if self.where == "head":
            self.held.append(token)
            text = self.decode(self.held)
            return [] if THOUGHT.startswith(text) and text != THOUGHT else self.finish()
        return [{"answer": ANSWER, "block": self.kind}.get(self.where, OTHER)]


def labels(fmt: Format, decode: Callable[[list[int]], str], ids: Iterable[int]) -> list[str]:
    """Each ID's label, the pass fed the IDs one at a time."""
    labeller = Labeller(fmt, decode)
    out = [label for token in ids for label in labeller.feed(token)]
    return out + labeller.finish()


def spans(labels: list[str]) -> list[dict[str, Any]]:
    """Runs of one label: each `{"kind", "tokens": [start, end]}`, half-open, covering every
    ID once, in order."""
    out: list[dict[str, Any]] = []
    for i, kind in enumerate(labels):
        if out and out[-1]["kind"] == kind:
            out[-1]["tokens"][1] = i + 1
        else:
            out.append({"kind": kind, "tokens": [i, i + 1]})
    return out


def split(fmt: Format, tokenizer: Any, ids: list[int], texts: list[str]) -> list[dict[str, Any]]:
    """The reply's spans, each with its `text`: a marker's IDs decoded with special tokens
    shown; another span's text as the backend sent it beside its IDs (`texts`, one per ID),
    or decoded without special tokens when the backend sent none."""
    out = spans(labels(fmt, tokenizer.decode, ids))
    for span in out:
        part = slice(*span["tokens"])
        if span["kind"] == MARKER:
            span["text"] = tokenizer.decode(ids[part])
        elif texts:
            span["text"] = "".join(texts[part])
        else:
            span["text"] = decoded(tokenizer, ids[part])
    return out


def decoded(tokenizer: Any, ids: list[int]) -> str:
    """These IDs' text with no special token in it, as the text check compares."""
    return tokenizer.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def parts(spans: list[dict[str, Any]]) -> tuple[str, str | None]:
    """The answer, and the reasoning or None: several reasoning messages are joined with a
    blank line. Text that is neither goes in neither."""
    answer = "".join(s["text"] for s in spans if s["kind"] == ANSWER)
    reasoning = [s["text"] for s in spans if s["kind"] == REASONING]
    return answer, "\n\n".join(reasoning) if reasoning else None
