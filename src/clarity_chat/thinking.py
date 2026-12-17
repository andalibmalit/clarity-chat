"""A thinking model's reply, split by its token IDs into markers, reasoning, answer and other.

Which format applies comes from the tokenizer, not from a list of models: harmony (gpt-oss)
when its special tokens include `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>` and
`<|return|>`; gemma4 when they include `<|channel>` and `<channel|>`; think_tags when neither
`<think>` nor `</think>` is special and each is one token, or, call by call, when the prompt
leaves a `<think>` block open (`call_format`). The rule never fails: what it can't place is
`other`. The words for each span come from the backend, not from here.
"""

from __future__ import annotations

import bisect
import collections
import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

MARKER, REASONING, ANSWER, OTHER = "marker", "reasoning", "answer", "other"
HARMONY = {"start": "<|start|>", "channel": "<|channel|>", "message": "<|message|>"}
HARMONY_ENDS = {"end": "<|end|>", "return": "<|return|>"}  # with `call` when it has one
GEMMA = {"open": "<|channel>", "close": "<channel|>"}
HARMONY_MORE = ("<|endoftext|>",)  # ends a gpt-oss reply on llama.cpp, as `<|return|>` does
GEMMA_ENDS = ("<turn|>", "<eos>", "<|tool_response>")  # what ends a Gemma 4 reply
THOUGHT = "thought\n"  # a Gemma block of reasoning starts with this label
HARMONY_FORMAT, GEMMA4_FORMAT, THINK_TAGS = "harmony", "gemma4", "think_tags"
FORMATS = (HARMONY_FORMAT, GEMMA4_FORMAT, THINK_TAGS)  # each Format.name: a call's thinking_format
OPEN, CLOSE = "<think>", "</think>"
TAG_ENDS = ("<|im_end|>", "<|endoftext|>")  # end a Qwen3 or OLMo 3 reply, as the EOS does


@dataclass(frozen=True)
class Format:
    name: str  # one of FORMATS
    ids: dict[str, int]  # each marker's ID, by the names above; think_tags: each tag's, if one
    ends: frozenset[int]  # end tokens beyond `ids`: markers, as the reply ends
    special: frozenset[int]  # every special token's ID
    opened: bool = False  # think_tags: the prompt left a block open, so the reply starts in it


def format_of(tokenizer: Any) -> Format | None:
    """The format whose markers are all special tokens of this tokenizer, or None."""
    special = {t.content: i for i, t in tokenizer.tok.added_tokens_decoder.items() if t.special}
    optional = {"constrain": "<|constrain|>", "call": "<|call|>"}
    for name, needed, more, ends in (
        (HARMONY_FORMAT, {**HARMONY, **HARMONY_ENDS}, optional, HARMONY_MORE),
        (GEMMA4_FORMAT, GEMMA, {}, GEMMA_ENDS),
    ):
        if all(text in special for text in needed.values()):
            ids = {
                key: special[text] for key, text in {**needed, **more}.items() if text in special
            }
            found = frozenset(special[text] for text in ends if text in special)
            return Format(name, ids, found, frozenset(special.values()))
    if tags(tokenizer) == "single":
        ids = {"open": tokenizer.encode(OPEN)[0], "close": tokenizer.encode(CLOSE)[0]}
        return _think_tags(tokenizer, ids)
    return None


def tags(tokenizer: Any) -> str:
    """How the tokenizer holds `<think>` and `</think>`: "special" when it marks either
    special, "single" when each is one ordinary token, else "plain" (text over tokens)."""
    control, encoded = control_ids(tokenizer), [tokenizer.encode(t) for t in (OPEN, CLOSE)]
    if any(len(ids) == 1 and ids[0] in control for ids in encoded):
        return "special"
    return "single" if all(len(ids) == 1 for ids in encoded) else "plain"


def _think_tags(tokenizer: Any, ids: dict[str, int], opened: bool = False) -> Format:
    special = {t.content: i for i, t in tokenizer.tok.added_tokens_decoder.items() if t.special}
    ends = {special[text] for text in TAG_ENDS if text in special}
    if tokenizer.tok.eos_token_id is not None:
        ends.add(tokenizer.tok.eos_token_id)
    return Format(THINK_TAGS, ids, frozenset(ends), frozenset(control_ids(tokenizer)), opened)


def call_format(tokenizer: Any, call: dict[str, Any]) -> Format | None:
    """The format of this call's reply, in chat mode: the tokenizer's, and for think_tags
    whether the prompt left a block open (`open_block`). Where the tags are plain text, the
    format comes from the prompt alone: only a call whose prompt left a block open has one."""
    fmt = format_of(tokenizer)
    if fmt is not None:
        opened = fmt.name == THINK_TAGS and open_block(call) is True
        return replace(fmt, opened=opened) if opened else fmt
    if tags(tokenizer) == "plain" and open_block(call) is True:
        return _think_tags(tokenizer, {}, opened=True)
    return None


def not_split(tokenizer: Any, call: dict[str, Any]) -> bool:
    """A chat call whose reply may be in a block its prompt opened, on plain-text tags,
    where the messages couldn't be placed to tell: its reply stays whole, and is flagged."""
    return format_of(tokenizer) is None and tags(tokenizer) == "plain" and open_block(call) is None


def open_block(call: dict[str, Any]) -> bool | None:
    """Whether the text after the last message in this call's prompt, up to its prefill,
    holds a `<think>` with no `</think>` after it, from the call's `prompt_text` and
    `message_spans`: the prefill is the reply's start, which the reply's split reads. Where
    the messages couldn't be placed, False when the prompt has no `<think>` or its last is
    closed, as then no block is open wherever the messages end; else None, as with no
    `prompt_text`. A ValueError names a field that isn't one Clarity writes."""
    text, spans = call.get("prompt_text"), call.get("message_spans")
    if not (spans is None or isinstance(spans, dict) or is_spans(spans)):
        raise ValueError("message_spans")
    if text is None:
        return None
    if not isinstance(text, str):
        raise ValueError("prompt_text")
    prefill = prefill_of(call)
    if isinstance(spans, list):
        ends = [s["chars"][1] for s in spans if s.get("kind") == "message"]
        starts = [s["chars"][0] for s in spans if s.get("kind") == "prefill"]
        text = text[ends[-1] if ends else 0 : starts[-1] if starts else len(text)]
        return OPEN in text and CLOSE not in text[text.rfind(OPEN) :]
    if prefill and text.endswith(prefill):
        text = text[: len(text) - len(prefill)]
    if OPEN not in text or CLOSE in text[text.rfind(OPEN) :]:
        return False
    return None


def prefill_of(call: dict[str, Any]) -> str:
    """The call's prefill: the text its prompt ends with, which starts the reply. "" for
    none, as on a call logged before the setting. A ValueError names a field that isn't one
    Clarity writes."""
    settings = call.get("settings")
    setting = settings.get("prefill") if isinstance(settings, dict) else None
    if setting is None:
        return ""
    value = setting.get("value") if isinstance(setting, dict) else None
    if not isinstance(value, str):
        raise ValueError("prefill")
    return value


def prefill_tokens(tokenizer: Any, prefill: str) -> tuple[list[int], list[str]]:
    """The prefill's IDs, tokenized alone, each with its characters of the prefill: from
    where the token before ends to where it ends, by the tokenizer's offsets, so a space
    goes with the word after it and the texts join to the prefill."""
    if not prefill:
        return [], []
    encoded = tokenizer.tok(prefill, add_special_tokens=False, return_offsets_mapping=True)
    ids, texts, at = list(encoded["input_ids"]), [], 0
    for i, (_, end) in enumerate(encoded["offset_mapping"]):
        end = len(prefill) if i == len(ids) - 1 else min(max(end, at), len(prefill))
        texts.append(prefill[at:end])
        at = end
    return ids, texts


def is_spans(spans: Any) -> bool:
    """A list of message spans as Clarity writes them, as far as `open_block` reads them:
    each a table whose `chars` are two whole numbers, from 0 up, the first no more than
    the second."""
    return isinstance(spans, list) and all(
        isinstance(span, dict)
        and isinstance(chars := span.get("chars"), list)
        and len(chars) == 2
        and all(type(n) is int for n in chars)
        and 0 <= chars[0] <= chars[1]
        for span in spans
    )


class Labeller:
    """The labelling pass, fed one output ID at a time. `feed` returns the labels it has
    decided, in order: none while a Gemma block's first IDs wait to show whether it starts
    `thought` and a newline, several once they do. `finish` labels what is still held."""

    def __init__(self, fmt: Format, decode: Callable[[list[int]], str]) -> None:
        self.fmt, self.decode = fmt, decode
        self.markers = frozenset(fmt.ids.values()) | fmt.ends
        self.where = "outside" if fmt.name == HARMONY_FORMAT else "answer"
        self.kind = OTHER  # the open message's or block's kind
        self.held: list[int] = []  # harmony: the header's IDs; gemma4: a block's first IDs
        self.stray = False  # after a special token that isn't a marker, up to the next special

    def feed(self, token: int) -> list[str]:
        if token in self.fmt.special:
            self.stray = token not in self.markers
        if self.fmt.name == HARMONY_FORMAT:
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


def in_a_label(fmt: Format, tokenizer: Any, prefill: str) -> bool:
    """Whether the prefill ends where a Gemma block's label is still undecided: after its
    open marker, on IDs that could still start `thought` and a newline. The reply's first
    IDs decide whether the block is reasoning."""
    if fmt.name != GEMMA4_FORMAT:
        return False
    labeller = Labeller(fmt, tokenizer.decode)
    for token in prefill_tokens(tokenizer, prefill)[0]:
        labeller.feed(token)
    return labeller.where == "head"


def labels(fmt: Format, decode: Callable[[list[int]], str], ids: Iterable[int]) -> list[str]:
    """Each ID's label, the pass fed the IDs one at a time."""
    labeller = Labeller(fmt, decode)
    out = [label for token in ids for label in labeller.feed(token)]
    return out + labeller.finish()


class Stream:
    """The reply's reasoning and answer as they arrive, from the pieces a backend streams.
    `feed` and `finish` return `(part, text)` pairs to show; the text of a marker or an
    `other` stretch is never among them. Joined by part, they are what `parts` gives the
    whole reply's spans. `texts`: the backend sends each ID's text (a piece's text belongs to
    its last ID, as `Result.token_texts` has it); otherwise each run is decoded as it grows."""

    def __init__(self, fmt: Format, tokenizer: Any, texts: bool, prefill: str = "") -> None:
        self.labeller, self.tokenizer, self.texts = (
            Labeller(fmt, tokenizer.decode),
            tokenizer,
            texts,
        )
        self.waiting: list[tuple[int, str]] = []  # IDs fed but not labelled, with their texts
        self.lead = ""  # text that came before any ID
        self.kind = ""  # the current run's label; none before the first
        self.run: list[int] = []  # its IDs, when decoded
        self.shown = 0  # its decoded characters shown
        self.reasoned = False  # a reasoning run has started
        # The prefill's IDs go first, with their own texts, as `split_reply` labels them;
        # what they show waits for the first piece, a part at a time (`given_pairs`).
        ids, given = prefill_tokens(tokenizer, prefill)
        self.given = len(ids)  # how many of `waiting`'s first entries are the prefill's
        self.given_pairs: list[tuple[str, str]] = []
        self.waiting += zip(ids, given, strict=True)
        self._labelled(ids)

    def feed(self, text: str, ids: list[int]) -> list[tuple[str, str]]:
        if not ids:
            if len(self.waiting) > self.given:
                self.waiting[-1] = (self.waiting[-1][0], self.waiting[-1][1] + text)
                return self._given()
            if not self.kind or self.waiting:
                self.lead += text
                return self._given()
            return self._given() + (self._show(text) if self.texts else [])
        self.waiting += zip(ids, [""] * (len(ids) - 1) + [self.lead + text], strict=True)
        self.lead = ""
        out = self._labelled(ids)
        return self._given() + out

    def finish(self) -> list[tuple[str, str]]:
        out = [pair for label in self.labeller.finish() for pair in self._label(label)]
        out += self._flush()
        return self._given() + out

    def _given(self) -> list[tuple[str, str]]:
        """The prefill's pairs labelled so far, a run of one part joined as one."""
        out: list[tuple[str, str]] = []
        for part, text in self.given_pairs:
            if out and out[-1][0] == part:
                out[-1] = (part, out[-1][1] + text)
            else:
                out.append((part, text))
        self.given_pairs = []
        return out

    def _labelled(self, ids: list[int]) -> list[tuple[str, str]]:
        return [
            pair
            for token in ids
            for label in self.labeller.feed(token)
            for pair in self._label(label)
        ]

    def _label(self, label: str) -> list[tuple[str, str]]:
        token, text = self.waiting.pop(0)
        out: list[tuple[str, str]] = []
        if label != self.kind:  # a new run, as `spans` cuts them; `parts` joins reasoning runs
            out = self._flush()
            if label == REASONING and self.reasoned:
                out.append((REASONING, "\n\n"))
            self.reasoned |= label == REASONING
            self.kind, self.run, self.shown = label, [], 0
        if self.given:  # the prefill's: its own text, and not in a decoded run
            self.given -= 1
            self.given_pairs += out + (
                [(label, text)] if text and label in (REASONING, ANSWER) else []
            )
            return []
        if self.texts:
            return out + self._show(text)
        self.run.append(token)
        return out + self._show(decoded(self.tokenizer, self.run).rstrip("�"))

    def _show(self, text: str) -> list[tuple[str, str]]:
        """This run's new text: as sent, or (decoded) its text so far less what was shown."""
        if not self.texts:
            text, self.shown = text[self.shown :], max(self.shown, len(text))
        return [(self.kind, text)] if text and self.kind in (REASONING, ANSWER) else []

    def _flush(self) -> list[tuple[str, str]]:
        """A decoded run's last characters, a split one included, as `split` decodes it."""
        return [] if self.texts or not self.run else self._show(decoded(self.tokenizer, self.run))


class Cutter:
    """The think-tags pass, fed the reply's text as it arrives. At the reply's start, a
    `<think>` and the newlines after it are a marker, then reasoning; else the reply starts
    in reasoning if the prompt left a block open, or in the answer. In reasoning, the first
    `</think>` and its newlines are a marker, then the answer. Any other tag, with its
    newlines, is other. Text that could still become a tag waits. `feed` and `token` return
    `(kind, text)` pairs in order; `finish` gives what waits."""

    def __init__(self, opened: bool) -> None:
        self.opened, self.where, self.held = opened, "start", ""

    @property
    def kind(self) -> str:
        """The kind of the text now arriving."""
        if self.where == "start":
            return REASONING if self.opened else ANSWER
        return OTHER if self.where == "ended" else self.where

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.held += text
        return self._cut(final=False)

    def token(self, text: str, end: bool) -> list[tuple[str, str]]:
        """A special token: an end token is a marker and ends the reply; another is other."""
        out = self._cut(final=True)
        if end:
            self.where = "ended"
        return [*out, (MARKER if end else OTHER, text)]

    def finish(self) -> list[tuple[str, str]]:
        return self._cut(final=True)

    def _cut(self, final: bool) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        while self.held:
            held = self.held
            if self.where == "ended":
                out.append((OTHER, held))
                self.held = ""
            elif self.where == "start":
                if not final and len(held) < len(OPEN) and OPEN.startswith(held):
                    break
                if not held.startswith(OPEN):
                    self.where = self.kind
                    continue
                end = _newlines(held, len(OPEN), final)
                if end is None:
                    break
                out.append((MARKER, held[:end]))
                self.held, self.where = held[end:], REASONING
            else:
                at = [i for i in (held.find(OPEN), held.find(CLOSE)) if i >= 0]
                if not at:
                    keep = 0 if final else _could_start_a_tag(held)
                    out.append((self.where, held[: len(held) - keep]))
                    self.held = held[len(held) - keep :]
                    break
                i = min(at)
                tag = CLOSE if held.startswith(CLOSE, i) else OPEN
                end = _newlines(held, i + len(tag), final)
                out.append((self.where, held[:i]))
                if end is None:
                    self.held = held[i:]
                    break
                closes = self.where == REASONING and tag == CLOSE
                out.append((MARKER if closes else OTHER, held[i:end]))
                self.held, self.where = held[end:], ANSWER if closes else self.where
        return [(kind, text) for kind, text in out if text]


def _newlines(text: str, start: int, final: bool) -> int | None:
    """Where the newlines after a tag end; None while they could go on."""
    end = len(text) - len(text[start:].lstrip("\n"))
    return None if end == len(text) and not final else end


def _could_start_a_tag(text: str) -> int:
    """The length of the longest end of `text` that a tag could start with."""
    for n in range(min(len(text), len(CLOSE) - 1), 0, -1):
        if OPEN.startswith(text[-n:]) or CLOSE.startswith(text[-n:]):
            return n
    return 0


WINDOW = 16  # IDs of context a decoded piece is cut from: more than a character's bytes


def piece(fmt: Format, tokenizer: Any, ids: list[int], i: int, sent: str | None) -> str:
    """ID `i`'s text, for the think-tags pass: `sent` as the backend sent it, or None to
    decode the characters it adds to the IDs before it, a character it leaves unfinished
    held back (the caller adds it once the reply ends, `tail`). A tag token is its tag, and
    a special token its text, whatever the backend sent. (llama-server holds text back only
    for a stop string, and a chat call has none.)"""
    token = ids[i]
    if token in fmt.special:
        return tokenizer.decode([token])
    if token == fmt.ids.get("open") or token == fmt.ids.get("close"):
        return OPEN if token == fmt.ids["open"] else CLOSE
    if sent is not None:
        return sent
    start = max(0, i - WINDOW)
    before = decoded(tokenizer, ids[start:i]).rstrip("\ufffd")
    return decoded(tokenizer, ids[start : i + 1]).rstrip("\ufffd")[len(before) :]


def tail(fmt: Format, tokenizer: Any, ids: list[int]) -> str:
    """The decoded reply's last, unfinished character, which `piece` held back."""
    if not ids or ids[-1] in fmt.special:
        return ""
    text = decoded(tokenizer, ids[max(0, len(ids) - 1 - WINDOW) :])
    return text[len(text.rstrip("\ufffd")) :]


def pieces(fmt: Format, tokenizer: Any, ids: list[int], texts: list[str]) -> list[str]:
    """Each ID's text, as `piece` gives it: the last one whole."""
    out = [piece(fmt, tokenizer, ids, i, texts[i] if texts else None) for i in range(len(ids))]
    if out and not texts:
        out[-1] += tail(fmt, tokenizer, ids)
    return out


def cut(
    fmt: Format, tokenizer: Any, ids: list[int], texts: list[str], prefill: str = ""
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A think-tags reply's prefill parts and spans, cut by character: each run of one
    kind's text, the spans with the IDs they hold. The prefill is read first, as the reply's
    start, and a run that crosses into the model's part is cut there. An ID whose characters
    fall in more than one run goes to the first marker or other run among them, so the
    reasoning's and the answer's IDs are their own; an ID with no text goes with the next.
    A run can hold no ID."""
    texts_of = pieces(fmt, tokenizer, ids, texts)
    cutter, runs = Cutter(fmt.opened), []  # each [kind, text]

    def add(pairs: list[tuple[str, str]]) -> None:
        for kind, chars in pairs:
            if runs and runs[-1][0] == kind:
                runs[-1][1] += chars
            else:
                runs.append([kind, chars])

    add(cutter.feed(prefill))
    for token, text in zip(ids, texts_of, strict=True):
        add(cutter.token(text, token in fmt.ends) if token in fmt.special else cutter.feed(text))
    add(cutter.finish())
    given, at = [], 0  # the prefill's runs, cut from the front of `runs`
    while prefill and runs and at + len(runs[0][1]) <= len(prefill):
        given.append(runs.pop(0))
        at += len(given[-1][1])
    if at < len(prefill):  # a run that crosses the seam
        kind, chars = runs[0]
        given.append([kind, chars[: len(prefill) - at]])
        runs[0][1] = chars[len(prefill) - at :]
    if ids and not runs:
        runs.append([cutter.kind, ""])
    ends = list(itertools.accumulate(len(text) for _, text in runs))
    owner: list[int | None] = []  # each ID's run
    at = 0
    for text in texts_of:
        first = bisect.bisect_right(ends, at)
        last = bisect.bisect_left(ends, at + len(text)) if text else first
        overlap = range(first, min(last, len(runs) - 1) + 1)
        named = [r for r in overlap if runs[r][0] in (MARKER, OTHER)]
        owner.append((named or list(overlap))[0] if text else None)
        at += len(text)
    for i in range(len(owner) - 1, -1, -1):  # an ID with no text: the next one's run
        if owner[i] is None:
            owner[i] = owner[i + 1] if i + 1 < len(owner) else len(runs) - 1
    out, start, held = [], 0, collections.Counter(owner)  # each run's count of IDs
    for r, (kind, text) in enumerate(runs):
        end = start + held[r]
        out.append({"kind": kind, "tokens": [start, end], "text": text})
        start = end
    return parted(given), out


def parted(runs: list[list[str]]) -> list[dict[str, Any]]:
    """The prefill's runs, each `{"kind", "chars": [start, end], "text"}`: `chars` are
    half-open, in the prefill's characters."""
    out, at = [], 0
    for kind, text in runs:
        out.append({"kind": kind, "chars": [at, at + len(text)], "text": text})
        at += len(text)
    return out


class TagStream:
    """A think-tags reply's reasoning and answer as they arrive, as `Stream` gives them for
    the other formats: the same pieces and the same pass as `cut`, so joined by part they
    are what `parts` gives its spans."""

    def __init__(self, fmt: Format, tokenizer: Any, texts: bool, prefill: str = "") -> None:
        self.fmt, self.tokenizer, self.texts = fmt, tokenizer, texts
        self.cutter = Cutter(fmt.opened)
        self.ids: list[int] = []
        self.lead = ""  # text that came before any ID
        self.fixed = False  # the last ID's text is its tag's or its special token's
        # The prefill is the reply's start, as `cut` reads it; it shows with the first piece.
        self.ready = self._show(self.cutter.feed(prefill))

    def feed(self, text: str, ids: list[int]) -> list[tuple[str, str]]:
        ready, self.ready = self.ready, []
        return ready + self._feed(text, ids)

    def _feed(self, text: str, ids: list[int]) -> list[tuple[str, str]]:
        if not ids:  # text with no ID: the last ID's, as the backend's texts have it
            if not self.texts or self.fixed:
                return []
            if not self.ids:
                self.lead += text
                return []
            return self._show(self.cutter.feed(text))
        sent = [""] * (len(ids) - 1) + [self.lead + text]
        self.lead, out = "", []
        for token, given in zip(ids, sent, strict=True):
            self.ids.append(token)
            i = len(self.ids) - 1
            text_of = piece(self.fmt, self.tokenizer, self.ids, i, given if self.texts else None)
            self.fixed = token in self.fmt.special or token in self.fmt.ids.values()
            if token in self.fmt.special:
                out += self._show(self.cutter.token(text_of, token in self.fmt.ends))
            else:
                out += self._show(self.cutter.feed(text_of))
        return out

    def finish(self) -> list[tuple[str, str]]:
        ready, self.ready = self.ready, []
        rest = "" if self.texts else tail(self.fmt, self.tokenizer, self.ids)
        return ready + self._show([*self.cutter.feed(rest), *self.cutter.finish()])

    @staticmethod
    def _show(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [(kind, text) for kind, text in pairs if kind in (REASONING, ANSWER)]


def covers(spans: list[dict[str, Any]], n: int) -> bool:
    """Whether the spans' `tokens` run forwards, each from where the last ended, from 0 to
    `n`, as `split` writes them: so each ID is in one span, in order. A reply with no IDs
    has no spans."""
    at = 0
    for start, end in (span["tokens"] for span in spans):
        if start != at or end < start:
            return False
        at = end
    return at == n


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
    """A reply's spans, with no prefill (`split_reply`)."""
    return split_reply(fmt, tokenizer, ids, texts)[1]


def split_reply(
    fmt: Format, tokenizer: Any, ids: list[int], texts: list[str], prefill: str = ""
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The prefill's parts and the model's spans, each with its `text`, read as one reply
    that starts with the prefill. A span's text: a marker's IDs decoded with special tokens
    shown; another span's text as the backend sent it beside its IDs (`texts`, one per ID),
    or decoded without special tokens when the backend sent none. A part's text is the
    prefill's own characters (`prefill_tokens`). A think-tags reply is cut by character
    instead (`cut`)."""
    if fmt.name == THINK_TAGS:
        return cut(fmt, tokenizer, ids, texts, prefill)
    given, given_texts = prefill_tokens(tokenizer, prefill)
    every = labels(fmt, tokenizer.decode, [*given, *ids])
    runs = [
        [s["kind"], "".join(given_texts[slice(*s["tokens"])])] for s in spans(every[: len(given)])
    ]
    out = spans(every[len(given) :])
    for span in out:
        part = slice(*span["tokens"])
        if span["kind"] == MARKER:
            span["text"] = tokenizer.decode(ids[part])
        elif texts:
            span["text"] = "".join(texts[part])
        else:
            span["text"] = decoded(tokenizer, ids[part])
    return parted(runs), out


def reply_parts(
    given: list[dict[str, Any]], spans: list[dict[str, Any]], fmt_name: str
) -> tuple[str, str | None]:
    """The whole reply's answer and reasoning (`parts`): the prefill's parts, then the
    model's spans, the run that crosses the seam joined as one."""
    both = [*given, *spans]
    if given and spans and given[-1]["kind"] == spans[0]["kind"]:
        both[len(given) - 1 : len(given) + 1] = [
            {"kind": spans[0]["kind"], "text": given[-1]["text"] + spans[0]["text"]}
        ]
    return parts(both, fmt_name)


def before_answer(call: dict[str, Any]) -> str | None:
    """A reply's text before its answer: the prefill's parts, then the model's spans, up to
    the first answer part, markers as written. "" with no thinking format, where the whole
    reply is the answer; None when the reply has no answer."""
    parts = parts_before_answer(call)
    return None if parts is None else "".join(part["text"] for part in parts)


def parts_before_answer(call: dict[str, Any]) -> list[dict[str, Any]] | None:
    """`before_answer`'s parts, each with its kind: [] with no thinking format, None when
    the reply has no answer."""
    if "thinking_format" not in call:
        return []
    both = [*(call.get("prefill_parts") or []), *call["output_spans"]]
    first = next((i for i, part in enumerate(both) if part["kind"] == ANSWER), None)
    return None if first is None else both[:first]


def decoded(tokenizer: Any, ids: list[int]) -> str:
    """These IDs' text with no special token in it, as the text check compares."""
    return tokenizer.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def control_ids(tokenizer: Any) -> set[int]:
    """The tokenizer's control tokens: each added token marked special, and each it names."""
    tok = tokenizer.tok
    return {i for i, t in tok.added_tokens_decoder.items() if t.special} | set(tok.all_special_ids)


def control_runs(tokenizer: Any, ids: list[int]) -> list[dict[str, Any]]:
    """A reply with no format, as spans: each run of control tokens decoded with them shown,
    as a MARKER, and the text between as `decoded` gives it, with no kind; each with its
    `tokens`, as a format's spans."""
    special = control_ids(tokenizer)
    out, start = [], 0
    for control, run in itertools.groupby(ids, special.__contains__):
        run = list(run)
        text = tokenizer.decode(run) if control else decoded(tokenizer, run)
        out.append({"text": text, "kind": MARKER if control else None})
        out[-1]["tokens"], start = [start, start + len(run)], start + len(run)
    return out


def parts(spans: list[dict[str, Any]], fmt_name: str) -> tuple[str, str | None]:
    """The answer, and the reasoning or None: several reasoning messages are joined with a
    blank line, but a think-tags reply's runs of reasoning, which come from one block, with
    nothing between. Text that is neither goes in neither."""
    answer = "".join(s["text"] for s in spans if s["kind"] == ANSWER)
    reasoning = [s["text"] for s in spans if s["kind"] == REASONING]
    joined_by = "" if fmt_name == THINK_TAGS else "\n\n"
    return answer, joined_by.join(reasoning) if reasoning else None
