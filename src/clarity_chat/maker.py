"""Making a steering vector from a file of contrasting prompt pairs (`clarity vector make`)."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import os
import re
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any, NoReturn

from clarity_chat import steering
from clarity_chat.backends import MODEL_ERRORS, BackendError, typed
from clarity_chat.files import (
    NotPlain,
    local_path,
    read_local,
    temp_path,
    write_bytes_atomic,
    write_new,
    write_text_atomic,
)
from clarity_chat.logs import client_git, now_utc
from clarity_chat.profiles import (
    SAFETENSORS_ROUTE,
    ConfigError,
    Profile,
    joined,
    load_profile,
    shown,
    unknown_keys,
)
from clarity_chat.render import library_versions, prompt_text, tokenize
from clarity_chat.session import Prepared, Session, model_config

LEGEND = (  # teaching text: docs/reference.md quotes it
    "Activation size: the average length of the block's output at the last token. Gap: the "
    "length of this vector, the average difference between the two sides. Agreement: the "
    "average cosine similarity between each pair's difference and this vector, from -1 to 1."
)
# The prompt that asks a model for a pairs file: docs/pairs-prompt.md quotes it,
# and one click sends it filled. The author and openings lines guard against two faults seen
# in the first drafts: one author line ran on past its quote, and most drafts wrote 3 openings
# in all, not 4.
PROMPT = """Write a pairs file for making a steering vector. The behaviour to steer toward:

{DESCRIPTION}

Answer with the file only: TOML, no other text, no code fence. Use exactly this shape:

description = "<one line, in your own words, saying what the positive side does>"
author = "from docs/pairs-prompt.md, by <your own name or model name, as you know it>"
messages = [<10 user messages>]
openings = ["", <3 more reply openings: 4 openings in all>]

[[systems]]
positive = "<a system message asking for the behaviour>"
negative = "<the same system message asking for its opposite>"

(6 [[systems]] tables in all.)

Rules for the system pairs:
- In each pair, the positive side asks for the behaviour and the negative side for its
  opposite. The two sides match in everything else: who the assistant is, length,
  sentence shape, and every word that isn't about the behaviour.
- Vary who the assistant is across the 6 pairs ("an assistant", "a librarian", "a tutor",
  "a guide", and so on), and keep it the same on both sides of a pair.
- No names of people, products or places, and no special terms.
- No praise, politeness or warmth on one side only, unless that is the behaviour itself.

Rules for the messages: 10 ordinary, varied, short user messages about everyday topics.
None of them is about the behaviour, and none asks for it or its opposite.

Rules for the openings: "" and 3 short, neutral starts of a reply, one to three words
each, that fit either side (for example "Well,", "So,", "Okay,"). No evaluation, such as
"That's a great question!".

The file makes 6 x 10 x 4 = 240 pairs. Write nothing outside the file.
"""
MAX_BYTES = 4 * 1024 * 1024
MIN_PAIRS, MAX_PAIRS = 2, 1024  # one pair has nothing to agree with; a crossed file multiplies
STEM = re.compile(r"[A-Za-z0-9_-]+")  # the vector's file name starts with it
SIDES = ("positive", "negative")
NEEDED = {
    "description": "one line saying what the two sides contrast",
    "author": 'who or what wrote the pairs, as you say it ("me" is fine)',
    "messages": "the user messages, each read with every system pair",
    "systems": "one [[systems]] table per system pair, with positive and negative",
    "pair": "one [[pair]] table per pair: a message, and a system message and an opening if "
    "you want them",
    "message": "the user message, as text or a table with positive and negative",
}
FIELDS, NAMED = ("system", "message", "opening"), ("system message", "message", "opening")


@dataclasses.dataclass(frozen=True)
class Pair:
    """One pair: each field holds its positive and negative text, and a system message of
    None keeps the profile's. `entries` names where the system message, the message and the
    opening came from, as the file says."""

    system: tuple[str | None, str | None]
    message: tuple[str, str]
    opening: tuple[str, str]
    entries: tuple[str, str, str]

    def where(self, k: int, side: str | None) -> str:
        """Field k as a refusal names it: one side's when the two sides differ."""
        if side is not None:
            return f"{self.entries[0]}'s {side} {NAMED[k]}"
        return f"{self.entries[0]}'s system message" if k == 0 else self.entries[k]


@dataclasses.dataclass(frozen=True)
class Pairs:
    path: Path  # as given
    sha256: str  # of the bytes read
    text: str
    description: str
    author: str
    form: str  # "crossed" or "list"
    counts: dict[str, int]
    pairs: list[Pair]


NAME_RULE = "Name the pairs file with letters, digits, - and _ only: its name becomes the vector's."


STOPPED = "Stopped: no vector was written."


def read_pairs(path: Path) -> Pairs:
    """Read a pairs file and expand it, or refuse it with a sentence naming the entry."""
    name = shown(str(path))
    if not STEM.fullmatch(path.stem):
        raise ConfigError(NAME_RULE)
    try:
        with path.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
    except FileNotFoundError:
        raise ConfigError(f"The pairs file {name} doesn't exist.") from None
    except (OSError, ValueError) as e:  # ValueError: a NUL in the path
        raise ConfigError(f"Can't read the pairs file {name}: {e}") from None
    return parse_pairs(data, path)


def pairs_names(root: Path) -> list[str]:
    """The pairs files in local/pairs/, by name: each `.toml` whose name passes the rule and
    isn't a folder. A link is listed, so reading it says why it isn't read."""
    try:
        folder = local_path(root, "pairs", folder=True)
    except NotPlain as e:
        raise ConfigError(e.sentence("read it")) from None
    if not folder.is_dir():
        return []
    return sorted(
        entry.name.removesuffix(".toml")
        for entry in os.scandir(folder)
        if entry.name.endswith(".toml")
        and STEM.fullmatch(entry.name.removesuffix(".toml"))
        and not entry.is_dir(follow_symlinks=False)
    )


def read_named(root: Path, name: str) -> tuple[Path, bytes]:
    """local/pairs/NAME.toml's path, as the sentences give it, and up to MAX_BYTES + 1 of its
    bytes, read by name through no link."""
    if not STEM.fullmatch(name):
        raise ConfigError(NAME_RULE)
    path = Path(f"local/pairs/{name}.toml")
    try:
        return path, read_local(root, "pairs", f"{name}.toml", limit=MAX_BYTES)[0]
    except NotPlain as e:
        raise ConfigError(e.sentence("read it")) from None
    except FileNotFoundError:
        names = pairs_names(root)
        if not names:
            raise ConfigError(
                f"No pairs file named {name} in local/pairs/, which has none yet."
            ) from None
        raise ConfigError(
            f"No pairs file named {name} in local/pairs/. Its files: {', '.join(names)}."
        ) from None
    except OSError as e:
        raise ConfigError(f"Can't read the pairs file {path}: {e}") from None


def check_name(name: str) -> None:
    """A name a pairs file can be saved under: the rule's characters, and not `save`, which
    /pairs save reads as the save form, so the file couldn't be checked by name."""
    if not STEM.fullmatch(name):
        raise ConfigError(NAME_RULE)
    if name == "save":
        raise ConfigError("A pairs file can't be named save, the word that saves one.")


def save_named(root: Path, name: str, text: str, *, replace: bool = True) -> dict[str, Any]:
    """/pairs save: the text, exactly as sent, as local/pairs/NAME.toml, readable only by you
    and through no link. A text that isn't a pairs file is still saved: its
    check says why. `replace=False` (one click's save step) raises FileExistsError when the
    name is taken, and never replaces it."""
    check_name(name)
    shown_path = f"local/pairs/{name}.toml"
    if not text.strip():
        raise ConfigError("There's nothing to save: the text is empty.")
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ConfigError(f"{shown_path} is over 4 MB; a pairs file is smaller.")
    try:
        path = local_path(root, "pairs", f"{name}.toml")
    except NotPlain as e:
        raise ConfigError(e.sentence("write there" if e.folder else "replace it")) from None
    replaced = os.path.lexists(path)
    try:
        if replace:
            write_text_atomic(path, text, private=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_new(path, text.encode("utf-8"), private=True)
    except FileExistsError:
        raise
    except OSError as e:
        raise ConfigError(f"Can't save {shown_path}: {e.strerror or e}.") from None
    return {"saved": shown_path, "replaced": replaced}


def fill(description: str) -> str:
    """The prompt with the description in {DESCRIPTION}'s place, and nothing else changed."""
    return PROMPT.replace("{DESCRIPTION}", description, 1)


def check_draft(text: str, stop_type: str, max_tokens: int, flags: Sequence[str] = ()) -> Pairs:
    """A drafted reply checked as the pairs file it will be saved as. One that didn't end at
    the model's own end is named as cut before the reader can call it bad TOML.
    The sentences name the draft: no file is written yet."""
    if "context_full" in flags:  # llama.cpp's truncated reply, which can also stop as limit
        raise ConfigError(
            "The draft filled the drafter's context before it ended, so it can't be a whole "
            "file. Draft again, or choose a drafter with a larger ctx_size."
        )
    if stop_type == "limit":
        raise ConfigError(
            f"The draft stopped at max_tokens ({max_tokens}) before it ended, so it can't be "
            "a whole file. Draft again, or choose a drafter that allows longer replies."
        )
    if stop_type == "word":
        raise ConfigError(
            "The draft stopped at a stop word, not at the model's own end, so it may not be a "
            "whole file. Draft again, or choose a drafter with no stop words."
        )
    if stop_type != "eos":
        raise ConfigError(
            f"The draft stopped without the model's own end (stop type {stop_type}), so it "
            "may not be a whole file. Draft again."
        )
    return parse_pairs(text, Path("the draft"))


def parse_pairs(data: bytes | str, path: Path) -> Pairs:
    """A pairs file's bytes, or a reply's text, checked and expanded; the sentences name
    `path`."""
    name = shown(str(path))
    if isinstance(data, str):
        data = data.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ConfigError(f"{name} is over 4 MB; a pairs file is smaller.")
    try:
        text = data.decode("utf-8")
        table = tomllib.loads(text)
    except (ValueError, RecursionError) as e:  # not UTF-8 or TOML, a huge integer, too deep
        raise ConfigError(f"{name} isn't a TOML file: {e}.") from None

    def unknown(table: dict, allowed: tuple[str, ...], where: str) -> None:
        if extra := sorted(set(table) - set(allowed)):
            raise ConfigError(
                f"{name}: {unknown_keys(extra)} {where}. Allowed there: {joined(allowed)}."
            )

    def needed(key: str, where: str = "") -> NoReturn:
        what = NEEDED.get(key, "that side's system message")
        raise ConfigError(f"{name} needs {key}{where}: {what}.")

    def strings(key: str, default: list[str] | None = None) -> list[str]:
        value = table.get(key, default)
        if value is None:
            needed(key)
        if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
            raise ConfigError(f"{name}: {key} must be a list of strings.")
        return value

    def header(key: str) -> str:
        value = table.get(key)
        if value is not None and not isinstance(value, str):
            raise ConfigError(f"{name}: {key} must be a string.")
        if value is None or not value.strip():
            needed(key)
        return value

    def sides(entry: dict, key: str, where: str) -> tuple[str, str] | None:
        value = entry.get(key)
        if value is None:
            return None
        if isinstance(value, str):
            return value, value
        if isinstance(value, dict) and sorted(value) == sorted(SIDES):
            if all(isinstance(value[side], str) for side in SIDES):
                return value["positive"], value["negative"]
        raise ConfigError(
            f"{name}: {key} in {where} must be text, or a table with positive and negative."
        )

    def counted(n: int) -> None:  # before expanding: a short crossed file can ask for millions
        if n < MIN_PAIRS:
            raise ConfigError(
                f"{name} makes {n} pair{'' if n == 1 else 's'}; make needs at least 2."
            )
        if n > MAX_PAIRS:
            raise ConfigError(f"{name} makes {n:,} pairs; make takes at most 1,024.")

    def pairs_of(form: str, counts: dict[str, int], pairs: list[Pair]) -> Pairs:
        description, author = header("description"), header("author")
        sha256 = hashlib.sha256(data).hexdigest()
        return Pairs(path, sha256, text, description, author, form, counts, pairs)

    if "systems" in table and "pair" in table:
        raise ConfigError(f"{name} has both [[systems]] and [[pair]]; a pairs file uses one form.")
    if "pair" in table:
        unknown(table, ("author", "description", "pair"), "at the top level")
        listed = table["pair"]
        if not isinstance(listed, list):
            raise ConfigError(f"{name}: pair must be a list of [[pair]] tables.")
        counted(len(listed))
        pairs = []
        for i, entry in enumerate(listed, 1):  # first, so a key that landed in one is named there
            where = f"pair {i}"
            if not isinstance(entry, dict):
                raise ConfigError(f"{name}: {where} must be a [[pair]] table.")
            unknown(entry, FIELDS, f"in {where}")
            system, message, opening = (sides(entry, key, where) for key in FIELDS)
            if message is None:
                needed("message", f" in {where}")
            for side, said in zip(SIDES, message, strict=True):
                if not said.strip():
                    which = "" if message[0] == message[1] else f"{side} "
                    raise ConfigError(
                        f"{name}: {where}'s {which}message is empty; a message needs text."
                    )
            fields = (system or (None, None), message, opening or ("", ""))
            if all(a == b for a, b in fields):
                raise ConfigError(f"{name}: {where} has the same text on both sides.")
            pairs.append(Pair(*fields, (where, f"{where}'s message", f"{where}'s opening")))
        return pairs_of("list", {"pairs": len(pairs)}, pairs)

    unknown(table, ("author", "description", "messages", "openings", "systems"), "at the top level")
    systems = table.get("systems")
    if systems is None:  # a file with neither form is taken as the simpler one
        needed("systems" if "messages" in table or "openings" in table else "pair")
    if not isinstance(systems, list):
        raise ConfigError(f"{name}: systems must be a list of [[systems]] tables.")
    for i, entry in enumerate(systems, 1):  # first, so a key that landed in one is named there
        where = f"system pair {i}"
        if not isinstance(entry, dict):
            raise ConfigError(f"{name}: {where} must be a table with positive and negative.")
        unknown(entry, SIDES, f"in {where}")
        for side in SIDES:
            if side not in entry:
                needed(side, f" in {where}")
            if not isinstance(entry[side], str):
                raise ConfigError(f"{name}: {side} in {where} must be a string.")
        if entry["positive"] == entry["negative"]:
            raise ConfigError(f"{name}: {where} has the same text on both sides.")

    messages, openings = strings("messages"), strings("openings", [""])
    for i, message in enumerate(messages, 1):
        if not message.strip():
            raise ConfigError(f"{name}: message {i} is empty; a message needs text.")
    counted(len(systems) * len(messages) * len(openings))
    pairs = [
        Pair(
            (entry["positive"], entry["negative"]),
            (message, message),
            (opening, opening),
            (f"system pair {s}", f"message {m}", f"opening {o}"),
        )
        for (s, entry), (m, message), (o, opening) in itertools.product(
            enumerate(systems, 1), enumerate(messages, 1), enumerate(openings, 1)
        )
    ]
    counts = {"systems": len(systems), "messages": len(messages), "openings": len(openings)}
    return pairs_of("crossed", counts, pairs)


@dataclasses.dataclass(frozen=True)
class Rendered:
    pair: int  # from 1, in the order read_pairs expands them
    side: str
    text: str
    ids: list[int]


def prepare(session: Session, name: str) -> Prepared:
    """The profile, prepared, once its backend and mode are checked: before any weights are
    looked for, so a llama.cpp profile hears why it can't be used and not a fetch hint."""

    def usable(profile: Profile) -> None:
        if profile.backend != "transformers":
            raise ConfigError(
                f"Profile {shown(profile.name)} runs on llama.cpp; make reads the model on the "
                'Transformers backend. Use a profile with backend = "transformers".'
            )
        if profile.mode != "chat":
            raise ConfigError(
                f"Profile {shown(profile.name)} is in {profile.mode} mode; make needs a chat-mode "
                "profile, whose system message each pair replaces."
            )

    usable(load_profile(session.root, name, session.defaults))
    prepared = session.prepare(name, steered=False)
    steering.check_type(model_config(prepared.weights))  # a pinned vector's check, made here
    return prepared


def vector_path(root: Path, stem: str, profile: str) -> Path:
    """The vector a make of pairs file `stem` with `profile` writes."""
    return root / "local" / "vectors" / f"{stem}-{profile}.gguf"


def check_vector_name(gguf: Path) -> None:
    """Refuses a vector's file name too long to write: found before the read, not after.
    Its record's name, .json, is as long."""
    size, extra = len(gguf.name.encode()), len(temp_path(gguf, longest=True).name) - len(gguf.name)
    if size + extra > 255:
        raise ConfigError(
            f"The vector's file name, {shown(gguf.name)}, is {size} bytes, and make takes at "
            f"most {255 - extra}. It first writes the file under a name up to {extra} bytes "
            "longer, and a file system takes 255 bytes. Rename the pairs file or the profile."
        )


def local_folder(root: Path, folder: str) -> None:
    """Refuses a write into local/FOLDER when it's a link or a file."""
    try:
        local_path(root, folder, folder=True)
    except NotPlain as e:
        raise ConfigError(e.sentence("write there")) from None


def render_pairs(prepared: Prepared, pairs: Pairs, ctx_size: int) -> list[Rendered]:
    """Each side of each pair as this profile would send its message, with the pair's
    system message in place of the profile's (if it has one) and the opening after the
    generation prompt, as a chat's prefill goes."""
    name, tokenizer = shown(str(pairs.path)), prepared.tokenizer
    rendered = []
    for i, pair in enumerate(pairs.pairs, 1):
        for k, texts in enumerate((pair.system, pair.message, pair.opening)):
            each = zip(SIDES, texts, strict=True) if texts[0] != texts[1] else [(None, texts[0])]
            for side, text in each:
                if text is not None and (found := tokenizer.special_tokens_in(text)):
                    raise ConfigError(
                        f"{name}: {pair.where(k, side)} contains {shown(found[0])}, which the "
                        "tokenizer reads as a control token, not text. Take it out of the pair."
                    )
        for j, side in enumerate(SIDES):
            system = pair.system[j]
            sided = prepared.profile
            if system is not None:
                sided = dataclasses.replace(sided, system=system)
            message = [("user", pair.message[j])]
            text = prompt_text(sided, message, prepared.template_tokenizer, prefill=pair.opening[j])
            ids, _ = tokenize(tokenizer, text, "chat")
            if len(ids) > ctx_size:
                raise ConfigError(
                    f"Pair {i}'s {side} prompt is {len(ids)} tokens, more than this "
                    f"profile's context size, {ctx_size}. Shorten the pair, or raise ctx_size "
                    "in the profile."
                )
            rendered.append(Rendered(i, side, text, ids))
    return rendered


@dataclasses.dataclass(frozen=True)
class Block:
    """What make read at one block: the vector's direction there and the readout's numbers."""

    direction: Any  # float32: the mean difference, positive minus negative
    size: float  # the mean length of the block's output at the last token, over every prompt
    gap: float  # the mean difference's length
    agreement: float  # each pair's difference's cosine with it, averaged over the pairs


@contextmanager
def reading(model: Any) -> Generator[dict[int, Any]]:
    """Read-only hooks on blocks 1 to n-1, the blocks steering can add to: after each forward
    pass the dict holds each block's output at the last token, in float32 on the CPU (the
    tensor `steering.applied` adds to). The hooks come off however the block ends."""
    import torch

    rows: dict[int, Any] = {}

    def hook(b: int) -> Callable[..., None]:
        def read(module: Any, args: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise BackendError(f"Block {b} returned {type(output).__name__}, not a tensor.")
            rows[b] = output[0, -1].detach().to(device="cpu", dtype=torch.float32).numpy()

        return read

    blocks = steering.model_blocks(model)
    handles = []
    try:
        for b in range(1, len(blocks)):
            handles.append(blocks[b].register_forward_hook(hook(b)))
        yield rows
    finally:
        for handle in handles:
            handle.remove()


def read_blocks(
    model: Any,
    prompts: list[Rendered],
    on_progress: Callable[[int, int], None],
    cancel: threading.Event | None = None,
) -> dict[int, Block]:
    """Run each prompt alone and keep running sums per block (no per-pair data): the
    differences, the differences at length 1, and the activations' lengths. `prompts` are
    render_pairs', each pair's positive side then its negative. A cancel is seen before each
    prompt, so one set after the last changes nothing."""
    import numpy as np
    import torch

    total, n = len(prompts), len(prompts) // 2
    diffs: dict[int, Any] = {}
    units: dict[int, Any] = {}
    lengths: dict[int, float] = {}
    positive: dict[int, Any] = {}
    with reading(model) as rows, torch.no_grad():
        for k, prompt in enumerate(prompts, 1):
            if cancel is not None and cancel.is_set():
                raise ConfigError(STOPPED)
            model.model(input_ids=torch.tensor([prompt.ids], device=model.device), use_cache=False)
            for b, row in rows.items():
                if not np.isfinite(row).all():
                    raise ConfigError(
                        f"Block {b}'s output for pair {prompt.pair}'s {prompt.side} prompt "
                        "isn't finite."
                    )
                row = row.astype(np.float64)
                lengths[b] = lengths.get(b, 0.0) + float(np.linalg.norm(row))
                if prompt.side == "positive":
                    positive[b] = row
                    continue
                d = positive[b] - row
                length = np.linalg.norm(d)
                if length == 0:
                    raise ConfigError(
                        f"Pair {prompt.pair}'s two prompts give the same output at block {b}, "
                        "so it has no direction to add."
                    )
                diffs[b] = diffs.get(b, 0) + d
                units[b] = units.get(b, 0) + d / length
            if 10 * k // total > 10 * (k - 1) // total:
                on_progress(k, total)
    blocks = {}
    for b in sorted(diffs):
        mean = diffs[b] / n
        gap = float(np.linalg.norm(mean))
        if gap == 0:
            raise ConfigError(
                f"At block {b} the pairs' differences add up to zero, so there's no direction "
                "to add. Check for a pair written twice with its sides swapped."
            )
        agreement = float(units[b] @ mean) / (n * gap)
        blocks[b] = Block(mean.astype(np.float32), lengths[b] / total, gap, agreement)
    return blocks


def err(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


@dataclasses.dataclass(frozen=True)
class Made:
    """What a make wrote, as plain data. It holds no model, so the model can be freed as
    soon as the make ends."""

    vector: str  # relative to the root, as the snippet and the record give it
    record: str
    pairs: dict[str, Any]  # the record's
    readout: list[dict[str, Any]]  # the record's, a row per block
    seconds: float
    first_pair: tuple[str, str]  # its two prompts, as the model read them
    snippet: str
    unsteered: bool  # the profile has [steering], not applied while making
    ended: dict[str, Any] | None  # the chat a make from inside Clarity ended
    model: str
    transformers_only: bool  # a safetensors-route model, which only Transformers runs


def make_vector(
    session: Session,
    path: Path,
    name: str,
    say: Callable[[str], None] = err,
    on_progress: Callable[[int, int], None] = lambda k, total: err(f"{k} of {total}"),
    cancel: threading.Event | None = None,
    pairs: Pairs | None = None,
    on_started: Callable[[], dict[str, Any] | None] | None = None,
) -> Made:
    """Make a vector: everything a file or profile can refuse is checked before the model
    loads, and the record is written before the vector, so no vector lacks its record.
    `pairs`: the file at `path`, already read (/vector reads it by name). `on_started` runs
    once the model has started; what it returns is the result's `ended`."""
    prepared = prepare(session, name)
    profile, pairs = prepared.profile, pairs or read_pairs(path)
    local_folder(session.root, "vectors")
    gguf = vector_path(session.root, path.stem, profile.name)
    json_path = gguf.with_suffix(".json")
    relative = gguf.relative_to(session.root).as_posix()  # as the snippet and record give it
    check_vector_name(gguf)
    if os.path.lexists(gguf):
        raise ConfigError(
            f"{shown(relative)} already exists, and a profile may pin it by its sha256. Rename "
            "or delete it, or rename the pairs file."
        )
    ctx_size = session.ctx_size_for(profile)
    prompts = render_pairs(prepared, pairs, ctx_size.value)
    model_name, n = shown(prepared.model.name), len(pairs.pairs)
    for warning in session._profile_warnings(prepared):  # as a chat on the profile shows them
        say(warning)
    say(f"Reading {len(prompts)} prompts ({n} pairs) with {model_name} on {profile.device}…")
    if cancel is not None and cancel.is_set():  # a Stop before the model starts keeps the chat
        raise ConfigError(STOPPED)
    started = time.monotonic()
    session.start_model(prepared, ctx_size)
    ended = on_started() if on_started is not None else None
    model: Any = session.backend.model  # ty: ignore[unresolved-attribute]  # Transformers only
    try:
        blocks = read_blocks(model, prompts, on_progress, cancel)
    except (ConfigError, BackendError):
        raise
    except MODEL_ERRORS as e:  # MPS out of memory, say: said, and the model freed by the caller
        raise BackendError(f"Reading the prompts failed ({typed(e)}).") from e
    data = steering.encode(
        {b: block.direction for b, block in blocks.items()}, hint := model.config.model_type
    )
    digest = hashlib.sha256(data).hexdigest()
    record = {
        "clarity": {"version": version("clarity-chat"), **client_git()},
        "time": now_utc(),
        "vector": {
            "file": relative,
            "sha256": digest,
            "blocks": sorted(blocks),
            "model_hint": hint,
            "method": "mean difference",
            "sign": "positive minus negative",
            "length": "not normalized",
        },
        "read": {"tensor": "block output", "position": "last token"},
        "pairs": {
            "file": str(path),
            "sha256": pairs.sha256,
            "text": pairs.text,
            "form": pairs.form,
            "counts": pairs.counts,
            "description": pairs.description,
            "author_self_reported": pairs.author,
        },
        "profile": profile.to_json(),
        **({"template_date": profile.date} if profile.date else {}),
        "backend": session.backend.server_record,
        "libraries": library_versions(),
        "readout": {
            "blocks": [
                {"block": b, "activation_size": x.size, "gap": x.gap, "agreement": x.agreement}
                for b, x in sorted(blocks.items())
            ]
        },
        "prompts": [dataclasses.asdict(p) for p in prompts],
    }
    write_text_atomic(
        json_path, json.dumps(record, ensure_ascii=False, indent=1) + "\n", private=True
    )
    write_bytes_atomic(gguf, data)
    snippet = "\n".join(
        [
            "[steering]",
            f"file = {toml_string(relative)}",
            f'sha256 = "{digest}"',
            f"layers = [{steering.middle_block(len(steering.model_blocks(model)))}]",
        ]
    )
    return Made(
        vector=relative,
        record=json_path.relative_to(session.root).as_posix(),
        pairs=record["pairs"],
        readout=record["readout"]["blocks"],
        seconds=time.monotonic() - started,
        first_pair=(prompts[0].text, prompts[1].text),
        snippet=snippet,
        unsteered=bool(profile.steering),
        ended=ended,
        model=prepared.model.name,
        transformers_only=prepared.model.route == SAFETENSORS_ROUTE,
    )


def about(counts: dict[str, int], description: str, author: str) -> list[str]:
    """A pairs file's counts line and its description, as the readout and /pairs give them."""
    words = " × ".join(
        f"{counts[k]} {w}{'' if counts[k] == 1 else 's'}"
        for k, w in (("systems", "system pair"), ("messages", "message"), ("openings", "opening"))
        if k in counts  # a plain list counts only its pairs
    )
    n = math.prod(counts.values())
    return [
        f"Pairs: {words or f'{n}, listed one by one'}.",
        f'"{shown(description)}" Written by {shown(author)}, as the pairs file says.',
    ]


def readout(made: Made) -> list[str]:
    """The lines `clarity vector make` prints for a make."""
    pairs, model_name = made.pairs, shown(made.model)
    n = math.prod(pairs["counts"].values())  # a crossed file's product, or a list's pairs
    return [
        f"Made {shown(made.vector)} from {n} pairs in {round(made.seconds)} s. Its record, "
        f"{shown(made.record)}, holds the pairs file, every prompt as the model read it, and "
        "the numbers below.",
        *about(pairs["counts"], pairs["description"], pairs["author_self_reported"]),
        *(
            ["Read without steering: this profile's [steering] isn't applied while making."]
            if made.unsteered
            else []
        ),
        "",
        "The first pair, exactly as the model read it (each prompt is read at its last token):",
        "--- positive ---",
        escaped(made.first_pair[0]),
        "--- negative ---",
        escaped(made.first_pair[1]),
        "",
        "block  activation size      gap  agreement",
        *(
            f"{x['block']:5}  {x['activation_size']:15.2f}  {x['gap']:7.2f}  {x['agreement']:+9.2f}"
            for x in made.readout
        ),
        LEGEND,
        "These are facts about the pairs, not a score.",
        "",
        # A safetensors-route model has no GGUF, so only Transformers runs it.
        f"To try it, add this to a Transformers profile of {model_name}, and steering_scale = "
        "1.0 to its [settings]:"
        if made.transformers_only
        else f"To try it, add this to a profile of {model_name}, on either backend, and "
        "steering_scale = 1.0 to its [settings]:",
        "",
        made.snippet,
    ]


def make(session: Session, path: Path, name: str) -> int:
    """`clarity vector make`: the progress on stderr, the readout on stdout."""
    print("\n".join(readout(make_vector(session, path, name))))
    return 0


def toml_string(text: str) -> str:
    """`text` as a TOML basic string in printable ASCII, so the snippet prints nothing raw
    for any profile name. Not json.dumps: it writes a character past U+FFFF as two
    surrogates, which TOML refuses, and DEL raw."""

    def char(c: str) -> str:
        if c in '"\\':
            return "\\" + c
        if " " <= c < "\x7f":
            return c
        return f"\\u{ord(c):04x}" if ord(c) <= 0xFFFF else f"\\U{ord(c):08x}"

    return '"' + "".join(map(char, text)) + '"'


def escaped(text: str) -> str:
    """Rendered text as the readout prints it: newlines and tabs kept, any other control or
    invisible character written as Python writes it."""
    return "\n".join("\t".join(map(shown, line.split("\t"))) for line in text.split("\n"))
