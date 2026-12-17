"""From a profile and a conversation to the exact prompt text and token IDs.

The client renders and tokenizes every prompt itself, with the model's Hugging Face
tokenizer and `add_special_tokens=False`; backends only ever receive token IDs.
"""

from __future__ import annotations

import bisect
import json
import os
import secrets
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache, cached_property
from importlib.metadata import version
from pathlib import Path
from typing import Any

from clarity_chat.files import read_text, sha256_text
from clarity_chat.profiles import COMMIT_RE, ConfigError, Profile, joined, run_hint, written

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")  # no "PyTorch was not found" banner

# Files a tokenizer (and its chat template) can need. Weights are never part of it.
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
]


class NotCached(ConfigError):
    """A tokenizer that isn't in the Hugging Face cache: `clarity fetch` puts it there."""


@cache
def library_versions() -> dict[str, str]:
    """Rendering and tokenization depend on these, so every call logs them."""
    return {name: version(name) for name in ("transformers", "tokenizers", "jinja2")}


def from_pretrained(cls: Any, folder: Path, **kwargs: Any) -> Any:
    """`cls.from_pretrained(folder)` without the folder's own Python code. Without
    trust_remote_code=False, Transformers asks on stdin whether to run it, and a "y" typed
    in the chat would. Clarity runs only its own code and locked libraries."""
    try:
        return cls.from_pretrained(folder, trust_remote_code=False, **kwargs)
    except ValueError as e:
        if "custom code" not in str(e):
            raise
        raise ConfigError(
            f"{folder} needs its own Python code to load, which Clarity doesn't run."
        ) from e


@dataclass
class Tokenizer:
    """A Hugging Face tokenizer, loaded from a local folder, plus where it came from."""

    tok: Any  # transformers.PreTrainedTokenizerBase
    source: dict[str, str]  # {"repo", "revision"} or {"path"}
    config: dict[str, Any]  # tokenizer_config.json as written

    @classmethod
    def from_dir(cls, folder: Path, source: dict[str, str] | None = None) -> Tokenizer:
        from transformers import AutoTokenizer

        config_path = folder / "tokenizer_config.json"
        config = json.loads(read_text(config_path)) if config_path.is_file() else {}
        tok = from_pretrained(AutoTokenizer, folder, local_files_only=True)
        return cls(tok=tok, source=source or {"path": folder.as_posix()}, config=config)

    @classmethod
    def from_hub(cls, repo: str, revision: str) -> Tokenizer:
        """Load from the Hugging Face cache only; `clarity fetch` puts the files there. Only
        by commit hash: for a branch or tag the cache follows its `refs` file, which can name
        a folder outside the cache, and replay and export pass a log's revision, untrusted."""
        from huggingface_hub import snapshot_download

        if not isinstance(revision, str) or not COMMIT_RE.fullmatch(revision):
            raise ConfigError(
                f"Tokenizer {repo}'s revision {revision!r} isn't a commit hash, so Clarity "
                "won't read it from the Hugging Face cache."
            )
        try:
            folder = snapshot_download(
                repo, revision=revision, allow_patterns=TOKENIZER_FILES, local_files_only=True
            )
        except Exception as e:  # huggingface_hub raises several types for "not cached"
            raise NotCached(
                f"Tokenizer {repo}@{revision[:12]} isn't in the Hugging Face cache "
                f"({e}). {run_hint('fetch MODEL')} MODEL is the model that uses it."
            ) from e
        return cls.from_dir(Path(folder), {"repo": repo, "revision": revision})

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int]) -> str:
        """The text these IDs stand for, special tokens included and spaces untouched."""
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    @cached_property
    def max_token_bytes(self) -> int | None:
        """The longest token's text, in UTF-8 bytes: no token covers more of a text, so a
        text of B bytes takes at least B / this many tokens. Decoded one token at a time, a
        piece of a character comes out as U+FFFD (3 bytes), never shorter than the bytes it
        covers. It holds for tokenizers whose tokens decode back to the text, as byte-level
        BPE's do (Clarity's are). None for any other tokenizer: a normalizer (NFC can shrink
        text) or another decoder (SentencePiece's drops a lone token's leading space) breaks
        the premise, and its counts are then taken exactly."""
        from tokenizers import decoders

        backend = getattr(self.tok, "backend_tokenizer", None)
        if backend is None or backend.normalizer is not None:
            return None
        if not isinstance(backend.decoder, decoders.ByteLevel):
            return None
        texts = self.tok.batch_decode(
            [[i] for i in range(len(self.tok))],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return max((len(text.encode("utf-8")) for text in texts), default=1)

    @property
    def named(self) -> str:
        """The tokenizer as a message names it: the repo and the commit's first 12
        characters, as `repo@0123456789ab`, or the folder it was read from."""
        if "repo" in self.source:
            return f"{self.source['repo']}@{self.source['revision'][:12]}"
        return self.source["path"]

    @property
    def bos(self) -> tuple[str | None, int | None]:
        return self.tok.bos_token, self.tok.bos_token_id

    @cached_property
    def special_token_texts(self) -> list[str]:
        """Texts the tokenizer turns into control tokens wherever they appear."""
        texts = {t.content for t in self.tok.added_tokens_decoder.values() if t.special}
        texts.update(self.tok.all_special_tokens)
        return sorted(t for t in texts if t)

    def special_tokens_in(self, text: str) -> list[str]:
        return [t for t in self.special_token_texts if t in text]

    @cached_property
    def flagged_texts(self) -> list[str]:
        """Texts that read as control in your text: the special tokens, and the think tags
        where each is one token, as the reply's split then reads them."""
        from clarity_chat import thinking

        fmt = thinking.format_of(self)
        tags = [thinking.OPEN, thinking.CLOSE] if fmt and fmt.name == thinking.THINK_TAGS else []
        return [*self.special_token_texts, *tags]

    def flagged_in(self, text: str) -> list[str]:
        """The texts in `text` that read as control (`flagged_texts`)."""
        return [t for t in self.flagged_texts if t in text]

    def probe_adds_bos(self) -> bool:
        """Does the tokenizer itself put BOS first when asked to add special tokens?"""
        _, bos_id = self.bos
        with_special = self.tok.encode("a", add_special_tokens=True)
        without = self.tok.encode("a", add_special_tokens=False)
        return bos_id is not None and with_special[:1] == [bos_id] and without[:1] != [bos_id]


def bos_decision(tokenizer: Tokenizer, mode: str) -> dict[str, Any]:
    """Whether to prepend BOS, decided from the tokenizer's config and logged with every call.

    Text and continuation mode: as the tokenizer config says (`add_bos_token`),
    cross-checked against what the tokenizer does; a disagreement is an error. Chat mode:
    never; the chat template writes any BOS itself, and Hugging Face adds none when it
    tokenizes a chat.
    """
    bos_token, bos_id = tokenizer.bos
    config_add = tokenizer.config.get("add_bos_token")
    probe = tokenizer.probe_adds_bos()
    decision: dict[str, Any] = {
        "mode": mode,
        "bos_token": bos_token,
        "bos_token_id": bos_id,
        "config_add_bos_token": config_add,
        "probe_adds_bos": probe,
    }
    if mode == "chat":
        decision["add"] = False
        decision["reason"] = "chat mode: the template writes any BOS; Hugging Face adds none"
        return decision
    if config_add is not None and bool(config_add) != probe:
        raise ConfigError(
            f"Tokenizer {tokenizer.named}: tokenizer_config.json says add_bos_token = "
            f"{written(config_add)}, but the tokenizer {'adds' if probe else "doesn't add"} BOS. "
            "Can't decide BOS handling safely."
        )
    if config_add is not None:
        decision["add"] = bool(config_add)
        decision["reason"] = "tokenizer_config.json add_bos_token"
    else:
        decision["add"] = probe
        decision["reason"] = "no add_bos_token in tokenizer_config.json: the tokenizer's behavior"
    return decision


@dataclass
class Prompt:
    """Exactly what a backend gets: the text, its token IDs, and how they were made."""

    text: str  # the rendered prompt (without a prepended BOS)
    ids: list[int]
    bos: dict[str, Any]  # the BOS decision, plus whether BOS was prepended
    template: dict[str, Any] | None  # chat mode: repo, revision, kwargs
    # Texts found in content (system, priming, header, turns, prefill) that the tokenizer
    # reads as single tokens, not text (flagged_in), as {"in": where, "tokens": [...]}.
    special_in_content: list[dict[str, Any]]
    prefill: str = ""  # the text at the end of `text` the reply starts from


def tokenize(tokenizer: Tokenizer, text: str, mode: str) -> tuple[list[int], dict[str, Any]]:
    decision = bos_decision(tokenizer, mode)
    ids = tokenizer.encode(text)
    bos_id = decision["bos_token_id"]
    decision["text_starts_with_bos"] = bos_id is not None and ids[:1] == [bos_id]
    decision["prepended"] = bool(decision["add"]) and not decision["text_starts_with_bos"]
    if decision["prepended"]:
        assert bos_id is not None  # add is true only when the probe found a BOS token
        ids = [bos_id, *ids]
    return ids, decision


def render_text(profile: Profile, turns: list[tuple[str, str]]) -> str:
    """The text-mode document: header, priming, one line per turn, then `AssistantName:`.

    A model turn is `AssistantName:` followed by its output exactly as returned (which
    usually starts with a space). Header and priming carry their own newlines.
    """
    parts = [profile.header, profile.priming_text]
    for role, text in turns:
        if role == "user":
            parts.append(f"{profile.user_name}: {text}\n")
        else:
            parts.append(f"{profile.assistant_name}:{text}\n")
    parts.append(f"{profile.assistant_name}:")
    return "".join(parts)


def render_continuation(profile: Profile, turns: list[tuple[str, str]]) -> str:
    """The continuation-mode document: priming, then every part, yours and the model's, as
    written, with nothing between and nothing after."""
    return profile.priming_text + "".join(text for _, text in turns)


def chat_template_source(template: Tokenizer, profile: Profile) -> dict[str, Any]:
    """Where the chat template came from, logged with every call: the repo and commit (or
    folder), the kwargs, and the template's sha256."""
    text = template.tok.chat_template
    where = f"Profile {profile.name}: {template.named}"
    fix = "Set template_repo to a repo that has one."
    if isinstance(text, dict) and text:  # Transformers keeps a list of templates by name
        named = joined(sorted(text))
        if len(text) == 1:
            raise ConfigError(
                f"{where} has one chat template, named {named}, not an unnamed one. {fix}"
            )
        raise ConfigError(f"{where} has {len(text)} named chat templates ({named}), not one. {fix}")
    if not isinstance(text, str) or not text:  # an empty list of templates gives {}
        raise ConfigError(f"{where} has no chat template. {fix}")
    return {**template.source, "kwargs": profile.template_kwargs, "sha256": sha256_text(text)}


def unread_kwargs(template_text: str, kwargs: dict[str, Any]) -> list[str]:
    """The template_kwargs the chat template never reads: a misspelt name changes nothing,
    silently. Parsed with the Jinja environment Transformers renders with."""
    if not kwargs:
        return []
    from jinja2 import meta
    from transformers.utils.chat_template_utils import _compile_jinja_template

    environment = _compile_jinja_template(template_text).environment
    read = meta.find_undeclared_variables(environment.parse(template_text))
    return sorted(k for k in kwargs if k not in read)


Reasoning = Sequence[str | None] | None  # each turn's reasoning or None, in turn order


def chat_messages(
    profile: Profile, turns: list[tuple[str, str]], reasoning: Reasoning = None
) -> list[dict[str, str]]:
    """System (if set), then priming, then the conversation, in that order. A turn's
    reasoning, where it has one, goes in `reasoning_content`, the field chat templates read."""
    messages = []
    if profile.system is not None:
        messages.append({"role": "system", "content": profile.system})
    messages.extend(dict(m) for m in profile.priming_messages)
    for (role, text), thought in zip(turns, reasoning or [None] * len(turns), strict=True):
        message = {"role": role, "content": text}
        messages.append(message if thought is None else {**message, "reasoning_content": thought})
    return messages


def earlier_reasoning(template: Tokenizer, profile: Profile) -> str | dict[str, str]:
    """What the chat template does with an earlier reply's reasoning in a plain chat: `kept`
    or `dropped`, seen by rendering one whose reasoning is a placeholder, or `{"unknown":
    reason}` when the template refuses these made-up messages."""
    mark = f"Clarity{secrets.token_hex(6)}Rz"
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "reasoning_content": mark},
        {"role": "user", "content": "Hi"},
    ]
    clock = TemplateClock(replace(profile, date="2000-01-01"))  # an undated profile renders
    try:
        text = render_template(template, profile, messages, True, clock)
    except Exception as e:  # noqa: BLE001 - raise_exception() in the template, Jinja errors
        return {"unknown": f"{type(e).__name__}: {e}"}
    return "kept" if mark in text else "dropped"


def undated(name: str) -> str:
    return (
        f"Profile {name}: this model's chat template writes today's date into the prompt, so "
        "the same messages would make a different prompt tomorrow. Set template_date in the "
        'profile: a date such as 2026-11-30, or "today" to take the date when each chat starts.'
    )


UNDATED_CALL = "the chat template writes the date, and the call was logged before Clarity pinned it"
NOT_PINNED = (  # a new call in such a chat: its logged profile can't take a date
    "This chat's template writes today's date, and the chat was logged before Clarity pinned "
    "it. Start a new chat on a profile with template_date to go on."
)


class TemplateClock:
    """A chat template's strftime_now: midnight of the profile's date. Without a date, a
    template that asks is refused. `called` says whether it asked."""

    def __init__(self, profile: Profile) -> None:
        self.profile, self.called = profile, False

    def __call__(self, form: str) -> str:
        self.called = True
        if self.profile.date is None:
            raise ConfigError(
                NOT_PINNED if self.profile.date_not_logged else undated(self.profile.name)
            )
        return datetime.strptime(self.profile.date, "%Y-%m-%d").strftime(form)


RENDER_LOCK = threading.Lock()


def render_template(
    template: Tokenizer,
    profile: Profile,
    messages: list[dict[str, Any]],
    generation_prompt: bool,
    clock: Any = None,
    **extra: Any,
) -> str:
    """Every chat template render. Transformers compiles a template once per text and gives
    it the machine's clock as strftime_now; here the template's own globals hold `clock`
    (default: the profile's date) for this render only, under a lock, so no other render or
    thread sees it."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    compiled = _compile_jinja_template(template.tok.get_chat_template())
    with RENDER_LOCK:
        compiled.globals["strftime_now"] = clock or TemplateClock(profile)
        try:
            return template.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=generation_prompt,
                **{**profile.template_kwargs, **extra},
            )
        finally:
            del compiled.globals["strftime_now"]


def template_own_text(template: Tokenizer, profile: Profile, before: str, role: str) -> slice:
    """The slice of `before` that the chat template wrote of its own. `before` is the text
    before a call's first message, and `role` is that message's role.

    Two pieces of `before` are left out:
    - The first message's header: `before`'s longest common suffix with what the template
      writes between a turn's end and a later `role` message.
    - The BOS text at the start, if the template writes it. SmolLM2's BOS text is its role
      marker, which its template writes as a marker.

    The probe renders three messages, so a template that requires alternating roles renders."""
    other = "assistant" if role == "user" else "user"
    marks = [f"Clarity{secrets.token_hex(6)}M{i}z" for i in range(3)]
    bos_mark = f"Clarity{secrets.token_hex(6)}Bz"
    text = render_template(
        template,
        profile,
        [{"role": r, "content": m} for r, m in zip((role, other, role), marks, strict=True)],
        False,
        bos_token=bos_mark,
    )
    gap = text[text.index(marks[1]) + len(marks[1]) : text.index(marks[2])]
    end = len(before) - len(os.path.commonprefix([before[::-1], gap[::-1]]))
    bos = profile.template_kwargs.get("bos_token", template.tok.bos_token)
    start = len(bos) if bos and text.startswith(bos_mark) and before.startswith(bos) else 0
    return slice(start, max(start, end))


def render_chat(
    template: Tokenizer,
    profile: Profile,
    turns: list[tuple[str, str]],
    clock: Any = None,
    reasoning: Reasoning = None,
) -> str:
    """The chat template's output for this conversation, ending with the generation prompt."""
    messages = chat_messages(profile, turns, reasoning)
    try:
        text = render_template(template, profile, messages, True, clock)
    except ConfigError:
        raise
    except Exception as e:  # Jinja errors, raise_exception() in the template, bad kwargs
        raise ConfigError(
            f"Profile {profile.name}: the chat template failed: {type(e).__name__}: {e}"
        ) from e
    if not isinstance(text, str):
        raise ConfigError(f"Profile {profile.name}: the chat template didn't return text.")
    return text


def special_in_content(
    tokenizer: Tokenizer,
    profile: Profile,
    turns: list[tuple[str, str]],
    reasoning: Reasoning = None,
    prefill: str = "",
) -> list[dict[str, Any]]:
    if profile.mode == "chat":
        pieces = [("system", profile.system or "")]
        pieces += [
            (f"priming {i + 1}", m["content"]) for i, m in enumerate(profile.priming_messages)
        ]
    else:
        pieces = [("header", profile.header), ("priming", profile.priming_text)]
    pieces += [(f"turn {i + 1} ({role})", text) for i, (role, text) in enumerate(turns)]
    if reasoning and profile.earlier_reasoning != "dropped":  # kept, or it couldn't tell
        pieces += [(f"turn {i + 1} (reasoning)", r) for i, r in enumerate(reasoning) if r]
    pieces.append(("prefill", prefill))
    found = []
    for where, text in pieces:
        tokens = tokenizer.flagged_in(text)
        if tokens:
            found.append({"in": where, "tokens": tokens})
    return found


def prompt_text(
    profile: Profile,
    turns: list[tuple[str, str]],
    template: Tokenizer,
    reasoning: Reasoning = None,
    prefill: str = "",
    clock: TemplateClock | None = None,
) -> str:
    """The prompt's text, as build_prompt renders it, without tokenizing it: the rendered
    turns, then `prefill`, the text the reply starts from."""
    if profile.mode == "text":
        return render_text(profile, turns) + prefill
    if profile.mode == "continuation":
        return render_continuation(profile, turns) + prefill
    return render_chat(template, profile, turns, clock, reasoning) + prefill


def build_prompt(
    tokenizer: Tokenizer,
    profile: Profile,
    turns: list[tuple[str, str]],
    template: Tokenizer | None = None,
    reasoning: Reasoning = None,
    prefill: str = "",
) -> Prompt:
    """The prompt for `turns`. `tokenizer` is always the model's; in chat mode `template`
    (default: the same tokenizer) supplies only the chat template, and `reasoning` holds each
    turn's reasoning or None. `prefill` follows the generation prompt, and the whole text is
    tokenized at once, so a token can run across the seam."""
    # The same render prompt_text gives the bound's frame, so the two can't drift.
    if profile.mode != "chat":
        text = prompt_text(profile, turns, tokenizer, prefill=prefill)
        ids, bos = tokenize(tokenizer, text, profile.mode)
        found = special_in_content(tokenizer, profile, turns, prefill=prefill)
        return Prompt(text, ids, bos, None, found, prefill)
    source = template or tokenizer
    template_info = chat_template_source(source, profile)  # checks there is a template first
    clock = TemplateClock(profile)
    text = prompt_text(profile, turns, source, reasoning, prefill, clock)
    if clock.called:
        template_info["date"] = profile.date
    ids, bos = tokenize(tokenizer, text, "chat")
    found = special_in_content(tokenizer, profile, turns, reasoning, prefill)
    return Prompt(text, ids, bos, template_info, found, prefill)


# --- what a profile sends before your first message -------------------------------------------

NOT_HERE = "The chat template isn't on this computer yet, so Clarity can't show what it writes."
CANT_SHOW = "Clarity can't show this profile's first prompt: {}."
YOURS = "Your system message, as the chat template places it."


def first_prompt(
    profile: Profile, tokenizer: Tokenizer | None, template: Tokenizer | None
) -> dict[str, Any]:
    """What `profile` sends for a chat's first message, in pieces: the template's or the
    profile's own text, your system message, header and priming, then empty `message` and
    `reply` pieces where yours and the model's go. Found by rendering with a placeholder, as a
    call's spans are, so never a guess. `line` says it in plain words; `unavailable` says why
    it can't be shown. With no tokenizer (not in the cache), `bos` and `flags` are null."""
    prefill = profile.settings["prefill"].value or ""
    result: dict[str, Any] = {
        "mode": profile.mode,
        "line": None,
        "pieces": [],
        "template_text": None,
        "bos": None,
        "flags": None,
        "unavailable": None,
    }
    if tokenizer is not None:
        result["flags"] = special_in_content(tokenizer, profile, [], prefill=prefill)
    if profile.mode == "chat":
        pieces = _first_chat(profile, template, result)
    else:
        parts = (_text_parts if profile.mode == "text" else _continuation_parts)(
            profile, [("user", "")], ["first"]
        )
        pieces = [_piece(info, text) for info, text in parts]
        if profile.mode == "text":
            if profile.header:  # your text, not the profile's names and line ends
                pieces[0]["kind"] = "header"
            pieces += [{"text": prefill, "kind": "prefill"}] if prefill else []
            pieces.append({"text": "", "kind": "reply"})
    result["pieces"] = pieces
    if tokenizer is not None and result["unavailable"] is None:
        try:
            ids, bos = tokenize(tokenizer, "".join(p["text"] for p in pieces), profile.mode)
        except ConfigError as e:  # the config and the tokenizer disagree on BOS
            return {**result, "line": None, "pieces": [], "unavailable": str(e)}
        result["bos"] = bos["bos_token_id"] is not None and ids[:1] == [bos["bos_token_id"]]
    if profile.mode == "text":
        result["line"] = (
            f'A transcript. Your lines start "{profile.user_name}:" and the model\'s start '
            f'"{profile.assistant_name}:".'
        )
    elif profile.mode == "continuation":
        result["line"] = {
            None: "The document alone. Whether a start token comes first isn't known until "
            "the model is fetched.",
            True: "The document alone: what you type, after a start token (BOS).",
            False: "The document alone. Nothing is added to what you type.",
        }[result["bos"]]
    elif result["unavailable"] is None:
        result["line"] = _chat_line(profile, pieces, result["template_text"])
    return result


def _first_chat(
    profile: Profile, template: Tokenizer | None, result: dict[str, Any]
) -> list[dict[str, Any]]:
    """The chat pieces, with `template_text` and `unavailable` set in `result`."""
    if template is None:  # what the profile sets still shows
        result["unavailable"] = NOT_HERE
        labels = _labels(profile, [], [])
        texts = [profile.system] if profile.system is not None else []
        texts += [m["content"] for m in profile.priming_messages]
        return [
            _piece({"kind": "message", **label}, text)
            for label, text in zip(labels, texts, strict=True)
        ]
    mark = f"Clarity{secrets.token_hex(6)}Fz"
    turns = [("user", mark)]
    try:
        chat_template_source(template, profile)
        rendered = render_template(template, profile, chat_messages(profile, turns), True)
        parts = _chat_parts(template, profile, turns, ["first"], rendered)
    except ConfigError as e:  # no template, or one that writes the date with none set
        result["unavailable"] = str(e)
        return []
    except Exception as e:  # noqa: BLE001 - a template failing on placeholders
        result["unavailable"] = CANT_SHOW.format(f"{type(e).__name__}: {e}")
        return []
    if isinstance(parts, str):
        result["unavailable"] = CANT_SHOW.format(parts)
        return []
    pieces = [_piece(info, "" if text == mark else text) for info, text in parts]
    prefill = profile.settings["prefill"].value or ""
    pieces += [{"text": prefill, "kind": "prefill"}] if prefill else []
    pieces.append({"text": "", "kind": "reply"})
    role = chat_messages(profile, turns)[0]["role"]
    before = parts[0][1] if parts[0][0]["kind"] == "template" else ""
    try:
        result["template_text"] = before[template_own_text(template, profile, before, role)]
    except Exception:  # noqa: BLE001 - a template the probe's three messages don't fit
        result["template_text"] = None
    return pieces


def _piece(info: dict[str, Any], text: str) -> dict[str, Any]:
    """A first-prompt piece from a span's part: its text and kind."""
    if info["kind"] != "message":
        kind = info["kind"]
    elif info.get("source") == "system":
        kind = "system"
    elif "source" in info:
        kind = "priming"
    else:
        kind = "message"
    return {"text": text, "kind": kind, **({"trimmed": True} if info.get("trimmed") else {})}


def _chat_line(profile: Profile, pieces: list[dict[str, Any]], own: str | None) -> str:
    """The plain line for a chat: whose system message the template writes, if any."""
    system = next((p for p in pieces if p["kind"] == "system"), None)
    if system is None:
        line = (
            "No system message of yours. The chat template writes its own."
            if own
            else "No system message."
        )
    elif system.get("trimmed") and not system["text"]:
        line = "Your system message is only spaces, and the chat template drops them."
    elif system.get("trimmed"):
        line = f"{YOURS} The template drops its outer spaces."
    else:
        line = YOURS
    return line + " The roles are the chat template's."


# --- where each message sits in a call's prompt ----------------------------------------------

Part = tuple[dict[str, Any], str]  # what a stretch of prompt text is, and the text


def message_spans(
    tokenizer: Tokenizer,
    profile: Profile,
    turns: list[tuple[str, str]],
    turn_ids: Sequence[str | None],
    prompt: Prompt,
    template: Tokenizer | None = None,
    added: Sequence[list[dict[str, Any]]] | None = None,
    reasoning: Reasoning = None,
    failures: list[str] | None = None,
    written: Sequence[dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]] | dict[str, str]:
    """Where each message, and the text around it, sits in `prompt`: a list of entries that
    covers every prompt token in order, each with half-open `chars` (in `prompt.text`) and
    `tokens` (in `prompt.ids`) ranges. Or `{"unavailable": reason}`: never a guess, and never
    an error, since a call must not fail over its spans. `added`, for each turn: where its
    block's pieces sit in its content (documents.added_ranges); a message's entry lists them
    with their own ranges. `failures` gets the reason when it's an error, not a known limit,
    so the call can be flagged. `written`, in continuation mode: for each model turn, the
    output IDs, stop type and incompleteness of the call that wrote it, so its entry says
    whether its tokens here are the model's own (`as_written`)."""
    try:
        prefill = prompt.prefill
        if not prompt.text.endswith(prefill):
            return {"unavailable": "the prompt text doesn't end with its prefill"}
        rendered = prompt.text[: len(prompt.text) - len(prefill)]
        if profile.mode == "text":
            parts: list[Part] | str = _text_parts(profile, turns, turn_ids)
        elif profile.mode == "continuation":
            parts = _continuation_parts(profile, turns, turn_ids)
        else:
            source = template or tokenizer
            parts = _chat_parts(source, profile, turns, turn_ids, rendered, added, reasoning)
        if isinstance(parts, str):
            return {"unavailable": parts}
        if prefill:  # the reply's start: a token across the seam is the part before's
            parts = [*parts, ({"kind": "prefill"}, prefill)]
        if "".join(text for _, text in parts) != prompt.text:
            return {"unavailable": "the parts don't rebuild the prompt text"}
        merged: list[Part] = []
        for info, text in parts:  # neighbouring template or profile text is one entry
            if merged and info["kind"] != "message" and merged[-1][0] == info:
                merged[-1] = (info, merged[-1][1] + text)
            else:
                merged.append((info, text))
        entries = _token_ranges(tokenizer, merged, prompt)
        if written is not None and isinstance(entries, list):
            _as_written(entries, written, prompt.ids)
        return entries
    except Exception as e:  # noqa: BLE001 - a template failing on placeholders, an odd tokenizer
        if str(e) == undated(profile.name):  # its advice can't help a call already logged
            return {"unavailable": UNDATED_CALL}
        reason = f"{type(e).__name__}: {e}"
        if failures is not None:
            failures.append(reason)
        return {"unavailable": reason}


def _labels(
    profile: Profile,
    turns: list[tuple[str, str]],
    turn_ids: Sequence[str | None],
    added: Sequence[list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Each chat message's entry fields, in chat_messages' order."""
    labels: list[dict[str, Any]] = []
    if profile.system is not None:
        labels.append({"role": "system", "source": "system"})
    for i, m in enumerate(profile.priming_messages):
        labels.append({"role": m["role"], "source": f"priming {i + 1}"})
    for i, ((role, _), turn_id) in enumerate(zip(turns, turn_ids, strict=True)):
        before = added[i] if added else []
        labels.append({"role": role, "turn_id": turn_id, **({"added": before} if before else {})})
    return labels


def _text_parts(
    profile: Profile, turns: list[tuple[str, str]], turn_ids: Sequence[str | None]
) -> list[Part]:
    """render_text's pieces: the profile's header, names and line ends, and each message."""
    profile_text = {"kind": "profile"}
    parts: list[Part] = [(profile_text, profile.header)]
    # Priming is free text, usually lines from both speakers: no role.
    parts.append(({"kind": "message", "source": "priming"}, profile.priming_text))
    for (role, text), turn_id in zip(turns, turn_ids, strict=True):
        name = f"{profile.user_name}: " if role == "user" else f"{profile.assistant_name}:"
        parts.append((profile_text, name))
        parts.append(({"kind": "message", "role": role, "turn_id": turn_id}, text))
        parts.append((profile_text, "\n"))
    parts.append((profile_text, f"{profile.assistant_name}:"))
    return [(info, text) for info, text in parts if text or info.get("turn_id") is not None]


def _continuation_parts(
    profile: Profile, turns: list[tuple[str, str]], turn_ids: Sequence[str | None]
) -> list[Part]:
    """render_continuation's pieces: priming, then each message. The profile writes nothing."""
    parts: list[Part] = [({"kind": "message", "source": "priming"}, profile.priming_text)]
    for (role, text), turn_id in zip(turns, turn_ids, strict=True):
        parts.append(({"kind": "message", "role": role, "turn_id": turn_id}, text))
    return [(info, text) for info, text in parts if text or info.get("turn_id") is not None]


def _as_written(
    entries: list[dict[str, Any]], written: Sequence[dict[str, Any] | None], ids: list[int]
) -> None:
    """Mark each model part with whether its tokens in this prompt are the ones the model
    wrote. A token shared with a neighbour, at either end, makes them another split."""
    turns = [k for k, e in enumerate(entries) if "turn_id" in e]
    for k, facts in zip(turns, written, strict=True):
        if facts is None:
            continue
        entry = entries[k]
        start, end = entry["tokens"]
        before = next((e for e in reversed(entries[:k]) if e["chars"][1] > e["chars"][0]), None)
        shared = "edge_token" in entry or (
            before is not None and "edge_token" in before and end > start
        )
        entry["as_written"] = written_as(ids[start:end], facts, shared)


def written_as(tokens: list[int], facts: dict[str, Any], shared: bool) -> str:
    """One model part's `as_written`: `yes`, `end token`, `stop string`, `incomplete` or
    `retokenized`."""
    out, stop_type = facts["output_ids"], facts["stop_type"]
    if facts["incomplete"]:
        return "incomplete"
    if shared:
        return "retokenized"
    if stop_type == "word" and tokens == out[: len(tokens)]:
        return "stop string"
    if stop_type == "eos" and out and tokens == out[:-1]:
        return "end token"
    return "yes" if tokens == out else "retokenized"


def _chat_parts(
    template: Tokenizer,
    profile: Profile,
    turns: list[tuple[str, str]],
    turn_ids: Sequence[str | None],
    rendered: str,
    added: Sequence[list[dict[str, Any]]] | None = None,
    reasoning: Reasoning = None,
) -> list[Part] | str:
    """The chat template's own text and each message, found by rendering again with each
    message replaced by a unique placeholder. Proved by rebuilding `rendered` exactly: each
    message as written, else stripped of edge whitespace (marked `trimmed`)."""
    messages = chat_messages(profile, turns, reasoning)
    nonce = secrets.token_hex(6)
    # Mixed case, so a template that upper- or lowercases content changes every placeholder,
    # even when the random part is all digits.
    marks = [f"Clarity{nonce}M{i}z" for i in range(len(messages))]
    held = [{**m, "content": mark} for m, mark in zip(messages, marks, strict=True)]
    for i, m in enumerate(held):  # reasoning gets a placeholder too, to see if it's written
        if "reasoning_content" in m:
            m["reasoning_content"] = f"Clarity{nonce}R{i}z"
    placeheld = render_template(template, profile, held, True)
    for i, m in enumerate(held):
        if "reasoning_content" in m and m["reasoning_content"] in placeheld:
            return f"the chat template writes message {i + 1}'s reasoning into the prompt"
    pieces, end = [], 0
    for i, mark in enumerate(marks):
        at = placeheld.find(mark)
        if at < end or placeheld.count(mark) != 1:
            return f"the chat template changes, leaves out, repeats or reorders message {i + 1}"
        pieces.append(placeheld[end:at])
        end = at + len(mark)
    pieces.append(placeheld[end:])
    parts: list[Part] = []
    pos = 0
    labels = _labels(profile, turns, turn_ids, added)
    for i, (message, label) in enumerate(zip(messages, labels, strict=True)):
        parts.append(({"kind": "template"}, pieces[i]))
        if not rendered.startswith(pieces[i], pos):
            return f"the chat template writes other text around message {i + 1}"
        pos += len(pieces[i])
        content = message["content"]
        for text in dict.fromkeys([content, content.strip()]):
            if rendered.startswith(text + pieces[i + 1], pos):
                break
        else:
            return f"the chat template changes message {i + 1} ({label['role']}) itself"
        entry = {"kind": "message", **label, **({"trimmed": True} if text != content else {})}
        if text != content and "added" in label:  # stripped: the ranges move with the text
            lead = len(content) - len(content.lstrip())
            entry["added"] = [
                {**r, "chars": [max(c - lead, 0) for c in r["chars"]]} for r in label["added"]
            ]
        parts.append((entry, text))
        pos += len(text)
    if rendered[pos:] != pieces[-1]:
        return "the chat template writes other text after the last message"
    parts.append(({"kind": "template"}, pieces[-1]))
    return [(info, text) for info, text in parts if text or info["kind"] == "message"]


def _token_ranges(
    tokenizer: Tokenizer, parts: list[Part], prompt: Prompt
) -> list[dict[str, Any]] | dict[str, str]:
    """Characters to tokens, with the fast tokenizer's offsets. A token belongs to the part
    its first character is in; a part whose last token runs past its end says so."""
    encoded = tokenizer.tok(prompt.text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    bos = 1 if prompt.bos.get("prepended") else 0
    if ids != prompt.ids[bos:]:
        return {"unavailable": "tokenizing with offsets gave other IDs than the prompt's"}
    reached = 0
    for start, end in offsets:
        if start > reached or end < start:
            return {"unavailable": "the tokenizer's character offsets leave gaps"}
        reached = max(reached, end)
    if reached != len(prompt.text):
        return {"unavailable": "the tokenizer's character offsets don't reach the end"}
    bounds, pos = [], 0
    for _, text in parts:
        bounds.append((pos, pos + len(text)))
        pos += len(text)
    owner, k = [], 0
    for start, _ in offsets:
        while k < len(bounds) - 1 and not bounds[k][0] <= start < bounds[k][1]:
            k += 1
        owner.append(k)
    entries: list[dict[str, Any]] = (
        [{"kind": "bos", "chars": [0, 0], "tokens": [0, 1]}] if bos else []
    )
    for k, ((info, _), (first, last)) in enumerate(zip(parts, bounds, strict=True)):
        start, end = bisect.bisect_left(owner, k), bisect.bisect_right(owner, k)
        entry: dict[str, Any] = {**info, "chars": [first, last], "tokens": [start + bos, end + bos]}
        if end > start and offsets[end - 1][1] > last:
            entry["edge_token"] = "end"
        if "added" in info:  # by the same rule: a token is in the range its first character is
            starts = [start for start, _ in offsets]
            entry["added"] = [_within(r, first, starts, offsets, bos) for r in info["added"]]
        entries.append(entry)
    return entries


def _within(
    added: dict[str, Any], at: int, starts: list[int], offsets: list[tuple[int, int]], bos: int
) -> dict[str, Any]:
    """A range inside a message (chars from the message's start) in the prompt's chars and
    tokens."""
    first, last = (at + c for c in added["chars"])
    start, end = bisect.bisect_left(starts, first), bisect.bisect_left(starts, last)
    found = {**added, "chars": [first, last], "tokens": [start + bos, end + bos]}
    if end > start and offsets[end - 1][1] > last:
        found["edge_token"] = "end"
    return found
