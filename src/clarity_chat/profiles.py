"""Hand-written config: defaults, profiles, server.toml and models.toml.

Everything is validated when it loads, so a typo stops the client before any call
instead of silently changing what the model gets. Clarity never writes the shipped files;
it writes in `local/profiles/` only when asked: `/steer`, `/track` and `/keep` write there.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import stat
import string
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from clarity_chat.files import read_text

if TYPE_CHECKING:
    from clarity_chat.steering import Vector


class ConfigError(Exception):
    """A config file is missing, malformed or asks for something the client can't do exactly."""


# The project folder run_hint names. Set per run: run_command sets
# it once it knows the root and sets it back to None when the command ends (its finally), so
# a later command, a second run_command in one process, or a test never reads a stale one.
# None: the hint says "in Clarity's folder".
HINT_FOLDER: Path | None = None


def set_hint_folder(folder: Path | None) -> None:
    global HINT_FOLDER
    HINT_FOLDER = folder


def shell_folder(folder: Path, home: Path | None = None) -> str:
    """A folder as a shell command takes it: ~/-relative under the home folder (the shell
    expands the ~/ before the quoted rest), else whole; quoted only when it needs to be.
    `home`: the home folder (setup passes its own; None is this user's)."""
    home = home or Path.home()
    if folder.is_relative_to(home):
        return "~/" + shlex.quote(folder.relative_to(home).as_posix())
    return shlex.quote(folder.as_posix())


def run_hint(command: str) -> str:
    """How to run a `clarity` command as written, for someone whose terminal is busy
    running Clarity (the web interface): a new window, `uv run`, and what to do after;
    with the folder, when the run knows it."""
    where = run_where()
    return f"{where[0].upper()}{where[1:]}, run: {run_line(command)}. Then try again."


def run_where() -> str:
    """Where to run a line run_line gives: a new terminal window, in Clarity's folder unless
    the line goes there itself."""
    if HINT_FOLDER is not None and sys.platform != "win32":  # run_line's line has the cd
        return "in a new Terminal window"
    return "in a new terminal window, in Clarity's folder"


def run_line(command: str, group: str | None = None) -> str:
    """The line run_hint gives for a `clarity` command: `uv run clarity COMMAND`, with
    `--group GROUP` for a command that needs one, after `cd FOLDER && ` when the run knows
    the folder."""
    line = f"uv run {f'--group {group} ' if group else ''}clarity {command}"
    if HINT_FOLDER is None or sys.platform == "win32":  # "cd … && …" is a POSIX shell's
        return line
    return f"cd {shell_folder(HINT_FOLDER)} && {line}"


def fetch_hint(name: str) -> str:
    """The fetch hint every "fetch it" sentence ends with."""
    return run_hint(f"fetch {name}")


class NotFetched(ConfigError):
    """A model whose files aren't on this computer: never fetched (`missing` None), or a
    file it needs is gone. A fetch brings them, so the page says it as a notice, not as a
    start that failed. Every path that starts a model says the same sentence."""

    def __init__(self, model: str, missing: Path | None = None) -> None:
        self.model, self.missing = model, missing
        gone = "" if missing is None else f" {missing} is missing."
        super().__init__(f"{model} isn't on this computer yet.{gone} {fetch_hint(model)}")


# One set of setting names for every backend; each backend maps them.
SETTING_NAMES = (
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "max_tokens",
    "samplers",
    "logprobs",
    "steering_scale",
    "prefill",
)
SAMPLER_NAMES = ("penalties", "top_k", "top_p", "min_p", "temperature")

# A setting only acts if its sampler is in `samplers`.
SAMPLER_OF = {
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "repeat_penalty": "penalties",
    "presence_penalty": "penalties",
    "frequency_penalty": "penalties",
}
# The value at which each sampler-bound setting changes nothing.
NEUTRAL = {
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}

SEED_MAX = 2**32 - 2  # llama.cpp reads 0xFFFFFFFF (2**32 - 1) as "pick a random seed"
# "model": its recommended value; "run": a batch run's seed; "server.toml": ctx_size only;
# "chat": set with /set for one conversation; "log": a resumed conversation's logged value;
# "continue": one call's prefill, from /continue
ORIGINS = (
    "profile", "model", "default", "backend", "regen", "run", "server.toml", "chat", "log",
    "continue",
)  # fmt: skip

PROFILE_KEYS_COMMON = {
    "description",
    "backend",
    "model",
    "mode",
    "settings",
    "use_recommended",
    "device",
    "ctx_size",
    "steering",
    "track",
    "documents",
    "label_set",
}
DOCUMENTS_KEYS = {
    "framing",
    "excerpt_marker",
    "search",
    "budget",
    "placement",
    "search_method",
    "min_similarity",
}
MARKER_FIELDS = {"units", "first", "last", "total"}
BUDGET = 1500  # tokens search may add to a message, by default
SEARCH_METHOD = "meaning"  # a chat's search method by default
MIN_SIMILARITY = 0.5  # the lowest that drops small talk ("hi", "ok, thanks") on made-up text
# The [documents] keys a chat can /set. They change what a message's search adds,
# not the call, so they stay out of a call's settings; `found` logs them.
CHAT_KEYS = ("search_method", "min_similarity", "budget")
# The way out by words, in a chat or a run: it names the setting, not
# where to set it, so it holds for /set, a profile and a run's profiles alike.
WAY_BY_WORDS = 'search by words: set search_method to "words".'
WORDS_WAY_OUT = f"Or {WAY_BY_WORDS}"
PLACEMENTS = ("start", "end")
# A library document's name, here so a profile's `search` list and the
# library check names by one rule: the documents package imports it.
LIBRARY_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
RESERVED_NAMES = frozenset(
    ["none", "con", "prn", "aux", "nul"]
    + [f"com{i}" for i in range(1, 10)]
    + [f"lpt{i}" for i in range(1, 10)]
)
NAME_RULE = (
    "A document's name is 1 to 64 characters: a to z, 0 to 9, - and _, starting with a letter "
    "or a digit."
)


def named_twice(names: list[str] | tuple[str, ...]) -> str | None:
    """The first name a list of documents holds twice, or None: one rule for /search, a
    profile's search list, a log's `search` record and `document try`."""
    seen: set[str] = set()
    for name in names:
        if name in seen:
            return name
        seen.add(name)
    return None


def shown(text: str) -> str:
    """A name as Clarity prints it: control and invisible characters written as Python
    writes them (\\x1b, \\u202e), so whatever reached it can't send the terminal escape
    sequences or show reversed."""
    return text if text.isprintable() else repr(text)[1:-1]


def joined(items: Iterable[object], last: str = "and") -> str:
    """Items in a sentence: "a", "a and b", "a, b and c" (the page's too). Each item is
    turned into text through shown(), so a name read from a file prints nothing raw. An
    empty iterable gives "", and the caller says what none means there."""
    names = [shown(str(item)) for item in items]
    return f"{', '.join(names[:-1])} {last} {names[-1]}" if len(names) > 1 else "".join(names)


BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")
ESCAPES = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t"}


def written(value: object) -> str:
    """A value as a person writes it in a profile, which is TOML: true and false, numbers as
    Python writes them (2.0, 1e-05), a string in double quotes, [a, b] and { k = v }, and
    none where nothing is set. A string keeps its printable text; a newline, a tab, a quote
    and a backslash take TOML's escapes, and any other control or invisible character is
    written as \\uXXXX, so nothing reaches the terminal raw."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return '"' + "".join(map(escaped, value)) + '"'
    if isinstance(value, list | tuple):
        return "[" + ", ".join(map(written, value)) + "]"
    if isinstance(value, dict):
        pairs = [
            f"{k if BARE_KEY.fullmatch(str(k)) else written(str(k))} = {written(v)}"
            for k, v in value.items()
        ]
        return "{ " + ", ".join(pairs) + " }" if pairs else "{}"
    return shown(str(value))


def unknown_keys(keys: Iterable[str]) -> str:
    """The keys a file shouldn't have, in sorted order: "unknown key colour" or "unknown
    keys colour and shade". A key that isn't bare is quoted, as TOML writes it: "" or
    "my key"."""
    names = sorted(keys)
    listed = joined(key if BARE_KEY.fullmatch(key) else written(key) for key in names)
    return f"unknown {'key' if len(names) == 1 else 'keys'} {listed}"


def escaped(c: str) -> str:
    if c in ESCAPES:
        return ESCAPES[c]
    if c.isprintable():
        return c
    return f"\\u{ord(c):04x}" if ord(c) <= 0xFFFF else f"\\U{ord(c):08x}"


def library_name_problem(name: object) -> str | None:
    """Why `name` can't name a library document, or None, checked
    before a name ever becomes a path."""
    if not isinstance(name, str) or not LIBRARY_NAME.fullmatch(name):
        return NAME_RULE
    if name in RESERVED_NAMES:
        if name == "none":
            return "none can't name a document: Clarity keeps it for turning search off."
        return (
            f"{name} can't name a document: Windows reserves it, and Clarity keeps names that "
            "work everywhere."
        )
    return None


# apply_chat_template arguments that Clarity sets, or that would change what it renders or
# returns behind the logged template (chat_template replaces the template's text).
RESERVED_TEMPLATE_KWARGS = {
    "conversation",
    "tokenize",
    "add_generation_prompt",
    "continue_final_message",
    "return_dict",
    "return_tensors",
    "chat_template",
}
PROFILE_KEYS_CHAT = {
    "template_repo",
    "template_revision",
    "template_kwargs",
    "template_date",
    "system",
    "priming",
}
PROFILE_KEYS_TEXT = {"header", "user_name", "assistant_name", "priming", "stop"}
PROFILE_KEYS_CONTINUATION = {"priming", "stop"}
PROFILE_KEYS = {
    "chat": PROFILE_KEYS_CHAT,
    "text": PROFILE_KEYS_TEXT,
    "continuation": PROFILE_KEYS_CONTINUATION,
}
MODES = ("chat", "text", "continuation")
BACKENDS = ("llama.cpp", "transformers")
DEVICES = ("mps", "cpu", "cuda")  # the Transformers backend's `device`; default "mps"

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Setting:
    value: Any
    origin: str  # one of ORIGINS

    def to_json(self) -> dict:
        return {"value": self.value, "origin": self.origin}


# tomllib raises TOMLDecodeError, a ValueError, for bad TOML, and a plain ValueError for an
# integer of over 4,300 digits: both are refusals.


def read_toml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"{shown(str(path))}: file not found.")
    try:
        return tomllib.loads(read_text(path))
    except (ValueError, RecursionError) as e:  # RecursionError: nested too deeply
        raise ConfigError(f"{shown(str(path))}: {e}") from e


LABELS_FILE = Path("local") / "labels.toml"  # the user's label sets; Clarity only reads it
LABELS_MAX = 64 * 1024  # bytes, checked before the file is parsed
# The random part, in bytes, of every ID logs.new_id makes but a conversation's or a run's.
ID_BYTES = 6
CALL_ID = re.compile(rf"call-[0-9a-f]{{{2 * ID_BYTES}}}")
# One rule for a set's name and a label: the documents'.
LABEL_RULE = (
    "A set's name and a label are 1 to 64 characters: a to z, 0 to 9, - and _, starting "
    "with a letter or a digit."
)


def is_regular_file(path: Path) -> bool:
    """Whether path is a file, by stat: no such path is False, and any other OSError (a
    folder Clarity can't search) is raised. Path.is_file can't tell those apart the same
    way on every Python: 3.13 raises, 3.14 says False."""
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def labels_file_present(root: Path) -> bool:
    """Whether root has local/labels.toml. A folder Clarity can't search counts as one, so
    label_sets says why."""
    try:
        return is_regular_file(root / LABELS_FILE)
    except OSError:
        return True


def as_listed(label: str) -> str:
    """A label in a list of them: quoted when a space, a comma or a quote in it would read
    as two labels or none, in double quotes when it holds an apostrophe.
    Quoted, not escaped: a control character is left for visible_controls."""
    if not any(c.isspace() or c in ",'\"" for c in label):
        return label
    return f'"{label}"' if "'" in label else f"'{label}'"


def label_sets(root: Path, where: str) -> dict[str, list[dict[str, str]]]:
    """The label sets in `root`'s local/labels.toml, in the file's order: each a list
    of {"label", "definition"}. Read whole each time, never written."""
    path = root / LABELS_FILE

    def refused(reason: str) -> ConfigError:
        file = LABELS_FILE.as_posix()
        return ConfigError(f"{file} isn't a label file Clarity can read: {reason.rstrip('.')}.")

    try:
        present = is_regular_file(path)
    except OSError as e:  # local/ can't be searched
        raise refused(e.strerror or str(e)) from e
    if not present:
        raise ConfigError(
            f"{where}: label_set needs {LABELS_FILE.as_posix()}, and there isn't one. It holds "
            "one table per set, with a line for each label and its definition."
        )
    try:
        with path.open("rb") as f:
            data = f.read(LABELS_MAX + 1)  # never more, whatever the file grows to
    except OSError as e:
        raise refused(e.strerror or str(e)) from e
    if len(data) > LABELS_MAX:
        raise refused("it is larger than 64 KB")
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as e:  # bad TOML or UTF-8, nested too deeply
        raise refused(str(e)) from e
    if not parsed:
        raise refused("it has no sets")
    out: dict[str, list[dict[str, str]]] = {}
    for name, labels in parsed.items():
        if not isinstance(labels, dict):
            raise refused(f"{shown(name)} isn't a table")
        if not LIBRARY_NAME.fullmatch(name):
            raise refused(f"{shown(name)}: {LABEL_RULE}")
        if not labels:
            raise refused(f"{name} has no labels")
        for label, definition in labels.items():
            if not LIBRARY_NAME.fullmatch(label):
                raise refused(f"{name}.{shown(label)}: {LABEL_RULE}")
            if CALL_ID.fullmatch(label):  # `/mark call-…` names a call
                raise refused(f"{name}: {label} looks like a call ID")
            if not one_line_or_empty(definition):
                raise refused(f"{name}.{label}'s definition must be one line of text")
        out[name] = [{"label": k, "definition": v} for k, v in labels.items()]
    return out


def one_line_or_empty(text: object) -> bool:
    """A definition: text with no line break of any kind (str.splitlines' set), or empty."""
    return isinstance(text, str) and text.splitlines() in ([], [text])


def label_in_set(labels: list[dict[str, str]], label: str) -> bool:
    return any(entry["label"] == label for entry in labels)


def check_label_set_name(value: object, where: str) -> str:
    """A profile's or a log's `label_set`: a set's name by the rule."""
    if not isinstance(value, str) or not LIBRARY_NAME.fullmatch(value):
        raise ConfigError(f"{where}: label_set must be a set's name. {LABEL_RULE}")
    return value


def label_set_snapshot(root: Path, name: str, where: str) -> dict[str, Any]:
    """The set `name` from root's local/labels.toml, as a log holds it, or
    the refusal that names the sets the file has."""
    sets = label_sets(root, where)
    if name not in sets:
        raise ConfigError(
            f"{where}: label_set {shown(name)} isn't a set in {LABELS_FILE.as_posix()}. "
            f"Its sets: {', '.join(sets)}."
        )
    return {"name": name, "labels": sets[name]}


def check_label_snapshot(value: object, where: str) -> dict[str, Any] | None:
    """A logged set, checked as untrusted input: null, or a name and its labels, with every name
    and label by the rule. A TypeError says it isn't one Clarity writes."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"name", "labels"}:
        raise TypeError(f"{where}: a label_set that isn't a name and its labels")
    labels = value["labels"]
    if not (isinstance(value["name"], str) and LIBRARY_NAME.fullmatch(value["name"])):
        raise TypeError(f"{where}: a label_set whose name is off the rule")
    if not isinstance(labels, list) or not labels:
        raise TypeError(f"{where}: a label_set without a list of labels")
    for entry in labels:
        if not isinstance(entry, dict) or set(entry) != {"label", "definition"}:
            raise TypeError(f"{where}: a label_set entry that isn't a label and a definition")
        label, definition = entry["label"], entry["definition"]
        if (
            not isinstance(label, str)
            or not LIBRARY_NAME.fullmatch(label)
            or CALL_ID.fullmatch(label)
        ):
            raise TypeError(f"{where}: a label_set label off the rule")
        if not one_line_or_empty(definition):
            raise TypeError(f"{where}: a label_set definition that isn't one line of text")
    return value


def find_root(start: Path | None = None) -> Path:
    """The project folder: the nearest one (from `start` upwards) holding defaults.toml."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "defaults.toml").is_file() and (folder / "server.toml").is_file():
            return folder
    raise ConfigError(f"No defaults.toml and server.toml in {here} or any folder above it.")


# --- settings ---------------------------------------------------------------------------


def _number(value: object) -> float | None:
    """The value as a float if it's an int or float (TOML has no other numbers), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)  # an int too large for a float, as a JSON log can hold, fails
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None  # nan passes every range check, and inf has no JSON form
    return number


def _integer(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


# name -> (kind, lowest, highest, description); None means no bound.
SETTING_RANGES: dict[str, tuple[str, float | None, float | None, str]] = {
    "temperature": ("number", 0, None, "a number >= 0"),
    "top_p": ("number", 0, 1, "a number from 0 to 1"),
    "min_p": ("number", 0, 1, "a number from 0 to 1"),
    "repeat_penalty": ("number", 1e-9, None, "a number > 0"),
    "presence_penalty": ("number", None, None, "a number"),
    "frequency_penalty": ("number", None, None, "a number"),
    "top_k": ("integer", 0, None, "an integer >= 0"),
    "repeat_last_n": ("integer", 0, None, "an integer >= 0"),
    "max_tokens": ("integer", 1, None, "an integer >= 1"),
    "seed": ("integer", 0, SEED_MAX, f'"random" or an integer from 0 to {SEED_MAX}'),
    "logprobs": ("integer", 0, 20, "an integer from 0 (off) to 20"),
    "steering_scale": ("number", None, None, "a finite number, 0 or 1.2e-38 to 3.4e38 in size"),
    "prefill": ("text", None, None, "text"),
}
# steering_scale's sizes, float32's normal range: llama-server reads the scale as a float32,
# and below it reads 0 or a subnormal (which std::stof refuses), above it inf.
FLOAT32_TINY, FLOAT32_MAX = 1.1754943508222875e-38, 3.4028234663852886e38

# What a token is: max_tokens' help and Details' note under a shaded reply both say it, so
# max_tokens' row in tests/teaching_checked.toml checks both.
TOKEN_GLOSS = "a short piece of text, often a word or part of one"

# What each setting does, in one line: the one place for this text (AGENTS.md). The web
# interface shows it under each row, and docs/reference.md's Settings table repeats it
# (tests/test_docs.py checks they match). Checked against sources before it ships:
# tests/teaching_checked.toml records each text's sources and the date of its check.
# The logprobs, steering_scale and samplers rows use the reference's earlier wording.
SETTING_HELP = {
    "temperature": "Lower is steadier, higher more varied. 0 always picks the likeliest token.",
    "top_p": (
        "Picks only from the fewest likeliest tokens whose chances add up to this share. 1 is off."
    ),
    "min_p": "Drops tokens less than this fraction as likely as the top one. 0 is off.",
    "top_k": "Picks only from the k likeliest tokens. 0 is off.",
    "max_tokens": (
        f"The most tokens a reply can have (a token is {TOKEN_GLOSS}). It can stop sooner."
    ),
    "seed": (
        "The same seed, settings and conversation give the same reply on the same computer and "
        "software. Used for the next message you send or edit. Regenerate, More replies and "
        "Continue take the next seed up instead. To run a reply again with its own seed, use "
        "Replay in Details. At temperature 0 nothing is random, so the seed changes nothing."
    ),
    "repeat_penalty": (
        "Makes tokens already used less likely, counting the prompt as well as the reply so "
        "far. On Transformers it looks at everything; on llama.cpp only the last tokens set by "
        "repeat_last_n. 1 is off; below 1, it makes them likelier instead."
    ),
    "repeat_last_n": (
        "How many of the latest tokens, prompt included, the penalties look at (64 by "
        "default). 0 turns all three penalties off."
    ),
    "presence_penalty": (
        "Lowers the chance of every token that appeared in the last repeat_last_n tokens, by "
        "the same amount however often it appeared. 0 is off; below 0, it raises their chance "
        "instead."
    ),
    "frequency_penalty": (
        "Lowers a token’s chance more for each time it appeared in the last repeat_last_n "
        "tokens. 0 is off; below 0, it raises the chance instead."
    ),
    "samplers": "The samplers that run, in order. A sampler not listed doesn’t run.",
    "logprobs": (
        "0 is off. N records, for each token of the reply, its log-probability and the N "
        "likeliest tokens with theirs."
    ),
    "steering_scale": "Strength: the profile’s vector is multiplied by it before it’s added.",
    "prefill": (
        "Text each reply starts with: it ends the prompt, and the model writes on from it. "
        "Empty is off."
    ),
    # The search keys a chat can /set.
    "search_method": (
        "How search picks the parts of your documents to add to a message. By meaning, search "
        "picks the parts closest in meaning to your message. By words, it picks the parts that "
        "share a word with your message."
    ),
    "min_similarity": (
        "For meaning search: the lowest similarity, from -1 to 1, a part can have and still be "
        "added. Lower adds more parts, some less related."
    ),
    "budget": (
        "The most tokens search may add to a message, shared by every document this chat searches."
    ),
    "ctx_size": (
        "The context size in tokens: the prompt and the reply together must fit in it. A larger "
        "context usually takes more memory."
    ),
    "label_set": (
        "The label set this chat offers when you mark a reply: a named list of labels, each with "
        "a one-line definition, from local/labels.toml."
    ),
}


def check_setting(name: str, value: object, where: str) -> Any:
    """Check one setting's type and range. Numbers in float settings come back as floats."""
    if name == "seed" and value == "random":
        return value
    if name == "samplers":
        if not isinstance(value, list) or not all(isinstance(s, str) for s in value):
            raise ConfigError(f"{where}: samplers must be a list of names, got {written(value)}.")
        unknown = [s for s in value if s not in SAMPLER_NAMES]
        if unknown:
            raise ConfigError(
                f"{where}: unknown sampler names {joined(unknown)}. Known: {joined(SAMPLER_NAMES)}."
            )
        if len(set(value)) != len(value):
            raise ConfigError(f"{where}: samplers lists a name twice: {joined(value)}.")
        return list(value)
    if name not in SETTING_RANGES:
        raise ConfigError(f"{where}: unknown setting {name!r}. Known: {joined(SETTING_NAMES)}.")
    kind, lowest, highest, description = SETTING_RANGES[name]
    if kind == "text":
        if not isinstance(value, str):
            raise ConfigError(f"{where}: {name} must be text, got {written(value)}.")
        return value
    checked = _integer(value) if kind == "integer" else _number(value)
    if (
        checked is None
        or (lowest is not None and checked < lowest)
        or (highest is not None and checked > highest)
        or (
            name == "steering_scale" and checked and not FLOAT32_TINY <= abs(checked) <= FLOAT32_MAX
        )
    ):
        raise ConfigError(f"{where}: {name} must be {description}, got {written(value)}.")
    return checked


def check_settings_table(table: object, where: str) -> dict[str, Any]:
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: settings must be a table.")
    return {name: check_setting(name, value, where) for name, value in table.items()}


def load_defaults(root: Path) -> dict[str, Any]:
    path = root / "defaults.toml"
    values = check_settings_table(read_toml(path), shown(str(path)))
    missing = [name for name in SETTING_NAMES if name not in values]
    if missing:
        raise ConfigError(f"{shown(str(path))}: missing a neutral value for {joined(missing)}.")
    return values


def resolve_settings(
    profile_settings: dict[str, Any],
    defaults: dict[str, Any],
    where: str,
    recommended: dict[str, Any] | None = None,
) -> dict[str, Setting]:
    """Profile values, then the model's recommended values (if the profile opts in), then
    defaults. Rejects a non-neutral setting whose sampler is off."""
    layers = [("profile", profile_settings), ("model", recommended or {}), ("default", defaults)]
    resolved = {}
    for name in SETTING_NAMES:
        origin, values = next((o, v) for o, v in layers if name in v)
        resolved[name] = Setting(values[name], origin)
    check_samplers(resolved, where)
    return resolved


def check_backend_settings(resolved: dict[str, Setting], where: str, steered: bool) -> None:
    """Refuse a setting the backend or profile can't honour, rather than return a reply
    without it. `steered`: the profile has a [steering] table."""
    scale = resolved["steering_scale"].value
    if scale != 0 and not steered:
        raise ConfigError(
            f"{where}: steering_scale is {scale}, but this profile has no [steering] vector. "
            "Set it to 0, or add a [steering] table."
        )


def check_samplers(resolved: dict[str, Setting], where: str) -> None:
    """Reject a non-neutral setting whose sampler isn't in `samplers`: it would do nothing."""
    samplers = resolved["samplers"].value
    for name, sampler in SAMPLER_OF.items():
        setting = resolved[name]
        if sampler not in samplers and setting.value != NEUTRAL[name]:
            because = (
                "samplers is empty"
                if not samplers
                else f"{sampler} isn't in samplers ({joined(samplers)})"
            )
            raise ConfigError(
                f"{where}: {name} = {written(setting.value)} (from {setting.origin}) has no "
                f"effect, because {because}. Add {sampler} to samplers or set {name} = "
                f"{written(NEUTRAL[name])}."
            )


def parse_setting(name: str, text: str, where: str) -> Any:
    """A setting typed as text (`/set`): a number, `random` for seed, a search method, or
    sampler names separated by spaces or commas. Checked like a profile's value. A text
    setting (prefill) that starts with a quote must be one TOML string, for edge spaces and
    escapes (`quoted_text`); any other is the text as typed: `42` is the text "42"."""
    if name == "samplers":
        value: Any = text.replace(",", " ").split()
    elif SETTING_RANGES.get(name, ("",))[0] == "text":
        value = quoted_text(text, where) if text[:1] in ("'", '"') else text
    else:
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except (ValueError, RecursionError):
            value = text
    return check_chat_setting(name, value, where)


def quoted_text(text: str, where: str) -> str:
    """Text typed in quotes, read as one TOML string. Anything else is refused, not taken
    as typed: a bad escape, more text after the string, or a comment, which TOML would
    drop without a word."""
    try:
        value = tomllib.loads(f"v = {text}")["v"]
    except (ValueError, RecursionError) as e:
        reason = re.sub(r" \(at line \d+, column \d+\)$", "", str(e))
    else:
        try:  # in a list, a comment after the string leaves the list open
            alone = tomllib.loads(f"v = [{text}]")["v"]
        except (ValueError, RecursionError):
            alone = None
        if isinstance(value, str) and alone == [value]:
            return value
        reason = "more text or a comment follows the string"
    raise ConfigError(
        f"{where}: {text} starts with a quote but isn't one TOML string: {reason}. Write the "
        'whole text as one string: in double quotes, with \\\\ for a backslash and \\" for a '
        "quote, or in single quotes, which take every character as typed."
    )


def check_chat_setting(name: str, value: object, where: str) -> Any:
    """A value a chat set with /set: a search key as [documents] checks it, ctx_size and
    label_set as a profile's, else a setting."""
    if name in CHAT_KEYS:
        return check_chat_key(name, value, f"{where}:")
    if name == "ctx_size":
        return check_ctx_size(value, where)
    if name == "label_set":
        return check_label_set_name(value, where)
    return check_setting(name, value, where)


def check_ctx_size(value: object, where: str) -> int:
    size = _integer(value)
    if size is None or size <= 0:
        raise ConfigError(f"{where}: ctx_size must be a positive integer, got {written(value)}.")
    return size


def check_chat_key(name: str, value: object, where: str) -> Any:
    """One of CHAT_KEYS, checked; `where` heads the sentence ("path: [documents]", "/set:")."""
    if name == "budget":
        tokens = _integer(value)
        if tokens is None or tokens <= 0:
            raise ConfigError(
                f"{where} budget must be a positive whole number of tokens, got {written(value)}."
            )
        return tokens
    if name == "search_method":
        if value not in ("meaning", "words"):
            raise ConfigError(f'{where} search_method must be "meaning" or "words".')
        return value
    if isinstance(value, bool) or not isinstance(value, int | float) or not -1 <= value <= 1:
        raise ConfigError(
            f"{where} min_similarity must be a number from -1 to 1, got {written(value)}."
        )
    return float(value)


# --- profiles ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SteeringTable:
    file: str  # relative to the project folder, as written
    sha256: str | None  # None: refused with the file's hash when the vector loads
    layers: object  # as written; checked against the model when the vector loads


@dataclass
class Profile:
    name: str
    path: Path
    toml_text: str  # the profile file exactly as written
    files: dict[str, str]  # every file the profile pulled in: path (as written) -> contents
    backend: str
    model: str
    mode: str
    settings: dict[str, Setting]
    description: str | None = None  # one line, shown in lists of profiles and chats
    raw_settings: dict[str, Any] = field(default_factory=dict)  # the [settings] table, checked
    use_recommended: bool = False  # fill unset settings from the model's generation_config.json
    device: str | None = None  # Transformers backend only: mps (default), cpu or cuda
    ctx_size: int | None = None  # None: server.toml's ctx-size
    label_set: str | None = None  # a set's name in local/labels.toml, read when a chat starts
    steering: SteeringTable | None = None  # the [steering] table, on either backend
    track: tuple[SteeringTable, ...] = ()  # the [[track]] tables, in order: Transformers only
    # [documents]: None means Clarity's default (no framing line; the standard marker);
    # "" means none
    framing: str | None = None
    excerpt_marker: str | None = None
    search: tuple[str, ...] = ()  # the documents a chat on this profile searches at first
    budget: int | None = None  # tokens search may add to a message; None: BUDGET
    placement: str = "start"  # where a message's block goes: "start" or "end"
    search_method: str | None = None
    min_similarity: float | None = None
    vector: Vector | None = None  # its vector, loaded and checked by Session.prepare
    layers: list[int] | None = None  # the blocks it steers, from Session.prepare
    # each [[track]] table's vector and the blocks it reads, in order, from Session.prepare
    tracked: list[tuple[Vector, list[int]]] = field(default_factory=list)
    # each [[track]] table's label: how its vector did when tried on new messages
    held_out: list[dict[str, Any]] = field(default_factory=list)
    # chat mode
    system: str | None = None
    priming_messages: list[dict[str, str]] = field(default_factory=list)
    template_repo: str | None = None
    template_revision: str | None = None
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    template_date: str | None = None  # as written: YYYY-MM-DD or "today"
    date: str | None = None  # what strftime_now writes from: "today" taken when the chat starts
    writes_date: bool = False  # the template calls strftime_now, from Session.prepare
    date_not_logged: bool = False  # a resumed chat logged before Clarity pinned the date
    # What the template does with an earlier reply's reasoning, on a thinking model, from
    # Session.prepare: "kept", "dropped" or {"unknown": reason}.
    earlier_reasoning: str | dict[str, str] | None = None
    # text mode
    header: str = ""
    priming_text: str = ""
    user_name: str = ""
    assistant_name: str = ""
    stop_strings: tuple[str, ...] | None = None  # the `stop` key; None: the default

    def to_json(self) -> dict:
        """The profile's full contents, as logged with every call."""
        return {
            "name": self.name,
            "path": self.path.as_posix(),
            "toml": self.toml_text,
            "files": self.files,
        }

    @property
    def stop(self) -> list[str]:
        """What each call sends as stop strings. Text mode's default is a new line that
        starts with the user's name, so a reply ends where the model starts your next line.
        Chat mode sends none: the template's end token ends a reply. Continuation mode sends
        the profile's own, and none by default."""
        if self.mode == "chat":
            return []
        if self.mode == "continuation":
            return list(self.stop_strings or ())
        return [f"\n{self.user_name}:"] if self.stop_strings is None else list(self.stop_strings)

    @property
    def stop_origin(self) -> str:
        return "profile" if self.stop_strings is not None else "default"


def differences(a: Profile, b: Profile, skip: set[str]) -> list[str]:
    """The fields where two loads of a profile differ, but for those in `skip`, and
    "settings" when their settings differ in more than steering_scale."""
    out = [
        f.name for f in fields(a) if f.name not in skip and getattr(a, f.name) != getattr(b, f.name)
    ]
    settings = [{k: v for k, v in p.raw_settings.items() if k != "steering_scale"} for p in (a, b)]
    if settings[0] != settings[1]:
        out.append("settings")
    return out


def today() -> str:
    """The machine's date, as a template_date of "today" takes it."""
    return date.today().isoformat()


def is_date(value: Any) -> bool:
    """A real date, written as YYYY-MM-DD."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def one_line(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value.splitlines()) == 1


def profile_path(root: Path, name_or_path: str) -> Path:
    """A path to a .toml file, else NAME in profiles/ (shipped) or local/profiles/ (yours).
    A name in both is an error: a name must say which file it means."""
    candidate = Path(name_or_path)
    if candidate.suffix == ".toml" and candidate.is_file():
        return candidate
    shipped = root / "profiles" / f"{name_or_path}.toml"
    own = root / "local" / "profiles" / f"{name_or_path}.toml"
    if shipped.is_file() and own.is_file():
        raise ConfigError(
            f"Profile {name_or_path!r} is both {shown(str(shipped))} and {shown(str(own))}. "
            "Rename one of them."
        )
    return own if own.is_file() else shipped


def _text_or_file(
    value: object,
    key: str,
    base: Path,
    root: Path,
    files: dict[str, str],
    where: str,
    logged: dict[str, str] | None,
) -> str:
    """A string used verbatim, or `{ file = "..." }` read byte for byte, relative to the
    profile (or, for a profile from a log, the file's text as logged). The file must be in
    the project folder, after following links: a profile from someone else mustn't put a
    file from elsewhere on your computer into a prompt and its log."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and set(value) == {"file"} and isinstance(value["file"], str):
        if logged is not None:
            if value["file"] not in logged:
                raise ConfigError(f"{where}: the log doesn't hold {key} file {value['file']!r}.")
            text = logged[value["file"]]
        else:
            path = base / value["file"]
            # Outside first, before the file is touched, so a profile can't learn whether a
            # file elsewhere exists, as steering_path does.
            if not path.resolve().is_relative_to(root.resolve()):
                raise ConfigError(
                    f"{where}: {key} file {value['file']!r} is outside the project folder "
                    f"({shown(str(root))}). Copy it into the project, for example into local/."
                )
            if not path.is_file():
                raise ConfigError(
                    f"{where}: {key} file {value['file']!r} not found ({shown(str(path))})."
                )
            try:
                text = read_text(path)
            except (OSError, UnicodeDecodeError) as e:  # re-saved in another encoding, say
                reason = "not UTF-8 text" if isinstance(e, UnicodeDecodeError) else e.strerror
                raise ConfigError(
                    f"{where}: {key} file {value['file']!r} can't be read ({reason or e})."
                ) from None
        files[value["file"]] = text
        return text
    raise ConfigError(
        f'{where}: {key} must be a string or {{ file = "..." }}, got {written(value)}.'
    )


def _steering(table: object, root: Path, where: str, name: str = "[steering]") -> SteeringTable:
    """The [steering] table, or a [[track]] table, `name` in its sentences. Its file is
    relative to the project folder, so the same text works in the profile, the log and a
    replay, and must stay inside it, checked before the file is touched."""
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: {name} must be a table.")
    unknown = sorted(set(table) - {"file", "sha256", "layers"})
    if unknown:
        raise ConfigError(
            f"{where}: {unknown_keys(unknown)} in {name}. Allowed: file, sha256 and layers."
        )
    file, sha256 = table.get("file"), table.get("sha256")
    if not isinstance(file, str):
        raise ConfigError(
            f"{where}: {name} needs file, the vector's path in the project folder, "
            'such as "local/vectors/calm.gguf".'
        )
    if sha256 is not None and not isinstance(sha256, str):
        raise ConfigError(f"{where}: {name} sha256 must be a string.")
    if "\\" in file:  # logged as written, so it must work on every system
        raise ConfigError(
            f"{where}: write the {name} file with / between folders, "
            f'such as "local/vectors/calm.gguf", on every system.'
        )
    steering_path(root, file, where)
    return SteeringTable(file, sha256, table.get("layers"))


def _track(tables: object, root: Path, where: str) -> tuple[SteeringTable, ...]:
    """The [[track]] tables: each a vector to read during a chat and the blocks to read."""
    if not isinstance(tables, list):
        raise ConfigError(f"{where}: [[track]] must be a list of tables, each under [[track]].")
    track: list[SteeringTable] = []
    for table in tables:
        read = _steering(table, root, where, "[[track]]")
        if read.layers is None:
            raise ConfigError(f"{where}: [[track]] needs layers: the blocks to read, such as [18].")
        for earlier in track:
            if earlier.file == read.file:
                raise ConfigError(f"{where}: [[track]] names {read.file} twice.")
            if read.sha256 is not None and earlier.sha256 == read.sha256:
                raise ConfigError(
                    f"{where}: [[track]] names one vector twice: {earlier.file} and {read.file} "
                    "have the same sha256."
                )
        track.append(read)
    return tuple(track)


def steering_path(root: Path, file: str, where: str) -> None:
    """Refuse a steering file's path unless it's inside the project folder after following
    links. Checked before the file is touched: a profile or log from someone else mustn't
    reach a file elsewhere on your computer."""
    # Path.resolve rejects a NUL on macOS and Linux but not on Windows, so check it here.
    try:
        inside = "\0" not in file and (root / file).resolve().is_relative_to(root.resolve())
    except (ValueError, OSError):
        inside = False
    if not inside:
        raise ConfigError(
            f"{where}: the steering file {file!r} is outside the project folder "
            f"({shown(str(root))}). Copy it into the project, for example into local/vectors/."
        )


def _messages(value: object, where: str) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ConfigError(f"{where}: priming must be a list of {{role, content}} tables.")
    messages = []
    for i, item in enumerate(value):
        if (
            not isinstance(item, dict)
            or set(item) != {"role", "content"}
            or item["role"] not in ("user", "assistant")
            or not isinstance(item["content"], str)
        ):
            raise ConfigError(
                f"{where}: priming message {i + 1} must be a table with exactly role "
                f'("user" or "assistant") and content (a string), got {written(item)}.'
            )
        messages.append({"role": item["role"], "content": item["content"]})
    return messages


@dataclass(frozen=True)
class DocumentsTable:
    """A profile's [documents] table: the framing line and the excerpt marker (None:
    Clarity's default; "": none), the documents search starts with, search's budget (None:
    BUDGET) and where the block goes."""

    framing: str | None = None
    excerpt_marker: str | None = None
    search: tuple[str, ...] = ()
    budget: int | None = None
    placement: str = "start"
    search_method: str | None = None
    min_similarity: float | None = None


def _documents(table: object, mode: str, where: str) -> DocumentsTable:
    """The [documents] table, checked. Chat mode only."""
    if table is None:
        return DocumentsTable()
    if mode != "chat":
        raise ConfigError(f"{where}: [documents] is for chat mode only: attachments need it.")
    if not isinstance(table, dict):
        raise ConfigError(f"{where}: [documents] must be a table.")
    unknown = sorted(set(table) - DOCUMENTS_KEYS)
    if unknown:
        raise ConfigError(
            f"{where}: [documents] has {'an ' if len(unknown) == 1 else ''}"
            f"{unknown_keys(unknown)}. "
            f"Allowed: {joined(sorted(DOCUMENTS_KEYS))}."
        )
    for key in {"framing", "excerpt_marker", "placement"} & set(table):
        if not isinstance(table[key], str):
            raise ConfigError(f"{where}: [documents] {key} must be a string.")
    placement = table.get("placement", "start")
    if placement not in PLACEMENTS:
        raise ConfigError(f'{where}: [documents] placement must be "start" or "end".')
    budget, method, minimum = (
        None if table.get(key) is None else check_chat_key(key, table[key], f"{where}: [documents]")
        for key in ("budget", "search_method", "min_similarity")
    )
    search = table.get("search", [])
    if not isinstance(search, list):
        raise ConfigError(f"{where}: [documents] search must be a list of document names.")
    for name in search:
        problem = library_name_problem(name)
        if problem is not None:
            raise ConfigError(f"{where}: [documents] search: {problem}")
    if named_twice(search) is not None:
        raise ConfigError(f"{where}: [documents] search names a document twice.")
    marker = table.get("excerpt_marker")
    if marker is not None:
        try:
            fields = list(string.Formatter().parse(marker))
        except ValueError as e:
            raise ConfigError(f"{where}: [documents] excerpt_marker: {e}.") from e
        for _, field_name, spec, conversion in fields:
            if field_name is None:
                continue
            if field_name not in MARKER_FIELDS or spec or conversion:
                raise ConfigError(
                    f"{where}: [documents] excerpt_marker can use {{units}}, {{first}}, {{last}} "
                    f"and {{total}}, with no format, got {{{field_name}}}."
                )
    return DocumentsTable(
        table.get("framing"),
        marker,
        tuple(search),
        budget,
        placement,
        method,
        minimum,
    )


def load_profile(
    root: Path, name_or_path: str, defaults: dict[str, Any], logged: dict[str, Any] | None = None
) -> Profile:
    """Load a profile from its file, or, with `logged` (a log's `profile` field: path, toml
    and files), from the text a conversation was logged with."""
    if logged is not None:
        path, toml_text = Path(logged["path"]), logged["toml"]
        where = f"{shown(str(path))} (as logged)"
    else:
        path = profile_path(root, name_or_path)
        where = shown(str(path))
        if not path.is_file():
            raise ConfigError(
                f"Profile {name_or_path!r} not found in profiles/ or local/profiles/ "
                f"({shown(str(root))})."
            )
        try:
            toml_text = read_text(path)
        except (OSError, UnicodeDecodeError) as e:  # re-saved in another encoding, say
            reason = "not UTF-8 text" if isinstance(e, UnicodeDecodeError) else e.strerror
            raise ConfigError(f"{where} can't be read ({reason or e}).") from None
    try:
        data = tomllib.loads(toml_text)
    except (ValueError, RecursionError) as e:  # RecursionError: nested too deeply
        raise ConfigError(f"{where}: {e}") from e

    mode = data.get("mode")
    if mode not in MODES:
        raise ConfigError(
            f"{where}: mode must be {joined(map(written, MODES), 'or')}, got {written(mode)}."
        )
    allowed = PROFILE_KEYS_COMMON | PROFILE_KEYS[mode]
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(
            f"{where}: {unknown_keys(unknown)} for a {mode}-mode profile. "
            f"Allowed: {joined(sorted(allowed))}."
        )
    for key in ("backend", "model"):
        if not isinstance(data.get(key), str):
            raise ConfigError(f"{where}: {key} is required (a string).")
    description = data.get("description")
    if description is not None and not one_line(description):
        raise ConfigError(
            f"{where}: description must be one line of text, got {written(description)}."
        )
    if data["backend"] not in BACKENDS:
        raise ConfigError(f"{where}: backend must be {joined(map(written, BACKENDS), 'or')}.")
    device = data.get("device")
    if data["backend"] == "transformers":
        device = "mps" if device is None else device
        if device not in DEVICES:
            raise ConfigError(
                f"{where}: device must be {joined(map(written, DEVICES), 'or')}, "
                f"got {written(device)}."
            )
    elif device is not None:
        raise ConfigError(f'{where}: device applies only to backend = "transformers".')
    steering = data.get("steering")
    if steering is not None:
        steering = _steering(steering, root, where)
    track = ()
    if "track" in data:
        if data["backend"] != "transformers":
            raise ConfigError(
                f"{where}: [[track]] reads a block's output, which llama-server doesn't give. "
                "Track on a Transformers profile."
            )
        track = _track(data["track"], root, where)
        if mode != "chat":
            raise ConfigError(
                f'{where}: [[track]] needs mode = "chat": a vector\'s label comes from chat '
                "messages read through the chat template."
            )

    documents_table = _documents(data.get("documents"), mode, where)
    raw_settings = check_settings_table(data.get("settings", {}), where)
    if steering is not None and "steering_scale" not in raw_settings:
        raise ConfigError(
            f"{where}: steering_scale is required in [settings] with [steering]: the number "
            "the vector is multiplied by, such as 4.0, or 0 for none."
        )
    ctx_size = data.get("ctx_size")
    if ctx_size is not None:
        check_ctx_size(ctx_size, where)
    label_set = data.get("label_set")
    if label_set is not None:
        check_label_set_name(label_set, where)
    use_recommended = data.get("use_recommended", False)
    if not isinstance(use_recommended, bool):
        raise ConfigError(f"{where}: use_recommended must be true or false.")
    # With use_recommended, the session resolves again once it knows the model's values.
    settings = resolve_settings(raw_settings, defaults, where)
    check_backend_settings(settings, where, steering is not None)
    files: dict[str, str] = {}
    base = path.parent
    logged_files = logged["files"] if logged is not None else None
    profile = Profile(
        name=path.stem,
        path=path,
        toml_text=toml_text,
        files=files,
        backend=data["backend"],
        model=data["model"],
        mode=mode,
        settings=settings,
        description=description,
        raw_settings=raw_settings,
        use_recommended=use_recommended,
        device=device,
        ctx_size=ctx_size,
        label_set=label_set,
        steering=steering,
        track=track,
        framing=documents_table.framing,
        excerpt_marker=documents_table.excerpt_marker,
        search=documents_table.search,
        budget=documents_table.budget,
        placement=documents_table.placement,
        search_method=documents_table.search_method,
        min_similarity=documents_table.min_similarity,
    )

    if mode == "chat":
        if "system" in data:
            profile.system = _text_or_file(
                data["system"], "system", base, root, files, where, logged_files
            )
        if "priming" in data:
            priming = data["priming"]
            if isinstance(priming, dict):
                text = _text_or_file(priming, "priming", base, root, files, where, logged_files)
                try:
                    priming_data = tomllib.loads(text)
                except (ValueError, RecursionError) as e:  # RecursionError: nested too deeply
                    raise ConfigError(f"{where}: priming file: {e}") from e
                if set(priming_data) != {"messages"}:
                    raise ConfigError(
                        f"{where}: the priming file must hold only [[messages]] tables."
                    )
                priming = priming_data["messages"]
            profile.priming_messages = _messages(priming, where)
        repo, revision = data.get("template_repo"), data.get("template_revision")
        if (repo is None) != (revision is None):
            raise ConfigError(f"{where}: set template_repo and template_revision together.")
        if repo is not None:
            if not isinstance(repo, str) or not isinstance(revision, str):
                raise ConfigError(f"{where}: template_repo and template_revision are strings.")
            check_commit(revision, f"{where}: template_revision")
            profile.template_repo, profile.template_revision = repo, revision
        kwargs = data.get("template_kwargs", {})
        if not isinstance(kwargs, dict):
            raise ConfigError(f"{where}: template_kwargs must be a table.")
        reserved = sorted(set(kwargs) & RESERVED_TEMPLATE_KWARGS)
        if reserved:
            raise ConfigError(
                f"{where}: template_kwargs can't set {reserved}: Clarity sets these itself, and "
                "chat_template would replace the logged template."
            )
        profile.template_kwargs = kwargs
        if "template_date" in data:
            given = data["template_date"]
            if type(given) is date:  # TOML's date, written without quotes; not a datetime
                given = given.isoformat()
            if given != "today" and not is_date(given):
                raise ConfigError(
                    f"Profile {profile.name}: template_date must be a date as YYYY-MM-DD, or "
                    '"today".'
                )
            profile.template_date = given
            profile.date = today() if given == "today" else given
    else:
        if mode == "text":
            for key in ("user_name", "assistant_name"):
                value = data.get(key)
                if not isinstance(value, str) or not value or value != value.strip():
                    raise ConfigError(
                        f"{where}: {key} is required: a non-empty name without outer spaces."
                    )
            profile.user_name = data["user_name"]
            profile.assistant_name = data["assistant_name"]
        if "stop" in data:
            stop = data["stop"]
            if (
                not isinstance(stop, list)
                or not all(isinstance(s, str) and s for s in stop)
                or len(set(stop)) != len(stop)
            ):
                raise ConfigError(
                    f"{where}: stop must be a list of different, non-empty strings, such as "
                    f'["\\nUser:"], or [] for none. Got {written(stop)}.'
                )
            profile.stop_strings = tuple(stop)
        profile.header = _text_or_file(
            data.get("header", ""), "header", base, root, files, where, logged_files
        )
        profile.priming_text = _text_or_file(
            data.get("priming", ""), "priming", base, root, files, where, logged_files
        )
    check_prefill(profile.settings["prefill"].value, mode, profile.stop, where)
    return profile


NO_PREFILL = "Continuation mode has no prefill: what you send is the start of the model's text."


def check_prefill(prefill: str, mode: str, stop: Sequence[str], where: str) -> None:
    """Refuse a prefill in continuation mode, where the whole prompt is the model's text, and
    one that ends with the start of a stop string (`check_prefill_stop`)."""
    if prefill and mode == "continuation":
        raise ConfigError(f"{where}: {NO_PREFILL}")
    check_prefill_stop(prefill, stop, where)


def check_prefill_stop(
    prefill: str, stop: Sequence[str], where: str, what: str = "prefill"
) -> None:
    """Refuse a prefill that ends with the start of a stop string. Transformers looks for a
    stop string in the tail of the whole sequence, prompt included, and llama-server in the
    reply alone, so a stop string that starts in the prefill and ends in the reply would stop
    one backend and not the other. A prefill that ends with a whole stop string is taken,
    unless it also ends with the start of one."""
    for s in stop:
        overlap = next((s[:n] for n in range(len(s) - 1, 0, -1) if prefill.endswith(s[:n])), "")
        if overlap:
            raise ConfigError(
                f"{where}: this {what} ends with {written(overlap)}, the start of the stop "
                f"string {written(s)}. The two backends would stop in different places. "
                f"Change the {what}'s end or the profile's `stop`."
            )


# --- models.toml ------------------------------------------------------------------------

LOCAL_MODELS = Path("local") / "models.toml"  # your own entries; the same keys
LOCAL_LOCK = Path("local") / "models.lock"  # every fetch's lock entries
# The route that fetches official weights and converts nothing: the one
# place its name is written.
SAFETENSORS_ROUTE = "safetensors"


def check_commit(value: object, where: str) -> str:
    if not isinstance(value, str) or not COMMIT_RE.fullmatch(value):
        raise ConfigError(f"{where} must be a full 40-character commit hash, got {written(value)}.")
    return value


@dataclass(frozen=True)
class ModelEntry:
    name: str
    route: str  # convert | gguf | safetensors
    repo: str
    revision: str
    tokenizer_repo: str
    tokenizer_revision: str
    file: str | None = None  # gguf route
    sha256: str | None = None  # gguf route
    weights: str | None = None  # convert route: "pytorch_model.bin"
    weights_sha256: str | None = None  # with weights
    quantization: str | None = None  # gguf or convert route: the weights' format, by name
    as_released: bool | None = None  # with quantization: the format its maker released

    def to_json(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @property
    def display_name(self) -> str:
        """The model's name for people: its tokenizer repo's last part. A GGUF route's
        `repo` is often a repackager's, so it isn't used."""
        return self.tokenizer_repo.rsplit("/", 1)[-1]


def load_models(root: Path) -> dict[str, ModelEntry]:
    """models.toml's entries, and your own from local/models.toml. A name in
    both is an error: a name must say which entry it means."""
    models = read_models(root / "models.toml")
    if (root / LOCAL_MODELS).is_file():
        yours = read_models(root / LOCAL_MODELS, yours=True)
        both = sorted(set(models) & set(yours))
        if both:
            raise ConfigError(
                f"Model {both[0]!r} is in both models.toml and local/models.toml. Rename the "
                "one in local/models.toml."
            )
        models |= yours
    return models


def model_files(root: Path, name: str) -> tuple[str, str]:
    """The models.toml and lock file that hold a model's entry, for the sentences that name
    them: local/models.toml for your own entries; local/models.lock for yours and for any
    entry a fetch here wrote, models.lock for a shipped one not fetched here."""
    local = root / LOCAL_MODELS
    if local.is_file() and name in read_toml(local):
        return "local/models.toml", "local/models.lock"
    lock = root / LOCAL_LOCK
    if lock.is_file() and name in read_lock_json(lock)["models"]:
        return "models.toml", "local/models.lock"
    return "models.toml", "models.lock"


def read_lock_json(path: Path) -> dict[str, Any]:
    """A lock file, refused unless it has the shape Clarity writes: a JSON table whose
    `models` table maps each name to a table. The entries' fields are checked where read."""
    try:
        lock = json.loads(read_text(path))
    except (ValueError, RecursionError) as e:  # not JSON or not UTF-8; nested too deeply
        raise ConfigError(broken_lock(path, str(e))) from e
    if not isinstance(lock, dict) or not isinstance(lock.get("models"), dict):
        raise ConfigError(broken_lock(path, 'it has no table of entries under "models"'))
    for name, entry in lock["models"].items():
        if not isinstance(entry, dict):
            raise ConfigError(broken_lock(path, f"its entry for {name!r} isn't a table"))
    return lock


def broken_lock(path: Path, why: str) -> str:
    return f"Can't read {path.as_posix()}: {why}. A hand edit can cause this; fix the file."


def read_models(path: Path, yours: bool = False) -> dict[str, ModelEntry]:
    """A models.toml's entries. `weights` is a key of the shipped file's entries only: it
    admits one reviewed pickle, and yours would point at one nobody reviewed."""
    data = read_toml(path)
    models = {}
    for name, entry in data.items():
        where = f"{shown(str(path))} [{shown(name)}]"
        if not name or name.startswith(".") or "/" in name or "\\" in name:  # models/NAME
            raise ConfigError(
                f"{where}: a model's name is one folder name, so it can't be empty, start "
                'with "." or contain "/" or "\\".'
            )
        if not isinstance(entry, dict):
            raise ConfigError(f"{where}: must be a table.")
        route = entry.get("route")
        keys = {"route", "repo", "revision", "tokenizer_repo", "tokenizer_revision"}
        if route == "gguf":
            keys |= {"file", "sha256"}
        elif route not in ("convert", SAFETENSORS_ROUTE):
            raise ConfigError(
                f'{where}: route must be "convert", "gguf" or "{SAFETENSORS_ROUTE}", '
                f"got {written(route)}."
            )
        elif route == "convert" and "weights" in entry and not yours:
            # The one pickle, never a pattern or a path, and on the convert route alone.
            keys |= {"weights", "weights_sha256"}  # the file's reviewed hash
            if entry["weights"] != "pytorch_model.bin":
                raise ConfigError(
                    f'{where}: weights can only be "pytorch_model.bin", '
                    f"got {written(entry['weights'])}."
                )
        check_quantization(entry, route, where)
        if set(entry) - {"quantization", "as_released"} != keys:
            raise ConfigError(f"{where}: needs exactly the keys {joined(sorted(keys))}.")
        for key in ("repo", "tokenizer_repo"):
            if not isinstance(entry[key], str):
                raise ConfigError(f"{where}: {key} must be a string.")
        check_commit(entry["revision"], f"{where}: revision")
        check_commit(entry["tokenizer_revision"], f"{where}: tokenizer_revision")
        for key in keys & {"sha256", "weights_sha256"}:
            if not (isinstance(entry[key], str) and re.fullmatch(r"[0-9a-f]{64}", entry[key])):
                raise ConfigError(f"{where}: {key} must be 64 lowercase hex characters.")
        models[name] = ModelEntry(name=name, **entry)
    return models


def check_quantization(entry: dict, route: str, where: str) -> None:
    """A gguf entry may say how its file's weights are stored, and a convert entry how its
    official weights are, which the converter keeps: a statement, not read from a file."""
    if "quantization" not in entry and "as_released" not in entry:
        return
    if route not in ("gguf", "convert"):
        raise ConfigError(
            f'{where}: quantization and as_released are for a "gguf" or "convert" entry: a '
            '"safetensors" entry\'s weights are as published.'
        )
    if "quantization" not in entry:
        raise ConfigError(f"{where}: as_released needs quantization beside it.")
    if route == "convert" and entry.get("as_released") is not True:  # MXFP4 experts, kept
        raise ConfigError(
            f"{where}: a converted model keeps its official weights' quantization, so "
            "as_released = true goes beside it."
        )
    value = entry["quantization"]
    one_line = isinstance(value, str) and value.strip() and "\n" not in value
    if not one_line or entry.get("as_released", True) is not True:
        raise ConfigError(
            f'{where}: quantization must be one line of text, such as "Q4_0", and '
            "as_released can only be true."
        )


# --- server.toml ------------------------------------------------------------------------

# Flags that affect output (or caching, which can) and must be written explicitly.
REQUIRED_FLAGS = (
    "ctx-size",
    "n-gpu-layers",
    "flash-attn",
    "cache-type-k",
    "cache-type-v",
    "batch-size",
    "ubatch-size",
    "fit",
    "parallel",
    "no-context-shift",
    "swa-full",
    "ctx-checkpoints",
    "cache-ram",
    "no-cache-idle-slots",
    "cache-reuse",
    "threads",
    "threads-batch",
    "log-verbosity",
)
# Required flags that are on/off switches (true passes the bare flag, false leaves it out);
# every other required flag needs a value.
SWITCH_FLAGS = {"no-context-shift", "swa-full", "no-cache-idle-slots"}
# llama.cpp logs device and model-buffer lines at its trace level (4). The GPU placement check
# reads them from the startup output, so a lower verbosity would hide them.
MIN_LOG_VERBOSITY = 4
REQUIRED_VALUES = {
    "fit": "off",
    "parallel": 1,
    "no-context-shift": True,
    "cache-ram": 0,
    "cache-reuse": 0,
    "no-cache-idle-slots": True,
}
# Every flag server.toml may set: the required ones, plus the few the shipped file uses. Any
# other flag is refused, including aliases, so a new one is added deliberately, with a reason
# and a test. Clarity itself passes --model, --host, --port, --no-slots and --no-webui, and
# for a steered profile --control-vector-scaled and --control-vector-layer-range.
ALLOWED_FLAGS = {*REQUIRED_FLAGS, "kv-unified", "no-kv-unified", "no-jinja", "chat-template"}
# Allowed switches that must be true when set: false would leave the flag out, and
# llama.cpp's default would decide.
TRUE_ONLY_FLAGS = {"kv-unified", "no-kv-unified", "no-jinja"}
# llama-server reads 0 or less as "every core", which depends on the machine.
POSITIVE_FLAGS = {"threads", "threads-batch"}


@dataclass(frozen=True)
class ServerConfig:
    path: Path
    llama_cpp_dir: Path
    llama_cpp_commit: str
    startup_timeout_s: float
    flags: dict[str, Any]

    @property
    def ctx_size(self) -> int:
        return self.flags["ctx-size"]

    def flag_argv(self) -> list[str]:
        argv: list[str] = []
        for name, value in self.flags.items():
            if value is True:
                argv.append(f"--{name}")
            elif value is not False:
                argv += [f"--{name}", str(value)]
        return argv

    def to_json(self) -> dict:
        return {
            "path": self.path.as_posix(),
            "llama_cpp_dir": self.llama_cpp_dir.as_posix(),
            "llama_cpp_commit": self.llama_cpp_commit,
            "flags": self.flags,
        }


def check_flags(flags: object, where: str) -> None:
    """Every flag is on the allowed list, with an explicit value. Also run on a log's flags
    before `replay --logged-flags` starts a server with them: a shared or hand-edited log
    must not add a flag server.toml couldn't (such as `host` or `tools`)."""
    if not isinstance(flags, dict):
        raise ConfigError(f"{where}: [flags] must be a table.")
    for name, value in flags.items():
        if name not in ALLOWED_FLAGS:
            raise ConfigError(
                f"{where}: flag {name!r} isn't in Clarity's allowed list (docs/reference.md); "
                "ask for it to be added, with a reason."
            )
        if not isinstance(value, (bool, int, str)):
            raise ConfigError(f"{where}: flag {name!r} must be true/false, a number or a string.")
        if value == "auto" or (not isinstance(value, bool) and value in ("-1", -1)):
            raise ConfigError(f"{where}: flag {name!r} must be explicit, not {written(value)}.")
        if name in TRUE_ONLY_FLAGS and value is not True:
            raise ConfigError(
                f"{where}: {name} must be true when set (false would leave the flag out, "
                "so llama-server's default would apply); remove it instead."
            )
        if name in POSITIVE_FLAGS and not (_integer(value) or 0) > 0:
            raise ConfigError(
                f"{where}: {name} must be a positive integer (llama-server reads 0 or less "
                "as every core, which depends on the machine)."
            )


def load_server_config(root: Path) -> ServerConfig:
    path = root / "server.toml"
    data = read_toml(path)
    where = str(path)
    allowed = {"llama_cpp_dir", "llama_cpp_commit", "startup_timeout_s", "flags"}
    unknown = sorted(set(data) - allowed)
    if unknown or not allowed <= set(data):
        raise ConfigError(
            f"{where}: needs exactly the keys {joined(sorted(allowed))}; "
            f"unknown: {joined(unknown) or 'none'}."
        )
    flags = data["flags"]
    check_server_flags(flags, where)
    timeout = data["startup_timeout_s"]
    if _number(timeout) is None or timeout <= 0:
        raise ConfigError(f"{where}: startup_timeout_s must be a positive number.")
    llama_cpp_dir = (root / data["llama_cpp_dir"]).resolve()
    check_required_llama_cpp_dir(llama_cpp_dir, where)
    return ServerConfig(
        path=path,
        llama_cpp_dir=llama_cpp_dir,
        llama_cpp_commit=check_commit(data["llama_cpp_commit"], f"{where}: llama_cpp_commit"),
        startup_timeout_s=float(timeout),
        flags=dict(flags),
    )


REQUIRE_LLAMA_CPP_DIR = "CLARITY_REQUIRE_LLAMA_CPP_DIR"


def check_required_llama_cpp_dir(llama_cpp_dir: Path, where: str) -> None:
    """With CLARITY_REQUIRE_LLAMA_CPP_DIR set, llama_cpp_dir must be that folder. The QA
    drivers set it: they check server.toml, then start Clarity outside the agent's sandbox
    (the drivers' docstrings say what that is), and a file rewritten in between would
    choose the llama-server Clarity runs."""
    required = os.environ.get(REQUIRE_LLAMA_CPP_DIR)
    if required is None:
        return
    if not Path(required).is_absolute():
        raise ConfigError(f"{REQUIRE_LLAMA_CPP_DIR} must be an absolute path, got {required!r}.")
    if llama_cpp_dir != Path(required).resolve():
        raise ConfigError(
            f"{where}: llama_cpp_dir resolves to {llama_cpp_dir}, but "
            f"{REQUIRE_LLAMA_CPP_DIR} allows only {Path(required).resolve()}."
        )


def check_server_flags(flags: object, where: str) -> None:
    """server.toml's flags are complete and exact. Also run on a log's flags before
    `replay --logged-flags` starts a server with them. Every release has required the same
    flags and values, so a log from any release has them. A flag outside today's allowed list
    is still refused."""
    check_flags(flags, where)
    assert isinstance(flags, dict)
    missing = [name for name in REQUIRED_FLAGS if name not in flags]
    if missing:
        raise ConfigError(f"{where}: [flags] must set {joined(missing)} explicitly.")
    valued = [name for name in REQUIRED_FLAGS if name not in SWITCH_FLAGS]
    switches_with_values = [name for name in valued if isinstance(flags[name], bool)]
    if switches_with_values:
        raise ConfigError(
            f"{where}: give {joined(switches_with_values)} a value, not true or false "
            "(false would leave the flag out, so llama-server's default would apply)."
        )
    for name, required in REQUIRED_VALUES.items():
        # type() too: in Python False == 0, and false would leave the flag out.
        if type(flags[name]) is not type(required) or flags[name] != required:
            raise ConfigError(
                f"{where}: {name} must be {written(required)}, got {written(flags[name])}."
            )
    if not ("kv-unified" in flags) ^ ("no-kv-unified" in flags):
        raise ConfigError(f"{where}: set exactly one of kv-unified or no-kv-unified.")
    ctx_size = _integer(flags["ctx-size"])
    if ctx_size is None or ctx_size <= 0:
        raise ConfigError(f"{where}: ctx-size must be a positive integer (0 means 'from model').")
    verbosity = _integer(flags["log-verbosity"])
    if verbosity is None or verbosity < MIN_LOG_VERBOSITY:
        raise ConfigError(
            f"{where}: log-verbosity must be an integer of at least {MIN_LOG_VERBOSITY}; "
            "the GPU placement check reads device lines llama.cpp logs at that level."
        )
    if flags["flash-attn"] not in ("on", "off"):
        raise ConfigError(f'{where}: flash-attn must be "on" or "off".')
