"""Where the weights come from: `fetch`, `verify` and the generated lock.

models.toml (hand-written) says what to get; the lock (generated, JSON) records what was
resolved: commits, file paths, sizes, sha256, the llama.cpp commit and the converter's
package versions. Each entry is read from local/models.lock, which every fetch writes, else
from the shipped models.lock. The sha256 is computed once, at fetch; a server start only
compares size and modified time, and `verify` re-hashes on demand.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

from clarity_chat import convert_shim
from clarity_chat.files import read_text, sha256_file, write_text_atomic
from clarity_chat.logs import git_state, now_utc
from clarity_chat.profiles import (
    LOCAL_LOCK,
    LOCAL_MODELS,
    SAFETENSORS_ROUTE,
    ConfigError,
    ModelEntry,
    NotFetched,
    Profile,
    ServerConfig,
    check_setting,
    fetch_hint,
    load_defaults,
    load_models,
    load_profile,
    model_files,
    read_lock_json,
    read_models,
    read_toml,
    run_hint,
    written,
)
from clarity_chat.render import TOKENIZER_FILES
from clarity_chat.shortlist import Entry, Shortlisted, read_shortlist

# generation_config.json key -> Clarity setting. Everything else in the file is listed as
# not applied, so nothing is dropped silently.
GENERATION_CONFIG_SETTINGS = {
    "temperature": "temperature",
    "top_k": "top_k",
    "top_p": "top_p",
    "min_p": "min_p",
    "repetition_penalty": "repeat_penalty",
}
LOCK_FILE = "models.lock"
# Meaning search's embedder (documents.embedder.MODEL): a fetch replaces its file, since no
# call replays on it.
SEARCH_MODEL = "bge-m3"
LOCK_SCHEMA_VERSION = 1
# What a conversion needs from the source repo: config, tokenizer and weights. No pickle
# (`.bin`, `.pt`): an entry's `weights` key adds the one file it names.
# The safetensors route hashes what these match, so a narrower list would leave a file each
# shipped entry lists unhashed, and every such fetch would stop.
SOURCE_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]
# A copy of the weights in another format, such as gpt-oss's 13 GB in original/: the
# converter reads the repo's top folder and the module folders modules.json names.
SOURCE_SKIPPED = ["original/*"]
# The two files the Transformers load looks for (it takes safetensors only).
LOADED_WEIGHTS = {"model.safetensors", "model.safetensors.index.json"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
CONVERTER_PYTHON = "3.13"
# Shipped with the code that uses it, as convert_shim.py is: a root holds only what fetch
# writes, so any root converts.
CONVERTER_REQUIREMENTS = Path(__file__).with_name("converter-requirements.txt")
CONVERTER_ENV = "models/.converter"
CONVERTER_MARKER = "clarity-requirements.sha256"  # the sha256 of what it was made by


def portable_path(text: str, root: Path, resolve: bool = True) -> str:
    """A path as written to a lock entry, which may be committed to models.lock
    (scripts/refresh_lock.py): relative to the repo when inside it, `~/...` when under the
    home folder, so the lock carries no user name. Other text is returned unchanged."""
    path = Path(text)
    if not path.is_absolute():
        return text
    path = path.resolve() if resolve else path
    for base in (root, Path.home()):
        for candidate in {base, base.resolve()}:
            if path.is_relative_to(candidate):
                prefix = "" if base == root else "~/"
                return prefix + path.relative_to(candidate).as_posix()
    return path.as_posix()


NO_GENERATION_CONFIG = "no such file"  # the lock's note for a model without the file


def recommended_settings(source_dir: Path, repo: str, revision: str) -> dict[str, Any]:
    """The model's own recommended sampling settings, from its generation_config.json."""
    path = source_dir / "generation_config.json"
    source = {"file": "generation_config.json", "repo": repo, "revision": revision}
    if not path.is_file():
        return {"source": source, "values": {}, "not_applied": {}, "notes": [NO_GENERATION_CONFIG]}
    return map_generation_config(json.loads(read_text(path)), source)


def map_generation_config(config: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    not_applied: dict[str, Any] = {}
    notes: list[str] = []
    for key, value in config.items():
        name = GENERATION_CONFIG_SETTINGS.get(key)
        if name is None:
            if key != "do_sample" and not key.startswith("_") and key != "transformers_version":
                not_applied[key] = value
            continue
        try:
            values[name] = check_setting(name, value, "generation_config.json")
        except ConfigError as e:
            not_applied[key] = value
            notes.append(str(e))
    if config.get("do_sample") is False:
        values["temperature"] = 0.0
        notes.append("do_sample is false: greedy decoding, so temperature 0")
    elif "do_sample" not in config and values:
        notes.append(
            "do_sample is not set (Transformers would decode greedily); sampling as listed"
        )
    return {"source": source, "values": values, "not_applied": not_applied, "notes": notes}


def read_lock_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": LOCK_SCHEMA_VERSION, "models": {}}
    return read_lock_json(path)


def read_lock(root: Path) -> dict[str, Any]:
    """Each model's lock entry: the one in local/models.lock, which every fetch writes,
    else the shipped models.lock's, which only the maintainer changes
    (scripts/refresh_lock.py). Your own entries (local/models.toml) are read
    from local/models.lock alone; an entry there for a model in neither models.toml (one
    since removed) isn't read."""
    lock = read_lock_file(root / LOCK_FILE)
    yours = set(read_toml(root / LOCAL_MODELS)) if (root / LOCAL_MODELS).is_file() else set()
    shipped = set(read_toml(root / "models.toml")) if (root / "models.toml").is_file() else set()
    theirs = {n: e for n, e in lock["models"].items() if n not in yours}
    local = read_lock_file(root / LOCAL_LOCK)["models"]
    lock["models"] = theirs | {n: e for n, e in local.items() if n in yours | shipped}
    return lock


def write_lock_file(path: Path, lock: dict[str, Any]) -> None:
    lock["models"] = dict(sorted(lock["models"].items()))
    write_text_atomic(path, json.dumps(lock, indent=2, ensure_ascii=False) + "\n")


@contextmanager
def lock_file_held(root: Path) -> Generator[Path]:
    """local/models.lock, held from a read to its write by a lock on local/models.lock.lock,
    so two writers that end at once both keep their records."""
    from filelock import FileLock

    path = root / LOCAL_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(f"{path.name}.lock")):
        yield path


def write_if_unchanged(root: Path, name: str, read: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Record `entry`, a change to `read` after a long hash, only if the lock still holds
    `read`: a fetch may have recorded another file meanwhile. False when it didn't write."""
    with lock_file_held(root) as local:
        if read_lock(root)["models"].get(name) != read:
            return False
        written = read_lock_file(local)
        written["models"][name] = entry
        write_lock_file(local, written)
    return True


def write_lock_entry(root: Path, name: str, entry: dict[str, Any]) -> None:
    """Record `entry` in local/models.lock, for a shipped model as for yours,
    so no fetch changes a tracked file."""
    with lock_file_held(root) as path:
        lock = read_lock_file(path)
        lock["models"][name] = entry
        write_lock_file(path, lock)


def moved_pin(entry: dict[str, Any], model: ModelEntry) -> str | None:
    """The first pin in which a lock entry differs from the model's entry in models.toml
    (or local/models.toml), or None when they agree."""
    keys = ["route", "repo", "revision", "tokenizer_repo", "tokenizer_revision", "weights_sha256"]
    if model.route == "gguf":
        keys.append("file")
    return next((key for key in keys if entry.get(key) != getattr(model, key)), None)


def lock_entry(root: Path, model: ModelEntry) -> dict[str, Any]:
    """The lock entry for `model`; an error if it's missing or was fetched from other settings."""
    entry = read_lock(root)["models"].get(model.name)
    if entry is None:
        raise NotFetched(model.name)
    toml, lock = model_files(root, model.name)
    if key := moved_pin(entry, model):
        raise ConfigError(
            f"{lock} has {model.name!r} with {key} = {written(entry.get(key))}, but {toml} "
            f"says {key} = {written(getattr(model, key))}. {fetch_hint(model.name)}"
        )
    recommended = entry.get("recommended")
    if recommended is not None and not (
        isinstance(recommended, dict) and isinstance(recommended.get("values"), dict)
    ):  # a hand-edited lock: refused here, not met later by a read that blames the log
        raise ConfigError(
            f"{lock}'s recommended settings for {model.name!r} aren't a table of values. "
            f"{fetch_hint(model.name)}"
        )
    if "gguf" in entry and not isinstance(entry["gguf"], dict):
        raise ConfigError(
            f"{lock}'s entry for {model.name!r} has a broken gguf. {fetch_hint(model.name)}"
        )
    if earlier_records(entry) is None:
        raise ConfigError(broken_earlier(lock, model.name))
    if model.route == "gguf" and entry.get("gguf", {}).get("sha256") != model.sha256:
        raise ConfigError(
            f"{lock} has {model.name!r} with a different sha256 than {toml}. "
            f"{fetch_hint(model.name)}"
        )
    return entry


def broken_earlier(lock: str, name: str) -> str:
    """The refusal of an entry whose `earlier` list a hand edit broke. A fetch would write
    the entry again without it, so the files it names would be listed nowhere."""
    return (
        f"{lock}'s entry for {name!r} has a broken earlier list. Fix the list, or remove its "
        "earlier key: calls made on the files it lists then replay on the current file."
    )


def refuse_broken_earlier(root: Path, name: str) -> None:
    """A fetch's first check, which setup makes before its question: `name`'s entry in
    local/models.lock has an `earlier` list a fetch can keep."""
    local = read_lock_file(root / LOCAL_LOCK)["models"].get(name)
    if isinstance(local, dict) and earlier_records(local) is None:
        raise ConfigError(broken_earlier(LOCAL_LOCK.as_posix(), name))


def earlier_records(entry: dict[str, Any]) -> list[dict[str, Any]] | None:
    """An entry's earlier files, each the `gguf`, `llama_cpp` and `converter` records of a
    file a fetch replaced and kept: [] when it has none, None when the list isn't one a
    fetch writes (a hand edit)."""
    earlier = entry.get("earlier", [])
    if not isinstance(earlier, list):
        return None
    for record in earlier:
        gguf = record.get("gguf") if isinstance(record, dict) else None
        if not (
            isinstance(gguf, dict)
            and isinstance(gguf.get("path"), str)
            and type(gguf.get("size")) is int  # not a bool
            and type(gguf.get("mtime_ns")) is int
            and SHA256_RE.fullmatch(str(gguf.get("sha256")))
            and all(isinstance(record.get(k, {}), dict) for k in ("llama_cpp", "converter"))
        ):
            return None
    return earlier


def file_matches(path: Path, gguf: dict[str, Any]) -> bool:
    """A start's check of a file against its gguf record: there, at its size, and at its
    time or else, hashed, at its sha256."""
    return file_mismatch(path, gguf) is None


def file_mismatch(path: Path, gguf: dict[str, Any]) -> str | None:
    """Why a file fails a start's check against its local/models.lock record, as the end of
    a sentence about it ("is gone"), or None when it passes."""
    return file_check(path, gguf)[0]


def file_check(path: Path, gguf: dict[str, Any]) -> tuple[str | None, int | None]:
    """file_mismatch's answer, and the file's time when it was hashed and matched, else
    None. The time is the hashed file's, read from the same open file, if a fetch renames
    another into its place."""
    if not path.is_file():
        return "is gone", None
    with path.open("rb") as f:
        stat = os.fstat(f.fileno())
        if stat.st_size != gguf["size"]:
            return f"has another size than its record in {LOCAL_LOCK.as_posix()}", None
        if stat.st_mtime_ns == gguf["mtime_ns"]:
            return None, None
        if sha256_file(f) == gguf["sha256"]:
            return None, stat.st_mtime_ns
    return f"doesn't match its sha256 in {LOCAL_LOCK.as_posix()}", None


def on_earlier_file(
    root: Path, entry: dict[str, Any], sha256: str | None
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[str, str] | None]:
    """For `clarity replay` of a call made on the file with `sha256`: when that is one of
    the entry's earlier files and it passes a start's check, the entry with that file's
    records in place of the current file's, its gguf record, and None. A changed time whose
    bytes match is recorded in local/models.lock. Otherwise the entry as it is, None, and
    for a listed file that failed the check, its path and why (file_mismatch()). Two
    copies of a file can be listed: the first that passes is taken, else the first's why
    is given."""
    if not sha256 or entry.get("gguf", {}).get("sha256") == sha256:
        return entry, None, None
    left = None
    for record in earlier_records(entry) or []:
        gguf = record["gguf"]
        if gguf["sha256"] != sha256:
            continue
        try:
            path = _in_root(root, gguf["path"])
        except ConfigError:
            left = left or (gguf["path"], "is in a home folder this computer doesn't have")
            continue
        why, mtime = file_check(path, gguf)
        if why:
            left = left or (gguf["path"], why)
            continue
        if mtime is not None:  # hashed, and it matched: its new time, unless a fetch wrote
            read = copy.deepcopy(entry)
            gguf["mtime_ns"] = mtime
            write_if_unchanged(root, entry["name"], read, entry)
        current = {k: v for k, v in entry.items() if k not in ("gguf", "llama_cpp", "converter")}
        return current | record, gguf, None
    return entry, None, left


def is_search_model(name: str) -> bool:
    return name == SEARCH_MODEL


def keep_earlier(
    root: Path, model: ModelEntry, digest: str, out: Path | None
) -> list[dict[str, Any]]:
    """The `earlier` list for a fetch of `model` whose new GGUF has sha256 `digest`, called
    before the new file takes the old one's place. When the old file (the one
    local/models.lock names) is on disk, matches its record and differs from the new one,
    its records join the list. On the convert route, where the new file goes at `out`, the
    old one is first renamed with the first 12 characters of its sha256 before `.gguf`; a
    ready-made GGUF (`out` None) stays at its own path in the Hugging Face cache. A kept
    file listed at `out`, as after a release that named its output otherwise, moves aside
    the same way. Each file is listed at its new name in local/models.lock before it is
    renamed, so a failure at the rename or after it leaves the file listed. The search
    model's file isn't kept: no call replays on it."""
    old = read_lock_file(root / LOCAL_LOCK)["models"].get(model.name)
    if not (
        isinstance(old, dict)
        and isinstance(old.get("gguf"), dict)
        and isinstance(old["gguf"].get("path"), str)
    ):
        return []
    earlier = earlier_records(old) or []  # fetch refuses a hand-broken list first
    if out is not None:  # a kept file listed where the new one goes moves aside first
        for kept in earlier:
            try:
                there = _in_root(root, kept["gguf"]["path"]) == out
            except ConfigError:  # a home folder this computer lacks: not there
                continue
            if there and file_matches(out, kept["gguf"]):
                move_aside(root, model.name, old, earlier, kept, out)
                break
    done = "converted" if model.route == "convert" else "fetched"
    gguf = old["gguf"]
    if gguf.get("sha256") == digest:
        print(f"{model.name} {done} to the same file as before.")
        return earlier
    try:
        path = weights_path(root, old)
    except ConfigError:  # a home folder this computer lacks: nothing on disk to keep
        return earlier
    if not path.is_file():
        return earlier
    if is_search_model(model.name):
        print(
            f"{model.name}, the search model, was {done} again. Its earlier file isn't kept: "
            "no call replays on it."
        )
        return []
    if not (
        SHA256_RE.fullmatch(str(gguf.get("sha256")))
        and type(gguf.get("size")) is int
        and file_matches(path, gguf)
    ):
        print(
            f"{gguf['path']} differs from its record in {LOCAL_LOCK.as_posix()}, so it isn't kept."
        )
        return earlier
    record = {"gguf": dict(gguf)}
    record |= {k: old[k] for k in ("llama_cpp", "converter") if isinstance(old.get(k), dict)}
    if out is not None and path == out:  # the new file goes here: the old one moves aside
        earlier.append(record)
        move_aside(root, model.name, old, earlier, record, out)
    else:
        stat = path.stat()
        record["gguf"].update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        # A copy listed at the same path is this file: its record goes; one elsewhere stays.
        earlier = [e for e in earlier if e["gguf"]["path"] != gguf["path"]] + [record]
    shown = record["gguf"]["path"]
    print(
        f"Kept the earlier {model.name} as {shown} ({gb(record['gguf']['size'])} GB). Delete it "
        "when you no longer need to replay its calls."
    )
    return earlier


def move_aside(
    root: Path,
    name: str,
    old: dict[str, Any],
    earlier: list[dict[str, Any]],
    record: dict[str, Any],
    out: Path,
) -> None:
    """Rename the file at `out` with the first 12 characters of its sha256 before `.gguf`.
    Its record, one of `earlier`, takes the new name, and a record already listed there (the
    same file) goes. local/models.lock lists it so before the rename, with the size and
    time the rename keeps, and as it was if the rename fails: either way the file is listed."""
    before = read_lock_file(root / LOCAL_LOCK)["models"][name]
    gguf = record["gguf"]
    path = out.with_name(f"{out.stem}.{gguf['sha256'][:12]}{out.suffix}")
    stat = out.stat()
    gguf.update(
        path=path.relative_to(root).as_posix(), size=stat.st_size, mtime_ns=stat.st_mtime_ns
    )
    earlier[:] = [e for e in earlier if e is record or e["gguf"]["path"] != gguf["path"]]
    write_lock_entry(root, name, {**old, "earlier": earlier})
    try:
        os.replace(out, path)
    except OSError:
        write_lock_entry(root, name, before)
        raise


PROFILES_NOT_CHECKED = (
    "Each profile's file and its model entry are checked here. Refusals that need the model's "
    "tokenizer or the server, such as a steering vector that doesn't fit the model, come when "
    "a conversation starts."
)


def list_profiles(root: Path) -> list[dict[str, Any]]:
    """Every profile in profiles/ and local/profiles/ (yours), each with its model, whether
    that is fetched, and what shortlist.toml and the lock say of it, in order_rows' order. A
    profile that doesn't load is listed, last, with its `error`."""
    return _profiles(root)[0]


def _profiles(root: Path) -> tuple[list[dict[str, Any]], list[Shortlisted], dict[str, ModelEntry]]:
    defaults = load_defaults(root)
    models = load_models(root)
    shortlist = read_shortlist(root, read_models(root / "models.toml"))  # shipped only
    listed = {e.model: (m, e) for m in shortlist for e in m.entries}
    out = []
    for folder, local in ((root / "profiles", False), (root / "local" / "profiles", True)):
        for path in sorted(folder.glob("*.toml"), key=lambda path: path.stem):
            entry: dict[str, Any] = {
                "name": path.stem,
                "model": None,
                "model_name": None,
                "backend": None,
                "mode": None,
                "description": None,
                "steered": False,
                "local": local,
                "fetched": False,
                "quantization": None,
                "as_released": False,
                "error": None,
                "family": None,
                "checkpoint": None,
                "weights": None,
                "thinking": None,
                "size_bytes": None,
            }
            try:
                profile = load_profile(root, path.stem, defaults)
                model = models.get(profile.model)
                if model is None:
                    raise ConfigError(
                        f"{path}: model {profile.model!r} isn't in models.toml or "
                        "local/models.toml."
                    )
                if model.route == SAFETENSORS_ROUTE and profile.backend != "transformers":
                    raise ConfigError(no_llama_cpp(path.stem, model.name))
                if profile.backend == "transformers" and (why := no_bf16_weights(model)):
                    raise ConfigError(f"Profile {path.stem}: {why}")
            except (ConfigError, OSError, UnicodeDecodeError) as e:  # as list_chats does
                out.append({**entry, "error": str(e)})
                continue
            locked = None
            try:  # in models.lock, from this entry, and its weights still on disk
                locked = lock_entry(root, model)
                if profile.backend == "transformers":
                    source_weights(root, locked)
                    fetched = True
                else:  # never hashed here
                    fetched = fetched_size(root, locked)
            except ConfigError:
                fetched = False
            out.append(
                {
                    **entry,
                    "model": model.name,
                    "model_name": model.display_name,
                    "backend": profile.backend,
                    "mode": profile.mode,
                    "description": profile.description,
                    "steered": profile.steering is not None,
                    "fetched": fetched,
                    "quantization": model.quantization,
                    "as_released": bool(model.as_released),
                    **row_facts(root, model, profile, listed.get(model.name), locked),
                }
            )
    return order_rows(out, shortlist), shortlist, models


def row_facts(
    root: Path,
    model: ModelEntry,
    profile: Profile,
    listed: tuple[Shortlisted, Entry] | None,
    locked: dict[str, Any] | None,
) -> dict[str, Any]:
    """A loaded profile's family and checkpoint (from shortlist.toml), weights, thinking
    setting and weight size in bytes. On a model the shortlist names, thinking is the
    template key's value, the profile's or else the template's default, and none with
    another repo's template; on another model, the profile's template_kwargs as written.
    Outside chat mode no template runs, so thinking is none. `locked` is the model's lock entry
    when it matches the model's entry (lock_entry), else None."""
    family = checkpoint = None
    thinking = dict(profile.template_kwargs) or None
    if listed is not None:
        shortlisted, entry = listed
        family, checkpoint, thinking = shortlisted.family, entry.checkpoint, entry.thinking
        if thinking is not None and thinking["key"] is not None:
            key = thinking["key"]
            value = profile.template_kwargs.get(key, thinking["value"])
            thinking = None if profile.template_repo else {"key": key, "value": value}
    if profile.mode != "chat":
        thinking = None
    if profile.backend == "transformers":  # it loads the official safetensors
        weights = "official weights"
        try:
            size = weight_size(root, model.name)
        except ConfigError:  # a hand-broken lock: its own error comes at the start
            size = None
    else:
        weights = gguf_weights(model)
        size = gguf_size(root, model, locked)
    return {
        "family": family,
        "checkpoint": checkpoint,
        "weights": weights,
        "thinking": thinking,
        "size_bytes": size,
    }


def gguf_size(root: Path, model: ModelEntry, locked: dict[str, Any] | None) -> int | None:
    """The GGUF's size in bytes: from the lock entry that matches the model's entry, else, for
    a shipped model, the shipped lock's, which is at the pin a fetch gets; None when neither
    gives a usable one."""
    shipped = None
    if model_files(root, model.name)[0] == "models.toml":
        shipped = read_lock_file(root / LOCK_FILE)["models"].get(model.name)
    for entry in (locked, shipped):
        gguf = entry.get("gguf") if isinstance(entry, dict) else None
        size = gguf.get("size") if isinstance(gguf, dict) else None
        if type(size) is int and size >= 0:  # not a bool
            return size
    return None


def no_bf16_weights(model: ModelEntry) -> str | None:
    """Why the Transformers backend can't load a model, from its entry: a ready-made GGUF, or
    official weights in a format it doesn't load. None when it can."""
    return no_bf16(model.name, model.route, model.quantization)


def no_bf16(name: str, route: str | None, quantization: str | None) -> str | None:
    """The one sentence for a model the Transformers backend can't load, from its entry or its
    lock entry, so /profiles, a start and the weights check say the same."""
    why = no_bf16_why(name, route, quantization)
    return None if why is None else f'{why} Set backend = "llama.cpp" in the profile.'


def no_bf16_why(name: str, route: str | None, quantization: str | None) -> str | None:
    """no_bf16's reason alone, without what to do about it; None when the backend loads it."""
    if route == "gguf":
        return (
            f'{name} is a ready-made GGUF (route = "gguf"), and the Transformers backend needs '
            "the official weights."
        )
    if quantization:
        return llama_cpp_only(name, quantization)
    return None


def llama_cpp_only(name: str, quantization: str) -> str:
    """A model whose official weights are in a format the converter keeps and Transformers
    doesn't load."""
    return (
        f"{name} runs on llama.cpp only: its official weights are {quantization}, which its "
        "converted file keeps, and the Transformers backend loads bf16 weights."
    )


def gguf_weights(model: ModelEntry) -> str:
    """What llama.cpp's GGUF holds: a named format, as released or quantized; else the
    official weights converted to bf16, or a downloaded GGUF's file name."""
    if model.quantization:
        return f"{model.quantization}, {'as released' if model.as_released else 'quantized'}"
    if model.route == "gguf" and model.file:
        return PurePosixPath(model.file).name
    return "official weights, converted to bf16"


def order_rows(rows: list[dict[str, Any]], shortlist: list[Shortlisted]) -> list[dict[str, Any]]:
    """By model: the shortlisted ones in the file's order, then your own models by name, then
    the test model. Within a shortlisted model, by checkpoint in the file's order, each
    checkpoint's Transformers rows before its llama.cpp rows and each set by name less its
    backend suffix, so twins line up; then your profiles on that model. Rows that don't
    load come last, as listed."""
    place = {}
    for rank, shortlisted in enumerate(shortlist):
        labels = list(dict.fromkeys(e.checkpoint for e in shortlisted.entries))
        for e in shortlisted.entries:
            place[e.model] = (2 if shortlisted.test else 0, rank, labels.index(e.checkpoint))

    def key(row: dict[str, Any]) -> tuple:
        *model, group = place.get(row["model"], (1, row["model"], 0))  # ranks never meet names
        if row["local"]:
            return (*model, 1, 0, False, "", row["name"])
        twin = re.sub(r"-(transformers|llamacpp)$", "", row["name"])
        return (*model, 0, group, row["backend"] != "transformers", twin, row["name"])

    loaded = [row for row in rows if row["error"] is None]
    return sorted(loaded, key=key) + [row for row in rows if row["error"] is not None]


def gb(n: int) -> str:
    """Bytes in decimal gigabytes, to one decimal: what setup and /profiles print."""
    return f"{n / 1e9:.1f}"


def marked(size_bytes: int | None, result: dict[str, Any]) -> bool:
    """Whether a row of /profiles' `result` is marked: its weights are larger than Metal's
    limit for this GPU where Clarity read it, else than this computer's memory. The one
    comparison the terminal list and the page share. Unknown on either side is never marked."""
    limit = result["gpu_limit_bytes"]
    limit = result["memory_bytes"] if limit is None else limit
    return size_bytes is not None and limit is not None and size_bytes > limit


def mark_words(result: dict[str, Any]) -> str:
    """What a marked row of /profiles' `result` is larger than, as the terminal and the page
    say it."""
    if result["gpu_limit_bytes"] is not None:
        return "larger than Metal's recommended maximum for this Mac's GPU"
    return "larger than this computer's memory"


def gpu_limit_bytes() -> int | None:
    """Metal's recommended maximum for this GPU, the figure a start's memory check uses; None
    where torch isn't installed (it isn't imported to find out) or sees no Apple GPU. Raises
    ImportError or OSError where torch is installed but won't import."""
    from clarity_chat.steer import torch_installed

    if not torch_installed():
        return None
    from clarity_chat.backends.transformers_hf import metal_limit

    return metal_limit()


def memory_bytes() -> int | None:
    """This computer's physical memory in bytes; None where os.sysconf can't say (Windows)."""
    if sys.platform == "win32":  # Windows has no os.sysconf
        return None
    pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
    return pages * size if pages > 0 and size > 0 else None  # -1 is "can't say"


def profiles_result(root: Path) -> dict[str, Any]:
    """/profiles' result: the rows; each family they're grouped under, shortlisted first,
    then your own models, then the test model; this computer's memory; and what the list
    doesn't check."""
    rows, shortlist, models = _profiles(root)
    inside = {e.model for m in shortlist for e in m.entries}
    yours = sorted({r["model"] for r in rows if r["error"] is None} - inside)

    def shown(m: Shortlisted) -> dict[str, Any]:
        entries = [e.to_json() for e in m.entries]
        return {
            "family": m.family,
            "name": m.name,
            "why": m.why,
            "shortlisted": not m.test,
            "entries": entries,
        }

    return {
        "profiles": rows,
        "families": [
            *(shown(m) for m in shortlist if not m.test),
            *(
                {
                    "family": None,
                    "name": models[name].display_name,
                    "why": None,
                    "shortlisted": False,
                    "entries": [Entry(name, None, None, None, None).to_json()],
                }
                for name in yours
            ),
            *(shown(m) for m in shortlist if m.test),
        ],
        "memory_bytes": memory_bytes(),
        **gpu_limit(),
        "not_checked": PROFILES_NOT_CHECKED,
    }


def gpu_limit() -> dict[str, Any]:
    """Metal's limit for the result, and why it's missing where torch won't import (after an
    interrupted sync, or with a wheel built for a newer macOS): then the mark compares with
    memory and the memory line says so, so a broken optional extra doesn't stop every list."""
    try:
        return {"gpu_limit_bytes": gpu_limit_bytes(), "torch_error": None}
    except (ImportError, OSError) as e:
        return {"gpu_limit_bytes": None, "torch_error": import_reason(e)}


def import_reason(e: BaseException) -> str:
    """An import error's first line of text, or its type's name when it has none. Some
    messages start with a blank line (numpy's does)."""
    lines = str(e).strip().splitlines()
    return lines[0] if lines else type(e).__name__


def official_only(name: str) -> str:
    """A safetensors-route model has no GGUF."""
    return (
        f'{name} is fetched as official weights only (route = "{SAFETENSORS_ROUTE}"), and '
        "llama.cpp needs a GGUF."
    )


def no_llama_cpp(profile: str, name: str) -> str:
    """A llama.cpp profile on a safetensors-route model."""
    return (
        f'Profile {profile}: {official_only(name)} Set backend = "transformers" in the '
        "profile, or use a model that has a GGUF."
    )


def _in_root(root: Path, text: str) -> Path:
    try:
        path = Path(text).expanduser()
    except RuntimeError:  # a hand-edited `~name/...` for a user this computer lacks
        raise ConfigError(f"{text} is in a home folder this computer doesn't have.") from None
    return path if path.is_absolute() else root / path


def weights_path(root: Path, entry: dict[str, Any]) -> Path:
    """The GGUF: under the repo (converted), or in the Hugging Face cache (downloaded),
    which models.lock writes as `~/...` or as an absolute path outside the home folder."""
    if "gguf" not in entry:
        raise ConfigError(official_only(entry["name"]))
    return _in_root(root, entry["gguf"]["path"])


def source_files(entry: dict[str, Any], lock: str) -> list[dict[str, Any]]:
    """A safetensors-route entry's `source_files`, each {file, size, sha256}: the one reader,
    so an empty or hand-broken list can't pass a check as "0 files"."""
    files = entry.get("source_files")
    usable = (
        "source_dir" in entry
        and isinstance(files, list)
        and all(
            isinstance(item, dict)
            and isinstance(item.get("file"), str)
            and not PurePosixPath(item["file"]).is_absolute()  # a path in the snapshot
            and ".." not in PurePosixPath(item["file"]).parts
            and isinstance(item.get("size"), int)
            and isinstance(item.get("sha256"), str)
            and SHA256_RE.fullmatch(item["sha256"])
            for item in files
        )
        and LOADED_WEIGHTS & {item["file"] for item in files}
    )
    if not usable:
        raise ConfigError(
            f"{lock}'s entry for {entry['name']} has no usable list of its files "
            f"(source_files). {fetch_hint(entry['name'])}"
        )
    assert isinstance(files, list)
    return files


def is_weight_file(file: str) -> bool:
    """A weight file a lock may list: a top-level .safetensors file."""
    return PurePosixPath(file).name == file and file.endswith(".safetensors")


def loaded_weights(folder: Path) -> list[str]:
    """The weight files Transformers loads from `folder`, as it picks them: model.safetensors
    when there is one, else the top-level files model.safetensors.index.json's weight_map
    names. A repository may ship the same weights twice (consolidated and sharded); the
    copy it doesn't load isn't counted. Empty when there is neither, or the index can't be
    read, since the load then fails."""
    if (folder / "model.safetensors").is_file():
        return ["model.safetensors"]
    try:
        names = json.loads(read_text(folder / "model.safetensors.index.json"))[
            "weight_map"
        ].values()
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError, AttributeError):
        return []
    return sorted({n for n in names if isinstance(n, str) and is_weight_file(n)})


def weight_files(entry: dict[str, Any], lock: str, name: str) -> list[dict[str, Any]] | None:
    """An entry's weight files, each {file, size} and its sha256 where the fetch recorded
    one: a convert fetch's `weight_files`, or model.safetensors in a safetensors fetch's
    `source_files`. None when it lists neither, and for a sharded download, whose index the
    lock hashes but doesn't list. A hand-broken list is refused, as source_files refuses
    one."""
    if "weight_files" not in entry:
        if "source_files" not in entry:
            return None
        single = [item for item in source_files(entry, lock) if item["file"] == "model.safetensors"]
        return single or None
    files = entry["weight_files"]
    if not isinstance(files, list) or not all(
        isinstance(item, dict)
        and isinstance(item.get("file"), str)
        and is_weight_file(item["file"])
        and type(item.get("size")) is int  # not a bool
        and item["size"] >= 0
        and ("sha256" not in item or SHA256_RE.fullmatch(str(item["sha256"])))
        for item in files
    ):
        raise ConfigError(
            f"{lock}'s entry for {name} has no usable list of its weight files "
            f"(weight_files). {fetch_hint(name)}"
        )
    return files


def weight_size(root: Path, name: str) -> int | None:
    """A model's weight files' total size in bytes: from the lock where it lists them (the
    entry read_lock gives, then the shipped lock's for a shipped model, which is at the pin
    a fetch gets), else from the folder its entry names on disk, else None."""
    entry = read_lock(root)["models"].get(name)
    toml, lock = model_files(root, name)
    shipped = (
        read_lock_file(root / LOCK_FILE)["models"].get(name) if toml == "models.toml" else None
    )
    for each, path in ((entry, lock), (shipped, LOCK_FILE)):
        if each is not None and (files := weight_files(each, path, name)) is not None:
            return sum(item["size"] for item in files) or None
    if entry is None or "source_dir" not in entry:
        return None
    return folder_weight_size(_in_root(root, entry["source_dir"]))


def folder_weight_size(folder: Path) -> int | None:
    """The total size in bytes of the weight files a Transformers start loads from `folder`
    (loaded_weights), or None for none: weight_size's last source."""
    return (
        sum((folder / n).stat().st_size for n in loaded_weights(folder) if (folder / n).is_file())
        or None
    )


def listed_weights(root: Path, entry: dict[str, Any]) -> tuple[list[dict[str, Any]], str] | None:
    """A convert-route entry's weight files and the lock that lists them, for a start and
    `clarity verify`: the entry's own `weight_files`, or the shipped lock's at the same
    route, repository and revision, which names the same files. The first that hashes every
    file, else the first there is; None when neither lists them, as for an entry fetched
    before Clarity recorded them."""
    name = entry["name"]
    toml, lock = model_files(root, name)
    found = []
    if "weight_files" in entry:
        found.append((weight_files(entry, lock, name) or [], lock))
    shipped = (
        read_lock_file(root / LOCK_FILE)["models"].get(name) if toml == "models.toml" else None
    )
    pins = ("route", "repo", "revision")
    if shipped and "weight_files" in shipped and all(shipped.get(k) == entry.get(k) for k in pins):
        found.append((weight_files(shipped, LOCK_FILE, name) or [], LOCK_FILE))
    for files, where in found:
        if all("sha256" in item for item in files):
            return files, where
    return found[0] if found else None


def check_sizes(folder: Path, files: list[dict[str, Any]], lock: str, name: str) -> None:
    """Each listed file is in `folder` at its recorded size: a start's check. Nothing is
    hashed; `clarity verify` re-hashes."""
    for item in files:
        file = folder / item["file"]
        if not file.is_file():
            raise NotFetched(name, file)
        if (size := file.stat().st_size) != item["size"]:
            raise ConfigError(
                f"{file} changed since it was fetched: it has {size:,} bytes, and {lock} "
                f"says {item['size']:,}. {fetch_hint(name)}"
            )


def source_weights(root: Path, entry: dict[str, Any]) -> Path:
    """The official weights, for the Transformers backend: the folder a converted GGUF came
    from, or the safetensors route's download, where each listed file must be there at its
    recorded size, and a converted model's folder loads no weight file its list doesn't
    name. Nothing is hashed here; `clarity verify` re-hashes."""
    name = entry["name"]
    if entry.get("route") == SAFETENSORS_ROUTE:
        lock = model_files(root, name)[1]
        files = source_files(entry, lock)  # first: it refuses an entry with no source_dir
        path = _in_root(root, entry["source_dir"])
        check_sizes(path, files, lock, name)
        return path
    if why := no_bf16(name, entry.get("route"), entry.get("gguf", {}).get("quantization")):
        raise ConfigError(why)
    if "source_dir" not in entry:
        raise ConfigError(
            f"{model_files(root, name)[1]} doesn't say where {name}'s official weights are. "
            f"{fetch_hint(name)}"
        )
    path = _in_root(root, entry["source_dir"])
    if not (path / "config.json").is_file():
        raise NotFetched(name, path / "config.json")
    if (listed := listed_weights(root, entry)) is not None:
        files, lock = listed
        check_sizes(path, files, lock, name)
        names = sorted(item["file"] for item in files)
        if (loads := sorted(loaded_weights(path))) != names:
            raise ConfigError(
                f"{path} changed since it was fetched: Transformers would load "
                f"{', '.join(loads) or 'no weight file'}, and {lock} lists "
                f"{', '.join(names) or 'none'}. {fetch_hint(name)}"
            )
    return path


def check_size(root: Path, entry: dict[str, Any], path: Path) -> None:
    """Refuse a GGUF of another size than the lock's: only a fetch mends it."""
    size, name = path.stat().st_size, entry["name"]
    if size != entry["gguf"]["size"]:
        raise ConfigError(
            f"{path} changed since it was fetched: it has {size:,} bytes, and "
            f"{model_files(root, name)[1]} says {entry['gguf']['size']:,}. {fetch_hint(name)}"
        )


def check_weights_quick(root: Path, entry: dict[str, Any]) -> Path:
    """Size and modified time against models.lock (a full re-hash is `clarity verify`)."""
    path = weights_path(root, entry)
    if not path.is_file():
        raise NotFetched(entry["name"], path)
    check_size(root, entry, path)
    if path.stat().st_mtime_ns != entry["gguf"]["mtime_ns"]:
        raise ConfigError(
            f"{path} changed since it was fetched (its modified time differs from "
            f"{model_files(root, entry['name'])[1]}). {run_hint('verify ' + entry['name'])}"
        )
    return path


def fetched_size(root: Path, entry: dict[str, Any]) -> bool:
    """The listing's and setup's check: the GGUF is there at its fetched size. A changed
    time alone still counts as fetched; a start checks it again."""
    path = weights_path(root, entry)
    return path.is_file() and path.stat().st_size == entry["gguf"]["size"]


def recheck_weights(
    root: Path,
    entry: dict[str, Any],
    whose: str,
    before_hash: Callable[[], None] | None = None,
) -> tuple[Path, str | None]:
    """check_weights_quick for a start: a file of the fetched size whose
    modified time changed is hashed, as `clarity verify` does, and if its bytes match, the
    new time is recorded. Returns the GGUF and the line that says so, or None.
    `before_hash` is called just before a hash, which takes a while on a large file."""
    path, name = weights_path(root, entry), entry["name"]
    if not path.is_file():
        raise NotFetched(name, path)
    lock = model_files(root, name)[1]
    check_size(root, entry, path)
    if path.stat().st_mtime_ns == entry["gguf"]["mtime_ns"]:
        return path, None
    if before_hash:
        before_hash()
    if not verify_gguf(root, entry, lock)[0]:
        raise ConfigError(
            f"{path} changed since it was fetched: its sha256 isn't the one in {lock}. "
            f"{fetch_hint(name)}"
        )
    return path, (
        f"{whose} modified time changed since it was fetched; its bytes still match, so the "
        "new time is recorded in local/models.lock."
    )


def verify(root: Path, name: str) -> tuple[bool, str]:
    entry = read_lock(root)["models"].get(name)
    lock = model_files(root, name)[1]
    if entry is None:
        return False, f"{name}: not in {lock}"
    if entry.get("route") == SAFETENSORS_ROUTE:
        return verify_files(root, entry, lock)
    ok, said = verify_gguf(root, entry, lock)
    if not ok or "source_dir" not in entry:
        return ok, said
    try:
        listed = listed_weights(root, entry)
    except ConfigError as e:  # a hand-broken lock: this model fails, and the next is checked
        return False, f"{said}, but {e}"
    try:
        folder = _in_root(root, entry["source_dir"])
    except ConfigError as e:
        return False, f"{said}, but its weights' folder {e}"
    if listed is None:
        return ok, said
    files, where = listed
    if not all("sha256" in item for item in files):
        return True, (
            f"{said}; {where} has no sha256 for its {len(files)} weight files, so they weren't "
            "checked: fetching it again records them."
        )
    for item in files:
        path = folder / item["file"]
        if not path.is_file():
            return False, f"{said}, but its weight file {path} is missing"
        if (digest := sha256_file(path)) != item["sha256"]:
            return False, f"{name}: {item['file']} sha256 {digest} != {where} {item['sha256']}"
    return True, f"{said}, and for its {len(files)} weight files in {folder}"


def verify_earlier(root: Path, name: str) -> list[tuple[bool, str]]:
    """`verify` of a model's earlier files: each one on disk hashed against its record, and
    a new size and time recorded when its bytes match. A line each."""
    entry = read_lock(root)["models"].get(name)
    if entry is None:
        return []
    lock = model_files(root, name)[1]
    earlier = earlier_records(entry)
    if earlier is None:
        return [(False, f"{name}: {broken_earlier(lock, name)}")]
    lines, changed, read = [], False, copy.deepcopy(entry)
    for record in earlier:
        gguf = record["gguf"]
        try:
            path = _in_root(root, gguf["path"])
        except ConfigError as e:
            lines.append((False, f"{name}: earlier file {gguf['path']}: {e}"))
            continue
        if not path.is_file():  # deleted: nothing to hash
            continue
        with path.open("rb") as f:  # the size and time are the hashed file's
            digest, stat = sha256_file(f), os.fstat(f.fileno())
        if digest != gguf["sha256"]:
            lines.append(
                (
                    False,
                    f"{name}: earlier file {path.name} sha256 {digest} != {lock} {gguf['sha256']}",
                )
            )
            continue
        if (stat.st_size, stat.st_mtime_ns) != (gguf["size"], gguf["mtime_ns"]):
            gguf.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            changed = True
        lines.append((True, f"{name}: earlier file {path.name} matches its sha256."))
    if changed and not write_if_unchanged(root, name, read, entry):
        lines.append(
            (
                False,
                f"{name}: its entry in local/models.lock changed while its earlier files were "
                "hashed, so nothing was recorded. Run verify again.",
            )
        )
    return lines


def verify_gguf(root: Path, entry: dict[str, Any], lock: str) -> tuple[bool, str]:
    """`verify` of an entry's GGUF: re-hashed, and a new size and time recorded when its
    bytes match. A llama.cpp start's recheck too, which reads no other file."""
    name = entry["name"]
    path = weights_path(root, entry)
    if not path.is_file():
        return False, f"{name}: {path} is missing"
    with path.open("rb") as f:  # the size and time are the hashed file's, if a fetch renames
        digest, stat = sha256_file(f), os.fstat(f.fileno())  # another into its place
    if digest != entry["gguf"]["sha256"]:
        return False, f"{name}: sha256 {digest} != {lock} {entry['gguf']['sha256']}"
    if (stat.st_size, stat.st_mtime_ns) != (entry["gguf"]["size"], entry["gguf"]["mtime_ns"]):
        # The bytes are the same (say, after a copy or `touch`): record the new time, so
        # the quick check at server start passes again. Only on the entry that was hashed:
        # a fetch may have recorded another file meanwhile.
        read = copy.deepcopy(entry)
        entry["gguf"].update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if not write_if_unchanged(root, name, read, entry):
            return False, (
                f"{name}: its entry in local/models.lock changed while its file was "
                "hashed, so nothing was recorded. Run verify again."
            )
        return True, f"{name}: sha256 matches ({digest[:16]}…); size and time updated"
    return True, f"{name}: sha256 matches ({digest[:16]}…)"


def verify_files(root: Path, entry: dict[str, Any], lock: str) -> tuple[bool, str]:
    """`verify` of a safetensors-route entry: each listed file re-hashed."""
    name = entry["name"]
    try:
        files = source_files(entry, lock)
    except ConfigError as e:
        return False, f"{name}: {e}"
    folder = _in_root(root, entry["source_dir"])
    for item in files:
        path = folder / item["file"]
        if not path.is_file():
            return False, f"{name}: {path} is missing"
        if (digest := sha256_file(path)) != item["sha256"]:
            return False, f"{name}: {item['file']} sha256 {digest} != {lock} {item['sha256']}"
    return True, f"{name}: sha256 matches for {len(files)} files in {folder}"


def gated_refusal(repo: str) -> str:
    """What to do when Hugging Face refuses a gated repo. Clarity handles no token: the
    Hugging Face library reads the one `hf auth login` saved, or HF_TOKEN."""
    return (
        f"{repo} is gated: Hugging Face gives its files only to accounts with access. "
        f"Accept its licence at https://huggingface.co/{repo} and wait until access is "
        "granted. Then run `uv run hf auth login` (again, if your login has expired), and fetch "
        "again."
    )


def _download(repo: str, revision: str, patterns: list[str], skip: list[str] | None = None) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    try:
        with closed_bars() as bar:
            return Path(
                snapshot_download(
                    repo,
                    revision=revision,
                    allow_patterns=patterns,
                    ignore_patterns=skip,
                    tqdm_class=bar,
                )
            )
    except GatedRepoError as e:
        raise ConfigError(gated_refusal(repo)) from e


@contextmanager
def closed_bars() -> Generator[type[Any]]:
    """A progress-bar class for snapshot_download that closes its bars when the download
    returns. huggingface_hub leaves its byte bars open for Python to close later, so their
    last lines ("Download complete", "Reconstruction complete") would come after whatever
    was printed next, even after setup's last line. A bar that moved no bytes (every file
    already cached) is cleared rather than left. Bars left close top first, in their
    order; bars cleared close bottom first, since tqdm returns the cursor to the line's
    start only when it clears the top one."""
    from huggingface_hub.utils import tqdm

    opened: list[tqdm] = []

    class Bar(tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

    try:
        yield Bar
    finally:
        cleared = [bar for bar in opened if not bar.n]
        for bar in cleared:
            bar.leave = False
        for bar in [*(bar for bar in opened if bar.n), *reversed(cleared)]:
            bar.close()


def fetch(root: Path, model: ModelEntry, server: ServerConfig) -> dict[str, Any]:
    refuse_broken_earlier(root, model.name)  # before any download
    if model.route == "convert":
        with one_fetch_of(root, model):
            return fetch_convert(root, model, server)
    if model.route == SAFETENSORS_ROUTE:
        return fetch_safetensors(root, model)
    return fetch_gguf(root, model)


@contextmanager
def one_fetch_of(root: Path, model: ModelEntry) -> Generator[None]:
    """Hold the model's lock, `models/NAME/fetch.lock`, or stop at once if another fetch
    holds it: two conversions of one model share its outfile, versions file and convert.log.
    The system frees the lock however the fetch ends."""
    from filelock import FileLock, Timeout

    folder = root / "models" / model.name
    folder.mkdir(parents=True, exist_ok=True)
    try:
        held = FileLock(folder / "fetch.lock").acquire(blocking=False)
    except Timeout:
        raise ConfigError(
            f"Another fetch of {model.name} is running; wait for it to finish."
        ) from None
    with held:
        yield


def _download_file(repo: str, revision: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        return Path(hf_hub_download(repo, filename, revision=revision))
    except GatedRepoError as e:
        raise ConfigError(gated_refusal(repo)) from e


def fetch_gguf(root: Path, model: ModelEntry) -> dict[str, Any]:
    """Download a ready-made GGUF at its pinned commit and check its sha256 against
    models.toml. It stays in the Hugging Face cache. The tokenizer, chat template and
    recommended settings come from `tokenizer_repo` at its commit (the source model); the
    echo check on the first call shows whether that tokenizer matches the GGUF."""
    assert model.file is not None and model.sha256 is not None
    print(f"Downloading {model.repo}@{model.revision[:12]} {model.file} …", flush=True)
    path = _download_file(model.repo, model.revision, model.file)
    print(f"Hashing {path.name} …", flush=True)
    digest = sha256_file(path)
    if digest != model.sha256:
        raise ConfigError(  # a fetch writes local/models.lock alone
            f"{model.repo}/{model.file} at {model.revision[:12]} has sha256 {digest}, but "
            f"{model_files(root, model.name)[0]} says {model.sha256}. "
            "Not recorded in local/models.lock."
        )
    print(f"Downloading tokenizer {model.tokenizer_repo}@{model.tokenizer_revision[:12]} …")
    tokenizer = _download(
        model.tokenizer_repo,
        model.tokenizer_revision,
        [*TOKENIZER_FILES, "generation_config.json"],
    )
    earlier = keep_earlier(root, model, digest, None)
    stat = path.stat()
    entry = {
        "name": model.name,
        "route": model.route,
        "repo": model.repo,
        "revision": model.revision,
        "file": model.file,
        "tokenizer_repo": model.tokenizer_repo,
        "tokenizer_revision": model.tokenizer_revision,
        "tokenizer_dir": portable_path(str(tokenizer), root),
        "gguf": {
            # The snapshot path, not the blob it links to: llama.cpp sees the file's name.
            "path": portable_path(str(path), root, resolve=False),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": digest,
        },
        "recommended": recommended_settings(
            tokenizer, model.tokenizer_repo, model.tokenizer_revision
        ),
        **({"earlier": earlier} if earlier else {}),
        "fetched_at": now_utc(),
    }
    write_lock_entry(root, model.name, entry)
    return entry


def _download_tokenizer(model: ModelEntry, source: Path) -> Path:
    """The tokenizer's folder: `source`, unless it's from another repo or commit."""
    if (model.tokenizer_repo, model.tokenizer_revision) == (model.repo, model.revision):
        return source
    print(f"Downloading tokenizer {model.tokenizer_repo}@{model.tokenizer_revision[:12]} …")
    return _download(model.tokenizer_repo, model.tokenizer_revision, TOKENIZER_FILES)


def fetch_safetensors(root: Path, model: ModelEntry) -> dict[str, Any]:
    """Download `repo` at `revision` as it is, for the Transformers backend: no GGUF, no
    pickle. Each file it downloads from `repo` is hashed and recorded, and checked against
    the shipped models.lock's entry for the same route, repo and commit."""
    print(f"Downloading {model.repo}@{model.revision[:12]} …", flush=True)
    source = _download(model.repo, model.revision, SOURCE_PATTERNS)
    from huggingface_hub.utils import filter_repo_objects

    found = sorted(p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file())
    names = list(filter_repo_objects(found, allow_patterns=SOURCE_PATTERNS))
    if not LOADED_WEIGHTS & set(names):
        raise ConfigError(
            f"{model.repo} at {model.revision[:12]} has no model.safetensors or "
            "model.safetensors.index.json, which the Transformers backend loads; the "
            f"{SAFETENSORS_ROUTE} route fetches no pickle (.bin or .pt). Not recorded in "
            "local/models.lock."
        )
    print(f"Hashing {len(names)} files …", flush=True)
    files = [
        {"file": n, "size": (source / n).stat().st_size, "sha256": sha256_file(source / n)}
        for n in names
    ]
    shipped = read_lock_file(root / LOCK_FILE)["models"].get(model.name)
    pins = (model.route, model.repo, model.revision)
    if shipped and (shipped.get("route"), shipped.get("repo"), shipped.get("revision")) == pins:
        ours = {item["file"]: item["sha256"] for item in files}
        for item in source_files(shipped, LOCK_FILE):
            if (digest := ours.get(item["file"])) != item["sha256"]:
                found_as = "is missing" if digest is None else f"has sha256 {digest}"
                raise ConfigError(  # a fetch writes local/models.lock alone
                    f"{model.repo}/{item['file']} at {model.revision[:12]} {found_as}, but "
                    f"{LOCK_FILE} says {item['sha256']}. Not recorded in local/models.lock."
                )
    tokenizer = _download_tokenizer(model, source)
    entry = {
        "name": model.name,
        "route": model.route,
        "repo": model.repo,
        "revision": model.revision,
        "tokenizer_repo": model.tokenizer_repo,
        "tokenizer_revision": model.tokenizer_revision,
        "source_dir": portable_path(str(source), root),
        "tokenizer_dir": portable_path(str(tokenizer), root),
        "source_files": files,
        "recommended": recommended_settings(source, model.repo, model.revision),
        "fetched_at": now_utc(),
    }
    write_lock_entry(root, model.name, entry)
    return entry


def converter_commands(root: Path) -> list[list[str]]:
    """A conversion's three commands: make the converter's environment, install its
    requirements, and run its Python. `uv run --with-requirements` doesn't check a file's
    hashes, so Clarity makes the environment itself: a fresh venv,
    with nothing from Clarity's project or uv's config files (--no-project, --no-config), on
    a Python uv installed itself, which it downloads if it has none (--managed-python: conda's,
    Homebrew's or the system's could be upgraded or removed under it),
    then converter-requirements.txt installed with every file's sha256 checked, wheels only
    (--no-build). uv's environment variables still apply, except UV_PYTHON_PREFERENCE,
    which can't be used with --managed-python (uv 0.11.19 refuses the two together): an
    index they name (UV_DEFAULT_INDEX, say) is used, and the hashes cover what it serves. The
    first-index strategy is set so UV_INDEX_STRATEGY can't merge indexes. -I keeps the
    working folder and PYTHON* variables out of the converter. The uv is the one running
    Clarity (uv sets UV for what it runs), as for setup: install.sh's PATH doesn't hold
    ~/.local/bin."""
    env = root / CONVERTER_ENV
    uv = os.environ.get("UV") or "uv"
    python = env / "Scripts" / "python.exe" if os.name == "nt" else env / "bin" / "python"
    return [
        [
            uv,
            "venv",
            "--clear",
            "--no-project",
            "--no-config",
            "--managed-python",
            "--python",
            CONVERTER_PYTHON,
            str(env),
        ],
        [
            uv,
            "pip",
            "install",
            "--no-config",
            "--require-hashes",
            "--no-build",  # an sdist's build backend would come unhashed from the index
            "--index-strategy",
            "first-index",
            "--python",
            str(env),
            "-r",
            str(CONVERTER_REQUIREMENTS),
        ],
        [str(python), "-I"],
    ]


def _logged(command: list[str], log: TextIO, env: dict[str, str] | None = None) -> int:
    """Run `command` with no terminal input, its output written to `log`; its exit code."""
    try:
        proc = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
    except OSError as error:  # uv not on PATH, or the environment's python unrunnable
        raise ConfigError(
            f"Couldn't run {command[0]}: {error.strerror or error}. The converter's "
            f"environment, {CONVERTER_ENV}, is safe to delete: the next fetch makes it again."
        ) from error
    assert proc.stdout is not None
    for line in proc.stdout:
        log.write(line)
    return proc.wait()


def _make_converter_environment(
    root: Path, commands: list[list[str]], python: Path, log: TextIO, log_path: Path
) -> str:
    """Make the converter's environment unless it was made by these commands from this
    converter-requirements.txt: a marker in it holds the sha256 of both, written only after
    the install succeeds, so a failed or interrupted one, or one made with other flags, is
    made again next time. So is one whose python is gone: it's a link to the one uv chose.
    Returns the requirements file's sha256 as checked here, for the lock: a file changed
    during the conversion isn't the one the environment holds."""
    marker = root / CONVERTER_ENV / CONVERTER_MARKER
    made_by = {"commands": commands, "requirements": sha256_file(CONVERTER_REQUIREMENTS)}
    digest = hashlib.sha256(json.dumps(made_by).encode("utf-8")).hexdigest()
    if marker.is_file() and read_text(marker).strip() == digest and python.is_file():
        return made_by["requirements"]
    print(
        f"Making the converter's environment in {CONVERTER_ENV}: Python {CONVERTER_PYTHON} and "
        f"the packages {portable_path(str(CONVERTER_REQUIREMENTS), root)} pins, each checked "
        "by its sha256 …",
        flush=True,
    )
    for command in commands:
        env = None
        if command[1] == "venv":
            env = {k: v for k, v in os.environ.items() if k != "UV_PYTHON_PREFERENCE"}
        if _logged(command, log, env=env) != 0:
            raise ConfigError(
                f"Making the converter's environment failed; see {log_path}. If it says "
                '"Hash mismatch", a package file differs from the one '
                f"{CONVERTER_REQUIREMENTS.name} pins, and it wasn't installed."
            )
    marker.write_text(digest + "\n", encoding="utf-8")
    return made_by["requirements"]


def hashed_weights(root: Path, model: ModelEntry, source: Path) -> list[dict[str, Any]]:
    """Each weight file Transformers loads from a convert fetch's download, by name, size
    and sha256, checked against the shipped models.lock's entry for the same route,
    repository and revision before the converter loads them, as fetch_safetensors checks
    its files. Where the shipped list hashes every file, the download loads those files
    alone. A shipped list without hashes is compared with nothing."""
    names = [n for n in loaded_weights(source) if (source / n).is_file()]
    if names:
        print(f"Hashing {len(names)} weight files …", flush=True)
    files = [
        {"file": n, "size": (source / n).stat().st_size, "sha256": sha256_file(source / n)}
        for n in names
    ]
    shipped = read_lock_file(root / LOCK_FILE)["models"].get(model.name)
    pins = (model.route, model.repo, model.revision)
    if shipped and (shipped.get("route"), shipped.get("repo"), shipped.get("revision")) == pins:
        ours = {item["file"]: item["sha256"] for item in files}
        theirs = weight_files(shipped, LOCK_FILE, model.name) or []
        for item in theirs:
            if "sha256" in item and (digest := ours.get(item["file"])) != item["sha256"]:
                found_as = "is missing" if digest is None else f"has sha256 {digest}"
                raise ConfigError(  # a fetch writes local/models.lock alone
                    f"{model.repo}/{item['file']} at {model.revision[:12]} {found_as}, but "
                    f"{LOCK_FILE} says {item['sha256']}. Not converted or recorded in "
                    "local/models.lock."
                )
        named = [item["file"] for item in theirs]
        if theirs and all("sha256" in item for item in theirs) and set(names) != set(named):
            raise ConfigError(
                f"{model.repo} at {model.revision[:12]} would load {', '.join(names)}, but "
                f"{LOCK_FILE} lists {', '.join(named)}. Not converted or recorded in "
                "local/models.lock."
            )
    return files


def source_lists(model: ModelEntry) -> tuple[list[str], list[str]]:
    """The allow and skip lists of a convert-route download: SOURCE_PATTERNS and the entry's
    `weights`, without SOURCE_SKIPPED. link_source takes the same two, so the converter
    reads exactly what was downloaded."""
    weights = [] if model.weights is None else [model.weights]
    return [*SOURCE_PATTERNS, *weights], SOURCE_SKIPPED


def _not_a_link(path: Path, folder: Path, model: ModelEntry, stop: str) -> ConfigError:
    return ConfigError(
        f"{path} isn't a link fetch made, so fetch won't delete it to link {model.name}'s "
        f"files again. Move it out of {folder}. {stop}"
    )


def _delete_links(folder: Path, model: ModelEntry, stop: str) -> None:
    """Delete a links folder one entry at a time: its links, .DS_Store, then its emptied
    folders. A file fetch didn't make stops the fetch and stays, even one put there while
    the links are deleted."""
    try:
        for top, folders, files in os.walk(folder, topdown=False):
            for name in [*folders, *files]:
                path = Path(top, name)
                if path.is_symlink() or (name in files and name == ".DS_Store"):
                    os.unlink(path)
                elif name in files:
                    raise _not_a_link(path, folder, model, stop)
                else:
                    os.rmdir(path)
        os.rmdir(folder)
    except OSError as e:
        raise ConfigError(
            f"Clarity couldn't delete the links an earlier fetch made in {folder}: "
            f"{e.strerror or e}. Delete that folder, then fetch again. {stop}"
        ) from e


def link_source(root: Path, model: ModelEntry, source: Path, folder: Path) -> Path:
    """`folder`, holding an absolute link to each file in `source` that source_lists
    selects. The snapshot folder is shared, and the converter reads more than it needs from
    its model folder: a README.md another tool downloaded there puts its front matter in the
    GGUF. An earlier fetch's links are deleted first, one at a time: only links (and
    Finder's .DS_Store) go. A link the system refuses stops the fetch."""
    from huggingface_hub.utils import filter_repo_objects

    stop = "Not converted or recorded in local/models.lock."
    patterns, skipped = source_lists(model)
    found = sorted(p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file())
    names = list(filter_repo_objects(found, allow_patterns=patterns, ignore_patterns=skipped))
    if folder.is_symlink() or folder.exists():
        if folder.is_symlink() or not folder.is_dir():
            raise ConfigError(f"{folder} isn't a folder fetch made. Move it. {stop}")
        _delete_links(folder, model, stop)
    print(f"Linking {len(names)} downloaded files into {folder.relative_to(root)} …", flush=True)
    for name in names:
        try:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source.absolute() / name, folder / name)
        except OSError as e:
            raise ConfigError(
                f"Clarity couldn't link {folder / name} to {source / name}: {e.strerror or e}. "
                f"The converter is given only those links. {stop}"
            ) from e
    return folder


# Variables the converter runs without. Set for another tool, either lets a model file's
# pickle run with no repo code: TRUST_REMOTE_CODE lets transformers' own loaders unpickle
# Transformer-XL's vocabulary and corpus, REALM's block records, and RAG's passages and
# index metadata (for its legacy index, at any path the config's index_path names), and
# TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD makes a torch.load that doesn't say weights_only
# unpickle in full. At the pinned packages a fetch of a shipped model reaches none of
# these loads; a later pin might.
CONVERTER_ENV_REMOVED = ("TRUST_REMOTE_CODE", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
# Set at all, even empty, it makes the converter write the file with the gguf package its
# environment installed, not the one at the pinned commit. A fetch stops on it, and the
# converter never gets it.
CONVERTER_ENV_REFUSED = "NO_LOCAL_GGUF"


def fetch_convert(root: Path, model: ModelEntry, server: ServerConfig) -> dict[str, Any]:
    checkout = git_state(server.llama_cpp_dir)
    if checkout.get("commit") is None:
        raise ConfigError(
            f"{server.llama_cpp_dir} has no commit git can read ({checkout.get('error')}), so "
            "Clarity can't check it against the commit server.toml pins, "
            f"{server.llama_cpp_commit}. Check out that commit there and rebuild."
        )
    if checkout.get("commit") != server.llama_cpp_commit:
        raise ConfigError(
            f"{server.llama_cpp_dir} is at {checkout.get('commit')}, but server.toml pins "
            f"{server.llama_cpp_commit}."
        )
    if not CONVERTER_REQUIREMENTS.is_file():  # before the download, which can take minutes
        raise ConfigError(
            f"{CONVERTER_REQUIREMENTS} is missing, so the converter's environment can't be "
            "made. It's part of Clarity: restore it with git restore in Clarity's folder."
        )
    if CONVERTER_ENV_REFUSED in os.environ:
        raise ConfigError(
            f"{CONVERTER_ENV_REFUSED} is set, which makes llama.cpp's converter write the file "
            "with an installed gguf package instead of the one at the pinned commit. Unset it, "
            "then fetch again. Not converted or recorded in local/models.lock."
        )
    print(f"Downloading {model.repo}@{model.revision[:12]} …", flush=True)
    source = _download(model.repo, model.revision, *source_lists(model))
    if model.weights is not None:  # the reviewed bytes, before the converter loads them
        print(f"Hashing {model.weights} …", flush=True)
        digest = sha256_file(source / model.weights)
        if digest != model.weights_sha256:
            raise ConfigError(  # a fetch writes local/models.lock alone
                f"{model.repo}/{model.weights} at {model.revision[:12]} has sha256 {digest}, "
                f"but {model_files(root, model.name)[0]} says {model.weights_sha256}. "
                "Not converted or recorded in local/models.lock."
            )
    weights_listed = hashed_weights(root, model, source)
    tokenizer = _download_tokenizer(model, source)

    out_dir = root / "models" / model.name
    out_dir.mkdir(parents=True, exist_ok=True)
    folder = link_source(root, model, source, out_dir / model.revision)
    # Asked for bf16, the converter keeps MXFP4 experts as they are; such an entry says so.
    held = {"quantization": model.quantization} if model.quantization else {"outtype": "bf16"}
    out = out_dir / f"{model.name}-{model.quantization or 'bf16'}.gguf"
    partial = out_dir / f"{out.name}.partial"
    versions = out_dir / "converter-versions.json"
    converter = server.llama_cpp_dir / "convert_hf_to_gguf.py"
    shim = Path(__file__).with_name("convert_shim.py")
    *setup, python = converter_commands(root)
    command = [
        *python,
        str(shim),
        str(versions),
        str(converter),
        str(folder),
        "--outtype",
        "bf16",
        "--outfile",
        str(partial),
    ]
    # As run: not resolved, since the environment's python is a link to the one uv chose.
    shown = [[portable_path(part, root, resolve=False) for part in c] for c in (*setup, command)]
    with (out_dir / "convert.log").open("w", encoding="utf-8", newline="") as log:
        requirements = _make_converter_environment(
            root, setup, Path(python[0]), log, out_dir / "convert.log"
        )
        print("Converting:", " ".join(shown[-1]), flush=True)
        # Offline: it downloads nothing. The shim refuses any code a model folder asks
        # transformers to load, from the folder, the cache or a path, and exits REFUSED.
        # No stdin: a "run the custom code?" prompt is refused, not left waiting in
        # convert.log.
        left_out = (*CONVERTER_ENV_REMOVED, CONVERTER_ENV_REFUSED)
        env = {k: v for k, v in os.environ.items() if k not in left_out}
        code = None
        try:
            code = _logged(command, log, env={**env, "HF_HUB_OFFLINE": "1"})
        finally:  # a failure or a Ctrl-C leaves an unfinished file, up to the model's size
            if code != 0:
                partial.unlink(missing_ok=True)
        if code == convert_shim.REFUSED:
            raise ConfigError(
                f"{model.repo} at {model.revision[:12]} asks the converter to run code from a "
                "model repo, and Clarity doesn't run a model repo's code. Not converted or "
                f"recorded in local/models.lock; {out_dir / 'convert.log'} names the code. "
                'If the model is published as a GGUF, fetch that instead, with route = "gguf".'
            )
        if code != 0:
            raise ConfigError(f"The converter failed; see {out_dir / 'convert.log'}.")
    print(f"Hashing {out.name} …", flush=True)
    digest = sha256_file(partial)
    # Every step that can fail comes before keep_earlier's rename, so the rename, the
    # replace and the lock's write run back to back.
    stat = partial.stat()  # a rename keeps its size and time
    converter_env = json.loads(read_text(versions))
    packages = converter_env["packages"]
    entry: dict[str, Any] = {
        "name": model.name,
        "route": model.route,
        "repo": model.repo,
        "revision": model.revision,
        "tokenizer_repo": model.tokenizer_repo,
        "tokenizer_revision": model.tokenizer_revision,
        **({"weights_sha256": model.weights_sha256} if model.weights else {}),
        "source_dir": portable_path(str(source), root),
        "tokenizer_dir": portable_path(str(tokenizer), root),
        # a pickle-only download has no file to list; an empty list would size it as 0 bytes
        **({"weight_files": weights_listed} if weights_listed else {}),
        "gguf": {
            "path": out.relative_to(root).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": digest,
            **held,
        },
        "recommended": recommended_settings(source, model.repo, model.revision),
        "llama_cpp": {"commit": checkout["commit"], "dirty": checkout.get("dirty")},
        "converter": {
            "command": shown,
            "python": converter_env["python"],
            "requirements_sha256": requirements,
            "torch": packages.get("torch"),
            "transformers": packages.get("transformers"),
            # The converter imports gguf from the checkout's gguf-py: fetch stops on
            # NO_LOCAL_GGUF, which would have it import the installed package.
            "gguf": f"gguf-py at llama.cpp {checkout['commit'][:12]}",
            "packages": packages,
        },
    }
    earlier = keep_earlier(root, model, digest, out)
    os.replace(partial, out)
    entry |= {**({"earlier": earlier} if earlier else {}), "fetched_at": now_utc()}
    write_lock_entry(root, model.name, entry)
    # local/models.lock wins over the shipped entry, so a conversion that came out
    # different would be used without a word: a flag.
    shipped = read_lock_file(root / LOCK_FILE)["models"].get(model.name, {})
    same_source = shipped.get("revision") == model.revision
    if same_source and shipped.get("llama_cpp", {}).get("commit") == checkout["commit"]:
        theirs = shipped.get("gguf", {}).get("sha256")
        if theirs and theirs != entry["gguf"]["sha256"]:
            print(
                f"Note: {model.name}'s GGUF (sha256 {entry['gguf']['sha256'][:12]}) differs "
                f"from the shipped one in models.lock ({theirs[:12]}). Both were converted "
                "from the same revision at the same llama.cpp commit. Compare the two entries' "
                "converter records to look for what else differed."
            )
    return entry
