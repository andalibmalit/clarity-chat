"""Drive `clarity` in a real terminal for a QA pass, and save what it printed.

    uv run --project REPO python REPO/scripts/qa_session.py --root ROOT --out FILE \
        [--steps STEPS] [--init] [--dry-run] -- CLARITY_ARGS...

Runs `clarity --root ROOT CLARITY_ARGS` in a pseudo-terminal (macOS and Linux), types
each line of STEPS once the output has gone quiet (a model still loading counts as
quiet: the line editor keeps early input and runs it in order), then Ctrl-D, and writes
everything printed to FILE, exiting with Clarity's status. A step line `<ctrl-c>` sends
Ctrl-C; `<ctrl-c after S>` sends it S seconds after the step before it was typed,
without waiting for quiet (to cancel a reply while it streams); `<wait N>` waits N more
seconds; lines starting with `#` are skipped. Clarity runs in ROOT, so relative paths in
CLARITY_ARGS are relative to ROOT. `--dry-run` judges CLARITY_ARGS and every step as a run
would, prints each one's verdict, with what to do instead of a refused one, and starts
nothing: run it on a brief's steps before its QA pass. Clarity's commands that a run
leaves out are in LEFT_OUT, each with its reason.

An AI agent's shell can be confined to a restricted environment, its sandbox, such as
Claude Code's sandbox, which limits the files it reads and writes, blocks pseudo-terminals
and hides the GPU. This driver is meant to run outside that sandbox: an agent starts it,
and the user allows (allowlists) its command past the sandbox. Here "the sandbox" means
that environment. So the driver refuses what would carry the agent past its limits. ROOT,
FILE and STEPS must be below local/qa/ in this checkout, a folder git ignores and Clarity
doesn't read, and the driver keeps Clarity to the scratch root and to SmolLM2 and bge-m3
(meaning search's embedder), plus Gemma 4 E4B and gpt-oss-20b if this checkout has fetched
them, as the run starts. Every run rewrites the root's models.toml, models.lock,
shortlist.toml and profiles from this checkout, listing those models only (Clarity loads
models by name through models.lock), plus `smol-steer-hf` and, on llama.cpp,
`smol-steer`, steered by the repeng test vector that `--init` copies into the root's
local/vectors/. `--init` also copies `smol-steer` to local/profiles/smol-steer-mine.toml,
for `/keep` to write to; later runs leave it as QA left it. The root keeps its own copy
of SmolLM2's and bge-m3's weights; it reads Gemma's, 5 GB, at the one Hugging Face cache
path models.toml gives it, and gpt-oss's, 14 GB, at the one path in this checkout its
conversion writes (see check_cached for the tradeoff). It checks that server.toml
differs from the checkout's in its flags only, that every model's weights match
models.lock's sha256, that nothing in the root is a link (Clarity and the driver follow
links, so one could reach a private folder), and that the root has no local/models.toml or
local/models.lock (Clarity merges your own model entries from them, which a run doesn't
rewrite). Clarity reads tokenizers, and the Transformers backend a model's source, in the
Hugging Face cache, so the driver tells Clarity which cache to use and checks that every
file of every snapshot there is a link to its blob, a plain file with one name, and that
each source_dir in the root's models.lock is its own snapshot (see check_cache). It
resolves the root once and uses that path throughout, reaches it from the
checkout one folder at a time (refusing a path that is another folder with links followed),
makes it if it's missing, and checks, deletes and writes in it through folders opened
without following a link. It writes each file beside its place, then renames it over it:
a link planted after the check is refused at a folder's place and replaced at a file's,
never followed. An
attachment (`--attach PATH`, a `/attach PATH` step, `attach` in `--json`, or a message
such as `//attach PATH` that a cancel would put back as that command; each step is judged
alone, see check_command) must name a file in the root: the path as given and as
Clarity's own attach_args reads it, with `~` expanded, resolved from the root with links
followed, with no `..` and not a file with a second name. Otherwise Clarity, outside the
sandbox, could read a file the sandbox denies into the transcript. The document library's
reads (`clarity document add FILE`, `/documents add PATH [NAME]` typed, inside a
message or in `--json`) are judged by the same rule; `/documents add` is judged both whole
and with its last word taken as the name, as Clarity may read it. A batch run's openings
(`clarity run --openings FILE`) and a vector's pairs file (`clarity vector make
PAIRS`, which prints the first pair, the description and the author) are judged by the
same rule, and `--profiles` must be names. So must each word of a `/pairs`, `/vector` or
`/steer` step, judged stripped as Clarity reads it (they name files in local/ by
name). Only `/steer` and `/pairs save` carry text after their first line, a description or
the pairs, never read as a path, so only their first line is judged.
A mark's label and a note's text may hold no control character, as a step may not: they go
into the log and the transcript's first line. Each step is checked again, the root
scanned for links and your own model entries and the cache checked again, just before it's
typed; a step over 1,000 bytes is refused. A step's paths are judged against the root as
resolved at the start, and the run ends, with status 2, if the root's path no longer
resolves to itself before a step: a folder above it moved or swapped for a link would
make the checks judge another folder. The rewritten files aren't checked again, but
for models.lock's source_dirs: a change to them after the start, by hand or by a step, can
name any model file, which llama-server reads outside the sandbox; of a file that isn't a
GGUF, it prints only the first four bytes, to its log. The steps file's folder is reached
from local/ the same way, and the file is read without following a link, and refused if it
has a second name. The transcript's folder is reached the same way and the transcript made
new: an earlier file or a link at its place is unlinked first. `--init` also resets
server.toml. Arguments are parsed with Clarity's own parser and steps with its
own command splitter, so they are checked as Clarity will read them.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import stat
import sys
import time
import tomllib
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Self

REPO = Path(__file__).resolve().parents[1]
QA_DIR = REPO / "local" / "qa"  # git ignores local/; scratch roots, steps and transcripts
QA_COMMANDS = {"chat", "chats", "replay", "export", "document", "run", "mark", "note", "vector"}
LEFT_OUT = {  # Clarity's other commands, refused with the reason
    "fetch": "it downloads from Hugging Face; a run has the models this checkout has fetched",
    "setup": "it sets up this Mac (llama.cpp, a model, torch, a launcher), not a scratch root",
    "ui": "the page has its own driver, scripts/qa_browser.py",
    "verify": "the driver checks every model's weights against models.lock before each run",
}
QA_MODEL = "smollm2-135m-instruct"
QA_MODELS = (QA_MODEL, "bge-m3")  # the chat model, and meaning search's embedder
QA_PROFILES = ("smol-chat", "smol-text")
# Allowed when this checkout has fetched them, with their profiles. They're 5 and 14 GB, so
# the root reads each where it was fetched rather than keeping its own copy.
QA_CACHED = {"gemma-4-e4b": ("gemma-4-e4b", "gemma-4-e4b-think"), "gpt-oss-20b": ("gpt-oss-20b",)}
QA_VECTOR = Path("tests") / "fixtures" / "steering" / "smollm2-repeng.gguf"  # made by repeng
HUB = "~/.cache/huggingface/hub"  # as models.lock writes its paths; Clarity's cache (hub_env)
COMMIT = re.compile(r"[0-9a-f]{40}")
PART = re.compile(r"[A-Za-z0-9._-]+")  # one part of a Hub repo ID, or a file's name
BLOB = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # a blob's name: git's sha1 or the file's sha256
SHARED = re.compile(r"\.\./\.\./blobs/([0-9a-f]{2})/(\1[0-9a-f]{62})")  # huggingface_hub 2
NAMED = {"profile", "resume", "export"}  # chat commands whose argument names a file
NAMES = {"pairs", "vector", "steer", "track"}  # each word is a name (names_only)
ID = re.compile(r"[A-Za-z0-9_-]+")  # a profile name or conversation ID: never a path
AS_ID = "(letters, digits, - and _)"  # what ID matches, said in a refusal
QUIET_S = 2.0  # output silent this long means the program is waiting for input
STEP_TIMEOUT_S = 600.0


class Refused(Exception):
    """A root, argument or step the driver won't run."""


# --- the scratch root ----------------------------------------------------------------

FOLDER_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)  # nor wait on a pipe
READ_MAX = 1 << 20  # Folder.read's limit: local/clarity.json is a few hundred bytes


class Folder:
    """A folder of the root, opened once and never through a link. prepare_root lists,
    deletes and writes everything below it through its descriptor, so a link planted after
    the root's check can't send a deletion or a write outside the root. Each file is
    written to a new name beside it, then renamed over it: a link at its place is
    replaced, never written through. (macOS and Linux, as the driver.)"""

    def __init__(self, path: Path, fd: int) -> None:
        self.path, self.fd = path, fd

    @classmethod
    def open(cls, path: Path) -> Folder:
        try:
            return cls(path, os.open(path, FOLDER_FLAGS))
        except OSError as e:
            raise Refused(f"{path} must be a folder, not a link or a file: {e.strerror}") from e

    @classmethod
    def reach(cls, base: Path, path: Path, make: bool = True) -> Folder:
        """The folder at `path`, below `base`, reached from `base` one part at a time and
        made if it's missing and `make` (see sub): a parent that is a link is refused, not
        followed.
        So is a path that names another folder with links followed: after a link, `..`
        names one folder by text, which this walks, and another on disk."""
        if os.path.realpath(path) != os.path.abspath(path):
            raise Refused(f"{path} must name its folder without a link or a `..` after one")
        try:
            relative = Path(os.path.abspath(path)).relative_to(os.path.abspath(base))
        except ValueError:
            raise Refused(f"{path} must be inside {base}") from None
        if not relative.parts:
            raise Refused(f"{path} must be a folder inside {base}, not {base} itself")
        with cls.open(base) as top:
            return top.sub(relative, make)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        os.close(self.fd)

    def sub(self, relative: str | Path, make: bool = True) -> Folder:
        """The folder at `relative` below this one, each part made if it's missing and
        `make`, and opened without following a link."""
        fd, path = self.fd, self.path
        for part in Path(relative).parts:
            if make:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, dir_fd=fd)
            try:
                opened = os.open(part, FOLDER_FLAGS, dir_fd=fd)
            except OSError as e:
                raise Refused(f"{path / part} must be a folder, not a link or a file") from e
            finally:
                if fd != self.fd:
                    os.close(fd)
            fd, path = opened, path / part
        return Folder(path, fd)

    def find(self, name: str) -> Folder | None:
        """The folder `name` here, opened without following a link; None if there is none."""
        try:
            return Folder(self.path / name, os.open(name, FOLDER_FLAGS, dir_fd=self.fd))
        except FileNotFoundError:
            return None
        except OSError as e:
            raise Refused(f"{self.path / name} must be a folder, not a link or a file") from e

    def lstat(self, name: str) -> os.stat_result | None:
        try:
            return os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def names(self) -> list[str]:
        return os.listdir(self.fd)

    def remove(self, name: str) -> None:
        """Delete `name`: a folder with what it holds, anything else (a link too) alone."""
        info = self.lstat(name)
        if info is not None and stat.S_ISDIR(info.st_mode):
            shutil.rmtree(name, dir_fd=self.fd)  # refuses a folder swapped for a link
        elif info is not None:
            os.unlink(name, dir_fd=self.fd)

    def read(self, name: str) -> str:
        """The plain file at `name`, of at most READ_MAX bytes and with no second name (a
        hard link may be a file outside), as UTF-8 text."""
        try:
            fd = os.open(name, os.O_RDONLY | NO_FOLLOW, dir_fd=self.fd)
        except OSError as e:
            raise Refused(f"{self.path / name} can't be read as a file: {e.strerror}") from e
        where = self.path / name
        odd = Refused(f"{where} isn't a plain file of at most {READ_MAX} bytes with one name")
        info = os.fstat(fd)  # before fdopen, which itself refuses a folder with an OSError
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > READ_MAX:
            os.close(fd)
            raise odd
        with os.fdopen(fd, "rb") as f:
            data = f.read(READ_MAX + 1)  # it may have grown since
        if len(data) > READ_MAX:
            raise odd
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError as e:
            raise Refused(f"{self.path / name} isn't UTF-8 text: {e}") from e

    def sha256(self, name: str) -> str | None:
        """The sha256 of the plain file at `name`; None when there is none."""
        try:
            fd = os.open(name, os.O_RDONLY | NO_FOLLOW, dir_fd=self.fd)
        except OSError:
            return None
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            return hashlib.file_digest(f, "sha256").hexdigest()

    def write(self, name: str, data: bytes | Path, keep_time: bool = False) -> None:
        """Put `data`, or a copy of the file at that path with its mode (and with
        `keep_time`, its times, as shutil.copy2), at `name`."""
        part = f".{name}.part"
        with contextlib.suppress(FileNotFoundError):  # left by a run that stopped part-way
            os.unlink(part, dir_fd=self.fd)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NO_FOLLOW
        with os.fdopen(os.open(part, flags, 0o666, dir_fd=self.fd), "wb") as f:
            if isinstance(data, bytes):
                f.write(data)
            else:
                with data.open("rb") as source:
                    shutil.copyfileobj(source, f, 16 * 1024 * 1024)
                info = data.stat()
                f.flush()  # before the times are set: a later write would change them
                os.chmod(f.fileno(), stat.S_IMODE(info.st_mode))
                if keep_time:
                    os.utime(f.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))
        os.replace(part, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)


def prepare_root(root: Path, repo: Path = REPO, init: bool = False) -> None:
    """Make `root`, a folder below `repo`, a scratch project that can load SmolLM2, bge-m3
    and the fetched QA_CACHED models only (see the module docstring). An OSError on the way
    is a refusal too: it names the root, and the drivers stop with status 2 rather than a
    traceback."""
    try:
        with Folder.reach(repo, root) as top:  # every check, deletion and write goes through it
            for name in ("profiles", "models", "prompts"):  # an older layout linked to the checkout
                if (info := top.lstat(name)) is not None and stat.S_ISLNK(info.st_mode):
                    os.unlink(name, dir_fd=top.fd)
            no_links(top)
            left_server(top)
            no_local_models(top)
            fill_root(top, repo, init)
            check_cache(top)
            left_server(top)  # again, last: a record written while it was prepared
    except OSError as e:
        raise Refused(f"{root} couldn't be prepared: {e}") from e


def shortlist_for(repo: Path, models: set[str]) -> bytes:
    """The checkout's shortlist.toml with only the entries whose model is in `models`, the
    root's models.toml, and only the models left with one: Clarity refuses a shortlist that
    names a model its models.toml lacks, and without the file it lists no profiles."""
    shortlist = tomllib.loads((repo / "shortlist.toml").read_text(encoding="utf-8"))
    out = []
    for table in shortlist["models"]:
        entries = [e for e in table.get("entries", []) if e.get("model") in models]
        if not entries:
            continue
        out.append("[[models]]")
        out += [f"{k} = {toml_value(v)}" for k, v in table.items() if k != "entries"]
        for entry in entries:
            out += ["", "[[models.entries]]", *(f"{k} = {toml_value(v)}" for k, v in entry.items())]
        out.append("")
    return "\n".join(out).encode()


def toml_value(value: object) -> str:
    """A shortlist value as TOML: a string, a boolean, a number, a date, or an inline table
    of these (a thinking switch). A JSON string is a TOML basic string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + " }"
    raise Refused(f"shortlist.toml holds a value the QA root can't copy: {value!r}")


def fill_root(top: Folder, repo: Path, init: bool) -> None:
    """prepare_root's writes, each through `top` (see Folder)."""
    from clarity_chat.files import sha256_file

    top.write("defaults.toml", repo / "defaults.toml")
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    for name in QA_MODELS:
        if name not in lock["models"]:
            raise Refused(f"{name} isn't fetched in {repo}: run uv run clarity fetch {name} there.")
    cached = [name for name in QA_CACHED if name in lock["models"]]
    found = check_cached(shipped, {name: lock["models"][name] for name in cached}, repo)
    lines = [
        line
        for name in (*QA_MODELS, *cached)
        for line in (f"[{name}]", *(f"{k} = {json.dumps(v)}" for k, v in shipped[name].items()))
    ]
    top.write("models.toml", ("\n".join(lines) + "\n").encode())
    top.write("shortlist.toml", shortlist_for(repo, {*QA_MODELS, *cached}))
    entries = {name: lock["models"][name] for name in QA_MODELS}
    # The root's own copy of each model's weights: QA renames a file over one to test the
    # restart, which mustn't touch the checkout's. Checked by hash each run: Clarity checks
    # only size and time, which can be set by hand. The root's models.lock, written after,
    # gives each copy's own size and time (see on_disk).
    files = {name: Path(entry["gguf"]["path"]) for name, entry in entries.items()}
    for name, weights in files.items():  # nothing else may reach Folder.sub
        parts = weights.parts
        if (
            weights.is_absolute()
            or len(parts) != 3
            or parts[:2] != ("models", name)
            or parts[2] == ".."
        ):
            raise Refused(
                f"{repo / 'models.lock'} puts {name}'s weights at {weights}, not models/{name}/FILE"
            )
    with top.sub("models") as models:
        for name in models.names():
            if name not in {weights.parts[1] for weights in files.values()}:
                models.remove(name)
    for name, weights in files.items():
        sha256 = entries[name]["gguf"]["sha256"]
        with top.sub(weights.parent) as folder:
            if folder.sha256(weights.name) != sha256:
                if sha256_file(repo / weights) != sha256:
                    raise Refused(
                        f"{repo / weights} doesn't match models.lock; run clarity verify."
                    )
                folder.write(weights.name, repo / weights, keep_time=True)
            entries[name] = on_disk(entries[name], folder.lstat(weights.name), repo / weights)
    lock = {**lock, "models": {**entries, **found}}
    top.write("models.lock", (json.dumps(lock, indent=2) + "\n").encode())
    # Each chat profile again, steered by the repeng test vector: smol-steer-hf, and
    # smol-steer on llama.cpp. --init alone copies the vector into the root, and a copy of
    # smol-steer to local/profiles/smol-steer-mine.toml: QA renames the vector to test a
    # replay whose vector is gone, and /keep writes a strength into the copy, which a copy
    # made on every run would undo. smol-steer, rewritten each run, stands for a shipped
    # profile, which /keep refuses.
    vector = repo / QA_VECTOR
    chat = (repo / "profiles" / "smol-chat.toml").read_text(encoding="utf-8")
    hf = chat.replace('backend = "llama.cpp"', 'backend = "transformers"\ndevice = "cpu"', 1)
    header = re.compile(r"^\[settings\]$", re.MULTILINE)  # the table, not a mention of it
    if not header.search(hf):
        raise Refused("profiles/smol-chat.toml has no [settings] table for steering_scale.")
    steering = (
        f'\n[steering]\nfile = "local/vectors/{vector.name}"\nsha256 = "{sha256_file(vector)}"\n'
    )
    steer, steer_hf = (
        (header.sub("[settings]\nsteering_scale = 4.0", text, count=1) + steering).encode()
        for text in (chat, hf)
    )
    if init:
        for folder, name, data in (
            (Path("local", "vectors"), vector.name, vector),
            (Path("local", "profiles"), "smol-steer-mine.toml", steer),
        ):
            target = top.path / folder / name
            if (target.parent.exists() and not target.parent.is_dir()) or (
                target.exists() and not target.is_file()
            ):
                raise Refused(f"{target} must be a file, or not exist yet.")
            with top.sub(folder) as sub:
                sub.write(name, data)
    top.remove("profiles")
    with top.sub("profiles") as profiles:
        for name in (*QA_PROFILES, *(p for model in cached for p in QA_CACHED[model])):
            profiles.write(f"{name}.toml", repo / "profiles" / f"{name}.toml")
        profiles.write("smol-chat-hf.toml", hf.encode())
        profiles.write("smol-steer-hf.toml", steer_hf)
        profiles.write("smol-steer.toml", steer)
    check_server_toml(top, repo, init)


def check_cached(
    shipped: dict[str, Any], entries: dict[str, Any], repo: Path
) -> dict[str, dict[str, Any]]:
    """Each of QA_CACHED's fetched models must be at the one path models.toml's repo,
    revision and file give it in the Hugging Face cache, as models.lock writes it, be a link
    to its blob there (see blob_link), and match models.lock's sha256: Clarity checks only
    size and time at start. A converted one must be at the one path its conversion writes
    in this checkout (see converted). The entries for the root's models.lock.

    The tradeoff of reading it there rather than copying it: the root doesn't own these
    weights, so a step that renames or edits them changes the cache or this checkout. The
    sandbox already lets an agent write both, so the driver adds no reach. A file swapped
    there after this check is read by llama-server outside the sandbox, as with a rewritten
    file (see the module docstring)."""
    found = {}
    for name, entry in entries.items():
        model = shipped.get(name)
        if not isinstance(model, dict):
            raise Refused(f"{repo / 'models.toml'} must list {name}, as models.lock does.")
        where = f"{repo / 'models.toml'}'s {name}"
        if model.get("route") == "convert":
            found[name] = converted(where, name, model, entry, repo)
            continue
        check_names(where, model.get("repo"), model.get("revision"), model.get("file", ""))
        path = f"{snapshot(model['repo'], model['revision'])}/{model['file']}"
        if entry["gguf"]["path"] != path:
            raise Refused(f"{repo / 'models.lock'} must put {name}'s weights at {path}.")
        with cache() as hub:
            if hub is None or cached_sha256(hub, model) != entry["gguf"]["sha256"]:
                raise Refused(f"{path} doesn't match models.lock; run clarity verify.")
        found[name] = on_disk(entry, Path(path).expanduser().stat(), Path(path))  # its blob's
    return found


def on_disk(entry: dict[str, Any], info: os.stat_result | None, path: Path) -> dict[str, Any]:
    """`entry` with the size and modified time of the file at `path`, as a start in the
    root finds them. models.lock has them as its fetch left them, in whichever folder ran
    it; a start that finds another time hashes the file and records the new one in the
    root's local/models.lock, which QA refuses. Each file was just checked by hash."""
    if info is None:
        raise Refused(f"{path} was there a moment ago and is gone.")
    return {**entry, "gguf": {**entry["gguf"], "size": info.st_size, "mtime_ns": info.st_mtime_ns}}


def converted(
    where: str, name: str, model: dict[str, Any], entry: dict[str, Any], repo: Path
) -> dict[str, Any]:
    """A converted model's GGUF must be models/NAME/NAME-QUANTIZATION.gguf in this checkout,
    as its fetch names it, reached without following a link, a plain file with one name, and
    match models.lock's sha256. The root's models.lock gives it as that absolute path."""
    file = f"{name}-{model.get('quantization') or 'bf16'}.gguf"
    check_names(where, model.get("repo"), model.get("revision"), file)
    relative = Path("models", name, file)
    if entry["gguf"]["path"] != relative.as_posix():
        raise Refused(f"{repo / 'models.lock'} must put {name}'s weights at {relative}.")
    mismatch = Refused(f"{repo / relative} doesn't match models.lock; run clarity verify.")
    with contextlib.ExitStack() as stack:
        folder = stack.enter_context(Folder.open(repo))
        for part in relative.parent.parts:
            if (below := folder.find(part)) is None:
                raise mismatch
            folder = stack.enter_context(below)
        info = folder.lstat(file)
        if info is not None and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise Refused(f"{repo / relative} must be a plain file with one name, not a link.")
        if info is None or folder.sha256(file) != entry["gguf"]["sha256"]:
            raise mismatch
    entry = on_disk(entry, info, repo / relative)
    return {**entry, "gguf": {**entry["gguf"], "path": str(repo / relative)}}


def check_names(where: str, repo: object, revision: object, file: object = None) -> None:
    """A cache path built from these stays in its one snapshot."""
    parts = repo.split("/") if isinstance(repo, str) else []
    if len(parts) != 2 or not all(PART.fullmatch(p) and p not in {".", ".."} for p in parts):
        raise Refused(f"{where} must give repo as ORG/NAME, in letters, digits, '.', '_', '-'.")
    if not (isinstance(revision, str) and COMMIT.fullmatch(revision)):
        raise Refused(f"{where} must give revision as a commit, 40 lowercase hex digits.")
    if file is not None and not (
        isinstance(file, str) and PART.fullmatch(file) and file not in {".", ".."}
    ):
        raise Refused(f"{where} must give file as one name, in letters, digits, '.', '_', '-'.")


def snapshot(repo: str, revision: str) -> str:
    """Where huggingface_hub keeps `repo` at `revision`, as models.lock writes it."""
    return f"{HUB}/models--{repo.replace('/', '--')}/snapshots/{revision}"


def hub_env() -> dict[str, str]:
    """What the drivers add to Clarity's environment: no downloads, and the Hugging Face cache
    check_cache checks, whatever HF_HOME or HF_HUB_CACHE says."""
    return {"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(Path(HUB).expanduser())}


@contextlib.contextmanager
def cache() -> Iterator[Folder | None]:
    """The Hugging Face cache's Folder, or None when there is none yet."""
    path = Path(HUB).expanduser()
    try:
        fd = os.open(path, FOLDER_FLAGS)
    except FileNotFoundError:
        yield None
        return
    except OSError as e:
        raise Refused(f"{path} must be a folder, not a link or a file: {e.strerror}") from e
    with Folder(path, fd) as hub:
        yield hub


def check_cache(root: Folder | Path) -> None:
    """What Clarity reads in the Hugging Face cache, outside the sandbox, must be the cache's
    own files: a link there could put a file the sandbox denies into a log, as a tokenizer's
    chat template, say. So every file of every model's snapshot must be a link to its blob
    (see blob_link), and each source_dir in the root's models.lock, which the Transformers
    backend loads, the snapshot its repo and revision name. Every snapshot, not only the
    listed models': a log or an export can name another tokenizer. At start and before each
    step."""
    with opened(root) as top:
        where = top.path / "models.lock"
        if top.lstat("models.lock") is not None:
            source_dirs(top.read("models.lock"), where)
    with cache() as hub:
        if hub is not None:
            for repo in sorted(hub.names()):
                if repo.startswith("models--"):
                    with hub.sub(repo, make=False) as model:
                        snapshots_in(hub, model)


def source_dirs(text: str, where: Path) -> None:
    try:
        entries = json.loads(text)["models"]
        found = [
            (n, e["repo"], e["revision"], e["source_dir"])
            for n, e in entries.items()
            if "source_dir" in e
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise Refused(f"{where} can't be read as a models.lock.") from e
    for name, repo, revision, source_dir in found:
        check_names(f"{where}'s {name}", repo, revision)
        if source_dir != (path := snapshot(repo, revision)):
            raise Refused(f"{where} must give {name}'s source_dir as {path}.")


def snapshots_in(hub: Folder, model: Folder) -> None:
    if model.lstat("snapshots") is None:
        return
    with model.sub("snapshots", make=False) as snapshots, model.sub("blobs", make=False) as blobs:
        for revision in sorted(snapshots.names()):
            with snapshots.sub(revision, make=False) as folder:
                links_to_blobs(hub, blobs, folder, 0)


def links_to_blobs(hub: Folder, blobs: Folder, folder: Folder, depth: int) -> None:
    for name in sorted(folder.names()):
        info = folder.lstat(name)
        if info is not None and stat.S_ISDIR(info.st_mode):
            with folder.sub(name, make=False) as below:
                links_to_blobs(hub, blobs, below, depth + 1)
        elif info is not None:  # None: removed since the listing
            blob_link(hub, blobs, folder, name, depth)


def blob_link(
    hub: Folder, blobs: Folder, folder: Folder, name: str, depth: int, digest: bool = False
) -> str | None:
    """`name`, in a snapshot folder `depth` folders down, must be a link to ../../blobs/NAME
    (one more ../ per folder down), as huggingface_hub makes it, and that blob a plain file
    with one name, or a link to one in the cache's shared blobs, ../../blobs/AB/HASH
    (huggingface_hub 2). With `digest`, the blob's sha256."""
    where = folder.path / name
    up = "../" * (depth + 2) + "blobs/"
    info = folder.lstat(name)
    target = os.readlink(name, dir_fd=folder.fd) if info and stat.S_ISLNK(info.st_mode) else ""
    blob = target.removeprefix(up)
    if blob == target or not BLOB.fullmatch(blob):
        raise Refused(f"{where} must be a link to {up}NAME, as the Hugging Face cache makes it.")
    odd = Refused(f"{where} must link to a plain file with one name in the Hugging Face cache.")
    info = blobs.lstat(blob)
    if info is not None and stat.S_ISLNK(info.st_mode):
        shared = SHARED.fullmatch(os.readlink(blob, dir_fd=blobs.fd))
        if shared is None:
            raise odd
        with hub.sub(Path("blobs", shared[1]), make=False) as folder:
            return plain(folder, shared[2], odd, digest)
    return plain(blobs, blob, odd, digest)


def plain(folder: Folder, name: str, odd: Refused, digest: bool) -> str | None:
    info = folder.lstat(name)
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise odd
    return folder.sha256(name) if digest else None


def cached_sha256(hub: Folder, model: dict[str, Any]) -> str | None:
    """The sha256 of the blob a GGUF-route model's file links to, checked as blob_link checks
    it before any of it is read."""
    with contextlib.ExitStack() as stack:
        found: list[Folder] = []
        folder = hub
        for part in (f"models--{model['repo'].replace('/', '--')}", "snapshots", model["revision"]):
            if (below := folder.find(part)) is None:
                return None  # not fetched: a mismatch
            found.append(folder := stack.enter_context(below))
        if folder.lstat(model["file"]) is None:
            return None
        blobs = stack.enter_context(found[0].sub("blobs", make=False))
        return blob_link(hub, blobs, folder, model["file"], 0, digest=True)


@contextlib.contextmanager
def opened(root: Folder | Path) -> Iterator[Folder]:
    """The root's Folder: prepare_root's own, or, for the checks before each step, the
    folder at the path, opened without following a link."""
    if isinstance(root, Folder):
        yield root
    else:
        with Folder.open(root) as top:
            yield top


def no_links(root: Folder | Path) -> None:
    """Plain files and folders only: no symbolic link, and no file with a second name (a hard
    link to a file outside the root). Each folder is read through its descriptor."""
    with opened(root) as top:
        links_in(top)


def links_in(folder: Folder) -> None:
    for name in folder.names():
        info = folder.lstat(name)
        if info is None:  # removed since the listing (Clarity runs meanwhile)
            continue
        if stat.S_ISLNK(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1):
            raise Refused(f"{folder.path / name} is a link; the root holds plain files only.")
        if stat.S_ISDIR(info.st_mode) and (below := folder.find(name)) is not None:
            with below:
                links_in(below)


def no_local_models(root: Folder | Path) -> None:
    """Clarity merges the root's local/models.toml and local/models.lock, which this driver
    doesn't rewrite: a lock entry there could point Clarity at any file. Neither may exist, as
    a file or a link."""
    with opened(root) as top:
        local = top.find("local")
        if local is None:
            return
        with local:
            there = [name for name in ("models.toml", "models.lock") if local.lstat(name)]
        if there:
            raise Refused(  # local/NAME as the docs write it, the same on every system
                f"local/{there[0]} exists in {top.path}; QA runs on SmolLM2's shipped entry "
                "only. Delete it."
            )


def left_server(root: Folder | Path) -> None:
    """Clarity stops a server or an embedder a crashed run recorded in local/clarity.json,
    outside the sandbox. The agent can write that file, so the driver won't run on a record."""
    with opened(root) as top:
        path = top.path / "local" / "clarity.json"
        local = top.find("local")
        if local is None:
            return
        with local:
            if local.lstat("clarity.json") is None:
                return
            text = local.read("clarity.json")
    try:
        record = json.loads(text)
        left = [key for key in ("server", "embedder") if record.get(key)]
    except (ValueError, AttributeError):
        left = ["server"]
    if left:
        raise Refused(
            f"{path} records {'an embedder' if left == ['embedder'] else 'a server'} from an "
            "earlier run. Check that no llama-server is still running, then delete the "
            "file."
        )


def check_server_toml(top: Folder, repo: Path, init: bool) -> None:
    """The checkout's server.toml with an absolute llama_cpp_dir; QA may change its flags."""
    text = (repo / "server.toml").read_text(encoding="utf-8")
    old = 'llama_cpp_dir = "vendor/llama.cpp"'
    if old not in text:
        raise Refused(f"server.toml has no {old!r} to rewrite; update the QA driver.")
    llama = (repo / "vendor" / "llama.cpp").as_posix()
    expected = text.replace(old, f"llama_cpp_dir = {json.dumps(llama)}")
    path = top.path / "server.toml"
    if init or top.lstat("server.toml") is None:
        top.write("server.toml", expected.encode())
        return
    have = tomllib.loads(top.read("server.toml"))
    want = tomllib.loads(expected)
    changed = sorted(k for k in {*have, *want} - {"flags"} if have.get(k) != want.get(k))
    if changed:
        raise Refused(f"{path}: {changed} differ from the checkout's; only [flags] may change.")


# --- Clarity's arguments -------------------------------------------------------------


def check_clarity_args(root: Path, argv: list[str]) -> argparse.Namespace:
    """Parsed by Clarity's own parser: profiles by name, a log or conversation as an ID or a
    path inside the root, a run's openings and a vector's pairs as a file in the root, no
    --out, no control character in a mark's or note's text, and only the commands a QA pass
    uses. Where the parser would exit (on -h, or an argument it doesn't take), it's refused
    here instead, so a run or a dry run never ends without a verdict."""
    from clarity_chat.cli import build_parser, parse_args

    if argv and argv[0] in LEFT_OUT:
        raise Refused(f"`clarity {argv[0]}` isn't run here: {LEFT_OUT[argv[0]]}")
    if not argv or argv[0] not in QA_COMMANDS:
        raise Refused(f"the Clarity command must be one of {sorted(QA_COMMANDS)}")
    said = io.StringIO()  # what the parser prints before it exits
    try:
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            args = parse_args(build_parser()[0], ["--root", str(root), *argv])  # as Clarity
    except SystemExit as e:  # -h, or an argument it doesn't take: a run would start nothing
        errors = [line for line in said.getvalue().splitlines() if ": error: " in line]
        if not errors:
            raise Refused("Clarity would print its help and stop: give a command to run") from None
        why = errors[-1].partition(": error: ")[2]
        raise Refused(f"Clarity's parser refuses it (exit {e.code}): {why!r}") from None
    if getattr(args, "out", None) is not None:
        raise Refused("--out isn't allowed: an export goes to the root's logs/exports/")
    if getattr(args, "profile", None) is not None and not ID.fullmatch(args.profile):
        raise Refused(f"--profile takes a profile name here {AS_ID}, not {args.profile!r}")
    for name in ("resume", "conversation"):  # an ID, or a path
        value = getattr(args, name, None)
        if value is not None and not (ID.fullmatch(str(value)) or inside(root, str(value))):
            raise Refused(f"{value!r} must be an ID or a path inside {root}")
    log = getattr(args, "log", None)  # replay's, mark's and note's LOG: always a path
    if log is not None and not inside(root, str(log)):
        raise Refused(f"{str(log)!r} must be a path inside {root}")
    attach = getattr(args, "attach", None)  # `chat --attach FILE`, once or more
    for value in [attach] if isinstance(attach, (str, Path)) else attach or []:
        if (problem := attach_problem(root, str(value))) is not None:
            raise Refused(f"--attach {problem}")
    if args.command == "document" and args.action == "add":  # it reads FILE
        if problem := path_problem(root, args.file, {args.file, args.file.strip()}):
            raise Refused(f"document add {problem}")
    if args.command == "run":  # it reads --openings; --profiles also takes paths in Clarity
        for name in args.profiles:
            if not ID.fullmatch(name):
                raise Refused(f"--profiles takes profile names here {AS_ID}, not {name!r}")
        openings = str(args.openings)
        if problem := path_problem(root, openings, {openings}):
            raise Refused(f"run --openings {problem}")
    if args.command == "vector":  # make reads PAIRS and prints parts of it
        pairs = str(args.pairs)
        if problem := path_problem(root, pairs, {pairs}):
            raise Refused(f"vector make {problem}")
    if args.command in ("mark", "note"):  # its text goes into the log and the transcript
        text = args.label if args.command == "mark" else args.text
        if has_control(text):
            raise Refused(f"a control character in the {args.command}'s text")
    return args


RANGE = re.compile(r"\s+(check|pages\s+\S+|lines\s+\S+)\s*$")  # after /attach's path


def attach_problem(root: Path, value: str) -> str | None:
    """Why Clarity may not read the attachment path `value`; None when it may. Every reading
    of it is judged: as given and stripped; without the range and `check` as Clarity's own
    attach_args removes them, and as RANGE removes one; each as is and with `~` expanded,
    resolved from the root with links followed. Refused too: a `..` (resolve() drops it by
    name after a file, where the system refuses the path), a file with a second name (a hard
    link may be a file outside), and a path the guard can't judge."""
    from clarity_chat.commands import attach_args
    from clarity_chat.profiles import ConfigError

    readings = {value, value.strip(), RANGE.sub("", value.strip())}
    try:
        readings |= {attach_args(value)[0], attach_args(value.strip())[0]}
    except ConfigError as e:  # Clarity refuses the command too
        return f"{value!r}: {e}"
    except (ValueError, UnicodeError) as e:  # never judge on fewer readings than Clarity's
        return f"{value!r} can't be judged ({type(e).__name__}); use a plain path in the root"
    return path_problem(root, value, readings)


def documents_problem(root: Path, args: str) -> str | None:
    """Why `/documents ARGS` may not run here; None when it may. `/documents add PATH
    [NAME]` reads PATH: Clarity takes the rest whole when that exists, and
    otherwise splits off the last word as the name, so both readings are judged."""
    action, _, rest = args.strip().partition(" ")
    if not (action and "add".startswith(action)):  # the list reads no path
        return None
    rest = rest.strip()
    readings = {rest, rest.rsplit(" ", 1)[0], *rest.rsplit(None, 1)[:1]}
    return path_problem(root, rest, readings)


def path_problem(root: Path, value: str, readings: set[str]) -> str | None:
    """Why Clarity may not read the file `value` names, judged in each of `readings`; None
    when it may. Each reading, as is and with `~` expanded, resolved from the root with links
    followed, must stay in the root: `root` as main resolved it at the start, not resolved
    again, so a folder above it swapped for a link since then can't move it. Refused too: a
    `..` (resolve() drops it by name after a file, where the system refuses the path), a
    file with a second name (a hard link may be a file outside), and a path the guard can't
    judge."""
    try:  # a lone surrogate: POSIX can't encode it, Windows' UTF-16 names take it
        value.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return f"{value!r} can't be judged (a lone surrogate); use a plain path in the root"
    if "\x00" in value:  # POSIX's resolve raises on a NUL; Windows' doesn't
        return f"{value!r} can't be judged (a NUL); use a plain path in the root"
    try:
        for reading in readings:
            for path in {Path(reading), Path(reading).expanduser()}:
                if ".." in path.parts:
                    return f"{value!r} has a '..': name the file from the scratch root without one"
                resolved = (path if path.is_absolute() else root / path).resolve()
                if not resolved.is_relative_to(root):
                    return f"{value!r} is outside the scratch root {root}: copy it into the root"
                if resolved.is_file() and resolved.stat().st_nlink > 1:
                    return f"{value!r} has a second name (a hard link); use a plain file"
    except RuntimeError:  # ~name of no such user
        return f"{value!r}: a ~ path that can't be judged; use a path in the scratch root"
    except (ValueError, OSError) as e:  # a NUL, a lone surrogate, a name too long
        return f"{value!r} can't be judged ({type(e).__name__}); use a plain path in the root"
    return None


def attaches(name: str) -> bool:
    """Whether a command named `name` (perhaps a prefix of it) is attach."""
    return bool(name) and "attach".startswith(name)


def adds_documents(name: str) -> bool:
    """Whether a command named `name` (perhaps a prefix of it) is documents."""
    return bool(name) and "documents".startswith(name)


def inside(root: Path, value: str) -> bool:
    """A path inside the root, judged from the root, where Clarity runs: `root` as main
    resolved it (see path_problem)."""
    path = Path(value) if Path(value).is_absolute() else root / value
    return path.resolve().is_relative_to(root)


# --- steps ---------------------------------------------------------------------------


STEP_MAX_BYTES = 1000  # a terminal in line mode keeps 1,024 bytes of a line on macOS


def parse_steps(
    path: Path, json_mode: bool, root: Path | None = None, base: Path | None = None
) -> list[str]:
    """The steps, checked before anything starts, so a typo can't stop a session midway and
    no step names a file outside the root. They're read with Folder.read, so not through a
    link at their name nor from a file with a second name; with `base`, their folder is
    reached from it one part at a time (Folder.reach), so not through a link above them."""
    steps = []
    for where, line in step_lines(path, base):
        check_step(where, line, json_mode, root)
        steps.append(line)
    return steps


def step_lines(path: Path, base: Path | None) -> list[tuple[str, str]]:
    """Each step of the file with its place, `PATH:LINE`: blank lines and comments left out."""
    try:
        with Folder.reach(base, path.parent, make=False) if base else Folder.open(path.parent) as f:
            text = f.read(path.name)
    except OSError as e:
        raise Refused(f"{path} can't be read as the steps: {e}") from e
    lines = enumerate(text.split("\n"), 1)
    return [(f"{path}:{n}", line) for n, line in lines if line and not line.startswith("#")]


def dry_run(root: Path, argv: list[str], path: Path | None, base: Path | None) -> int:
    """Judge Clarity's arguments and each step as a run would, and print a verdict for each:
    0 when nothing is refused, else 2. It starts nothing and writes nothing; the root's own
    checks (its models, links and server.toml) wait for the run. With the arguments refused,
    the steps are judged as JSON when `--json`, or a prefix of it, is among them."""
    command = ""
    shown = " ".join(a if a.isprintable() else repr(a) for a in argv)  # no escape sequence
    try:
        json_mode = bool(getattr(check_clarity_args(root, argv), "json", False))
        print(f"allowed  clarity {shown}")
    except Refused as e:
        json_mode = any(len(a) > 2 and "--json".startswith(a) for a in argv)
        print(f"refused  clarity {shown}: {e}")
        command = "the Clarity command and "
    try:
        lines = step_lines(path, base) if path else []
    except Refused as e:
        print(f"refused  {e}")
        return 2
    refused = 0
    for where, line in lines:
        try:
            check_step(where, line, json_mode, root)
            print(f"allowed  {where}  {line if line.isprintable() else repr(line)}")
        except Refused as e:
            print(f"refused  {e}")
            refused += 1
    print(f"Refused: {command}{refused} of {len(lines)} steps; nothing was started.")
    return 2 if command or refused else 0


def check_step(where: str, line: str, json_mode: bool, root: Path | None) -> None:
    """One step, before the run and again just before it's typed. No control characters: the
    line editor acts on them (Ctrl-A moves to the start of the line), so a step could become
    another command. No line over STEP_MAX_BYTES: Clarity might get less than was judged."""
    if len(line.encode("utf-8", "surrogatepass")) > STEP_MAX_BYTES:
        raise Refused(f"{where}: a step over {STEP_MAX_BYTES} bytes; shorten it")
    if has_control(line):
        raise Refused(f"{where}: a control character; use <ctrl-c> for Ctrl-C")
    if line.startswith("<") and line != "<ctrl-c>":
        if not re.fullmatch(r"<(wait|ctrl-c after) [0-9]+(\.[0-9]+)?>", line):
            raise Refused(
                f"{where}: unknown step {line!r}; the driver's own steps are <ctrl-c>, "
                "<ctrl-c after S> and <wait N>"
            )
    elif json_mode:
        check_json_step(where, line, root)
    elif line.startswith("/"):
        check_command(where, line, root)


def has_control(text: str) -> bool:
    """Whether `text` holds a control character or a line or paragraph separator."""
    return any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in text)


def check_command(where: str, line: str, root: Path | None) -> None:
    """A typed line that starts with "/", and what it would become as a command. Clarity
    puts a message cancelled before its reply back in the input with its slash kept; to be
    safe if a draft lost it, `//attach PATH`, `/say /attach PATH` and `/edit /attach PATH`
    are also judged as `/attach PATH`.
    This judges each step alone: text typed after such a draft joins it into a line no step
    holds (`//attach`, a cancel, then ` PATH`). Clarity keeping the draft's slash closes that
    route; the driver doesn't model Clarity's input."""
    from clarity_chat.cli import split_command

    while True:  # each round is shorter, so it ends
        name, arg = split_command(line)
        if any(unicodedata.category(c) == "Cf" for c in name):  # a zero-width space hides it
            raise Refused(
                f"{where}: a format character in the command's name; type the name plainly"
            )
        if name in NAMED and arg.strip() and not ID.fullmatch(arg.strip()):
            raise Refused(f"{where}: /{name} takes a name or ID here {AS_ID}, not {arg!r}")
        if name in NAMES and not names_only(name, arg):
            raise Refused(f"{where}: /{name} takes names here {AS_ID}, not {arg!r}")
        if attaches(name):
            check_attach_step(where, arg, root)
        if adds_documents(name):
            check_documents_step(where, arg, root)
        if line.startswith("//"):
            line = line[1:]
        elif name in ("say", "edit") and arg.startswith("/"):
            line = arg
        else:
            return


def check_attach_step(where: str, arg: str, root: Path | None) -> None:
    if root is None:
        raise Refused(f"{where}: an attach step needs the scratch root to judge its path")
    if (problem := attach_problem(root, arg)) is not None:
        raise Refused(f"{where}: {problem}")


def check_documents_step(where: str, arg: str, root: Path | None) -> None:
    if root is None:
        raise Refused(f"{where}: a documents step needs the scratch root to judge its path")
    if (problem := documents_problem(root, arg)) is not None:
        raise Refused(f"{where}: {problem}")


def check_json_step(where: str, line: str, root: Path | None = None) -> None:
    try:
        step = json.loads(line)
    except ValueError:
        return  # Clarity answers with an InputError and acts on nothing
    if not isinstance(step, dict):
        return
    if not isinstance(step.get("command"), str):
        raise Refused(f"{where}: a command that isn't a string")
    if attaches(step["command"]):
        arg = step.get("args", "")
        if not isinstance(arg, str):
            raise Refused(f"{where}: attach takes a path, not {arg!r}")
        check_attach_step(where, arg, root)
        return
    if adds_documents(step["command"]):
        arg = step.get("args", "")
        if not isinstance(arg, str):
            raise Refused(f"{where}: documents takes text, not {arg!r}")
        check_documents_step(where, arg, root)
        return
    if step["command"] in NAMES:
        arg = step.get("args", "")
        if not isinstance(arg, str) or not names_only(step["command"], arg):
            raise Refused(f"{where}: {step['command']} takes names here {AS_ID}, not {arg!r}")
        return
    if step["command"] not in NAMED:
        return
    arg = step.get("args", "")
    if not isinstance(arg, str) or (arg.strip() and not ID.fullmatch(arg.strip())):
        raise Refused(f"{where}: {step['command']} takes a name or ID here {AS_ID}, not {arg!r}")


def names_only(name: str, arg: str) -> bool:
    """Whether each word of a step's names is a name. `arg` is judged stripped, as Clarity
    strips it before the handler, so a blank first line hides nothing. Only `/steer`'s
    description and `/pairs save NAME`'s text follow the first line; any other step's
    lines are all names."""
    arg = arg.strip()
    first = arg.partition("\n")[0]
    carries = name == "steer" or (name == "pairs" and first.split()[:1] == ["save"])
    return all(ID.fullmatch(word) for word in (first if carries else arg).split())


# --- running -------------------------------------------------------------------------


def read_until_quiet(fd: int, log: BinaryIO, timeout: float, quiet: float = QUIET_S) -> None:
    """Copy output to `log` until it has been silent for `quiet` seconds, `timeout` passes
    or the program ends."""
    deadline = time.monotonic() + timeout
    last = time.monotonic()
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                data = os.read(fd, 65536)
            except OSError:  # the program ended
                return
            if not data:
                return
            log.write(data)
            log.flush()
            last = time.monotonic()
        elif time.monotonic() - last >= quiet:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("clarity_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    clarity_args = [a for a in args.clarity_args if a != "--"]
    # Each path is resolved once, and that value is checked and used from here on: a folder
    # swapped for a link between two resolves would give another, and after a link, `..`
    # names one folder by text and another on disk. The transcript's and the steps' own
    # names aren't resolved: the one is replaced and the other read, never followed. QA_DIR
    # as named, not resolved: a path through a link at local or qa resolves outside it.
    root = args.root.resolve()
    out = args.out.parent.resolve() / args.out.name
    steps_file = args.steps.parent.resolve() / args.steps.name if args.steps else None
    for given, path in ((args.root, root), (args.out, out), (args.steps, steps_file)):
        if given is not None and (path == QA_DIR or not path.is_relative_to(QA_DIR)):
            parser.error(f"{given} must be below {QA_DIR}")  # scratch paths only
    if args.dry_run:
        return dry_run(root, clarity_args, steps_file, QA_DIR.parent)
    try:
        clarity = check_clarity_args(root, clarity_args)
        json_mode = bool(getattr(clarity, "json", False))  # parsed: --js counts too
        steps = parse_steps(steps_file, json_mode, root, QA_DIR.parent) if steps_file else []
        prepare_root(root, init=args.init)
        log = open_transcript(out, QA_DIR.parent)
    except Refused as e:
        parser.error(str(e))
    program = Path(sys.executable).parent / "clarity"
    argv = [str(program), "--root", str(root), *clarity_args]
    import pty  # POSIX only; the checks above also run in the tests on Windows

    # pty.fork: the child leads its own session with the pty as its terminal, so Ctrl-C
    # typed into the pty reaches it as SIGINT, as in a real terminal.
    pid, primary = pty.fork()
    if pid == 0:
        # In the root, so nothing resolves against the checkout. hub_env: no downloads
        # (everything QA needs is fetched already), and the cache check_cache checks.
        os.chdir(root)
        # PROMPT_TOOLKIT_NO_CPR: nothing answers the line editor's cursor-position request,
        # so it would print a warning that isn't Clarity's. CLARITY_REQUIRE_LLAMA_CPP_DIR:
        # Clarity reads ROOT/server.toml after check_server_toml, so it refuses any
        # llama_cpp_dir but the checkout's, and a rewrite can't choose the llama-server.
        env = {
            **os.environ,
            **hub_env(),
            "PROMPT_TOOLKIT_NO_CPR": "1",
            "CLARITY_REQUIRE_LLAMA_CPP_DIR": str(REPO / "vendor" / "llama.cpp"),
        }
        os.execve(argv[0], argv, env)  # which closes the transcript's descriptor (PEP 446)
    ended = False  # by the root moving: the checks below would judge another folder
    with log:
        log.write(f"$ clarity --root {args.root} {' '.join(clarity_args)}\n".encode())
        read_until_quiet(primary, log, STEP_TIMEOUT_S)
        for n, step in enumerate(steps, 1):
            if ended := os.path.realpath(root) != str(root):
                log.write(
                    f"\n[qa: run ended before step {n}: {root} was moved or replaced "
                    "by a link]\n".encode()
                )
                break
            log.write(f"\n[qa step {n}: {step}]\n".encode())
            if step == "<ctrl-c>" or step.startswith("<ctrl-c after "):
                send(primary, log, b"\x03")
            elif step.startswith("<wait "):
                time.sleep(float(step[6:-1]))
            else:
                # Again just before typing it: the root, and the step's own check, so a link
                # planted during the run (say, in a long wait) isn't read.
                try:
                    no_links(root)
                    no_local_models(root)
                    check_cache(root)
                    check_step(f"step {n}", step, json_mode, root)
                except Refused as e:
                    log.write(f"[qa: not typed: {e}]\n".encode())
                else:
                    send(primary, log, step.encode() + b"\r")
            later = steps[n] if n < len(steps) else ""
            if timed := re.fullmatch(r"<ctrl-c after ([0-9.]+)>", later):
                read_until_quiet(primary, log, float(timed[1]), quiet=float("inf"))
            else:
                read_until_quiet(primary, log, STEP_TIMEOUT_S)
        # End of input: a chat quits as a user's would; other commands don't read it. Then
        # read until the program ends, not until it's quiet: replay prints only at the end.
        log.write(b"\n[qa end: ctrl-d]\n")
        send(primary, log, b"\x04")
        read_until_quiet(primary, log, STEP_TIMEOUT_S, quiet=float("inf"))
        status = wait(pid)
        log.write(f"\n[qa exit status {status}]\n".encode())
    os.close(primary)
    return 2 if ended else status  # else Clarity's own, so `echo $?` shows it


def open_transcript(out: Path, base: Path) -> BinaryIO:
    """A new, empty transcript at `out`, its folder reached from `base` one part at a time
    and made if it's missing (see Folder.reach), the file made through that folder's
    descriptor: an earlier file or a link at its place is unlinked, never written through."""
    try:
        with Folder.reach(base, out.parent) as folder:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(out.name, dir_fd=folder.fd)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NO_FOLLOW
            fd = os.open(out.name, flags, 0o666, dir_fd=folder.fd)
    except OSError as e:
        raise Refused(f"{out} can't be written as the transcript: {e}") from e
    return os.fdopen(fd, "wb")


def send(fd: int, log: BinaryIO, data: bytes) -> None:
    """Type `data`, or note in the transcript that the program had already ended."""
    try:
        os.write(fd, data)
    except OSError:  # EIO: the terminal closed when the program ended
        log.write(b"[qa: the program had ended; nothing was typed]\n")


def wait(pid: int) -> int:
    """The child's exit status; stopped with SIGTERM if it doesn't end within 30 s."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.2)
    os.kill(pid, signal.SIGTERM)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])


if __name__ == "__main__":
    sys.exit(main())
