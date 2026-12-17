"""Log records: one append-only JSONL file per conversation.

Every record has `schema_version`, `type` and `time`, and all but `run` and `torn_line`
have `conversation_id`. The reference's log table lists every record type; `run` is the
first record of a batch run's `calls.jsonl`, and `torn_line` names a line that was cut off.
Readers ignore
keys they don't know, so new fields (token probabilities, reasoning splits, exports) need
no format change. A line is never rewritten; a correction is a new record pointing at the
old one.

A `mark` or `note` has `origin`: "live" (/mark, /note in a chat) or "review" (`clarity
mark`, `clarity note` on a log afterwards). One without `origin` predates the field and was
made live; the field needed no schema_version change.

Output token IDs in a `call` record are exactly what the backend generated: they include
the tokens of a stop string and an end-of-sequence token, while `output_text` (the
backend's text, as returned) leaves out the stop string and special tokens.
"""

from __future__ import annotations

import json
import os
import platform
import re
import secrets
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from clarity_chat.profiles import ID_BYTES, ConfigError, one_line

if sys.platform != "win32":
    import fcntl

SCHEMA_VERSION = 1
_append_lock = threading.Lock()


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def new_id(kind: str) -> str:
    """`call-3f9a…`; conversations and runs also start with the local time, so they sort."""
    if kind in ("conversation", "run"):
        return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    return f"{kind}-{secrets.token_hex(ID_BYTES)}"


class LogFile:
    """Append-only JSONL. Each record is one line, written in one append and synced.

    One os.write on an O_APPEND descriptor, so another process appending to the same file
    (`clarity mark` on a live chat's log) adds its line after this one, not inside it, on
    local file systems. Windows only emulates O_APPEND; the instance lock keeps a second
    chat away there, and mark and note write one short line.

    A last line with no line end was cut off (a crash or a full disk while it was written).
    The next append ends it and adds a `torn_line` record naming it, in the same write.
    Nothing is rewritten. On Linux and macOS the check and the write hold a file lock, so a
    line another process is still writing is never taken for a cut one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.servers_logged: set[str] = set()  # each server_start is written once per file
        self.on_append: Callable[[dict[str, Any]], None] | None = None  # sees each record

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        full = {"schema_version": SCHEMA_VERSION, "time": now_utc(), **record}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with _append_lock:
            fd = os.open(self.path, flags, 0o600)  # private conversations: yours only
            try:
                if sys.platform != "win32":
                    # Another process's write can be half visible (Linux): the check for a
                    # torn last line and this write go under one lock, so a line still
                    # being written is never taken for a torn one. Closing the fd unlocks.
                    fcntl.flock(fd, fcntl.LOCK_EX)
                torn = _torn_tail(fd)
                lines = (b"\n" + _line(torn) if torn else b"") + _line(full)
                data = memoryview(lines)
                while data:  # a short write (a full disk) is rare; finish the line
                    data = data[os.write(fd, data) :]
                os.fsync(fd)
            finally:
                os.close(fd)
        if self.on_append:
            if torn:
                self.on_append(torn)
            self.on_append(full)
        return full


def _line(record: dict[str, Any]) -> bytes:
    return (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")


def _torn_tail(fd: int) -> dict[str, Any] | None:
    """A `torn_line` record if the file's last line has no line end, else None."""
    size = os.lseek(fd, 0, os.SEEK_END)
    if size == 0:
        return None
    os.lseek(fd, -1, os.SEEK_END)
    if os.read(fd, 1) == b"\n":
        return None
    os.lseek(fd, 0, os.SEEK_SET)
    newlines, last_newline, read = 0, -1, 0
    # Only up to `size`: another process may be appending meanwhile.
    while read < size and (chunk := os.read(fd, min(1 << 20, size - read))):
        newlines += chunk.count(b"\n")
        if (i := chunk.rfind(b"\n")) >= 0:
            last_newline = read + i
        read += len(chunk)
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "torn_line",
        "time": now_utc(),
        "line": newlines + 1,
        "bytes": size - last_newline - 1,
    }


def torn_message(record: dict[str, Any], where: str) -> str:
    return (
        f"Line {record['line']} of {where} has no line end, so it was cut off (a crash, a "
        "full disk, or another program). It stays as it was; a torn_line record after it "
        "says so."
    )


_PASSED = object()  # a line read_records was told not to parse


def unreadable(error: Exception, whose: str = "this chat's records") -> str:
    """Why records couldn't be read, honestly: the exception, then what can cause it. A log
    another program wrote or edited is the likely cause, but the same exceptions come from
    a bug in Clarity, so the sentence doesn't blame the log alone."""
    return (
        f"Can't read {whose} ({type(error).__name__}: {error}). A log another program wrote "
        "or edited can cause this; if not, it's a bug in Clarity."
    )


def read_records(
    path: Path, parse: Callable[[bytes], bool] | None = None
) -> Iterator[dict[str, Any]]:
    """Records in file order. Splits only on "\\n" (never on U+2028 and friends).

    A last line with no line end isn't a record yet. A line a `torn_line` names is never a
    record, even if it parses, and neither are the malformed lines just before it (the
    write that ends a torn line can be cut off too). Any other malformed line is an error.
    `parse(raw)`, if given, says which lines to parse; the rest are passed over unread
    (the chat list reads only what it shows)."""
    held: list[tuple[int, Any, int]] = []  # (line, record, bytes): a torn_line may name one

    def release() -> list[dict[str, Any]]:
        bad = next((n for n, record, _ in held if record is None), None)
        if bad is not None:
            raise ConfigError(
                f"Line {bad} of {path.name} isn't a complete record, and no torn_line "
                f"record says it was cut off. Clarity won't guess what it held; the file is "
                f"at {path}."
            )
        records = [record for _, record, _ in held if record is not _PASSED]
        held.clear()
        return records

    with path.open("rb") as f:  # bytes split only on b"\n"; a broken UTF-8 line is malformed
        for number, line in enumerate(f, 1):
            if not line.endswith(b"\n"):
                break  # not finished: still being written, or cut off (the next append says)
            if not line.strip():
                continue
            record: Any = _PASSED
            if parse is None or parse(line):
                try:
                    record = json.loads(line)  # UnicodeDecodeError is a ValueError
                except ValueError:
                    record = None
                if record is not None and not isinstance(record, dict):
                    record = None
            if isinstance(record, dict) and record.get("type") == "torn_line":
                # A torn_line names a line and how much of it was written. A line that is
                # longer now was still being written when the tail was checked (a write
                # half visible to another process), not cut off: it stays a record.
                if (
                    held
                    and held[-1][0] == record.get("line")
                    and held[-1][2] == record.get("bytes")
                ):
                    held.pop()  # the named line
                    while held and held[-1][1] is None:
                        held.pop()  # malformed lines just before it
                yield from release()
                yield record
            elif record is None:
                held.append((number, None, len(line) - 1))
            else:
                yield from release()
                held.append((number, record, len(line) - 1))
        yield from release()


TITLE_WORDS = 8  # a title that isn't set: the first words of the first message, or document
# A log's name (logs/NAME.jsonl), which /resume and export take: letters, digits, _ and -,
# and dots after the first character (as v0.2.3.jsonl); never a separator or a leading dot.
LOG_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")


def list_chats(logs_dir: Path) -> list[dict[str, Any]]:
    """The conversations in `logs_dir`, newest first (their IDs start with the time). A log
    that can't be read is listed with its `error`, so one bad file doesn't hide the rest."""
    chats = []
    for path in sorted(logs_dir.glob("*.jsonl"), reverse=True):
        try:
            chats.append(chat_summary(path))
        except (OSError, ValueError, ConfigError) as e:
            chats.append({**_blank_summary(path), "error": str(e)})
        except (KeyError, TypeError, AttributeError) as e:  # a record missing a field
            error = unreadable(e, f"the records of {path.as_posix()}")
            chats.append({**_blank_summary(path), "error": error})
    return chats


def _blank_summary(path: Path) -> dict[str, Any]:
    """Every chat-list entry has these keys, readable or not, so clients needn't branch."""
    return {
        "log_id": path.stem,  # what /resume takes
        "openable": LOG_NAME.fullmatch(path.stem) is not None,  # by name, from a page
        "conversation_id": None,  # the logged ID, the same unless the file was copied
        "path": path.as_posix(),
        "profile": None,
        "description": None,
        "model": None,
        "started": None,
        "title": None,
        "title_set": False,
        "error": None,
    }


def logged_mode(profile: dict[str, Any]) -> str | None:
    """The `mode` in a logged profile's TOML, if it can be read."""
    try:
        return tomllib.loads(profile.get("toml") or "").get("mode")
    except (ValueError, RecursionError):
        return None


def logged_description(profile: dict[str, Any]) -> str | None:
    """The `description` in a logged profile's TOML, if it has a valid one."""
    try:
        value = tomllib.loads(profile.get("toml") or "").get("description")
    except (ValueError, RecursionError):  # also an integer over 4,300 digits, or deep nesting
        return None
    return value if one_line(value) else None


def chat_summary(path: Path) -> dict[str, Any]:
    """A conversation's ID, profile, model, start time and title. Reads the log as far as
    its first message; after that, only lines that may be `title` or `torn_line` records."""
    summary = _blank_summary(path)
    first_message = False
    # In continuation mode, the document's first words along its first branch: your first
    # part may be a word, or nothing, and a word may run on into the model's part.
    document: str | None = None
    last_part = None

    def parse(line: bytes) -> bool:
        return not first_message or b'"type": "title"' in line or b'"type": "torn_line"' in line

    for record in read_records(path, parse):
        kind = record.get("type")
        if kind == "conversation":
            summary["conversation_id"] = record.get("conversation_id")
            summary["profile"] = (record.get("profile") or {}).get("name")
            summary["description"] = logged_description(record.get("profile") or {})
            summary["model"] = (record.get("model") or {}).get("name")
            summary["started"] = record.get("time")
            if logged_mode(record.get("profile") or {}) == "continuation":
                document = ""
        elif kind == "turn" and document is not None:
            if record.get("parent_id") == last_part:
                last_part, document = record["turn_id"], document + record["text"]
                words = document.split()
                first_message = len(words) > TITLE_WORDS  # a word is whole once another follows
                if not summary["title_set"]:  # none while the document has no words
                    summary["title"] = " ".join(words[:TITLE_WORDS]) or None
        elif kind == "turn" and record.get("role") == "user" and not first_message:
            first_message = True
            if not summary["title_set"]:
                summary["title"] = " ".join(record["text"].split()[:TITLE_WORDS])
        elif kind == "title":
            summary["title"], summary["title_set"] = record["title"], True
    return summary


# --- environment facts -----------------------------------------------------------------


def _git(
    folder: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(folder), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


NOT_OWN_CHECKOUT = "not a git checkout of its own"


def git_state(
    folder: Path, env: dict[str, str] | None = None, *, enclosing: bool = False
) -> dict[str, Any]:
    """Commit and dirty flag of a git checkout. `dirty` is None if git couldn't tell. `env`:
    git's environment (setup's cleared one); None inherits this process's.

    git walks up past a folder whose .git it can't read to any repository around it, and
    ~/Clarity is a clone. So only a repository whose top level is `folder` answers, unless
    `enclosing` (Clarity's package folder, inside its clone); otherwise `commit` is None
    and `error` starts with NOT_OWN_CHECKOUT."""
    if not enclosing:
        top = _git(folder, "rev-parse", "--show-toplevel", env=env)
        if top.returncode != 0:
            found = top.stderr.strip()
            return {"commit": None, "dirty": None, "error": f"{NOT_OWN_CHECKOUT}: {found}"}
        found = top.stdout.strip()
        # The same folder, not the same spelling: on a Mac `--root ~/clarity` reaches the
        # folder Clarity, and git names it in its own case.
        try:
            own = os.path.samefile(found, folder)
        except OSError:  # either one missing: not the same folder
            own = False
        if not own:
            return {
                "commit": None,
                "dirty": None,
                "error": f"{NOT_OWN_CHECKOUT}: git found the repository at {found}",
            }
    head = _git(folder, "rev-parse", "HEAD", env=env)
    if head.returncode != 0:
        return {"commit": None, "dirty": None, "error": head.stderr.strip()}
    status = _git(folder, "status", "--porcelain", "--untracked-files=no", env=env)
    state: dict[str, Any] = {"commit": head.stdout.strip()}
    if status.returncode == 0:
        state["dirty"] = bool(status.stdout.strip())
    else:
        state["dirty"] = None
        state["error"] = status.stderr.strip()
    return state


@cache
def client_git() -> dict[str, Any]:
    """The client's own commit and dirty flag, read once: running code can't change mid-process."""
    return git_state(Path(__file__).resolve().parent, enclosing=True)


@cache
def machine() -> dict[str, Any]:
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "macos": _macos(),
        "hostname_hash": _hostname_hash(),
    }


def _macos() -> dict[str, str | None] | None:
    """macOS version, build and chip. Metal compiles llama.cpp's GPU kernels when the server
    starts, so a macOS update can change output; the chip picks kernel variants too."""
    if platform.system() != "Darwin":
        return None
    return {
        "version": platform.mac_ver()[0],
        "build": _command_output(["sw_vers", "-buildVersion"]),
        "chip": _command_output(["sysctl", "-n", "machdep.cpu.brand_string"]),  # None if blocked
    }


def _command_output(argv: list[str]) -> str | None:
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _hostname_hash() -> str:
    """Tells machines apart in replay diffs without writing the hostname into logs."""
    import hashlib

    return hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:12]
