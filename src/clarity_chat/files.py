"""File helpers: verbatim reads, atomic writes, hashes."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import threading
import time
from pathlib import Path
from typing import BinaryIO


def read_text(path: Path) -> str:
    """Read UTF-8 text verbatim: no newline translation, so a trailing newline or CRLF stays."""
    with path.open(encoding="utf-8", newline="") as f:
        return f.read()


def temp_path(path: Path, *, longest: bool = False) -> Path:
    """The temporary file the atomic writers write `path` under. `longest`: with the longest
    pid (32 bits) and thread id (64 bits) the name can hold, so a caller can check a name's
    length before a long run, not at its write."""
    pid, thread = (2**32 - 1, 2**64 - 1) if longest else (os.getpid(), threading.get_ident())
    return path.with_name(f".{path.name}.{pid}.{thread}.tmp")


def write_text_atomic(
    path: Path, text: str, *, private: bool = False, mode: int | None = None
) -> None:
    """Write UTF-8 text verbatim via a temp file, so a crash never leaves half a file.
    `private` makes it readable only by you (mode 0600 on Linux and macOS). `mode`: the
    new file's permissions, such as the ones of the file it replaces."""
    write_bytes_atomic(path, text.encode("utf-8"), private=private, mode=mode)


def write_bytes_atomic(
    path: Path, data: bytes, *, private: bool = False, mode: int | None = None
) -> None:
    """Write bytes via a temp file, so a crash never leaves half a file. `private` and
    `mode`: as write_text_atomic's."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path(path)
    # A new file, never what's at the name: a link left there isn't followed and a FIFO
    # doesn't hold the open. O_BINARY: Windows would otherwise write each \n as \r\n.
    tmp.unlink(missing_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600 if private else 0o666 if mode is None else mode)
    try:
        with open(fd, "wb") as f:
            f.write(data)
        if mode is not None:  # set after the open, which the umask limits
            os.chmod(tmp, mode)
        try:
            os.replace(tmp, path)
        except PermissionError:  # Windows: a reader can briefly lock the target
            time.sleep(0.2)
            os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)  # it may hold a private conversation
        raise


def write_new(path: Path, data: bytes, *, private: bool = False) -> None:
    """Write a file that doesn't exist yet, never replacing one: written under a temporary
    name, then linked into place, which fails if the name is taken. A write that fails
    leaves nothing at the name. Raises FileExistsError when it's taken. `private`: as
    write_text_atomic's; else normal mode."""
    tmp = temp_path(path)
    mode = 0o600 if private else 0o666
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), mode)
    try:
        with open(fd, "wb") as f:
            f.write(data)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class NotPlain(OSError):
    """A link, or the wrong kind of entry, at a place under `local/`. `part` names the place
    relative to the root, never a link's target."""

    def __init__(self, part: str, folder: bool) -> None:
        super().__init__(part)
        self.part, self.folder = part, folder

    def sentence(self, doing: str) -> str:
        """`doing` ends the sentence: "read it", "write there", "replace it"."""
        kind = "a folder" if self.folder else "a plain file"
        return f"{self.part} is a link or isn't {kind}, so Clarity doesn't {doing}."


def local_path(root: Path, *parts: str, folder: bool = False) -> Path:
    """root/local/parts, checked without following a link: `local` and
    each folder below it must be a folder, and the last part a plain file (a folder with
    `folder`). Raises NotPlain naming the first that isn't. A part that doesn't exist ends
    the check, so the caller's open or write finds it missing."""
    names, path = ("local", *parts), root
    for i, name in enumerate(names):
        path = path / name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            break
        is_folder = folder or i < len(names) - 1
        kind = stat.S_ISDIR if is_folder else stat.S_ISREG
        if stat.S_ISLNK(mode) or path.is_junction() or not kind(mode):
            raise NotPlain("/".join(names[: i + 1]), is_folder)
    return root.joinpath(*names)


def read_local(root: Path, *parts: str, limit: int) -> tuple[bytes, int]:
    """A plain file under `local/`, by local_path's checks, opened without following a link
    or blocking on a FIFO, and checked on its descriptor: at most `limit` + 1 bytes, and
    the permissions of the file read."""
    path = local_path(root, *parts)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:
        if e.errno == errno.ELOOP:  # a link put there since the check
            raise NotPlain("/".join(("local", *parts)), False) from None
        raise
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            raise NotPlain("/".join(("local", *parts)), False)
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read(limit + 1), mode & 0o777
    finally:
        os.close(fd)


def sha256_file(source: Path | BinaryIO, chunk_size: int = 16 * 1024 * 1024) -> str:
    """A file's sha256, by its path or from an open file, read from where it stands."""
    if isinstance(source, Path):
        with source.open("rb") as f:
            return sha256_file(f, chunk_size)
    digest = hashlib.sha256()
    while chunk := source.read(chunk_size):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
