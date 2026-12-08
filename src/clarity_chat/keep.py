"""/keep steering_scale: a chat's strength written into the one steering_scale line of its
profile in local/profiles/.

This is Clarity's one edit of a file it didn't write whole, so it changes the least it can:
the number on one line, every other byte kept. Two checks come first. The file must be the
profile this chat logged but for that line, so nothing changed since is overwritten. And the
line must be the setting: the text with another number there must load as the same profile
with only steering_scale changed, which a line inside a multi-line string, an inline table
or another table doesn't.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clarity_chat.files import NotPlain, read_local, write_text_atomic
from clarity_chat.profiles import ConfigError, Profile, load_profile

NAME = "steering_scale"
USAGE = "Usage: /keep steering_scale [check]"
# A line that sets steering_scale to a number, with spacing and a comment kept around it.
LINE = re.compile(
    r"(?P<head>[ \t]*steering_scale[ \t]*=[ \t]*)"
    r"(?P<number>[+-]?[0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:[eE][+-]?[0-9][0-9_]*)?)"
    r"(?P<tail>[ \t]*(?:#.*)?)"
)
# What /keep compares besides the settings, which it compares without steering_scale.
NOT_COMPARED = {"toml_text", "settings", "raw_settings"}


@dataclass
class Found:
    path: Path  # under local/profiles/, checked to have no link
    shown: str  # as the sentences name it: local/profiles/NAME.toml
    lines: list[str]  # the file's lines, each with its line end
    index: int  # the steering_scale line's
    number: str  # as written there
    value: Any  # the profile's steering_scale, as that line sets it


def number_in(line: str) -> str:
    """The number a steering_scale line sets, as written: for the terminal's sentences."""
    match = LINE.fullmatch(line)
    assert match is not None, line
    return match["number"]


def find(root: Path, profile: Profile, defaults: dict[str, Any]) -> Found:
    """The one steering_scale line of this chat's profile file, by both checks; raises
    ConfigError saying why /keep can't write it."""
    place = Path(os.path.abspath(profile.path)).parent
    if place == Path(os.path.abspath(root / "profiles")):
        raise ConfigError(
            f"{profile.name} is in profiles/, the folder of shipped files, which Clarity "
            "doesn't change. To keep a strength, copy it to local/profiles/ under a new name."
        )
    if place != Path(os.path.abspath(root / "local" / "profiles")):
        raise ConfigError(
            f"{profile.path} isn't in local/profiles/, so Clarity wrote nothing. To keep a "
            "strength, copy it to local/profiles/ and start a chat on it."
        )
    file = profile.path.name
    shown = f"local/profiles/{file}"
    changed = ConfigError(
        f"{shown} has changed since this chat started, so Clarity wrote nothing. Start a new "
        "chat on it, and keep the strength there."
    )
    logged = profile.toml_text.splitlines(keepends=True)
    try:
        data = read_local(root, "profiles", file, limit=len(profile.toml_text.encode()) + 1024)
        text = data.decode("utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{shown} is gone, so Clarity wrote nothing.") from None
    except NotPlain as e:
        raise ConfigError(e.sentence("write there")) from None
    except UnicodeDecodeError:
        raise changed from None
    lines = text.splitlines(keepends=True)
    if len(lines) != len(logged):
        raise changed
    differ = [i for i, (a, b) in enumerate(zip(lines, logged, strict=True)) if a != b]
    no_line = ConfigError(
        f"Clarity couldn't find one {NAME} line to change in {shown}, so it wrote nothing."
    )
    matches = [i for i, line in enumerate(lines) if LINE.fullmatch(line.rstrip("\r\n"))]
    if len(differ) > 1 or (differ and differ != matches[:1]):
        raise changed
    if len(matches) != 1:
        raise no_line
    (index,) = matches
    match = LINE.fullmatch(lines[index].rstrip("\r\n"))
    assert match is not None
    # The line is the setting if another number there changes steering_scale alone.
    probe = "1.0" if float(match["number"].replace("_", "")) == 0 else "0.0"
    before = load(root, profile, defaults, text)
    after = load(root, profile, defaults, edited(lines, index, probe))
    if differences(before, after) or after.raw_settings.get(NAME) != float(probe):
        raise no_line
    return Found(local(root, file), shown, lines, index, match["number"], before.raw_settings[NAME])


def local(root: Path, file: str) -> Path:
    return root / "local" / "profiles" / file


def load(root: Path, profile: Profile, defaults: dict[str, Any], text: str) -> Profile:
    """`text` loaded as this chat's profile, with the files it logged."""
    logged = {"path": profile.path.as_posix(), "toml": text, "files": profile.files}
    return load_profile(root, profile.name, defaults, logged)


def differences(a: Profile, b: Profile) -> list[str]:
    """The fields where two loads differ, steering_scale aside."""
    out = [
        f.name
        for f in dataclasses.fields(a)
        if f.name not in NOT_COMPARED and getattr(a, f.name) != getattr(b, f.name)
    ]
    if {k: v for k, v in a.raw_settings.items() if k != NAME} != {
        k: v for k, v in b.raw_settings.items() if k != NAME
    }:
        out.append("settings")
    return out


def edited(lines: list[str], index: int, number: str) -> str:
    """The file's text with the number on line `index` replaced, every other byte kept."""
    line = lines[index]
    end = line[len(line.rstrip("\r\n")) :]
    match = LINE.fullmatch(line[: len(line) - len(end)])
    assert match is not None
    new = f"{match['head']}{number}{match['tail']}{end}"
    return "".join([*lines[:index], new, *lines[index + 1 :]])


def keep(
    root: Path, profile: Profile, defaults: dict[str, Any], value: float, *, write: bool
) -> dict[str, Any]:
    """/keep's result: the file, the line's number, and the line before and after. `write`
    writes it, keeping the file's mode; a file that already says `value` isn't written."""
    found = find(root, profile, defaults)
    before = found.lines[found.index].rstrip("\r\n")
    out: dict[str, Any] = {"name": NAME, "path": found.shown, "line": found.index + 1}
    if found.value == value:
        already = f"{found.shown} already says {NAME} = {found.number}."
        return {**out, "before": before, "after": before, "wrote": False, "already": already}
    text = edited(found.lines, found.index, repr(value))  # as /set takes it: 2.0 stays a float
    after = text.splitlines()[found.index]
    if write:
        mode = os.lstat(found.path).st_mode & 0o777
        write_text_atomic(found.path, text, mode=mode)
    return {**out, "before": before, "after": after, "wrote": write}


def kept(root: Path, profile: Profile, defaults: dict[str, Any]) -> dict[str, Any] | None:
    """/state's `keep`: the file /keep writes and its strength now, for the page's Save.
    None when the chat isn't steered or its profile isn't in local/profiles/; the value is
    None when /keep would refuse the file."""
    place = Path(os.path.abspath(profile.path)).parent
    if profile.steering is None or place != Path(os.path.abspath(root / "local" / "profiles")):
        return None
    try:
        value = find(root, profile, defaults).value
    except ConfigError:
        value = None
    return {"path": f"local/profiles/{profile.path.name}", "value": value}
