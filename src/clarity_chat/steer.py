"""One click's profile half (v0.4.9 O2): the profile that makes a target's vector, the
target's steered copy, and its writer. O3's `/steer` chains them."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

from clarity_chat.files import NotPlain, local_path, write_new
from clarity_chat.maker import toml_string
from clarity_chat.profiles import (
    ConfigError,
    Profile,
    SteeringTable,
    load_defaults,
    load_models,
    load_profile,
)

SHIPPED_PAIR = ("gemma-4-e4b-official", "gemma-4-e4b")  # the maker's model, the target's
# A copy may differ from its target in these fields only (decision 20's three changes).
COPY_CHANGES = {"name", "path", "toml_text", "description", "steering", "settings", "raw_settings"}
# A table's header, where the top level ends; not a line of a multi-line array.
TABLE = re.compile(r"^[ \t]*\[\[?[\w.\"' -]+\]\]?[ \t]*(#.*)?$", re.MULTILINE)
SETTINGS = re.compile(r"^\[settings\][ \t]*(#.*)?$", re.MULTILINE)
DESCRIPTION = re.compile(r"^description\s*=.*$", re.MULTILINE)


def maker_for(root: Path, target: Profile, defaults: dict[str, Any]) -> Profile:
    """The one unsteered Transformers chat profile that reads the same prompt as `target`
    (decision 18), in profiles/ or local/profiles/. A profile that doesn't load can't make
    anything, so it isn't one."""
    models = load_models(root)

    def prompt(profile: Profile) -> tuple | None:
        model = models.get(profile.model)
        if profile.mode != "chat" or model is None:
            return None
        tokenizer = (model.tokenizer_repo, model.tokenizer_revision)
        template = (profile.template_repo, profile.template_revision)
        return (
            tokenizer,
            template if profile.template_repo else tokenizer,
            profile.template_kwargs,
            profile.system,
            profile.priming_messages,
        )

    wanted = prompt(target)
    found = []
    for folder in (root / "profiles", root / "local" / "profiles"):
        for path in sorted(folder.glob("*.toml")):
            try:
                profile = load_profile(root, path.stem, defaults)
            except (ConfigError, OSError, UnicodeDecodeError):
                continue
            if profile.backend == "transformers" and profile.steering is None:
                if wanted is not None and prompt(profile) == wanted:
                    found.append(profile)
    if not found:
        raise ConfigError(
            f"No unsteered Transformers chat profile reads the same prompt as {target.name}, "
            "so Clarity can't make its vector."
        )
    if len(found) > 1:
        a, b = sorted(p.name for p in found)[:2]
        raise ConfigError(
            f"{a} and {b} both read the same prompt as {target.name}; Clarity makes with one. "
            "Rename or move one."
        )
    return found[0]


def steered_description(vector: str, pairs: str, maker: str, description: str) -> str:
    """The steered profile's description (decision 20): the pairs' description's lines
    joined by single spaces, since a profile's is one line. The pairs file keeps it as
    written."""
    return f"Steered by {vector}, made from {pairs} on {maker}: {joined(description)}"


def joined(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def steered_profile_text(
    root: Path,
    target: Profile,
    vector: str,
    digest: str,
    block: int,
    scale: float,
    description: str,
) -> str:
    """The target's file, byte for byte, with three changes (decision 20): its description
    line replaced (or one added first), steering_scale added under [settings] (or the
    table added), and a [steering] table appended. Loaded back and compared with the
    target, so a copy that would read differently is refused here, before anything is made.
    `digest` may be a placeholder, so the check step can try it before the make."""

    def refused(reason: str) -> ConfigError:
        return ConfigError(f"{target.name} can't be copied into a steered profile: {reason}.")

    if target.steering is not None:
        raise refused("it's steered already")
    if target.files:
        raise refused("it reads a file with { file = … }")
    text = target.toml_text
    top = TABLE.search(text)
    head, rest = (text[: top.start()], text[top.start() :]) if top else (text, "")
    inline = re.search(r"^settings\s*[=.]", head, re.MULTILINE)
    if inline or (target.raw_settings and not SETTINGS.search(rest)):
        raise refused("its settings aren't a [settings] table")
    one_line = joined(description)
    line = f"description = {toml_string(one_line)}"
    if DESCRIPTION.search(head):
        head = DESCRIPTION.sub(lambda m: line, head, count=1)
    else:
        head = f"{line}\n{head}"
    text = head + rest
    if not text.endswith("\n"):
        text += "\n"
    strength = f"steering_scale = {float(scale)!r}"
    if SETTINGS.search(text):
        text = SETTINGS.sub(lambda m: f"{m.group(0)}\n{strength}", text, count=1)
    else:
        text += f"\n[settings]\n{strength}\n"
    text += f'\n[steering]\nfile = {toml_string(vector)}\nsha256 = "{digest}"\nlayers = [{block}]\n'
    # Loaded as a log would hold it, and compared with the target but for the three changes
    # (A12): a line the edits above misread shows here, before anything is made.
    logged = {"path": target.path.as_posix(), "toml": text, "files": {}}
    try:
        copy = load_profile(root, target.name, load_defaults(root), logged=logged)
    except ConfigError as e:
        raise refused(f"its copy doesn't load ({e})") from None
    expected = (one_line, SteeringTable(vector, digest, [block]), float(scale))
    found = (copy.description, copy.steering, copy.raw_settings.get("steering_scale"))
    differ = differences(target, copy) + (["description or steering"] if found != expected else [])
    if differ:
        raise refused(f"its copy reads differently ({', '.join(differ)})")
    return text


def write_profile(root: Path, name: str, text: str, record: str) -> str:
    """The steered profile, as local/profiles/NAME.toml in normal mode (it holds no pair),
    through no link and never replacing a profile in either folder (decision 20)."""
    shown_path = f"local/profiles/{name}.toml"
    for taken in (root / "profiles" / f"{name}.toml", root / shown_path):
        if taken.exists() or taken.is_symlink():
            raise ConfigError(appeared(taken.relative_to(root).as_posix(), record))
    try:
        path = local_path(root, "profiles", f"{name}.toml")
    except NotPlain as e:
        raise ConfigError(e.sentence("write there" if e.folder else "replace it")) from None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_new(path, text.encode("utf-8"))
    except FileExistsError:
        raise ConfigError(appeared(shown_path, record)) from None
    except OSError as e:
        raise ConfigError(f"Can't write {shown_path}: {e.strerror or e}.") from None
    return shown_path


def appeared(path: str, record: str) -> str:
    """State 68: the profile step found its name taken."""
    return (
        f"Didn't write the profile: {path} appeared while the vector was made. The vector is "
        f"made; its lines to add are in its record, {record}."
    )


def wrote_line(path: str, target: str, scale: float, block: int) -> str:
    """State 67's line."""
    return f"Wrote {path}: {target} with the vector at strength {float(scale)!r}, block {block}."


def weights_note(maker_model: str, target_model: str) -> str | None:
    """State 69's last line: what is known of a vector made on one model's weights and added
    to another's (decision 18). None when they're the same model."""
    if (maker_model, target_model) == SHIPPED_PAIR:
        return (
            "The vector was made on Google's official weights and is added to the Q4_0 file "
            "this chat runs. In one test the two followed it alike on the first token; compare "
            "replies to see how it does here."
        )
    if maker_model == target_model:
        return None
    return (
        f"The vector was made on {maker_model}'s weights and is added to {target_model}; "
        "nobody has tested how alike they respond."
    )


def differences(target: Profile, copy: Profile) -> list[str]:
    """The fields where the copy differs from the target, but for the three changes."""
    out = []
    for f in dataclasses.fields(target):
        if f.name in COPY_CHANGES:
            continue
        if getattr(target, f.name) != getattr(copy, f.name):
            out.append(f.name)
    settings = {k: v for k, v in copy.raw_settings.items() if k != "steering_scale"}
    if settings != target.raw_settings:
        out.append("settings")
    return out
