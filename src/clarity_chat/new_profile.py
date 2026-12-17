"""New profile: a profile's text from a form started from another profile. The form shows
the format, the roles, one text box and a description; everything else comes from the
starting profile's file as written, less what the new file can't carry, which is named."""

from __future__ import annotations

import datetime
import re
import tomllib
from dataclasses import dataclass, field

from clarity_chat.maker import toml_string
from clarity_chat.profiles import (
    PROFILE_KEYS,
    PROFILE_KEYS_COMMON,
    ConfigError,
    Profile,
    check_backend_settings,
    check_prefill,
    shown,
)

# Copied from the starting profile's file as written, in this order, where the format
# allows them. The form writes description, mode and the texts.
TOP = ("backend", "model", "device", "mode", "ctx_size")
TEXTS = ("user_name", "assistant_name", "system", "header", "priming")
AFTER = (
    "use_recommended",
    "template_repo",
    "template_revision",
    "template_date",
    "template_kwargs",
)
BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Form:
    """The form's values. Each format writes the boxes it shows: chat the system message,
    a transcript the header and both names, continuation the priming."""

    mode: str
    description: str = ""
    system: str = ""
    header: str = ""
    priming: str = ""
    user_name: str = ""
    assistant_name: str = ""


@dataclass(frozen=True)
class Written:
    text: str
    not_copied: list[str] = field(default_factory=list)  # the starting profile's keys left out


def form_from(profile: Profile, mode: str | None = None) -> Form:
    """The form as it opens on `profile`, in its format or in `mode`. The description
    starts empty: the starting profile's describes that profile."""
    return Form(
        mode=mode or profile.mode,
        system=profile.system or "",
        header=profile.header,
        priming=profile.priming_text,
        user_name=profile.user_name or "User",
        assistant_name=profile.assistant_name or "Assistant",
    )


def toml_value(value: object) -> str:
    """A value read from a profile, written back as TOML that reads the same."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return toml_string(value)
    if isinstance(value, datetime.date | datetime.time):
        return value.isoformat()
    if isinstance(value, list):
        return "[" + ", ".join(map(toml_value, value)) + "]"
    if isinstance(value, dict):
        pairs = [f"{toml_key(k)} = {toml_value(v)}" for k, v in value.items()]
        return "{ " + ", ".join(pairs) + " }" if pairs else "{}"
    raise TypeError(f"not a TOML value: {value!r}")


def toml_key(key: str) -> str:
    return key if BARE_KEY.fullmatch(key) else toml_string(key)


def profile_text(profile: Profile, form: Form) -> Written:
    """The new profile's file, and the keys of `profile` it leaves out. It asks the
    loader's own checks whether steering_scale and prefill can come along."""
    data = tomllib.loads(profile.toml_text)
    allowed = PROFILE_KEYS_COMMON | PROFILE_KEYS[form.mode]
    settings = dict(data.get("settings", {}))
    left: list[str] = []
    if "steering" in data:
        left.append("[steering]")
    if "steering_scale" in settings:
        try:
            check_backend_settings(profile.settings, "", steered=False)
        except ConfigError:
            del settings["steering_scale"]
            left.append("steering_scale")
    for key, name in (
        ("track", "[[track]]"),
        ("documents", "[documents]"),
        ("label_set", "label_set"),
    ):
        if key in data:
            left.append(name)
    if "priming" in data and (form.mode != "continuation" or profile.mode == "chat"):
        left.append("priming")
    default = [f"\n{profile.user_name}:"] if profile.mode == "text" else []
    if profile.stop_strings is not None and list(profile.stop_strings) != default:
        left.append("stop")
    stop = [f"\n{form.user_name}:"] if form.mode == "text" else []
    if "prefill" in settings:
        try:
            check_prefill(settings["prefill"], form.mode, stop, "")
        except ConfigError:
            del settings["prefill"]
            left.append("prefill")
    left += [key for key in AFTER if key in data and key not in allowed]

    texts = {
        "chat": {"system": form.system},
        "text": {
            "user_name": form.user_name,
            "assistant_name": form.assistant_name,
            "header": form.header,
        },
        "continuation": {"priming": form.priming},
    }[form.mode]
    # The names are always written, so an empty one gets the loader's sentence.
    texts = {k: v for k, v in texts.items() if v or k.endswith("_name")}
    values = {**data, "mode": form.mode}
    lines = [f"# Made with New profile, from {shown(profile.name)}."]
    if form.description:
        lines.append(f"description = {toml_string(form.description)}")
    lines += [f"{key} = {toml_value(values[key])}" for key in TOP if key in values]
    lines += [f"{key} = {toml_string(texts[key])}" for key in TEXTS if key in texts]
    lines += [f"{key} = {toml_value(data[key])}" for key in AFTER if key in data and key in allowed]
    if settings:
        lines += ["", "[settings]"] + [
            f"{toml_key(k)} = {toml_value(v)}" for k, v in settings.items()
        ]
    return Written("\n".join(lines) + "\n", left)
