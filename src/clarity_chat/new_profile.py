"""New profile: a profile's text from a form started from another profile."""

from __future__ import annotations

from dataclasses import dataclass, field

from clarity_chat.profiles import Profile


@dataclass(frozen=True)
class Form:
    """The form's values. Each format writes the boxes it shows."""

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
    not_copied: list[str] = field(default_factory=list)


def form_from(profile: Profile, mode: str | None = None) -> Form:
    return Form(mode=mode or profile.mode)


def profile_text(profile: Profile, form: Form) -> Written:
    return Written(profile.toml_text)
