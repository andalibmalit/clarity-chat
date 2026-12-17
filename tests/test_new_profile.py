"""New profile's writer: a profile's text from the form's values, and what it leaves out.
Offline: the starting profiles are the shipped files and made-up texts, loaded as the
loader loads them, and each written text is loaded back the same way."""

import dataclasses
import tomllib
from pathlib import Path

import pytest

from clarity_chat.new_profile import Form, form_from, profile_text
from clarity_chat.profiles import (
    MODES,
    PROFILE_KEYS,
    PROFILE_KEYS_COMMON,
    load_defaults,
    load_profile,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULTS = load_defaults(REPO)
SHIPPED = sorted(path.stem for path in (REPO / "profiles").glob("*.toml"))
# Copied from the starting profile's file as written, where the new format allows them.
AS_WRITTEN = (
    "device",
    "ctx_size",
    "use_recommended",
    "template_kwargs",
    "template_date",
    "template_repo",
    "template_revision",
)
# Every character a text box can hold that TOML must escape or that a careless writer
# would change: quotes, a backslash, a tab, three quotes, a carriage return, characters
# outside ASCII (one past U+FFFF), DEL and a line separator.
TRICKY = 'say "hi" \\ back\tslash """ \r café 😀 \x7f\u2028 end'


def start(text: str, files: dict[str, str] | None = None, name: str = "start"):
    """A made-up starting profile, loaded as a log holds one."""
    logged = {"path": f"local/profiles/{name}.toml", "toml": text, "files": files or {}}
    return load_profile(REPO, name, DEFAULTS, logged=logged)


def loads(text: str):
    """The writer's text, loaded as local/profiles/new.toml would load."""
    logged = {"path": "local/profiles/new.toml", "toml": text, "files": {}}
    return load_profile(REPO, "new", DEFAULTS, logged=logged)


def written(profile, **changes):
    form = form_from(profile, changes.pop("mode", None))
    return profile_text(profile, dataclasses.replace(form, **changes))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_profile_in_every_format_untouched_writes_a_text_that_loads(name, mode):
    """The form as it opens on a shipped profile, in each format, with nothing typed: the
    text loads, holds only keys the format allows, and copies the rest as written."""
    profile = load_profile(REPO, name, DEFAULTS)
    result = written(profile, mode=mode)
    assert result.text.startswith(f"# Made with New profile, from {name}.\n")
    new = loads(result.text)
    assert (new.backend, new.model, new.mode) == (profile.backend, profile.model, mode)
    data = tomllib.loads(result.text)
    assert set(data) <= PROFILE_KEYS_COMMON | PROFILE_KEYS[mode], sorted(data)
    first = tomllib.loads(profile.toml_text)
    for key in AS_WRITTEN:
        if key in PROFILE_KEYS_COMMON | PROFILE_KEYS[mode]:
            assert data.get(key) == first.get(key), key
        elif key in first:
            assert key in result.not_copied, (key, result.not_copied)
    kept = {k: v for k, v in first.get("settings", {}).items() if k not in result.not_copied}
    assert data.get("settings", {}) == kept
    assert new.raw_settings == {k: v for k, v in profile.raw_settings.items() if k in kept}


def test_the_file_is_one_comment_line_then_the_keys_in_order():
    """The example: a transcript from a Llama 3.1 base profile, where you type as Partner
    and the model's lines start "You:". The starting profile's comments and its stop line
    aren't copied, and nothing is named, since its stop writes out the default."""
    profile = start(
        "# A comment that isn't copied.\n"
        'description = "Plain text."\n'
        'backend = "llama.cpp"\n'
        'model = "llama-3.1-8b-base"\n'
        'mode = "text"\n'
        'user_name = "User"\n'
        'assistant_name = "Assistant"\n'
        'stop = ["\\nUser:"]\n'
        "use_recommended = true\n"
        "\n"
        "[settings]\n"
        "top_k = 0\n"
        "min_p = 0.0\n"
        "repeat_penalty = 1.0\n"
        "max_tokens = 1024\n"
        "seed = 42\n"
        'samplers = ["top_k", "top_p", "min_p", "temperature"]\n',
        name="llama-3.1-8b-base",
    )
    result = written(
        profile,
        description="A transcript between Partner and You.",
        user_name="Partner",
        assistant_name="You",
    )
    assert result.text == (
        "# Made with New profile, from llama-3.1-8b-base.\n"
        'description = "A transcript between Partner and You."\n'
        'backend = "llama.cpp"\n'
        'model = "llama-3.1-8b-base"\n'
        'mode = "text"\n'
        'user_name = "Partner"\n'
        'assistant_name = "You"\n'
        "use_recommended = true\n"
        "\n"
        "[settings]\n"
        "top_k = 0\n"
        "min_p = 0.0\n"
        "repeat_penalty = 1.0\n"
        "max_tokens = 1024\n"
        "seed = 42\n"
        'samplers = ["top_k", "top_p", "min_p", "temperature"]\n'
    )
    assert result.not_copied == []
    assert loads(result.text).stop == ["\nPartner:"]


def test_the_form_opens_with_the_starting_profile_s_texts():
    """The boxes start from the profile: its system message in chat, its header and names
    in a transcript, its priming in continuation; names default to User and Assistant. The
    description starts empty: the starting profile's would describe another profile."""
    chat = load_profile(REPO, "olmo-3-7b-chat-blank", DEFAULTS)
    assert form_from(chat) == Form(
        mode="chat", system=" ", user_name="User", assistant_name="Assistant"
    )
    assert form_from(chat, "text").mode == "text"
    assert form_from(chat, "text").system == " "
    text = start(
        'backend = "llama.cpp"\nmodel = "m"\nmode = "text"\nuser_name = "Partner"\n'
        'assistant_name = "You"\nheader = "A talk.\\n"\npriming = "Partner: Hi.\\n"\n'
    )
    assert form_from(text) == Form(
        mode="text",
        header="A talk.\n",
        priming="Partner: Hi.\n",
        user_name="Partner",
        assistant_name="You",
    )


def test_an_untouched_chat_form_keeps_the_system_message_and_an_empty_box_writes_none():
    blank = load_profile(REPO, "olmo-3-7b-chat-blank", DEFAULTS)
    assert loads(written(blank).text).system == " "
    emptied = written(blank, system="")
    assert "system" not in tomllib.loads(emptied.text)
    assert loads(emptied.text).system is None


@pytest.mark.parametrize(
    ("mode", "key", "field"),
    [
        ("chat", "system", "system"),
        ("text", "header", "header"),
        ("text", "user_name", "user_name"),
        ("text", "assistant_name", "assistant_name"),
        ("continuation", "priming", "priming_text"),
    ],
)
def test_every_text_loads_back_exactly_as_typed(mode, key, field):
    """Quotes, backslashes, tabs, three quotes, a carriage return and characters outside
    ASCII load back as typed; a text box's text also keeps a leading line break and a
    trailing space. A name can't have outer spaces, so its text has none."""
    typed = TRICKY if key.endswith("_name") else f"\n{TRICKY} "
    profile = load_profile(REPO, "smol-chat", DEFAULTS)
    result = written(profile, mode=mode, **{key: typed})
    assert getattr(loads(result.text), field) == typed
    assert result.text.isascii()
    assert all(line.isprintable() for line in result.text.splitlines())


def test_a_text_read_from_a_file_is_written_inline():
    profile = start(
        'backend = "llama.cpp"\nmodel = "m"\nmode = "chat"\nsystem = { file = "sys.txt" }\n',
        files={"sys.txt": "Be brief.\n"},
    )
    result = written(profile)
    assert tomllib.loads(result.text)["system"] == "Be brief.\n"
    assert 'system = "Be brief.\\u000a"' in result.text.splitlines()
    assert loads(result.text).system == "Be brief.\n"


def test_a_steered_start_leaves_out_steering_and_its_scale_and_names_both():
    profile = start(
        'backend = "transformers"\nmodel = "m"\nmode = "chat"\n\n'
        "[settings]\nsteering_scale = 4.0\ntemperature = 0.5\n\n"
        '[steering]\nfile = "local/vectors/calm.gguf"\nlayers = [18]\n'
    )
    result = written(profile)
    assert "steering" not in result.text
    assert result.not_copied == ["[steering]", "steering_scale"]
    new = loads(result.text)
    assert new.steering is None
    assert new.raw_settings == {"temperature": 0.5}


def test_what_the_form_doesn_t_show_isn_t_copied_and_is_named():
    """Priming messages, [documents], [[track]] and label_set aren't on the form."""
    profile = start(
        'backend = "transformers"\nmodel = "m"\nmode = "chat"\nlabel_set = "moods"\n'
        'priming = [{ role = "user", content = "Hi." }, '
        '{ role = "assistant", content = "Hello." }]\n'
        '\n[documents]\nsearch = ["notes"]\n'
        '\n[[track]]\nfile = "local/vectors/calm.gguf"\nlayers = [18]\n'
    )
    result = written(profile)
    data = tomllib.loads(result.text)
    assert not {"priming", "documents", "track", "label_set"} & set(data)
    assert result.not_copied == ["[[track]]", "[documents]", "label_set", "priming"]
    loads(result.text)


def test_a_transcript_s_priming_isn_t_copied_and_continuation_s_is():
    profile = start(
        'backend = "llama.cpp"\nmodel = "m"\nmode = "text"\nuser_name = "User"\n'
        'assistant_name = "Assistant"\npriming = "User: Hi.\\n"\n'
    )
    text = written(profile)
    assert "priming" not in tomllib.loads(text.text)
    assert text.not_copied == ["priming"]
    continued = written(profile, mode="continuation")
    assert loads(continued.text).priming_text == "User: Hi.\n"
    assert continued.not_copied == []


@pytest.mark.parametrize(
    ("stop", "named"),
    [('["\\nUser:"]', False), ("[]", True), ('["\\nUser:", "###"]', True)],
)
def test_a_transcript_has_no_stop_key_and_a_stop_other_than_the_default_is_named(stop, named):
    profile = start(
        'backend = "llama.cpp"\nmodel = "m"\nmode = "text"\nuser_name = "User"\n'
        f'assistant_name = "Assistant"\nstop = {stop}\n'
    )
    result = written(profile, user_name="Partner")
    assert "stop" not in tomllib.loads(result.text)
    assert loads(result.text).stop == ["\nPartner:"]
    assert ("stop" in result.not_copied) is named


def test_continuation_s_stop_is_named_unless_it_writes_out_none():
    def stop_named(stop: str) -> bool:
        profile = start(
            f'backend = "llama.cpp"\nmodel = "m"\nmode = "continuation"\nstop = {stop}\n'
        )
        result = written(profile)
        assert "stop" not in tomllib.loads(result.text)
        return "stop" in result.not_copied

    assert not stop_named("[]")
    assert stop_named('["\\n\\n"]')


@pytest.mark.parametrize(
    ("prefill", "mode", "kept"),
    [
        ("Sure,", "chat", True),
        ("Well,\\n", "chat", True),
        ("Sure,", "text", True),
        ("Well,\\n", "text", False),  # ends with the start of "\nUser:"
        ("Sure,", "continuation", False),
    ],
)
def test_a_prefill_the_loader_would_refuse_in_the_new_format_is_left_out_and_named(
    prefill, mode, kept
):
    profile = start(
        f'backend = "llama.cpp"\nmodel = "m"\nmode = "chat"\n\n[settings]\nprefill = "{prefill}"\n'
    )
    result = written(profile, mode=mode)
    new = loads(result.text)
    assert new.mode == mode
    assert ("prefill" in new.raw_settings) is kept
    assert ("prefill" in result.not_copied) is not kept


def test_the_format_s_keys_are_absent_and_named_when_the_format_changes():
    profile = load_profile(REPO, "gpt-oss-20b", DEFAULTS)
    result = written(profile, mode="text")
    data = tomllib.loads(result.text)
    assert not {"template_kwargs", "template_date"} & set(data)
    assert {"template_kwargs", "template_date"} <= set(result.not_copied)
    loads(result.text)
