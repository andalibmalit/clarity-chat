from __future__ import annotations

import os
import tomllib
from pathlib import Path

import pytest

from clarity_chat.profiles import (
    DOCUMENTS_KEYS,
    PROFILE_KEYS_COMMON,
    PROFILE_KEYS_TEXT,
    SETTING_NAMES,
    ConfigError,
    check_chat_key,
    check_commit,
    check_ctx_size,
    check_flags,
    check_server_flags,
    load_defaults,
    load_models,
    load_profile,
    load_server_config,
    resolve_settings,
    steering_path,
)
from tests.test_meaning import raised


def write_profile(root, name, text):
    (root / "profiles" / f"{name}.toml").write_text(text, encoding="utf-8")


BASE = (
    'backend = "llama.cpp"\nmodel = "tiny"\nmode = "text"\nuser_name = "U"\nassistant_name = "A"\n'
)


def test_defaults_cover_every_setting_with_neutral_values(root):
    defaults = load_defaults(root)
    assert defaults["temperature"] == 1.0
    assert defaults["top_k"] == 0
    assert defaults["top_p"] == 1.0
    assert defaults["seed"] == 42


def test_defaults_missing_settings_name_them_in_words(root):
    path = root / "defaults.toml"
    text = path.read_text(encoding="utf-8")
    for line in ("top_k = 0 ", "min_p = 0.0 "):
        assert text.count(line) == 1
        text = text.replace(line, "# " + line)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_defaults(root)
    assert str(refused.value) == f"{path}: missing a neutral value for top_k and min_p."


def test_a_profile_without_a_seed_gets_42_from_the_defaults(root):
    (root / "profiles" / "noseed.toml").write_text(BASE, encoding="utf-8")
    seed = load_profile(root, "noseed", load_defaults(root)).settings["seed"]
    assert (seed.value, seed.origin) == (42, "default")


def test_settings_come_from_profile_then_defaults_with_origins(root):
    profile = load_profile(root, "text", load_defaults(root))
    assert profile.settings["temperature"].value == 0.6
    assert profile.settings["temperature"].origin == "profile"
    assert profile.settings["repeat_penalty"].value == 1.0
    assert profile.settings["repeat_penalty"].origin == "default"
    assert profile.settings["min_p"].origin == "default"


def test_a_profile_can_describe_itself_in_one_line(root):
    path = root / "profiles" / "described.toml"
    path.write_text('description = "A made-up model, for tests."\n' + BASE, encoding="utf-8")
    assert load_profile(root, "described", load_defaults(root)).description == (
        "A made-up model, for tests."
    )
    assert load_profile(root, "text", load_defaults(root)).description is None


@pytest.mark.parametrize("value", ["3", "true", '"two\\nlines"', '""', '"  "'])
def test_a_description_must_be_one_line_of_text(root, value):
    path = root / "profiles" / "described.toml"
    path.write_text(f"description = {value}\n" + BASE, encoding="utf-8")
    with pytest.raises(ConfigError, match="description must be one line of text"):
        load_profile(root, "described", load_defaults(root))


def said(names) -> str:
    """Names as a sentence lists them: "a, b and c"."""
    names = list(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def test_unknown_setting_name_is_rejected(root):
    write_profile(root, "typo", BASE + "[settings]\ntemprature = 0.5\n")
    known = said(SETTING_NAMES)
    with pytest.raises(ConfigError, match=f"unknown setting 'temprature'. Known: {known}.$"):
        load_profile(root, "typo", load_defaults(root))


def test_unknown_profile_key_is_rejected(root):
    write_profile(root, "typo", BASE + 'system = "hi"\n')  # system is a chat-mode key
    with pytest.raises(ConfigError, match="unknown key system for a text-mode profile"):
        load_profile(root, "typo", load_defaults(root))


def test_non_neutral_setting_needs_its_sampler(root):
    write_profile(root, "p", BASE + '[settings]\ntop_k = 40\nsamplers = ["top_p", "temperature"]\n')
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "p", load_defaults(root))
    assert str(refused.value).endswith(
        "top_k = 40 (from profile) has no effect, because top_k isn't in samplers (top_p and "
        "temperature). Add top_k to samplers or set top_k = 0."
    ), refused.value


def test_penalties_sampler_covers_repeat_presence_frequency(root):
    write_profile(
        root, "p", BASE + '[settings]\npresence_penalty = 0.5\nsamplers = ["temperature"]\n'
    )
    with pytest.raises(ConfigError, match="because penalties isn't in samplers \\(temperature\\)"):
        load_profile(root, "p", load_defaults(root))


def test_neutral_settings_are_fine_without_their_sampler(root):
    defaults = load_defaults(root)
    settings = resolve_settings({"samplers": ["temperature"]}, defaults, "test")
    assert settings["top_k"].value == 0


def test_a_default_that_is_not_neutral_also_needs_its_sampler(root):
    defaults = {**load_defaults(root), "top_k": 40}
    with pytest.raises(ConfigError, match="from default"):
        resolve_settings({"samplers": ["temperature"]}, defaults, "test")


CHAT = 'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\n'


@pytest.mark.parametrize(
    "text, said",
    [
        (BASE + "header = true\n", 'header must be a string or { file = "..." }, got true.'),
        (
            BASE.replace('mode = "text"', 'mode = "poem"'),
            'mode must be "chat", "text" or "continuation", got "poem".',
        ),
        (
            BASE.replace('mode = "text"\n', ""),
            'mode must be "chat", "text" or "continuation", got none.',
        ),
        (BASE.replace('"llama.cpp"', '"vllm"'), 'backend must be "llama.cpp" or "transformers".'),
        (
            BASE + 'description = ["two", "lines"]\n',
            'description must be one line of text, got ["two", "lines"].',
        ),
        (
            BASE + '[settings]\nsamplers = "top_k"\n',
            'samplers must be a list of names, got "top_k".',
        ),
        (
            BASE + '[settings]\ntemperature = "warm"\n',
            'temperature must be a number >= 0, got "warm".',
        ),
        (
            CHAT + 'priming = [{ role = "system", content = "Hi" }]\n',
            'priming message 1 must be a table with exactly role ("user" or "assistant") and '
            'content (a string), got { role = "system", content = "Hi" }.',
        ),
        (
            BASE + "[settings]\ntop_k = 40\nsamplers = []\n",
            "top_k = 40 (from profile) has no effect, because samplers is empty. Add top_k to "
            "samplers or set top_k = 0.",
        ),
    ],
)
def test_a_profile_s_refusal_names_the_value_as_written(root, text, said):
    """A value in a refusal reads as the file would write it: "text", true, none, a list or
    a table, not Python's 'text', True, None or dict."""
    write_profile(root, "p", text)
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "p", load_defaults(root))
    assert str(refused.value).endswith(said), refused.value


@pytest.mark.parametrize(
    "check, said",
    [
        (
            lambda: check_ctx_size("big", "/set"),
            '/set: ctx_size must be a positive integer, got "big".',
        ),
        (
            lambda: check_chat_key("budget", "lots", "/set:"),
            '/set: budget must be a positive whole number of tokens, got "lots".',
        ),
        (
            lambda: check_chat_key("min_similarity", "0.5", "/set:"),
            '/set: min_similarity must be a number from -1 to 1, got "0.5".',
        ),
        (
            lambda: check_commit("main", "server.toml llama_cpp_commit"),
            'server.toml llama_cpp_commit must be a full 40-character commit hash, got "main".',
        ),
        (
            lambda: check_flags({"threads": "auto"}, "server.toml"),
            "server.toml: flag 'threads' must be explicit, not \"auto\".",
        ),
    ],
)
def test_a_setting_s_refusal_names_the_value_as_written(check, said):
    with pytest.raises(ConfigError) as refused:
        check()
    assert str(refused.value) == said


def test_a_commit_hash_with_a_line_break_after_it_is_refused():
    with pytest.raises(ConfigError, match="must be a full 40-character commit hash"):
        check_commit("0" * 40 + "\n", "server.toml llama_cpp_commit")


def test_a_required_flag_s_refusal_names_both_values_as_written(root):
    flags = {**load_server_config(root).flags, "fit": "on"}
    with pytest.raises(ConfigError) as refused:
        check_server_flags(flags, "server.toml")
    assert str(refused.value) == 'server.toml: fit must be "off", got "on".'


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("top_p", 1.5),
        ("min_p", -0.1),
        ("temperature", -1),
        ("top_k", 1.5),
        ("top_k", True),
        ("max_tokens", 0),
        ("seed", -1),
        ("seed", 2**32 - 1),  # llama.cpp reads this as "random"
        ("seed", "lucky"),
        ("repeat_penalty", 0),
        ("samplers", ["top_k", "typo"]),
        ("samplers", ["top_k", "top_k"]),
    ],
)
def test_bad_values_are_rejected(root, setting, value):
    import json

    write_profile(root, "p", BASE + f"[settings]\n{setting} = {json.dumps(value)}\n")
    with pytest.raises(ConfigError):
        load_profile(root, "p", load_defaults(root))


ESCAPE = "a\x1b[2Jb"  # a folder or file name that would clear the terminal


def unreadable_profile(root):
    folder = root / ESCAPE
    folder.mkdir()
    (folder / "p.toml").write_text("mode = ", encoding="utf-8")
    load_profile(root, str(folder / "p.toml"), load_defaults(root))


def missing_header(root):
    write_profile(root, "p", BASE + 'header = { file = "a\\u001b[2Jb.txt" }\n')
    load_profile(root, "p", load_defaults(root))


def in_both_folders(root):
    write_profile(root, ESCAPE, BASE)
    (root / "local" / "profiles").mkdir(parents=True)
    (root / "local" / "profiles" / f"{ESCAPE}.toml").write_text(BASE, encoding="utf-8")
    load_profile(root, ESCAPE, load_defaults(root))


def not_in_this_folder(root):
    load_profile(root / ESCAPE, "p", load_defaults(root))


def no_defaults_here(root):
    load_defaults(root / ESCAPE)


def steering_outside(root):
    (root / ESCAPE).mkdir()
    steering_path(root / ESCAPE, "/etc/hosts", "p")


@pytest.mark.parametrize(
    "refused",
    [
        unreadable_profile,
        missing_header,
        in_both_folders,
        not_in_this_folder,
        no_defaults_here,
        steering_outside,
    ],
)
def test_a_profile_s_refusal_escapes_the_control_characters_in_a_path(root, refused):
    """A path in a refusal prints as shown() gives it, so a file or folder name can't send
    the terminal escape sequences."""
    with pytest.raises(ConfigError) as e:
        refused(root)
    said = str(e.value)
    assert "\x1b" not in said
    assert "a\\x1b[2Jb" in said


def test_files_are_read_byte_for_byte_relative_to_the_profile(root):
    (root / "prompts").mkdir()
    (root / "prompts" / "header.txt").write_bytes(b"Line one\r\nline two\n\n")
    write_profile(root, "p", BASE + 'header = { file = "../prompts/header.txt" }\n')
    profile = load_profile(root, "p", load_defaults(root))
    assert profile.header == "Line one\r\nline two\n\n"
    assert profile.to_json()["files"] == {"../prompts/header.txt": "Line one\r\nline two\n\n"}


def test_missing_file_is_an_error(root):
    write_profile(root, "p", BASE + 'header = { file = "nope.txt" }\n')
    with pytest.raises(ConfigError, match="not found"):
        load_profile(root, "p", load_defaults(root))


def test_text_mode_stop_is_newline_user_name(root):
    profile = load_profile(root, "text", load_defaults(root))
    assert profile.stop == ["\nUser:"]
    assert getattr(profile, "stop_origin", None) == "default"  # no key: from user_name


@pytest.mark.parametrize(
    ("line", "stop"),
    [
        ('stop = ["\\nQ:", "###"]', ["\nQ:", "###"]),
        ("stop = []", []),
        ('stop = ["\\nU:"]', ["\nU:"]),
    ],
)
def test_a_text_profile_s_stop_key_sets_or_clears_the_stop_strings(root, line, stop):
    """Written, the key replaces the default from user_name, even when it says the same."""
    write_profile(root, "p", BASE + line + "\n")
    assert raised(lambda: load_profile(root, "p", load_defaults(root))) is None
    profile = load_profile(root, "p", load_defaults(root))
    assert (profile.stop, getattr(profile, "stop_origin", None)) == (stop, "profile")


@pytest.mark.parametrize(
    "line", ['stop = "\\nU:"', 'stop = [""]', "stop = [1]", 'stop = ["a", "a"]', "stop = {}"]
)
def test_a_stop_key_must_be_a_list_of_different_strings(root, line):
    write_profile(root, "p", BASE + line + "\n")
    with pytest.raises(ConfigError, match="stop must be a list of different, non-empty strings"):
        load_profile(root, "p", load_defaults(root))


def test_a_chat_profile_has_no_stop_key(root):
    """Clarity sends no stop string in chat mode: the template's end token ends a reply."""
    write_profile(root, "c", CHAT + 'stop = ["x"]\n')
    with pytest.raises(ConfigError, match="unknown key stop for a chat-mode profile"):
        load_profile(root, "c", load_defaults(root))


SHIPPED = Path(__file__).resolve().parents[1] / "profiles"


@pytest.mark.parametrize(
    "path",
    [p for p in sorted(SHIPPED.glob("*.toml")) if 'mode = "text"' in p.read_text("utf-8")],
    ids=lambda p: p.stem,
)
def test_each_shipped_text_profile_writes_its_stop_string(path):
    """So a reader of the file sees where replies are cut, and can change it there."""
    data = tomllib.loads(path.read_text("utf-8"))
    assert data.get("stop") == [f"\n{data['user_name']}:"]


def test_profile_records_its_toml_text(root):
    profile = load_profile(root, "text", load_defaults(root))
    # Byte for byte: on Windows the file has CRLF, and the record keeps it.
    raw = (root / "profiles" / "text.toml").read_bytes().decode("utf-8")
    assert profile.to_json()["toml"] == raw


def test_models_need_full_commit_hashes(root):
    (root / "models.toml").write_text(
        '[m]\nroute = "convert"\nrepo = "a/b"\nrevision = "main"\n'
        'tokenizer_repo = "a/b"\ntokenizer_revision = "main"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="40-character commit"):
        load_models(root)


def test_server_config_builds_flags(root):
    config = load_server_config(root)
    argv = config.flag_argv()
    assert argv[argv.index("--ctx-size") + 1] == "8192"
    assert "--no-context-shift" in argv
    assert "--swa-full" not in argv  # false: left out
    assert config.ctx_size == 8192


@pytest.mark.parametrize(
    "line",
    [
        "gpu-layers = 10",  # an alias of n-gpu-layers
        "grp-attn-n = 4",
        'override-tensor = "blk.0=CPU"',
        "special = true",
        'docker-repo = "a/b"',
        # Flags Clarity sets itself, or that would change the model or how it runs.
        'model = "x.gguf"',
        'hf-repo = "a/b"',
        "context-shift = true",
        'api-key-file = "keys.txt"',
        "webui = true",
        'lora-scaled = "a.gguf:0.5"',
        'control-vector-scaled = "v.gguf:4"',
        "-c = 4096",
    ],
)
def test_server_config_refuses_flags_outside_the_allowed_list(root, line):
    path = root / "server.toml"
    path.write_text(path.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="allowed list"):
        load_server_config(root)


def test_server_config_names_its_keys_in_words(root):
    path = root / "server.toml"
    text = path.read_text(encoding="utf-8")
    keys = "flags, llama_cpp_commit, llama_cpp_dir and startup_timeout_s"
    path.write_text("bogus = 1\n" + text, encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_server_config(root)
    assert str(refused.value) == f"{path}: needs exactly the keys {keys}; unknown: bogus."
    path.write_text(text.replace("startup_timeout_s = 300\n", ""), encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_server_config(root)
    assert str(refused.value) == f"{path}: needs exactly the keys {keys}; unknown: none."


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('flash-attn = "on"', 'flash-attn = "auto"', "explicit"),
        ('fit = "off"', 'fit = "on"', "fit must be"),
        ("parallel = 1", "parallel = 2", "parallel must be"),
        ("ctx-size = 8192\n", "", "must set ctx-size explicitly"),
        ("log-verbosity = 4 ", "log-verbosity = 3 ", "at least 4"),
        # False == 0 in Python
        ("cache-ram = 0", "cache-ram = false", "give cache-ram a value, not true or false"),
        ("threads = 8\n", "threads = false\n", "positive integer"),
        ('n-gpu-layers = "all"', "n-gpu-layers = -1", "explicit"),
        # false would leave the flag out, so llama.cpp's default would decide
        ("no-kv-unified = true", "no-kv-unified = false", "must be true"),
        ("no-kv-unified = true", "kv-unified = false", "must be true"),
        ("no-jinja = true", "no-jinja = false", "must be true"),
        # llama-server reads 0 or less as "every core", which depends on the machine
        ("threads = 8\n", "threads = 0\n", "positive integer"),
        ("threads-batch = 8", "threads-batch = -2", "positive integer"),
    ],
)
def test_server_config_requires_explicit_values(root, old, new, message):
    path = root / "server.toml"
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_server_config(root)


REQUIRE = "CLARITY_REQUIRE_LLAMA_CPP_DIR"


def test_server_config_refuses_a_llama_cpp_dir_the_environment_doesn_t_allow(
    root, tmp_path_factory, monkeypatch
):
    """The QA drivers run Clarity outside the agent's sandbox and check server.toml first; an agent
    could rewrite it between the check and Clarity's read, and Clarity runs
    `llama_cpp_dir`/build/bin/llama-server. The variable names the one folder allowed."""
    allowed = tmp_path_factory.mktemp("checkout") / "vendor" / "llama.cpp"
    monkeypatch.setenv(REQUIRE, str(allowed))
    with pytest.raises(ConfigError) as caught:
        load_server_config(root)
    message = str(caught.value)
    assert str(root / "vendor" / "llama.cpp") in message
    assert str(allowed) in message
    assert REQUIRE in message


def test_server_config_allows_the_required_dir_however_a_link_reaches_it(
    root, tmp_path_factory, monkeypatch
):
    real = root / "vendor" / "llama.cpp"
    real.mkdir(parents=True)
    link = tmp_path_factory.mktemp("elsewhere") / "llama.cpp"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv(REQUIRE, str(link))  # links followed, both sides
    assert load_server_config(root).llama_cpp_dir == real.resolve()


@pytest.mark.parametrize("value", ["", "vendor/llama.cpp"])
def test_the_required_dir_must_be_an_absolute_path(root, monkeypatch, value):
    """Relative to what would be a guess: the folder Clarity started in, or the root."""
    monkeypatch.setenv(REQUIRE, value)
    with pytest.raises(ConfigError, match=f"{REQUIRE} must be an absolute path"):
        load_server_config(root)


def test_server_config_is_unchanged_without_the_variable(root, monkeypatch):
    monkeypatch.delenv(REQUIRE, raising=False)
    assert load_server_config(root).llama_cpp_dir == (root / "vendor" / "llama.cpp").resolve()


@pytest.mark.parametrize("line", ["temperature = nan", "presence_penalty = inf", "top_p = -inf"])
def test_non_finite_numbers_are_rejected(root, line):
    write_profile(root, "p", BASE + f"[settings]\n{line}\n")
    with pytest.raises(ConfigError):
        load_profile(root, "p", load_defaults(root))


@pytest.mark.parametrize("key", ["tokenize", "add_generation_prompt", "chat_template"])
def test_template_kwargs_cannot_override_what_clarity_sets(root, key):
    chat = 'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\n'
    write_profile(root, "p", chat + f'[template_kwargs]\n{key} = "x"\n')
    with pytest.raises(ConfigError, match="can't set"):
        load_profile(root, "p", load_defaults(root))


def test_your_own_profiles_live_in_local_profiles(root):
    own = root / "local" / "profiles"
    own.mkdir(parents=True)
    text = (root / "profiles" / "text.toml").read_text(encoding="utf-8")
    (own / "mine.toml").write_text(text, encoding="utf-8")
    profile = load_profile(root, "mine", load_defaults(root))
    assert profile.path == own / "mine.toml"
    assert load_profile(root, "text", load_defaults(root)).path == root / "profiles" / "text.toml"


def test_a_name_in_both_profile_folders_is_an_error(root):
    own = root / "local" / "profiles"
    own.mkdir(parents=True)
    (own / "text.toml").write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="Rename one of them"):
        load_profile(root, "text", load_defaults(root))


@pytest.mark.parametrize("how", ["relative", "absolute", "symlink"])
def test_a_prompt_file_outside_the_project_folder_is_refused(root, how):
    """A profile from someone else mustn't put, say, ~/.ssh/id_rsa into a prompt and a log."""
    outside = root.parent / f"{root.name}-outside.txt"
    outside.write_text("secret", encoding="utf-8")
    if how == "relative":
        ref = f"../../{outside.name}"
    elif how == "absolute":
        ref = outside.as_posix()
    else:
        if os.name == "nt":  # creating a symlink needs extra rights on Windows
            return
        (root / "prompts").mkdir()
        (root / "prompts" / "link.txt").symlink_to(outside)
        ref = "../prompts/link.txt"
    write_profile(root, "p", BASE + f'header = {{ file = "{ref}" }}\n')
    with pytest.raises(ConfigError, match="outside the project folder"):
        load_profile(root, "p", load_defaults(root))


DEEP = "x = " + "[" * 2000 + "]" * 2000 + "\n"  # tomllib raises RecursionError here


@pytest.mark.parametrize("load", ["read_toml", "load_profile", "priming"])
def test_a_toml_file_nested_too_deeply_is_refused(root, load):
    """read_toml and load_profile, for a profile or its priming file, refuse it with a
    sentence, not a traceback."""
    from clarity_chat.profiles import load_defaults, read_toml

    if load == "priming":  # a priming file is TOML too
        (root / "profiles" / "deep-priming.toml").write_text(DEEP, encoding="utf-8")
        priming = 'priming = { file = "deep-priming.toml" }\n'
        write_profile(
            root, "deep", 'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\n' + priming
        )
    else:
        write_profile(root, "deep", DEEP)
    path = root / "profiles" / "deep.toml"
    try:
        if load == "read_toml":
            got = read_toml(path)
        else:
            got = load_profile(root, "deep", load_defaults(root))
    except Exception as e:
        got = e
    assert isinstance(got, ConfigError), f"not refused: {got!r}"
    assert str(got).startswith(f"{path}: " + ("priming file: " if load == "priming" else ""))


def test_a_typed_setting_nested_too_deeply_is_refused():
    """/set reads its value as TOML, so ~2,000 brackets would raise RecursionError and end the
    session."""
    from clarity_chat.profiles import parse_setting

    try:
        got = parse_setting("temperature", "[" * 2000 + "]" * 2000, "/set")
    except Exception as e:
        got = e
    assert isinstance(got, ConfigError), f"not refused: {got!r}"


def test_unknown_profile_keys_are_named_in_words(root):
    write_profile(root, "odd", BASE + "bogus = 1\nzany = 2\n")
    allowed = said(sorted(PROFILE_KEYS_COMMON | PROFILE_KEYS_TEXT))
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "odd", load_defaults(root))
    assert str(refused.value).endswith(
        f"unknown keys bogus and zany for a text-mode profile. Allowed: {allowed}."
    )


def test_one_unknown_profile_key_is_named_as_one(root):
    write_profile(root, "odd", BASE + "bogus = 1\n")
    allowed = said(sorted(PROFILE_KEYS_COMMON | PROFILE_KEYS_TEXT))
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "odd", load_defaults(root))
    assert str(refused.value).endswith(
        f"unknown key bogus for a text-mode profile. Allowed: {allowed}."
    ), str(refused.value)


def test_an_unknown_key_with_a_space_is_written_as_toml_writes_it(root):
    write_profile(root, "odd", BASE + '"my key" = 1\n')
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "odd", load_defaults(root))
    assert ': unknown key "my key" for a text-mode profile.' in str(refused.value)


def test_unknown_documents_keys_are_named_in_words(root):
    from tests.conftest import CHAT_PROFILE

    write_profile(root, "odd", CHAT_PROFILE + "\n[documents]\nbogus = 1\nzany = 2\n")
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "odd", load_defaults(root))
    assert str(refused.value).endswith(
        f"[documents] has unknown keys bogus and zany. Allowed: {said(sorted(DOCUMENTS_KEYS))}."
    )


def test_one_unknown_documents_key_is_named_as_one(root):
    from tests.conftest import CHAT_PROFILE

    write_profile(root, "odd", CHAT_PROFILE + "\n[documents]\nbogus = 1\n")
    with pytest.raises(ConfigError) as refused:
        load_profile(root, "odd", load_defaults(root))
    assert str(refused.value).endswith(
        f"[documents] has an unknown key bogus. Allowed: {said(sorted(DOCUMENTS_KEYS))}."
    ), str(refused.value)
