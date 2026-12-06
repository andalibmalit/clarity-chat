"""shortlist.toml and what /profiles says from it: each row's family, checkpoint, weights,
thinking setting and size, the result's models and this computer's memory, and the rows'
order. Every root here is a scratch copy: nothing reads
local/, and every profile or model of "yours" is made up."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from clarity_chat.models import LOCK_FILE, list_profiles, memory_bytes, profiles_result
from clarity_chat.profiles import ConfigError, read_models, read_toml
from clarity_chat.shortlist import SHORTLIST_FILE, read_shortlist
from tests.conftest import FIXTURES, REPO
from tests.test_models import GGUF_MODEL, WEIGHTS_SHA256

INSTRUCT_LINE = "Tuned to follow instructions in a chat."
BASE_LINE = "Pretrained only, not tuned for chat: it continues text."
THINK_LINE = "Tuned to reason before it answers, every time."
SWITCH_OFF = {"key": "enable_thinking", "value": False}
SWITCH_ON = {"key": "enable_thinking", "value": True}
ALWAYS = {"key": None, "value": "always"}
WHY = {  # each checked against its sources before it was written here
    "gemma-4-e4b": "The starter model. Has a thinking switch.",
    "olmo-3-7b": (
        "Fully open: Ai2 releases data, code, weights and checkpoints. Base, Instruct and Think."
    ),
    "llama-3.1-8b": "Base and Instruct. Llama Scope SAEs cover every layer of Base. Gated.",
    "qwen3-8b": "Base, and a post-trained model with a thinking switch.",
    "gpt-oss-20b": "OpenAI's open-weight reasoning model. Chat only, on llama.cpp.",
}

# The shipped profiles in order: each checkpoint's Transformers rows, then its
# llama.cpp rows in the same order, so twins line up; the test model last.
SHIPPED_ORDER = [
    "gemma-4-e4b-official",
    "gemma-4-e4b-official-think",
    "gemma-4-e4b",
    "gemma-4-e4b-think",
    "1a-stock-transformers",
    "1b-blank-transformers",
    "4-raw-instruct-transformers",
    "1a-stock",
    "1b-blank",
    "4-raw-instruct",
    "5-raw-base-transformers",
    "5-raw-base",
    "olmo-3-7b-think",
    "olmo-3-7b-think-llamacpp",
    "llama-3.1-8b-chat-transformers",
    "llama-3.1-8b-chat",
    "llama-3.1-8b-base-transformers",
    "llama-3.1-8b-base",
    "qwen3-8b",
    "qwen3-8b-llamacpp",
    "qwen3-8b-base",
    "qwen3-8b-base-llamacpp",
    "gpt-oss-20b",
    "smol-chat",
    "smol-text",
]

WREN = (
    GGUF_MODEL.format(sha256=WEIGHTS_SHA256)
    .replace("[ready]", "[wren-7b-chat]")
    .replace("ready-Q8_0.gguf", "wren-7b-chat.Q5_K_M.gguf")
    .replace('test/ready"', 'fieldnotes/wren-7b-chat"')
)


def shipped_root(root: Path) -> Path:
    """A scratch root with the shipped config, lock, shortlist, prompts and profiles."""
    for name in ("defaults.toml", "server.toml", "models.toml", LOCK_FILE, SHORTLIST_FILE):
        assert (REPO / name).is_file(), f"no {name}"
        shutil.copy(REPO / name, root / name)
    for name in ("profiles", "prompts"):
        shutil.copytree(REPO / name, root / name)
    return root


def with_yours(root: Path) -> Path:
    """Profiles of yours: a steered copy of 1a-stock-transformers, a chat on a
    model of your own with a template key, and a file that doesn't load."""
    mine = root / "local" / "profiles"
    mine.mkdir(parents=True)
    text = (root / "profiles" / "1a-stock-transformers.toml").read_text(encoding="utf-8")
    text = text.replace("[settings]", "[settings]\nsteering_scale = 4.0")
    steering = f'\n[steering]\nfile = "local/vectors/short.gguf"\nsha256 = "{"0" * 64}"\n'
    (mine / "short-answers.toml").write_text(
        'description = "Chat, steered toward short answers"\n'
        + "\n".join(line for line in text.splitlines() if not line.startswith("description"))
        + "\n"
        + steering,
        encoding="utf-8",
    )
    (root / "local" / "models.toml").write_text(WREN, encoding="utf-8")
    (mine / "wren-chat.toml").write_text(
        'description = "Chat with the model\'s own system message"\n'
        'backend = "llama.cpp"\nmodel = "wren-7b-chat"\nmode = "chat"\n'
        'template_kwargs = { think_mode = "off" }\n',
        encoding="utf-8",
    )
    (mine / "old-draft.toml").write_text(
        'backend = "llama.cpp"\nmodel = "wren-6b"\nmode = "chat"\n', encoding="utf-8"
    )
    return root


def shipped_models():
    """The shipped models.toml's entries alone: never local/models.toml."""
    return read_models(REPO / "models.toml")


def lock() -> dict:
    return json.loads((REPO / LOCK_FILE).read_text(encoding="utf-8"))["models"]


def gguf_size(model: str) -> int | None:
    return lock().get(model, {}).get("gguf", {}).get("size")


def weights_size(model: str) -> int | None:
    entry = lock().get(model, {})
    files = entry.get("weight_files") or [
        f for f in entry.get("source_files", []) if f["file"].endswith(".safetensors")
    ]
    return sum(f["size"] for f in files) or None


# The shipped file, kept honest.


def test_the_shortlist_is_shipped_and_reads():
    assert (REPO / SHORTLIST_FILE).is_file(), f"no {SHORTLIST_FILE}"
    shortlist = read_shortlist(REPO, shipped_models())
    assert [m.family for m in shortlist] == [*WHY, "smollm2-135m"]
    assert {m.family: m.why for m in shortlist if not m.test} == WHY
    assert [m.family for m in shortlist if m.test] == ["smollm2-135m"]


def test_every_shipped_model_with_a_profile_is_in_the_shortlist_once():
    assert (REPO / SHORTLIST_FILE).is_file(), f"no {SHORTLIST_FILE}"
    models = shipped_models()
    listed = [e.model for m in read_shortlist(REPO, models) for e in m.entries]
    assert len(listed) == len(set(listed))
    assert set(listed) <= set(models)
    used = {read_toml(path)["model"] for path in (REPO / "profiles").glob("*.toml")}
    assert used <= set(listed)


@pytest.mark.parametrize(
    ("model", "fixture"),
    [
        ("gemma-4-e4b", "gemma-4-e4b"),
        ("gemma-4-e4b-official", "gemma-4-e4b"),
        ("qwen3-8b", "qwen3-8b"),
    ],
)
def test_each_thinking_default_is_what_the_template_does_without_the_key(model, fixture):
    """The file's default for a switch, set, renders what leaving the key out renders."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    assert (REPO / SHORTLIST_FILE).is_file(), f"no {SHORTLIST_FILE}"
    (entry,) = [
        e for m in read_shortlist(REPO, shipped_models()) for e in m.entries if e.model == model
    ]
    assert entry.thinking is not None and entry.thinking["key"] is not None, entry
    template = (FIXTURES / fixture / "chat_template.jinja").read_text(encoding="utf-8")
    compiled = _compile_jinja_template(template)
    messages = [{"role": "user", "content": "Name a river."}]
    left_out = compiled.render(messages=messages, add_generation_prompt=True)
    switch = {entry.thinking["key"]: entry.thinking["value"]}
    assert compiled.render(messages=messages, add_generation_prompt=True, **switch) == left_out
    flipped = {entry.thinking["key"]: not entry.thinking["value"]}
    assert compiled.render(messages=messages, add_generation_prompt=True, **flipped) != left_out


def test_every_shortlisted_entry_with_a_thinking_switch_is_tested_above():
    assert (REPO / SHORTLIST_FILE).is_file(), f"no {SHORTLIST_FILE}"
    keyed = {
        e.model
        for m in read_shortlist(REPO, shipped_models())
        for e in m.entries
        if e.thinking is not None and e.thinking["key"] is not None
    }
    assert keyed == {"gemma-4-e4b", "gemma-4-e4b-official", "qwen3-8b"}


# /profiles' shape.


def test_profiles_come_transformers_first_in_each_checkpoint_and_yours_after_each_model(tmp_path):
    root = with_yours(shipped_root(tmp_path))
    names = [row["name"] for row in list_profiles(root)]
    olmo_end = names.index("olmo-3-7b-think-llamacpp") + 1
    expected = SHIPPED_ORDER[:olmo_end] + ["short-answers"] + SHIPPED_ORDER[olmo_end:]
    expected.insert(expected.index("smol-chat"), "wren-chat")  # your models, then the test model
    assert names == [*expected, "old-draft"]  # a profile that doesn't load, last


def test_each_row_says_its_family_checkpoint_weights_thinking_and_size(tmp_path):
    root = with_yours(shipped_root(tmp_path))
    rows = {row["name"]: row for row in list_profiles(root)}
    new = ("family", "checkpoint", "weights", "thinking", "size_bytes")

    def facts(name):
        return {key: rows[name].get(key, "missing") for key in new}

    olmo = weights_size("olmo-3-7b-instruct")
    assert facts("1a-stock-transformers") == {
        "family": "olmo-3-7b",
        "checkpoint": "Instruct",
        "weights": "official weights",
        "thinking": None,
        "size_bytes": olmo,
    }
    assert facts("1a-stock") == {
        "family": "olmo-3-7b",
        "checkpoint": "Instruct",
        "weights": "official weights, converted to bf16",
        "thinking": None,
        "size_bytes": 14600642080,
    }
    assert facts("5-raw-base")["checkpoint"] == "Base"
    think = facts("olmo-3-7b-think-llamacpp")
    assert (think["checkpoint"], think["thinking"]) == ("Think", ALWAYS)
    assert think["size_bytes"] == gguf_size("olmo-3-7b-think")
    assert facts("gemma-4-e4b-official") == {
        "family": "gemma-4-e4b",
        "checkpoint": "Instruct",
        "weights": "official weights",
        "thinking": SWITCH_OFF,
        "size_bytes": 15992595884,
    }
    assert facts("gemma-4-e4b-official-think")["thinking"] == SWITCH_ON
    assert facts("gemma-4-e4b-think") == {
        "family": "gemma-4-e4b",
        "checkpoint": "Instruct",
        "weights": "Q4_0, quantized",
        "thinking": SWITCH_ON,
        "size_bytes": gguf_size("gemma-4-e4b"),
    }
    assert facts("qwen3-8b")["thinking"] == SWITCH_OFF
    assert facts("qwen3-8b-base")["thinking"] is None
    assert facts("gpt-oss-20b") == {
        "family": "gpt-oss-20b",
        "checkpoint": None,
        "weights": "MXFP4, as released",
        "thinking": ALWAYS,
        "size_bytes": gguf_size("gpt-oss-20b"),
    }
    assert facts("smol-chat")["family"] == "smollm2-135m"
    # Yours: on a shortlisted model, its facts; on your own model, its file and key as written.
    assert facts("short-answers") == facts("1a-stock-transformers")
    assert rows["short-answers"]["steered"] and rows["short-answers"]["local"]
    assert facts("wren-chat") == {
        "family": None,
        "checkpoint": None,
        "weights": "wren-7b-chat.Q5_K_M.gguf",
        "thinking": {"think_mode": "off"},
        "size_bytes": None,
    }
    assert facts("old-draft") == dict.fromkeys(new)
    assert "wren-6b" in rows["old-draft"]["error"]
    assert all("ndif_checked" not in row for row in rows.values())  # it's the model's


def test_the_result_lists_each_model_and_this_computer_s_memory(tmp_path):
    root = with_yours(shipped_root(tmp_path))
    result = profiles_result(root)
    assert result["profiles"] == list_profiles(root)
    assert result["memory_bytes"] == memory_bytes()
    models = result["models"]
    assert [m["family"] for m in models] == [*WHY, None, "smollm2-135m"]
    assert [m["shortlisted"] for m in models] == [True] * 5 + [False, False]
    olmo = models[1]
    assert olmo == {
        "family": "olmo-3-7b",
        "name": "OLMo 3 7B",
        "why": WHY["olmo-3-7b"],
        "shortlisted": True,
        "entries": [
            {
                "model": "olmo-3-7b-instruct",
                "checkpoint": "Instruct",
                "line": INSTRUCT_LINE,
                "thinking": None,
                "ndif_checked": None,
            },
            {
                "model": "olmo-3-7b-base",
                "checkpoint": "Base",
                "line": BASE_LINE,
                "thinking": None,
                "ndif_checked": None,
            },
            {
                "model": "olmo-3-7b-think",
                "checkpoint": "Think",
                "line": THINK_LINE,
                "thinking": ALWAYS,
                "ndif_checked": None,
            },
        ],
    }
    assert [e["model"] for e in models[0]["entries"]] == ["gemma-4-e4b-official", "gemma-4-e4b"]
    assert models[5] == {
        "family": None,
        "name": "wren-7b-chat",
        "why": None,
        "shortlisted": False,
        "entries": [
            {
                "model": "wren-7b-chat",
                "checkpoint": None,
                "line": None,
                "thinking": None,
                "ndif_checked": None,
            }
        ],
    }
    assert models[6]["name"] == "SmolLM2 135M"


def test_memory_is_this_computer_s_physical_memory():
    if not hasattr(os, "sysconf"):
        assert memory_bytes() is None
        return
    assert memory_bytes() == os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


# A file that is missing or has no model stops /profiles. A TOML error names the line;
# a wrong value names the table and the entry.


def refused(root: Path) -> str:
    """profiles_result's error, which must be a ConfigError: any other ends a page session."""
    try:
        profiles_result(root)
    except Exception as e:  # noqa: BLE001 - which error it is is the point
        error = e
    else:
        pytest.fail("not refused")
    assert isinstance(error, ConfigError), repr(error)
    return str(error)


def broken(root: Path, text: str) -> str:
    (root / SHORTLIST_FILE).write_text(text, encoding="utf-8")
    return refused(root)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        (None, "file not found"),
        ("", "no [[models]] table"),
        ("# Only a comment.\n\n# And another.\n", "no [[models]] table"),
        ("models = []\n", "no [[models]] table"),
    ],
    ids=["missing", "empty", "comments", "no-tables"],
)
def test_a_shortlist_that_is_missing_or_lists_no_model_is_refused(tmp_path, text, words):
    """As a missing models.toml is: the shipped models would otherwise be listed as yours."""
    root = shipped_root(tmp_path)
    (root / SHORTLIST_FILE).unlink()
    if text is not None:
        (root / SHORTLIST_FILE).write_text(text, encoding="utf-8")
    message = refused(root)
    assert message.startswith(str(root / SHORTLIST_FILE)) and words in message, message


def test_a_folder_in_the_file_s_place_is_refused(tmp_path):
    root = shipped_root(tmp_path)
    (root / SHORTLIST_FILE).unlink()
    (root / SHORTLIST_FILE).mkdir()
    assert "file not found" in refused(root)


def test_a_shortlist_that_isn_t_toml_names_the_file_and_line(tmp_path):
    root = shipped_root(tmp_path)
    message = broken(root, '[[models]]\nfamily = "a"\nname = \n')
    assert SHORTLIST_FILE in message and "line 3" in message


SMOL = "smollm2-135m-instruct"
TABLE = '[[models]]\nfamily = "x"\nname = "X"\n'
ENTRY = f'\n[[models.entries]]\nmodel = "{SMOL}"\n'
OTHER = '\n[[models.entries]]\nmodel = "gpt-oss-20b"\n'
IN_X = 'family "x"'
IN_SMOL = f'family "x", entry "{SMOL}"'
THINKING = (
    'thinking is "always" or { key = "TEMPLATE_KEY", default = VALUE }, where VALUE is '
    "true, false, a number or a string."
)

# Each wrong value, and where and what the error says.
WRONG = {
    "table key": (
        TABLE + 'colour = "red"\n',
        IN_X,
        "unknown key 'colour' in a [[models]] table.",
    ),
    "file key": (
        'colour = "red"\n' + TABLE,
        "",
        "unknown key 'colour'. The file holds [[models]] tables only.",
    ),
    "models not tables": ("models = [1]\n", "", "the file holds [[models]] tables only."),
    "no family": ('[[models]]\nname = "X"\n', "[[models]] table 1", "family is a string."),
    "family not a string": (
        TABLE + ENTRY + '\n[[models]]\nfamily = 3\nname = "Y"\n',
        "[[models]] table 2",
        "family is a string.",
    ),
    "no name": ('[[models]]\nfamily = "x"\n', IN_X, "name is a string."),
    "family twice": (
        TABLE + ENTRY + '\n[[models]]\nfamily = "x"\nname = "Y"\n',
        "[[models]] table 2",
        'family "x" is listed twice.',
    ),
    "blank why": (TABLE + 'why = "  "\n', IN_X, "why is a line of text, not blank."),
    "why not a string": (TABLE + "why = 1\n", IN_X, "why is a line of text, not blank."),
    "test not a bool": (TABLE + 'test = "yes"\n', IN_X, "test is true or false."),
    "entries not a list": (TABLE + "entries = 5\n", IN_X, "entries are [[models.entries]] tables."),
    "entry not a table": (
        TABLE + "entries = [1]\n",
        IN_X,
        "entries are [[models.entries]] tables.",
    ),
    "no model": (
        TABLE + '\n[[models.entries]]\ncheckpoint = "Base"\n',
        f"{IN_X}, entry 1",
        "model is a name in models.toml.",
    ),
    "unknown model": (
        TABLE + '\n[[models.entries]]\nmodel = "nowhere"\n',
        f'{IN_X}, entry "nowhere"',
        "model 'nowhere' isn't in models.toml.",
    ),
    "model twice": (
        TABLE + ENTRY + '\n[[models]]\nfamily = "y"\nname = "Y"\n' + ENTRY,
        f'family "y", entry "{SMOL}"',
        f"model {SMOL!r} is listed twice.",
    ),
    "entry key": (TABLE + ENTRY + 'weights = "x"\n', IN_SMOL, "unknown key 'weights'."),
    "checkpoint not a string": (
        TABLE + ENTRY + "checkpoint = 1\n",
        IN_SMOL,
        "checkpoint is a line of text, not blank.",
    ),
    "blank checkpoint": (
        TABLE + ENTRY + 'checkpoint = ""\n',
        IN_SMOL,
        "checkpoint is a line of text, not blank.",
    ),
    "blank line": (TABLE + ENTRY + 'line = " "\n', IN_SMOL, "line is a line of text, not blank."),
    "some checkpoints": (
        TABLE + ENTRY + 'checkpoint = "Instruct"\n' + OTHER,
        IN_X,
        "either every entry has a checkpoint or none has.",
    ),
    "thinking word": (TABLE + ENTRY + 'thinking = "sometimes"\n', IN_SMOL, THINKING),
    "thinking key": (
        TABLE + ENTRY + 'thinking = { key = "a-b", default = true }\n',
        IN_SMOL,
        THINKING,
    ),
    "thinking extra key": (
        TABLE + ENTRY + 'thinking = { key = "a", default = true, on = 1 }\n',
        IN_SMOL,
        THINKING,
    ),
    "thinking date": (
        TABLE + ENTRY + 'thinking = { key = "a", default = 2026-01-01 }\n',
        IN_SMOL,
        THINKING,
    ),
    "ndif_checked not a date": (
        TABLE + ENTRY + 'ndif_checked = "2026-12-06"\n',
        IN_SMOL,
        "ndif_checked is a date, such as 2026-12-06.",
    ),
}


@pytest.mark.parametrize(("text", "where", "problem"), WRONG.values(), ids=WRONG.keys())
def test_a_wrong_value_names_the_table_and_entry_not_a_line(tmp_path, text, where, problem):
    """tomllib gives no positions, so the error names the [[models]] table, by family or
    place, and the entry, by model or place."""
    root = shipped_root(tmp_path)
    message = broken(root, text)
    where = f", {where}" if where else ""
    assert message == f"{root / SHORTLIST_FILE}{where}: {problem}"


def test_a_model_of_your_own_can_t_join_a_shipped_family(tmp_path):
    """The file names shipped models only, so your models are never grouped with them."""
    root = with_yours(shipped_root(tmp_path))
    shipped = (root / SHORTLIST_FILE).read_text(encoding="utf-8")
    yours = '\n[[models.entries]]\nmodel = "wren-7b-chat"\n'
    olmo_end = shipped.index("[[models]]", shipped.index('family = "olmo-3-7b"'))
    message = broken(root, shipped[:olmo_end] + yours + "\n" + shipped[olmo_end:])
    assert message == (
        f'{root / SHORTLIST_FILE}, family "olmo-3-7b", entry "wren-7b-chat": '
        "model 'wren-7b-chat' isn't in models.toml."
    )


def test_a_model_with_no_entries_is_listed_with_none(tmp_path):
    root = shipped_root(tmp_path)
    shipped = (root / SHORTLIST_FILE).read_text(encoding="utf-8")
    later = '\n[[models]]\nfamily = "later"\nname = "Later"\nwhy = "Not yet fetched."\n'
    (root / SHORTLIST_FILE).write_text(later + shipped, encoding="utf-8")
    models = profiles_result(root)["models"]
    assert models[0] == {
        "family": "later",
        "name": "Later",
        "why": "Not yet fetched.",
        "shortlisted": True,
        "entries": [],
    }
