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
from clarity_chat.profiles import ConfigError, load_models, read_toml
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
    shortlist = read_shortlist(REPO, load_models(REPO))
    assert [m.family for m in shortlist] == [*WHY, "smollm2-135m"]
    assert {m.family: m.why for m in shortlist if not m.test} == WHY
    assert [m.family for m in shortlist if m.test] == ["smollm2-135m"]


def test_every_shipped_model_with_a_profile_is_in_the_shortlist_once():
    assert (REPO / SHORTLIST_FILE).is_file(), f"no {SHORTLIST_FILE}"
    models = load_models(REPO)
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
        e for m in read_shortlist(REPO, load_models(REPO)) for e in m.entries if e.model == model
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
        for m in read_shortlist(REPO, load_models(REPO))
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


def test_a_root_with_no_shortlist_lists_every_model_as_yours(fetched_root):
    """A copy without the file: nothing is shortlisted, and every row still loads."""
    result = profiles_result(fetched_root)
    assert result["profiles"] and all(row["error"] is None for row in result["profiles"])
    assert all(row.get("family", "missing") is None for row in result["profiles"])
    assert not any(m["shortlisted"] for m in result["models"])


# A broken file stops /profiles with one error naming the file and the line.


def broken(root: Path, text: str) -> str:
    (root / SHORTLIST_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        profiles_result(root)
    return str(caught.value)


def test_a_shortlist_that_isn_t_toml_names_the_file_and_line(tmp_path):
    root = shipped_root(tmp_path)
    message = broken(root, '[[models]]\nfamily = "a"\nname = \n')
    assert SHORTLIST_FILE in message and "line 3" in message


@pytest.mark.parametrize(
    ("text", "words"),
    [
        (
            '[[models]]\nfamily = "x"\nname = "X"\n\n[[models.entries]]\nmodel = "nowhere"\n',
            "nowhere",
        ),
        ('[[models]]\nfamily = "x"\nname = "X"\ncolour = "red"\n', "colour"),
        ('[[models]]\nfamily = "x"\n', "name"),
        (
            '[[models]]\nfamily = "x"\nname = "X"\n\n[[models.entries]]\n'
            'model = "smollm2-135m-instruct"\nthinking = "sometimes"\n',
            "thinking",
        ),
    ],
)
def test_a_shortlist_entry_that_can_t_be_read_names_the_file_and_line(tmp_path, text, words):
    root = shipped_root(tmp_path)
    message = broken(root, text)
    assert SHORTLIST_FILE in message and words in message and "line " in message
