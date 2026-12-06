"""/profiles in a terminal chat: each model with its why line, the values all its profiles
share, a heading per checkpoint, each profile with the values that differ and its size, yours
last; then the profiles that don't load, this computer's memory and what isn't checked. Every
root is a scratch copy, and every profile or model of yours is made up."""

from __future__ import annotations

from typing import Any

import pytest

from clarity_chat.cli import format_profiles
from clarity_chat.models import larger_than_memory, profiles_result
from tests.test_shortlist import gguf_size, shipped_root, with_yours

GB32 = 32 * 1024**3  # what a 32 GB Mac reports: 34,359,738,368 bytes
MARK = ", larger than this computer's memory"
CAVEAT = (
    "A row without the mark can still be refused when it starts, since the GPU can use only "
    "part of it."
)
OLMO = (
    "OLMo 3 7B: Fully open: Ai2 releases data, code, weights and checkpoints. Base, Instruct "
    "and Think."
)
LLAMA = "Llama 3.1 8B: Base and Instruct. Llama Scope SAEs cover every layer of Base. Gated."
BF16 = (
    "  All of these: llama.cpp, official weights, converted to bf16, unless a line says otherwise"
)
SMOL = "(not fetched: clarity fetch smollm2-135m-instruct)"


@pytest.fixture
def frame(tmp_path) -> tuple[dict[str, Any], dict[str, str]]:
    """/profiles' result on the shipped files and three profiles of yours, on a 32 GB Mac,
    with nothing fetched (whatever this computer's caches hold); and each profile's
    description."""
    result = profiles_result(with_yours(shipped_root(tmp_path)))
    result["memory_bytes"] = GB32
    for row in result["profiles"]:
        row["fetched"] = False
    return result, {row["name"]: row["description"] for row in result["profiles"]}


def section(text: str, first: str, end: str) -> list[str]:
    lines = text.splitlines()
    assert first in lines, f"no line {first!r}"
    start = lines.index(first)
    return lines[start : lines.index(end, start + 1)]


def test_a_model_with_several_checkpoints_heads_each_and_tags_what_differs(frame):
    result, about = frame
    text = format_profiles(result)

    def row(name: str, tags: str, model: str = "olmo-3-7b-instruct") -> str:
        return f"    {name} ({tags}) (not fetched: clarity fetch {model}): {about[name]}"

    hf, gguf = "Transformers, official weights", "llama.cpp, official weights, converted to bf16"
    assert section(text, OLMO, LLAMA) == [
        OLMO,
        "  Instruct: tuned to follow instructions in a chat",
        row("1a-stock-transformers", f"{hf}, chat, 14.6 GB"),
        row("1b-blank-transformers", f"{hf}, chat, 14.6 GB"),
        row("4-raw-instruct-transformers", f"{hf}, plain text, 14.6 GB"),
        row("1a-stock", f"{gguf}, chat, 14.6 GB"),
        row("1b-blank", f"{gguf}, chat, 14.6 GB"),
        row("4-raw-instruct", f"{gguf}, plain text, 14.6 GB"),
        "  Base: pretrained only, not tuned for chat: it continues text",
        row("5-raw-base-transformers", f"{hf}, plain text, 14.6 GB", "olmo-3-7b-base"),
        row("5-raw-base", f"{gguf}, plain text, 14.6 GB", "olmo-3-7b-base"),
        "  Think: tuned to reason before it answers, every time",
        row("olmo-3-7b-think", f"{hf}, chat, thinks, always, 14.6 GB", "olmo-3-7b-think"),
        row(
            "olmo-3-7b-think-llamacpp", f"{gguf}, chat, thinks, always, 14.6 GB", "olmo-3-7b-think"
        ),
        "  Yours",
        row("short-answers", f"Instruct, steered, {hf}, chat, 14.6 GB"),
    ]


def test_values_every_profile_of_a_model_has_are_said_once(frame):
    result, about = frame
    text = format_profiles(result)
    lines = section(text, "Gemma 4 E4B: The starter model. Has a thinking switch.", OLMO)
    assert lines[:4] == [
        "Gemma 4 E4B: The starter model. Has a thinking switch.",
        "  All of these: Instruct, chat, unless a line says otherwise",
        "    gemma-4-e4b-official (Transformers, official weights, thinking off, 16.0 GB) "
        f"(not fetched: clarity fetch gemma-4-e4b-official): {about['gemma-4-e4b-official']}",
        "    gemma-4-e4b-official-think (Transformers, official weights, thinking on, 16.0 GB) "
        f"(not fetched: clarity fetch gemma-4-e4b-official): {about['gemma-4-e4b-official-think']}",
    ]
    assert lines[5].startswith(
        "    gemma-4-e4b-think (llama.cpp, Q4_0, quantized, thinking on, 4.6 GB)"
    )
    assert BF16 in text.splitlines()
    assert "Its weights differ from the official release." not in text  # the tag says it


def test_a_model_with_one_profile_tags_everything_and_shares_nothing(frame):
    result, about = frame
    lines = format_profiles(result).splitlines()
    model = "gpt-oss-20b: OpenAI's open-weight reasoning model. Chat only, on llama.cpp."
    assert model in lines
    start = lines.index(model)
    assert lines[start + 1] == (
        "    gpt-oss-20b (llama.cpp, MXFP4, as released, chat, thinks, always, 13.8 GB) "
        f"(not fetched: clarity fetch gpt-oss-20b): {about['gpt-oss-20b']}"
    )


def test_your_models_the_test_model_and_broken_profiles_come_last(frame):
    result, about = frame
    broken = next(row for row in result["profiles"] if row["error"] is not None)
    lines = format_profiles(result).splitlines()
    assert "Your models" in lines
    start = lines.index("Your models")
    assert lines[start:] == [
        "Your models",
        "wren-7b-chat",
        '    wren-chat (llama.cpp, wren-7b-chat.Q5_K_M.gguf, chat, think_mode = "off") '
        f"(not fetched: clarity fetch wren-7b-chat): {about['wren-chat']}",
        "Test model",
        "SmolLM2 135M: The test model: tiny and fast, and its replies are rough.",
        BF16,
        f"    smol-chat (chat, 0.3 GB) {SMOL}: {about['smol-chat']}",
        f"    smol-text (plain text, 0.3 GB) {SMOL}: {about['smol-text']}",
        "Profiles that don't load",
        f"    old-draft: {broken['error']}",
        f"This computer: 34.4 GB of memory. {CAVEAT}",
        result["not_checked"],
    ]


def test_a_fetched_profile_says_nothing_of_fetching(frame):
    result, _ = frame
    for row in result["profiles"]:
        row["fetched"] = True
    assert "not fetched" not in format_profiles(result)


def test_a_row_larger_than_this_computer_s_memory_is_marked_and_one_just_under_isn_t(frame):
    """qwen3-8b's GGUF is the largest shipped file; Qwen3 8B Base's is 512 bytes smaller."""
    result, _ = frame
    largest = gguf_size("qwen3-8b")
    assert largest is not None and gguf_size("qwen3-8b-base") == largest - 512
    result["memory_bytes"] = largest  # the same size: not larger
    assert MARK not in format_profiles(result)
    result["memory_bytes"] = largest - 1
    lines = format_profiles(result).splitlines()
    assert [line.split(" (")[0].strip() for line in lines if MARK in line] == ["qwen3-8b-llamacpp"]
    line = next(line for line in lines if line.startswith("    qwen3-8b-llamacpp ("))
    assert line.startswith(
        "    qwen3-8b-llamacpp (llama.cpp, official weights, converted to bf16, chat, "
        f"thinking off, 16.4 GB{MARK}) (not fetched: clarity fetch qwen3-8b): "
    )


def test_the_mark_is_a_size_larger_than_memory_and_never_a_guess():
    assert larger_than_memory(16 * 10**9 + 1, 16 * 10**9)
    assert not larger_than_memory(16 * 10**9, 16 * 10**9)
    assert not larger_than_memory(None, 16 * 10**9)  # a size not known isn't marked
    assert not larger_than_memory(16 * 10**9, None)  # nor on a computer that can't say


def test_without_a_memory_figure_no_line_says_one(frame):
    result, _ = frame
    result["memory_bytes"] = None
    text = format_profiles(result)
    assert "This computer" not in text and text.endswith(result["not_checked"])


def test_a_checkpoint_seen_on_ndif_says_when(frame):
    result, _ = frame
    olmo = next(m for m in result["models"] if m["family"] == "olmo-3-7b")
    olmo["entries"][1]["ndif_checked"] = "2026-12-01"
    lines = format_profiles(result).splitlines()
    base = "pretrained only, not tuned for chat: it continues text"
    assert f"  Base (on NDIF, checked 2026-12-01): {base}" in lines
    assert "  Instruct: tuned to follow instructions in a chat" in lines


def test_no_profiles_says_where_it_looked():
    result = {"profiles": [], "models": [], "memory_bytes": GB32, "not_checked": "Not checked."}
    assert format_profiles(result) == "No profiles in profiles/ or local/profiles/."
