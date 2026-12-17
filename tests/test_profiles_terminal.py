"""/profiles in a terminal chat: each model with its why line, the values all its profiles
share, a heading per checkpoint, each profile with the values that differ and its size, yours
last; then the profiles that don't load, this computer's memory and what isn't checked. Every
root is a scratch copy, and every profile or model of yours is made up."""

from __future__ import annotations

from typing import Any

import pytest

from clarity_chat.cli import format_profiles
from clarity_chat.models import marked, profiles_result
from tests.test_shortlist import gguf_size, shipped_root, with_yours

GB32 = 32 * 1024**3  # what a 32 GB Mac reports: 34,359,738,368 bytes
MARK = ", larger than this computer's memory"
GPU_MARK = ", larger than Metal's recommended maximum for this Mac's GPU"
CAVEAT = (
    "A row without the mark can still be refused when it starts, since the GPU can use only "
    "part of it."
)
OLMO = (
    "OLMo 3 7B: Ai2 releases its code, checkpoints and training details, and names its "
    "datasets. Base, Instruct and Think."
)
LLAMA = "Llama 3.1 8B: Base and Instruct. Llama Scope SAEs cover every layer of Base. Gated."
BF16 = "  All of these: llama.cpp · official weights, converted to bf16"
SMOL = "(not fetched: clarity fetch smollm2-135m-instruct)"


@pytest.fixture
def frame(tmp_path) -> tuple[dict[str, Any], dict[str, str]]:
    """/profiles' result on the shipped files and three profiles of yours, on a 32 GB Mac,
    with nothing fetched (whatever this computer's caches hold) and no NDIF dates, so a test
    sets the dates it reads; and each profile's description."""
    result = profiles_result(with_yours(shipped_root(tmp_path)))
    result["memory_bytes"] = GB32
    result["gpu_limit_bytes"] = None  # torch not installed: the mark compares with memory
    for row in result["profiles"]:
        row["fetched"] = False
    for family in result["families"]:
        for entry in family["entries"]:
            entry["ndif_checked"] = None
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

    hf, gguf = "Transformers · official weights", "llama.cpp · official weights, converted to bf16"
    assert section(text, OLMO, LLAMA) == [
        OLMO,
        "  Instruct: tuned to follow instructions in a chat",
        row("olmo-3-7b-chat-transformers", f"{hf} · chat · 14.6 GB"),
        row("olmo-3-7b-chat-blank-transformers", f"{hf} · chat · 14.6 GB"),
        row("olmo-3-7b-instruct-text-transformers", f"{hf} · transcript · 14.6 GB"),
        row("olmo-3-7b-chat", f"{gguf} · chat · 14.6 GB"),
        row("olmo-3-7b-chat-blank", f"{gguf} · chat · 14.6 GB"),
        row("olmo-3-7b-instruct-text", f"{gguf} · transcript · 14.6 GB"),
        "  Base: pretrained only, not tuned for chat: it continues text",
        row("olmo-3-7b-base-transformers", f"{hf} · continuation · 14.6 GB", "olmo-3-7b-base"),
        row("olmo-3-7b-base", f"{gguf} · continuation · 14.6 GB", "olmo-3-7b-base"),
        "  Think: tuned to reason before it answers, every time",
        row("olmo-3-7b-think", f"{hf} · chat · thinks, always · 14.6 GB", "olmo-3-7b-think"),
        row(
            "olmo-3-7b-think-llamacpp",
            f"{gguf} · chat · thinks, always · 14.6 GB",
            "olmo-3-7b-think",
        ),
        "  Yours",
        row("short-answers", f"Instruct · steered · {hf} · chat · 14.6 GB"),
    ]


def test_values_every_profile_of_a_model_has_are_said_once(frame):
    result, about = frame
    text = format_profiles(result)
    lines = section(text, "Gemma 4 E4B: The starter model. Has a thinking switch.", OLMO)
    assert lines[:4] == [
        "Gemma 4 E4B: The starter model. Has a thinking switch.",
        "  All of these: Instruct · chat",
        "    gemma-4-e4b-official (Transformers · official weights · thinking off · 16.0 GB) "
        f"(not fetched: clarity fetch gemma-4-e4b-official): {about['gemma-4-e4b-official']}",
        "    gemma-4-e4b-official-think (Transformers · official weights · thinking on · 16.0 GB) "
        f"(not fetched: clarity fetch gemma-4-e4b-official): {about['gemma-4-e4b-official-think']}",
    ]
    assert lines[5].startswith(
        "    gemma-4-e4b-think (llama.cpp · Q4_0, quantized · thinking on · 4.6 GB)"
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
        "    gpt-oss-20b (llama.cpp · MXFP4, as released · chat · thinks, always · 13.8 GB) "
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
        '    wren-chat (llama.cpp · wren-7b-chat.Q5_K_M.gguf · chat · think_mode = "off") '
        f"(not fetched: clarity fetch wren-7b-chat): {about['wren-chat']}",
        "Test model",
        "SmolLM2 135M: The test model: tiny and fast, and its replies are rough.",
        BF16,
        f"    smol-chat (chat · 0.3 GB) {SMOL}: {about['smol-chat']}",
        f"    smol-text (transcript · 0.3 GB) {SMOL}: {about['smol-text']}",
        "Profiles that don't load",
        f"    old-draft: {broken['error']}",
        f"This computer: 32 GB of memory (34.4 GB as the sizes above count it). {CAVEAT}",
        result["not_checked"],
    ]


def test_a_fetched_profile_says_nothing_of_fetching(frame):
    result, _ = frame
    for row in result["profiles"]:
        row["fetched"] = True
    assert "not fetched" not in format_profiles(result)


def test_a_row_larger_than_this_computer_s_memory_is_marked_and_one_just_under_isn_t(frame):
    """qwen3-8b's GGUF is the largest shipped file; Qwen3 8B Base's is 96 bytes smaller."""
    result, _ = frame
    largest = gguf_size("qwen3-8b")
    assert largest is not None and gguf_size("qwen3-8b-base") == largest - 96
    result["memory_bytes"] = largest  # the same size: not larger
    assert MARK not in format_profiles(result)
    result["memory_bytes"] = largest - 1
    lines = format_profiles(result).splitlines()
    marked = [line.split(" (")[0].strip() for line in lines if MARK in line]
    assert marked == ["qwen3-8b-llamacpp", "qwen3-8b-think-llamacpp"]
    for name, thinking in (("qwen3-8b-llamacpp", "off"), ("qwen3-8b-think-llamacpp", "on")):
        line = next(line for line in lines if line.startswith(f"    {name} ("))
        assert line.startswith(
            f"    {name} (llama.cpp · official weights, converted to bf16 · chat · "
            f"thinking {thinking} · 16.4 GB{MARK}) (not fetched: clarity fetch qwen3-8b): "
        )


def test_the_mark_is_a_size_larger_than_the_gpu_limit_or_else_memory_and_never_a_guess():
    on = {"memory_bytes": 16 * 10**9, "gpu_limit_bytes": None}
    assert marked(16 * 10**9 + 1, on)
    assert not marked(16 * 10**9, on)
    assert not marked(None, on)  # a size not known isn't marked
    assert not marked(16 * 10**9, {**on, "memory_bytes": None})  # nor where nothing says
    gpu = {**on, "gpu_limit_bytes": 11 * 10**9}  # where the limit is read, it is the figure
    assert marked(11 * 10**9 + 1, gpu)
    assert not marked(11 * 10**9, gpu)
    assert marked(11 * 10**9 + 1, {**gpu, "memory_bytes": None})


def test_where_the_gpu_limit_is_read_a_row_above_it_is_marked_and_the_line_names_it(frame):
    """A 16 GB Mac, where Metal recommends less than its memory: a 14.6 GB row is refused at its
    start, so it's marked, though it's smaller than memory."""
    result, _ = frame
    result["memory_bytes"] = 16 * 1024**3
    result["gpu_limit_bytes"] = limit = 11_500_000_000
    lines = format_profiles(result).splitlines()
    sized = [row for row in result["profiles"] if row["size_bytes"] is not None]
    above = {row["name"] for row in sized if row["size_bytes"] > limit}
    assert above and len(above) < len(sized)  # some rows each way
    for row in sized:
        line = next(line for line in lines if line.startswith(f"    {row['name']} ("))
        assert (GPU_MARK in line) == (row["name"] in above), line
    assert MARK not in "\n".join(lines)
    assert lines[-2] == (
        "This computer: 16 GB of memory. Metal recommends at most 11.5 GB for its GPU, as the "
        "sizes above count it. A larger row is marked, since a start on the GPU refuses it. A "
        "row without the mark can still be refused: a start also needs memory for the context."
    )


def test_the_gpu_limit_line_without_a_memory_figure_still_names_the_limit(frame):
    result, _ = frame
    result["memory_bytes"] = None
    result["gpu_limit_bytes"] = 11_500_000_000
    line = format_profiles(result).splitlines()[-2]
    assert line.startswith("This computer: Metal recommends at most 11.5 GB for its GPU, as ")


@pytest.mark.parametrize(
    ("gib", "words"),
    [
        (16, "16 GB of memory (17.2 GB"),
        (8, "8 GB of memory (8.6 GB"),
        (36, "36 GB of memory (38.7 GB"),
        (7.5, "7.5 GB of memory (8.1 GB"),  # a virtual machine's
    ],
)
def test_memory_is_the_size_the_computer_is_sold_as_then_the_figure_the_sizes_use(
    frame, gib, words
):
    result, _ = frame
    result["memory_bytes"] = int(gib * 1024**3)
    line = f"This computer: {words} as the sizes above count it). {CAVEAT}"
    assert line in format_profiles(result).splitlines()


def test_without_a_memory_figure_the_list_says_nothing_is_marked(frame):
    result, _ = frame
    result["memory_bytes"] = None
    lines = format_profiles(result).splitlines()
    assert MARK not in "\n".join(lines)
    assert lines[-2:] == [
        "Clarity can't read this computer's memory, so no row is marked.",
        result["not_checked"],
    ]


def test_a_torch_that_won_t_import_is_named_on_the_memory_line(frame):
    result, _ = frame
    result["torch_error"] = "No module named 'torch._C'"
    torch = "Clarity couldn't import torch (No module named 'torch._C')"
    assert format_profiles(result).splitlines()[-2] == (
        f"{torch}, so Clarity can't read Metal's recommended maximum for this Mac's GPU. The "
        "marks compare with this computer's memory instead. This computer: 32 GB of memory "
        f"(34.4 GB as the sizes above count it). {CAVEAT}"
    )
    result["memory_bytes"] = None
    assert format_profiles(result).splitlines()[-2] == (
        f"{torch} and can't read this computer's memory, so no row is marked."
    )


def test_a_checkpoint_seen_on_ndif_says_when(frame):
    result, _ = frame
    olmo = next(m for m in result["families"] if m["family"] == "olmo-3-7b")
    olmo["entries"][1]["ndif_checked"] = "2026-12-01"
    lines = format_profiles(result).splitlines()
    base = "pretrained only, not tuned for chat: it continues text"
    assert f"  Base (on NDIF, checked 2026-12-01): {base}" in lines
    assert "  Instruct: tuned to follow instructions in a chat" in lines


def test_no_profiles_says_where_it_looked():
    result = {"profiles": [], "families": [], "memory_bytes": GB32, "not_checked": "Not checked."}
    assert format_profiles(result) == "No profiles in profiles/ or local/profiles/."


def test_a_model_with_one_checkpoint_says_when_it_was_seen_on_ndif(frame):
    """With no checkpoint heading, the date goes on the model's line."""
    result, _ = frame
    families = {m["family"]: m for m in result["families"]}
    families["gpt-oss-20b"]["entries"][0]["ndif_checked"] = "2026-12-06"
    families["gemma-4-e4b"]["entries"][0]["ndif_checked"] = "2026-12-04"  # the official weights
    lines = format_profiles(result).splitlines()
    assert (
        "gpt-oss-20b (on NDIF, checked 2026-12-06): OpenAI's open-weight reasoning model. "
        "Chat only, on llama.cpp."
    ) in lines
    assert (
        "Gemma 4 E4B (on NDIF, checked 2026-12-04): The starter model. Has a thinking switch."
        in lines
    )


def test_a_heading_gives_the_latest_date_among_its_checkpoint_s_entries(frame):
    result, _ = frame
    olmo = next(m for m in result["families"] if m["family"] == "olmo-3-7b")
    olmo["entries"][0]["ndif_checked"] = "2026-12-01"
    olmo["entries"].append({**olmo["entries"][0], "model": "made-up", "ndif_checked": "2026-12-03"})
    lines = format_profiles(result).splitlines()
    assert (
        "  Instruct (on NDIF, checked 2026-12-03): tuned to follow instructions in a chat" in lines
    )
