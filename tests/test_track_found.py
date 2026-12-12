"""A vector to track is found by the record `clarity vector make` wrote beside it: made from
the named pairs file, on the target's model, matched by the model's name, repos and
revisions. A record in the shape Clarity 0.4.9 wrote is found as one written today, so a
vector made before tracking existed can be tracked. Made-up text only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import track
from clarity_chat.profiles import load_models
from tests import test_vector_make
from tests.test_vector_make import GGUF, made

project = test_vector_make.project  # the tiny Llama's project: hf-chat on the CPU

FIVE = ("name", "repo", "revision", "tokenizer_repo", "tokenizer_revision")


def record_049(root: Path, pairs: str, model: dict[str, Any], profile: str) -> dict[str, Any]:
    """A make record with every key and nesting Clarity 0.4.9's make wrote, its values
    made up: `maker.make_vector`'s record, with the Transformers backend's start record as
    its `backend`."""
    vector = f"local/vectors/{pairs}-{profile}.gguf"
    return {
        "clarity": {"version": "0.4.9", "commit": "1b84bea1", "dirty": False},
        "time": "2026-11-20T10:00:00Z",
        "vector": {
            "file": vector,
            "sha256": "a" * 64,
            "blocks": [1, 2, 3],
            "model_hint": "llama",
            "method": "mean difference",
            "sign": "positive minus negative",
            "length": "not normalized",
        },
        "read": {"tensor": "block output", "position": "last token"},
        "pairs": {
            "file": str(root / "local" / "pairs" / f"{pairs}.toml"),
            "sha256": "b" * 64,
            "text": 'description = "Plain replies against ornate ones."\n',
            "form": "crossed",
            "counts": {"systems": 1, "messages": 1, "openings": 1},
            "description": "Plain replies against ornate ones.",
            "author_self_reported": "me",
        },
        "profile": {"name": profile, "path": f"profiles/{profile}.toml", "toml": "", "files": {}},
        "backend": {
            "type": "server_start",
            "server_id": "backend_0123",
            "backend": "transformers",
            "model": model,
            "weights": "models/tiny-hf",
            "device": "mps",
            "dtype": "bfloat16",
            "attn_implementation": "eager",
            "torch": "2.9.0",
            "transformers": "4.57.1",
            "eos_token_id": [257],
            "eos_token_id_from": "generation_config.json",
            "max_position_embeddings": 256,
            "weights_not_loaded": [],
            "env_torch_kept": {},
            "deterministic_algorithms": False,
            "warnings": [],
            "machine": {"os": "macOS"},
        },
        "libraries": {"transformers": "4.57.1", "tokenizers": "0.22.1", "jinja2": "3.1.6"},
        "readout": {"blocks": [{"block": 1, "activation_size": 1.0, "gap": 0.5, "agreement": 1.0}]},
        "prompts": [{"pair": 1, "side": "positive", "text": "Hi", "ids": [1, 2]}],
    }


def write(root: Path, record: dict[str, Any]) -> str:
    """The record beside its vector, as a make leaves them."""
    gguf = root / record["vector"]["file"]
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"GGUF made up")
    gguf.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record["vector"]["file"]


def tiny(root: Path) -> dict[str, Any]:
    """The test model's entry, as the start record logs it."""
    return load_models(root)["tiny"].to_json()


def test_a_record_in_0_4_9s_shape_is_found_for_its_model(root):
    vector = write(root, record_049(root, "brief", tiny(root), "hf-chat"))
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == [vector]


@pytest.mark.parametrize("field", FIVE)
def test_a_record_whose_model_differs_in_one_of_the_five_fields_isnt_found(root, field):
    model = {**tiny(root), field: "other"}
    write(root, record_049(root, "brief", model, "hf-chat"))
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == []


def test_a_record_made_from_other_pairs_isnt_found(root):
    write(root, record_049(root, "ornate", tiny(root), "hf-chat"))
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == []


def test_fields_a_later_entry_adds_dont_stop_the_match(root):
    """A model entry gains keys over releases (quantization, as_released); the five decide."""
    model = {**tiny(root), "quantization": "Q4_0", "as_released": True}
    vector = write(root, record_049(root, "brief", model, "hf-chat"))
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == [vector]


def test_every_vector_made_from_the_pairs_on_the_model_is_found_in_order(root):
    second = write(root, record_049(root, "brief", tiny(root), "hf-chat-2"))
    first = write(root, record_049(root, "brief", tiny(root), "hf-chat"))
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == [first, second]


def test_a_record_that_isnt_a_make_record_is_passed_over(root):
    write(root, record_049(root, "brief", tiny(root), "hf-chat"))
    folder = root / "local" / "vectors"
    (folder / "notes.json").write_text("not json", encoding="utf-8")
    (folder / "list.json").write_text("[1, 2]", encoding="utf-8")
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == [
        "local/vectors/brief-hf-chat.gguf"
    ]


def test_with_no_vectors_folder_nothing_is_found(root):
    assert list(track.made_for(root, "brief", load_models(root)["tiny"])) == []


def test_a_record_todays_make_writes_is_found_for_its_model(project, chat_tokenizer):
    made(project, chat_tokenizer)
    assert list(track.made_for(project, "brief", load_models(project)["tiny"])) == [GGUF]
