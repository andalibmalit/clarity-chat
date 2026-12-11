"""The demo video's voice (tools/demo-video/tts.py): the spoken text, the pinned Kokoro files,
and the files and durations it writes. Kokoro and soundfile aren't Clarity dependencies, so
the voice itself is faked; the pilot listens to it. The narration here is made up."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


tts = load("demo_tts", REPO / "tools" / "demo-video" / "tts.py")


def test_the_voice_says_the_hard_names_as_people_do():
    said = tts.spoken("Load the GGUF, add BOS, set top_p, check its sha256 under llama.cpp.")
    assert said == "Load the G G U F, add B O S, set top P, check its SHA 256 under llama C P P."
    assert tts.spoken("BOSS and top_pick stay as written.") == "BOSS and top_pick stay as written."


def test_the_voice_says_ids_and_json_as_people_do():
    said = tts.spoken("Its token IDs, sent as JSON lines.")
    assert said == "Its token I D's, sent as Jason lines."
    assert tts.spoken("IDSA and JSONL stay as written.") == "IDSA and JSONL stay as written."


def test_the_voice_says_the_dot_in_a_file_name():
    said = tts.spoken("Open Clarity.command, blind.md, key.json and local/pairs/brief.toml.")
    assert said == (
        "Open Clarity dot command, blind dot M D, key dot Jason and local/pairs/brief dot toml."
    )
    assert tts.spoken("It ends. Then it starts.") == "It ends. Then it starts."


def snapshot(tmp_path: Path, revision: str, files=tts.FILES) -> Path:
    where = tmp_path / "models--hexgrad--Kokoro-82M" / "snapshots" / revision
    for name in files:
        (where / name).parent.mkdir(parents=True, exist_ok=True)
        (where / name).write_bytes(b"made up")
    return tmp_path


def test_the_kokoro_files_come_from_one_pinned_snapshot(tmp_path):
    cache = snapshot(tmp_path, "abc123")
    files = tts.ready("abc123", cache, lambda name: object())
    where = cache / "models--hexgrad--Kokoro-82M" / "snapshots" / "abc123"
    assert files == {name: where / name for name in tts.FILES}


def test_missing_owner_steps_stop_the_run_with_each_named(tmp_path):
    with pytest.raises(SystemExit, match="REVISION is unset"):
        tts.ready("", tmp_path, lambda name: object())
    cache = snapshot(tmp_path, "abc123", files=["config.json"])
    with pytest.raises(SystemExit) as stopped:
        tts.ready("abc123", cache, lambda name: None)
    said = str(stopped.value)
    assert "voices/am_michael.pt" in said and "kokoro-v1_0.pth" in said
    assert "en_core_web_sm" in said


def test_the_kokoro_snapshot_is_pinned_to_one_commit():
    """`hf download --revision` takes the same hash, so the files tts.py reads are the
    snapshot that was fetched, not whatever main is later."""
    assert re.fullmatch(r"[0-9a-f]{40}", tts.REVISION), tts.REVISION


SPACY = (  # spaCy's model, pinned as a wheel: misaki downloads it at run time if it's missing
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)


def test_the_voice_s_command_runs_offline_with_spacy_s_model_pinned():
    """The command tts.py and the README give installs spaCy's model from its pinned wheel,
    and runs offline: a package or model missing from the cache stops it, and nothing
    downloads while it voices."""
    readme = (REPO / "tools" / "demo-video" / "README.md").read_text(encoding="utf-8")
    for where, text in (("tts.py", tts.__doc__ or ""), ("README.md", readme)):
        found = re.search(r"uv run [^`]*?tts\.py", text, re.S)
        assert found, where
        command = " ".join(found[0].split())
        command = command.replace("\\ ", "")
        assert "--offline" in command, where
        assert f'--with "{SPACY}"' in command, where


def chapter(narration: list[list[str]]) -> dict:
    return {
        "name": "made-up",
        "title": "Made up",
        "shots": [
            {"name": f"shot{n}", "narration": [{"text": t, "source": "screen"} for t in lines]}
            for n, lines in enumerate(narration, 1)
        ],
    }


def test_each_narration_line_is_one_job_named_by_its_shot_and_place():
    jobs = tts.jobs(chapter([["The GGUF loads.", "A reply."], [], ["Done."]]))
    assert jobs == [
        ("shot1-1", "The G G U F loads."),
        ("shot1-2", "A reply."),
        ("shot3-1", "Done."),
    ]


def run(tmp_path, monkeypatch, made: dict) -> list:
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps({"chapters": [made], "pending": {}}), encoding="utf-8")
    written = []
    monkeypatch.setattr(tts, "SHOTS", shots)
    monkeypatch.setattr(tts, "OUT", tmp_path / "out")
    monkeypatch.setattr(tts, "files", lambda: {"config.json": Path("made-up")})
    monkeypatch.setattr(tts, "speak", lambda texts, files: [[0.0] * 12_000 * len(t) for t in texts])
    monkeypatch.setattr(tts, "write_wav", lambda path, audio: written.append((path, len(audio))))
    return written


def test_main_writes_a_wav_per_line_and_each_lines_duration(tmp_path, monkeypatch):
    written = run(tmp_path, monkeypatch, chapter([["Hi.", "Bye."]]))
    assert tts.main([]) == 0
    where = tmp_path / "out" / "voice" / "made-up"
    assert written == [(where / "shot1-1.wav", 36_000), (where / "shot1-2.wav", 48_000)]
    durations = json.loads((where / "durations.json").read_text(encoding="utf-8"))
    assert durations == {"shot1-1": 1.5, "shot1-2": 2.0}


def test_main_records_the_text_each_clip_was_voiced_from(tmp_path, monkeypatch):
    """The assembler checks it, so a line changed since won't play its old voice."""
    run(tmp_path, monkeypatch, chapter([["The GGUF loads.", "Bye."]]))
    assert tts.main([]) == 0
    where = tmp_path / "out" / "voice" / "made-up"
    assert sorted(p.name for p in where.iterdir()) == ["durations.json", "texts.json"]
    texts = json.loads((where / "texts.json").read_text(encoding="utf-8"))
    assert texts == {"shot1-1": "The GGUF loads.", "shot1-2": "Bye."}


def test_main_refuses_a_chapter_with_no_narration_yet(tmp_path, monkeypatch, capsys):
    written = run(tmp_path, monkeypatch, chapter([[], []]))
    assert tts.main([]) == 2
    assert written == []
    assert "made-up has no narration yet" in capsys.readouterr().err


def test_the_fetch_line_leaves_clarity_s_environment_alone():
    """The README's one line fetches Kokoro's files with a pinned `hf` in its own environment,
    so it runs from any folder and doesn't sync Clarity's."""
    readme = (REPO / "tools" / "demo-video" / "README.md").read_text(encoding="utf-8")
    fetch = re.search(r"uv run [^\n`]*hf download[^\n`]*", readme)
    assert fetch, "README.md has no hf download line"
    assert fetch[0].startswith(
        "uv run --no-project --with huggingface_hub==2.4.0 hf download hexgrad/Kokoro-82M "
    ), fetch[0][:60]
    assert f"--revision {tts.REVISION}" in fetch[0]
