"""The demo video's voice: each narration line in shots.json as a wav file, in Kokoro's
`am_michael` voice at speed 1.0, with the line's duration for the assembler.

    uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 \\
        tools/demo-video/tts.py [CHAPTER ...]

writes tools/demo-video/out/voice/CHAPTER/SHOT-N.wav and durations.json. Kokoro's files come
from one pinned snapshot in the Hugging Face cache, and nothing here downloads: fetching them
and spaCy's `en_core_web_sm` are yours to do. The captions keep the written text; only the
voice reads the spoken form.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"

REPO_ID = "hexgrad/Kokoro-82M"
REVISION = ""  # the snapshot you fetched; set it once the files are fetched
VOICE, SPEED, RATE = "am_michael", 1.0, 24_000
FILES = ("config.json", "kokoro-v1_0.pth", f"voices/{VOICE}.pt")


SAID = (  # (written, spoken), matched as whole words; listen to each once it's voiced
    (r"GGUF", "G G U F"),
    (r"BOS", "B O S"),
    (r"top_p", "top P"),
    (r"sha256", "SHA 256"),
    (r"llama\.cpp", "llama C P P"),
)


def spoken(text: str) -> str:
    for written, said in SAID:
        text = re.sub(rf"\b{written}\b", said, text)
    return text


def ready(revision: str, cache: Path, find_spec: Callable[[str], Any]) -> dict[str, Path]:
    """The pinned snapshot's files, or a stop naming every step still to do."""
    if not revision:
        raise SystemExit(
            f"tts: REVISION is unset. Fetch {REPO_ID}'s {', '.join(FILES)} and set tts.py's "
            "REVISION to the snapshot (an owner step)."
        )
    where = cache / f"models--{REPO_ID.replace('/', '--')}" / "snapshots" / revision
    found = {name: where / name for name in FILES}
    steps = [
        f"{name} is missing from {where}" for name, path in found.items() if not path.is_file()
    ]
    if find_spec("en_core_web_sm") is None:
        steps.append("spaCy's en_core_web_sm isn't installed, and misaki may download it")
    if steps:
        raise SystemExit("tts: owner steps first:\n  " + "\n  ".join(steps))
    return found


def files() -> dict[str, Path]:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    return ready(REVISION, cache, importlib.util.find_spec)


def jobs(chapter: dict[str, Any]) -> list[tuple[str, str]]:
    """(SHOT-N, spoken text) for each narration line, N counting from 1 in its shot."""
    return [
        (f"{shot['name']}-{n}", spoken(line["text"]))
        for shot in chapter["shots"]
        for n, line in enumerate(shot.get("narration", []), 1)
    ]


def speak(texts: list[str], files: dict[str, Path]) -> list[Any]:
    """Kokoro's audio for each text, from the pinned files only."""
    # This API was checked against Kokoro's main branch, not the v0.9.4 tag. Unknown until a
    # first run: whether v0.9.4 has it, and whether misaki loads or downloads en_core_web_sm.
    os.environ["HF_HUB_OFFLINE"] = "1"  # a file not in the snapshot stops the run
    import numpy as np
    from kokoro import KModel, KPipeline

    model = KModel(
        repo_id=REPO_ID, config=str(files["config.json"]), model=str(files["kokoro-v1_0.pth"])
    ).eval()
    pipeline = KPipeline(lang_code="a", repo_id=REPO_ID, model=model)
    voice = str(files[f"voices/{VOICE}.pt"])
    out = []
    for text in texts:
        parts = [
            r.audio.numpy() for r in pipeline(text, voice=voice, speed=SPEED) if r.audio is not None
        ]
        if not parts:
            raise SystemExit(f"tts: Kokoro gave no audio for {text!r}")
        out.append(np.concatenate(parts))
    return out


def write_wav(path: Path, audio: Any) -> None:
    import soundfile

    soundfile.write(str(path), audio, RATE, subtype="PCM_16")


def main(argv: list[str]) -> int:
    """Voices the named chapters, or all; refuses a chapter with no narration yet."""
    chapters = json.loads(SHOTS.read_text(encoding="utf-8"))["chapters"]
    work = {c["name"]: jobs(c) for c in chapters if not argv or c["name"] in argv}
    empty = [name for name, todo in work.items() if not todo]
    for name in empty:
        print(f"tts: {name} has no narration yet", file=sys.stderr)
    if empty:
        return 2
    todo = [(name, key, text) for name, lines in work.items() for key, text in lines]
    audios = speak([text for _, _, text in todo], files())
    durations: dict[str, dict[str, float]] = {name: {} for name in work}
    for (name, key, _), audio in zip(todo, audios, strict=True):
        (OUT / "voice" / name).mkdir(parents=True, exist_ok=True)
        write_wav(OUT / "voice" / name / f"{key}.wav", audio)
        durations[name][key] = len(audio) / RATE
    for name, seconds in durations.items():
        path = OUT / "voice" / name / "durations.json"
        path.write_text(json.dumps(seconds, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
