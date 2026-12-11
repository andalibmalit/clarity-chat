"""The demo video's voice: each narration line in shots.json as a wav file, in Kokoro's
`am_michael` voice at speed 1.0, with the line's duration for the assembler.

    uv run --offline --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 \\
        --with "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \\
        tools/demo-video/tts.py [CHAPTER ...]

writes tools/demo-video/out/voice/CHAPTER/SHOT-N.wav, durations.json, and texts.json with
the line each clip was voiced from, which the assembler checks. Kokoro's files come
from one pinned snapshot in the Hugging Face cache, and nothing here downloads: uv's
--offline refuses a package missing from its cache, and spaCy's model comes from its pinned
wheel, so misaki never fetches it. Fetching the files and warming uv's cache are yours to do
(the README's one line). The captions keep the written text; only the voice reads the
spoken form.
"""  # noqa: E501 (the command quotes the wheel's URL whole)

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
# main on 2025-04-10, the commit `hf download --revision` fetches
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
VOICE, SPEED, RATE = "am_michael", 1.0, 24_000
FILES = ("config.json", "kokoro-v1_0.pth", f"voices/{VOICE}.pt")


SAID = (  # (written, spoken), matched as whole words; listen to each once it's voiced
    (r"GGUF", "G G U F"),
    (r"BOS", "B O S"),
    (r"top_p", "top P"),
    (r"sha256", "SHA 256"),
    (r"llama\.cpp", "llama C P P"),
    (r"IDs", "I D's"),  # "I Ds" is "I D S", and "IDs" one word
    (r"JSON", "Jason"),  # else spelled out
)
# A file name's dot is said, else the name runs together; its extension as people say it.
EXTENSIONS = {"command": "command", "json": "Jason", "md": "M D", "toml": "toml"}
FILE = re.compile(rf"\b([\w-]+)\.({'|'.join(EXTENSIONS)})\b")


def spoken(text: str) -> str:
    text = FILE.sub(lambda m: f"{m[1]} dot {EXTENSIONS[m[2]]}", text)
    for written, said in SAID:
        text = re.sub(rf"\b{written}\b", said, text)
    return text


def ready(revision: str, cache: Path, find_spec: Callable[[str], Any]) -> dict[str, Path]:
    """The pinned snapshot's files, or a stop naming every step still to do."""
    if not revision:
        raise SystemExit(
            f"tts: REVISION is unset. Fetch {REPO_ID}'s {', '.join(FILES)} and set tts.py's "
            "REVISION to the snapshot."
        )
    where = cache / f"models--{REPO_ID.replace('/', '--')}" / "snapshots" / revision
    found = {name: where / name for name in FILES}
    steps = [
        f"{name} is missing from {where}" for name, path in found.items() if not path.is_file()
    ]
    if find_spec("en_core_web_sm") is None:
        steps.append("spaCy's en_core_web_sm isn't installed, and misaki may download it")
    if steps:
        raise SystemExit("tts: these steps first:\n  " + "\n  ".join(steps))
    return found


def files() -> dict[str, Path]:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    return ready(REVISION, cache, importlib.util.find_spec)


def jobs(chapter: dict[str, Any]) -> list[tuple[str, str]]:
    """(SHOT-N, spoken text) for each narration line."""
    return [(key, spoken(text)) for key, text in written(chapter)]


def written(chapter: dict[str, Any]) -> list[tuple[str, str]]:
    """(SHOT-N, the line as written) for each narration line, N counting from 1 in its shot."""
    return [
        (f"{shot['name']}-{n}", line["text"])
        for shot in chapter["shots"]
        for n, line in enumerate(shot.get("narration", []), 1)
    ]


def speak(texts: list[str], files: dict[str, Path]) -> list[Any]:
    """Kokoro's audio for each text, from the pinned files only."""
    # Checked against kokoro 0.9.4's own code: given these paths, KModel and KPipeline call
    # no hf_hub_download, and misaki 0.9.4 loads en_core_web_sm when it's installed.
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
    chapters = {c["name"]: c for c in json.loads(SHOTS.read_text(encoding="utf-8"))["chapters"]}
    work = {name: jobs(c) for name, c in chapters.items() if not argv or name in argv}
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
        texts = json.dumps(dict(written(chapters[name])), indent=2)
        (path.parent / "texts.json").write_text(texts + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
