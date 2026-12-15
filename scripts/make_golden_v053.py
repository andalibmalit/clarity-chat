"""Write v0.5.3's golden log into one folder.

    uv run python scripts/make_golden_v053.py "$TMPDIR/golden-v053"

It writes `v0.5.3.jsonl` there and nowhere else, and refuses a folder under
`tests/fixtures/`. Compare its output with `tests/fixtures/golden/v0.5.3.jsonl` by hand.
Each release that adds a golden log adds its own script, named for that release; this one
stays as it is, so v0.5.3's log can be written again on the code that wrote it.

v0.5.3 reads how far a Transformers chat's blocks point along a steering vector. The log is
a chat on the tiny model, shaped as the golden tests' steerable one, that tracks two
vectors from `tests/fixtures/steering/`: brief-hf-chat at block 15 and smollm2-repeng at
blocks 10 and 20. Each has a made-up try's record beside it: brief-hf-chat's passed at block
15, and smollm2-repeng's didn't pass. It holds a tracked reply with a mark, a note and an
identical replay whose readings are the same; a second reply with a reading logged as "NaN";
a third reply, stopped; and a fourth call, which fails. The chat runs on FakeBackend, named
transformers, whose readings are made up and which reads no weights: the model folder
holds only the config.json the golden tests write. Machine and client facts are made up;
the temporary project path becomes "/project".
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# The repo root, so `tests` imports when this runs as a script from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clarity_chat import session as session_module
from clarity_chat import track as tracking
from clarity_chat.backends import BackendError
from clarity_chat.commands import Commands
from clarity_chat.models import read_lock, write_lock_entry
from tests.conftest import MODELS, REPO, STEERABLE, build_chat, fake_fetch
from tests.fakes import FakeBackend

# The made-up machine and client of every golden log.
MACHINE = {
    "os": "Darwin",
    "os_release": "0.0.0",
    "os_version": "made up for the golden log",
    "platform": "golden-fixture",
    "machine": "arm64",
    "processor": "arm",
    "cpu_count": 8,
    "python": "3.12.0",
    "macos": {"version": "0.0", "build": "GOLDEN", "chip": "made up"},
    "hostname_hash": "000000000000",
}
CLIENT = {"commit": "0" * 40, "dirty": False}
VECTORS = REPO / "tests" / "fixtures" / "steering"
PROFILE = """\
description = "A made-up tracked profile for the golden log"
backend = "transformers"
device = "cpu"
model = "tiny"
mode = "chat"
system = "Be brief."
ctx_size = 256

[settings]
max_tokens = 16
seed = 42

[[track]]
file = "local/vectors/brief-hf-chat.gguf"
sha256 = "305c3bd0ce2b2a209933a7887805c0db579c1abe2f52233e6a1e25589cc289bd"
layers = [15]

[[track]]
file = "local/vectors/smollm2-repeng.gguf"
sha256 = "ed3236f9f64dc4714b402b9a32f7e209471d3108033eff28dc4ad9230d1724f2"
layers = [10, 20]
"""
FIXTURES = REPO / "tests" / "fixtures"


def side(mean: float, lowest: float, highest: float) -> dict[str, float]:
    return {"mean": mean, "lowest": lowest, "highest": highest}


def block(first: float, second: float) -> dict[str, Any]:
    """A block's made-up numbers in a try's record: the pairs' spread is 4, and each set of
    new messages reads `first` or `second` higher under the positive side."""

    def new(d: float) -> dict[str, Any]:
        values = {"positive": [d - 1.0, d + 1.0], "negative": [-1.0, 1.0]}
        return {
            "positive": side(d, d - 1.0, d + 1.0),
            "negative": side(0.0, -1.0, 1.0),
            "values": values,
            "largest_random": 0.5,
        }

    at = {
        "positive": side(5.0, 3.0, 7.0),
        "negative": side(-2.0, -4.0, 0.0),
        "gap": 7.0,
        "first": new(first),
        "second": new(second),
    }
    return tracking.filled(at)


def write_tried(root: Path, name: str, blocks: dict[int, Any], model: Any) -> None:
    """A made-up try's record beside vector `name`, for the tiny model."""
    vector = root / "local" / "vectors" / f"{name}.gguf"
    record = {
        "clarity": {"version": "0.5.3"},
        "rule": {
            "version": tracking.RULE_VERSION,
            "text": tracking.RULE,
            "random_directions": tracking.N_RANDOM,
            "seed": tracking.RANDOM_SEED,
        },
        "vector": {"file": f"local/vectors/{name}.gguf", "sha256": sha256_of(vector)},
        "pairs": {"sha256": "0" * 64},
        "model": {k: getattr(model, k) for k in tracking.MADE_ON},
        "dtype": "float32",
        "device": "cpu",
        "system": {"positive": "Be brief.", "negative": "Be thorough."},
        "blocks": {str(b): at for b, at in blocks.items()},
        "verdict": tracking.verdict(blocks),
    }
    path = vector.with_suffix(tracking.TRIED)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out: Path) -> None:
    if out.resolve().is_relative_to(FIXTURES.resolve()):
        sys.exit(f"{out} is under {FIXTURES}: write to a scratch folder and compare by hand.")
    session_module.machine = lambda: MACHINE
    session_module.client_git = lambda: CLIENT
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        root.mkdir()
        for name in ("defaults.toml", "server.toml"):
            shutil.copy(REPO / name, root / name)
        (root / "models.toml").write_text(MODELS, encoding="utf-8")
        (root / "profiles").mkdir()
        (root / "profiles" / "tracked.toml").write_text(PROFILE, encoding="utf-8", newline="\n")
        fake_fetch(root)
        # The steerable model's shape, as the golden tests write it.
        weights = root / "models" / "tiny-hf"
        weights.mkdir(parents=True)
        (weights / "config.json").write_text(json.dumps(STEERABLE), encoding="utf-8")
        entry = read_lock(root)["models"]["tiny"]
        write_lock_entry(root, "tiny", {**entry, "source_dir": "models/tiny-hf"})
        (root / "local" / "vectors").mkdir(parents=True)
        for name in ("brief-hf-chat.gguf", "smollm2-repeng.gguf"):
            shutil.copy(VECTORS / name, root / "local" / "vectors" / name)
        tokenizer = build_chat(Path(tmp) / "tok")
        # under max_tokens: eos; the 2nd is the replay; the 4th is stopped part way
        replies = [" Boil it.", " Boil it.", " Cool it.", " Peel it under cold water."]
        backend = FakeBackend(replies, tokenizer=tokenizer)
        backend.name = "transformers"
        session = session_module.Session(
            root, backend=backend, tokenizer_loader=lambda r, v: tokenizer
        )
        c = Commands(session)
        model = session.prepare("tracked").model
        # brief-hf-chat passed at block 15; smollm2-repeng passed at neither block
        write_tried(root, "brief-hf-chat", {15: block(6.0, 6.0)}, model)
        write_tried(root, "smollm2-repeng", {10: block(1.0, 9.0), 20: block(3.0, 9.0)}, model)

        def run(line: str) -> dict[str, Any]:
            return c.run(*line.partition(" ")[::2], lambda e: None)

        run("profile tracked")
        first = run("say How do I boil an egg?")["call"]["call_id"]
        run(f"mark {first} plain")
        run(f"note {first} Made by v0.5.3's code, read along two vectors.")
        replay = run(f"replay {first}")
        backend.track_at = {0: "NaN"}  # the first reading of each block isn't a number
        second = run("say And then?")
        backend.track_at = {}
        backend.cancel_after = 3
        run("say And after that?")
        backend.cancel_after = None
        backend.fail_with = "made-up failure"
        try:
            run("say One more?")
        except BackendError:
            pass
        else:
            sys.exit("the fourth call didn't fail")
        log = session.conversation.log.path
        text = log.read_text(encoding="utf-8").replace(str(root.resolve()), "/project")
        text = text.replace(str(root), "/project")
        text = text.replace(str((Path(tmp) / "tok").resolve()), "/tokenizer")
        text = text.replace(str(Path(tmp) / "tok"), "/tokenizer")
        assert tmp not in text  # a name is never a path
        session.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "v0.5.3.jsonl").write_text(text, encoding="utf-8", newline="\n")
    rows = [json.loads(line) for line in text.splitlines()]
    print(len(rows), "records:", " ".join(r["type"] for r in rows), file=sys.stderr)
    for r in rows:
        if r["type"] == "call":
            print("call:", r["stop_type"], r["flags"], r.get("track"), file=sys.stderr)
    print("replay:", json.dumps(replay, default=str)[:400], file=sys.stderr)
    print("second:", json.dumps(second, default=str)[:200], file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run python scripts/make_golden_v053.py OUT_FOLDER")
    main(Path(sys.argv[1]))
