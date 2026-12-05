"""Write v0.5.0's golden log into one folder.

    uv run python scripts/make_golden_v050.py "$TMPDIR/golden-v050"

It writes `v0.5.0.jsonl` there and nowhere else, and refuses a folder under
`tests/fixtures/`. Compare its output with `tests/fixtures/golden/v0.5.0.jsonl` by hand.

v0.5.0 splits a thinking model's reply into reasoning and answer. The log is a chat on a
made-up tokenizer with gpt-oss's harmony markers and a chat template that writes the date,
pinned by the profile's template_date. It holds one reply with reasoning and an answer, a
mark, a note and an identical replay of it; a reply with reasoning and no answer; and a
regenerate of that reply, which answers. The chat runs on FakeBackend, whose replies end
with <|return|> before max_tokens. Machine and client facts are made up; the temporary
project path becomes "/project".
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# The repo root, so `tests` imports when this runs as a script from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clarity_chat import session as session_module  # noqa: E402
from clarity_chat.commands import Commands  # noqa: E402
from tests.conftest import (  # noqa: E402
    CHAT_PROFILE,
    HARMONY_DATED,
    HARMONY_MARKERS,
    MODELS,
    REPO,
    build_tokenizer,
    fake_fetch,
)
from tests.fakes import FakeBackend  # noqa: E402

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
PROFILE = 'description = "A made-up thinking profile for the golden log"\n'
PROFILE += 'template_date = "2026-12-01"\n' + CHAT_PROFILE.replace(
    "max_tokens = 16", "max_tokens = 200"
)
REASONED = (
    "<|channel|>analysis<|message|>Made-up reasoning about wrens.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Wrens sing near water."
)
UNANSWERED = "<|channel|>analysis<|message|>Made-up reasoning, then nothing.<|end|>"
REGENERATED = (
    "<|channel|>analysis<|message|>Made-up reasoning, again.<|end|>"
    "<|start|>assistant<|channel|>final<|message|>Herons wade."
)
FIXTURES = REPO / "tests" / "fixtures"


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
        (root / "profiles" / "think.toml").write_text(PROFILE, encoding="utf-8", newline="\n")
        fake_fetch(root)
        # tests/conftest.py's harmony_dated_tokenizer, which the golden tests read it with.
        folder = Path(tmp) / "tok"
        tokenizer = build_tokenizer(
            folder, True, True, HARMONY_DATED, HARMONY_MARKERS, "<|return|>"
        )
        # The second reply is the replay's.
        backend = FakeBackend([REASONED, REASONED, UNANSWERED, REGENERATED], tokenizer=tokenizer)
        session = session_module.Session(
            root, backend=backend, tokenizer_loader=lambda r, v: tokenizer
        )
        c = Commands(session)

        def run(line: str) -> dict[str, Any]:
            return c.run(*line.partition(" ")[::2], lambda e: None)

        run("profile think")
        first = run("say Why do wrens sing near water?")["call"]["call_id"]
        run(f"mark {first} reasoned")
        run(f"note {first} Made by v0.5.0's code: reasoning, then an answer.")
        replay = run(f"replay {first}")
        unanswered = run("say And herons?")
        regen = run("regen")
        log = session.conversation.log.path
        text = log.read_text(encoding="utf-8").replace(str(root.resolve()), "/project")
        text = text.replace(str(root), "/project")
        text = text.replace(str((Path(tmp) / "tok").resolve()), "/tokenizer")
        text = text.replace(str(Path(tmp) / "tok"), "/tokenizer")
        assert tmp not in text  # a name is never a path
        session.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "v0.5.0.jsonl").write_text(text, encoding="utf-8", newline="\n")
    rows = [json.loads(line) for line in text.splitlines()]
    print(len(rows), "records:", " ".join(r["type"] for r in rows), file=sys.stderr)
    for r in rows:
        if r["type"] == "call":
            print(
                "call:", r["stop_type"], r["flags"], r.get("thinking_format"),
                [(s["kind"], s["text"][:30]) for s in r.get("output_spans", [])],
                file=sys.stderr,
            )  # fmt: skip
    print("replay:", json.dumps(replay, default=str)[:300], file=sys.stderr)
    print("unanswered:", unanswered.get("warnings"), file=sys.stderr)
    print("regen:", json.dumps(regen, default=str)[:300], file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run python scripts/make_golden_v050.py OUT_FOLDER")
    main(Path(sys.argv[1]))
