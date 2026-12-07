"""Write v0.5.1's two golden logs into one folder.

    uv run python scripts/make_golden_v051.py "$TMPDIR/golden-v051"

It writes `v0.5.1.jsonl` and `v0.5.1-open.jsonl` there and nowhere else, and refuses a
folder under `tests/fixtures/`. Compare its output with `tests/fixtures/golden/` by hand.
Each release that adds a golden log adds its own script, named for that release; this one
stays as it is, so v0.5.1's logs can be written again on the code that wrote them.

v0.5.1 splits replies that reason between `<think>` and `</think>`. A golden log is one
chat on one tokenizer, so each of the two tag shapes gets its own:

- `v0.5.1.jsonl`: each tag one ordinary token, as Qwen3's tokenizer has them, and a reply
  that opens its own block. It holds a reply with reasoning and an answer, a mark, a note
  and an identical replay of it; a reply with reasoning and no answer; and a regenerate of
  that reply, which answers.
- `v0.5.1-open.jsonl`: the tags as plain text over several tokens, and a prompt that ends
  inside an open block, as OLMo 3 Think's does. It holds a reply whose closing tag shares a
  token with the newlines after it, with a mark, a note and an identical replay; and a reply
  whose closing tag shares a token with the text on each side.

Each chat runs on FakeBackend, sending each ID with its text as llama-server does, and each
reply ends with </s> before max_tokens. Machine and client facts are made up; the temporary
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
    MODELS,
    OPEN_WORDS,
    REPO,
    THINK_OPENS,
    TOY_TEMPLATE,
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
PROFILE += CHAT_PROFILE.replace("max_tokens = 16", "max_tokens = 200")
FIXTURES = REPO / "tests" / "fixtures"

# tests/conftest.py's think_tokenizer and open_think_tokenizer, which the golden tests read
# the logs with.
SINGLE = {"template": TOY_TEMPLATE, "words": ("<think>", "</think>", "\n\n")}
OPEN = {"template": THINK_OPENS, "words": OPEN_WORDS}

REASONED = "<think>\nMade-up musing about wrens.\n</think>\n\nWrens sing near water."
UNANSWERED = "<think>\nMade-up musing, then nothing.\n</think>\n\n"
REGENERATED = "<think>\nMade-up musing, again.\n</think>\n\nHerons wade."
PLAIN = 'Made-up musing.\n</think>\n\n{\n"word": 1\n}'
SHARED = "Made-up musing about herons.</think>{2}"


def chat(shape: dict[str, Any], replies: list[str], lines: list[str]) -> str:
    """The log of a chat on a tokenizer of `shape`, its fake sending `replies` in turn, as
    Commands runs each of `lines`. "{first}" in a line is the first call's ID."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        root.mkdir()
        for name in ("defaults.toml", "server.toml"):
            shutil.copy(REPO / name, root / name)
        (root / "models.toml").write_text(MODELS, encoding="utf-8")
        (root / "profiles").mkdir()
        (root / "profiles" / "think.toml").write_text(PROFILE, encoding="utf-8", newline="\n")
        fake_fetch(root)
        folder = Path(tmp) / "tok"
        tokenizer = build_tokenizer(folder, True, True, shape["template"], words=shape["words"])
        backend = FakeBackend(replies, tokenizer=tokenizer)
        backend.by_id = True  # each ID with its text, as llama-server sends them
        session = session_module.Session(
            root, backend=backend, tokenizer_loader=lambda r, v: tokenizer
        )
        c = Commands(session)
        first = ""
        for line in lines:
            result = c.run(*line.format(first=first).partition(" ")[::2], lambda e: None)
            if not first and "call" in result:
                first = result["call"]["call_id"]
        log = session.conversation.log.path
        text = log.read_text(encoding="utf-8").replace(str(root.resolve()), "/project")
        text = text.replace(str(root), "/project")
        text = text.replace(str(folder.resolve()), "/tokenizer")
        text = text.replace(str(folder), "/tokenizer")
        assert tmp not in text  # a name is never a path
        session.close()
    return text


def main(out: Path) -> None:
    if out.resolve().is_relative_to(FIXTURES.resolve()):
        sys.exit(f"{out} is under {FIXTURES}: write to a scratch folder and compare by hand.")
    session_module.machine = lambda: MACHINE
    session_module.client_git = lambda: CLIENT
    logs = {
        # The second reply is the replay's.
        "v0.5.1": chat(
            SINGLE,
            [REASONED, REASONED, UNANSWERED, REGENERATED],
            [
                "profile think",
                "say Why do wrens sing near water?",
                "mark {first} reasoned",
                "note {first} Made by v0.5.1's code: tags of one token each.",
                "replay {first}",
                "say And herons?",
                "regen",
            ],
        ),
        "v0.5.1-open": chat(
            OPEN,
            [PLAIN, PLAIN, SHARED],
            [
                "profile think",
                "say Give a made-up word as JSON.",
                "mark {first} reasoned",
                "note {first} Made by v0.5.1's code: tags as plain text.",
                "replay {first}",
                "say And another?",
            ],
        ),
    }
    out.mkdir(parents=True, exist_ok=True)
    for stem, text in logs.items():
        (out / f"{stem}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        rows = [json.loads(line) for line in text.splitlines()]
        print(stem, len(rows), "records:", " ".join(r["type"] for r in rows), file=sys.stderr)
        for r in rows:
            if r["type"] in ("call", "replay"):
                print(
                    r["type"], r.get("stop_type"), r.get("flags"), r.get("thinking_format"),
                    r.get("identical"), r.get("warnings"),
                    [(s["kind"], s["text"]) for s in r.get("output_spans", [])],
                    file=sys.stderr,
                )  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run python scripts/make_golden_v051.py OUT_FOLDER")
    main(Path(sys.argv[1]))
