"""Write v0.5.2's golden log into one folder.

    uv run python scripts/make_golden_v052.py "$TMPDIR/golden-v052"

It writes `v0.5.2.jsonl` there and nowhere else, and refuses a folder under
`tests/fixtures/`. Compare its output with `tests/fixtures/golden/` by hand. Each release
that adds a golden log adds its own script, named for that release; this one stays as it
is, so v0.5.2's log can be written again on the code that wrote it.

v0.5.2 adds /sweep, which answers your last message again at several values of one
setting. It adds no record kind, so the log holds the records a sweep writes: settings,
server_start, call, turn and head records. The chat is steered at strength 1.0 on the real
llama.cpp backend and the tests' fake llama-server (tests/fake_llama.py), which starts the
model again for each strength. It holds:

- a message, answered at the profile's strength;
- `/sweep steering_scale`, which makes a reply at 0, 0.5 and 1.5 and comes back to 1.0;
- `/sweep steering_scale 2 3`, cancelled as it reaches 3, after the reply at 2;
- `/set steering_scale 0.5`, what Compare's "Use 0.5 in this chat" sends;
- a mark, a note and an identical replay of the sweep's reply at 0.5.

The profile is the tests' chat profile, steered with tests/fixtures/steering/
brief-hf-chat.gguf at block 15, over a made-up llama GGUF of that vector's shape (576 wide,
30 blocks), as v0.4.9's log was. The tokenizer is the tests' chat tokenizer, which
tests/test_golden.py reads chat-mode logs with. Each reply ends with </s> before
max_tokens. Machine and client facts are made up; the temporary project path becomes
"/project", the tokenizer's "/tokenizer" and the repository "/repo".
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# The repo root, so `tests` imports when this runs as a script from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clarity_chat import session as session_module  # noqa: E402
from clarity_chat.backends import llama_cpp  # noqa: E402
from clarity_chat.backends.llama_cpp import LlamaCppBackend  # noqa: E402
from clarity_chat.commands import Commands  # noqa: E402
from clarity_chat.profiles import load_server_config  # noqa: E402
from tests.conftest import (  # noqa: E402
    CHAT_PROFILE,
    MODELS,
    REPO,
    TOY_TEMPLATE,
    build_tokenizer,
    fake_fetch,
)
from tests.fake_llama import fake_llama, startup  # noqa: E402
from tests.test_steering import sha  # noqa: E402
from tests.test_steering_llama_cpp import model_like  # noqa: E402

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
FIXTURES = REPO / "tests" / "fixtures"
VECTOR = FIXTURES / "steering" / "brief-hf-chat.gguf"

# In the order the fake llama-server sends them: the message's reply, the sweep's at 0, 0.5
# and 1.5, the cancelled sweep's at 2, and the replay of the reply at 0.5.
FIRST = " Wrens are small brown birds."
AT_0_5 = " A small bird."
REPLIES = [
    FIRST,
    " Wrens are small, round, brown birds that sing loudly.",
    AT_0_5,
    " Small.",
    " Wren.",
    AT_0_5,
]


def main(out: Path) -> None:
    if out.resolve().is_relative_to(FIXTURES.resolve()):
        sys.exit(f"{out} is under {FIXTURES}: write to a scratch folder and compare by hand.")
    session_module.machine = lambda: MACHINE
    session_module.client_git = lambda: CLIENT
    llama_cpp.machine = lambda: MACHINE  # the server_start record's
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as monkeypatch:
        root = Path(tmp) / "project"
        root.mkdir()
        for name in ("defaults.toml", "server.toml"):
            shutil.copy(REPO / name, root / name)
        (root / "models.toml").write_text(MODELS, encoding="utf-8")
        (root / "profiles").mkdir()
        fake_fetch(root)
        model_like(root, width=576, blocks=30)  # the shape the vector was made at
        (root / "local" / "vectors").mkdir(parents=True)
        vector = f"local/vectors/{VECTOR.name}"
        shutil.copy(VECTOR, root / vector)
        profile = 'description = "A made-up steered profile for the golden log"\n'
        profile += CHAT_PROFILE.replace("max_tokens = 16", "max_tokens = 64")
        profile = profile.replace("[settings]\n", "[settings]\nsteering_scale = 1.0\n")
        profile += (
            f'\n[steering]\nfile = "{vector}"\nsha256 = "{sha((root / vector).read_bytes())}"'
        )
        profile += "\nlayers = [15]\n"
        (root / "profiles" / "brief.toml").write_text(profile, encoding="utf-8", newline="\n")

        folder = Path(tmp) / "tok"
        tokenizer = build_tokenizer(folder, True, True, TOY_TEMPLATE)
        seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tokenizer, REPLIES)
        backend = LlamaCppBackend(load_server_config(root), root / "logs")
        session = session_module.Session(
            root, backend=backend, tokenizer_loader=lambda r, v: tokenizer
        )
        c = Commands(session)

        def run(line: str, emit: Callable[[dict], None] = lambda e: None) -> Any:
            return c.run(*line.partition(" ")[::2], emit)

        def cancel_at_3(event: dict[str, Any]) -> None:
            if event["event"] == "sweep_value" and event["value"] == 3.0:
                assert run("cancel")["cancelled"]

        run("profile brief")
        first = run("say Tell me about the wren.")["call"]
        assert first["output_text"] == FIRST, first["output_text"]
        swept = run("sweep steering_scale")
        assert [v["value"] for v in swept["values"]] == [0.0, 0.5, 1.5], swept
        cancelled = run("sweep steering_scale 2 3", cancel_at_3)
        assert cancelled.get("cancelled") is True, cancelled
        assert [len(v["replies"]) for v in cancelled["values"]] == [1, 0], cancelled
        (used,) = swept["values"][1]["replies"]
        used = used["call"]["call_id"]
        run("set steering_scale 0.5")
        run(f"mark {used} plain")
        run(f"note {used} Made by v0.5.2's code: the sweep's reply at 0.5, used in this chat.")
        replay = run(f"replay {used}")
        assert replay["replay"]["identical"], replay
        assert not seen["replies"], seen["replies"]  # each reply was sent once
        log = session.conversation.log.path
        session.close()
        text = log.read_text(encoding="utf-8").replace(str(root.resolve()), "/project")
        text = text.replace(str(root), "/project")
        text = text.replace(str(folder.resolve()), "/tokenizer").replace(str(folder), "/tokenizer")
        text = text.replace(str(REPO.resolve()), "/repo").replace(str(REPO), "/repo")
        assert tmp not in text  # a name is never a path
        # Each start's strength, from its --control-vector-scaled FILE:SCALE; 0 starts none.
        flag = "--control-vector-scaled"
        starts = [
            a[a.index(flag) + 1].rpartition(":")[2] if flag in a else "0" for a in seen["argv"]
        ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "v0.5.2.jsonl").write_text(text, encoding="utf-8", newline="\n")
    rows = [json.loads(line) for line in text.splitlines()]
    print(len(rows), "records:", " ".join(r["type"] for r in rows), file=sys.stderr)
    print("starts at:", " ".join(starts), file=sys.stderr)
    for r in rows:
        if r["type"] in ("call", "replay"):
            steering = (r.get("request") or {}).get("steering")
            print(
                r["type"], r.get("stop_type"), steering and steering["scale"],
                r.get("identical"), repr(r.get("output_text")), file=sys.stderr,
            )  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: uv run python scripts/make_golden_v052.py OUT_FOLDER")
    main(Path(sys.argv[1]))
