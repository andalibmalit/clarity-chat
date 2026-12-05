"""Clarity reads a tokenizer from the Hugging Face cache only by commit hash. A log is
untrusted, and for a branch or tag name the cache answers with whatever its `refs` file
names, which can be a folder outside the cache. A made-up cache and tokenizer only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clarity_chat import cli
from clarity_chat.profiles import ConfigError
from clarity_chat.render import Tokenizer
from clarity_chat.session import Session
from tests.conftest import build_tokenizer
from tests.fakes import FakeBackend

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def refused(repo: str, revision: str) -> str:
    return (
        f"Tokenizer {repo}'s revision {revision!r} isn't a commit hash, so Clarity won't "
        "read it from the Hugging Face cache."
    )


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A cache whose test/tiny has a snapshot at COMMIT and a `refs/main` that names a
    tokenizer outside the cache."""
    from huggingface_hub import constants

    hub = tmp_path / "hub"
    repo = hub / "models--test--tiny"
    build_tokenizer(repo / "snapshots" / COMMIT, None, False)
    build_tokenizer(tmp_path / "outside", None, False)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("../../../outside", encoding="utf-8")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    return hub


def test_a_commit_hash_reads_its_snapshot(hub):
    tokenizer = Tokenizer.from_hub("test/tiny", COMMIT)
    assert tokenizer.source == {"repo": "test/tiny", "revision": COMMIT}


@pytest.mark.parametrize("revision", ["main", COMMIT.upper(), COMMIT + "\n", "../../x"])
def test_a_revision_that_isn_t_a_commit_hash_is_refused(hub, revision):
    with pytest.raises(ConfigError) as error:
        Tokenizer.from_hub("test/tiny", revision)
    assert str(error.value) == refused("test/tiny", revision)


def logged_with_revision(root: Path, tiny_tokenizer: Tokenizer, revision: str) -> tuple[Path, str]:
    """A chat's log whose call names `revision` as its tokenizer's, and has no
    `message_spans`, as a call logged before they were, so export derives them."""
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    conversation = session.new_conversation("text")
    call_id = session.say("Hi").record["call_id"]
    session.close()
    path = conversation.log.path
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["type"] == "call":
            row["model"]["tokenizer_revision"] = revision
            del row["message_spans"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path, call_id


def test_replay_refuses_a_log_whose_tokenizer_revision_isn_t_a_commit(
    hub, fetched_root, tiny_tokenizer, monkeypatch, capsys
):
    """`clarity replay` loads the tokenizer the call names, with the real loader."""
    path, call_id = logged_with_revision(fetched_root, tiny_tokenizer, "main")

    def session(root, logs_dir, on_server=None):
        backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
        return Session(root, backend=backend, logs_dir=logs_dir, on_server=on_server)

    monkeypatch.setattr(cli, "Session", session)
    assert cli.main(["--root", str(fetched_root), "replay", str(path), call_id]) == 1
    assert capsys.readouterr().err == f"clarity: {refused('test/tiny', 'main')}\n"


def test_export_says_why_it_can_t_derive_spans_with_a_revision_that_isn_t_a_commit(
    hub, fetched_root, tiny_tokenizer
):
    """Export goes on without a tokenizer it can't load, saying why in the call's row, as
    for one not in the cache; it doesn't read the folder the `refs` file names."""
    path, _ = logged_with_revision(fetched_root, tiny_tokenizer, "main")
    assert cli.main(["--root", str(fetched_root), "export", str(path)]) == 0
    exported = fetched_root / "logs" / "exports" / path.name
    rows = [json.loads(line) for line in exported.read_text(encoding="utf-8").splitlines()]
    (call,) = [row for row in rows if row.get("type") == "call"]
    assert call["message_spans"] == {"unavailable": f"ConfigError: {refused('test/tiny', 'main')}"}
