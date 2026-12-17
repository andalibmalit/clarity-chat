"""`clarity run --scales`: each steered profile at each strength, on the same openings and
seeds. On Transformers the fake backend; on llama.cpp the real backend on the fake
llama-server (tests/fake_llama.py). Every text is made up."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import cli
from clarity_chat.batch import run_batch
from clarity_chat.logs import read_records
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fake_llama import fake_llama, startup
from tests.fakes import FakeBackend
from tests.test_meaning import raised
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import each_call_ran_on_its_server, scales, session_on
from tests.test_steering_llama_cpp import model_like

OPENINGS = "The kettle sang twice.\n---\nAsk me about otters.\n"


def transformers_session(root: Path, tokenizer, run_dir: Path) -> Session:
    backend = FakeBackend(None, n_ctx=512, tokenizer=tokenizer)
    backend.name = "transformers"
    return Session(root, backend=backend, logs_dir=run_dir, tokenizer_loader=lambda r, v: tokenizer)


def run_at(session: Session, run_dir: Path, names: list[str], at: list[float], seeds=1):
    """Run `names` at the strengths `at`: (what it raised or None, what it wrote)."""
    (session.root / "openings.txt").write_text(OPENINGS, encoding="utf-8")
    said: list[str] = []
    batch: Any = run_batch  # takes scales= when --scales is built
    ran = raised(
        lambda: batch(
            session,
            "run-test",
            run_dir,
            session.root / "openings.txt",
            names,
            seeds,
            said.append,
            scales=at,
        )
    )
    return ran, "".join(said)


def key_of(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "key.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def records_of(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "calls.jsonl"
    return list(read_records(path)) if path.exists() else []


@pytest.fixture
def steered_root(root):
    """Two steered Transformers profiles on one vector, `calm` at ×4 and `brisk` at ×2."""
    steer_root(root)
    steered(root, "calm", scale="4.0")
    steered(root, "brisk", scale="2.0")
    return root


def test_each_label_says_its_strength_and_its_call_ran_at_it(steered_root, tiny_tokenizer):
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm", "brisk"], [0.0, 6.0])
    labels = [label for o in key_of(run_dir).get("openings", []) for label in o["labels"].values()]
    pairs = sorted((label["profile"], label.get("steering_scale")) for label in labels)
    assert pairs == sorted([(p, s) for p in ("calm", "brisk") for s in (0.0, 6.0)] * 2), (
        "key.json's labels don't each give a profile and strength"
    )
    calls = {r["call_id"]: r for r in records_of(run_dir) if r["type"] == "call"}
    for label in labels:
        assert calls[label["call_id"]]["settings"]["steering_scale"] == {
            "value": label["steering_scale"],
            "origin": "run",
        }
    assert ran is None, f"the run stopped: {ran!r}"


def test_the_run_record_and_key_json_keep_the_scales(steered_root, tiny_tokenizer):
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm"], [4.0, 0.0, -2.5])
    run = next((r for r in records_of(run_dir) if r["type"] == "run"), {})
    assert run.get("scales") == [4.0, 0.0, -2.5]
    assert key_of(run_dir).get("scales") == [4.0, 0.0, -2.5]
    assert ran is None, f"the run stopped: {ran!r}"


def test_a_run_without_scales_records_none(steered_root, tiny_tokenizer):
    """A guard: without --scales the record and labels are as before (scales added always
    fails here)."""
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    (steered_root / "openings.txt").write_text(OPENINGS, encoding="utf-8")
    run_batch(session, "run-test", run_dir, steered_root / "openings.txt", ["calm"], 1, print)
    run = next(r for r in records_of(run_dir) if r["type"] == "run")
    assert "scales" not in run
    labels = [label for o in key_of(run_dir)["openings"] for label in o["labels"].values()]
    assert all("steering_scale" not in label for label in labels)


def test_blind_md_stays_blind_to_profile_and_strength(steered_root, tiny_tokenizer):
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm", "brisk"], [0.0, 6.0], seeds=2)
    path = run_dir / "blind.md"
    blind = path.read_text(encoding="utf-8") if path.exists() else ""
    # each opening's 8 replies: 2 profiles, 2 strengths, 2 seeds
    assert blind.count("\n## ") == 16, "blind.md doesn't hold every strength's replies"
    for given in ("calm", "brisk", "6.0", "0.0", "steering", "scale", "strength", "×"):
        assert given not in blind, f"blind.md gives away {given!r}"
    assert ran is None, f"the run stopped: {ran!r}"


def test_a_profile_with_no_vector_is_refused_by_name_before_any_model_loads(
    steered_root, tiny_tokenizer
):
    steered(steered_root, "plain", steering="", scale=None)
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm", "plain"], [0.0, 4.0])
    assert str(ran) == (
        "Profile plain has no [steering] vector, so --scales can't set its strength. "
        "Leave it out, or give it a [steering] table."
    )
    assert isinstance(ran, ConfigError)
    backend: Any = session.backend
    assert backend.started == []
    assert not (run_dir / "calls.jsonl").exists()


@pytest.mark.parametrize(
    ("at", "message"),
    [
        ([4.0, 2.0, 4.0], "--scales gives 4.0 twice. Give each strength once."),
        ([4.0, math.nan], "--scales: steering_scale must be"),
    ],
)
def test_a_strength_given_twice_or_out_of_range_is_refused_before_any_model_loads(
    steered_root, tiny_tokenizer, at, message
):
    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm"], at)
    assert str(ran).startswith(message), f"not refused as expected: {ran!r}"
    assert isinstance(ran, ConfigError)
    backend: Any = session.backend
    assert backend.started == []


def test_each_profile_and_strength_is_one_server_start_said_before_the_run(
    monkeypatch, root, tiny_tokenizer
):
    """On llama.cpp the vector is added when the model starts, so each strength is its own
    server, and the run says how many starts before the first."""
    steer_root(root)
    model_like(root)
    seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    steered(root, "calm", scale="4.0", backend="llama.cpp")
    run_dir = root / "runs" / "run-test"
    session = session_on(root, tiny_tokenizer)
    try:
        ran, said = run_at(session, run_dir, ["calm"], [2.0, 0.0, 4.0])
    finally:
        session.close()
    assert said.startswith("Run run-test: 6 calls, 3 model starts.\n"), said[:80]
    assert scales(seen) == [2.0, 0.0, 4.0]
    assert each_call_ran_on_its_server(run_dir / "calls.jsonl") == 6
    assert ran is None, f"the run stopped: {ran!r}"


def test_a_strength_too_large_for_llama_cpp_is_refused_before_any_server_starts(
    monkeypatch, root, tiny_tokenizer
):
    """llama.cpp adds the scaled vector in float32, so a strength whose product isn't
    finite there is refused as the profile's own would be."""
    steer_root(root)
    model_like(root)
    seen = fake_llama(monkeypatch, root, {"tiny": startup()}, tiny_tokenizer)
    steered(root, "calm", scale="4.0", backend="llama.cpp")
    run_dir = root / "runs" / "run-test"
    session = session_on(root, tiny_tokenizer)
    try:
        ran, _ = run_at(session, run_dir, ["calm"], [4.0, 3e38])
    finally:
        session.close()
    assert "isn't finite in float32" in str(ran), f"not refused as expected: {ran!r}"
    assert seen["argv"] == []


def test_the_inspect_export_writes_one_log_per_profile_and_strength(steered_root, tiny_tokenizer):
    pytest.importorskip("inspect_ai")
    from inspect_ai.log import read_eval_log

    from clarity_chat.export_inspect import export_run

    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm", "brisk"], [0.0, 6.0], seeds=2)
    assert ran is None, f"the run stopped: {ran!r}"
    result = export_run(session, run_dir)
    names = [Path(f["path"]).name for f in result["files"]]
    assert names == [
        "1-calm-x0.0.eval",
        "2-calm-x6.0.eval",
        "3-brisk-x0.0.eval",
        "4-brisk-x6.0.eval",
    ]
    calls = {r["call_id"]: r for r in records_of(run_dir) if r["type"] == "call"}
    for f, (profile, scale) in zip(
        result["files"],
        [("calm", 0.0), ("calm", 6.0), ("brisk", 0.0), ("brisk", 6.0)],
        strict=True,
    ):
        log = read_eval_log(f["path"])
        assert log.eval.model == f"clarity/{profile}-x{scale}"
        assert f["calls"] == 4  # two openings, two seeds
        held = {
            (
                calls[s.metadata["call_id"]]["profile"]["name"],
                s.metadata["settings"]["steering_scale"]["value"],
            )
            for s in log.samples or []
        }
        assert held == {(profile, scale)}


def test_a_key_json_whose_strengths_disagree_with_the_calls_is_refused(
    steered_root, tiny_tokenizer
):
    """Each label's strength picks its call's log, so a key.json whose strengths were
    swapped would file calls under the wrong strength: the export refuses it instead."""
    pytest.importorskip("inspect_ai")
    from clarity_chat.export_inspect import export_run

    run_dir = steered_root / "runs" / "run-test"
    session = transformers_session(steered_root, tiny_tokenizer, run_dir)
    ran, _ = run_at(session, run_dir, ["calm"], [0.0, 6.0])
    assert ran is None, f"the run stopped: {ran!r}"
    key = key_of(run_dir)
    for opening in key["openings"]:  # swapped wholesale: no opening has two at one strength
        for label in opening["labels"].values():
            label["steering_scale"] = 6.0 - label["steering_scale"]
    (run_dir / "key.json").write_text(json.dumps(key), encoding="utf-8")
    refused = raised(lambda: export_run(session, run_dir))
    assert isinstance(refused, ConfigError), f"the export went ahead: {refused!r}"
    assert "key.json gives profile calm at 0.0 calls at 6.0" in str(refused)
    assert not (run_dir / "inspect").exists()


def test_clarity_run_takes_scales(monkeypatch, root):
    got: dict[str, Any] = {}

    def cmd_run(root, openings, profiles, seeds, on_server, scales=None):
        got.update(profiles=profiles, scales=scales)
        return 0

    monkeypatch.setattr(cli, "cmd_run", cmd_run)
    argv = ["--root", str(root), "run", "--openings", "o.txt", "--profiles", "calm"]

    def code(args: list[str]) -> int | str | None:
        try:
            return cli.main(args)
        except SystemExit as e:  # argparse's refusal of an option it doesn't know
            return e.code

    first = code([*argv, "--scales", "0", "4", "-2.5"])
    assert got.get("scales") == [0.0, 4.0, -2.5]
    assert first == 0
    got.clear()
    assert code(argv) == 0
    assert got == {"profiles": ["calm"], "scales": None}
