"""Golden logs: one small made-up log written by each released version's code, never edited.

Current code must still read, replay and annotate every one of them: replay is Clarity's
promise, and it covers logs written by older versions. A release may add more than one, each
named for its release and what sets it apart: `v0.5.1-open` is a chat whose prompt ends
inside an open `<think>`, and `v0.3.1-html` one with an HTML attachment.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from clarity_chat.commands import settings_view
from clarity_chat.logs import SCHEMA_VERSION, read_records
from clarity_chat.session import Session, annotate_log
from tests.conftest import MODELS, STEERABLE
from tests.fakes import FakeBackend

GOLDEN = Path(__file__).parent / "fixtures" / "golden"
# Written by the fake before it took llama.cpp's shapes (end token, max_tokens).
BEFORE_V0_2_3 = {"v0.1.0", "v0.2.0", "v0.2.1", "v0.2.2"}
LOGS = sorted(GOLDEN.glob("*.jsonl"))


def test_the_golden_logs_are_found():
    assert GOLDEN / "v0.1.0.jsonl" in LOGS  # an empty glob would skip every test below


VECTOR = Path(__file__).parent / "fixtures" / "steering" / "smollm2-repeng.gguf"
# v0.4.5's log is steered with a vector `clarity vector make` made, at the same shape.
MADE = VECTOR.with_name("brief-hf-chat.gguf")


@pytest.fixture
def steerable(fetched_root) -> Path:
    """The project v0.2.2's golden log was written in: the tiny model has Transformers weights
    (a config.json the repeng test vector fits) and the vector sits where the log says."""
    from clarity_chat.models import read_lock, write_lock_entry
    from tests.test_steering_llama_cpp import model_like

    # v0.4.7's log is steered on llama.cpp, which checks the vector against the GGUF: a
    # made-up llama file of SmolLM2's shape, as the log's model was. Before `mine` copies
    # tiny's lock entry.
    model_like(fetched_root, width=STEERABLE["hidden_size"], blocks=STEERABLE["num_hidden_layers"])
    weights = fetched_root / "models" / "tiny-hf"
    weights.mkdir(parents=True)
    (weights / "config.json").write_text(json.dumps(STEERABLE), encoding="utf-8")
    entry = read_lock(fetched_root)["models"]["tiny"]
    write_lock_entry(fetched_root, "tiny", {**entry, "source_dir": "models/tiny-hf"})
    # v0.4.0's log is on your own entry, `mine`: tiny's pins, in local/models.toml.
    (fetched_root / "local").mkdir(exist_ok=True)  # the fetch made it
    (fetched_root / "local" / "models.toml").write_text(
        MODELS.replace("[tiny]", "[mine]"), encoding="utf-8"
    )
    write_lock_entry(fetched_root, "mine", {**entry, "name": "mine"})
    (fetched_root / "local" / "vectors").mkdir(parents=True)
    for vector in (VECTOR, MADE):
        shutil.copy(vector, fetched_root / "local" / "vectors" / vector.name)
    return fetched_root


@pytest.fixture(params=LOGS, ids=lambda p: p.stem)
def golden(request, tmp_path) -> Path:
    """A copy, because replay and marks append to the log."""
    return Path(shutil.copy(request.param, tmp_path / request.param.name))


@pytest.fixture
def golden_tokenizer(
    golden,
    tiny_tokenizer,
    chat_tokenizer,
    harmony_dated_tokenizer,
    think_tokenizer,
    open_think_tokenizer,
):
    """The tokenizer the log was written with: v0.3.1's chat-mode log (attachments need
    chat mode) used the tests' chat tokenizer, with the toy template; v0.5.0's the same
    with gpt-oss's markers and a dated template; v0.5.1's the same with think tags of one
    token each, and v0.5.1-open's with a template that opens the block and tags as plain
    text. The others are in text mode, on the plain one."""
    by_stem = {
        "v0.5.0": harmony_dated_tokenizer,
        "v0.5.1": think_tokenizer,
        "v0.5.1-open": open_think_tokenizer,
    }
    if golden.stem in by_stem:
        return by_stem[golden.stem]
    first = json.loads(golden.read_text(encoding="utf-8").splitlines()[0])
    return chat_tokenizer if 'mode = "chat"' in first["profile"]["toml"] else tiny_tokenizer


def test_every_record_reads(golden):
    rows = list(read_records(golden))
    assert all(r["schema_version"] <= SCHEMA_VERSION for r in rows)
    assert rows[0]["type"] == "conversation"
    assert {"turn", "call", "mark", "note", "replay"} <= {r["type"] for r in rows}


def test_every_reply_replays_identically(golden, steerable, golden_tokenizer):
    calls = [r for r in read_records(golden) if r["type"] == "call" and r.get("turn_id")]
    complete = [c for c in calls if c["stop_type"] != "cancelled"]
    backend = FakeBackend([c["output_text"] for c in complete], tokenizer=golden_tokenizer)
    backend.before_v0_2_3 = golden.stem in BEFORE_V0_2_3  # the fake that wrote these logs
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    for call in complete:
        record = session.replay(golden, call["call_id"])
        assert record["identical"], call["call_id"]
        # a change to how a format splits would flag every old call as an edited log
        assert "split_differs" not in record["flags"], call["call_id"]
        assert backend.calls[-1]["token_ids"] == call["prompt_ids"]
        sent = backend.calls[-1]["steering"]  # None for every call before v0.2.2
        assert (sent and sent.to_json()) == call["request"].get("steering")


def test_a_reply_can_be_marked_after_the_fact(golden):
    call = next(r for r in read_records(golden) if r["type"] == "call")
    annotate_log(golden, "mark", call["call_id"], "interesting")
    last = json.loads(golden.read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "mark" and last["call_id"] == call["call_id"]


def test_every_golden_log_resumes(golden, steerable, golden_tokenizer):
    # On v0.5.0's harmony format, text outside a final message isn't the answer; on
    # v0.5.1-open's, the prompt opens a think block, which the reply closes.
    final = {"v0.5.0": "<|channel|>final<|message|>", "v0.5.1-open": "</think>"}
    final = final.get(golden.stem, "")
    backend = FakeBackend([final + " More."], tokenizer=golden_tokenizer)
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    record = session.resume(golden)
    assert record["render"] is None or record["render"]["identical"], record["render"]
    turn = session.say("One more made-up message.").turn
    assert turn is not None and turn.text == " More."
    # Resume keeps the chat's last strength: v0.2.2's log ends at 0, v0.4.7's at 2.0,
    # v0.4.9's at its profile's 1.0, and v0.5.2's at the 0.5 it used after its sweeps.
    sent = backend.calls[-1]["steering"]
    assert (sent and sent.scale) == {"v0.4.7": 2.0, "v0.4.9": 1.0, "v0.5.2": 0.5}.get(golden.stem)
    # and v0.5.3's goes on reading along its two tracked vectors.
    tracked = [(t.file, t.layers) for t in backend.calls[-1]["track"] or []]
    assert tracked == (TRACKED if golden.stem == "v0.5.3" else [])


OLD_FRAMING = (
    "Clarity no longer adds a framing line before documents: new messages here go without the "
    "one earlier messages had."
)


def test_a_resumed_log_with_the_old_default_framing_says_new_messages_go_without(
    golden, steerable, golden_tokenizer
):
    """Logs from v0.3.1 to v0.5.3 sent attached and found documents after Clarity's own
    framing line. Clarity no longer writes one, so a new message in such a chat goes without
    it: resume says so, once, and its record says why. Logged messages keep their line."""
    had = any(
        r["type"] == "turn" and r.get("framing_origin") == "default" and r.get("framing")
        for r in read_records(golden)
    )
    backend = FakeBackend([" More."], tokenizer=golden_tokenizer)
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    record = session.resume(golden)
    assert record.get("default_framing_logged") == (True if had else None)
    assert session.conversation is not None and session.conversation.resume_differ is not None
    said = [i["text"] for i in session.conversation.resume_differ["items"]]
    assert said.count(OLD_FRAMING) == (1 if had else 0), said


def test_every_golden_log_resumes_with_no_label_set(golden, steerable, golden_tokenizer):
    """A log from before label sets has none, by default. v0.4.8's own
    log resumes with the set it logged last, from the log, since the project has no file."""
    backend = FakeBackend([" More."], tokenizer=golden_tokenizer)
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    session.resume(golden)
    in_force = {"value": "weather", "origin": "log"} if golden.stem == "v0.4.8" else NO_SET
    labels = WEATHER["labels"] if golden.stem == "v0.4.8" else []
    expected = {**in_force, "base": in_force, "labels": labels, "sets": [], "problem": None}
    assert settings_view(session).get("label_set") == expected  # sets and problem: no file


NO_SET = {"value": None, "origin": "default"}
WEATHER = {
    "name": "weather",
    "labels": [
        {"label": "sunny", "definition": "No cloud in the made-up sky."},
        {"label": "cloudy", "definition": ""},
        {"label": "windy", "definition": "Air moving fast."},
    ],
}
TONE = {
    "name": "tone",
    "labels": [
        {"label": "calm", "definition": "Said slowly and evenly."},
        {"label": "brisk", "definition": "Said quickly."},
    ],
}


def test_the_v0_2_0_golden_log_holds_every_new_record_type():
    kinds = {r["type"] for r in read_records(GOLDEN / "v0.2.0.jsonl")}
    assert {"head", "unmark", "settings", "title", "resume", "torn_line"} <= kinds


def test_the_v0_2_1_golden_log_holds_the_new_call_fields():
    calls = [r for r in read_records(GOLDEN / "v0.2.1.jsonl") if r["type"] == "call"]
    assert all(isinstance(c["message_spans"], list) for c in calls)
    assert any("tokens" in (c.get("logprobs") or {}) for c in calls)
    assert all("logprobs" in c["settings"] for c in calls)
    regens = [c for c in calls if c.get("regen_of")]
    assert len(regens) == 4 and regens[-1]["stop_type"] == "cancelled"


def test_the_v0_2_2_golden_log_holds_a_steered_and_an_unsteered_call():
    rows = list(read_records(GOLDEN / "v0.2.2.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    assert calls[0]["request"]["steering"]["scale"] == 4.0
    assert calls[0]["profile"]["toml"].count("[steering]") == 1
    assert calls[-1]["settings"]["steering_scale"] == {"value": 0.0, "origin": "chat"}
    assert not calls[-1]["request"].get("steering")
    assert any(r["type"] == "settings" and r["name"] == "steering_scale" for r in rows)


def test_the_v0_2_3_golden_log_holds_regen_same_a_failed_call_and_end_tokens():
    rows = list(read_records(GOLDEN / "v0.2.3.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    seeds = [(c["settings"]["seed"]["value"], c["settings"]["temperature"]["value"]) for c in calls]
    assert seeds[:4] == [(42, 0.6), (43, 0.6), (42, 0.9), (43, 0.9)]  # /regen same's seeds
    assert all(c["output_ids"][-1] == 257 for c in calls[:4])  # the end token </s>
    assert calls[4]["error"] and not calls[4].get("turn_id")  # a failed call
    assert calls[5]["stop_type"] == "cancelled" and calls[5]["timings"] == {}
    assert "description" in calls[0]["profile"]["toml"]
    assert any(r["type"] == "mark" and r["call_id"] == calls[0]["call_id"] for r in rows)


def test_the_v0_3_0_golden_log_holds_a_rename_a_stop_and_a_resume_with_a_change():
    from clarity_chat.resume import what_differs

    rows = list(read_records(GOLDEN / "v0.3.0.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    assert any(r["type"] == "title" and r["title"] == "Weather, made up" for r in rows)
    stopped = calls[2]  # the page's Stop: /cancel from another thread, mid-stream
    assert stopped["stop_type"] == "cancelled" and stopped["cancelled_during"] == "reply"
    resume = next(r for r in rows if r["type"] == "resume")
    assert resume["compared_with_call"] == stopped["call_id"]
    item = what_differs(resume)[-1]  # what the page lists as "client · commit OLD → NEW"
    assert item["call"] == stopped["call_id"]
    assert item["changes"] == {"client": [{"path": "commit", "logged": "0" * 40, "now": "1" * 40}]}
    assert calls[-1]["client"]["commit"] == "1" * 40  # a reply after the resume


def test_every_golden_log_answers_the_six_reads(golden, steerable, golden_tokenizer):
    """A resumed golden log
    through every read the web interface asks, for each of its calls. None says it can't
    read the chat's records; another refusal (a failed call has no reply to compare) is a
    sentence, not a crash."""
    from clarity_chat.commands import Commands
    from clarity_chat.profiles import ConfigError

    backend = FakeBackend([" More."], tokenizer=golden_tokenizer)
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    c = Commands(session)
    c.run("resume", str(golden), lambda e: None, paths=True)
    calls = [r["call_id"] for r in read_records(golden) if r["type"] == "call"]
    asked = [(name, "") for name in ("history", "branches", "settings")]
    asked += [(name, call) for call in calls for name in ("compare", "prompt", "probs")]
    unreadable = []
    for name, args in asked:
        try:
            c.run(name, args, lambda e: None)
        except ConfigError as e:
            if "Can't read" in str(e):
                unreadable.append((name, args, str(e)))
    assert unreadable == []


def test_every_golden_log_draws_in_every_view(golden, steerable, golden_tokenizer):
    """A golden log opened by the web interface, then each view
    of the chat and of each of its calls, answers 200 and says nothing about records it
    can't read."""
    from starlette.testclient import TestClient

    from clarity_chat import web
    from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command

    logs = steerable / "logs"
    logs.mkdir(exist_ok=True)
    shutil.copy(golden, logs / golden.name)
    backend = FakeBackend([" More."], tokenizer=golden_tokenizer)
    session = Session(steerable, backend=backend, tokenizer_loader=lambda r, v: golden_tokenizer)
    calls = [r for r in read_records(golden) if r["type"] == "call"]
    views = [f"/view/{name}" for name in ("thread", "branches", "settings", "chats", "picker")]
    views += [f"/view/details?call={c['call_id']}" for c in calls]
    # Compare is for a reply; a failed call's has its own sentence, and no control asks it.
    views += [f"/view/compare?call={c['call_id']}" for c in calls if c.get("turn_id")]
    bad = []
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        answer = command(client, "resume", golden.stem).json()
        assert "result" in answer, answer
        for path in views:
            response = client.get(path, headers={**AUTH, **SAME})
            if response.status_code != 200 or "Can't read" in response.text:
                bad.append((path, response.status_code, response.text[:200]))
    assert bad == []


def test_the_v0_3_1_golden_log_holds_a_whole_attachment_and_an_excerpt():
    rows = list(read_records(GOLDEN / "v0.3.1.jsonl"))
    sent = [r for r in rows if r["type"] == "turn" and r.get("attachments")]
    assert [(t["attachments"][0]["how"], t["attachments"][0]["range"]) for t in sent] == [
        ("whole", [1, 3]),
        ("excerpt", [2, 3]),
    ]
    assert sent[0]["framing_origin"] == "default" and sent[0]["placement"] == "start"
    assert sent[1]["attachments"][0]["marker"] == "Excerpt: lines 2 to 3 of 4"
    calls = [r for r in rows if r["type"] == "call"]
    assert all(any(s.get("added") for s in c["message_spans"]) for c in calls)
    assert {"mark", "note", "replay"} <= {r["type"] for r in rows}


def test_the_v0_3_2_golden_log_holds_a_search_found_parts_and_a_miss():
    rows = list(read_records(GOLDEN / "v0.3.2.jsonl"))
    assert [r["documents"] for r in rows if r["type"] == "search"] == [["glossary"], []]
    searched = [r for r in rows if r["type"] == "turn" and "found" in r]
    assert [t["text"] for t in searched] == ["Tell me about the wren", "Any herons?"]
    hit, miss = (t["found"] for t in searched)
    assert [p["id"] for p in hit["parts"]] == ["glossary:2"] and hit["parts"][0]["text"]
    assert [d["name"] for d in hit["documents"]] == ["glossary"]
    assert (miss["matched"], miss["parts"]) == (0, [])
    calls = [r for r in rows if r["type"] == "call"]
    assert any(a["what"] == "part" for s in calls[0]["message_spans"] for a in s.get("added", []))
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == calls[0]["call_id"]


def test_the_v0_4_0_golden_log_holds_a_ban_its_check_and_your_own_entry():
    """The v0.4.0 log's three fields (the file's ban on server_start; each call's
    backend_settings entry with origin `model file`, and its check, failed once), on your own
    entry `mine`, and a replay that names the entry it ran on (model_used)."""
    rows = list(read_records(GOLDEN / "v0.4.0.jsonl"))
    (start,) = [r for r in rows if r["type"] == "server_start"]
    banned = start["model_file"]["suppress_tokens"]
    assert len(banned) == 2
    calls = [r for r in rows if r["type"] == "call"]
    assert {c["model"]["name"] for c in calls} == {"mine"}
    for call in calls:
        assert call["backend_settings"]["suppress_tokens"] == {
            "value": banned,
            "origin": "model file",
        }
    assert [c["checks"]["suppress_tokens"]["ok"] for c in calls] == [True, False]
    assert "check_failed:suppress_tokens" in calls[1]["flags"]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["model_used"] == "mine"


def test_the_v0_4_1_golden_log_holds_a_meaning_search_found_parts_and_a_miss():
    """v0.4.1's meaning search: a found by meaning (the engine and its setup, the query, the
    minimum, each part's score), a message no part reached the minimum for, and a replay,
    identical, that never searched."""
    rows = list(read_records(GOLDEN / "v0.4.1.jsonl"))
    searched = [r for r in rows if r["type"] == "turn" and "found" in r]
    assert [t["text"] for t in searched] == ["Tell me about the wren", "Any herons?"]
    hit, miss = (t["found"] for t in searched)
    assert hit["method"] == miss["method"] == "meaning"
    assert hit["engine"]["model"] == "bge-m3" and len(hit["engine"]["setup"]) == 64
    assert hit["min_similarity"] == 0.1 and hit["min_similarity_origin"] == "profile"
    assert [p["id"] for p in hit["parts"]] == ["glossary:2"]
    assert hit["parts"][0]["score"] >= hit["min_similarity"] and hit["parts"][0]["text"]
    assert (miss["matched"], miss["parts"]) == (0, [])
    replay = next(r for r in rows if r["type"] == "replay")
    calls = [r for r in rows if r["type"] == "call"]
    assert replay["identical"] and replay["call_id"] == calls[0]["call_id"]


def test_the_v0_4_2_golden_log_holds_a_start_s_build_and_a_replay_that_compared_it():
    """v0.4.2's replay compares how llama-server was built: the start logged its build
    line and system_info's features, /props' build_info is a shallow clone's "b1-COMMIT",
    and the replay, identical, found no difference and listed nothing as not recorded."""
    from clarity_chat.replay import build_info_commit, facts_from_call

    rows = list(read_records(GOLDEN / "v0.4.2.jsonl"))
    (start,) = [r for r in rows if r["type"] == "server_start"]
    (call,) = [r for r in rows if r["type"] == "call"]
    facts = facts_from_call(call, start)
    assert facts["build"]["line"].endswith("with AppleClang 21.0.0.21000334 for Darwin arm64")
    assert "MATMUL_INT8 = 1" in facts["build"]["features"]
    assert start["build_info"].startswith("b1-")
    assert facts["build_info"] == build_info_commit(start["build_info"]) == start["build_info"][3:]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == call["call_id"]
    assert replay["differences"] == {} and "not_recorded" not in replay


def test_the_v0_4_4_golden_log_holds_a_chat_s_own_size_and_search_key_through_a_resume():
    """v0.4.4's /set for the search keys and ctx_size: each settings record's chat_settings, a
    second start at the chat's size, a call at it, and a quit and resume that took the chat's size
    (origin chat, no warning) and ran the next call at it too."""
    rows = list(read_records(GOLDEN / "v0.4.4.jsonl"))
    assert rows[0]["ctx_size"] == {"value": 8192, "origin": "server.toml"}
    settings = [
        (r["name"], r["value"], r["chat_settings"]) for r in rows if r["type"] == "settings"
    ]
    assert settings == [
        ("search_method", "words", {"search_method": "words"}),
        ("ctx_size", 4096, {"search_method": "words", "ctx_size": 4096}),
    ]
    starts = [r["flags"]["ctx-size"] for r in rows if r["type"] == "server_start"]
    assert starts == [8192, 4096, 4096]
    (resume,) = [r for r in rows if r["type"] == "resume"]
    assert resume["ctx_size"] == {"value": 4096, "origin": "chat"}
    assert resume["chat_settings"] == {"search_method": "words", "ctx_size": 4096}
    assert resume["warnings"] == []
    calls = [r for r in rows if r["type"] == "call"]
    assert [c["n_ctx"] for c in calls] == [4096, 4096]
    assert rows.index(resume) < rows.index(calls[1])
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == calls[0]["call_id"]


def test_the_v0_4_5_golden_log_holds_a_call_steered_with_a_made_vector_and_regen_same():
    """v0.4.5's steering: a profile steered with the snippet `clarity vector make` printed (its
    file, sha256 and middle block, at scale 1.0), a steered call that replays identically, then /set
    steering_scale 0 and /regen same, the guides' way to compare."""
    rows = list(read_records(GOLDEN / "v0.4.5.jsonl"))
    calls = [r for r in rows if r["type"] == "call"]
    steering = {
        "file": "local/vectors/brief-hf-chat.gguf",
        "sha256": hashlib.sha256(MADE.read_bytes()).hexdigest(),
        "scale": 1.0,
        "layers": [15],
    }
    assert calls[0]["request"]["steering"] == steering
    assert calls[0]["settings"]["steering_scale"] == {"value": 1.0, "origin": "profile"}
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == calls[0]["call_id"]
    assert calls[1]["regen_of"] == calls[0]["call_id"]
    assert calls[1]["settings"]["seed"] == {"value": 42, "origin": "regen"}
    assert calls[0]["settings"]["seed"] == {"value": 42, "origin": "profile"}
    assert calls[1]["settings"]["steering_scale"] == {"value": 0.0, "origin": "chat"}
    assert not calls[1]["request"].get("steering")


def test_the_v0_4_6_golden_log_holds_the_converter_s_requirements_sha256():
    """A call on a converted model carries the sha256 of the
    converter-requirements.txt its converter's environment was installed from, in
    model.converted_with.converter, beside the lock's other converter facts but packages."""
    rows = list(read_records(GOLDEN / "v0.4.6.jsonl"))
    call = next(r for r in rows if r["type"] == "call")
    converter = call["model"]["converted_with"]["converter"]
    assert converter["requirements_sha256"] == "0" * 64
    assert "packages" not in converter
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == call["call_id"]


def test_the_v0_4_7_golden_log_holds_steered_llama_cpp_starts_and_their_check():
    """v0.4.7 steers llama.cpp: each start records the vector it was started with, each
    steered call logs request.steering (never sent) and checks.steering_start for its
    server, /set steering_scale 2.0 starts the model again, and a replay of the first call
    from a new session started the server at that call's 4.0, identical."""
    rows = list(read_records(GOLDEN / "v0.4.7.jsonl"))
    steering = {
        "file": "local/vectors/smollm2-repeng.gguf",
        "sha256": hashlib.sha256(VECTOR.read_bytes()).hexdigest(),
        "scale": 4.0,
        "layers": [10, 15, 20],
    }
    starts = [r for r in rows if r["type"] == "server_start"]
    assert [s["steering"] for s in starts] == [
        steering,
        {**steering, "scale": 2.0},
        steering,
    ]
    for start in starts:
        scaled = start["argv"][start["argv"].index("--control-vector-scaled") + 1]
        assert scaled.endswith(f":{start['steering']['scale']}")
        assert start["argv"][start["argv"].index("--control-vector-layer-range") + 1 :][:2] == [
            "10",
            "20",
        ]
    calls = [r for r in rows if r["type"] == "call"]
    assert [c["request"]["steering"] for c in calls] == [steering, {**steering, "scale": 2.0}]
    assert [c["checks"]["steering_start"] for c in calls] == [
        {"ok": True, "server_id": starts[0]["server_id"]},
        {"ok": True, "server_id": starts[1]["server_id"]},
    ]
    assert any(r["type"] == "settings" and r["name"] == "steering_scale" for r in rows)
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == calls[0]["call_id"]
    assert replay["server_id"] == starts[2]["server_id"]


def test_the_v0_4_8_golden_log_holds_its_label_sets():
    """The profile's set is logged with the chat, each /set label_set logs
    the set it takes (a reset too, with value null and the profile's set), and marks in and
    outside the set are logged alike: the warning is said, never logged."""
    rows = list(read_records(GOLDEN / "v0.4.8.jsonl"))
    assert rows[0]["label_set"] == WEATHER
    sets = [r for r in rows if r["type"] == "settings" and r["name"] == "label_set"]
    assert [(s["value"], s["label_set"]) for s in sets] == [("tone", TONE), (None, WEATHER)]
    assert [(r["type"], r["label"]) for r in rows if r["type"] in ("mark", "unmark")] == [
        ("mark", "calm"),
        ("mark", "landed"),
        ("unmark", "landed"),
    ]
    marks = [r for r in rows if r["type"] == "mark"]
    unmark = next(r for r in rows if r["type"] == "unmark")
    assert unmark["mark_id"] == marks[1]["mark_id"]
    call = next(r for r in rows if r["type"] == "call")
    assert "label_set" not in call["settings"]  # no call holds the set
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == call["call_id"]


def test_the_guide_s_lines_print_the_set_each_mark_in_the_v0_4_8_log_was_made_under(
    capsys,
):
    """The guide's Python lines, run on v0.4.8's golden log."""
    guide = (Path(__file__).parents[1] / "docs" / "guides.md").read_text(encoding="utf-8")
    section = guide.split("## Label replies with your own labels\n", 1)[1].split("\n## ", 1)[0]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    path = str(GOLDEN / "v0.4.8.jsonl")
    exec(code.replace("logs/CONVERSATION_ID.jsonl", path), {})
    call = next(r for r in read_records(GOLDEN / "v0.4.8.jsonl") if r["type"] == "call")
    out = capsys.readouterr().out
    assert out == f"{call['call_id']} calm {TONE}\n{call['call_id']} landed {TONE}\n"


def test_the_v0_4_9_golden_log_holds_the_profile_steer_writes():
    """v0.4.9's /steer writes a steered copy of the target profile and opens a chat on it.
    The log holds that copy as written: the target's file with its description naming the
    vector, the pairs file and the maker, steering_scale 1.0 under [settings], and a
    [steering] table at the middle block. Its call is steered with that vector, and the
    replay is identical."""
    rows = list(read_records(GOLDEN / "v0.4.9.jsonl"))
    profile = rows[0]["profile"]
    assert profile["path"] == "/project/local/profiles/brief-chat.toml"
    digest = hashlib.sha256(MADE.read_bytes()).hexdigest()
    assert profile["toml"] == (
        'description = "Steered by local/vectors/brief-hf-chat.gguf, made from '
        'local/pairs/brief.toml on hf-chat: Plain replies against ornate ones."\n'
        'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\nsystem = "Be brief."\n\n'
        "[settings]\nsteering_scale = 1.0\nmax_tokens = 16\nseed = 42\n\n"
        f'[steering]\nfile = "local/vectors/brief-hf-chat.gguf"\nsha256 = "{digest}"\n'
        "layers = [15]\n"
    )
    call = next(r for r in rows if r["type"] == "call")
    assert call["request"]["steering"] == {
        "file": "local/vectors/brief-hf-chat.gguf",
        "sha256": digest,
        "scale": 1.0,
        "layers": [15],
    }
    assert call["settings"]["steering_scale"] == {"value": 1.0, "origin": "profile"}
    assert call["checks"]["steering_start"]["ok"]
    assert [r["type"] for r in rows if r["type"] in ("mark", "note")] == ["mark", "note"]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == call["call_id"]


def test_the_v0_5_0_golden_log_holds_reasoning_no_answer_and_a_regenerate():
    """v0.5.0 splits a thinking model's reply by its token IDs. On gpt-oss's harmony format and
    a template that writes the date, pinned by template_date: a reply with reasoning and an
    answer, replayed identically; a reply with reasoning and no answer, flagged and warned;
    and a regenerate of it that answers. Each turn keeps its reasoning beside its text."""
    rows = list(read_records(GOLDEN / "v0.5.0.jsonl"))
    assert rows[0]["template_date"] == "2026-12-01"
    calls = [r for r in rows if r["type"] == "call"]
    assert {c["thinking_format"] for c in calls} == {"harmony"}
    assert all(c["prompt_text"].startswith("01 Dec 2026\n") for c in calls)
    replies = [r for r in rows if r["type"] == "turn" and r["role"] == "assistant"]
    assert [(t["text"], t.get("reasoning")) for t in replies] == [
        ("Wrens sing near water.", "Made-up reasoning about wrens."),
        ("", "Made-up reasoning, then nothing."),
        ("Herons wade.", "Made-up reasoning, again."),
    ]
    reasoned, unanswered, regenerated = calls
    assert [s["kind"] for s in reasoned["output_spans"]] == [
        "marker", "reasoning", "marker", "answer", "marker",
    ]  # fmt: skip
    assert unanswered["flags"] == ["empty_reply"]
    assert unanswered["warnings"] == ["The reply ended without an answer."]
    assert regenerated["regen_of"] == unanswered["call_id"]
    assert all(c["stop_type"] == "eos" for c in calls)  # under max_tokens, so replay is exact
    assert [r["type"] for r in rows if r["type"] in ("mark", "note")] == ["mark", "note"]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == reasoned["call_id"]
    # The replay keeps its reply's split, as the call does.
    assert replay.get("thinking_format") == reasoned["thinking_format"]
    assert replay.get("output_spans") == reasoned["output_spans"]


def test_the_v0_5_1_golden_log_holds_one_token_tags_no_answer_and_a_regenerate():
    """v0.5.1 splits replies that reason between `<think>` and `</think>`. With each tag one
    token and a reply that opens its own block: a reply with reasoning and an answer,
    replayed identically; a reply with reasoning and no answer, flagged and warned; and a
    regenerate of it that answers. Each turn keeps its reasoning beside its text."""
    path = GOLDEN / "v0.5.1.jsonl"
    assert path.is_file(), f"no {path.name}"
    rows = list(read_records(path))
    calls = [r for r in rows if r["type"] == "call"]
    assert {c["thinking_format"] for c in calls} == {"think_tags"}
    replies = [r for r in rows if r["type"] == "turn" and r["role"] == "assistant"]
    assert [(t["text"], t.get("reasoning")) for t in replies] == [
        ("Wrens sing near water.", "Made-up musing about wrens.\n"),
        ("", "Made-up musing, then nothing.\n"),
        ("Herons wade.", "Made-up musing, again.\n"),
    ]
    reasoned, unanswered, regenerated = calls
    assert [(s["kind"], s["text"]) for s in reasoned["output_spans"]] == [
        ("marker", "<think>\n"),
        ("reasoning", "Made-up musing about wrens.\n"),
        ("marker", "</think>\n\n"),
        ("answer", "Wrens sing near water."),
        ("marker", "</s>"),
    ]
    assert unanswered["flags"] == ["empty_reply"]
    assert unanswered["warnings"] == ["The reply ended without an answer."]
    assert regenerated["regen_of"] == unanswered["call_id"]
    # The next prompt holds each earlier answer alone.
    assert "<assistant>Wrens sing near water.</s>" in unanswered["prompt_text"]
    assert "musing" not in unanswered["prompt_text"]
    assert all(c["stop_type"] == "eos" for c in calls)  # under max_tokens, so replay is exact
    assert [r["type"] for r in rows if r["type"] in ("mark", "note")] == ["mark", "note"]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == reasoned["call_id"]
    assert replay.get("output_spans") == reasoned["output_spans"]


def test_the_v0_5_1_open_golden_log_holds_plain_tags_and_a_tag_sharing_tokens():
    """With a prompt that ends inside an open `<think>` and tags as plain text over several
    tokens: a reply whose closing tag shares its last token with the newlines after it,
    replayed identically; and one whose closing tag shares a token with the text on each
    side, cut by character."""
    path = GOLDEN / "v0.5.1-open.jsonl"
    assert path.is_file(), f"no {path.name}"
    rows = list(read_records(path))
    calls = [r for r in rows if r["type"] == "call"]
    assert {c["thinking_format"] for c in calls} == {"think_tags"}
    assert all(c["prompt_text"].endswith("<assistant><think>") for c in calls)
    plain, shared = calls
    assert [(s["kind"], s["text"]) for s in plain["output_spans"]] == [
        ("reasoning", "Made-up musing.\n"),
        ("marker", "</think>\n\n"),
        ("answer", '{\n"word": 1\n}'),
        ("marker", "</s>"),
    ]
    assert [(s["kind"], s["text"]) for s in shared["output_spans"]] == [
        ("reasoning", "Made-up musing about herons."),
        ("marker", "</think>"),
        ("answer", "{2}"),
        ("marker", "</s>"),
    ]
    # The tag's first token holds the reasoning's full stop, its last the answer's brace.
    ids, marker = shared["output_ids"], shared["output_spans"][1]["tokens"]
    assert len(ids[slice(*marker)]) == 3
    assert all(c["flags"] == [] and c["stop_type"] == "eos" for c in calls)
    assert '<assistant>{\n"word": 1\n}</s>' in shared["prompt_text"]
    assert "musing" not in shared["prompt_text"]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == plain["call_id"]
    assert replay.get("output_spans") == plain["output_spans"]


def test_the_v0_5_2_golden_log_holds_a_sweep_a_cancelled_sweep_and_a_use():
    """On llama.cpp at the profile's 1.0: /sweep steering_scale makes a reply at 0, 0.5 and
    1.5, each on a start at its strength, then puts the head and the setting back. A second
    sweep, at 2 and 3, is cancelled after the reply at 2. Then /set steering_scale 0.5, as
    "Use 0.5 in this chat" sends, and a mark, a note and an identical replay of the reply
    at 0.5. A sweep adds no record kind."""
    path = GOLDEN / "v0.5.2.jsonl"
    assert path.is_file(), f"no {path.name}"
    rows = list(read_records(path))
    assert {r["type"] for r in rows} == {
        "conversation", "server_start", "turn", "call", "settings", "head", "mark", "note",
        "replay",
    }  # fmt: skip
    steering = {
        "file": "local/vectors/brief-hf-chat.gguf",
        "sha256": hashlib.sha256(MADE.read_bytes()).hexdigest(),
        "scale": 1.0,
        "layers": [15],
    }
    # A log records each server its calls use: the starts back at 1.0 made no call, and the
    # last is /set's start at 0.5, which the replay ran on.
    starts = [r for r in rows if r["type"] == "server_start"]
    assert [s["steering"] and s["steering"]["scale"] for s in starts] == [
        1.0, None, 0.5, 1.5, 2.0, 0.5,
    ]  # fmt: skip
    steered = [s["steering"] for s in starts if s["steering"]]
    assert steered == [{**steering, "scale": s["scale"]} for s in steered]
    calls = [r for r in rows if r["type"] == "call"]
    assert [c["settings"]["steering_scale"] for c in calls] == [
        {"value": 1.0, "origin": "profile"},
        {"value": 0.0, "origin": "chat"},
        {"value": 0.5, "origin": "chat"},
        {"value": 1.5, "origin": "chat"},
        {"value": 2.0, "origin": "chat"},
    ]
    assert [(c["request"].get("steering") or {}).get("scale") for c in calls] == [
        1.0, None, 0.5, 1.5, 2.0,
    ]  # fmt: skip
    assert all(c["stop_type"] == "eos" for c in calls)  # under max_tokens, so replay is exact
    assert len({c["prompt_text"] for c in calls}) == 1  # each answers the same message
    first = next(r for r in rows if r["type"] == "turn" and r["turn_id"] == calls[0]["turn_id"])
    # Each sweep ends with the head back on the first reply and the setting back.
    heads = [r["turn_id"] for r in rows if r["type"] == "head"]
    assert heads == [first["turn_id"]] * 2
    settings = [r["value"] for r in rows if r["type"] == "settings"]
    assert settings == [0.0, 0.5, 1.5, None, 2.0, None, 0.5]
    used = calls[2]
    assert [(r["type"], r["call_id"]) for r in rows if r["type"] in ("mark", "note")] == [
        ("mark", used["call_id"]),
        ("note", used["call_id"]),
    ]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["identical"] and replay["call_id"] == used["call_id"]
    assert replay["server_id"] == starts[-1]["server_id"]


TRACKED = [
    ("local/vectors/brief-hf-chat.gguf", [15]),
    ("local/vectors/smollm2-repeng.gguf", [10, 20]),
]


def test_the_v0_5_3_golden_log_holds_tracked_calls_and_a_replay_that_read_again():
    """On the fake Transformers backend, a chat tracks brief-hf-chat at block 15, whose try
    passed there, and smollm2-repeng at blocks 10 and 20, whose try didn't pass. Its first
    reply has a mark, a note and an identical replay whose readings are the same. Its second
    reply has a reading that isn't a number, "NaN"; its third is stopped and its fourth
    fails, so neither has readings. Tracking adds no record kind."""
    path = GOLDEN / "v0.5.3.jsonl"
    assert path.is_file(), f"no {path.name}"
    rows = list(read_records(path))
    assert {r["type"] for r in rows} == {
        "conversation", "server_start", "turn", "call", "mark", "note", "replay", "head",
    }  # fmt: skip
    # "head": the failed call moves the chat back, as an untracked one does
    digests = {
        name: hashlib.sha256(vector.read_bytes()).hexdigest()
        for name, vector in (("brief-hf-chat.gguf", MADE), ("smollm2-repeng.gguf", VECTOR))
    }
    calls = [r for r in rows if r["type"] == "call"]
    assert [c["stop_type"] for c in calls[:3]] == ["eos", "eos", "cancelled"]
    assert calls[3]["error"] and "track" not in calls[3]
    assert len(calls) == 4
    for call in calls:
        assert call["backend"]["backend"] == "transformers"
        tables = call["request"]["track"]
        assert [(t["file"], t["layers"]) for t in tables] == [tuple(t) for t in TRACKED]
        assert [t["sha256"] for t in tables] == [digests[Path(f).name] for f, _ in TRACKED]
        assert call["request"].get("steering") is None  # tracking doesn't steer
        passed, didnt = (t["held_out"] for t in tables)
        assert (passed["passed"], passed["block"], sorted(passed["blocks"])) == (True, 15, ["15"])
        assert passed["record"] == "local/vectors/brief-hf-chat.held-out.json"
        assert (didnt["passed"], sorted(didnt["blocks"])) == (False, ["10", "20"])
    for call in calls[:2]:  # under max_tokens, so replay is exact
        assert call["checks"]["track"]["ok"] and call["flags"] == []
        n = len(call["output_ids"])
        blocks = [sorted(t["values"], key=int) for t in call["track"]]
        assert blocks == [["15"], ["10", "20"]]
        assert all(len(v) == n for t in call["track"] for v in t["values"].values())
    assert calls[1]["track"][0]["values"]["15"][0] == "NaN"
    assert calls[2]["output_ids"] and calls[2]["track"] == {"unavailable": "cancelled"}
    first = calls[0]
    assert [(r["type"], r["call_id"]) for r in rows if r["type"] in ("mark", "note")] == [
        ("mark", first["call_id"]),
        ("note", first["call_id"]),
    ]
    replay = next(r for r in rows if r["type"] == "replay")
    assert replay["call_id"] == first["call_id"]
    assert replay["identical"] and replay["track_identical"] is True
    assert replay["track"] == first["track"]
    assert replay["request"]["track"] == [
        {k: t[k] for k in ("file", "sha256", "layers")} for t in first["request"]["track"]
    ]
    assert "track_largest_difference" not in replay and "track_missing" not in replay
