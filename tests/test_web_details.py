"""The Details panel, offline: one call's record, top to bottom, and Replay.

Values on screen are checked against /prompt CALL_ID's record and its replays.
"""

from __future__ import annotations

import html
import json
import re

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET, command, wait_until, writing


@pytest.fixture
def chat(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "text")
        yield client, session


def result(client, name, args=""):
    answer = command(client, name, args).json()
    assert "result" in answer, answer
    return answer["result"]


def details(client, call_id: str) -> str:
    response = client.get(f"/view/details?call={call_id}", headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    return html.unescape(response.text)


def test_what_the_model_got_comes_first_with_the_prompt_three_ways(chat):
    client, _ = chat
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    assert "Details · this reply" in fragment
    n = call["n_prompt_client"]
    assert call["prompt_ids"][0] != call["bos"]["bos_token_id"]
    assert f"{n} tokens · no start token (BOS)" in fragment
    assert fragment.index("What the model got") < fragment.index("Summary")
    assert " ".join(str(i) for i in call["prompt_ids"]) in fragment
    # Text mode: the profile's header, names and line ends are highlighted, by their spans.
    assert "Highlighted: the profile’s header, names and line ends." in fragment
    for span in call["message_spans"]:
        start, end = span["chars"]
        piece = call["prompt_text"][start:end]
        if span["kind"] == "profile":
            assert f"<mark>{piece}</mark>" in fragment
    text = fragment.split('<pre class="pre" data-pane="text">')[1].split("</pre>")[0]
    shown = fragment.split('<pre class="pre" data-pane="whitespace" hidden>')[1].split("</pre>")[0]
    assert "↵" not in text and "Assistant:" in text  # Text: as it is
    assert "↵\nAssistant:" in shown  # Whitespace: each line end shown


def test_the_summary_says_how_it_stopped_how_long_and_what_ran(chat):
    client, session = chat
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    assert "end of text · all checks passed" in fragment
    end = call["output_ids"][-1]
    assert f"end of text · eos · {end}" in fragment  # no eog_tokens from the fake: the ID
    assert "The model wrote a token that ends a reply." in fragment
    timings = call["timings"]
    seconds = (timings["prompt_ms"] + timings["predicted_ms"]) / 1000
    assert f"{call['tokens_predicted']} tokens · {seconds:.1f} s" in fragment
    assert "tiny · runs on fake" in fragment and f">{call['call_id']}<" in fragment
    assert "all checks passed" in fragment.split("</summary>")[1]  # the heading says it
    assert "All checks passed." not in fragment  # once
    # The end token's text, when llama-server's startup named it (/settings' eog_tokens).
    session.backend.record["model_file"] = {"eog_tokens": [{"id": end, "text": "</s>"}]}
    assert "end of text · eos · </s>" in details(client, call["call_id"])


def test_a_reply_stopped_by_you_has_no_time(chat):
    client, session = chat
    session.backend.replies, session.backend.cancel_after = [" Hello there"], 4
    call = result(client, "say", "Hi")["call"]
    assert call["stop_type"] == "cancelled" and not call.get("timings")
    fragment = details(client, call["call_id"])
    assert "stopped by you · cancelled" in fragment and "· time unknown" in fragment


def test_a_failed_check_comes_first(chat):
    client, session = chat
    session.backend.result_flags = ["check_failed:settings_echo"]
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    line = (
        "! 1 check failed: settings_echo. "
        "A value Clarity sent came back changed from the server, or didn’t come back."
    )
    assert line in fragment and fragment.index(line) < fragment.index("Stopped")
    assert "1 check failed" in fragment.split("</summary>")[1]


def test_settings_as_logged_with_origins(chat):
    client, _ = chat
    result(client, "set", "seed random")
    call = result(client, "say", "Hi")["call"]
    assert call["seed_drawn"]
    fragment = details(client, call["call_id"])
    seed = call["settings"]["seed"]["value"]
    assert f"{seed} (random)" in fragment  # an ID, copied into /set seed: no separators
    # A sampler's neutral value is "neutral" (temperature 1 isn't
    # off); logprobs and steering_scale at 0 are off.
    assert "0.6</dd>" in fragment and "0 (neutral)" in fragment and "0 (off)" in fragment
    assert "<dt>context</dt><dd>8,192</dd>" in fragment  # its own size, no origin (v0.4.4)
    # Closed at first, so Probabilities is near the top.
    assert '<details class="sec" data-key="settings">' in fragment


def test_replay_and_what_it_found(chat):
    client, _ = chat
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    assert "not replayed yet" in fragment
    # What Replay does, under its button.
    assert (
        "Sends the same prompt and settings again and compares the result with this reply."
        in fragment.split('data-key="replay"')[1]
    )
    replay = result(client, "replay", call["call_id"])["replay"]
    assert replay["unexplained_difference"] is True
    fragment = details(client, call["call_id"])
    assert "replayed 1×, different" in fragment
    assert "The replay differs, and nothing that could explain it changed" in fragment
    assert f"From output token {replay['first_different_token']}." in fragment
    assert f"Compared: {replay['compared']}." in fragment
    assert replay["logged_output_text"] in fragment and replay["output_text"] in fragment


def test_a_failed_call_shows_its_error_and_no_replay(chat):
    client, session = chat
    session.backend.fail_with = "A made-up failure."
    command(client, "say", "Hi")
    call = result(client, "prompt")["call"]
    fragment = details(client, call["call_id"])
    assert "Details · failed call" in fragment
    assert "! Failed: A made-up failure." in fragment and "none" in fragment
    assert 'data-action="replay"' not in fragment


def test_an_earlier_reply_says_so(chat):
    client, _ = chat
    first = result(client, "say", "Hi")["call"]
    result(client, "say", "Again")
    assert "An earlier reply" in details(client, first["call_id"])


# --- Probabilities, a section of Details


def fake_logprobs(tokenizer, ids, chosen=-0.5):
    (z,) = tokenizer.encode("z")
    return {
        "view": "raw logits, before any sampler",
        "n": 2,
        "tokens": [{"id": t, "logprob": chosen, "top": [[t, chosen], [z, -3.0]]} for t in ids],
    }


def test_recorded_probabilities_shade_the_reply_token_by_token(chat):
    import math

    client, session = chat
    tokenizer = session.tokenizer
    session.backend.replies = [" Café, olé!"]
    ids = tokenizer.encode(" Café, olé!") + [tokenizer.tok.eos_token_id]
    session.backend.logprobs = fake_logprobs(tokenizer, ids, chosen=-2.0)  # about 14%
    call = result(client, "say", "Hi")["call"]
    probs = result(client, "probs", call["call_id"])
    fragment = details(client, call["call_id"])
    assert "2 likeliest per token" in fragment
    assert "Shading is per token: a short piece of text, often a word or part of one." in fragment
    # The shaded reply: its tokens' pieces, in order, make the reply (the end token aside).
    shaded = fragment.split('<div class="msg shaded"')[1].split("</div>")[0]
    pieces = re.findall(
        r'<button type="button" class="tok[^"]*" data-i="(\d+)"[^>]*>(.*?)</button>', shaded
    )
    reply = call["output_text"]
    tokens = probs["tokens"]
    assert (
        "".join(text for i, text in pieces if tokens[int(i)]["end"] > tokens[int(i)]["start"])
        == reply
    )
    assert 'class="tok p1"' in shaded  # 14%: the 10–30% band
    first = tokens[0]
    chance = math.exp(first["logprob"])
    assert f"The model gave “{first['text']}” a {chance:.0%} chance" in fragment
    assert f"Log-probability {first['logprob']:.2f}: the natural log of that chance." in fragment
    assert "The likeliest tokens here" in fragment and "z</span>" in fragment


def test_each_band_of_shading_and_the_chosen_alternative(chat):
    """Tokens at about 0.5%, 5%, 14%, 45% and 80% land in
    the bands under 10% (p0), 10–30% (p1), 30–60% (p2) and unshaded; under 1% is said so;
    the chosen token is marked among the alternatives."""
    import math

    client, session = chat
    tokenizer = session.tokenizer
    session.backend.replies = [" Hello"]
    ids = tokenizer.encode(" Hello")
    chances = [0.005, 0.05, 0.14, 0.45, 0.8, 0.8]
    (z,) = tokenizer.encode("z")
    session.backend.logprobs = {
        "view": "raw logits, before any sampler",
        "n": 2,
        "tokens": [
            {"id": t, "logprob": math.log(c), "top": [[t, math.log(c)], [z, math.log(0.05)]]}
            for t, c in zip(ids, chances, strict=True)
        ],
    }
    call = result(client, "say", "Hi")["call"]
    tokens = result(client, "probs", call["call_id"])["tokens"]
    fragment = details(client, call["call_id"])
    shaded = fragment.split('<div class="msg shaded"')[1].split("</div>")[0]
    by_index = {int(i): c for c, i in re.findall(r'class="([^"]*)" data-i="(\d+)"', shaded)}
    assert [by_index[i] for i in range(5)] == ["tok p0", "tok p0", "tok p1", "tok p2", "tok"]

    def info(i: int) -> str:
        return fragment.split(f'<div class="tokinfo" data-i="{i}" hidden>')[1].split("</div>")[0]

    assert f"The model gave “{tokens[0]['text']}” a chance under 1%" in info(0)
    assert f"The model gave “{tokens[3]['text']}” a 45% chance" in info(3)
    chosen = (
        f'<li class="chosen"><span class="w">{tokens[3]["text"]}</span><span>45%</span>'
        '<span class="d2">chosen</span></li><li><span class="w">z</span><span>5%</span></li>'
    )
    assert chosen in info(3)


@pytest.mark.parametrize(
    ("backend_name", "logprobs", "heading", "sentence"),
    [
        (
            "llama.cpp",
            None,
            "not on llama.cpp, for now",
            "Probabilities need a profile that runs on Transformers, such as qwen3-8b or "
            "gemma-4-e4b-official.",
        ),
        (
            "transformers",
            None,
            "not recorded",
            "No probabilities for this reply. They weren’t switched on when it was written, "
            "and replaying it won’t add them. Turn them on for the next reply.",
        ),
        (
            "transformers",
            {"unavailable": "cancelled"},
            "none recorded",
            "None recorded: the reply was stopped, and Clarity can’t get the scores from a reply "
            "it stops part way.",
        ),
    ],
)
def test_without_probabilities_the_section_says_why(
    chat, backend_name, logprobs, heading, sentence
):
    client, session = chat
    session.backend.name, session.backend.logprobs = backend_name, logprobs
    call = result(client, "say", "Hi")["call"]
    assert result(client, "probs", call["call_id"])["reason"] in ("llama_cpp", "off", "cancelled")
    fragment = details(client, call["call_id"])
    assert f'Probabilities <span class="n">{heading}</span>' in fragment and sentence in fragment
    if heading == "not recorded":
        assert 'data-set="logprobs 5">Record them from the next reply<' in fragment
    if backend_name == "llama.cpp":
        assert ">The guide</a> shows how to use one.</p>" in fragment
        assert "None ships" not in fragment


@pytest.mark.parametrize("name", ["qwen3-8b", "gemma-4-e4b-official"])
def test_the_profiles_details_names_for_probabilities_run_on_transformers(name):
    """Details names these shipped profiles as ones that give probabilities."""
    import tomllib
    from pathlib import Path

    shipped = Path(__file__).resolve().parents[1] / "profiles" / f"{name}.toml"
    assert tomllib.loads(shipped.read_text("utf-8"))["backend"] == "transformers"


# --- Details: spans, replays, what changed since the call, probabilities, escaping


HOSTILE = '<script>alert(1)</script>"><img src=x onerror=alert(2)>{{ 7*7 }}'


def raw_details(client, call_id: str):
    return client.get(f"/view/details?call={call_id}", headers={**AUTH, **SAME})


def test_spans_marked_unavailable_draw_the_prompt_unmarked_and_say_why(chat):
    """`message_spans` can be {"unavailable": reason}; Details must draw, not answer 500."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]
    session.conversation.calls[call["call_id"]]["message_spans"] = {"unavailable": "a reason"}
    lenient = TestClient(client.app, base_url=ORIGIN, raise_server_exceptions=False)
    response = raw_details(lenient, call["call_id"])
    assert response.status_code == 200, response.text
    fragment = html.unescape(response.text)
    assert "Not highlighted: a reason" in fragment and "<mark>" not in fragment
    assert "Highlighted:" not in fragment.replace("Not highlighted:", "")


def test_a_call_from_the_v0_1_0_golden_log_says_its_spans_werent_recorded(chat):
    import shutil
    from pathlib import Path

    from clarity_chat.logs import read_records

    client, session = chat
    golden = Path(__file__).parent / "fixtures" / "golden" / "v0.1.0.jsonl"
    log = Path(shutil.copy(golden, session.logs_dir / "old-v010.jsonl"))
    result(client, "resume", log.stem)
    call = next(r for r in read_records(log) if r["type"] == "call" and r.get("turn_id"))
    assert "message_spans" not in call
    response = raw_details(client, call["call_id"])
    assert response.status_code == 200, response.text
    assert "Not highlighted: this call was logged before Clarity recorded" in html.unescape(
        response.text
    )


def test_replay_waits_while_another_command_changes_the_chat(chat):
    """Details drawn during a reply mustn't offer Replay (its Stop would cut the
    reply)."""
    import threading

    client, session = chat
    call = result(client, "say", "Hi")["call"]
    session.backend.replies, session.backend.piece_delay = [" A slow reply"], 1.0
    worker = threading.Thread(target=lambda: command(client, "say", "Again"))
    worker.start()
    wait_until(lambda: writing(client))  # the reply is being written
    try:
        fragment = details(client, call["call_id"])
        during = worker.is_alive()
    finally:
        worker.join(10)
    assert during
    assert re.search(r'<button[^>]*data-action="replay"[^>]*aria-disabled="true"', fragment)
    assert "Waits until the reply is done." in fragment.split('data-key="replay"')[1]


def test_replay_and_probabilities_say_what_they_wait_for_during_a_model_start(chat):
    """A model start isn't a reply: the sentence names what Replay and Probabilities wait
    for, as the other views' sentences do."""
    from tests.test_web_shell import start_held

    client, session = chat
    call = result(client, "say", "Hi")["call"]
    chat_id = result(client, "state")["conversation_id"]
    gate, worker = start_held(client, session, chat_id, how="resume")  # the same chat
    try:
        fragment = details(client, call["call_id"])
    finally:
        gate.set()
        worker.join(10)
    replay = fragment.split('data-key="replay"')[1].split("</details>")[0]
    probs = fragment.split('data-key="probs"')[1].split("</details>")[0]
    assert [("Waits until the model has started." in part) for part in (replay, probs)] == [
        True,
        True,
    ]
    assert "Waits until the reply is done." not in fragment


def test_a_replay_s_own_flags_show_under_its_result(chat):
    """A failed check in the replay mustn't read as a plain result."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]
    session.backend.result_flags = ["check_failed:settings_echo"]
    replay = result(client, "replay", call["call_id"])["replay"]
    assert "check_failed:settings_echo" in replay["flags"]
    assert "! 1 check failed: settings_echo" in details(client, call["call_id"])  # T: in words


LONG = " one two three four five six seven eight nine ten eleven twelve thirteen fourteen" * 2


def test_a_replay_stopped_at_the_limit_says_so_in_the_facts_line_s_words(chat):
    """The replay's flag in words, not "! length"."""
    client, session = chat
    session.backend.replies = [LONG, LONG]
    call = result(client, "say", "Hi")["call"]
    assert call["settings"]["max_tokens"]["value"] == 16
    replay = result(client, "replay", call["call_id"])["replay"]
    assert replay["flags"] == ["length"]
    section = details(client, call["call_id"]).split('data-key="replay"')[1]
    assert "stopped at the token limit (max_tokens 16)" in section
    assert "! length" not in section


def test_a_replay_stopped_by_a_full_context_says_so_in_words(chat):
    """The replay's context_full flag, in the words the call's facts line uses for it."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]
    session.backend.result_flags = ["context_full"]
    replay = result(client, "replay", call["call_id"])["replay"]
    assert "context_full" in replay["flags"]
    section = details(client, call["call_id"]).split('data-key="replay"')[1]
    assert "stopped: the context is full" in section, "the replay's full context isn't said"


REPLAY = {
    "identical": True,
    "unexplained_difference": False,
    "compared": "output token IDs and stop type",
    "first_different_token": None,
    "differences": {},
    "flags": [],
    "logged_server_found": False,
    "not_recorded": ["machine", "env"],
}


def test_a_replay_s_notes_are_the_terminal_s_sentences():
    """The same sentences as cli.format_replay, from one source."""
    from clarity_chat.cli import format_replay

    notes = web.replay_result(REPLAY).get("notes")
    assert notes == [
        "The log has no record of the server that made this call.",
        "Not compared, because the log doesn't record them: machine, env.",
    ]
    printed = format_replay({**REPLAY, "replay_id": "replay-0123456789ab"}, {})
    assert all(note in printed for note in notes or [])


def test_a_replay_s_flags_print_in_the_page_s_words():
    """The terminal and Details both give a replay's flags in words, as a reply's flags are
    said, not by name ("! flags: incomplete_output_ids")."""
    from clarity_chat.cli import format_replay

    record = {
        **REPLAY,
        "replay_id": "replay-0123456789ab",
        "flags": ["incomplete_output_ids", "unplaced_output"],
        "output_spans": [{"kind": "other", "text": "Made-up stray text"}],
    }
    printed = format_replay(record, {}).splitlines()
    assert "! some output token IDs are missing, so replay compares text" in printed
    assert "! part of this reply is neither reasoning nor answer: 'Made-up stray text'" in printed
    assert not [line for line in printed if line.startswith("! flags:")]


def test_what_changed_since_the_call_shows_old_and_new_values():
    """As the page draws it, "machine · macos.version 26.0.1 → 26.1"."""
    replay = {
        "identical": False,
        "unexplained_difference": False,
        "compared": "output token IDs and stop type",
        "first_different_token": 2,
        "differences": {"machine": [{"path": "macos.version", "logged": "26.0.1", "now": "26.1"}]},
        "logged_output_text": "a",
        "output_text": "b",
        "flags": [],
        "logged_server_found": True,
    }
    assert web.replay_result(replay)["changed"] == ["machine · macos.version 26.0.1 → 26.1"]


def test_a_try_record_changed_since_the_call_is_shown_but_not_counted():
    """A try record can't change the reply, so it isn't one of the things that changed
    since, but Details lists it as the terminal does."""
    held = {
        "path": "local/vectors/calm.gguf",
        "logged": "passed on new messages",
        "now": "not tried on new messages: its record doesn't add up",
    }
    replay = {
        **REPLAY,
        "identical": False,
        "unexplained_difference": True,
        "first_different_token": 2,
        "differences": {"held_out": [held]},
        "logged_output_text": "a",
        "output_text": "b",
        "logged_server_found": True,  # every fact compared, so the label says "nothing"
        "not_recorded": [],
    }
    result = web.replay_result(replay)
    assert result["label"] == "The replay differs, and nothing that could explain it changed"
    assert result["changed"] == [
        "held_out · local/vectors/calm.gguf passed on new messages → not tried on new "
        "messages: its record doesn't add up"
    ]


def test_a_change_s_ids_stay_plain_and_its_amounts_have_separators():
    """A seed, a token ID or any *_id/*_ids value stays as the log
    has it, so it can be copied; an amount of 1,000 or more has separators."""
    differences = {
        "server": [
            {"path": "model.tokenizer.ggml.bos_token_id", "logged": 128000, "now": 1},
            {"path": "settings.seed", "logged": 931002756, "now": 1234},
            {"path": "n_ctx", "logged": 8192, "now": 4096},
        ]
    }
    assert web.changed_lines(differences, "the log") == [
        "server · model.tokenizer.ggml.bos_token_id 128000 → 1",
        "server · settings.seed 931002756 → 1234",
        "server · n_ctx 8,192 → 4,096",
    ]
    assert web.changed_words({"seed": 1234, "max_tokens": 2048}) == "seed 1234 and max_tokens 2,048"
    assert web.changed_words({"temperature": 0.9, "top_k": 20, "steering_scale": 0.5}) == (
        "temperature 0.9, top_k 20 and strength 0.5"
    )
    assert web.setting_words("seed", 931002756) == "seed 931002756"


def test_tokens_without_places_are_listed_unshaded_with_a_reason(chat):
    """/probs gives no start when the tokens don't rebuild the reply."""
    client, session = chat
    tokenizer = session.tokenizer
    session.backend.replies = [" Hello"]
    session.backend.logprobs = fake_logprobs(tokenizer, tokenizer.encode("zzz"))
    call = result(client, "say", "Hi")["call"]
    assert result(client, "probs", call["call_id"])["tokens"][0]["start"] is None
    fragment = details(client, call["call_id"])
    assert "The tokens can’t be placed in the reply’s text, so it isn’t shaded." in fragment
    buttons = re.findall(r'<button type="button" class="tok[^"]*"[^>]*>(.*?)</button>', fragment)
    assert buttons == ["z", "z", "z"] and 'class="msg shaded"' not in fragment


@pytest.mark.parametrize("scored", [" Made-up\u202e answer\x1b.", "z\u202e\x1bz"])
def test_probabilities_show_a_reply_s_control_characters_as_the_thread_does(chat, scored):
    """The shaded copy takes the reply's place in the thread, so it, the token list and each
    token's details show U+202E and an escape as the thread does: drawn raw, U+202E reorders
    the line. The escape is one byte, so one alternative holds it whole. The second reply's
    tokens can't be placed, so they're listed unshaded."""
    client, session = chat
    tokenizer = session.tokenizer
    session.backend.replies = [" Made-up\u202e answer\x1b."]
    session.backend.logprobs = fake_logprobs(tokenizer, tokenizer.encode(scored))
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    probabilities = fragment.split('data-key="probs"')[1].split('data-key="record"')[0]
    assert "⟨U+202E⟩" in probabilities and "⟨U+001B⟩" in probabilities
    assert "\u202e" not in probabilities and "\x1b" not in probabilities


def test_probabilities_are_read_once_per_call_and_the_record_keeps_ids_on_one_line(chat):
    """/probs isn't recomputed on every redraw; the record dump is compact."""
    import dataclasses

    from clarity_chat import commands

    client, session = chat
    tokenizer = session.tokenizer
    session.backend.logprobs = fake_logprobs(tokenizer, tokenizer.encode(" Hello!"))
    call = result(client, "say", "Hi")["call"]
    runs: list[str] = []
    real = commands.COMMANDS["probs"]
    counted = dataclasses.replace(real, run=lambda c, a, e: (runs.append(a), real.run(c, a, e))[1])
    commands.COMMANDS["probs"] = counted
    try:
        details(client, call["call_id"])
        fragment = details(client, call["call_id"])
    finally:
        commands.COMMANDS["probs"] = real
    assert len(runs) == 1
    ids = ", ".join(str(i) for i in call["prompt_ids"])
    assert f'"prompt_ids": [{ids}]' in fragment


def test_untrusted_text_in_details_is_escaped(chat):
    """A reply, a failed call's error."""
    client, session = chat
    session.backend.replies = [HOSTILE]
    call = result(client, "say", "Hi")["call"]
    raw = raw_details(client, call["call_id"]).text
    assert "<script>" not in raw and "<img" not in raw
    session.backend.fail_with = HOSTILE
    command(client, "say", "Again")
    failed = result(client, "prompt")["call"]
    raw = raw_details(client, failed["call_id"]).text
    assert "<script>" not in raw and "<img" not in raw and HOSTILE in html.unescape(raw)


# --- replaying, template spans, bos, ignored settings


def test_details_drawn_during_its_own_replay_offers_stop(chat):
    """`replaying`: while /replay of this call runs, Replaying… and Stop, not a wait."""
    import threading

    client, session = chat
    call = result(client, "say", "Hi")["call"]
    session.backend.replies, session.backend.piece_delay = [" A slow reply"], 1.0
    worker = threading.Thread(target=lambda: command(client, "replay", call["call_id"]))
    worker.start()
    wait_until(lambda: (result(client, "state")["running"] or {}).get("command") == "replay")
    try:
        fragment = details(client, call["call_id"])
        during = worker.is_alive()
    finally:
        worker.join(10)
    assert during
    section = fragment.split('data-key="replay"')[1].split("</details>")[0]
    assert "Replaying…" in section and 'data-action="replay-stop"' in section
    assert "Waits until the reply is done." not in section


@pytest.fixture
def chat_mode(fetched_root, chat_tokenizer):
    """The chat profile, on a tokenizer whose template writes role tags and end tokens."""
    backend = FakeBackend([" Hello!"], tokenizer=chat_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "chat")
        yield client, session


def test_in_chat_mode_the_template_s_text_is_highlighted(chat_mode):
    """prompt_pieces marks `template` spans, not only `profile` ones."""
    client, _ = chat_mode
    call = result(client, "say", "Hi")["call"]
    fragment = details(client, call["call_id"])
    assert "Highlighted: text the chat template wrote." in fragment
    text = fragment.split('<pre class="pre" data-pane="text">')[1].split("</pre>")[0]
    template = [s for s in call["message_spans"] if s["kind"] == "template"]
    assert template
    for span in template:
        start, end = span["chars"]
        if end > start:
            assert f"<mark>{call['prompt_text'][start:end]}</mark>" in text
    assert "<mark>Hi</mark>" not in text and "<mark>Be brief.</mark>" not in text


def test_a_prompt_that_starts_with_the_bos_says_so(fetched_root, bos_tokenizer):
    """`bos` reads the first prompt ID: text mode on a tokenizer that adds a BOS. Without
    one, test_what_the_model_got_comes_first… asserts "no start token (BOS)"."""
    backend = FakeBackend([" Hello!"], tokenizer=bos_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: bos_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "text")
        call = result(client, "say", "Hi")["call"]
        fragment = details(client, call["call_id"])
    assert call["prompt_ids"][0] == call["bos"]["bos_token_id"]
    assert f"{call['n_prompt_client']} tokens · starts with a start token (BOS)" in fragment
    assert "no start token" not in fragment


def test_a_setting_the_backend_couldn_t_apply_is_listed_if_it_could_change_the_reply(chat):
    """`ignored`: not_applied entries with affects_output, and only those."""
    client, session = chat
    session.backend.name = "transformers"
    session.backend.not_applied = [
        {
            "name": "presence_penalty",
            "value": 0.5,
            "reason": "no equivalent",
            "affects_output": True,
        },
        {"name": "repeat_last_n", "value": 64, "reason": "whole sequence", "affects_output": False},
    ]
    call = result(client, "say", "Hi")["call"]
    assert [e["name"] for e in call["not_applied"]] == ["presence_penalty", "repeat_last_n"]
    fragment = details(client, call["call_id"])
    assert "! 1 setting not applied: presence_penalty. Reason: no equivalent." in fragment
    assert "not applied: repeat_last_n" not in fragment


# --- a missing bos record, near-certain percentages


def test_a_call_without_a_bos_record_says_nothing_about_the_start_token(chat):
    """A call with no `bos` record (a log another program wrote), with or
    without prompt IDs: Clarity can't say whether the prompt starts with one, so it says
    neither (`None == None` read as "starts with a start token")."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]
    logged = session.conversation.calls[call["call_id"]]
    logged.pop("bos")
    heading = details(client, call["call_id"]).split("</summary>")[0]
    assert "start token" not in heading, heading
    # No prompt IDs either: a failed call's record (a reply's is read by /probs too).
    session.backend.fail_with = "A made-up failure."
    command(client, "say", "Again")
    failed = result(client, "prompt")["call"]
    logged = session.conversation.calls[failed["call_id"]]
    logged.pop("bos", None)
    logged.pop("prompt_ids", None)
    heading = details(client, failed["call_id"]).split("</summary>")[0]
    assert "start token" not in heading, heading


def test_a_chance_near_certain_reads_over_99_percent():
    """Rounded to whole percents, 0.996 would read "100%", which says certain."""
    assert web.percent(0.996) == "over 99%" and web.percent(0.995) == "over 99%"
    assert web.percent(0.994) == "99%" and web.percent(0.005) == "under 1%"


# --- A record missing a field never stops the session

READS_OF_A_CALL = [
    ("probs", True),
    ("history", False),
    ("branches", False),
    ("compare", True),
    ("prompt", True),
    ("settings", False),
    ("export", False),
]


def reopened_without(client, session, field):
    """Two replies with the same seed and other settings (so Compare pairs them), then the
    log with `field` taken out of its call records, as another program might write it,
    reopened. The first reply's call ID, or None if the log was refused with a sentence."""
    import json

    tokenizer = session.tokenizer
    session.backend.replies = [" Hello!", " Hello!"]
    session.backend.logprobs = fake_logprobs(
        tokenizer, [*tokenizer.encode(" Hello!"), tokenizer.tok.eos_token_id]
    )
    result(client, "set", "seed 7")
    call = result(client, "say", "Hi")["call"]["call_id"]
    result(client, "set", "temperature 0.3")
    result(client, "regen", "same")
    assert session.conversation is not None
    log = session.conversation.log.path
    lines = []
    for line in log.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("type") == "call":
            record.pop(field, None)
        lines.append(json.dumps(record))
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reopened = command(client, "resume", log.stem).json()
    assert not reopened.get("stopped"), reopened
    if "result" not in reopened:
        assert reopened["type"] == "ConfigError", reopened
        return None
    return call


@pytest.mark.parametrize("field", ["prompt_ids", "output_ids", "settings"])
@pytest.mark.parametrize(("name", "takes_call"), READS_OF_A_CALL)
def test_a_call_record_missing_a_field_gets_an_answer_not_a_stopped_session(
    chat, field, name, takes_call
):
    """A log another program wrote can leave out any field. Its calls here lack `field`
    (two replies with the same seed and other settings, so Compare pairs them); each read
    answers with a result or a refusal; none ends the session with an unexpected error.
    Taken out of the records in memory, as a resumed log's would read: /resume refuses a log
    without prompt_ids or settings, so through the file 14 of the 21 cases stopped there.
    Export reads the file; test_export covers that."""
    client, session = chat
    session.backend.replies = [" Hello!", " Hello!"]
    result(client, "set", "seed 7")
    call = result(client, "say", "Hi")["call"]["call_id"]
    result(client, "set", "temperature 0.3")
    result(client, "regen", "same")
    assert session.conversation is not None
    for record in session.conversation.calls.values():
        record.pop(field)
    answer = command(client, name, call if takes_call else "").json()
    assert not answer.get("stopped"), answer
    assert "result" in answer or answer["type"] == "ConfigError", answer


@pytest.mark.parametrize("field", ["name", "sha256", "tokens", "how", "range"])
@pytest.mark.parametrize(("name", "takes_call"), READS_OF_A_CALL)
def test_a_turn_missing_an_attachment_field_gets_an_answer_not_a_stopped_session(
    chat_mode, field, name, takes_call
):
    """The sweep above, for a turn record: /history reads a message's attachments. Taken out in
    memory, as /resume refuses such a log. No path makes such a turn (resume checks the whole
    shape), so no read fails on it; the test guards reads added later."""
    from tests.test_session_attach import doc

    client, session = chat_mode
    session.attach(doc())
    call = result(client, "say", "What's in it?")["call"]
    assert session.conversation is not None
    session.conversation.turns[call["parent_id"]].attachments[0].pop(field)
    answer = command(client, name, call["call_id"] if takes_call else "").json()
    assert not answer.get("stopped"), answer
    assert "result" in answer or answer["type"] == "ConfigError", answer


@pytest.mark.parametrize("field", ["output_ids", "output_text", "stop_type", "request"])
def test_a_replay_of_a_call_missing_a_field_says_which_and_the_session_goes_on(chat, field):
    """A replay must check the call's request, text and stop type before it reads them: a log
    without one would stop the session (KeyError). It's refused before anything starts, naming
    the field."""
    client, session = chat
    call = reopened_without(client, session, field)
    assert call is not None  # the log reopens: the reads it needs are all there
    answer = command(client, "replay", call).json()
    assert not answer.get("stopped"), answer
    assert answer == {
        "id": 1,
        "error": f"Call {call} can't be replayed: its record has no {field}.",
        "type": "ConfigError",
    }


def test_the_title_of_a_chat_s_third_reply_doesn_t_read_as_reply_1(chat):
    """ "reply k of n" counts the replies to one message, so a reply with no others says
    "this reply": "reply 1 of 1" on a chat's third reply reads as its first."""
    client, session = chat
    session.backend.replies = [" One.", " Two.", " Three.", " Three again."]
    for message in ("Hi", "And?", "More?"):
        third = result(client, "say", message)["call"]["call_id"]
    fragment = details(client, third)
    assert "Details · this reply" in fragment
    assert "reply 1 of 1" not in fragment
    again = result(client, "regen", "")["replies"][0]["call"]["call_id"]
    assert "Details · reply 2 of 2" in details(client, again)


def test_details_draws_when_its_probabilities_or_compare_are_refused(chat):
    """A /probs refusal (mangled logprobs, from a log another program wrote) still draws
    Details: Probabilities says why and the rest draws. A /compare refusal (no output_ids)
    drops only "reply k of n"."""
    client, session = chat
    tokenizer = session.tokenizer
    session.backend.replies = [" Hello!", " Hello!"]
    session.backend.logprobs = fake_logprobs(
        tokenizer, [*tokenizer.encode(" Hello!"), tokenizer.tok.eos_token_id]
    )
    result(client, "set", "seed 7")
    first = result(client, "say", "Hi")["call"]["call_id"]
    result(client, "set", "temperature 0.3")
    second = result(client, "regen", "same")["replies"][0]["call"]["call_id"]
    assert session.conversation is not None
    calls = session.conversation.calls
    calls[second]["logprobs"]["tokens"][0].pop("top")
    fragment = details(client, second)
    assert 'Probabilities <span class="n">can’t be read</span>' in fragment
    # The page names no terminal command.
    assert (
        "Can't read this chat's records (KeyError: 'top'). A log another program wrote or "
        "edited can cause this; if not, it's a bug in Clarity."
    ) in fragment
    assert "/probs" not in fragment
    assert "Details · reply 2 of 2" in fragment and 'data-action="replay"' in fragment
    for call in (first, second):
        calls[call].pop("output_ids")
    fragment = details(client, first)
    assert "Details · this reply" in fragment and "reply 1 of" not in fragment
    compared = client.get(f"/view/compare?call={first}", headers={**AUTH, **SAME})
    assert (compared.status_code, compared.text) == (
        503,
        "Can't read this chat's records (KeyError: 'output_ids'). A log another program "
        "wrote or edited can cause this; if not, it's a bug in Clarity.",
    )
    assert 'data-action="replay"' in fragment and "Request and response" in fragment


def test_details_of_a_dated_call_whose_profile_won_t_parse_says_it_can_t_read_it(chat):
    """Details reads a dated call's own profile for where its date came from. Resume reads
    only the chat's profile, so an earlier call's edited profile reaches Details first: its
    parse error is a ValueError, said as for any record that can't be read, not a 500."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]["call_id"]
    assert session.conversation is not None
    record = session.conversation.calls[call]
    record["template"] = {**(record.get("template") or {}), "date": "2026-01-02"}
    record["profile"]["toml"] = "x = ["
    answer = TestClient(client.app, base_url=ORIGIN, raise_server_exceptions=False).get(
        f"/view/details?call={call}", headers={**AUTH, **SAME}
    )
    assert answer.status_code == 503
    assert answer.text.startswith("Can't read this chat's records (TOMLDecodeError: ")


def test_an_identical_replay_says_what_was_compared_and_no_first_difference(chat):
    """An Identical replay must not read "From output token . Compared: …": the record has
    no first_different_token, and the template's `is not none` holds for a missing key."""
    client, session = chat
    session.backend.replies = [" Hello!", " Hello!"]
    call = result(client, "say", "Hi")["call"]["call_id"]
    replay = result(client, "replay", call)["replay"]
    assert replay["identical"] and "first_different_token" not in replay
    fragment = details(client, call)
    assert "From output token" not in fragment
    assert "Identical" in fragment
    assert f"Compared: {replay['compared']}." in fragment


def test_a_cancelled_reply_s_details_says_why_it_cant_be_replayed(chat):
    """A cancelled reply's Details doesn't offer a Replay that would refuse.
    It says why up front, with the refusal's own sentence, and offers no Replay."""
    client, session = chat
    session.backend.replies, session.backend.cancel_after = [" Hello there"], 4
    call = result(client, "say", "Hi")["call"]["call_id"]
    refused = command(client, "replay", call).json()["error"]
    fragment = details(client, call)
    section = fragment.split('data-key="replay"')[1].split("</details>")[0]
    assert 'data-action="replay"' not in section
    assert refused == f"Call {call} was cancelled, so its reply is incomplete."
    assert refused in section and "can’t be replayed" in section


@pytest.mark.parametrize(("value", "kind"), [(None, "TypeError"), ("absent", "KeyError")])
def test_a_read_that_cant_use_a_record_says_so_honestly_and_the_session_goes_on(chat, value, kind):
    """The refusal is one sentence with the exception's type and message in it: "Can't read
    this chat's records (TypeError: …). A log another program wrote or edited can cause this;
    if not, it's a bug in Clarity." The terminal's starts with the command. "output_ids": null
    is the TypeError case, and a missing output_ids the KeyError case."""
    client, session = chat
    session.backend.replies = [" Hello!", " Hello!"]
    result(client, "set", "seed 7")
    first = result(client, "say", "Hi")["call"]["call_id"]
    result(client, "set", "temperature 0.3")
    result(client, "regen", "same")
    assert session.conversation is not None
    for call in session.conversation.calls.values():
        if value == "absent":
            call.pop("output_ids")
        else:
            call["output_ids"] = value
    answer = command(client, "compare", first).json()
    assert not answer.get("stopped") and answer["type"] == "ConfigError", answer
    lead = f"/compare: Can't read this chat's records ({kind}: "
    tail = "). A log another program wrote or edited can cause this; if not, it's a bug in Clarity."
    assert answer["error"].startswith(lead) and answer["error"].endswith(tail), answer["error"]
    assert command(client, "state").json()["result"]["turns"]  # the session goes on


def test_the_whole_record_shows_text_direction_controls(fetched_root, tiny_tokenizer):
    """A reply that holds U+202E can't reorder the record on screen."""
    backend = FakeBackend([" Hel‮lo!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        command(client, "profile", "text")
        call = result(client, "say", "Hi")["call"]
        assert "‮" in call["output_text"], call["output_text"]
        fragment = details(client, call["call_id"])
    record = fragment.split('data-key="record">')[1].split("</pre>")[0]
    assert "‮" not in record and "Hel⟨U+202E⟩lo!" in record


# Sentences a log records, as earlier versions worded them: names as Python lists and
# values as Python writes them. Made up, in the old forms.
OLDER_WORDINGS = [
    "llama-server inherits ['GGML_SCHED_MAX_COPIES'] from your environment.",
    "n-gpu-layers = 'all', but llama-server put the model on the CPU (devices [], buffers "
    "[{'buffer': 'CPU_Mapped', 'mib': 56.25}]). Is the GPU visible to this process (a sandbox "
    "can hide it)?",
    "/props n_ctx is None, expected 8192",
]
OLDER_ERROR = (
    "The logged request's steering None isn't the steering given ({'file': 'v.gguf', "
    "'sha256': 'ab', 'scale': 2.0, 'layers': [3]})."
)
OLDER_REASON = "Transformers applies samplers in a fixed order: ['top_k', 'temperature']"


def test_a_log_with_older_wordings_reads_as_logged(chat):
    """A call's error and warnings, a server start's and a chat's warnings and a not-applied
    reason are text the log keeps. Nothing parses them, so a log from before their wording
    changed resumes, and Details shows its words as logged."""
    client, session = chat
    session.backend.replies = [" Hello!"]
    first = result(client, "say", "Hi")["call"]["call_id"]
    session.backend.fail_with = OLDER_ERROR
    command(client, "say", "Again")
    failed = result(client, "prompt")["call"]["call_id"]
    assert session.conversation is not None
    log = session.conversation.log.path
    lines, doctored = [], set()
    for line in log.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("call_id") == first:
            record["warnings"] = OLDER_WORDINGS
            record["not_applied"] = [
                {
                    "name": "samplers",
                    "value": ["top_k", "temperature"],
                    "reason": OLDER_REASON,
                    "affects_output": True,
                }  # fmt: skip
            ]
        elif record.get("type") in ("conversation", "server_start"):
            record["warnings"] = OLDER_WORDINGS
            doctored.add(record["type"])
        lines.append(json.dumps(record))
    assert doctored == {"conversation", "server_start"}, doctored
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result(client, "resume", log.stem)
    shown = details(client, first)
    for words in [*OLDER_WORDINGS, OLDER_REASON]:
        assert words in shown, words
    assert OLDER_ERROR in details(client, failed)


def test_a_view_that_can_t_read_a_record_prints_its_traceback(chat, capsys):
    """The page shows one sentence, which may come from a bug in Clarity: the terminal that
    runs it gets the traceback, so the bug can be reported. Here the view's own code (the
    picker's context figure) reads a field the record lacks."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]["call_id"]
    assert session.conversation is not None
    session.conversation.calls[call].pop("n_ctx")
    capsys.readouterr()
    answer = client.get("/view/picker", headers={**AUTH, **SAME})
    assert answer.status_code == 503
    printed = capsys.readouterr().err
    assert "Traceback (most recent call last):" in printed
    assert "KeyError: 'n_ctx'" in printed


def test_a_logged_context_size_of_zero_is_a_record_that_can_t_be_read(chat):
    """The picker's context figure divides by the call's n_ctx: 0 is a record Clarity didn't
    write, said as such, not a bare 500."""
    client, session = chat
    call = result(client, "say", "Hi")["call"]["call_id"]
    assert session.conversation is not None
    session.conversation.calls[call]["n_ctx"] = 0
    answer = TestClient(client.app, base_url=ORIGIN, raise_server_exceptions=False).get(
        "/view/picker", headers={**AUTH, **SAME}
    )
    assert answer.status_code == 503
    assert answer.text.startswith("Can't read this chat's records (ZeroDivisionError: ")
