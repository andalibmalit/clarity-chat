"""Continuation mode: the model gets the document, your parts and its own with nothing
between, and continues it. The record says when re-tokenizing changed the model's tokens.

The tokenizers are the tests' made-up byte-level ones (one token per byte, with a few longer
words where a test needs a merge). The words are made up.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from clarity_chat import steer, web
from clarity_chat.backends import Result
from clarity_chat.commands import Commands
from clarity_chat.maker import prepare
from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from clarity_chat.session import Session
from tests.conftest import build_tokenizer
from tests.fakes import FakeBackend
from tests.test_logprobs import SETTINGS, stand_in_backend
from tests.test_think_tags import tokenizers  # noqa: F401
from tests.test_thinking_call import quiet, records
from tests.test_web import ORIGIN, PORT, SECRET
from tests.test_web_details import details
from tests.test_web_settings import panel, result, row

PROFILE = """\
backend = "{backend}"
model = "tiny"
mode = "continuation"
{extra}
[settings]
max_tokens = {max_tokens}
seed = 42
"""

NO_PREFILL = "Continuation mode has no prefill: what you send is the start of the model's text."
NOTHING_YET = "There's nothing to continue yet. Type the start of the document."
SAVED = Path(__file__).parent / "fixtures" / "text_mode_call.json"


def write(
    root: Path,
    name: str = "cont",
    extra: str = "",
    max_tokens: int = 16,
    backend: str = "llama.cpp",
) -> str:
    text = PROFILE.format(backend=backend, extra=extra, max_tokens=max_tokens)
    (root / "profiles" / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")
    return name


def started(root, tokenizer, replies, extra="", max_tokens=16, backend=None):
    backend = backend or FakeBackend(replies, tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    session.new_conversation(write(root, extra=extra, max_tokens=max_tokens))
    return session, backend


def send(session, text: str) -> dict[str, Any]:
    Commands(session).run("say", text, quiet)
    return records(session, "call")[-1]


def model_parts(call) -> list[dict[str, Any]]:
    return [s for s in call["message_spans"] if s.get("role") == "assistant"]


@pytest.fixture(scope="module")
def merging(tmp_path_factory):
    """No BOS; "ab" is one token, so a part ending in "a" merges with one starting with "b"."""
    return build_tokenizer(tmp_path_factory.mktemp("tok-merging"), None, False, words=("ab",))


class ByteSplit(FakeBackend):
    """Writes each reply one byte a token, an unusual split where the tokenizer has longer
    words."""

    def _encode(self, text: str) -> list[int]:
        return [i for c in text for i in self.tokenizer.tok.encode(c, add_special_tokens=False)]


class ControlMidReply(FakeBackend):
    """Writes a control token in the middle of " ab cd", which the reply's text doesn't hold,
    as neither backend puts one in a reply's text."""

    def _encode(self, text: str) -> list[int]:
        ids = super()._encode(text)
        if text == " ab cd":
            ids = [
                *super()._encode(" ab"),
                self.tokenizer.tok.bos_token_id,
                *super()._encode(" cd"),
            ]
        return ids


# --- the profile


def test_a_continuation_profile_loads_with_priming_and_stop(root):
    write(root, extra='priming = "Once"\nstop = ["\\n\\n"]\n')
    profile = load_profile(root, "cont", load_defaults(root))
    assert profile.mode == "continuation"
    assert profile.priming_text == "Once"
    assert profile.stop == ["\n\n"]
    assert profile.stop_origin == "profile"


@pytest.mark.parametrize(
    "line", ['header = "A story.\\n"', 'user_name = "User"', 'assistant_name = "Model"']
)
def test_a_continuation_profile_refuses_text_mode_s_names(root, line):
    write(root, extra=line + "\n")
    with pytest.raises(ConfigError) as e:
        load_profile(root, "cont", load_defaults(root))
    assert "for a continuation-mode profile" in str(e.value)
    assert "Allowed:" in str(e.value)


def test_a_continuation_profile_refuses_a_prefill(root):
    path = root / "profiles" / f"{write(root)}.toml"
    path.write_text(path.read_text(encoding="utf-8") + 'prefill = " Then"\n', encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_profile(root, "cont", load_defaults(root))
    assert NO_PREFILL in str(e.value)


def test_set_prefill_is_refused_in_continuation_mode(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [])
    with pytest.raises(ConfigError) as e:
        session.set_setting("prefill", "Then")
    assert NO_PREFILL in str(e.value)
    session.close()


# --- the prompt


@pytest.mark.parametrize("bos", [False, True])
def test_the_prompt_is_every_part_joined_with_nothing_between(
    fetched_root, tiny_tokenizer, bos_tokenizer, bos
):
    tokenizer = bos_tokenizer if bos else tiny_tokenizer
    session, _ = started(fetched_root, tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    call = send(session, " a time")
    text = "Once ab upon cd a time"
    assert call["prompt_text"] == text
    ids = tokenizer.tok.encode(text, add_special_tokens=False)
    assert call["prompt_ids"] == ([tokenizer.tok.bos_token_id, *ids] if bos else ids)
    assert call["bos"]["mode"] == "continuation"
    session.close()


def test_an_empty_send_sends_the_document_so_far(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    call = send(session, "")
    assert call["prompt_text"] == "Once ab upon cd"
    assert call["prompt_ids"] == tiny_tokenizer.tok.encode(
        "Once ab upon cd", add_special_tokens=False
    )
    user = [t for t in records(session, "turn") if t["role"] == "user"][-1]
    assert user["text"] == ""
    assert call["parent_id"] == user["turn_id"]
    session.close()


def test_your_part_is_sent_with_its_spaces_and_line_breaks(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "  Two lead, two trail  ")
    call = send(session, "\nA line.\n")
    assert call["prompt_text"] == "  Two lead, two trail   ab\nA line.\n"
    session.close()


def test_the_first_empty_send_is_refused_when_there_is_nothing_to_send(
    fetched_root, tiny_tokenizer
):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"])
    with pytest.raises(ConfigError) as e:
        send(session, "")
    assert str(e.value) == NOTHING_YET
    assert backend.calls == []
    assert records(session, "turn") == []
    session.close()


def test_the_first_empty_send_is_taken_after_a_bos_token(fetched_root, bos_tokenizer):
    session, _ = started(fetched_root, bos_tokenizer, [" ab"])
    call = send(session, "")
    assert call["prompt_text"] == ""
    assert call["prompt_ids"] == [bos_tokenizer.tok.bos_token_id]
    session.close()


def test_the_first_empty_send_is_taken_after_priming(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab"], extra='priming = "Once"\n')
    call = send(session, "")
    assert call["prompt_text"] == "Once"
    spans = call["message_spans"]
    assert spans[0] == {**spans[0], "kind": "message", "source": "priming", "chars": [0, 4]}
    session.close()


def test_an_empty_send_is_still_refused_in_text_mode(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" ab"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    with pytest.raises(ConfigError) as e:
        send(session, "")
    assert str(e.value) == "Type a message to send."
    session.close()


def test_no_stop_string_is_sent_by_default(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"])
    call = send(session, "Once")
    assert call["stop"] == []
    assert backend.calls[-1]["stop"] == []
    assert "stop" not in call["request"] or call["request"]["stop"] == []
    session.close()


def test_the_profile_s_own_stop_string_is_sent(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"], extra='stop = ["\\n\\n"]\n')
    call = send(session, "Once")
    assert call["stop"] == ["\n\n"]
    assert backend.calls[-1]["stop"] == ["\n\n"]
    session.close()


def test_the_spans_cover_the_prompt_with_no_profile_span(fetched_root, bos_tokenizer):
    session, _ = started(fetched_root, bos_tokenizer, [" ab", " cd"], extra='priming = "Go: "\n')
    send(session, "Once")
    call = send(session, " upon")
    spans = call["message_spans"]
    assert [s["kind"] for s in spans] == ["bos", *["message"] * 4]
    assert [s.get("role") for s in spans[1:]] == [None, "user", "assistant", "user"]
    assert spans[1]["source"] == "priming"
    at, token = 0, 1
    for span in spans[1:]:
        assert span["chars"][0] == at and span["tokens"][0] == token
        at, token = span["chars"][1], span["tokens"][1]
    assert (at, token) == (len(call["prompt_text"]), len(call["prompt_ids"]))
    session.close()


# --- as_written


def test_a_part_whose_tokens_match_is_as_written(fetched_root, tiny_tokenizer):
    # Cut at max_tokens: no end token, and the same bytes tokenize the same way.
    session, _ = started(fetched_root, tiny_tokenizer, [" abcdef"], max_tokens=3)
    send(session, "Once")
    call = send(session, " upon")
    assert [p["as_written"] for p in model_parts(call)] == ["yes"]
    session.close()


@pytest.mark.parametrize("texts_by_id", [True, False], ids=["llama.cpp", "transformers"])
def test_a_part_that_ended_on_its_end_token_says_so(fetched_root, tiny_tokenizer, texts_by_id):
    backend = FakeBackend([" ab"], tokenizer=tiny_tokenizer)
    backend.texts_by_id = texts_by_id
    session, _ = started(fetched_root, tiny_tokenizer, [], backend=backend)
    first = send(session, "Once")
    assert first["stop_type"] == "eos"
    assert first["output_ids"][-1] == tiny_tokenizer.tok.eos_token_id
    assert first["output_text"] == " ab"
    call = send(session, " upon")
    assert [p["as_written"] for p in model_parts(call)] == ["end token"]
    session.close()


@pytest.mark.parametrize("texts_by_id", [True, False], ids=["llama.cpp", "transformers"])
def test_a_part_cut_at_a_stop_string_says_so(fetched_root, tiny_tokenizer, texts_by_id):
    backend = FakeBackend([" ab\ncd"], tokenizer=tiny_tokenizer)
    backend.texts_by_id = texts_by_id
    session, _ = started(fetched_root, tiny_tokenizer, [], 'stop = ["\\n"]\n', backend=backend)
    first = send(session, "Once")
    assert first["stop_type"] == "word"
    call = send(session, " upon")
    assert call["prompt_text"] == "Once ab upon"
    assert [p["as_written"] for p in model_parts(call)] == ["stop string"]
    session.close()


def test_a_part_whose_ids_were_incomplete_says_so(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"])
    backend.result_flags = ["incomplete_output_ids"]
    send(session, "Once")
    backend.result_flags = []
    call = send(session, " upon")
    assert [p["as_written"] for p in model_parts(call)] == ["incomplete"]
    session.close()


def test_a_part_the_model_split_unusually_is_retokenized(fetched_root, merging):
    backend = ByteSplit([" ab"], tokenizer=merging)
    session, _ = started(fetched_root, merging, [], backend=backend)
    first = send(session, "Once")
    assert len(first["output_ids"]) == 4  # " ", "a", "b", then the end token
    call = send(session, " upon")
    assert [p["as_written"] for p in model_parts(call)] == ["retokenized"]
    session.close()


def test_a_part_whose_last_token_merges_with_the_next_is_retokenized(fetched_root, merging):
    session, _ = started(fetched_root, merging, [" a"])
    send(session, "Once")
    call = send(session, "b then")
    assert call["prompt_text"] == "Once ab then"
    assert [p["as_written"] for p in model_parts(call)] == ["retokenized"]
    session.close()


def test_a_part_with_a_control_token_mid_reply_is_retokenized(fetched_root, tiny_tokenizer):
    backend = ControlMidReply([" ab cd"], tokenizer=tiny_tokenizer)
    session, _ = started(fetched_root, tiny_tokenizer, [], backend=backend)
    first = send(session, "Once")
    assert "control_tokens_in_output" in first["flags"]
    call = send(session, " upon")
    assert call["prompt_text"] == "Once ab cd upon"
    assert [p["as_written"] for p in model_parts(call)] == ["retokenized"]
    session.close()


def test_a_user_part_has_no_as_written(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, " upon")
    assert all("as_written" not in s for s in call["message_spans"] if s.get("role") == "user")
    session.close()


# --- the reply


@pytest.mark.parametrize("texts_by_id", [True, False], ids=["llama.cpp", "transformers"])
def test_a_reply_of_one_line_break_isn_t_empty(fetched_root, tiny_tokenizer, texts_by_id):
    backend = FakeBackend(["\n"], tokenizer=tiny_tokenizer)
    backend.texts_by_id = texts_by_id
    session, _ = started(fetched_root, tiny_tokenizer, [], backend=backend)
    call = send(session, "Once")
    assert call["output_text"] == "\n"
    assert "empty_reply" not in call["flags"]
    session.close()


@pytest.mark.parametrize("texts_by_id", [True, False], ids=["llama.cpp", "transformers"])
def test_a_reply_of_no_characters_is_empty(fetched_root, tiny_tokenizer, texts_by_id):
    backend = FakeBackend([""], tokenizer=tiny_tokenizer)
    backend.texts_by_id = texts_by_id
    session, _ = started(fetched_root, tiny_tokenizer, [], backend=backend)
    call = send(session, "Once")
    assert "empty_reply" in call["flags"]
    session.close()


def test_a_reply_of_one_line_break_is_still_empty_in_text_mode(fetched_root, tiny_tokenizer):
    backend = FakeBackend(["\n"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    call = send(session, "Once")
    assert "empty_reply" in call["flags"]
    session.close()


def test_the_reply_stays_whole_on_a_model_with_a_thinking_format(fetched_root, tokenizers):  # noqa: F811
    tokenizer = tokenizers("single")
    reply = "<think>\nmusing\n</think>\n\nMade-up."
    session, _ = started(fetched_root, tokenizer, [reply], max_tokens=64)
    call = send(session, "Once")
    assert "thinking_format" not in call and "output_spans" not in call
    model = [t for t in records(session, "turn") if t["role"] == "assistant"][-1]
    assert model["text"] == call["output_text"]
    assert "reasoning" not in model
    session.close()


def test_a_document_ending_with_the_start_of_a_stop_string_is_refused(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"], 'stop = ["\\n\\nEND"]\n')
    with pytest.raises(ConfigError) as e:
        send(session, "Once\n")
    assert "this document ends with" in str(e.value)
    assert "the start of the stop string" in str(e.value)
    assert backend.calls == []
    session.close()


# --- the seam check


def test_a_continuation_call_asks_for_the_seam_check(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab"])
    send(session, "Once")
    assert backend.calls[-1].get("seam") is True
    session.close()


def test_a_chat_call_with_no_prefill_doesn_t_ask_for_the_seam_check(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" ab"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    send(session, "Once")
    assert backend.calls[-1].get("seam") is False
    session.close()


def test_the_transformers_backend_runs_the_seam_check_when_asked(tiny_tokenizer):
    torch = pytest.importorskip("torch")
    backend = stand_in_backend(torch, tiny_tokenizer)
    assert "seam" in inspect.signature(backend.complete).parameters
    backend.model.steps = [*tiny_tokenizer.encode(" fine."), 257]
    settings = {**SETTINGS, "logprobs": 0, "max_tokens": 32, "prefill": ""}
    result: Result = backend.complete(tiny_tokenizer.encode("Once,"), settings, [], seam=True)
    assert result.checks.get("reply_seam", {}).get("ok") is True


# --- what needs chat mode


def test_attaching_names_the_mode(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [])
    with pytest.raises(ConfigError) as e:
        session.attaching()
    assert str(e.value) == "Attaching needs a chat-mode profile; cont is in continuation mode."
    session.close()


def test_search_names_the_mode(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [])
    with pytest.raises(ConfigError) as e:
        session.set_setting("search_method", "words")
    assert str(e.value) == "Searching needs a chat-mode profile; cont is in continuation mode."
    session.close()


def test_one_click_steering_names_the_mode(root):
    write(root)
    target = load_profile(root, "cont", load_defaults(root))
    with pytest.raises(ConfigError) as e:
        steer.maker_for(root, target, {})
    assert str(e.value) == "cont is in continuation mode; one click steers a chat-mode profile."


def test_track_names_the_mode(fetched_root, tiny_tokenizer):
    session = Session(
        fetched_root, backend=FakeBackend(), tokenizer_loader=lambda r, v: tiny_tokenizer
    )
    write(fetched_root)
    with pytest.raises(ConfigError) as e:
        Commands(session).run("track", "brief cont", quiet)
    assert (
        str(e.value)
        == "cont is in continuation mode; /track tries a vector on a chat-mode profile."
    )
    session.close()


def test_making_pairs_names_the_mode(root, tiny_tokenizer):
    session = Session(root, backend=FakeBackend(), tokenizer_loader=lambda r, v: tiny_tokenizer)
    with pytest.raises(ConfigError) as e:
        prepare(session, write(root, "hf-cont", 'device = "cpu"\n', backend="transformers"))
    assert str(e.value) == (
        "Profile hf-cont is in continuation mode; make needs a chat-mode profile, whose system "
        "message each pair replaces."
    )


# --- text mode stays as it was


def text_mode_call(root, tokenizer) -> dict[str, Any]:
    """The second call of a text-mode chat, the fields this change could touch."""
    backend = FakeBackend([" ab", " cd"], tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    session.new_conversation("text")
    send(session, "Once")
    call = send(session, " upon\n")
    session.close()
    keys = ("prompt_text", "prompt_ids", "stop", "bos", "flags", "output_text")
    spans = [{k: v for k, v in s.items() if k != "turn_id"} for s in call["message_spans"]]
    return {k: call[k] for k in keys} | {
        "message_spans": spans,
        "request_stop": call["request"].get("stop"),
    }


def test_a_text_mode_call_is_as_it_was_before_continuation_mode(fetched_root, tiny_tokenizer):
    saved = json.loads(SAVED.read_text(encoding="utf-8"))
    assert text_mode_call(fetched_root, tiny_tokenizer) == saved


# --- the page's data


def test_settings_has_the_stop_row_and_details_names_no_template(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" ab"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    write(fetched_root)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        result(client, "profile", "cont")
        call = result(client, "say", "Once")["call"]
        stop = row(panel(client), "stop")
        fragment = details(client, call["call_id"])
    assert '<span class="tag">default</span>' in stop and "Stop strings: none" in stop
    assert "chat template" not in fragment
    assert "header, names and line ends" not in fragment
