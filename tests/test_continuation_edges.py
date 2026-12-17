"""Continuation mode at its edges, and the Edit boxes' text: an empty edit with nothing
before it, the start token in /prompt's parts, a part's spaces in /history, the title of
an empty document, the Settings panel's rows, Continue's seed, a straddling token's
`as_written`, a resumed log that sets a prefill, and a replay's seam check. The words are
made up.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.cli import format_history, format_prompt
from clarity_chat.commands import Commands
from clarity_chat.logs import chat_summary
from clarity_chat.profiles import ConfigError
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_attach_lines import DS, THEMES
from tests.test_continuation import NO_PREFILL, NOTHING_YET, merging, model_parts, send, started  # noqa: F401
from tests.test_continuation import write as write_profile
from tests.test_continuation_paths import calls, fresh_on, run, users
from tests.test_meaning import raised
from tests.test_prefill import done
from tests.test_prefill_paths import log_of
from tests.test_think_tags import rewrite
from tests.test_thinking_call import quiet
from tests.test_web import ORIGIN, PORT, SECRET, command
from tests.test_web_reasoning import reply_li
from tests.test_web_settings import panel
from tests.test_web_shell import get_view

# --- the Edit boxes keep a leading line break


def served_on(root, tokenizer, replies: list[str]):
    backend = FakeBackend(replies, tokenizer=tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer)
    return TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN)


def test_the_reply_s_edit_box_keeps_a_leading_line_break(fetched_root, tiny_tokenizer):
    with served_on(fetched_root, tiny_tokenizer, ["\nSure."]) as client:
        command(client, "profile", "text")
        command(client, "say", "Hi")
        li = reply_li(get_view(client, "thread"))
    # The parser drops one line break right after <textarea>, so the box writes one first.
    box = re.search(r'<textarea id="continue-text"[^>]*>(.*?)</textarea>', li, re.S)
    assert box, li
    assert box.group(1) == "\n\nSure."


def test_the_message_s_edit_box_keeps_a_leading_line_break(fetched_root, tiny_tokenizer):
    with served_on(fetched_root, tiny_tokenizer, [" Fine."]) as client:
        command(client, "profile", "text")
        command(client, "say", "\nHello")
        fragment = get_view(client, "thread")
    box = re.search(r'<textarea id="edit-text"[^>]*>(.*?)</textarea>', fragment, re.S)
    assert box, fragment
    assert box.group(1) == "\n\nHello"


# --- the shades' second cue


def shade_lines(theme: str) -> dict[str, str]:
    """The two lowest shades' text-decoration in a theme: the root's, then the theme's own."""
    css = DS.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for selector in [":root, .clarity"] + ([theme] if theme else []):
        for block in re.findall(re.escape(selector) + r" \{(.*?)\n\}", css, re.S):
            found.update(re.findall(r"(--shade-line-[12]):\s*([^;]+);", block))
    return found


def test_every_theme_underlines_the_two_lowest_shades():
    """The fill alone tells the steps apart by colour only, so each has a line too."""
    for theme in THEMES:
        lines = shade_lines(theme)
        assert sorted(lines) == ["--shade-line-1", "--shade-line-2"], (theme, lines)
        assert "none" not in lines.values(), (theme, lines)
        assert lines["--shade-line-1"] != lines["--shade-line-2"], (theme, lines)


# --- an empty edit with nothing before it


def test_an_empty_edit_of_the_first_part_is_refused_with_nothing_before_it(
    fetched_root, tiny_tokenizer
):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    refused = raised(lambda: Commands(session).run("edit", "", quiet))
    assert isinstance(refused, ConfigError) and str(refused) == NOTHING_YET, refused
    assert len(backend.calls) == 1, backend.calls[-1]["token_ids"]
    assert len(users(session)) == 1
    session.close()


def test_an_empty_edit_of_a_later_part_continues(fetched_root, tiny_tokenizer):
    """Guards the refusal's reach: it reads the parts before the one edited, not none."""
    session, backend = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    run(session, "edit", "")
    assert backend.calls[-1]["token_ids"] == tiny_tokenizer.encode("Once ab")
    session.close()


# --- /prompt, /history and the title


def test_prompt_s_parts_leave_out_the_start_token(fetched_root, bos_tokenizer):
    session, _ = started(fetched_root, bos_tokenizer, [" ab"])
    call = send(session, "Once")
    assert call["bos"]["prepended"]
    shown = format_prompt(call, False)
    assert shown[shown.index("--- parts ---") :].splitlines() == ["--- parts ---", "  you: 'Once'"]
    session.close()


def test_history_shows_a_part_with_its_spaces(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab\n", " cd"])
    send(session, "Once")
    send(session, "  upon ")
    history = format_history(Commands(session).run("history", "", quiet))
    assert history.splitlines()[:3] == ["you: 'Once'", "model: ' ab\\n'", "you: '  upon '"]
    session.close()


def test_history_in_a_text_mode_chat_is_as_before(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Fine."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    send(session, "Hello ")
    history = format_history(Commands(session).run("history", "", quiet))
    assert history.splitlines()[:2] == ["you: Hello", "model: Fine."]
    session.close()


def test_an_empty_document_has_no_title(fetched_root, bos_tokenizer):
    session, _ = started(fetched_root, bos_tokenizer, [""])
    send(session, "")
    assert chat_summary(log_of(session))["title"] is None
    session.close()


def test_a_title_follows_the_first_branch_past_an_edit(fetched_root, tiny_tokenizer):
    """Guards the first-branch rule: an edit of the first part, logged after it, isn't read."""
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    run(session, "edit", "Twice")
    assert chat_summary(log_of(session))["title"] == "Once ab"
    session.close()


# --- the Settings panel


def test_settings_has_no_prefill_row_in_continuation_mode(fetched_root, tiny_tokenizer):
    write_profile(fetched_root)
    with served_on(fetched_root, tiny_tokenizer, [" ab"]) as client:
        command(client, "profile", "text")
        assert 'data-setting="prefill"' in panel(client)  # a text chat has one
        command(client, "profile", "cont")
        assert 'data-setting="prefill"' not in panel(client)


# --- Continue takes the next seed


def test_continue_in_continuation_mode_takes_the_next_seed(fetched_root, tiny_tokenizer):
    session, backend = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    first = send(session, " upon")
    events: list[dict[str, Any]] = []
    done(lambda: Commands(session).run("continue", " a time", events.append))
    call = calls(session)[-1]
    assert call["settings"]["seed"] == {
        "value": first["settings"]["seed"]["value"] + 1,
        "origin": "regen",
    }
    starts = [e for e in events if e.get("event") == "reply_start"]
    assert starts == [
        {"event": "reply_start", "k": 1, "n": 1, "seed": call["settings"]["seed"]["value"]}
    ]
    assert users(session)[-1]["text"] == " upon a time"  # still an edit of your part
    session.close()


def test_continue_in_continuation_mode_replays_with_its_seed(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd", " ef"])
    send(session, "Once")
    send(session, " upon")
    run(session, "continue", " a time")
    call = calls(session)[-1]
    session.close()
    fresh, backend = fresh_on(fetched_root, tiny_tokenizer, [" ef"])
    replayed = done(lambda: fresh.replay(log_of(session), call["call_id"]))
    assert backend.calls[-1]["settings"]["seed"] == call["settings"]["seed"]["value"]
    assert replayed["identical"]


# --- a token shared by two parts


class StopInsideToken(FakeBackend):
    """As llama-server: the token that held the stop string stays in the output IDs, though
    the text is cut where the stop string starts."""

    def complete(self, *args: Any, **kwargs: Any):
        result = super().complete(*args, **kwargs)
        if result.stop_type != "word":
            return result
        held = self.tokenizer.encode(result.text + result.stopping_word)
        return dataclasses.replace(result, token_ids=held)


def test_a_part_whose_last_token_runs_into_the_next_is_retokenized(fetched_root, merging):  # noqa: F811
    """Guards `edge_token` on the model's part: its tokens match what the model wrote, but
    the last one holds the start of your next part."""
    backend = StopInsideToken([" abc"], tokenizer=merging)
    session, _ = started(fetched_root, merging, [], 'stop = ["b"]\n', backend=backend)
    first = send(session, "Once")
    assert first["output_text"] == " a" and first["stop_type"] == "word"
    call = send(session, "b then")
    assert call["prompt_text"] == "Once ab then"
    assert [p["as_written"] for p in model_parts(call)] == ["retokenized"]
    session.close()


def test_a_part_whose_first_token_is_in_your_part_before_is_retokenized(fetched_root, merging):  # noqa: F811
    """Guards `edge_token` on the part before: the model's first token is in your part."""
    session, _ = started(fetched_root, merging, ["bb\nx"], 'stop = ["\\n"]\n')
    first = send(session, "Once a")
    assert first["output_text"] == "bb" and first["stop_type"] == "word"
    call = send(session, " then")
    assert call["prompt_text"] == "Once abb then"
    assert [p["as_written"] for p in model_parts(call)] == ["retokenized"]
    session.close()


# --- resume and replay


def test_resume_refuses_a_log_that_sets_a_prefill_in_continuation_mode(
    fetched_root, tiny_tokenizer
):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab"])
    send(session, "Once")
    Commands(session).run("set", "temperature 0.5", quiet)
    session.close()

    def spoil(row: dict[str, Any]) -> None:
        if row.get("type") == "settings":
            row["chat_settings"]["prefill"] = "Hi"

    rewrite(log_of(session), spoil)
    fresh, _ = fresh_on(fetched_root, tiny_tokenizer)
    refused = raised(lambda: fresh.resume(log_of(session)))
    assert isinstance(refused, ConfigError), refused
    assert NO_PREFILL in str(refused)


def test_a_replayed_continuation_call_asks_for_the_seam_check(fetched_root, tiny_tokenizer):
    session, _ = started(fetched_root, tiny_tokenizer, [" ab", " cd"])
    send(session, "Once")
    call = send(session, "")
    session.close()
    fresh, backend = fresh_on(fetched_root, tiny_tokenizer, [" cd"])
    done(lambda: fresh.replay(log_of(session), call["call_id"]))
    assert backend.calls[-1].get("seam") is True
