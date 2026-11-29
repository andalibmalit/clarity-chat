"""Settings' Labels section (v0.4.8 P2; decision 11, states 9 and 27), offline: `/settings`
names the file's sets and its problem, and the panel draws a button per set, the one in force
pressed, its way back, and the set's labels with their definitions. Every set, label and
definition here is made up.
"""

from __future__ import annotations

import re

import pytest

from clarity_chat.profiles import SETTING_HELP
from clarity_chat.session import Session
from tests.conftest import TEXT_PROFILE
from tests.fakes import FakeBackend
from tests.test_label_set import DENIED, labels, profile, unsearchable
from tests.test_web import command
from tests.test_web_popover import result, served
from tests.test_web_settings import panel, row

KEEPS = (
    "A chat keeps a label set as it was when you chose it, and logs it. Choose the set again "
    "to take an edit to local/labels.toml."
)
CHOICE = re.compile(r'data-set="label_set ([^"]+)" aria-pressed="(true|false)"')
BROKEN = "local/labels.toml isn't a label file Clarity can read: it has no sets."


@pytest.fixture(params=["text", "chat"])
def chat(request, fetched_root):
    """A chat in either mode (the section isn't chat mode's only), and the made-up sets."""
    labels(fetched_root)
    tokenizer = request.getfixturevalue(
        "tiny_tokenizer" if request.param == "text" else "chat_tokenizer"
    )
    session = Session(
        fetched_root, backend=FakeBackend([" One."], tokenizer=tokenizer),
        tokenizer_loader=lambda r, v: tokenizer,
    )  # fmt: skip
    with served(session) as client:
        result(client, "profile", request.param)
        yield client, session


def section(client) -> str:
    """The Labels section, from its heading to More settings."""
    found = re.search(r'<h3 class="sh">Labels</h3>(.*?)<details class="more"', panel(client), re.S)
    assert found, "no Labels section"
    return found.group(1)


def test_settings_names_the_file_s_sets_and_reads_a_broken_one_as_a_problem(chat, fetched_root):
    client, _ = chat
    view = result(client, "settings")["label_set"]
    assert (view.get("sets"), view.get("problem")) == (["weather", "true", "rating"], None)
    labels(fetched_root, "")  # a file with no sets: /settings still answers
    view = result(client, "settings")["label_set"]
    assert (view.get("sets"), view.get("problem")) == ([], BROKEN)
    (fetched_root / "local" / "labels.toml").unlink()
    view = result(client, "settings")["label_set"]
    assert (view.get("sets"), view.get("problem")) == ([], None)


def test_a_local_folder_it_can_t_search_is_a_problem_and_the_page_goes_on(chat, monkeypatch):
    """Whole-branch could 2: an OSError from the file's check doesn't end the page's session."""
    client, _ = chat
    unsearchable(monkeypatch)
    answer = command(client, "settings").json()
    assert "stopped" not in answer, answer.get("error")
    assert answer["result"]["label_set"]["problem"] == DENIED
    assert "result" in command(client, "state").json()


def test_no_file_and_no_set_draws_no_section(chat, fetched_root):
    client, _ = chat
    (fetched_root / "local" / "labels.toml").unlink()
    assert '<h3 class="sh">Labels</h3>' not in panel(client)


def test_the_section_is_last_before_more_settings_with_its_own_line_and_a_button_per_set(chat):
    """State 27 with no set in force; should 11's line, in place of the panel's."""
    client, _ = chat
    shown = section(client)
    assert f'<p class="from">{KEEPS}</p>' in shown
    assert "Changes apply from the next reply" not in shown
    found = row(shown, "label_set")
    assert SETTING_HELP["label_set"] in found and '<span class="tag">default</span>' in found
    assert CHOICE.findall(found) == [("weather", "false"), ("true", "false"), ("rating", "false")]
    assert "Back to" not in found and 'class="kv' not in shown


def test_a_set_chosen_in_the_chat_is_pressed_with_its_labels_and_back_to_no_set(chat):
    """State 9's labels with their definitions, through the controls filter; could 7's
    "Back to no set"; Reset all sends label_set with the rest."""
    client, _ = chat
    result(client, "set", "label_set weather")
    shown = section(client)
    found = row(shown, "label_set")
    assert '<span class="tag">chat</span>' in found
    assert CHOICE.findall(found) == [("weather", "true"), ("true", "false"), ("rating", "false")]
    assert '<button type="button" class="btn" data-set="label_set">Back to no set</button>' in found
    assert (
        '<dl class="kv"><dt>sunny</dt><dd>No cloud in the made-up sky.</dd><dt>cloudy</dt><dd></dd>'
        "<dt>windy</dt><dd>Air moving fast.</dd></dl>"
    ) in shown
    names = re.search(r'data-action="reset-all" data-names="([^"]+)"', panel(client))
    assert names and "label_set" in names.group(1).split()


def test_a_profile_s_set_is_pressed_and_a_change_goes_back_to_it(fetched_root, tiny_tokenizer):
    labels(fetched_root)
    profile(fetched_root, "labelled", 'label_set = "weather"\n' + TEXT_PROFILE)
    backend = FakeBackend([" One."], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with served(session) as client:
        result(client, "profile", "labelled")
        found = row(section(client), "label_set")
        assert '<span class="tag">profile</span>' in found and "Back to" not in found
        assert ("weather", "true") in CHOICE.findall(found)
        result(client, "set", "label_set rating")
        found = row(section(client), "label_set")
        assert ("rating", "true") in CHOICE.findall(found)
        assert 'data-set="label_set">Back to weather (profile)</button>' in found


def test_a_broken_file_s_sentence_is_under_the_row_and_the_chat_s_set_stays(chat, fetched_root):
    client, _ = chat
    result(client, "set", "label_set weather")
    labels(fetched_root, "")
    shown = section(client)
    found = row(shown, "label_set")
    assert f'<p class="gl">{BROKEN}</p>' in found
    assert CHOICE.findall(found) == [] and "Back to no set" in found
    assert "<dt>sunny</dt>" in shown


def test_a_definition_s_controls_show_in_the_section(chat, fetched_root):
    client, _ = chat
    labels(fetched_root, '[odd]\nsunny = "a\\u202Eb\\u001Bc"\n')
    result(client, "set", "label_set odd")
    assert "<dd>a⟨U+202E⟩b⟨U+001B⟩c</dd>" in section(client)
