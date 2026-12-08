"""Save V to the profile on the page, offline: Compare's column for the chat's own strength
offers it when the chat's profile is in local/profiles/ and its file says another strength,
with the confirm's words drawn beside it, hidden until Save is pressed.

Compare is drawn from a real sweep on a fake backend that steers as Transformers does. The
confirm, the write and the saved line in a browser are tests/test_browser_keep.py's; the
write itself is tests/test_keep.py's. Made-up text only.
"""

from __future__ import annotations

import re
import shutil

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from tests.fakes import FakeBackend
from tests.test_steering import steer_root, steered
from tests.test_steering_chat import session_on
from tests.test_web import ORIGIN, PORT, SECRET
from tests.test_web_strengths import compare, heads, run, steered_web  # noqa: F401 (a fixture)

SAVE = re.compile(r'<button [^>]*data-action="save-strength"[^>]*>([^<]*)<')
CONSEQUENCE = (
    "Nothing else in the file changes. New chats on mine start at 2.0. This chat and other "
    "logged chats keep the profile they started with."
)


@pytest.fixture
def mine_web(root, tiny_tokenizer):
    """The page over a chat on local/profiles/mine.toml, steered at ×4, on a fake backend
    that steers as Transformers does: (the client, the file)."""
    steer_root(root)
    steered(root, name="mine", scale="4.0")
    path = root / "local" / "profiles" / "mine.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(root / "profiles" / "mine.toml", path)
    backend = FakeBackend([" Hi."] * 30, tokenizer=tiny_tokenizer)
    backend.name = "transformers"
    session = session_on(root, tiny_tokenizer, backend)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        run(client, "profile", "mine")
        yield client, path


def swept_at(client, strength: str | None = None) -> str:
    """Compare after a sweep, then `/set steering_scale strength` if given."""
    run(client, "say", "Hi")
    run(client, "sweep", "steering_scale")
    if strength is not None:
        run(client, "set", f"steering_scale {strength}")
    return compare(client)


def test_save_shows_on_the_chat_s_column_when_the_file_says_another_strength(mine_web):
    client, _ = mine_web
    columns = heads(swept_at(client, "2.0"))
    assert [SAVE.findall(h) for h in columns] == [[], ["Save 2.0 to the profile…"], [], []]
    assert "This chat uses strength 2.0 from the next reply." in columns[1]


def test_under_700_px_save_is_in_the_first_row_s_card(mine_web):
    client, _ = mine_web
    fragment = swept_at(client, "2.0")
    cards = re.findall(r'<p class="cellh">(.*?)</p>', fragment, re.S)
    assert [SAVE.findall(c) for c in cards] == [[], ["Save 2.0 to the profile…"], [], []]


def test_no_save_when_the_file_already_says_the_chat_s_strength(mine_web):
    client, _ = mine_web
    fragment = swept_at(client)
    assert "In this chat" in heads(fragment)[2]
    assert SAVE.findall(fragment) == []
    assert 'id="keep-confirm"' not in fragment


def test_no_save_for_a_profile_in_the_shipped_folder(steered_web):  # noqa: F811
    fragment = swept_at(steered_web, "2.0")
    assert "This chat uses strength 2.0 from the next reply." in heads(fragment)[1]
    assert SAVE.findall(fragment) == []


def test_save_shows_where_keep_would_refuse_so_pressing_it_says_why(mine_web):
    """A file changed since the chat started: /state can't read a strength from it, and
    Save's confirm, not its absence, gives the reason."""
    client, path = mine_web
    run(client, "say", "Hi")
    run(client, "sweep", "steering_scale")
    run(client, "set", "steering_scale 2.0")
    with path.open("a", encoding="utf-8") as file:
        file.write("# changed by hand\n")
    assert run(client, "state")["keep"] == {"path": "local/profiles/mine.toml", "value": None}
    assert [SAVE.findall(h) for h in heads(compare(client))][1] == ["Save 2.0 to the profile…"]


def test_the_confirm_s_title_and_what_it_changes_are_drawn_hidden(mine_web):
    client, _ = mine_web
    fragment = swept_at(client, "2.0")
    confirm = re.search(r'(<div class="keep" id="keep-confirm"[^>]*>)(.*?)</div>', fragment, re.S)
    assert confirm, "no confirm"
    assert " hidden" in confirm.group(1)
    assert "Save strength 2.0 to the profile?" in confirm.group(2)
    assert CONSEQUENCE in confirm.group(2)
    for action in ("keep-save", "keep-cancel"):
        assert f'data-action="{action}"' in confirm.group(2)


def test_while_a_command_runs_save_waits(mine_web, monkeypatch):
    """Compare drawn mid-command (a second tab): Save waits, as Use does."""
    client, _ = mine_web
    fragment = swept_at(client, "2.0")
    assert 'aria-disabled="true"' not in "".join(
        re.findall(r'<button [^>]*data-action="save-strength"[^>]*>', fragment)
    )
    real = web.result_of

    async def running(worker, name, args=""):
        out = await real(worker, name, args)
        if name == "state":
            out = {**out, "running": {"command": "regen", "args": "", "k": 1, "n": 1}}
        return out

    monkeypatch.setattr(web, "result_of", running)
    buttons = re.findall(r'<button [^>]*data-action="save-strength"[^>]*>', compare(client))
    assert buttons and all('aria-disabled="true"' in b for b in buttons)
