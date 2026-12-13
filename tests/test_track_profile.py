"""[[track]] tables on a profile: each names a vector to read during a Transformers chat, and
the blocks to read it at. They load and are checked as [steering] is, table by table, with
the table's name in each sentence; a llama.cpp or text profile can't track. Made-up text only.
"""

from __future__ import annotations

import pytest

from clarity_chat.profiles import ConfigError, SteeringTable, load_defaults, load_profile
from tests.test_steering import directions, sha, steer_root, write

CALM = "local/vectors/calm.gguf"


def digest(root, file=CALM):
    return sha((root / file).read_bytes())


@pytest.fixture
def session(root, chat_tokenizer):
    """The tiny model's project on a fake Transformers backend, with the tests' chat
    template: a tracked profile is a chat profile."""
    from clarity_chat.session import Session
    from tests.fakes import FakeBackend

    steer_root(root)
    backend = FakeBackend([" Hi."] * 20, tokenizer=chat_tokenizer)
    backend.name = "transformers"
    return Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer)


def tracked(root, tables, backend="transformers", name="tracked", steering="", mode="chat"):
    """A chat profile on `backend` with these [[track]] tables, each a TOML body; SHA in one
    stands for calm.gguf's sha256."""
    from tests.conftest import CHAT_PROFILE, TEXT_PROFILE

    text = CHAT_PROFILE.split("[settings]")[0] + "[settings]" + TEXT_PROFILE.split("[settings]")[1]
    text = text.replace('backend = "llama.cpp"', f'backend = "{backend}"')
    if mode == "text":
        text = TEXT_PROFILE.replace('backend = "llama.cpp"', f'backend = "{backend}"')
    if steering:
        text = text.replace("[settings]", "[settings]\nsteering_scale = 4.0")
        text += f"\n[steering]\n{steering}\n"
    for table in tables:
        text += "\n[[track]]\n" + table.replace("SHA", digest(root)) + "\n"
    (root / "profiles" / f"{name}.toml").write_text(text, encoding="utf-8", newline="\n")
    return name


def other_vector(root, name="plain.gguf", blocks=(1, 2, 3)):
    # width 8: the tiny model's hidden size
    path = write(root / "local" / "vectors" / name, directions(*blocks, width=8, seed=1))
    return path.relative_to(root).as_posix()


def test_each_table_loads_in_order_with_its_blocks(root):
    steer_root(root)
    plain = other_vector(root)
    tables = [
        f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]',
        f'file = "{plain}"\nsha256 = "{digest(root, plain)}"\nlayers = [1, 3]',
    ]
    profile = load_profile(root, tracked(root, tables), load_defaults(root))
    assert profile.track == (
        SteeringTable(CALM, digest(root), [2]),
        SteeringTable(plain, digest(root, plain), [1, 3]),
    )


def test_a_tracked_profile_needs_no_steering(root):
    steer_root(root)
    profile = load_profile(
        root, tracked(root, [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]']), load_defaults(root)
    )
    assert profile.steering is None and profile.settings["steering_scale"].value == 0.0


def test_a_steered_profile_tracks_its_own_vector_or_another(root):
    steer_root(root)
    table = f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]'
    name = tracked(root, [table], steering=table.replace("layers = [2]", ""))
    profile = load_profile(root, name, load_defaults(root))
    assert profile.steering is not None
    assert [table.file for table in profile.track] == [CALM]


def test_prepare_loads_each_vector_and_checks_it_against_the_model(session):
    root = session.root
    plain = other_vector(root)
    tables = [
        f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]',
        f'file = "{plain}"\nsha256 = "{digest(root, plain)}"\nlayers = [1, 3]',
    ]
    profile = session.prepare(tracked(root, tables)).profile
    assert [(v.sha256, layers) for v, layers in profile.tracked] == [
        (digest(root), [2]),
        (digest(root, plain), [1, 3]),
    ]
    assert profile.vector is None  # tracking doesn't steer


def test_the_llama_cpp_profile_is_refused(root):
    steer_root(root)
    name = tracked(root, [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]'], backend="llama.cpp")
    with pytest.raises(ConfigError) as error:
        load_profile(root, name, load_defaults(root))
    where = root / "profiles" / "tracked.toml"
    assert str(error.value) == (
        f"{where}: [[track]] reads a block's output, which llama-server doesn't give. "
        "Track on a Transformers profile."
    )


def test_a_text_profile_is_refused(root):
    """A vector's label comes from its try, which reads chat messages through the chat
    template: a text-mode reading can't be placed against it."""
    steer_root(root)
    name = tracked(root, [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]'], mode="text")
    with pytest.raises(ConfigError) as error:
        load_profile(root, name, load_defaults(root))
    where = root / "profiles" / "tracked.toml"
    assert str(error.value) == (
        f'{where}: [[track]] needs mode = "chat": a vector\'s label comes from chat messages '
        "read through the chat template."
    )


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        (['sha256 = "SHA"\nlayers = [2]'], "[[track]] needs file, the vector's path"),
        (
            [f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]\nscale = 2'],
            "unknown key scale in [[track]]. Allowed: file, sha256 and layers.",
        ),
        ([f'file = "{CALM}"\nsha256 = 5\nlayers = [2]'], "[[track]] sha256 must be a string."),
        (
            [f'file = "{CALM}"\nsha256 = "SHA"'],
            "[[track]] needs layers: the blocks to read, such as [18].",
        ),
        (
            ['file = "local\\\\vectors\\\\calm.gguf"\nlayers = [2]'],
            "write the [[track]] file with / between folders",
        ),
        (['file = "../calm.gguf"\nlayers = [2]'], "outside the project folder"),
        (
            [f'file = "{CALM}"\nlayers = [2]', f'file = "{CALM}"\nlayers = [1]'],
            f"[[track]] names {CALM} twice.",
        ),
        (
            [
                f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]',
                'file = "local/vectors/copy.gguf"\nsha256 = "SHA"\nlayers = [2]',
            ],
            f"[[track]] names one vector twice: {CALM} and local/vectors/copy.gguf have the "
            "same sha256.",
        ),
    ],
)
def test_a_table_thats_wrong_is_refused_with_its_name(root, tables, message):
    steer_root(root)
    with pytest.raises(ConfigError) as error:
        load_profile(root, tracked(root, tables), load_defaults(root))
    assert message in str(error.value)


@pytest.mark.parametrize("written", ['track = "calm.gguf"', '[track]\nfile = "calm.gguf"'])
def test_track_that_isnt_a_list_of_tables_is_refused(root, written):
    from tests.conftest import TEXT_PROFILE

    steer_root(root)
    text = TEXT_PROFILE.replace('backend = "llama.cpp"', 'backend = "transformers"')
    # a top-level key goes before the first table; a table after the others
    text = f"{written}\n{text}" if written.startswith("track") else f"{text}\n{written}\n"
    (root / "profiles" / "p.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"\[\[track\]\] must be a list of tables"):
        load_profile(root, "p", load_defaults(root))


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (f'file = "{CALM}"\nlayers = [2]', 'add sha256 = "'),
        ('file = "local/vectors/gone.gguf"\nsha256 = "00"\nlayers = [2]', "doesn't exist"),
        (f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [99]', "Block 99 doesn't"),
        (f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [3]', "Block 3 isn't in"),
    ],
)
def test_prepare_refuses_a_vector_thats_missing_changed_or_doesnt_fit(session, table, message):
    with pytest.raises(ConfigError) as error:
        session.prepare(tracked(session.root, [table]))
    assert message in str(error.value)


def test_a_gone_vector_names_its_table_and_the_way_out(session):
    """As a chat starts, a tracked vector that isn't there is named with the table that
    reads it, and the two ways on: put it back, or chat without tracking it."""
    root = session.root
    gone = "local/vectors/gone.gguf"
    name = tracked(root, [f'file = "{gone}"\nsha256 = "{"0" * 64}"\nlayers = [2]'])
    with pytest.raises(ConfigError) as error:
        session.prepare(name)
    assert str(error.value) == (
        f"tracked's [[track]] table reads {gone}, which doesn't exist. Put the file back, or "
        f"take the table out of {root / 'profiles' / 'tracked.toml'} to chat without "
        "tracking it."
    )


def flat_vector(root):
    """A vector whose block 2 is all zeros, so there's no direction to read along there."""
    values = directions(1, 2, 3, width=8, seed=1)
    values[2] = values[2] * 0
    path = write(root / "local" / "vectors" / "flat.gguf", values)
    return path.relative_to(root).as_posix()


def test_prepare_refuses_a_direction_of_zeros_before_any_message(session):
    flat = flat_vector(session.root)
    table = f'file = "{flat}"\nsha256 = "{digest(session.root, flat)}"\nlayers = [2]'
    with pytest.raises(ConfigError) as error:
        session.prepare(tracked(session.root, [table]))
    assert str(error.value) == (
        f"{flat}: direction.2 is all zeros, so there's no direction to read along."
    )


def test_settings_name_each_tracked_vector_with_its_blocks_and_label(session):
    from clarity_chat.cli import format_settings
    from clarity_chat.commands import settings_view

    root = session.root
    plain = other_vector(root)
    tables = [
        f'file = "{CALM}"\nsha256 = "SHA"\nlayers = [2]',
        f'file = "{plain}"\nsha256 = "{digest(root, plain)}"\nlayers = [1, 3]',
    ]
    session.new_conversation(tracked(root, tables))
    view = settings_view(session)
    no_record = {"unavailable": "no record of a try for this vector on this model"}
    assert view["track"] == [
        {"file": CALM, "sha256": digest(root), "layers": [2], "held_out": no_record},
        {"file": plain, "sha256": digest(root, plain), "layers": [1, 3], "held_out": no_record},
    ]
    text = format_settings(view)
    assert (
        f"track: calm (sha256 {digest(root)[:12]}…), block 2, not tried on new messages: "
        "no record of a try for this vector on this model" in text
    )
    assert (
        f"track: plain (sha256 {digest(root, plain)[:12]}…), blocks 1, 3, not tried on new "
        "messages: no record of a try for this vector on this model" in text
    )


def test_an_untracked_profile_shows_no_tracking(session):
    from clarity_chat.cli import format_settings
    from clarity_chat.commands import settings_view

    session.new_conversation(tracked(session.root, [], name="plain"))
    view = settings_view(session)
    assert view["track"] is None
    assert "track:" not in format_settings(view)
