"""A quantized model file is flagged: models.toml's `quantization` and `as_released` keys, in
the record, in /profiles' rows, the picker and /profiles in a terminal chat. Made-up models only."""

from __future__ import annotations

import re

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.cli import format_profiles
from clarity_chat.profiles import ConfigError, load_models, read_models
from clarity_chat.session import Session
from tests.conftest import MODELS, REPO, fake_fetch
from tests.fakes import FakeBackend
from tests.test_web import ORIGIN, PORT, SECRET, command
from tests.test_web_shell import get_view

# The tiny test model as a downloaded GGUF, so it can carry the keys.
GGUF_TINY = """\
[tiny]
route = "gguf"
repo = "test/tiny-GGUF"
revision = "0123456789abcdef0123456789abcdef01234567"
file = "tiny-Q4_0.gguf"
sha256 = "{sha256}"
tokenizer_repo = "test/tiny"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
""".format(sha256="0" * 64)
QUANTIZED = 'quantization = "Q4_0"\n'
AS_RELEASED = 'quantization = "MXFP4"\nas_released = true\n'
LINE = "Its weights differ from the official release."


@pytest.fixture
def client(root, tiny_tokenizer):
    """The web app on `root`, before any chat, with the tiny model's entry given these keys
    (None: as conftest writes it) once the app has started. /profiles reads models.toml
    each time."""

    def start(keys: str | None) -> TestClient:
        if keys is not None:
            (root / "models.toml").write_text(GGUF_TINY, encoding="utf-8")
        fake_fetch(root)
        backend = FakeBackend(tokenizer=tiny_tokenizer)
        session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
        if keys is not None:  # the lock doesn't hold them, so they need no new fetch
            (root / "models.toml").write_text(GGUF_TINY + keys, encoding="utf-8")
        return TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN)

    return start


def rows_of(client: TestClient) -> dict[str, dict]:
    reply = command(client, "profiles").json()
    assert "result" in reply, reply  # the list loads
    return {p["name"]: p for p in reply["result"]["profiles"]}


# --- the shipped files ---


def test_every_shipped_gguf_entry_says_its_quantization():
    """No quantized file ships unflagged."""
    models = read_models(REPO / "models.toml")
    gguf = {name: m for name, m in models.items() if m.route == "gguf"}
    assert gguf
    for name, model in gguf.items():
        assert getattr(model, "quantization", None), name
    gemma = models["gemma-4-e4b"]
    assert (getattr(gemma, "quantization", None), getattr(gemma, "as_released", None)) == (
        "Q4_0",
        None,
    )


# --- models.toml ---


def loaded(root, text: str) -> tuple | str:
    """The tiny entry's quantization and as_released from this models.toml, or the refusal."""
    (root / "models.toml").write_text(text, encoding="utf-8")
    try:
        model = load_models(root)["tiny"]
    except ConfigError as e:
        return str(e)
    return model.quantization, model.as_released


@pytest.mark.parametrize("keys", [QUANTIZED, "as_released = true\n"])
def test_the_keys_are_refused_on_the_safetensors_route(root, keys):
    official = MODELS.replace('route = "convert"', 'route = "safetensors"')
    assert loaded(root, official + keys) == (
        f'{root / "models.toml"} [tiny]: quantization and as_released are for a "gguf" or '
        '"convert" entry: a "safetensors" entry\'s weights are as published.'
    )


def test_a_convert_entry_takes_quantization_only_as_released(root):
    """The converter keeps MXFP4 experts as they were released, so a converted model's
    quantization is its official weights'."""
    assert loaded(root, MODELS + AS_RELEASED) == ("MXFP4", True)
    assert loaded(root, MODELS + QUANTIZED) == (
        f"{root / 'models.toml'} [tiny]: a converted model keeps its official weights' "
        "quantization, so as_released = true goes beside it."
    )
    assert loaded(root, MODELS + "as_released = true\n") == (
        f"{root / 'models.toml'} [tiny]: as_released needs quantization beside it."
    )


def test_as_released_needs_quantization_beside_it(root):
    (root / "models.toml").write_text(GGUF_TINY + "as_released = true\n", encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_models(root)
    assert str(refused.value) == (
        f"{root / 'models.toml'} [tiny]: as_released needs quantization beside it."
    )


@pytest.mark.parametrize(
    "keys",
    [
        'quantization = ""\n',
        "quantization = 4\n",
        'quantization = "Q4\\nQ8"\n',
        'quantization = "Q4_0"\nas_released = false\n',
    ],
    ids=["empty", "a number", "two lines", "as_released false"],
)
def test_the_keys_take_one_line_of_text_and_true(root, keys):
    (root / "models.toml").write_text(GGUF_TINY + keys, encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_models(root)
    assert str(refused.value) == (
        f"{root / 'models.toml'} [tiny]: quantization must be one line of text, such as "
        '"Q4_0", and as_released can only be true.'
    )


# --- /profiles' rows, the picker and /profiles in a terminal chat ---


def test_a_quantized_model_is_flagged_where_a_profile_is_chosen(client):
    with client(QUANTIZED) as c:
        row = rows_of(c)["text"]
        fragment = get_view(c, "picker")
    assert (row.get("quantization"), row.get("as_released")) == ("Q4_0", False)
    assert ">tiny · quantized (Q4_0)<" in fragment
    heading, line = fragment.index(">tiny · quantized (Q4_0)<"), fragment.index(f">{LINE}<")
    assert heading < line < fragment.index('data-profile="chat"')
    assert 'aria-label="tiny · quantized (Q4_0). ' + LINE + '"' in fragment
    text = format_profiles(command(c, "profiles").json()["result"])
    shared = "  All of these: llama.cpp, Q4_0, quantized, unless a line says otherwise"
    assert shared in text.splitlines() and LINE not in text  # the weights say it


def test_a_model_as_released_says_so_and_no_more(client):
    with client(AS_RELEASED) as c:
        row = rows_of(c)["text"]
        fragment = get_view(c, "picker")
    assert (row.get("quantization"), row.get("as_released")) == ("MXFP4", True)
    assert ">tiny · MXFP4, as released<" in fragment
    assert LINE not in fragment
    text = format_profiles(command(c, "profiles").json()["result"])
    shared = "  All of these: llama.cpp, MXFP4, as released, unless a line says otherwise"
    assert shared in text.splitlines() and LINE not in text


def test_a_model_without_the_keys_shows_no_flag(client):
    with client(None) as c:
        row = rows_of(c)["text"]
        fragment = get_view(c, "picker")
    assert (row.get("quantization", "absent"), row.get("as_released", "absent")) == (None, False)
    groups = re.findall(r'<div class="grp" aria-hidden="true">([^<]*)</div>', fragment)
    assert groups == ["tiny"]
    # The group's markup as it was before models.toml had the keys.
    group = (
        '<div role="group" aria-label="tiny">\n'
        '<div class="grp" aria-hidden="true">tiny</div>\n<button'
    )
    assert group in fragment
    assert LINE not in fragment and "quantized" not in fragment


# --- the record ---


@pytest.mark.parametrize(
    ("keys", "logged"),
    [
        (QUANTIZED, {"quantization": "Q4_0"}),
        (AS_RELEASED, {"quantization": "MXFP4", "as_released": True}),
        ("", {}),
    ],
    ids=["quantized", "as released", "neither"],
)
def test_a_call_logs_the_keys_its_model_entry_has(root, tiny_tokenizer, keys, logged):
    (root / "models.toml").write_text(GGUF_TINY + keys, encoding="utf-8")
    fake_fetch(root)
    backend = FakeBackend(tokenizer=tiny_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.new_conversation("text")
    record = session.say("Hello").record
    session.close()
    model = record["model"]
    assert {k: model[k] for k in ("quantization", "as_released") if k in model} == logged
