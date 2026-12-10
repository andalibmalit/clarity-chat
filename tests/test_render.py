from __future__ import annotations

import pytest

from clarity_chat.profiles import ConfigError, load_defaults, load_profile
from clarity_chat.render import bos_decision, build_prompt, render_text, tokenize
from tests.conftest import build_tokenizer


@pytest.fixture
def text_profile(root):
    return load_profile(root, "text", load_defaults(root))


def test_text_document_format(text_profile):
    turns = [("user", "Hello there"), ("assistant", " Hi! How can I help?"), ("user", "Two\nlines")]
    assert render_text(text_profile, turns) == (
        "A conversation.\n\n"
        "User: Hello there\n"
        "Assistant: Hi! How can I help?\n"
        "User: Two\nlines\n"
        "Assistant:"
    )


def test_text_document_ends_without_trailing_space(text_profile):
    assert render_text(text_profile, [("user", "hi")]).endswith("\nAssistant:")


def test_model_output_is_used_exactly_as_returned(text_profile):
    doc = render_text(
        text_profile, [("user", "a"), ("assistant", "no leading space  "), ("user", "b")]
    )
    assert "Assistant:no leading space  \nUser: b\n" in doc


def test_priming_text_goes_after_the_header(root):
    (root / "profiles" / "p.toml").write_text(
        'backend = "llama.cpp"\nmodel = "tiny"\nmode = "text"\nuser_name = "U"\n'
        'assistant_name = "A"\nheader = "H\\n"\npriming = "U: x\\nA: y\\n"\n',
        encoding="utf-8",
    )
    profile = load_profile(root, "p", load_defaults(root))
    assert render_text(profile, [("user", "z")]) == "H\nU: x\nA: y\nU: z\nA:"


def test_tokens_are_ids_of_the_exact_text(text_profile, tiny_tokenizer):
    prompt = build_prompt(tiny_tokenizer, text_profile, [("user", "héllo ✓")])
    assert tiny_tokenizer.decode(prompt.ids) == prompt.text
    assert prompt.bos["prepended"] is False


def test_bos_prepended_when_the_tokenizer_config_says_so(text_profile, bos_tokenizer):
    prompt = build_prompt(bos_tokenizer, text_profile, [("user", "hi")])
    assert prompt.bos["add"] is True
    assert prompt.bos["prepended"] is True
    assert prompt.bos["reason"] == "tokenizer_config.json add_bos_token"
    assert prompt.ids[0] == bos_tokenizer.bos[1]
    assert prompt.ids[1:] == bos_tokenizer.encode(prompt.text)
    assert bos_tokenizer.decode(prompt.ids) == "<s>" + prompt.text  # what the server should echo


def test_bos_not_doubled_when_the_text_starts_with_it(bos_tokenizer):
    ids, decision = tokenize(bos_tokenizer, "<s>hello", "text")
    assert decision["text_starts_with_bos"] is True
    assert decision["prepended"] is False
    assert ids.count(bos_tokenizer.bos[1]) == 1


def test_no_bos_key_falls_back_to_what_the_tokenizer_does(tmp_path):
    tok = build_tokenizer(tmp_path, None, True)
    decision = bos_decision(tok, "text")
    assert decision["add"] is True
    assert "tokenizer's behavior" in decision["reason"]


@pytest.mark.parametrize(
    ("config_add", "adds", "said"),
    [
        (True, False, "add_bos_token = true, but the tokenizer doesn't add BOS."),
        (False, True, "add_bos_token = false, but the tokenizer adds BOS."),
    ],
)
def test_config_and_tokenizer_disagreeing_is_an_error(tmp_path, config_add, adds, said):
    """The value is written as the tokenizer's config file writes it."""
    tok = build_tokenizer(tmp_path, config_add, adds)
    with pytest.raises(ConfigError, match="Can't decide BOS") as refused:
        bos_decision(tok, "text")
    assert str(refused.value) == (
        f"Tokenizer {tmp_path.as_posix()}: tokenizer_config.json says {said} "
        "Can't decide BOS handling safely."
    )


def test_a_refusal_names_a_tokenizer_from_the_hub_by_repo_and_commit(tmp_path):
    """Every tokenizer a user loads comes from the Hugging Face cache, so a refusal names it
    as the cache refusal does: repo@ and the commit's first 12 characters."""
    tok = build_tokenizer(tmp_path, True, False)
    tok.source = {"repo": "made-up/model", "revision": "0123456789abcdef" * 2 + "01234567"}
    with pytest.raises(ConfigError) as refused:
        bos_decision(tok, "text")
    assert str(refused.value) == (
        "Tokenizer made-up/model@0123456789ab: tokenizer_config.json says add_bos_token = true, "
        "but the tokenizer doesn't add BOS. Can't decide BOS handling safely."
    )


def test_a_tokenizer_from_the_hub_is_named_by_repo_and_commit(monkeypatch):
    """A refusal names the tokenizer as the cache refusal does: repo@ and 12 characters of
    the commit. This one says add_bos_token but has no BOS token to add."""
    from types import SimpleNamespace

    from clarity_chat.render import Tokenizer

    monkeypatch.setattr(Tokenizer, "probe_adds_bos", lambda self: True)
    tok = Tokenizer(
        tok=SimpleNamespace(bos_token=None, bos_token_id=None),
        source={"repo": "made-up/model", "revision": "0123456789abcdef" * 2 + "01234567"},
        config={"add_bos_token": True},
    )
    with pytest.raises(ConfigError) as refused:
        bos_decision(tok, "text")
    assert str(refused.value) == (
        "Tokenizer made-up/model@0123456789ab: add_bos_token is set, but no BOS token."
    )


def test_a_template_that_returns_no_text_is_refused(monkeypatch, text_profile, chat_tokenizer):
    from clarity_chat import render

    monkeypatch.setattr(render, "render_template", lambda *args, **kwargs: None)
    with pytest.raises(ConfigError) as refused:
        render.render_chat(chat_tokenizer, text_profile, [("user", "hi")])
    assert str(refused.value) == "Profile text: the chat template didn't return text."


def test_a_tokenizer_not_in_the_cache_is_refused(monkeypatch):
    import huggingface_hub

    from clarity_chat.render import Tokenizer

    def missing(*args, **kwargs):
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    with pytest.raises(ConfigError) as refused:
        Tokenizer.from_hub("test/made-up", "a" * 40)
    assert str(refused.value).startswith(
        "Tokenizer test/made-up@aaaaaaaaaaaa isn't in the Hugging Face cache (not cached)."
    )


def test_chat_mode_never_prepends_bos(bos_tokenizer):
    ids, decision = tokenize(bos_tokenizer, "hi", "chat")
    assert decision["prepended"] is False
    assert ids == bos_tokenizer.encode("hi")
