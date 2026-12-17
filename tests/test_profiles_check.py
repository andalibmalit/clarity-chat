"""`/profiles check NAME`: what a saved profile sends before your first message, read from
its chat template by rendering with placeholders, never from a list of models. The facts
pinned here are each fixture template's own text, what it writes before your message and
what opens the reply."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

import clarity_chat.render as render
from clarity_chat.cli import ChatLoop
from clarity_chat.commands import COMMANDS, Commands
from clarity_chat.profiles import ConfigError, Profile, Setting, load_defaults, load_profile
from clarity_chat.render import Tokenizer, render_chat
from tests.conftest import FIXTURES, GEMMA_MARKERS, HARMONY_MARKERS, REPO, build_tokenizer
from tests.fakes import FakeBackend
from tests.test_pairs_command import quiet, tree
from tests.test_spans import SMOLLM2_TEMPLATE

CHATML = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
FIELDS = ("mode", "line", "pieces", "template_text", "bos", "flags", "unavailable")
# Looked up, so ty sees no missing name while render.py has none: each test then fails on
# its own assertion, against a result with no pieces.
first_prompt: Any = getattr(
    render, "first_prompt", lambda *_: {**dict.fromkeys(FIELDS), "pieces": []}
)

NOT_HERE = "The chat template isn't on this computer yet, so Clarity can't show what it writes."
ROLES = " The roles are the chat template's."


def fixture(name: str) -> str:
    return (FIXTURES / name / "chat_template.jinja").read_text(encoding="utf-8")


GPT_OSS_OWN = (
    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-03\n\nReasoning: medium\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)
OLMO_INSTRUCT_OWN = (
    "<|im_start|>system\nYou are a helpful function-calling AI assistant. You do not "
    "currently have access to any functions. <functions></functions>"
)
OLMO_THINK_OWN = (
    "<|im_start|>system\nYou are OLMo, a helpful function-calling AI assistant built by Ai2. "
    "Your date cutoff is November 2024, and your model weights are available at "
    "https://huggingface.co/allenai. You do not currently have access to any functions. "
    "<functions></functions>"
)
SMOL_OWN = (
    "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
)
CHATML_BEFORE = "<|im_end|>\n<|im_start|>user\n"
# profile -> the template's own text, what it writes before your message, what opens the reply
FACTS = {
    "gemma-4-e4b": ("", "<|turn>user\n", "<|turn>model\n"),
    "gemma-4-e4b-think": ("<|turn>system\n<|think|>\n", "<turn|>\n<|turn>user\n", "<|turn>model\n"),
    "gpt-oss-20b": (GPT_OSS_OWN, "<|end|><|start|>user<|message|>", "<|start|>assistant"),
    "olmo-3-7b-chat": (OLMO_INSTRUCT_OWN, CHATML_BEFORE, "<|im_start|>assistant\n"),
    "olmo-3-7b-think": (OLMO_THINK_OWN, CHATML_BEFORE, "<|im_start|>assistant\n<think>"),
    "qwen3-8b": ("", "<|im_start|>user\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    "qwen3-8b-think": ("", "<|im_start|>user\n", "<|im_start|>assistant\n"),
    "smol-chat": (SMOL_OWN, CHATML_BEFORE, "<|im_start|>assistant\n"),
}
BUILT = {  # profile -> its model's template, markers and end token, on a made-up tokenizer
    "gemma-4-e4b": (fixture("gemma-4-e4b"), GEMMA_MARKERS, "<turn|>"),
    "gemma-4-e4b-think": (fixture("gemma-4-e4b"), GEMMA_MARKERS, "<turn|>"),
    "gpt-oss-20b": (fixture("gpt-oss-20b"), HARMONY_MARKERS, "<|return|>"),
    "olmo-3-7b-think": (fixture("olmo3-think"), CHATML, "<|endoftext|>"),
    "qwen3-8b": (fixture("qwen3-8b"), CHATML, "<|im_end|>"),
    "qwen3-8b-think": (fixture("qwen3-8b"), CHATML, "<|im_end|>"),
    "smol-chat": (SMOLLM2_TEMPLATE, CHATML, "<|im_end|>"),
}


@pytest.fixture(scope="module")
def tokenizers(tmp_path_factory, olmo_tokenizer) -> dict[str, Tokenizer]:
    """Each FACTS profile's tokenizer: OLMo 3 Instruct's real one, else a made-up one."""
    out = {"olmo-3-7b-chat": olmo_tokenizer}
    for name, (template, markers, end) in BUILT.items():
        folder = tmp_path_factory.mktemp(name)
        out[name] = build_tokenizer(folder, None, False, template, markers, end)
    return out


def shipped(name: str, **changes: Any) -> Profile:
    return dataclasses.replace(load_profile(REPO, name, load_defaults(REPO)), **changes)


def with_prefill(profile: Profile, prefill: str) -> Profile:
    settings = {**profile.settings, "prefill": Setting(prefill, "profile")}
    return dataclasses.replace(profile, settings=settings)


def joined(result: dict[str, Any]) -> str:
    return "".join(piece["text"] for piece in result["pieces"])


def kinds(result: dict[str, Any]) -> list[str]:
    return [piece["kind"] for piece in result["pieces"]]


# --- the first prompt, from each fixture template ---------------------------------------------


@pytest.mark.parametrize("name", sorted(FACTS))
def test_the_template_s_own_text_and_its_pieces_match_the_facts(tokenizers, name):
    own, before, opening = FACTS[name]
    tokenizer = tokenizers[name]
    result = first_prompt(shipped(name), tokenizer, tokenizer)
    assert result["unavailable"] is None
    assert result["template_text"] == own
    assert kinds(result) == ["template", "message", "template", "reply"]
    head, message, after, reply = result["pieces"]
    assert message["text"] == "" and reply["text"] == ""
    # The template's own text, then what comes before your message; a start token may lead.
    assert head["text"].endswith(own + before)
    assert head["text"][: -len(own + before)] in ("", tokenizer.tok.bos_token)
    assert after["text"].endswith(opening)
    assert joined(result) == render_chat(tokenizer, shipped(name), [("user", "")])


@pytest.mark.parametrize("name", sorted(FACTS))
def test_the_plain_line_says_whether_the_template_writes_a_system_message(tokenizers, name):
    tokenizer = tokenizers[name]
    line = first_prompt(shipped(name), tokenizer, tokenizer)["line"]
    if FACTS[name][0]:
        assert line == "No system message of yours. The chat template writes its own." + ROLES
    else:
        assert line == "No system message." + ROLES


def test_a_system_message_is_a_system_piece_between_template_pieces(tokenizers):
    tokenizer = tokenizers["smol-chat"]
    result = first_prompt(shipped("smol-chat", system="Be brief."), tokenizer, tokenizer)
    assert kinds(result) == ["template", "system", "template", "message", "template", "reply"]
    assert result["pieces"][1] == {"text": "Be brief.", "kind": "system"}
    assert result["template_text"] == ""
    assert result["line"] == "Your system message, as the chat template places it." + ROLES


def test_olmo_think_adds_its_functions_sentence_after_yours(tokenizers):
    tokenizer = tokenizers["olmo-3-7b-think"]
    result = first_prompt(shipped("olmo-3-7b-think", system="Be brief."), tokenizer, tokenizer)
    assert kinds(result)[:3] == ["template", "system", "template"]
    assert result["pieces"][1] == {"text": "Be brief.", "kind": "system"}
    assert result["pieces"][2]["kind"] == "template"
    assert result["pieces"][2]["text"].startswith(
        " You do not currently have access to any functions. <functions></functions>"
    )


@pytest.mark.parametrize(
    ("system", "text", "line"),
    [
        (
            " Be brief. ",
            "Be brief.",
            "Your system message, as the chat template places it. "
            "The template drops its outer spaces.",
        ),
        (" ", "", "Your system message is only spaces, and the chat template drops them."),
    ],
)
def test_gemma_trims_a_system_message_s_outer_spaces(tokenizers, system, text, line):
    tokenizer = tokenizers["gemma-4-e4b"]
    result = first_prompt(shipped("gemma-4-e4b", system=system), tokenizer, tokenizer)
    pieces = [p for p in result["pieces"] if p["kind"] == "system"]
    assert pieces == [{"text": text, "kind": "system", "trimmed": True}]
    assert result["line"] == line + ROLES


def test_a_system_message_of_one_space_stays_where_the_template_keeps_it(tokenizers):
    tokenizer = tokenizers["qwen3-8b"]
    result = first_prompt(shipped("qwen3-8b", system=" "), tokenizer, tokenizer)
    assert [p for p in result["pieces"] if p["kind"] == "system"] == [
        {"text": " ", "kind": "system"}
    ]
    assert result["line"] == "Your system message, as the chat template places it." + ROLES


def test_a_prefill_follows_the_reply_s_opening(tokenizers):
    tokenizer = tokenizers["qwen3-8b"]
    profile = with_prefill(shipped("qwen3-8b"), "Sure,")
    result = first_prompt(profile, tokenizer, tokenizer)
    assert kinds(result) == ["template", "message", "template", "prefill", "reply"]
    assert result["pieces"][2]["text"].endswith(FACTS["qwen3-8b"][2])
    assert result["pieces"][3] == {"text": "Sure,", "kind": "prefill"}


def test_priming_messages_are_priming_pieces(root, chat_tokenizer):
    path = root / "profiles" / "primed.toml"
    path.write_text(
        'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\n'
        'priming = [{ role = "user", content = "Hi." }, '
        '{ role = "assistant", content = "Hello." }]\n',
        encoding="utf-8",
    )
    profile = load_profile(root, "primed", load_defaults(root))
    result = first_prompt(profile, chat_tokenizer, chat_tokenizer)
    assert [(p["kind"], p["text"]) for p in result["pieces"]] == [
        ("template", "<user>"),
        ("priming", "Hi."),
        ("template", "</s><assistant>"),
        ("priming", "Hello."),
        ("template", "</s><user>"),
        ("message", ""),
        ("template", "</s><assistant>"),
        ("reply", ""),
    ]


def test_the_start_token_is_read_from_the_prompt_s_ids(root, chat_tokenizer, tmp_path):
    profile = load_profile(root, "chat", load_defaults(root))
    assert first_prompt(profile, chat_tokenizer, chat_tokenizer)["bos"] is False
    writes_bos = build_tokenizer(tmp_path, True, True, "{{ bos_token }}" + TOY)
    assert first_prompt(profile, writes_bos, writes_bos)["bos"] is True


TOY = (
    "{% for m in messages %}<{{ m.role }}>{{ m.content }}</s>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


def test_text_the_tokenizer_reads_as_one_token_is_flagged(root, chat_tokenizer):
    profile = dataclasses.replace(
        load_profile(root, "chat", load_defaults(root)), system="Stop at </s> now."
    )
    result = first_prompt(profile, chat_tokenizer, chat_tokenizer)
    assert result["flags"] == [{"in": "system", "tokens": ["</s>"]}]


def test_a_template_that_reorders_messages_gives_its_reason_and_no_pieces(root, tmp_path):
    reverses = "{% for m in messages|reverse %}{{ m.content }}|{% endfor %}"
    tokenizer = build_tokenizer(tmp_path, None, False, reverses)
    profile = load_profile(root, "chat", load_defaults(root))
    result = first_prompt(profile, tokenizer, tokenizer)
    assert result["unavailable"] == (
        "Clarity can't show this profile's first prompt: the chat template changes, leaves "
        "out, repeats or reorders message 2."
    )
    assert result["pieces"] == []
    assert result["line"] is None


def test_a_template_that_writes_the_date_with_no_template_date_gives_the_start_s_sentence(
    tokenizers,
):
    tokenizer = tokenizers["gpt-oss-20b"]
    result = first_prompt(shipped("gpt-oss-20b", date=None), tokenizer, tokenizer)
    assert result["unavailable"] == render.undated("gpt-oss-20b")
    assert result["pieces"] == []


def test_a_tokenizer_with_no_chat_template_gives_the_start_s_sentence(root, tiny_tokenizer):
    profile = load_profile(root, "chat", load_defaults(root))
    result = first_prompt(profile, tiny_tokenizer, tiny_tokenizer)
    assert result["unavailable"] is not None
    assert result["unavailable"].startswith("Profile chat: ")
    assert result["unavailable"].endswith(
        "has no chat template. Set template_repo to a repo that has one."
    )
    assert result["pieces"] == []


def test_a_template_not_on_this_computer_still_shows_the_profile_s_system_message(root):
    profile = load_profile(root, "chat", load_defaults(root))
    result = first_prompt(profile, None, None)
    assert result["unavailable"] == NOT_HERE
    assert result["pieces"] == [{"text": "Be brief.", "kind": "system"}]
    assert result["bos"] is None and result["flags"] is None and result["line"] is None


# --- transcript and continuation ---------------------------------------------------------------


def test_a_transcript_s_names_and_line_ends_are_the_profile_s(root, tiny_tokenizer):
    profile = load_profile(root, "text", load_defaults(root))
    result = first_prompt(profile, tiny_tokenizer, tiny_tokenizer)
    assert result["pieces"] == [
        {"text": "A conversation.\n\n", "kind": "header"},
        {"text": "User: ", "kind": "profile"},
        {"text": "", "kind": "message"},
        {"text": "\n", "kind": "profile"},
        {"text": "Assistant:", "kind": "profile"},
        {"text": "", "kind": "reply"},
    ]
    assert result["line"] == (
        'A transcript. Your lines start "User:" and the model\'s start "Assistant:".'
    )
    assert result["template_text"] is None and result["unavailable"] is None
    assert result["bos"] is False


def test_a_transcript_shows_at_once_when_the_tokenizer_isn_t_here(root):
    profile = load_profile(root, "text", load_defaults(root))
    result = first_prompt(profile, None, None)
    assert result["unavailable"] is None
    assert result["pieces"][:1] == [{"text": "A conversation.\n\n", "kind": "header"}]
    assert result["bos"] is None and result["flags"] is None


CONTINUATION = 'backend = "llama.cpp"\nmodel = "tiny"\nmode = "continuation"\n'


def continuation(root: Path, priming: str = "") -> Profile:
    text = CONTINUATION + (f"priming = {priming!r}\n" if priming else "")
    (root / "profiles" / "doc.toml").write_text(text, encoding="utf-8")
    return load_profile(root, "doc", load_defaults(root))


def test_a_continuation_is_its_priming_then_the_message_and_nothing_else(root, tiny_tokenizer):
    result = first_prompt(continuation(root, "Once upon a time"), tiny_tokenizer, tiny_tokenizer)
    assert result["pieces"] == [
        {"text": "Once upon a time", "kind": "priming"},
        {"text": "", "kind": "message"},
    ]
    assert result["line"] == "The document alone. Nothing is added to what you type."
    assert result["bos"] is False


def test_a_continuation_line_names_the_start_token_the_tokenizer_adds(root, bos_tokenizer):
    result = first_prompt(continuation(root), bos_tokenizer, bos_tokenizer)
    assert result["pieces"] == [{"text": "", "kind": "message"}]
    assert result["line"] == "The document alone: what you type, after a start token (BOS)."
    assert result["bos"] is True


def test_a_continuation_line_says_the_start_token_isn_t_known_yet(root):
    result = first_prompt(continuation(root), None, None)
    assert result["line"] == (
        "The document alone. Whether a start token comes first isn't known until the model "
        "is fetched."
    )
    assert result["bos"] is None and result["unavailable"] is None


# --- the command -------------------------------------------------------------------------------


def commands(root: Path, tokenizer: Any = None) -> Commands:
    """Commands on a session whose tokenizers come from `tokenizer`, or, with none, from the
    Hugging Face cache, where the test model isn't."""
    from clarity_chat.session import Session

    backend = FakeBackend(["Hello."], tokenizer=tokenizer)
    if tokenizer is None:
        return Commands(Session(root, backend=backend))
    return Commands(Session(root, backend=backend, tokenizer_loader=lambda r, v: tokenizer))


def check(c: Commands, args: str) -> dict[str, Any]:
    result = c.run("profiles", f"check {args}", quiet)
    assert {"profile", "toml", "problem", "chat_template", "first_prompt"} <= result.keys()
    return result


def test_the_result_has_the_row_the_file_and_the_first_prompt(root, chat_tokenizer):
    result = check(commands(root, chat_tokenizer), "chat")
    assert result["profile"]["name"] == "chat"
    assert result["profile"]["mode"] == "chat"
    assert result["toml"] == (root / "profiles" / "chat.toml").read_text(encoding="utf-8")
    assert result["problem"] is None
    assert result["chat_template"] is True
    assert result["first_prompt"]["pieces"][1] == {"text": "Be brief.", "kind": "system"}


def test_chat_template_is_false_for_a_tokenizer_without_one(root, tiny_tokenizer):
    for name in ("chat", "text"):
        assert check(commands(root, tiny_tokenizer), name)["chat_template"] is False


def test_chat_template_is_true_for_a_transcript_whose_tokenizer_has_one(root, chat_tokenizer):
    assert check(commands(root, chat_tokenizer), "text")["chat_template"] is True


def test_a_tokenizer_not_in_the_cache_gives_null_and_keeps_the_system_message(root):
    result = check(commands(root), "chat")
    assert result["chat_template"] is None
    assert result["first_prompt"]["unavailable"] == NOT_HERE
    assert result["first_prompt"]["pieces"] == [{"text": "Be brief.", "kind": "system"}]


def test_a_profile_that_doesn_t_load_gives_its_problem(root, chat_tokenizer):
    (root / "profiles" / "broken.toml").write_text("not = [toml", encoding="utf-8")
    result = check(commands(root, chat_tokenizer), "broken")
    assert result["problem"] is not None and result["problem"] == result["profile"]["error"]
    assert result["first_prompt"] is None and result["chat_template"] is None
    assert result["toml"] == "not = [toml"


@pytest.mark.parametrize(
    ("args", "refusal"),
    [
        ("nope", "Profile 'nope' not found in profiles/ or local/profiles/."),
        (
            "../chat",
            "/profiles check takes a profile name from profiles/ or local/profiles/, not a path.",
        ),
        ("", "Usage: /profiles [check NAME]"),
        ("chat text", "Usage: /profiles [check NAME]"),
    ],
)
def test_the_command_s_refusals(root, chat_tokenizer, args, refusal):
    with pytest.raises(ConfigError) as e:
        check(commands(root, chat_tokenizer), args)
    assert str(e.value) == refusal


def test_other_words_after_profiles_are_refused(root, chat_tokenizer):
    with pytest.raises(ConfigError) as e:
        commands(root, chat_tokenizer).run("profiles", "chat", quiet)
    assert str(e.value) == "Usage: /profiles [check NAME]"


def test_it_changes_no_chat_model_or_file_and_runs_during_a_reply(fetched_root, chat_tokenizer):
    root = fetched_root
    assert COMMANDS["profiles"].during_reply is True
    backend = FakeBackend(["Hello."], tokenizer=chat_tokenizer)
    from clarity_chat.session import Session

    c = Commands(Session(root, backend=backend, tokenizer_loader=lambda r, v: chat_tokenizer))
    c.run("profile", "chat", quiet)
    c.run("say", "Hi.", quiet)
    chat = c.session.conversation
    assert chat is not None
    before = (chat.head, dict(chat.turns), list(backend.started), tree(root))
    for name in ("chat", "text"):
        check(c, name)
    assert c.session.conversation is chat
    assert (chat.head, dict(chat.turns), list(backend.started), tree(root)) == before


# --- the terminal ------------------------------------------------------------------------------


def terminal(c: Commands, line: str) -> str:
    output: list[str] = []
    loop = ChatLoop(c.session, "chat", read=lambda default: "", write=output.append)
    loop.handle(line)
    return "".join(output)


def test_the_terminal_prints_the_line_then_the_first_prompt(root, chat_tokenizer):
    out = terminal(commands(root, chat_tokenizer), "/profiles check chat")
    assert out == (
        "Your system message, as the chat template places it. The roles are the chat "
        "template's.\n"
        "--- first prompt; no start token (BOS) ---\n"
        "<system>Be brief.</s><user>[your first message]</s><assistant>[the reply]\n"
    )


def test_the_terminal_prints_why_it_can_t_show_the_first_prompt(root):
    out = terminal(commands(root), "/profiles check chat")
    assert out == f"{NOT_HERE}\n--- your system message ---\nBe brief.\n"


def test_the_terminal_flags_text_read_as_one_token(root, chat_tokenizer):
    path = root / "profiles" / "flagged.toml"
    path.write_text(
        'backend = "llama.cpp"\nmodel = "tiny"\nmode = "chat"\nsystem = "Stop at </s> now."\n',
        encoding="utf-8",
    )
    out = terminal(commands(root, chat_tokenizer), "/profiles check flagged")
    assert out.endswith("! text read as a single token (system): </s>\n")


def test_help_names_the_check_form(root, chat_tokenizer):
    lines = {
        cmd["usage"]: cmd["help"]
        for cmd in commands(root, chat_tokenizer).run("help", "", quiet)["commands"]
    }
    assert "/profiles [check NAME]" in lines
