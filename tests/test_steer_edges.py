"""Steering's make and draft steps at their edges: links in local/, unexpected errors, stops,
cut drafts, names refused first, and the sentences each says. The pairs, descriptions and
replies are made up."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from clarity_chat import maker
from clarity_chat.backends import BackendError
from clarity_chat.commands import Commands
from clarity_chat.profiles import ConfigError
from tests import test_steer_command, test_vector_make, test_vector_make_command
from tests.test_pairs_command import LIST, symlink
from tests.test_pairs_command import commands as pairs_commands
from tests.test_pairs_command import terminal as pairs_terminal
from tests.test_steer_command import (
    DESCRIPTION,
    DRAFT,
    PAIRS_FILE,
    chain,
    click,
    listing,
    nothing_made,
    refused,
)
from tests.test_vector_make_command import (
    READING,
    chat_state,
    mixed,
    no_vector,
    quiet,
)

# The fixtures: the tiny Llama's project, with a pairs file (scratch) or a drafter (steering).
project = test_vector_make.project
scratch = test_vector_make_command.scratch
steering = test_steer_command.steering

LINKED = "local/vectors is a link or isn't a folder, so Clarity doesn't write there."
OUT_OF_MEMORY = "MPS backend out of memory, made up"
NOT_KEPT = (
    "Not kept: note.txt, waiting for your next message. An attachment is logged only with the "
    "message it's sent with."
)


def link_vectors(root: Path) -> None:
    """local/vectors is a link to a folder elsewhere in the project."""
    (root / "elsewhere").mkdir()
    (root / "local").mkdir(exist_ok=True)
    symlink(root / "local" / "vectors", root / "elsewhere")


def maker_loaded(c: Commands) -> bool:
    """Whether a Transformers model is loaded: none is before the first make starts one."""
    backend = c.session.backends.get(("transformers", "cpu"))
    return backend is not None and backend.model is not None  # ty: ignore[unresolved-attribute]


def failed(c: Commands, command: str, args: str, emit: Any = quiet) -> Exception:
    """What a command raised, of any type, so a crash fails on the test's own assertion."""
    with pytest.raises(Exception) as e:
        c.run(command, args, emit)
    return e.value


# --- local/vectors is checked for a link, as local/pairs and local/profiles are --


def test_vector_make_refuses_a_link_at_local_vectors_before_the_model_starts(
    scratch, chat_tokenizer
):
    link_vectors(scratch)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before = chat_state(c, server)
        error = failed(c, "vector", "make brief hf-chat")
        assert str(error) == LINKED
        assert chat_state(c, server) == before and not maker_loaded(c)
    finally:
        c.session.close()
    assert list((scratch / "elsewhere").iterdir()) == []


def test_steer_refuses_a_link_at_local_vectors_before_the_draft(steering, chat_tokenizer):
    link_vectors(steering)
    c, server = chain(steering, chat_tokenizer, DRAFT)
    before = listing(steering)
    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}") == LINKED
        assert server.calls == [] and server.started == []
    finally:
        c.session.close()
    assert listing(steering) == before


# --- An unexpected error at the start or the read is said, and restored ----------------------


BROKEN = "made-up: a module Transformers loads is missing"


@pytest.mark.parametrize("where", ["import", "end tokens", "load"])
def test_a_transformers_that_won_t_import_refuses_the_start_and_keeps_the_chat(
    scratch, chat_tokenizer, monkeypatch, where
):
    """An interrupted install can leave a Transformers whose own import, or a module its load
    imports, fails with an ImportError. The load includes reading the model's end tokens, which
    loads the tokenizer when generation_config.json lists none. The start is refused with the
    error, and the chat's model starts again."""
    import builtins

    from clarity_chat.backends import transformers_hf

    if where == "import":
        real = builtins.__import__

        def importing(name, globals=None, *args, **kwargs):
            if (globals or {}).get("__name__") == transformers_hf.__name__ and (
                name == "transformers" or name.startswith("transformers.")
            ):
                raise ImportError(BROKEN)
            return real(name, globals, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", importing)
    else:

        def loading(*args, **kwargs):
            raise ImportError(BROKEN)

        name = "end_tokens" if where == "end tokens" else "from_pretrained"
        monkeypatch.setattr(transformers_hf, name, loading)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        error = failed(c, "profile", "hf-chat")
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"tiny didn't start (ImportError: {BROKEN})."
        assert c.session.conversation is chat
        assert c.session.backend is server and server.started == ["tiny", "tiny"]
        assert c.run("say", "Why?", quiet)["call"]["output_text"] == "Hello again."
    finally:
        c.session.close()


@pytest.mark.parametrize("command", ["vector make brief hf-chat", "profile hf-chat"])
def test_an_unexpected_start_error_brings_the_chats_model_back(
    scratch, chat_tokenizer, monkeypatch, command
):
    """MPS running out of memory while the weights load is a RuntimeError, not a
    BackendError: it's wrapped as one, and the chat's model starts again."""
    from clarity_chat.backends import transformers_hf

    def fails(self, *args, **kwargs):
        raise RuntimeError(OUT_OF_MEMORY)

    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
        name, _, args = command.partition(" ")
        error = failed(c, name, args)
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"tiny didn't start (RuntimeError: {OUT_OF_MEMORY})."
        assert c.session.conversation is chat
        assert c.session.backend is server and server.started == ["tiny", "tiny"]
        assert c.run("state", "", quiet)["model"] == "ready"
        assert c.run("say", "Why?", quiet)["call"]["output_text"] == "Hello again."
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_an_unexpected_start_error_in_a_replay_keeps_the_chat_and_isnt_tried_again(
    scratch, chat_tokenizer, monkeypatch
):
    """A replay in a chat on Transformers starts the chat's own model. When that start fails
    unexpectedly, the error is wrapped as for any start, and the chat stays. The start that
    failed was the chat's own, so it isn't tried again."""
    from clarity_chat.backends import transformers_hf

    starts = []

    def fails(self, *args, **kwargs):
        starts.append(args)
        raise RuntimeError(OUT_OF_MEMORY)

    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "hf-chat", quiet)
        c.run("say", "Hi.", quiet)
        chat = c.session.conversation
        monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
        error = failed(c, "replay", "")
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"tiny didn't start (RuntimeError: {OUT_OF_MEMORY})."
        assert c.session.conversation is chat
        assert len(starts) == 1
        assert c.run("state", "", quiet)["model"] == "ready"
    finally:
        c.session.close()


def test_an_unexpected_read_error_is_said_and_frees_the_model(scratch, chat_tokenizer, monkeypatch):
    def fails(*args, **kwargs):
        raise RuntimeError(OUT_OF_MEMORY)

    monkeypatch.setattr(maker, "read_blocks", fails)
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        error = failed(c, "vector", "make brief hf-chat")
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == f"Reading the prompts failed (RuntimeError: {OUT_OF_MEMORY})."
        assert c.session.conversation is None and not maker_loaded(c)
        assert c.run("state", "", quiet)["model"] == "none"
    finally:
        c.session.close()
    assert no_vector(scratch)


# --- A stop before the make's model starts -----------------------------------------------------


def test_a_stop_before_the_makes_model_starts_keeps_the_chat(scratch, chat_tokenizer):
    c, server = mixed(scratch, chat_tokenizer)

    def emit(event: dict[str, Any]) -> None:
        if event["event"] == "notice" and event["text"] == READING:
            assert c.run("cancel", "", quiet) == {"cancelled": True, "command": "vector"}

    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        before = chat_state(c, server)
        assert str(failed(c, "vector", "make brief hf-chat", emit)) == (
            "Stopped: no vector was written."
        )
        assert c.session.conversation is before[0]
        assert chat_state(c, server) == before and not maker_loaded(c)
    finally:
        c.session.close()
    assert no_vector(scratch)


def test_a_stop_at_the_check_step_keeps_the_draft_chat_and_saves_the_pairs(
    steering, chat_tokenizer
):
    """The one check before the make's model starts: the check and the save don't stop, so
    the pairs are saved, as a stop in the make says."""
    c, server = chain(steering, chat_tokenizer, DRAFT)
    stopped: list[dict[str, Any]] = []

    def emit(event: dict[str, Any]) -> None:
        if event == {"event": "steer", "step": "check"}:
            stopped.append(c.run("cancel", "", quiet))

    try:
        assert refused(c, f"brief drafter chat\n{DESCRIPTION}", emit) == (
            f"Stopped: no vector was written. The pairs are saved as {PAIRS_FILE}."
        )
        assert stopped == [{"cancelled": True, "command": "steer"}]
        chat = c.session.conversation
        assert chat is not None and chat.profile.name == "drafter"
        assert c.run("state", "", quiet)["model"] == "ready"
        assert server.started == ["tiny"]
    finally:
        c.session.close()
    assert (steering / PAIRS_FILE).read_text("utf-8") == DRAFT
    assert not nothing_made(steering)  # the pairs, and nothing else
    assert no_vector(steering)


# --- The draft step names the attachments it drops -------------------------------------------


def test_the_draft_step_names_the_attachments_it_drops(steering, chat_tokenizer, tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("A made-up note about kettles.\n", encoding="utf-8")
    c, _ = chain(steering, chat_tokenizer, DRAFT)
    events: list[dict[str, Any]] = []
    try:
        c.run("profile", "chat", quiet)
        c.run("attach", str(note), quiet)
        click(c, f"brief drafter chat\n{DESCRIPTION}", events.append)
    finally:
        c.session.close()
    notices = [e["text"] for e in events if e["event"] == "notice"]
    assert NOT_KEPT in notices
    assert notices.index(NOT_KEPT) < notices.index(f"Saved {PAIRS_FILE}.")


# --- A draft that didn't end at the model's own end isn't read as whole ----------------------

CONTEXT_FULL = (
    "The draft filled the drafter's context before it ended, so it can't be a whole file. "
    "Draft again, or choose a drafter with a larger ctx_size."
)
STOP_WORD = (
    "The draft stopped at a stop word, not at the model's own end, so it may not be a whole "
    "file. Draft again, or choose a drafter with no stop words."
)
NO_END = (
    "The draft stopped without the model's own end (stop type none), so it may not be a "
    "whole file. Draft again."
)


@pytest.mark.parametrize(
    ("stop_type", "flags", "said"),
    [
        ("limit", ["context_full"], CONTEXT_FULL),
        ("eos", ["context_full"], CONTEXT_FULL),
        ("word", [], STOP_WORD),
        ("none", [], NO_END),
    ],
)
def test_a_draft_that_didnt_end_on_its_own_is_refused_as_cut(stop_type, flags, said):
    with pytest.raises(ConfigError) as e:
        maker.check_draft(DRAFT, stop_type, 1024, flags)
    assert str(e.value) == said


def test_a_draft_that_filled_the_context_says_so_in_the_click(steering, chat_tokenizer):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    server.result_flags = ["context_full"]  # as llama.cpp flags a truncated reply
    try:
        said = refused(c, f"brief drafter chat\n{DESCRIPTION}")
        assert said == f"The draft didn't pass the check, so nothing was made: {CONTEXT_FULL}"
    finally:
        c.session.close()
    assert nothing_made(steering)


def test_the_second_form_on_a_stopped_reply_says_it_didnt_end(steering, chat_tokenizer):
    """Nothing was stopped by this click, so it isn't a stop while drafting: the reply is read
    as any reply that didn't end at the model's own end."""
    c, server = chain(steering, chat_tokenizer, DRAFT)
    try:
        c.run("profile", "drafter", quiet)
        server.cancel_after = 40  # a Stop partway through the reply
        reply = c.run("say", "Write pairs.", quiet)
        assert reply["call"]["stop_type"] == "cancelled"
        server.cancel_after = None
        assert refused(c, "brief chat") == (
            "The draft didn't pass the check, so nothing was made: The draft stopped without "
            "the model's own end (stop type cancelled), so it may not be a whole file. Draft "
            "again."
        )
    finally:
        c.session.close()
    assert nothing_made(steering)


# --- A failed draft names no file, since none was written ------------------------------------


def test_a_failed_draft_names_the_draft_not_the_file(steering, chat_tokenizer):
    not_toml = 'description = "Made up."\nauthor = "a test", made up\n'
    c, _ = chain(steering, chat_tokenizer, not_toml)
    try:
        said = refused(c, f"brief drafter chat\n{DESCRIPTION}")
    finally:
        c.session.close()
    assert said.startswith(
        "The draft didn't pass the check, so nothing was made: the draft isn't a TOML file: "
    ), said
    assert PAIRS_FILE not in said
    assert nothing_made(steering)


# --- Names the make or the save refuse are refused first -------------------------------------

LONG = "b" * 220  # 233 bytes as LONG-hf-chat.gguf, past make's 218


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("save", "A pairs file can't be named save, the word that saves one."),
        (
            LONG,
            f"The vector's file name, {LONG}-hf-chat.gguf, is 233 bytes, and make takes at most "
            "218. It first writes the file under a name up to 37 bytes longer, and a file "
            "system takes 255 bytes. Rename the pairs file or the profile.",
        ),
    ],
    ids=["save", "too long"],
)
def test_a_name_the_save_or_the_make_refuses_is_refused_before_the_draft(
    steering, chat_tokenizer, name, said
):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    before = listing(steering)
    try:
        assert refused(c, f"{name} drafter chat\n{DESCRIPTION}") == said
        assert server.calls == [] and server.started == []
    finally:
        c.session.close()
    assert listing(steering) == before


# --- /pairs NAME followed by more text --------------------------------------------------------


@pytest.mark.parametrize("args", ["brief\nA line after the name.", "\nA line and no name."])
def test_pairs_with_text_after_the_first_line_gets_the_usage(scratch, chat_tokenizer, args):
    c = pairs_commands(scratch, chat_tokenizer)
    try:
        with pytest.raises(ConfigError) as e:
            c.run("pairs", args, quiet)
        assert str(e.value) == "Usage: /pairs [NAME [PROFILE]]"
    finally:
        c.session.close()


# --- A profile with CRLF line endings --------------------------------------------------------


def test_a_profile_with_crlf_line_endings_is_copied(tmp_path):
    from tests.test_steer_profile import copy, fields, load, loaded, shipped

    root = shipped(tmp_path)
    shipped_text = (root / "profiles" / "gemma-4-e4b.toml").read_text(encoding="utf-8")
    assert "[settings]" in shipped_text and "description =" in shipped_text
    folder = root / "local" / "profiles"
    folder.mkdir(parents=True)
    (folder / "crlf.toml").write_bytes(shipped_text.replace("\n", "\r\n").encode("utf-8"))
    target = load(root, "crlf")
    try:
        text = copy(root, "crlf", scale=1.5)
    except ConfigError as e:
        pytest.fail(f"the CRLF profile was refused: {e}")
    steered = loaded(root, "brief-crlf", text)
    assert steered.raw_settings == target.raw_settings | {"steering_scale": 1.5}
    assert steered.description == "Steered: made up."
    assert fields(steered) == fields(target)


# --- The refusal's lines and the done sentence, as the page needs them -----------------------

NOTE = "A made-up note on the weights."


def test_the_weights_sentence_has_its_own_key_and_the_terminal_says_it(
    steering, chat_tokenizer, monkeypatch
):
    test_steer_command.patch(monkeypatch, "weights_note", lambda maker, target: NOTE)
    c, _ = chain(steering, chat_tokenizer, DRAFT)
    try:
        result = click(c, f"brief drafter chat\n{test_steer_command.DESCRIPTION}", quiet)
    finally:
        c.session.close()
    assert result.get("weights_note") == NOTE
    assert NOTE not in result["warnings"]
    c, _ = chain(steering, chat_tokenizer, DRAFT)
    try:
        said = pairs_terminal(c, f"/steer again drafter chat\n{test_steer_command.DESCRIPTION}")
    finally:
        c.session.close()
    assert f"{NOTE}\n" in said and f"! {NOTE}" not in said


def test_gathered_returns_whats_missing_without_refusing(steering, chat_tokenizer, monkeypatch):
    from clarity_chat import steer
    from clarity_chat.profiles import load_profile

    test_steer_command.patch(monkeypatch, "torch_installed", lambda: False)
    c, _ = chain(steering, chat_tokenizer)
    try:
        defaults = c.session.defaults
        target = load_profile(steering, "chat", defaults)
        maker_profile = steer.maker_for(steering, target, defaults)
        try:
            found = steer.gathered(c, maker_profile, "drafter", target)
        except ConfigError as e:
            pytest.fail(f"gathered refused instead of returning its lines: {e}")
    finally:
        c.session.close()
    assert found.missing[0].startswith("Before the first click, this needs a one-time setup")
    assert found.missing[-1] == "Start Clarity again."


# --- Five sentences of the Checks, each with a test that fails -------------------------------


def test_pairs_with_a_profile_renders_with_that_profile_not_the_open_chats(scratch, chat_tokenizer):
    from tests.test_maker_render import HF_CHAT, profile

    priming = (
        'priming = [{ role = "user", content = "Hi." }, { role = "assistant", content = "Hi." }]'
    )
    long = HF_CHAT.replace('system = "Be brief."', 'system = "Be long."')
    profile(scratch, "hf-primed", extra=priming, text=long)
    (scratch / "local" / "pairs" / "short_2.toml").write_text(LIST, encoding="utf-8")
    alone = pairs_commands(scratch, chat_tokenizer)
    try:
        expected = alone.run("pairs", "short_2 hf-chat", quiet)["prompts"]
    finally:
        alone.session.close()
    c = pairs_commands(scratch, chat_tokenizer)
    try:
        c.run("profile", "hf-primed", quiet)
        assert c.session.conversation is not None
        assert c.run("pairs", "short_2 hf-chat", quiet)["prompts"] == expected
    finally:
        c.session.close()


def test_the_second_form_reads_the_file_when_a_reply_is_there_too(steering, chat_tokenizer):
    c, _ = chain(steering, chat_tokenizer, "Not a pairs file.")
    try:
        c.run("profile", "chat", quiet)
        c.run("say", "Hi.", quiet)
        (steering / PAIRS_FILE).parent.mkdir(parents=True, exist_ok=True)
        (steering / PAIRS_FILE).write_text(DRAFT, encoding="utf-8")
        result = click(c, "brief chat", quiet)
    finally:
        c.session.close()
    assert result["draft"] is None and result["pairs"]["path"] == PAIRS_FILE


def test_a_maker_of_another_type_alone_is_refused(steering, chat_tokenizer):
    from tests.test_steering_llama_cpp import model_like

    model_like(steering, arch="olmo2")  # an OLMo 3 file, as llama.cpp names its type
    c, server = chain(steering, chat_tokenizer)
    try:
        said = refused(c, "brief drafter chat\nPlain.")
    finally:
        c.session.close()
    assert said == (
        "hf-chat's model and chat's file don't match (type llama against olmo3), so a vector "
        "made on one can't steer the other."
    )
    assert server.calls == []


def test_a_target_not_fetched_is_in_the_list(steering, chat_tokenizer, monkeypatch):
    from clarity_chat.models import read_lock

    test_steer_command.patch(monkeypatch, "torch_installed", lambda: False)  # a list, not one line
    gguf = steering / read_lock(steering)["models"]["tiny"]["gguf"]["path"]
    (steering / PAIRS_FILE).parent.mkdir(parents=True, exist_ok=True)
    (steering / PAIRS_FILE).write_text(DRAFT, encoding="utf-8")  # no drafter, which is on tiny
    c, server = chain(steering, chat_tokenizer)
    try:
        gguf.unlink()
        said = refused(c, "brief chat").splitlines()
    finally:
        c.session.close()
    assert said[0].startswith("Before the first click, this needs a one-time setup")
    assert said[-2:] == [
        "Start Clarity again.",
        f"tiny isn't on this computer yet. {gguf} is missing. In a new terminal window, in "
        "Clarity's folder, run: uv run clarity fetch tiny. Then try again.",
    ]
    assert server.calls == []


def test_the_setup_lines_quote_a_root_with_a_space():
    from clarity_chat import steer

    assert steer.setup_lines(Path("/made up/root"), None, True)[1] == "cd '/made up/root'"


# --- The restore's own restart, the other two folders, narrower wrappers --------------------


def test_a_restore_that_fails_unexpectedly_too_is_said_and_ends_the_chat(
    scratch, chat_tokenizer, monkeypatch
):
    """Out of memory at the start, then again when the chat's own model restarts: both are
    said, and no chat runs, as when the restart fails with a BackendError."""
    from clarity_chat.backends import transformers_hf

    def fails(*args, **kwargs):
        raise RuntimeError(OUT_OF_MEMORY)

    monkeypatch.setattr(transformers_hf.TransformersBackend, "start", fails)
    c, server = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        monkeypatch.setattr(server, "start", fails)
        error = failed(c, "profile", "hf-chat")
        assert isinstance(error, BackendError), repr(error)
        assert str(error) == (
            f"tiny didn't start (RuntimeError: {OUT_OF_MEMORY}). Restarting tiny for the current "
            f"conversation failed too (RuntimeError: {OUT_OF_MEMORY}). Start a conversation with "
            "a profile to go on."
        )
        assert c.session.conversation is None
    finally:
        c.session.close()


def link(root: Path, folder: str) -> None:
    """local/FOLDER is a link to a folder elsewhere in the project, holding what it held."""
    (root / "local").mkdir(exist_ok=True)
    place, elsewhere = root / "local" / folder, root / "elsewhere"
    if place.exists():
        place.rename(elsewhere)
    else:
        elsewhere.mkdir()
    symlink(place, elsewhere)


@pytest.mark.parametrize("folder", ["pairs", "profiles"])
def test_steer_refuses_a_link_at_local_pairs_or_profiles_before_the_draft(
    steering, chat_tokenizer, folder
):
    link(steering, folder)
    c, server = chain(steering, chat_tokenizer, DRAFT)
    before = listing(steering)
    try:
        said = refused(c, f"brief drafter chat\n{DESCRIPTION}")
        assert server.calls == [] and server.started == [], said
        assert (
            said == f"local/{folder} is a link or isn't a folder, so Clarity doesn't write there."
        )
    finally:
        c.session.close()
    assert listing(steering) == before


@pytest.mark.parametrize("command", ["vector make brief hf-chat", "profile hf-chat"])
def test_a_bug_in_a_backends_start_stays_loud(scratch, chat_tokenizer, monkeypatch, command):
    """Only what a start can meet (out of memory, a file it can't read) is said as a failed
    start; a programming error propagates as itself."""
    from clarity_chat.backends import transformers_hf

    def bug(*args, **kwargs):
        raise AttributeError("a made-up bug")

    monkeypatch.setattr(transformers_hf.TransformersBackend, "start", bug)
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        name, _, args = command.partition(" ")
        assert type(failed(c, name, args)) is AttributeError
    finally:
        c.session.close()


def test_a_bug_in_the_read_stays_loud(scratch, chat_tokenizer, monkeypatch):
    def bug(*args, **kwargs):
        raise AttributeError("a made-up bug")

    monkeypatch.setattr(maker, "read_blocks", bug)
    c, _ = mixed(scratch, chat_tokenizer)
    try:
        c.run("profile", "chat", quiet)
        assert type(failed(c, "vector", "make brief hf-chat")) is AttributeError
    finally:
        c.session.close()


# --- the typed pairs list, and the draft step's warnings and dropped search list


def test_the_typed_pairs_list_names_every_profile_a_make_can_use(scratch, chat_tokenizer):
    from tests.test_maker_render import profile

    profile(scratch, "hf-two")
    c = pairs_commands(scratch, chat_tokenizer)
    try:
        assert c.run("pairs", "", quiet)["profiles"] == ["hf-chat", "hf-two"]
        said = pairs_terminal(c, "/pairs")
    finally:
        c.session.close()
    assert said.endswith("Profiles a make can use: hf-chat, hf-two.\n"), said


def test_the_draft_step_says_the_drafters_start_warnings_and_the_search_list_it_drops(
    steering, chat_tokenizer
):
    c, server = chain(steering, chat_tokenizer, DRAFT)
    events: list[dict[str, Any]] = []
    try:
        c.run("profile", "chat", quiet)
        chat = c.session.conversation
        assert chat is not None
        chat.searching, chat.searching_origin = ["glossary"], "chat"  # as /search glossary sets it
        server.start_warnings = ["A made-up start warning."]
        click(c, f"brief drafter chat\n{DESCRIPTION}", events.append)
    finally:
        c.session.close()
    notices = [e["text"] for e in events if e["event"] == "notice"]
    drafting = notices.index("Drafting with drafter in a new chat.")
    assert notices[drafting + 1 : drafting + 3] == [
        "A made-up start warning.",
        "Not kept: this chat's search list (glossary). The new chat searches its profile's: "
        "no documents.",
    ]
