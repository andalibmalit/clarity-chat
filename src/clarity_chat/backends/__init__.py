"""Backends turn token IDs plus settings into a reply.

A backend implements `start`, `complete`, `close` and `describe`. To add one, write a
module with a class like `LlamaCppBackend`: map the client's setting names to the
backend's own, report any setting it can't apply in `not_applied`, and return a `Result`.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from clarity_chat.profiles import ModelEntry, written

if TYPE_CHECKING:
    from clarity_chat.steering import Steering
    from clarity_chat.track import Tracked


class StartArgs(TypedDict, total=False):
    """`Backend.start`'s optional arguments, passed only when set: a start with neither
    passes no keyword arguments."""

    steering: Steering
    on_start: Callable[[], None]


def start_args(steering: Steering | None, on_start: Callable[[], None] | None = None) -> StartArgs:
    args: StartArgs = {}
    if steering is not None:
        args["steering"] = steering
    if on_start is not None:
        args["on_start"] = on_start
    return args


# What each check after a call checks, and what its failure means: the one place for this
# text. The web interface's Details panel shows it, and docs/reference.md's table of checks
# repeats it (tests/test_docs.py checks they match). A changed sentence is checked against the
# code again before it ships.
CHECK_HELP: dict[str, tuple[str, str]] = {
    "prompt_echo": (
        "The server’s decoding of the token IDs equals the prompt text.",
        (
            "The server’s text for the token IDs differs from Clarity’s. The model file and the "
            "tokenizer may disagree, or the server didn’t send its text."
        ),
    ),
    "settings_echo": (
        (
            "Every value sent comes back unchanged in the server’s generation_settings, "
            "except the ten fields the server doesn’t report."
        ),
        "A value Clarity sent came back changed from the server, or didn’t come back.",
    ),
    "unaccounted_settings": (
        "The server reports no setting Clarity didn’t send or expect.",
        "The server reported a setting Clarity didn’t send or expect.",
    ),
    "tokens_evaluated": (
        "The server read as many prompt tokens as were sent.",
        "The server read a different number of prompt tokens than were sent.",
    ),
    "no_cache_reuse": (
        "No prompt tokens came from a cache.",
        "Some prompt tokens came from a cache.",
    ),
    "server_running": (
        "The llama-server process Clarity started is still running.",
        (
            "The model’s server had stopped. The reply is complete, but the next message needs "
            "the server started again."
        ),
    ),
    "model_file": (
        (
            "llama.cpp only: the model file the server started on wasn’t written while the "
            "call ran (its size and modified time are unchanged)."
        ),
        (
            "The model file was written while the call ran, so the reply may come from either "
            "version of it. Clarity stopped the model. The reply is complete, but the next "
            "message needs the model started again, which checks the file."
        ),
    ),
    "n_ctx": (
        "After the call, /props reports the context size the server was started with.",
        (
            "After the call, /props reported another context size or none, or couldn’t be read. "
            "The reply is complete."
        ),
    ),
    "suppress_tokens": (
        (
            "llama.cpp only, on a model file that bans tokens (tokenizer.ggml.suppress_tokens):"
            " no banned token is in the reply."
        ),
        "A token on the recorded ban list is in the reply: llama-server didn’t apply that list.",
    ),
    # No call writes this check now: only logs from before v0.2.1 hold it.
    "server_props": (
        (
            "Logs before v0.2.1 only: after the call, /props showed the server still running, "
            "with the model and context size it started with."
        ),
        (
            "After the call, the server had stopped, /props named another model or context size,"
            " or /props couldn’t be read."
        ),
    ),
    "generation_config": (
        "Transformers only: the effective generation config equals what was sent.",
        "Transformers’ generation settings differed from what was sent.",
    ),
    "steering": (
        (
            "Transformers only, on a steered call: every forward pass ran each steered block "
            "exactly once, and there was a pass for every generated token."
        ),
        (
            "A forward pass didn’t run each steered block exactly once, or a generated token had"
            " no pass."
        ),
    ),
    "steering_start": (
        (
            "llama.cpp only, on a steered call: the server that answered was started with this "
            "call’s vector, scale and block range. Its start log showed the vector’s blocks in "
            "the graph."
        ),
        "The server wasn’t started with this call’s vector, scale or block range.",
    ),
    "logprobs": (
        (
            "llama.cpp only, with logprobs on: each token came with one probability entry, for "
            "that token’s ID, holding a log-probability and as many alternatives as asked, each "
            "an ID and a log-probability."
        ),
        (
            "A token came without its entry, with another token’s, with the wrong number of "
            "alternatives, or with an ID or log-probability out of range. The call’s "
            "probabilities are unavailable, with the reason. The reply is complete."
        ),
    ),
    "reply_seam": (
        (
            "Transformers only, on a prefilled or continuation-mode call: the prompt’s last "
            "token decoded with the "
            "reply’s tokens gives that token’s text and then the reply’s, before any stop "
            "string is cut."
        ),
        (
            "Decoding the reply alone changed its start, such as a dropped leading space, so "
            "the reply’s text may not join your prefill or document as the model wrote it."
        ),
    ),
    "prefill_placed": (
        (
            "On a prefilled call: every part of the prefill reads as answer, reasoning or a "
            "marker under the model’s reply format."
        ),
        (
            "Part of the prefill reads as neither answer nor reasoning under the model’s reply "
            "format, so it isn’t shown in either."
        ),
    ),
    "track": (
        (
            "Transformers only, on a tracked call: each tracked block was read once per forward "
            "pass, the whole prompt first and then one token at a time."
        ),
        (
            "The tracked blocks weren’t read once per token, so a reading may sit "
            "beside the wrong token."
        ),
    ),
}


# How a failure ends when the model's server has stopped (`server_stopped`).
START_AGAIN = "Start the model again to go on."
# Why a model file changed in place stops its server (see LlamaCppBackend.weights_changed).
READS_THE_FILE = "llama-server reads the file as it is now, so Clarity stopped the model."


def steering_words(steering: object) -> str:
    """A request's steering in a sentence: its table as TOML writes it, or "no steering"."""
    return "no steering" if steering is None else f"steering {written(steering)}"


class BackendError(Exception):
    """The backend failed. `partial` holds whatever reply arrived before the failure.
    `server_stopped`: the model's server process has exited, so it needs starting again."""

    def __init__(
        self, message: str, partial: Result | None = None, server_stopped: bool = False
    ) -> None:
        super().__init__(message)
        self.partial = partial
        self.server_stopped = server_stopped


def changed_under_server(said: str) -> BackendError:
    """A call refused before anything was sent or logged: weights_changed said `said`."""
    return BackendError(
        f"{said} {READS_THE_FILE} Nothing was sent. {START_AGAIN}", server_stopped=True
    )


# What a model's start or read can meet outside the backend's own checks (MPS out of memory
# is a RuntimeError), said as a failed start or read. Anything else is a bug: it stays loud.
MODEL_ERRORS = (RuntimeError, MemoryError, OSError)


def typed(error: BaseException) -> str:
    """An unexpected error's type and message, as a failed start or read says them."""
    return f"{type(error).__name__}: {error}"


# What a call's `logprobs` are computed from, on both backends.
LOGPROBS_VIEW = "raw logits, before any sampler"


@dataclass
class Result:
    text: str  # the output exactly as the backend returned it
    token_ids: list[int]  # output token IDs (include stop-string and end-of-sequence tokens)
    stop_type: str  # eos | word | limit | cancelled | none
    cancelled_during: str | None = None  # "prompt" (before the first token) or "reply"
    stopping_word: str = ""
    n_prompt: int | None = None  # the backend's own prompt token count
    n_predicted: int | None = None  # the backend's own count of generated tokens
    timings: dict[str, Any] = field(default_factory=dict)
    request: dict[str, Any] = field(default_factory=dict)  # what was sent (prompt IDs left out)
    response: dict[str, Any] = field(default_factory=dict)  # the backend's final response
    backend_settings: dict[str, dict[str, Any]] = field(default_factory=dict)  # origin backend
    not_applied: list[dict[str, Any]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {ok, ...}
    logprobs: dict[str, Any] | None = None  # with the logprobs setting on
    # Each output ID's text, as the backend sent it beside the ID (llama.cpp: the chunk's).
    # Empty when the backend sends none (Transformers): a split reply's spans are decoded.
    token_texts: list[str] = field(default_factory=list)
    track: list[dict[str, Any]] | dict[str, str] | None = None


class Backend(Protocol):
    name: str
    texts_by_id: bool  # it sends each output ID's text beside it; else each text is decoded

    def start(
        self,
        model: ModelEntry,
        weights: Path,
        ctx_size: int,
        steering: Steering | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        """Load `model` with a context of `ctx_size` tokens (restarting if another model or
        size is loaded). Returns a server_start record, if any. `steering`: llama.cpp starts
        its server with it; Transformers steers each call instead and ignores it.
        `on_start`: called once the start's checks pass, just before the old model stops."""
        ...

    @property
    def n_ctx(self) -> int: ...

    @property
    def server_record(self) -> dict[str, Any] | None: ...

    @property
    def stopped(self) -> bool:
        """The model's server process has exited since it started (it needs starting again)."""
        ...

    def weights_changed(self) -> str | None:
        """Whether the running model's file was changed in place since it started, so its
        server reads bytes no check has seen. If so, the server is stopped, and the sentence
        that says what changed is returned. None on a backend that holds its weights itself."""
        ...

    def complete(
        self,
        token_ids: list[int],
        settings: dict[str, Any],
        stop: list[str],
        on_text: Callable[[str, list[int]], None] | None = None,
        request: dict[str, Any] | None = None,
        cancel: threading.Event | None = None,
        steering: Steering | None = None,
        track: list[Tracked] | None = None,
        seam: bool = False,
    ) -> Result:
        """Generate a reply. `on_text` gets each piece as it streams: its text and the IDs
        it came with. `request`, for replay, is a logged request body: send it
        exactly as logged, or raise BackendError; never rebuild it from `settings`.
        `cancel`, set from any thread, stops the call and returns what arrived so far.
        `steering`: the vector to add, live or on replay; a backend that can't apply it
        raises BackendError. `seam`: the reply continues text in the prompt (a prefill, or
        a continuation-mode document), so a backend that decodes the reply alone checks
        that it joins that text as written."""
        ...

    def describe(self) -> dict[str, Any]:
        """Backend name and versions, for every call record."""
        ...

    def close(self) -> None: ...
