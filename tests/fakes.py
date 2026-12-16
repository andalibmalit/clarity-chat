"""A fake backend for unit tests: scripted replies, with call records shaped as llama.cpp's.

tests/test_contract.py holds it to the shapes the real backends write (tests/contract.py).
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clarity_chat.backends import BackendError, Result
from clarity_chat.backends.llama_cpp import (
    NEUTRAL_REQUEST,
    build_request,
    check_generation_settings,
)
from clarity_chat.profiles import ModelEntry
from clarity_chat.thinking import decoded, format_of

# llama-server's timing names (its final chunk), which the fake reports as zero.
TIMINGS = (
    "predicted_ms",
    "predicted_n",
    "predicted_per_second",
    "predicted_per_token_ms",
    "prompt_ms",
    "prompt_n",
    "prompt_per_second",
    "prompt_per_token_ms",
)


def echoed(request: dict[str, Any]) -> dict[str, Any]:
    """What llama-server reports back in `generation_settings` for a request: each sent value
    but the ten it doesn't report, floats at float32, plus its own keys. The keys are the
    live tier's (fixtures/backend_shapes.json)."""
    import struct

    gs = {}
    for key, value in request.items():
        if key in (
            "prompt",
            "return_tokens",
            "cache_prompt",
            "return_progress",
            "sse_ping_interval",
            "n_cache_reuse",
            "n_cmpl",
            "n_indent",
            "t_max_predict_ms",
            "reasoning_budget_tokens",
            "reasoning_control",
        ):
            continue
        if isinstance(value, float):
            value = struct.unpack("f", struct.pack("f", value))[0]
        gs[key] = value
    gs.update(
        max_tokens=request["n_predict"],
        generation_prompt="",
        grammar_triggers=[],
        preserved_tokens=[],
        chat_format="Content-only",
        reasoning_format="none",
        reasoning_in_content=False,
        **{"speculative.types": "none"},
    )
    return gs


class FakeBackend:
    name = "fake"
    # As llama.cpp, on a tokenizer with a thinking format. Set False on an instance, the fake
    # streams as Transformers does: each ID with the decoded reply's new characters, the end
    # token's ID too, and no text beside each ID in the result.
    texts_by_id = True

    def __init__(
        self, replies: list[str] | None = None, n_ctx: int | None = None, tokenizer: Any = None
    ) -> None:
        self.replies = list(replies or [])
        self.tokenizer = tokenizer  # gives replies real output token IDs
        self.calls: list[dict[str, Any]] = []
        self.started: list[str] = []
        self.ctx_sizes: list[int] = []  # the ctx_size of each start
        self._n_ctx = n_ctx  # if given, it overrides the started size (to test small contexts)
        self.record: dict[str, Any] | None = None
        self.fail_with: str | None = None
        self.cancel_after: int | None = None  # characters streamed before a simulated Ctrl-C
        self.on_call: Callable[[], None] | None = None  # runs mid-call, e.g. a cancel
        self.start_warnings: list[str] = []
        self.result_flags: list[str] = []  # e.g. "check_failed:echo", added to every reply
        # False: a tracked call's checks.track fails, as the Transformers backend flags a block
        # read other than once a pass
        self.track_ok = True
        # Values logged in place of the made-up ones, by place: "NaN" for a reading that isn't
        # finite, as the Transformers backend logs it
        self.track_at: dict[int, Any] = {}
        self.not_applied: list[dict[str, Any]] = []  # reported with every reply
        self.logprobs: dict[str, Any] | None = None  # returned with every reply
        # True: the fake as the golden logs from before v0.2.3 recorded it. It ignores max_tokens
        # and leaves the end token out of the output IDs.
        self.before_v0_2_3 = False
        self.stopped = False  # the server has exited: calls fail until the next start
        # On a tokenizer with a thinking format, each ID comes with its text as llama-server
        # sends it: a marker's text as written, and no text for these tokens (the ends of
        # gpt-oss's, Gemma 4's, Qwen3's and OLMo 3's replies; tests/contract.py names the live
        # tests behind it).
        self.textless = {"<|return|>", "<|call|>", "<|endoftext|>", "<turn|>", "<eos>"}
        self.textless |= {"<|tool_response>", "<|im_end|>"}
        # The token an ended reply's IDs end with, by its text; None: the tokenizer's eos.
        self.end: str | None = None
        # True: as llama-server, an ID that leaves a character split sends nothing, and the
        # next carries the whole character (a thinking format's tokenizer only).
        self.split_characters = False
        # True: each ID comes with its text on any tokenizer, as llama-server sends them; a
        # tokenizer whose think tags are plain text has no format of its own to say so.
        self.by_id = False
        self.piece_delay = 0.0  # seconds between streamed pieces (a page can reload meanwhile)
        # Set to an unset Event, a reply holds after its first piece until the test sets it
        # (or a cancel), so a test can act during a reply without racing its end.
        self.gate: threading.Event | None = None

    @property
    def n_ctx(self) -> int:
        return self._n_ctx or (self.ctx_sizes[-1] if self.ctx_sizes else 512)

    @property
    def server_record(self) -> dict[str, Any] | None:
        return self.record

    def start(
        self,
        model: ModelEntry,
        weights: Path,
        ctx_size: int,
        steering: Any = None,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        same = self.started and (self.started[-1], self.ctx_sizes[-1]) == (model.name, ctx_size)
        if same and not self.stopped:
            return None
        if on_start:
            on_start()
        self.stopped = False
        self.started.append(model.name)
        self.ctx_sizes.append(ctx_size)
        self.record = {
            "type": "server_start",
            "server_id": f"server-fake{len(self.started)}",
            "backend": self.name,
            "argv": ["fake", str(weights)],
            "warnings": list(self.start_warnings),
        }
        return self.record

    def close(self) -> None:
        self.record = None

    def weights_changed(self) -> str | None:
        return None  # it reads no file: tests/test_model_file_in_place.py runs the real one

    def describe(self) -> dict[str, Any]:
        server_id = self.record["server_id"] if self.record else None
        return {
            "backend": self.name,
            "server_id": server_id,
            "build_info": "fake",
            "llama_cpp_commit": "f" * 40,
        }

    def complete(
        self,
        token_ids: list[int],
        settings: dict[str, Any],
        stop: list[str],
        on_text: Callable[[str, list[int]], None] | None = None,
        request: dict[str, Any] | None = None,
        cancel: threading.Event | None = None,
        steering: Any = None,
        track: Any = None,
        seam: bool = False,
    ) -> Result:
        self.calls.append(
            {
                "token_ids": list(token_ids),
                "settings": dict(settings),
                "stop": stop,
                "request": request,
                "steering": steering,
                "track": track,
                "seam": seam,
            }
        )
        if self.fail_with:  # with the tables it was given, as the Transformers backend's
            tables = {"track": [t.to_json() for t in track]} if track else {}
            partial = Result(text="", token_ids=[], stop_type="none", request=tables)
            raise BackendError(self.fail_with, partial)
        if self.stopped:  # as llama_cpp.py words it
            raise BackendError(
                "llama-server has stopped (exit code -9), so nothing was sent. "
                "Start the model again to go on.",
                server_stopped=True,
            )
        reply = self.replies.pop(0) if self.replies else " ok"
        if self.on_call:
            self.on_call()
        # The request llama-server would get, or on a replay the logged one, sent as it is.
        # As on llama.cpp, the steering is logged with the request and not sent.
        if request is None:
            sent = build_request(token_ids, settings, stop)
            logged = {k: v for k, v in sent.items() if k != "prompt"}
            logged["steering"] = steering.to_json() if steering is not None else None
            if track:
                logged["track"] = [table.to_json() for table in track]
        else:  # its tables as given, as the Transformers backend logs them: no labels
            logged = {k: v for k, v in request.items() if k != "track"}
            if track:
                logged["track"] = [table.to_json() for table in track]
            sent = {
                **{k: v for k, v in request.items() if k != "steering"},
                "prompt": list(token_ids),
            }
        backend_settings = {
            k: {"value": sent[k], "origin": "backend"} for k in NEUTRAL_REQUEST if k in sent
        }
        streamed: list[str] = []

        def cancelled(text: str, arrived: tuple[list[int], list[str]] | None = None) -> Result:
            # As llama.cpp: the stream ends before the final chunk, so no counts or timings.
            ids, texts = arrived or self._pieces(self._encode(text))
            return Result(
                text="".join(texts) if texts else text,
                token_ids=ids,
                token_texts=texts,
                stop_type="cancelled",
                cancelled_during="reply" if text else "prompt",
                request=logged,
                backend_settings=backend_settings,
                flags=["cancelled"],
                checks={"model_file": {"ok": True}},  # as llama.cpp checks a cancelled reply
                track={"unavailable": "cancelled"} if track else None,
            )

        cancel_after = self.cancel_after
        if cancel is not None and cancel.is_set() and cancel_after is None:
            cancel_after = 0  # as a backend checks between tokens: nothing arrived yet
        if cancel_after is not None:
            result = cancelled(reply[:cancel_after])
            texts = result.token_texts
            pieces = self._streamed(result.token_ids, texts, "") if texts else [(result.text, [])]
            for piece, piece_ids in pieces:
                if on_text and (piece or piece_ids):
                    on_text(piece, piece_ids)
            return result
        stop_type, stopping_word = "eos", ""
        for word in stop:
            if word in reply:
                reply, stop_type, stopping_word = reply[: reply.index(word)], "word", word
        ids = self._encode(reply)
        if len(ids) > settings["max_tokens"] and not self.before_v0_2_3:
            ids = ids[: settings["max_tokens"]]
            reply = self.tokenizer.decode(ids) if self.tokenizer else reply[: len(ids)]
            stop_type, stopping_word = "limit", ""
        generated = len(ids)
        end = self.tokenizer.tok.eos_token_id if self.tokenizer else None
        if self.end is not None and self.tokenizer:
            end = self.tokenizer.tok.convert_tokens_to_ids(self.end)
        ended = stop_type == "eos" and end is not None and not self.before_v0_2_3
        if self.texts_by_id:
            ids, texts = self._pieces(ids)
            reply = "".join(texts) if texts else reply
            pieces = self._streamed(ids, texts, reply)
        else:
            texts, pieces = [], self._decoded([*ids, end] if ended else ids)
            reply = decoded(self.tokenizer, [*ids, end] if ended else ids)
        # In pieces, with a cancel checked between them as llama.cpp does.
        for n, (piece, piece_ids) in enumerate(pieces):
            if cancel is not None and cancel.is_set():
                arrived = (ids[:n], texts[:n]) if texts or not self.texts_by_id else None
                return cancelled("".join(streamed), arrived)
            streamed.append(piece)
            if on_text and (piece or piece_ids):
                on_text(piece, piece_ids)
            if self.piece_delay:
                time.sleep(self.piece_delay)
            while self.gate is not None and not self.gate.wait(0.05):
                if cancel is not None and cancel.is_set():
                    break
        if ended:
            ids.append(end)  # the end token is in the output IDs, as on both real backends
            generated += 1
            texts += [""] if texts else []  # with no text, as llama-server sends it
        timings = {name: 0.0 for name in TIMINGS} | {"cache_n": 0, "prompt_n": len(token_ids)}
        echo = echoed(sent)
        checks = check_generation_settings(sent, echo)
        checks["tokens_evaluated"] = {
            "ok": True,
            "client": len(token_ids),
            "server": len(token_ids),
        }
        checks["no_cache_reuse"] = {"ok": True, "cache_n": 0}
        checks["server_running"] = {"ok": True}
        checks["n_ctx"] = {"ok": True, "asked": self.n_ctx, "server": self.n_ctx}
        values = None
        if track:
            # Made-up readings, one per output ID for each table's blocks, from passes shaped as
            # tests/test_hf_passes.py pins them on SmolLM2: the prompt, then a token a pass.
            n = len(ids)
            blocks = sorted({b for table in track for b in table.layers})
            checks["track"] = {
                "ok": self.track_ok,
                "model_passes": n,
                "rows": {str(b): n for b in blocks},
                "first_pass_tokens": {str(b): len(token_ids) for b in blocks},
            }
            values = [
                {
                    "values": {
                        str(b): [
                            self.track_at.get(k, round(b / 8 + (k - i) / 4, 4)) for k in range(n)
                        ]
                        for b in t.layers
                    }
                }
                for i, t in enumerate(track)
            ]
        checks["model_file"] = {"ok": True}  # last, as llama.cpp checks it
        response = {
            "content": reply,
            "has_new_line": "\n" in reply,
            "id_slot": 0,
            "index": 0,
            "model": "fake",
            "stop": True,
            "stop_type": stop_type,
            "stopping_word": stopping_word,
            "timings": timings,
            "tokens": [],
            "tokens_cached": len(token_ids) + generated,
            "tokens_evaluated": len(token_ids),
            "tokens_predicted": generated,
            "truncated": False,
            "generation_settings": echo,
            **({"prompt": self.tokenizer.decode(token_ids)} if self.tokenizer else {}),
        }
        return Result(
            text=reply,
            token_ids=ids,
            stop_type=stop_type,
            stopping_word=stopping_word,
            n_prompt=len(token_ids),
            n_predicted=generated,
            timings=timings,
            request=logged,
            response=response,
            backend_settings=backend_settings,
            flags=(["length"] if stop_type == "limit" else [])
            + (["incomplete_output_ids"] if len(ids) < generated else [])
            + list(self.result_flags)
            + ([] if self.track_ok or not track else ["check_failed:track"]),
            checks=checks,
            not_applied=list(self.not_applied),
            logprobs=self.logprobs,
            token_texts=texts,
            track=values,
        )

    @staticmethod
    def _streamed(ids: list[int], texts: list[str], reply: str) -> list[tuple[str, list[int]]]:
        """The pieces the stream sends: each ID with its text, as llama-server sends them, on a
        tokenizer with a thinking format; on any other, a word at a time with no IDs."""
        if texts:
            return [(text, [token]) for token, text in zip(ids, texts, strict=True)]
        return [(piece, []) for piece in re.findall(r"\s*\S+\s*", reply) or [reply]]

    def _decoded(self, ids: list[int]) -> list[tuple[str, list[int]]]:
        """The pieces Transformers streams: each ID with the characters its decoded reply
        gained, an unfinished character held back, then any characters still held."""
        pieces, shown = [], 0
        for i, token in enumerate(ids):
            now = decoded(self.tokenizer, ids[: i + 1]).rstrip("\ufffd")
            pieces.append((now[shown:], [token]))
            shown = max(shown, len(now))
        rest = decoded(self.tokenizer, ids)[shown:]
        return pieces + ([(rest, [])] if rest else [])

    def _pieces(self, ids: list[int]) -> tuple[list[int], list[str]]:
        """The IDs that arrive and each one's text, as llama-server streams them, on a
        tokenizer with a thinking format or with `by_id`; on any other, the IDs and no
        texts."""
        if self.tokenizer is None or (format_of(self.tokenizer) is None and not self.by_id):
            return ids, []
        arrived, texts, given = [], [], 0  # given: the decoded reply's characters sent
        for i, token in enumerate(ids):
            now = self.tokenizer.decode(ids[: i + 1])
            # A character not yet whole. With split_characters, a reply cut at the limit
            # there loses its last ID too: llama-server checks the limit after it drops one.
            if now.endswith("\ufffd") and (i + 1 < len(ids) or self.split_characters):
                if not self.split_characters:
                    arrived.append(token)
                    texts.append("")
                continue
            textless = self.tokenizer.tok.convert_ids_to_tokens(token) in self.textless
            text, given = now[given:], len(now)
            arrived.append(token)
            texts.append("" if textless else text)
        return arrived, texts

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text) if self.tokenizer else list(range(len(text)))


class FakeEmbedder:
    """documents.embedder.Embedder offline. Its vectors are made up but deterministic: each word is
    hashed to one of the 1,024 places and the sum normalized, so made-up texts that share words
    score higher.

    What it imitates is gated live in tests/test_embed.py:
    - `<s>` and `</s>` around the IDs, and the refusal past 8,192 IDs (the boundary and
      no-truncation tests).
    - One vector per input.
    - A unit vector: the embedder's own check reads every vector the live tests get.

    What a test sets or reads:
    - `device`: a setup fact a test can change.
    - `fail_at`: the nth vector fails, as the real one's checks would fail it.
    - `made`: how many vectors it made.
    - `texts`: each text `ids()` was given, in order. Its word split can't see whitespace, so a test
      of the input rule reads these."""

    def __init__(self, device: str = "MTL0") -> None:
        self.device = device
        self.fail_at: int | None = None
        self.made = 0
        self.texts: list[str] = []
        self.is_fetched = True  # False: bge-m3 not fetched
        # A line its next start says once, as the real one's weights re-check does
        self.notice: str | None = None
        self.on_notice: Callable[[str], None] | None = None
        self.closed = 0  # how many times it was stopped

    def fetched(self) -> bool:
        return self.is_fetched

    def ids(self, text: str) -> list[int]:
        import hashlib

        from clarity_chat.documents import TooLong

        self.texts.append(text)
        words = re.findall(r"\w+", text.lower())
        ids = [0, *(3 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16) for w in words), 2]
        if len(ids) > 8192:
            raise TooLong(len(ids))
        return ids

    def start(self) -> dict[str, Any]:
        from clarity_chat.documents.embedder import FLAGS, setup_of

        facts = {
            "name": "llama-server-embedding",
            "model": "bge-m3",
            "gguf_sha256": "0" * 64,
            "tokenizer_repo": "BAAI/bge-m3",
            "tokenizer_revision": "5617a9f61b028005a4858fdac845db406aefb181",
            "tokenizers": "0.0",
            "llama_cpp": "0" * 40,
            "flags": FLAGS,
            "input_rule": 1,
            "device": self.device,
            "machine": {"os": "made up", "build": "0", "chip": "made up"},
        }
        if self.notice is not None and self.on_notice is not None:
            self.on_notice(self.notice)
            self.notice = None
        return {**facts, "setup": setup_of(facts)}

    def vector(self, ids: list[int]) -> bytes:
        import math
        import struct

        from clarity_chat.documents import EmbedderFailed

        self.made += 1
        if self.made == self.fail_at:
            raise EmbedderFailed("The embedder sent a vector Clarity can't use: made up.")
        values = [0.0] * 1024
        for i in ids[1:-1]:
            values[i % 1024] += 1.0
        values[0] += 0.0 if any(values) else 1.0  # no words: still a unit vector
        norm = math.sqrt(sum(v * v for v in values))
        return struct.pack("<1024f", *(v / norm for v in values))

    def close(self) -> None:
        self.closed += 1


class FakeRunner:
    """setup's `run(argv, env)` offline. It records each argv and environment, and plays back
    scripted results, (exit code, output), in order, for git's and cmake's steps. A step with no
    scripted result left exits 0 with no output.
    - `--version` isn't scripted: cmake reports 4.4.5, and llama-server reports `llama_commit` (by
      default the short form of server.toml's pin).
    - `effects` maps a step to a callable that leaves the files the real step would. `init` leaves
      FOLDER/.git, which setup reads before it deletes a .partial folder. `build` leaves
      llama-server in BUILD/bin.

    What it imitates is gated live in tests/test_setup_live.py (`-m setup`): the shallow fetch by
    full hash, and the build."""

    def __init__(
        self, results: list[tuple[int, str]] | None = None, llama_commit: str | None = None
    ) -> None:
        from clarity_chat.profiles import load_server_config
        from tests.conftest import REPO

        self.results = list(results or [])
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.llama_commit = llama_commit or load_server_config(REPO).llama_cpp_commit[:7]
        self.effects: dict[str, Any] = {
            "init": lambda argv: (Path(argv[2]) / ".git").mkdir(),
            "build": self.built,
        }

    @staticmethod
    def step(argv: list[str]) -> str:
        if argv[:2] == ["git", "-C"] and len(argv) > 3:
            return argv[3]
        if "--version" in argv:
            return "version"
        return "build" if "--build" in argv else "configure" if "-S" in argv else argv[0]

    def built(self, argv: list[str]) -> None:
        exe = "llama-server.exe" if os.name == "nt" else "llama-server"
        binary = Path(argv[argv.index("--build") + 1]) / "bin" / exe
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"made up")

    def __call__(self, argv: list[str], env: dict[str, str]) -> tuple[int, str]:
        self.calls.append((list(argv), dict(env)))
        step = self.step(argv)
        if step == "version":
            if Path(argv[0]).name.startswith("cmake"):
                return 0, "cmake version 4.4.5\n"
            commit = self.llama_commit
            return 0, f"version: 1 (build 1, commit {commit})\nbuilt with made-up for arm64\n"
        if step in self.effects:
            self.effects[step](argv)
        return self.results.pop(0) if self.results else (0, "")

    @property
    def argvs(self) -> list[list[str]]:
        return [argv for argv, _ in self.calls]

    def of(self, step: str) -> list[list[str]]:
        """The argvs of one kind of step: "git", "cmake" (configure and build) or "version"."""
        kinds = {
            "git": lambda a: a[0] == "git",
            "cmake": lambda a: self.step(a) in ("configure", "build"),
            "version": lambda a: self.step(a) == "version",
        }
        return [argv for argv in self.argvs if kinds[step](argv)]
