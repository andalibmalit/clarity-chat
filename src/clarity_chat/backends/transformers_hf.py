"""The Transformers backend: the model in-process, on MPS (default), CPU or CUDA, in bf16.

Install with `uv sync --extra hf`. It loads the official weights that `fetch` downloaded
(on the convert route, the same repo and commit the GGUF came from), safetensors only, and
feeds them the same token IDs as llama-server.

Every `GenerationConfig` field that can change the output is set explicitly; Transformers
otherwise fills unset fields from the model's `generation_config.json` and then from its
own defaults (`top_k` 50, for one). The model's own `generation_config` is replaced by an
empty one at load, and after every call the effective config is checked field by field.
Only `eos_token_id` comes from the model: from its `generation_config.json`, or from its
tokenizer if that file lists none. Both the IDs and their source are logged.

Transformers applies its processors in a fixed order: repetition penalty, then
temperature, top_k, top_p and min_p. A profile whose `samplers` lists them in another
order runs in this order, and the record says so under `not_applied`. presence_penalty,
frequency_penalty and repeat_last_n have no Transformers equivalent: not applied.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clarity_chat import steering as vectors
from clarity_chat import track as tracking
from clarity_chat.backends import LOGPROBS_VIEW, BackendError, Result, steering_words, typed
from clarity_chat.logs import machine, new_id
from clarity_chat.models import folder_weight_size
from clarity_chat.profiles import ConfigError, ModelEntry, joined
from clarity_chat.render import from_pretrained

NAME = "transformers"
# Set, not left to the library: with None Transformers picks sdpa but falls back to eager
# without saying so. Analysis tools that reload a call need to know which one ran.
ATTN_IMPLEMENTATION = "sdpa"
# Gemma 4's audio and vision towers, which Clarity's text prompts never reach. Its audio tower
# has no sdpa attention, so it can't load as the rest does.
TOWERS = ["model.audio_tower", "model.embed_audio", "model.embed_vision", "model.vision_tower"]
FIXED_ORDER = ["penalties", "temperature", "top_k", "top_p", "min_p"]

# Fields Clarity sets to a fixed value on every call (logged with origin "backend").
NEUTRAL_CONFIG: dict[str, Any] = {
    "num_beams": 1,
    "num_beam_groups": 1,
    "num_return_sequences": 1,
    "min_length": 0,
    "min_new_tokens": 0,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "top_h": None,
    "encoder_repetition_penalty": 1.0,
    "length_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0,
    "diversity_penalty": 0.0,
    "renormalize_logits": False,
    "remove_invalid_values": False,
    "bad_words_ids": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "sequence_bias": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "exponential_decay_length_penalty": None,
    "guidance_scale": None,
    "watermarking_config": None,
    "penalty_alpha": None,
    "dola_layers": None,
    "token_healing": None,
    "max_time": None,
    "use_cache": True,
    "cache_implementation": None,
    "output_scores": False,
}
# Fields that can't change a single greedy or sampled sequence without an assistant model
# (speculative decoding), beams, compilation or batching; their values are only logged.
INERT_FIELDS = {
    "max_length",  # max_new_tokens takes precedence
    "early_stopping",  # beam search only
    "num_assistant_tokens",
    "num_assistant_tokens_schedule",
    "assistant_confidence_threshold",
    "assistant_lookbehind",
    "target_lookbehind",
    "assistant_early_exit",
    "assistant_ensemble_weight",
    "is_assistant",
    "speculation_type",
    "prompt_lookup_num_tokens",
    "max_matching_ngram_size",
    "compile_config",
    "disable_compile",
    "continuous_batching_config",
    "low_memory",
    "prefill_chunk_size",
    "output_attentions",
    "output_hidden_states",
    "cache_config",
    "max_cache_len",
    "constraints",
    "force_words_ids",
    "decoder_start_token_id",
    "bos_token_id",
    "transformers_version",
    "_from_model_config",
}
# Environment variables that change how PyTorch computes on MPS. Their values are logged
# (like GGML_* for llama.cpp), and any set at all is a start warning.
TORCH_ENV_PREFIXES = ("PYTORCH_", "TORCH_")


def torch_env() -> dict[str, str]:
    from clarity_chat.backends.llama_cpp import REDACTED, SECRET_NAME

    return {
        k: REDACTED if SECRET_NAME.search(k) else v
        for k, v in sorted(os.environ.items())
        if k.startswith(TORCH_ENV_PREFIXES)
    }


TOKENIZER_END = "tokenizer (generation_config.json has none)"


def end_tokens(weights: Path) -> tuple[list[int], str]:
    """The IDs a reply stops on, and where they came from: `generation_config.json` if it
    lists any, else the tokenizer's end token. OLMo 3 base's file lists none, and Qwen3.5-9B
    ships no file; Transformers' own fallback, `config.json`, would give Qwen the wrong stop."""
    from transformers import AutoTokenizer, GenerationConfig

    if (weights / "generation_config.json").is_file():
        eos = GenerationConfig.from_pretrained(weights).eos_token_id
        ids = [eos] if isinstance(eos, int) else list(eos or [])
        if ids:
            return ids, "generation_config.json"
    tokenizer: Any = from_pretrained(AutoTokenizer, weights)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ConfigError(
            f"{weights}: no end token in generation_config.json or the tokenizer, so a reply "
            "would never stop."
        )
    return [eos], TOKENIZER_END


def generation_values(
    settings: dict[str, Any], stop: list[str], eos_ids: list[int]
) -> dict[str, Any]:
    """Every output-affecting GenerationConfig field for one call."""
    temperature = settings["temperature"]
    sampling = temperature > 0
    return {
        **NEUTRAL_CONFIG,
        "max_new_tokens": settings["max_tokens"],
        "do_sample": sampling,
        # Greedy decoding ignores the warpers, so they are set to their "off" values.
        "temperature": temperature if sampling else 1.0,
        "top_k": settings["top_k"] if sampling else 0,
        "top_p": settings["top_p"] if sampling else 1.0,
        # min_p 0 means off; None adds no processor at all.
        "min_p": settings["min_p"] if sampling and settings["min_p"] > 0 else None,
        "repetition_penalty": settings["repeat_penalty"],
        "stop_strings": list(stop) or None,
        "eos_token_id": list(eos_ids),
        "pad_token_id": eos_ids[0],
        # With logprobs on, generate also returns each step's logits, before any processor.
        "output_logits": settings["logprobs"] > 0,
        "return_dict_in_generate": settings["logprobs"] > 0,
    }


LOGPROBS_CHUNK = 256  # steps reduced at once; each step's logits are a vocabulary of float32s


def log_softmax(rows: Any) -> Any:
    """Log-probabilities from logits, always on the CPU in float32. On MPS, log_softmax over
    a batch of rows can differ in the last bits from the same row alone, so a reduction on the
    GPU would depend on how the rows were batched; on the CPU it doesn't. That implies only
    the logits then depend on the device, and a recompute (`clarity_chat.recompute`) reduces
    the same way."""
    import torch

    return torch.log_softmax(rows.float().cpu(), dim=-1)


def reduce_logits(logits: Any, ids: list[int], n: int) -> dict[str, Any]:
    """Each generated token's log-probability, and the n likeliest tokens with theirs, from
    the logits `generate` returned (one tensor per step, taken before any processor)."""
    import torch

    if len(logits) != len(ids):
        return {"unavailable": f"{len(logits)} steps of logits for {len(ids)} tokens"}
    tokens = []
    for start in range(0, len(ids), LOGPROBS_CHUNK):
        logprobs = log_softmax(torch.cat(logits[start : start + LOGPROBS_CHUNK]))
        chosen = torch.tensor(ids[start : start + LOGPROBS_CHUNK])
        picked = logprobs.gather(1, chosen[:, None])[:, 0].tolist()
        top = torch.topk(logprobs, n, dim=-1)
        rows = zip(picked, top.indices.tolist(), top.values.tolist(), strict=True)
        for token, (logprob, top_ids, top_values) in zip(chosen.tolist(), rows, strict=True):
            pairs = [[i, v] for i, v in zip(top_ids, top_values, strict=True)]
            tokens.append({"id": token, "logprob": logprob, "top": pairs})
    return {"view": LOGPROBS_VIEW, "n": n, "tokens": tokens}


def active_samplers(settings: dict[str, Any]) -> list[str]:
    """The listed samplers that change anything at these values."""
    if settings["temperature"] <= 0:
        return []  # greedy: no warper runs
    off = {
        "penalties": settings["repeat_penalty"] == 1.0,
        "temperature": settings["temperature"] == 1.0,
        "top_k": settings["top_k"] == 0,
        "top_p": settings["top_p"] >= 1.0,
        "min_p": settings["min_p"] <= 0,
    }
    return [s for s in settings["samplers"] if s in off and not off[s]]


def not_applied(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Settings Transformers can't apply as written, with the reason. `affects_output`
    says whether, at these values, the difference can change the reply."""
    out = []
    order = [s for s in settings["samplers"] if s in FIXED_ORDER]
    used = [s for s in FIXED_ORDER if s in order]
    if order != used:
        active = active_samplers(settings)
        out.append(
            {
                "name": "samplers",
                "value": settings["samplers"],
                "reason": f"Transformers applies samplers in a fixed order: {joined(used)}",
                "affects_output": active != [s for s in FIXED_ORDER if s in active],
            }
        )
    for name in ("presence_penalty", "frequency_penalty"):
        out.append(
            {
                "name": name,
                "value": settings[name],
                "reason": "no Transformers equivalent",
                "affects_output": settings[name] != 0,
            }
        )
    out.append(
        {
            "name": "repeat_last_n",
            "value": settings["repeat_last_n"],
            "reason": "Transformers' repetition penalty covers the whole sequence",
            "affects_output": settings["repeat_penalty"] != 1.0,
        }
    )
    return out


def check_config(effective: dict[str, Any], sent: dict[str, Any]) -> dict[str, Any]:
    """Every field of the config generate() would use is what Clarity sent, or inert."""
    mismatched = {
        k: {"sent": sent[k], "effective": effective.get(k)}
        for k in sent
        if k in effective and effective[k] != sent[k]
    }
    unaccounted = {
        k: v
        for k, v in effective.items()
        if k not in sent and k not in INERT_FIELDS and v is not None
    }
    return {
        "ok": not mismatched and not unaccounted,
        "mismatched": mismatched,
        "unaccounted": unaccounted,
    }


def cut_at_stop(text: str, stop: list[str]) -> tuple[str, str]:
    """The text before the earliest stop string, and that string ("" if none)."""
    found = [(text.index(s), s) for s in stop if s in text]
    if not found:
        return text, ""
    index, word = min(found)
    return text[:index], word


def held_back(text: str, stop: list[str]) -> int:
    """How many trailing characters could start a stop string (not streamed yet)."""
    longest = 0
    for word in stop:
        for n in range(min(len(word) - 1, len(text)), 0, -1):
            if text.endswith(word[:n]):
                longest = max(longest, n)
                break
    return longest


class Cancelled(Exception):
    """Raised from the streamer to stop generate() when the call's cancel event is set."""


def first_five(names: list[str]) -> str:
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return f"{', '.join(names[:5])}{more}."


def metal_limit() -> int | None:
    """Metal's recommended maximum for this process's GPU memory, in bytes
    (`torch.mps.recommended_max_memory()`); None where torch sees no Apple GPU."""
    import torch

    if not torch.backends.mps.is_available():
        return None
    return torch.mps.recommended_max_memory()


def memory_refusal(name: str, size: int | None) -> str | None:
    """The refusal when `name`'s weight files, `size` bytes, are larger than Metal's
    recommended maximum; None when they fit, or when either figure isn't known. Other
    processes' memory isn't counted, the embedder's server included."""
    if size is None:  # nothing to compare, so torch isn't imported for the limit
        return None
    limit = metal_limit()
    if limit is None or size <= limit:
        return None
    return (
        f"{name}'s weights are {size / 1e9:.1f} GB, and Metal recommends at most "
        f"{limit / 1e9:.1f} GB for this Mac's GPU, so Clarity won't load them."
    )


class TransformersBackend:
    name = NAME
    texts_by_id = False

    def __init__(self, device: str, n_ctx: int) -> None:
        self.device = device
        self._n_ctx = n_ctx
        self.model: Any = None
        self.tokenizer: Any = None
        self.model_entry: ModelEntry | None = None
        self.weights: Path | None = None
        self.eos_ids: list[int] = []
        self.eos_from = ""
        self.record: dict[str, Any] | None = None

    @property
    def n_ctx(self) -> int:
        return self._n_ctx

    @property
    def server_record(self) -> dict[str, Any] | None:
        return self.record

    @property
    def stopped(self) -> bool:
        return False  # in-process: there's no server to stop

    def weights_changed(self) -> str | None:
        return None  # the weights are read into memory at the start

    def start(
        self,
        model: ModelEntry,
        weights: Path,
        ctx_size: int,
        steering: vectors.Steering | None = None,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any] | None:
        # The context size is a limit Clarity enforces, not a property of the loaded model,
        # so a new size needs no reload, only the positions check again.
        self._n_ctx = ctx_size
        if self.model is not None and self.weights == weights:
            self._check_positions(model.name, self.model)
            if on_start:
                on_start()
            return None
        # The model already loaded stays through the checks before close(), so a start they
        # refuse needs no reload. A refusal after it means the chat's model loads again.
        try:  # torch alone, so an error from Transformers' own import isn't said as torch's
            import torch
        except (ImportError, OSError) as e:  # OSError: a library torch loads is missing
            from clarity_chat import steer

            if steer.torch_installed():  # found but broken: a plain sync leaves it as it is
                then = "quit Clarity and run this in Clarity's folder, then start Clarity again"
                raise ConfigError(steer.torch_wont_import(e, then)) from None
            # A torch installed while Clarity runs isn't seen: Transformers notes on its first
            # import that torch is missing, and keeps that until Clarity starts again.
            raise ConfigError(
                "The Transformers backend needs torch. To install it, quit Clarity and run this "
                f"in Clarity's folder, then start Clarity again: {steer.SYNC}"
            ) from e
        # An interrupted install can leave Transformers, or a module its load imports, broken.
        # Said as a failed start, so the chat's model starts again; an ImportError would stop
        # Clarity.
        try:
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        except ImportError as e:
            raise BackendError(f"{model.name} didn't start ({typed(e)}).") from e

        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ConfigError(
                "device \"mps\" isn't available here (no Apple GPU, or the process can't see "
                'it). Set device = "cpu" in the profile to run on the CPU.'
            )
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ConfigError('device "cuda" isn\'t available. Set device = "cpu" or "mps".')
        env = torch_env()
        if self.device == "mps" and env.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0"):
            raise ConfigError(
                "PYTORCH_ENABLE_MPS_FALLBACK is set, so operations MPS lacks would run on the "
                'CPU without notice. Unset it, or set device = "cpu".'
            )
        # Transformers' own load would fail on such a folder with an error of its own.
        size = folder_weight_size(weights)
        if size is None:
            raise ConfigError(
                f"Clarity can't find {model.name}'s weight files in {weights} "
                "(model.safetensors, or the files its index names), so it can't load them."
            )
        if self.device == "mps" and (refusal := memory_refusal(model.name, size)):
            raise ConfigError(refusal)
        # Before the model, and before the model already loaded is freed: Transformers knows
        # which files make a tokenizer, so its own load is the check.
        try:
            tokenizer: Any = from_pretrained(AutoTokenizer, weights)
        except (ValueError, OSError) as e:  # its files missing, or unreadable
            reason = " ".join(str(e).split())
            raise ConfigError(
                f"Clarity can't load {model.name}'s tokenizer from {weights}. "
                f"Transformers says: {reason}"
            ) from e
        except ImportError as e:  # a module the tokenizer imports, as with the model's below
            raise BackendError(f"{model.name} didn't start ({typed(e)}).") from e
        if on_start:
            on_start()
        self.close()
        try:
            # The end tokens first: with none in generation_config.json, the tokenizer loads.
            self.eos_ids, self.eos_from = end_tokens(weights)
            self.tokenizer = tokenizer
            config = from_pretrained(transformers.AutoConfig, weights)
            towers = TOWERS if getattr(config, "model_type", None) == "gemma4" else []
            if towers:  # Clarity sends text only: the towers' configs go, their weights stay
                config.audio_config = config.vision_config = None
            loaded, info = from_pretrained(
                AutoModelForCausalLM,
                weights,
                config=config,
                dtype=torch.bfloat16,
                attn_implementation=ATTN_IMPLEMENTATION,
                # Never a pytorch_model.bin found beside them, unlisted and unhashed.
                use_safetensors=True,
                output_loading_info=True,
            )
        except ImportError as e:  # the model's own modules, which Transformers imports late
            raise BackendError(f"{model.name} didn't start ({typed(e)}).") from e
        if missing := sorted(info["missing_keys"]):  # Transformers fills these at random
            raise ConfigError(
                f"{model.name}'s weights lack {len(missing)} tensors the model needs, so "
                f"Transformers would fill them at random: {first_five(missing)}"
            )
        not_loaded = sorted(
            {next((t for t in towers if k.startswith(f"{t}.")), k) for k in info["unexpected_keys"]}
        )
        if towers and (stray := [k for k in not_loaded if k not in towers]):
            raise ConfigError(
                f"{model.name}'s weights have {len(stray)} tensor"
                f"{'s' * (len(stray) > 1)} the model doesn't use: {first_five(stray)}"
            )
        attention = getattr(loaded.config, "_attn_implementation", None)
        if attention != ATTN_IMPLEMENTATION:
            raise ConfigError(
                f"{model.name} loaded with attention {attention!r}, not "
                f"{ATTN_IMPLEMENTATION!r} as requested."
            )
        loaded.generation_config = GenerationConfig()  # nothing of the model's merges in
        loaded.to(self.device)
        loaded.eval()
        self._check_positions(model.name, loaded)
        self.model, self.model_entry, self.weights = loaded, model, weights
        warnings = []
        if towers and not_loaded:  # a tower left out: any other tensor was refused above
            warnings.append(
                "Gemma 4's audio and vision parts aren't loaded: Clarity runs its text model only."
            )
        if self.eos_from == TOKENIZER_END:
            (eos,) = self.eos_ids
            warnings.append(
                f"{model.name}'s generation_config.json lists no end token, so replies stop on "
                f"the tokenizer's: {self.tokenizer.convert_ids_to_tokens(eos)} ({eos})."
            )
        deterministic = torch.are_deterministic_algorithms_enabled()
        if deterministic:
            # Clarity never turns it on (it makes nothing in inference deterministic on MPS or
            # CPU, and can only raise errors); transformers' set_seed(deterministic=True) does.
            warnings.append(
                "torch.use_deterministic_algorithms is on (something in this process turned "
                "it on). It can make operations raise errors; Clarity doesn't need it."
            )
        if env:
            warnings.append(
                f"PyTorch inherits {joined(env)} from your environment. Some PYTORCH_* "
                "variables change how MPS computes; unset them for comparable results."
            )
        self.record = {
            "type": "server_start",
            "server_id": new_id("backend"),
            "backend": NAME,
            "model": model.to_json(),
            "weights": weights.as_posix(),
            "device": self.device,
            "dtype": "bfloat16",
            "attn_implementation": ATTN_IMPLEMENTATION,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "eos_token_id": self.eos_ids,
            "eos_token_id_from": self.eos_from,
            "max_position_embeddings": vectors.positions(loaded.config),
            "weights_not_loaded": not_loaded,
            "env_torch_kept": env,
            "deterministic_algorithms": deterministic,
            "warnings": warnings,
            "machine": machine(),
        }
        return self.record

    def describe(self) -> dict[str, Any]:
        record = self.record or {}
        return {
            "backend": NAME,
            "server_id": record.get("server_id"),
            "device": self.device,
            "dtype": "bfloat16",
            "attn_implementation": ATTN_IMPLEMENTATION,
            "torch": record.get("torch"),
            "transformers": record.get("transformers"),
        }

    def complete(
        self,
        token_ids: list[int],
        settings: dict[str, Any],
        stop: list[str],
        on_text: Callable[[str, list[int]], None] | None = None,
        request: dict[str, Any] | None = None,
        cancel: threading.Event | None = None,
        steering: vectors.Steering | None = None,
        track: list[tracking.Tracked] | None = None,
        seam: bool = False,
    ) -> Result:
        """`cancel` is checked as each token arrives, so it can't stop the prompt pass: a
        cancel during it takes effect at the first token. `steering` is added to its blocks'
        outputs for this call only, and taken off however the call ends; `track`'s blocks
        are read after it, the same way."""
        if self.model is None:
            raise BackendError("No model loaded.")
        import torch
        from transformers import GenerationConfig, StoppingCriteriaList, StopStringCriteria
        from transformers.generation.streamers import BaseStreamer

        values = (
            dict(request["generation_config"])
            if request is not None
            else generation_values(settings, stop, self.eos_ids)
        )
        seed = request["seed"] if request is not None else settings["seed"]
        # A replay takes it from the logged request (absent before v0.2.1: off).
        n_logprobs = request.get("logprobs", 0) if request is not None else settings["logprobs"]
        logged_request = {
            "generation_config": values,
            "seed": seed,
            "device": self.device,
            "logprobs": n_logprobs,
            "steering": steering.to_json() if steering is not None else None,
        }
        if track:
            logged_request["track"] = [table.to_json() for table in track]
        # A replay sends the logged request exactly: its steering must be the one applied.
        # A request logged before v0.2.2 has no steering key: unsteered.
        if request is not None and request.get("steering") != logged_request["steering"]:
            raise BackendError(
                f"The logged request has {steering_words(request.get('steering'))}, but the "
                f"steering given was {steering_words(logged_request['steering'])}."
            )
        # Its tables too, without the label the session logs with each.
        if request is not None and tracking.unlabelled(request.get("track")) != (
            logged_request.get("track")
        ):
            raise BackendError(
                f"The logged request has {tracking.track_words(request.get('track'))}, but "
                f"the call was given {tracking.track_words(logged_request.get('track'))}."
            )
        # Transformers' own stop_strings match the end of the whole sequence, prompt included;
        # llama-server matches the reply alone. So the stop strings go to generate as a
        # criterion that reads only the reply's tokens, and the config carries none.
        sent = {**values, "stop_strings": None}
        try:
            config = GenerationConfig(**sent)
            effective, _ = self.model._prepare_generation_config(config)
        except Exception as e:  # e.g. a logged config this Transformers version rejects
            raise BackendError(
                f"Transformers rejected the generation config: {type(e).__name__}: {e}",
                Result(text="", token_ids=[], stop_type="none", request=logged_request),
            ) from e
        check = check_config(effective.to_dict(), sent)
        # The end tokens generate stops on: the logged ones on a replay, not today's.
        eos = values["eos_token_id"]
        eos_ids = [eos] if isinstance(eos, int) else list(eos)
        eos_origin = "log" if request is not None else self.eos_from
        # What was sent: on a replay, the logged values, not today's table.
        backend_settings = {
            k: {"value": values[k], "origin": "backend"} for k in NEUTRAL_CONFIG if k in values
        } | {"eos_token_id": {"value": eos_ids, "origin": eos_origin}}
        stop_words = values["stop_strings"] or []
        criteria = StoppingCriteriaList()
        if stop_words:

            class InReply(StopStringCriteria):
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                    return super().__call__(input_ids[:, len(token_ids) :], scores, **kwargs)

            criteria.append(InReply(self.tokenizer, stop_words))
        ids: list[int] = []
        shown = 0
        first_token_at: list[float] = []
        decode = self.tokenizer.decode

        def visible() -> str:
            text = decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            text, word = cut_at_stop(text, stop_words)
            if not word:
                text = text[: len(text) - held_back(text, stop_words)]
            return text.rstrip("\ufffd")  # a character still incomplete

        class Collect(BaseStreamer):
            first = True

            def put(self, value: Any) -> None:
                nonlocal shown
                if self.first:  # the prompt
                    self.first = False
                    return
                if not first_token_at:
                    first_token_at.append(time.perf_counter())
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                new = [int(t) for t in value.reshape(-1).tolist()]
                ids.extend(new)
                if on_text:
                    text = visible()
                    on_text(text[shown:], new)
                    shown = max(shown, len(text))

            def end(self) -> None:
                pass

        cancelled = False
        started = time.perf_counter()
        with contextlib.ExitStack() as stack:
            runs: dict[int, int] = {}
            reading = None
            passes = [0]  # the model's forward passes during this call
            if steering is not None:
                runs = stack.enter_context(
                    vectors.applied(self.model, steering.vector, steering.scale, steering.layers)
                )
            if track:
                reading = stack.enter_context(tracking.read(self.model, track))
            if steering is not None or track:
                counter = self.model.register_forward_pre_hook(
                    lambda module, args: passes.__setitem__(0, passes[0] + 1)
                )
                stack.callback(counter.remove)
            try:
                torch.manual_seed(seed)
                if self.device == "mps":
                    torch.mps.manual_seed(seed)
                inputs = torch.tensor([token_ids], device=self.device)
                with torch.inference_mode():
                    output = self.model.generate(
                        inputs,
                        attention_mask=torch.ones_like(inputs),
                        generation_config=config,
                        stopping_criteria=criteria,
                        streamer=Collect(),
                    )
            except (KeyboardInterrupt, Cancelled):
                cancelled = True
            except Exception as e:
                raise BackendError(
                    f"Transformers generate failed: {type(e).__name__}: {e}",
                    Result(text="", token_ids=list(ids), stop_type="none", request=logged_request),
                ) from e
        ended = time.perf_counter()
        logprobs = None
        if values.get("output_logits") and n_logprobs > 0:
            # The cancel is raised inside generate, so a cancelled call returns no logits.
            if cancelled:
                logprobs = {"unavailable": "cancelled"}
            else:
                with torch.inference_mode():
                    logprobs = reduce_logits(output.logits, ids, n_logprobs)
                del output
        first = first_token_at[0] if first_token_at else ended
        # llama-server's names; prompt_ms here is the time to the first generated token.
        timings = {
            "prompt_n": len(token_ids),
            "prompt_ms": (first - started) * 1000,
            "predicted_n": len(ids),
            "predicted_ms": (ended - first) * 1000,
        }
        full = decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        text, word = cut_at_stop(full, stop_words)
        if cancelled:
            stop_type = "cancelled"
        elif ids and ids[-1] in eos_ids:
            stop_type = "eos"
        elif word:
            stop_type = "word"
        elif len(ids) >= values["max_new_tokens"]:
            stop_type = "limit"
        else:
            stop_type = "none"
        if on_text and not cancelled and len(text) > shown:
            on_text(text[shown:], [])
        flags = ["cancelled"] if cancelled else []
        if stop_type == "limit":
            flags.append("length")
        if not check["ok"]:
            flags.append("check_failed:generation_config")
        checks = {"generation_config": check}
        # The reply is decoded alone, so a tokenizer that changes a text's start (dropping a
        # leading space, say) would change where it joins a prefill or a continuation-mode
        # document (`seam`). Decoding it after the
        # prompt's last token shows whether it did, before a stop string cuts the text.
        if (seam or settings.get("prefill")) and ids and token_ids:
            plain = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
            joined = decode([token_ids[-1], *ids], **plain)
            apart = decode([token_ids[-1]], **plain) + full
            checks["reply_seam"] = {"ok": joined == apart}
            if joined != apart:
                checks["reply_seam"].update(joined=joined, apart=apart)
                flags.append("check_failed:reply_seam")
        # A cancel can land mid-pass, so only a finished call is checked: every forward pass
        # ran each steered block once, and there was a pass per generated token. On MPS,
        # Transformers reads the stop decision a step late and runs one more pass, which it
        # then undoes, so the passes can be one more than the tokens.
        if steering is not None and not cancelled:
            checks["steering"] = {
                "ok": passes[0] >= len(ids) and all(n == passes[0] for n in runs.values()),
                "model_passes": passes[0],
                "forward_passes": {str(block): n for block, n in runs.items()},
            }
            if not checks["steering"]["ok"]:
                flags.append("check_failed:steering")
        # Each tracked block was read once a pass, the prompt first, and a reading per token.
        values = None
        if reading is not None and cancelled:
            values = {"unavailable": "cancelled"}
        elif reading is not None:
            mps = self.device == "mps"
            checks["track"] = reading.check(len(token_ids), len(ids), passes[0], mps)
            if not checks["track"]["ok"]:
                flags.append("check_failed:track")
            values = reading.values_for(track or [], len(ids), checks["track"]["ok"])
        return Result(
            text=text,
            token_ids=ids,
            stop_type=stop_type,
            cancelled_during=("reply" if ids else "prompt") if cancelled else None,
            stopping_word=word,
            n_prompt=len(token_ids),
            n_predicted=len(ids),
            timings=timings,
            request=logged_request,
            response={"effective_generation_config": effective.to_dict()},
            backend_settings=backend_settings,
            not_applied=not_applied(settings),
            flags=flags,
            checks=checks,
            logprobs=logprobs,
            track=values,
        )

    def _check_positions(self, name: str, loaded: Any) -> None:
        positions = vectors.positions(loaded.config)
        if positions is not None and positions < self._n_ctx:
            raise ConfigError(
                f"{name} handles {positions} positions, less than ctx_size {self._n_ctx}."
            )

    def close(self) -> None:
        if self.model is None:
            return
        self.model = None
        self.tokenizer = None
        self.weights = None
        import gc

        gc.collect()
        try:
            import torch

            if self.device == "mps":
                torch.mps.empty_cache()
            elif self.device == "cuda":
                torch.cuda.empty_cache()
        except ImportError:
            pass
