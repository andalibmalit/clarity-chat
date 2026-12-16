"""Replay: re-send a logged call's token IDs and request, and compare.

"Identical" means the same output token IDs and stop type; if the logged IDs were
incomplete (a token ended mid-character), the text is compared instead, and the record
says so. A difference is a finding, not an error. The replay record lists every recorded
fact that differs from now, and flags `unexplained_difference` when the output differs
but nothing that could change it did (only the client's commit or rendering libraries,
which can't affect a replay: the token IDs are sent as logged).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from clarity_chat.logs import read_records
from clarity_chat.profiles import SAFETENSORS_ROUTE, ConfigError, shown, written

# Differences that can't change a replay's output: it sends the logged IDs and request, and
# a try record only labels the readings.
CANNOT_CHANGE_OUTPUT = {"client", "libraries", "held_out"}
MAX_DIFFS = 50  # per fact; a /props diff can be long
# /props fields that can't affect output, so they aren't compared: media_marker is a random
# string per start that marks images in a text prompt (checked live; Clarity sends IDs);
# endpoint_slots and ui report --no-slots and --no-webui, which Clarity sets since v0.2.0.
PROPS_NOT_COMPARED = {"media_marker", "endpoint_slots", "ui"}


REPLAY_STOPPED = "Replay stopped: nothing was compared or logged."

# What a replay reads from the call record: what to send, and what to compare with.
REPLAY_NEEDS = (
    "model",
    "n_ctx",
    "settings",
    "prompt_ids",
    "stop",
    "request",
    "output_ids",
    "output_text",
    "stop_type",
    "conversation_id",
)


def cancelled_refusal(call_id: str) -> str:
    """Why a cancelled call can't be replayed: the refusal, and what Details says instead
    of offering Replay."""
    return f"Call {call_id} was cancelled, so its reply is incomplete."


def find_call(path: Path, call_id: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The call record and the start record of the server that ran it (None if not logged)."""
    call = None
    servers: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        raise ConfigError(f"Log file {path} not found.")
    for record in read_records(path):
        if record.get("type") == "server_start":
            servers.setdefault(record["server_id"], record)
        elif record.get("type") == "call" and record.get("call_id") == call_id:
            call = record
    if call is None:
        raise ConfigError(f"{path} has no call {call_id}.")
    if call.get("error"):
        raise ConfigError(f"Call {call_id} has no reply to compare with ({call['error']}).")
    if call.get("stop_type") == "cancelled":
        raise ConfigError(cancelled_refusal(call_id))
    server_id = (call.get("backend") or {}).get("server_id")
    return call, servers.get(server_id) if server_id else None


def deep_diff(old: Any, new: Any, path: str = "") -> list[dict[str, Any]]:
    """Paths where two JSON values differ, as [{path, logged, now}]."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(old) | set(new), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in old:
                out.append({"path": sub, "logged": "(missing)", "now": new[key]})
            elif key not in new:
                out.append({"path": sub, "logged": old[key], "now": "(missing)"})
            else:
                out += deep_diff(old[key], new[key], sub)
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        out = []
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            out += deep_diff(a, b, f"{path}[{i}]")
        return out
    return [] if old == new else [{"path": path or "(value)", "logged": old, "now": new}]


def not_recorded(logged: dict[str, Any], now: dict[str, Any]) -> list[str]:
    """Facts the logged call didn't record (an older version of Clarity), so they can't be
    compared, and machine values known on one side only (`machine.macos.chip`: a sandbox
    hides the chip's name; a newer Clarity records a new key). Listed in the replay record,
    so the gap is visible."""
    names = [name for name in now if logged.get(name) is None and now[name] is not None]
    for fact in ("machine", "build"):  # a value known on one side only
        if logged.get(fact) is not None and now.get(fact) is not None:
            found = deep_diff(logged[fact], now[fact])
            names += [f"{fact}.{d['path']}" for d in found if one_sided(d)]
    return sorted(names)


def one_sided(diff: dict[str, Any]) -> bool:
    """A value known on one side only: unknown, not different."""
    return (diff["logged"] in (None, "(missing)")) != (diff["now"] in (None, "(missing)"))


def environment_diff(logged: dict[str, Any], now: dict[str, Any]) -> dict[str, list[dict]]:
    """Each fact that differs, with its differing paths. `logged` and `now` map fact names
    (build_info, flags, props, machine, env, gguf_sha256, client, libraries) to values.
    Facts the log didn't record are left out (see not_recorded)."""
    diffs = {}
    skipped = set(not_recorded(logged, now))
    for name in sorted((set(logged) | set(now)) - skipped):
        found = deep_diff(logged.get(name), now.get(name))
        if name in ("machine", "build"):  # values known on one side only: not recorded
            found = [d for d in found if not one_sided(d)]
        if found:
            diffs[name] = found[:MAX_DIFFS] + (
                [{"path": "…", "logged": f"{len(found) - MAX_DIFFS} more", "now": ""}]
                if len(found) > MAX_DIFFS
                else []
            )
    return diffs


# How llama-server was built, from the two lines it logs at start (common.cpp:418-439, at
# server.toml's log-verbosity 4): "build N (commit) with COMPILER for TARGET", and
# system_info's backends and CPU features. Not compared: each line's leading time, and
# system_info's thread counts (n_threads, n_threads_batch, the CPU count), which describe
# the start, not the build; the flags fact holds the threads asked for.
# The build number N isn't kept: a shallow clone (setup's) counts 1 where a full one counts
# 162 for the same commit. An older system_info has no n_threads_batch.
BUILD_LINE = re.compile(r"common_params_print_info: build \d+ \((\S+)\) with (.+) for (.+)$", re.M)
FEATURES = re.compile(
    r"system_info: n_threads = \d+(?: \(n_threads_batch = \d+\))? / \d+ \| (.*)$", re.M
)


# llama-server's build_info is "bN-COMMIT": compared without N, for the same reason.
# Any other form is compared as it is.
BUILD_INFO = re.compile(r"b\d+-(\S+)")


def build_info_commit(build_info: Any) -> Any:
    """build_info without its build number: "b162-b1b770d" gives "b1b770d"."""
    found = BUILD_INFO.fullmatch(build_info) if isinstance(build_info, str) else None
    return found[1] if found else build_info


def build_of(startup_output: Any) -> dict[str, str | None] | None:
    """The build line (commit, compiler and target) and the CPU features from a start's
    output, or None when it holds neither (a fake server's, say). Either half the patterns
    can't read (an older form) is None, and not_recorded lists it."""
    if not isinstance(startup_output, str):
        return None
    line, features = BUILD_LINE.search(startup_output), FEATURES.search(startup_output)
    if line is None and features is None:
        return None
    return {
        "line": f"{line[1]} with {line[2]} for {line[3].rstrip()}" if line else None,
        "features": features[1].rstrip() if features else None,
    }


def facts_from_call(call: dict[str, Any], server: dict[str, Any] | None) -> dict[str, Any]:
    """The facts a replay compares, as the log recorded them. Each backend has its own:
    llama-server's build, flags and /props, or PyTorch's and Transformers' versions.

    `end_tokens` are the IDs a reply stops on. Each backend finds its own, and they can differ:
    llama.cpp also stops on tokens it recognizes by name, such as SmolLM2's <|endoftext|>
    and <reponame>."""
    # The call names its backend; a log missing the server record still gets the right facts,
    # and what it lacks is None (not recorded) rather than an empty value that differs.
    server = server or {}
    backend = (call.get("backend") or {}).get("backend") or server.get("backend")
    if backend == "transformers":
        eos = server.get("eos_token_id")
        return {
            "end_tokens": sorted(eos) if eos is not None else None,
            "torch": server.get("torch"),
            "transformers": server.get("transformers"),
            "device": server.get("device"),
            "dtype": server.get("dtype"),
            "attn_implementation": server.get("attn_implementation"),
            "env": server.get("env_torch_kept"),
            "deterministic_algorithms": server.get("deterministic_algorithms"),
            "weights": {k: call["model"].get(k) for k in ("repo", "revision")},
            "machine": server.get("machine"),
            "client": call.get("client"),
            "libraries": call.get("libraries"),
        }
    eog = (server.get("model_file") or {}).get("eog_tokens")
    built = build_of(server.get("startup_output"))
    return {
        "end_tokens": sorted(t["id"] for t in eog) if eog is not None else None,
        "build_info": build_info_commit(server.get("build_info")),
        **({"build": built} if built is not None else {}),
        "llama_cpp": (
            {k: v for k, v in server["llama_cpp"].items() if k != "dir"}
            if server.get("llama_cpp") is not None
            else None
        ),
        "flags": server.get("flags"),
        "graph_splits": server.get("graph_splits"),
        "props": (
            {k: v for k, v in server["props"].items() if k not in PROPS_NOT_COMPARED}
            if server.get("props") is not None
            else None
        ),
        "env": server.get("env_llama_ggml_kept"),
        "machine": server.get("machine"),
        "gguf_sha256": call["model"].get("gguf_sha256"),
        "client": call.get("client"),
        "libraries": call.get("libraries"),
    }


def compare_output(call: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Compare a replay's fields (output_ids, output_text, stop_type, flags) with the call's."""
    flags = [*call.get("flags", []), *new.get("flags", [])]
    by_text = "incomplete_output_ids" in flags
    same_stop = call["stop_type"] == new["stop_type"]
    if by_text:
        identical = same_stop and call["output_text"] == new["output_text"]
        compared = "text and stop type (the output IDs were incomplete)"
    else:
        identical = same_stop and call["output_ids"] == new["output_ids"]
        compared = "output token IDs and stop type"
    result: dict[str, Any] = {"identical": identical, "compared": compared}
    if not identical:
        old_ids, new_ids = call["output_ids"], new["output_ids"]
        result.update(
            stop_types={"logged": call["stop_type"], "now": new["stop_type"]},
            n_output_ids={"logged": len(old_ids), "now": len(new_ids)},
        )
        if by_text:
            texts = call["output_text"], new["output_text"]
            result["first_different_char"] = first_difference(*texts)
        else:
            result["first_different_token"] = first_difference(old_ids, new_ids)
    return result


def first_difference(old: Any, new: Any) -> int:
    """The first index where two sequences differ (the shorter length if one is a prefix)."""
    return next(
        (i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b),
        min(len(old), len(new)),
    )


def value_words(x: object) -> str:
    """A reading's value as a replay note gives it: a name, such as NaN, without quotes."""
    return x if isinstance(x, str) and x in ("NaN", "Infinity", "-Infinity") else written(x)


def replay_notes(record: dict[str, Any]) -> list[str]:
    """What a replay couldn't compare, and how its readings compared, in the sentences the
    terminal and the web page show."""
    notes = []
    if not record["logged_server_found"]:
        notes.append("The log has no record of the server that made this call.")
    if record.get("not_recorded"):
        missing = ", ".join(record["not_recorded"])
        notes.append(f"Not compared, because the log doesn't record them: {missing}.")
    if record.get("track_identical") is True:
        notes.append("Its readings are the same too.")
    elif isinstance(counts := record.get("track_counts"), dict):
        notes.append(
            "The reply is identical, but its readings differ in number at block "
            f"{written(counts.get('block'))}: {written(counts.get('logged'))} logged, "
            f"{written(counts.get('now'))} now."
        )
    elif isinstance(at := record.get("track_not_finite"), dict):
        notes.append(
            f"The reply is identical, but its readings differ at block {written(at.get('block'))}, "
            f"where one isn't a finite number: {value_words(at.get('logged'))} logged, "
            f"{value_words(at.get('now'))} now."
        )
    elif record.get("track_identical") is False:
        x = record.get("track_largest_difference")
        x = f"{x:.3g}" if isinstance(x, int | float) else written(x)
        notes.append(
            f"The reply is identical, but its readings differ: the largest difference is {x}."
        )
    if gone := gone_note(record):
        notes.append(gone)
    return notes


def gone_note(record: dict[str, Any]) -> str | None:
    """The note that a replay ran untracked because a tracked file is gone, or None."""
    gone = record.get("track_missing")
    if not (isinstance(gone, list) and gone):
        return None
    files = [shown(str(file)) for file in gone]
    files = ", ".join(files[:-1]) + " and " + files[-1] if len(files) > 1 else files[0]
    return (
        f"The readings weren't taken again: {files} {"isn't" if len(gone) == 1 else "aren't"} "
        "there, so the replay read none of the call's vectors."
    )


def unexplained(identical: bool, diffs: dict[str, Any]) -> bool:
    """The output differs, yet nothing that could change it differs."""
    return not identical and set(diffs) <= CANNOT_CHANGE_OUTPUT


def compared_all(record: dict[str, Any]) -> bool:
    """Whether a replay compared every fact: not when the log lacks the server record or a
    fact (replay_notes says which). An unexplained difference's sentence then says less."""
    return record["logged_server_found"] and not record.get("not_recorded")


def model_for_call(
    call_model: dict[str, Any], backend: str, lock: dict[str, dict[str, Any]]
) -> str | None:
    """The models.toml entry `clarity replay` runs a call on, or None. It tries, in order:

    1. The call's own name, if its lock entry has the call's file.
    2. The first name, in sorted order, whose entry has the file. Equal pins mean the same
       bytes, so the choice can't change the output.
    3. Steps 1 and 2 for the entries' earlier files (llama.cpp only).
    4. The call's name, if it's still there. Replay then lists the file as a difference.

    The file is the GGUF's sha256 on llama.cpp. On Transformers, it's the official weights'
    repo and revision, which Transformers loads: a convert-route and a safetensors-route entry
    download the same folder for them. Tokenizer pins aren't compared: replay loads the
    call's own.

    `lock`: each models.toml name's lock entry, {} if it isn't fetched."""
    if backend == "transformers":
        wanted = (call_model.get("repo"), call_model.get("revision"))
        found = [
            n
            for n, e in lock.items()
            if e.get("route") in ("convert", SAFETENSORS_ROUTE)
            and (e.get("repo"), e.get("revision")) == wanted
        ]
    else:
        from clarity_chat.models import earlier_records

        sha = call_model.get("gguf_sha256")  # another program's log may lack it: by name
        found = [n for n, e in lock.items() if sha and e.get("gguf", {}).get("sha256") == sha]
        found = found or [  # an earlier file a fetch kept, which replay checks before it loads
            n
            for n, e in lock.items()
            if sha and any(r["gguf"]["sha256"] == sha for r in earlier_records(e) or [])
        ]
    name = call_model["name"]
    if name in found or not found:
        return name if name in lock else None
    return min(found)


def no_model_for_call(call_id: str, call_model: dict[str, Any]) -> str:
    """The refusal when no models.toml entry has a call's name or file: its pins, and the way
    out, in words. Nothing is fetched or added."""
    keys = ("route", "repo", "revision", "file", "tokenizer_repo", "tokenizer_revision")
    pins = [f"{k} {call_model[k]}" for k in (*keys, "gguf_sha256") if k in call_model]
    commit = ((call_model.get("converted_with") or {}).get("llama_cpp") or {}).get("commit")
    if commit:
        pins.append(f"converted with llama.cpp {commit}")
    return (
        f"Call {call_id} used model {call_model['name']!r}, and no entry in models.toml or "
        f"local/models.toml has that name or its file. Its pins: {'; '.join(pins)}. To replay "
        "it, add an entry to local/models.toml with this route, repo, revision, "
        "tokenizer_repo and tokenizer_revision (and, for a downloaded GGUF, its file and "
        "sha256). Then fetch it."
    )
