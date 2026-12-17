"""Batch runs for blind tests: each profile's first reply to each opening.

`clarity run` writes everything to a new `runs/<run-id>/` folder, never to `logs/`, so a
later transcript export can't pick up held-out openings:
- `calls.jsonl`: a `run` record, then every conversation's records (one conversation per
  opening, profile and seed), and each server's start record and output log.
- `key.json`: for each opening, which label is which profile, seed and call.
- `blind.md`: each opening, then its replies shuffled and labelled A, B, …, each followed
  by empty `Rating:` and `Note:` lines. Nothing else.

Every profile and opening is checked before a model loads. Any error, a failed after-call
check, a server restart or Ctrl-C stops the run before `key.json` and `blind.md` are
written. `calls.jsonl` has each server's start record once, before its first call (tagged
with that call's conversation); find it by the `server_id` in each call's `backend`.
"""

from __future__ import annotations

import json
import random
import secrets
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from clarity_chat.backends import BackendError
from clarity_chat.files import read_text, sha256_text, write_text_atomic
from clarity_chat.logs import LogFile, client_git, machine
from clarity_chat.models import portable_path
from clarity_chat.profiles import (
    SEARCH_METHOD,
    SEED_MAX,
    ConfigError,
    Profile,
    Setting,
    check_setting,
    joined,
    shown,
    today,
)
from clarity_chat.render import build_prompt
from clarity_chat.session import (
    ContextError,
    Prepared,
    SearchRefused,
    Session,
    budget_of,
    minimum_of,
    preparing_line,
    room_left,
)
from clarity_chat.steering import check_float32, start_key

FIRST_SEED = 42  # a run's seeds are 42, 43, …, starting from the default seed
SPLIT_RULE = (
    'Openings are separated by lines that are exactly "---". A leading UTF-8 byte-order mark '
    "is dropped and CRLF line endings become LF first, so the editor's file format never "
    "changes the token IDs."
)
TRIM_RULE = (
    "Each opening is str.strip()ped before it is sent, except to a continuation-mode "
    "profile, which gets it as written, less the line break that ends the file. Openings "
    "and replies are str.strip()ped in blind.md; calls.jsonl keeps them as sent and generated."
)
SHUFFLE_RULE = (
    "random.Random(shuffle_seed).shuffle, applied to each opening's replies in turn; before "
    "shuffling they are in profile order as given, then seed order."
)
SCALED_SHUFFLE_RULE = SHUFFLE_RULE.replace(
    "as given,", "as given, each profile's strengths in the order of scales,"
)


class RunError(Exception):
    """The run stopped; `key.json` and `blind.md` were not written."""


def split_openings(text: str, strip: bool = True) -> list[str]:
    """Openings from a file's text, per SPLIT_RULE: stripped, or with `strip` false as
    written, less the line break that ends the file. An empty one, blank once stripped, is
    an error."""
    sections: list[list[str]] = [[]]
    for line in text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n"):
        if line == "---":
            sections.append([])
        else:
            sections[-1].append(line)
    written = ["\n".join(lines) for lines in sections]
    written[-1] = written[-1].removesuffix("\n")
    openings = [opening.strip() for opening in written] if strip else written
    empty = [i for i, opening in enumerate(openings, 1) if not opening.strip()]
    if empty:
        one = len(empty) == 1
        raise ConfigError(
            f"{'Opening' if one else 'Openings'} {joined(empty)} of {len(openings)} "
            f"{'is' if one else 'are'} empty. Each '---' line separates two openings, so the "
            "file can't start or end with one, or have two in a row."
        )
    return openings


def read_openings(path: Path) -> tuple[str, list[str]]:
    """The openings file's text and its openings, as written: `as_sent` trims them."""
    try:
        text = read_text(path)
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"Can't read the openings file {path} as UTF-8 text: {e}") from e
    return text, split_openings(text, strip=False)


def as_sent(opening: str, profile: Profile) -> str:
    """An opening as it's sent to `profile`, per TRIM_RULE: in continuation mode its spaces
    and line breaks are part of the document."""
    return opening if profile.mode == "continuation" else opening.strip()


def label(index: int) -> str:
    """A, B, …, Z, AA, AB, … for index 0, 1, …"""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


@dataclass
class Reply:
    profile: str  # as given on the command line
    scale: float | None  # its strength, in a run with scales
    seed: int
    call_id: str
    conversation_id: str
    text: str  # untrimmed, as generated


def check_scales(scales: list[float]) -> list[float]:
    """--scales' strengths, each a steering_scale given once."""
    checked = [check_setting("steering_scale", s, "--scales") for s in scales]
    for s in checked:
        if checked.count(s) > 1:
            raise ConfigError(f"--scales gives {s} twice. Give each strength once.")
    return checked


def check_run(
    session: Session, profile_names: list[str], openings: list[str], n_seeds: int
) -> list[Prepared]:
    """Everything that can be checked before a model loads: the profiles load, are distinct
    and share max_tokens, every opening fits every profile's context with its prefill, every
    document a profile searches is ready and can be searched for every opening, and every
    profile's label set can be read."""
    if n_seeds < 1 or FIRST_SEED + n_seeds - 1 > SEED_MAX:
        raise ConfigError(f"--seeds must be from 1 to {SEED_MAX - FIRST_SEED + 1}.")
    prepared = [session.prepare(name) for name in profile_names]
    run_day = today()  # "today" is the run's start, for every conversation in it
    for p in prepared:  # read once: every conversation of the run logs this snapshot
        p.label_set = session.profile_label_set(p.profile)
        if p.profile.template_date == "today":
            p.profile.date = run_day
    files = [p.profile.path.resolve() for p in prepared]
    twice = next((f for f in files if files.count(f) > 1), None)
    if twice is not None:
        same = [name for name, f in zip(profile_names, files, strict=True) if f == twice]
        if len(set(same)) == 1:
            raise ConfigError(f"{shown(same[0])} is named more than once. Name each profile once.")
        once = dict.fromkeys(same)  # each way of naming it, once, in the order given
        raise ConfigError(f"{joined(once)} are the same file. Name each profile once.")
    max_tokens = {
        name: p.profile.settings["max_tokens"].value
        for name, p in zip(profile_names, prepared, strict=True)
    }
    if len(set(max_tokens.values())) > 1:
        pairs = joined(f"{name} {value}" for name, value in max_tokens.items())
        raise ConfigError(
            f"The profiles' max_tokens differ: {pairs}. Reply length would give the setup "
            "away. Give them the same max_tokens."
        )
    for name, p in zip(profile_names, prepared, strict=True):
        n_ctx = session.ctx_size_for(p.profile).value
        limit = p.profile.settings["max_tokens"].value
        for i, opening in enumerate(openings, 1):
            prompt = build_prompt(
                p.tokenizer,
                p.profile,
                [("user", as_sent(opening, p.profile))],
                p.template_tokenizer,
                prefill=p.profile.settings["prefill"].value,
            )
            if room_left(n_ctx, len(prompt.ids), limit) < 0:
                raise ConfigError(
                    f"Opening {i} with profile {name} is {len(prompt.ids)} tokens; with "
                    f"max_tokens {limit} it doesn't fit the context of {n_ctx} tokens."
                )
        if p.profile.search:  # searched now: a stale document or a control token stops the
            for opening in openings:  # run here, before any model loads
                _, problem = session.try_documents(
                    list(p.profile.search),
                    str(p.profile.path),
                    as_sent(opening, p.profile),
                    where="run",
                )
                if problem is not None:
                    raise SearchRefused([problem], where="run")
    return prepared


NOT_COMPARED = object()  # a value a profile doesn't use: no difference to any other

DIFFERS = {  # what can give two profiles different parts for one opening
    "tokenizers": lambda p: (p.model.tokenizer_repo, p.model.tokenizer_revision),
    "budgets": lambda p: budget_of(p.profile)[0],  # none written is the default
    "search lists": lambda p: tuple(p.profile.search),
    "placements": lambda p: p.profile.placement,
    "search methods": lambda p: p.profile.search_method or SEARCH_METHOD,
    "minimum similarities": lambda p: (  # a words profile's minimum does nothing
        minimum_of(p.profile)[0]
        if (p.profile.search_method or SEARCH_METHOD) == "meaning"
        else NOT_COMPARED
    ),
}


def parts_differ(i: int, got: dict[str, list[str]], prepared: dict[str, Any]) -> str | None:
    """The notice when the profiles got different parts for opening `i` (a confound a
    reader of blind.md must know), naming what differs between them; None when they got
    the same."""
    if len({tuple(ids) for ids in got.values()}) < 2:
        return None
    said = "; ".join(f"{name}: {', '.join(ids) or 'none'}" for name, ids in got.items())
    differ = [
        what
        for what, of in DIFFERS.items()
        if len({of(prepared[n]) for n in got} - {NOT_COMPARED}) > 1
    ]
    why = f"Their {joined(differ)} differ, so the replies" if differ else "The replies"
    return (
        f"Opening {i}: the profiles got different parts ({said}). {why} differ in what they "
        "were given too."
    )


def run_batch(
    session: Session,
    run_id: str,
    run_dir: Path,
    openings_path: Path,
    profile_names: list[str],
    n_seeds: int = 1,
    write: Callable[[str], None] = print,
    scales: list[float] | None = None,
) -> Path:
    """Run every (opening, profile, seed) call, then write key.json and blind.md.
    Returns the path of blind.md. The terminal shows progress and warnings, never replies.
    With `scales`, each profile runs at each strength: its steering_scale, logged with the
    origin "run".

    Each call uses the profile exactly as checked before the run, even if its file changes
    meanwhile. A server that restarts mid-run (say, after a crash) stops the run."""
    text, openings = read_openings(openings_path)

    def building(name: str, done: int, total: int) -> None:  # said once a document
        if done == 0:
            write(preparing_line(name, total) + "\n")

    session.on_building = building  # the pre-check builds before any chat model loads
    session.on_notice = lambda text: write(text + "\n")  # the embedder's changed-time line
    if scales is not None:
        scales = check_scales(scales)
    checked = check_run(session, profile_names, openings, n_seeds)
    prepared = dict(zip(profile_names, checked, strict=True))
    # What runs: each profile, or each profile at each strength.
    units: dict[tuple[str, float | None], Prepared] = {}
    for name, p in prepared.items():
        if scales is None:
            units[name, None] = p
            continue
        if p.profile.steering is None or p.profile.vector is None or p.profile.layers is None:
            raise ConfigError(
                f"Profile {shown(name)} has no [steering] vector, so --scales can't set its "
                "strength. Leave it out, or give it a [steering] table."
            )
        for scale in scales:
            if p.profile.backend == "llama.cpp":  # added in float32 when the model starts
                check_float32(p.profile.vector, p.profile.layers, scale)
            settings = {**p.profile.settings, "steering_scale": Setting(scale, "run")}
            units[name, scale] = replace(p, profile=replace(p.profile, settings=settings))
    # Each searched document's build before the run: the run stops if one changes.
    searched = session.document_builds(
        list(dict.fromkeys(name for p in checked for name in p.profile.search))
    )
    seeds = [FIRST_SEED + k for k in range(n_seeds)]
    facts = {
        "run_id": run_id,
        "openings_file": portable_path(str(openings_path.resolve()), session.root),
        "openings_sha256": sha256_text(text),
        "n_openings": len(openings),
        "profiles": profile_names,
        "seeds": seeds,
        **({"scales": scales} if scales is not None else {}),
        "split_rule": SPLIT_RULE,
        "trim_rule": TRIM_RULE,
        **({"documents": searched} if searched else {}),
    }
    log = LogFile(run_dir / "calls.jsonl")
    log.append({"type": "run", **facts, "client": client_git(), "machine": machine()})

    # Group the calls by backend, model, context size and, on llama.cpp, steering,
    # so each server starts once.
    def loaded(unit: tuple[str, float | None]) -> tuple[str, str | None, str, int, tuple | None]:
        profile = units[unit].profile
        ctx_size = session.ctx_size_for(profile).value
        steer = session.start_steering(profile, profile.settings)
        key = start_key(steer) if profile.backend == "llama.cpp" else None
        return profile.backend, profile.device, units[unit].model.name, ctx_size, key

    groups = list(dict.fromkeys(loaded(unit) for unit in units))
    order = sorted(units, key=lambda unit: groups.index(loaded(unit)))
    total = len(openings) * len(units) * n_seeds
    replies: dict[tuple[int, tuple[str, float | None], int], Reply] = {}
    # Searched once per opening and profile, and the same block sent with every seed.
    blocks: dict[tuple[int, str], dict[str, Any]] = {}
    warned: set[str] = set()
    started: set[tuple[str, str | None, str, int, tuple | None]] = set()  # what this run has loaded

    def warn(message: str) -> None:
        if message not in warned:  # each warning once; they never contain reply text
            warned.add(message)
            write(f"\n! {message}\n")

    starts = f"{len(groups)} model start{'s' if len(groups) > 1 else ''}"
    write(f"Run {run_id}: {total} calls, {starts}.\n")
    for unit in order:
        name, scale = unit
        model = loaded(unit)
        at = "" if scale is None else f" at strength {scale}"
        for i, opening in enumerate(openings, 1):
            for seed in seeds:
                where = f"opening {i}, profile {name}{at}, seed {seed}"
                try:
                    conversation = session.new_conversation(
                        units[unit], log=log, run={"run_id": run_id, "opening": i}
                    )
                    if conversation.started_server is not None:
                        if model in started:
                            raise RunError(
                                f"{model[2]} ({model[0]}) restarted during the run (before "
                                f"{where}), so its calls didn't all use one server."
                            )
                        started.add(model)
                        for warning in conversation.started_server.get("warnings", []):
                            warn(warning)
                    for warning in conversation.warnings:  # e.g. unread template_kwargs
                        warn(warning)
                    if (i, name) not in blocks:
                        blocks[i, name] = session.block(
                            as_sent(opening, units[unit].profile), where="run"
                        )
                        changed = [
                            d["name"]
                            for d in blocks[i, name].get("found", {}).get("documents", [])
                            if d["build_id"] != searched[d["name"]]
                        ]
                        if changed:
                            raise RunError(
                                f"{joined(changed)} changed during the run (before {where}), "
                                "so its openings weren't all searched in one build."
                            )
                    block = blocks[i, name]
                    sent = as_sent(opening, units[unit].profile)
                    outcome = session.say(sent, seed=Setting(seed, "run"), block=block)
                except (ContextError, BackendError, ConfigError) as e:
                    # a search refusal in a run's words, its commands
                    is_search = isinstance(e, SearchRefused)
                    said = e.terminal if is_search else str(e)
                    raise RunError(f"{where.capitalize()}: {said}") from e
                except KeyboardInterrupt as e:
                    raise RunError(f"Interrupted (Ctrl-C) during {where}.") from e
                call = outcome.record
                # A prefill the format can't place is the run's own setting, not a fault in
                # the call: it's logged and named, like the flags below.
                failed = [
                    f
                    for f in call["flags"]
                    if f.startswith("check_failed:") and f != "check_failed:prefill_placed"
                ]
                if call["stop_type"] == "cancelled":
                    raise RunError(f"Cancelled (Ctrl-C) during {where}.")
                if failed:
                    raise RunError(f"Call {call['call_id']} ({where}) failed: {joined(failed)}.")
                if call["flags"]:  # flag names only, never reply text
                    warn(f"{call['call_id']} ({where}): flags: {', '.join(call['flags'])}")
                for warning in outcome.warnings:
                    warn(warning)
                assert outcome.turn is not None  # a call that wasn't cancelled has its turn
                replies[i, unit, seed] = Reply(  # the turn's text: a thinking reply's answer
                    name,
                    scale,
                    seed,
                    call["call_id"],
                    conversation.conversation_id,
                    outcome.turn.text,
                )
                write(f"\r{len(replies)}/{total}")
    write("\n")
    notices: dict[int, str] = {}  # key.json keeps them too, for whoever unblinds
    for i in range(1, len(openings) + 1):  # the confound a reader of blind.md must know
        got = {  # a profile that doesn't search got none
            name: [p["id"] for p in blocks[i, name].get("found", {}).get("parts", [])]
            for name in profile_names
        }
        if (notice := parts_differ(i, got, prepared)) is not None:
            notices[i] = notice
            warn(notice)

    shuffle_seed = secrets.randbelow(2**32)
    rng = random.Random(shuffle_seed)
    blind: list[str] = []
    key_openings: list[dict[str, Any]] = []
    for i, opening in enumerate(openings, 1):
        group = [replies[i, unit, seed] for unit in units for seed in seeds]
        rng.shuffle(group)
        labels = {label(k): reply for k, reply in enumerate(group)}
        key_openings.append(
            {
                "opening": i,
                "labels": {
                    tag: {
                        "profile": r.profile,
                        **({"steering_scale": r.scale} if r.scale is not None else {}),
                        "seed": r.seed,
                        "call_id": r.call_id,
                        "conversation_id": r.conversation_id,
                    }
                    for tag, r in labels.items()
                },
            }
            | ({"notice": notices[i]} if i in notices else {})
        )
        blind.append(f"# Opening {i}\n\n{opening.strip()}\n")
        for tag, r in labels.items():
            blind.append(f"## {tag}\n\n{r.text.strip()}\n\nRating:\nNote:\n")
    key = {
        **facts,
        "shuffle_seed": shuffle_seed,
        "shuffle_rule": SHUFFLE_RULE if scales is None else SCALED_SHUFFLE_RULE,
        "calls": "calls.jsonl",
        "openings": key_openings,
    }
    key_text = json.dumps(key, indent=2, ensure_ascii=False) + "\n"
    write_text_atomic(run_dir / "key.json", key_text, private=True)
    blind_path = run_dir / "blind.md"
    write_text_atomic(blind_path, "\n".join(blind), private=True)
    return blind_path
