"""One click: the profile that makes a target's vector, the target's steered copy
and its writer, and `/steer`, which chains a draft, its check, the save, the make, the
profile and the open."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import math
import os
import re
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn

from clarity_chat import maker as mk
from clarity_chat import steering
from clarity_chat.backends import BackendError
from clarity_chat.files import NotPlain, local_path, write_new
from clarity_chat.maker import toml_string
from clarity_chat.profiles import (
    ConfigError,
    ModelEntry,
    NotFetched,
    Profile,
    SteeringTable,
    differences,
    load_defaults,
    load_models,
    load_profile,
    shown,
)
from clarity_chat.profiles import joined as listed

if TYPE_CHECKING:
    from collections.abc import Callable

    from clarity_chat.commands import Commands, Emit

SHIPPED_PAIR = ("gemma-4-e4b-official", "gemma-4-e4b")  # the maker's model, the target's
OFFICIAL_TARGET = "gemma-4-e4b-official"  # one click's default target where its weights fit
# A copy may differ from its target in these fields only.
COPY_CHANGES = {"name", "path", "toml_text", "description", "steering", "settings", "raw_settings"}
# A table's header, where the top level ends; not a line of a multi-line array. Each line
# may end in CRLF: its \r is kept, and an added line ends in \n, which TOML takes mixed.
TABLE = re.compile(r"^[ \t]*\[\[?[\w.\"' -]+\]\]?[ \t]*(#[^\r\n]*)?\r?$", re.MULTILINE)
SETTINGS = re.compile(r"^\[settings\][ \t]*(#[^\r\n]*)?\r?$", re.MULTILINE)
DESCRIPTION = re.compile(r"^description\s*=[^\r\n]*", re.MULTILINE)


def maker_for(root: Path, target: Profile, defaults: dict[str, Any]) -> Profile:
    """The one unsteered Transformers chat profile that reads the same prompt as `target`, in
    profiles/ or local/profiles/: an untracked one, or a tracked one when none is (tracked
    ones that differ only in description and tracking count once). A profile that doesn't
    load stops the search, since it could be the maker. A target that is itself an unsteered
    Transformers chat profile is its own maker, whatever else reads its prompt. A target
    in another mode is refused first, since no profile reads its prompt."""
    if target.mode != "chat":
        raise ConfigError(
            f"{target.name} is in {target.mode} mode; one click steers a chat-mode profile."
        )
    if target.backend == "transformers" and target.steering is None:
        return target
    models = load_models(root)

    def prompt(profile: Profile) -> tuple | None:
        model = models.get(profile.model)
        if profile.mode != "chat" or model is None:
            return None
        tokenizer = (model.tokenizer_repo, model.tokenizer_revision)
        template = (profile.template_repo, profile.template_revision)
        return (
            tokenizer,
            template if profile.template_repo else tokenizer,
            profile.template_kwargs,
            profile.template_date,  # as written: a template that writes the date writes it
            profile.system,
            profile.priming_messages,
        )

    wanted = prompt(target)
    untracked, tracked = [], []
    for folder in (root / "profiles", root / "local" / "profiles"):
        for path in sorted(folder.glob("*.toml")):
            try:
                profile = load_profile(root, path.stem, defaults)
            except (ConfigError, OSError, UnicodeDecodeError) as e:
                # It could be the maker: choosing another without it would be a silent fallback.
                raise ConfigError(
                    f"Clarity can't tell which profile makes {target.name}'s vector, because "
                    f"{shown(path.relative_to(root).as_posix())} can't be read: "
                    f"{shown(str(e).rstrip('.'))}. Fix it, or move it out of its folder."
                ) from e
            if profile.backend == "transformers" and profile.steering is None:
                if wanted is not None and prompt(profile) == wanted:
                    (tracked if profile.track else untracked).append(
                        (path.relative_to(root).as_posix(), profile)
                    )
    # A copy /track wrote reads the same prompt, but it copies the maker; a tracked profile
    # makes the vector only when no untracked one reads the prompt. Tracked twins that
    # differ only in description and tracking make the same vector, since a make reads the
    # prompt untracked: in each such group, the one with fewest tables stands for them.
    found = untracked
    if not untracked:
        for entry in sorted(tracked, key=lambda entry: len(entry[1].track)):
            if all(differences(kept, entry[1], TRACK_CHANGES) for _, kept in found):
                found.append(entry)
    if not found:
        raise ConfigError(no_maker(root, target, models))
    if len(found) > 1:
        raise ConfigError(too_many_makers(target.name, sorted(path for path, _ in found)))
    return found[0][1]


def no_maker(root: Path, target: Profile, models: dict[str, ModelEntry]) -> str:
    """The refusal when no profile can make `target`'s vector, with how to make one. When the
    Transformers backend would refuse the target's model, a copy on it can't be the maker, so
    the copy goes on a model the backend loads with the same tokenizer, which reads the same
    prompt. A target file steering hasn't been checked on is refused first: no maker helps."""
    from clarity_chat.models import no_bf16_weights, no_bf16_why

    name = target.name
    lead = (
        f"No unsteered Transformers chat profile reads the same prompt as {name}, so Clarity "
        "can't make its vector."
    )
    model = models.get(target.model)
    if model is not None and target.backend == "llama.cpp":
        if refused := unchecked_file(root, model):
            return refused
    why = None if model is None else no_bf16_why(model.name, model.route, model.quantization)
    if model is None or why is None:
        return (
            f"{lead} To make one, copy {name}'s profile into local/profiles/ under a new name, "
            'with backend = "transformers" and no [steering] table.'
        )
    tokenizer = (model.tokenizer_repo, model.tokenizer_revision)
    loads = [
        m
        for m in models.values()
        if (m.tokenizer_repo, m.tokenizer_revision) == tokenizer and no_bf16_weights(m) is None
    ]
    if not loads:
        return (
            f"{lead} {why} No model in models.toml or local/models.toml has {model.name}'s "
            "tokenizer with weights the Transformers backend loads. Steering runs on models whose "
            f"config.json has model_type {listed(steering.MODEL_TYPES, 'or')}. If such weights "
            f"exist, give local/models.toml an entry for them with {model.name}'s tokenizer_repo "
            f"and tokenizer_revision, then copy {name}'s profile into local/profiles/ under a new "
            'name, with backend = "transformers", that model and no [steering] table.'
        )
    # A model from the tokenizer's own repo is most likely the target's own weights; a fine-tune
    # or a base model with the same tokenizer is named only when no such model is listed.
    twins = [m.name for m in loads if m.repo == model.tokenizer_repo] or [m.name for m in loads]
    # No fetch line: once the copy exists, Steer gives the fetch after its memory check.
    if len(twins) > 1:  # in models.toml's order, then yours
        return (
            f"{lead} {why} {listed(twins)} have the same tokenizer, and the Transformers backend "
            f"loads their weights. To make one, copy {name}'s profile into local/profiles/ under "
            'a new name, with backend = "transformers", model set to one of them and no '
            "[steering] table."
        )
    return (
        f"{lead} {why} {twins[0]} has the same tokenizer, and the Transformers backend loads its "
        f"weights. To make one, copy {name}'s profile into local/profiles/ under a new name, "
        f'with backend = "transformers", model = "{twins[0]}" and no [steering] table.'
    )


def unchecked_file(root: Path, model: ModelEntry) -> str | None:
    """The refusal `file_config` gives for the model's GGUF, when it's on disk and steering
    hasn't been checked on its architecture. None when it isn't there or can't be read: the
    steps after the maker say so."""
    from clarity_chat.models import lock_entry, weights_path

    try:
        facts = steering.model_file(weights_path(root, lock_entry(root, model)))
    except ConfigError:
        return None
    try:
        steering.file_config(facts, None)
    except ConfigError as e:
        return str(e)
    return None


def too_many_makers(target: str, paths: list[str]) -> str:
    """The refusal for more than one maker, naming them all. When one is shipped, the ones
    to move are yours in local/profiles/, since moving a shipped file would change the
    install."""
    n = len(paths)
    count = (
        ("Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")[n - 2] if n < 10 else n
    )

    shipped = [path for path in paths if path.startswith("profiles/")]
    yours = [path for path in paths if path not in shipped]
    if len(shipped) == 1:
        move = (
            f"{shown(yours[0])} out of its folder"
            if len(yours) == 1
            else f"{listed(yours)} out of their folder"
        )
    else:
        move = (
            "one of them out of its folder"
            if n == 2
            else "all but one of them out of their folders"
        )
    return (
        f"{count} profiles can make {target}'s vector: {listed(paths)} "
        f"{'both' if n == 2 else 'all'} read the same prompt as {target}. Clarity needs "
        f"exactly one, so move {move}."
    )


def steered_description(vector: str, pairs: str, maker: str, description: str) -> str:
    """The steered profile's description: the pairs' description's lines
    joined by single spaces, since a profile's is one line. The pairs file keeps it as
    written."""
    return f"Steered by {vector}, made from {pairs} on {maker}: {joined(description)}"


def joined(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())


def steered_profile_text(
    root: Path,
    target: Profile,
    vector: str,
    digest: str,
    block: int,
    scale: float,
    description: str,
) -> str:
    """The target's file, byte for byte, with three changes: its description
    line replaced (or one added first), steering_scale added under [settings] (or the
    table added), and a [steering] table appended. Loaded back and compared with the
    target, so a copy that would read differently is refused here, before anything is made.
    `digest` may be a placeholder, so the first checks can try it before the draft. The check
    step doesn't try it again: only the description differs, and joined and toml_string
    always write one that loads."""

    def refused(reason: str) -> ConfigError:
        return ConfigError(f"{target.name} can't be copied into a steered profile: {reason}.")

    if target.steering is not None:
        raise refused("it's steered already")
    if target.files:
        raise refused("it reads a file with { file = … }")
    text = target.toml_text
    top = TABLE.search(text)
    head, rest = (text[: top.start()], text[top.start() :]) if top else (text, "")
    inline = re.search(r"^settings\s*[=.]", head, re.MULTILINE)
    if inline or (target.raw_settings and not SETTINGS.search(rest)):
        raise refused("its settings aren't a [settings] table")
    one_line = joined(description)
    text = described(text, one_line)
    strength = f"steering_scale = {float(scale)!r}"
    if SETTINGS.search(text):
        text = SETTINGS.sub(lambda m: f"{m.group(0)}\n{strength}", text, count=1)
    else:
        text += f"\n[settings]\n{strength}\n"
    text += f'\n[steering]\nfile = {toml_string(vector)}\nsha256 = "{digest}"\nlayers = [{block}]\n'
    copy = loaded_back(root, target, text, refused)
    expected = (one_line, SteeringTable(vector, digest, [block]), float(scale))
    found = (copy.description, copy.steering, copy.raw_settings.get("steering_scale"))
    differ = differences(target, copy, COPY_CHANGES) + (
        ["description or steering"] if found != expected else []
    )
    if differ:
        raise refused(f"its copy reads differently ({', '.join(differ)})")
    return text


def described(text: str, description: str) -> str:
    """A profile's text with its description line replaced, or one added first, and ending
    in a newline."""
    top = TABLE.search(text)
    head, rest = (text[: top.start()], text[top.start() :]) if top else (text, "")
    line = f"description = {toml_string(description)}"
    if DESCRIPTION.search(head):
        head = DESCRIPTION.sub(lambda m: line, head, count=1)
    else:
        head = f"{line}\n{head}"
    text = head + rest
    return text if text.endswith("\n") else text + "\n"


def loaded_back(
    root: Path, target: Profile, text: str, refused: Callable[[str], ConfigError]
) -> Profile:
    """A copy's text loaded as a log would hold it, to compare with the target: a line the
    edits misread shows here, before anything is made or written."""
    logged = {"path": target.path.as_posix(), "toml": text, "files": {}}
    try:
        return load_profile(root, target.name, load_defaults(root), logged=logged)
    except ConfigError as e:
        raise refused(f"its copy doesn't load ({e})") from None


# A tracked copy may differ from its target in these fields only.
TRACK_CHANGES = {"name", "path", "toml_text", "description", "track"}


def tracked_profile_text(
    root: Path, target: Profile, vector: str, digest: str, block: int, description: str
) -> str:
    """The target's file, byte for byte, with its description line replaced and a [[track]]
    table appended; a steered target keeps its [steering]. Loaded back and compared with
    the target, as a steered copy is."""

    def refused(reason: str) -> ConfigError:
        return ConfigError(f"{target.name} can't be copied into a tracked profile: {reason}.")

    if target.files:
        raise refused("it reads a file with { file = … }")
    if any(table.file == vector for table in target.track):
        raise refused(f"it tracks {vector} already")
    one_line = joined(description)
    text = described(target.toml_text, one_line)
    text += f'\n[[track]]\nfile = {toml_string(vector)}\nsha256 = "{digest}"\nlayers = [{block}]\n'
    copy = loaded_back(root, target, text, refused)
    expected = (one_line, (*target.track, SteeringTable(vector, digest, [block])))
    differ = differences(target, copy, TRACK_CHANGES) + (
        ["description or tracking"] if (copy.description, copy.track) != expected else []
    )
    if differ:
        raise refused(f"its copy reads differently ({', '.join(differ)})")
    return text


def write_profile(root: Path, name: str, text: str, record: str, tried: bool = False) -> str:
    """The steered or tracked profile, as local/profiles/NAME.toml in normal mode (it holds
    no pair), through no link and never replacing a profile in either folder. When its name
    was taken meanwhile, the refusal says what's kept: the made vector's record, or the
    try's (`tried`)."""

    def appeared(path: str) -> str:
        kept = (
            f"tried. The try's record is {record}."
            if tried
            else f"made. The vector is made; its lines to add are in its record, {record}."
        )
        return f"Didn't write the profile: {path} appeared while the vector was {kept}"

    shown_path = f"local/profiles/{name}.toml"
    for taken in (root / "profiles" / f"{name}.toml", root / shown_path):
        if taken.exists() or taken.is_symlink():
            raise ConfigError(appeared(taken.relative_to(root).as_posix()))
    try:
        path = local_path(root, "profiles", f"{name}.toml")
    except NotPlain as e:
        raise ConfigError(e.sentence("write there" if e.folder else "replace it")) from None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        write_new(path, text.encode("utf-8"))
    except FileExistsError:
        raise ConfigError(appeared(shown_path)) from None
    except OSError as e:
        raise ConfigError(f"Can't write {shown_path}: {e.strerror or e}.") from None
    return shown_path


def wrote_line(path: str, target: str, scale: float, block: int) -> str:
    """The notice after the profile step: the file written, its target, strength and block."""
    return f"Wrote {path}: {target} with the vector at strength {float(scale)!r}, block {block}."


def weights_note(maker_model: str, target_model: str) -> str | None:
    """The open step's last line: what is known of a vector made on one model's weights and added
    to another's. None when they're the same model."""
    if (maker_model, target_model) == SHIPPED_PAIR:
        return (
            "The vector was made on Google's official weights and is added to the Q4_0 file "
            "this chat runs. One test looked at the first token only, and there the two "
            "followed it alike. Compare replies to see how it does here."
        )
    if maker_model == target_model:
        return None
    return (
        f"The vector was made on {maker_model}'s weights and is added to {target_model}; "
        "nobody has tested how alike they respond."
    )


# --- /steer ------------------------------------------------------------------------------

# The written steering_scale. In a live run on Gemma 4 E4B (block 21), brevity, formal and
# cheerful steered visibly at 1.0 on the Q4_0 file and the official weights; at 2.0, brevity's
# replies already broke into fragments.
STRENGTH = 1.0
TORCH_GB = 0.15  # `--extra hf`'s download: uv.lock's torch wheel for macOS (139 MB) and its deps
SYNC = "uv sync --locked --inexact --no-dev --extra hf"  # keeps a setup install's packages
REINSTALL = f"{SYNC} --reinstall-package torch"  # the lock's torch, whatever is there now


def torch_wont_import(e: BaseException, then: str) -> str:
    """Why torch, found, won't import (after an interrupted sync, or with a wheel built for a
    newer macOS), and the line that reinstalls it, run as `then` says."""
    from clarity_chat.models import import_reason

    return (
        f"Clarity couldn't import torch ({import_reason(e)}). To reinstall it, {then}: {REINSTALL}"
    )


STOPPED_DRAFTING = "Stopped while drafting: nothing was saved. The draft chat is in Chats."
STOPPED_FIRST = "Stopped before it started: nothing was made."


def stopped_drafting() -> NoReturn:
    raise ConfigError(STOPPED_DRAFTING)


def taken(path: str) -> str:
    return f"{path} exists. Choose another name: one click never replaces a file."


def taken_names(root: Path, maker: str, target: str) -> dict[str, str]:
    """The names one click with a drafter refuses as taken for this maker and target: a
    pairs file, a vector or its record, or the steered profile, none of which it replaces.
    Each maps to the file found, in the order the click checks them, so the page names
    the one the click would. In lower case, since a Mac's disk takes Brief.toml for
    brief.toml; the path keeps the file's own case. Read through no link, as the click
    writes through none."""
    for folder in ("pairs", "vectors", "profiles"):
        mk.local_folder(root, folder)
    found: dict[str, str] = {}

    def add(folder: Path, suffix: str) -> None:
        for p in sorted(folder.glob(f"*{suffix}")):
            found.setdefault(p.name.removesuffix(suffix).lower(), p.relative_to(root).as_posix())

    add(root / "local" / "pairs", ".toml")
    for suffix in (".gguf", ".json"):
        add(root / "local" / "vectors", f"-{maker}{suffix}")
    for folder in ("profiles", "local/profiles"):
        add(root / folder, f"-{target}.toml")
    return dict(sorted(found.items()))


def torch_installed() -> bool:
    """Whether torch can be imported, without importing it."""
    return importlib.util.find_spec("torch") is not None


def memory_refusal_for(root: Path, profile: Profile) -> str | None:
    """The refusal for a Transformers profile on MPS whose model's weights, by the lock's
    sizes or else its folder's, are larger than Metal's recommended maximum. None otherwise,
    and when torch isn't installed: with no torch, Clarity makes no memory claim."""
    if profile.backend != "transformers" or profile.device != "mps" or not torch_installed():
        return None
    from clarity_chat.backends.transformers_hf import memory_refusal
    from clarity_chat.models import weight_size

    size = weight_size(root, profile.model)
    try:
        return memory_refusal(profile.model, size)
    except (ImportError, OSError) as e:  # found but broken
        then = "quit Clarity and run this in Clarity's folder, then start Clarity again"
        raise ConfigError(torch_wont_import(e, then)) from None


def fits(root: Path, profile: Profile) -> bool:
    """Whether `profile`'s weights pass memory_refusal_for's check, fetched or not: one
    click's default target is OFFICIAL_TARGET where they do. Unlike the refusal, a figure
    that isn't known doesn't pass: no torch, a torch that won't import, no size, or no Metal
    limit means no claim."""
    if profile.backend != "transformers" or profile.device != "mps" or not torch_installed():
        return False
    from clarity_chat.backends.transformers_hf import metal_limit
    from clarity_chat.models import weight_size

    size = weight_size(root, profile.model)
    if size is None:
        return False  # before metal_limit, so torch isn't imported
    try:
        limit = metal_limit()
    except (ImportError, OSError):  # found but broken: models.gpu_limit names it elsewhere
        return False
    return limit is not None and size <= limit


def download_gb(root: Path, model: str) -> float | None:
    """The maker's weight files' size in GB (models.weight_size); None when it isn't known."""
    from clarity_chat.models import weight_size

    size = weight_size(root, model)
    return None if size is None else size / 1e9


def setup_lines(root: Path, fetch: str | None, torch: bool) -> list[str]:
    """The one-time setup: what to run, in the root's folder, then a restart. The
    total is left out when a size isn't known."""
    size = download_gb(root, fetch) if fetch else 0.0
    total = None if size is None else size + (0.0 if torch else TORCH_GB)
    mac = "" if torch else " on a Mac"  # torch's wheel is the Mac's; Linux's is larger
    amount = "" if total is None else f" ({total:.1f} GB to download{mac})"
    return [
        f"Before the first click, this needs a one-time setup{amount}. Quit Clarity, then run "
        "in a terminal:",
        f"cd {shlex.quote(str(root))}",
        *([] if torch else [SYNC]),
        *([f"uv run --locked --no-dev clarity fetch {fetch}"] if fetch else []),
        "Start Clarity again.",
    ]


@dataclasses.dataclass
class Checked:
    """What the first checks found, for the steps."""

    name: str
    drafter: str | None
    target: Profile
    maker: Profile
    reply: Any  # the chat's reply the second form goes on from, if it does
    block: int
    prepared: Any


def click(c: Commands, args: str, emit: Emit) -> dict[str, Any]:
    """`/steer NAME DRAFTER TARGET` and a description, or `/steer NAME TARGET`:
    the first checks, then draft, check, save, make, profile and open."""
    if c.cancel_event is not None and c.cancel_event.is_set():  # kept while it waited
        raise ConfigError(STOPPED_FIRST)
    first, _, rest = args.strip().partition("\n")  # names from the first line only
    words, description = first.split(), rest.strip()
    if not (len(words) == 3 and description) and not (len(words) == 2 and not description):
        raise ConfigError(  # literal, as the refusal tripwire reads a raise's own sentence
            "Usage: /steer NAME DRAFTER TARGET, then the description on the next lines; "
            "or /steer NAME TARGET"
        )
    ok = first_checks(c, words)
    session, root = c.session, c.session.root
    pairs_file = f"local/pairs/{ok.name}.toml"

    def step(name: str, **extra: Any) -> None:
        with c.progress:
            c.step = name
        emit({"event": "steer", "step": name, **extra})

    reply, draft = ok.reply, None
    if ok.drafter is not None:
        reply = drafted(c, ok.drafter, description, emit)
    if reply is not None:
        chat = session.conversation
        assert chat is not None
        draft = {"conversation_id": chat.conversation_id, "call_id": reply.call_id}
    step("check")
    call = None
    if reply is not None:
        chat = session.conversation
        assert chat is not None and reply.call_id is not None
        call = chat.calls[reply.call_id]  # the reply's own stop and limit
    try:
        if call is None:
            path, data = mk.read_named(root, ok.name)
            pairs = mk.parse_pairs(data, path)
        else:
            limit = call["settings"]["max_tokens"]["value"]
            pairs = mk.check_draft(reply.text, call["stop_type"], limit, call["flags"])
        mk.render_pairs(ok.prepared, pairs, session.ctx_size_for(ok.prepared.profile).value)
    except ConfigError as e:
        if reply is None:
            raise
        raise ConfigError(f"The draft didn't pass the check, so nothing was made: {e}") from None
    if reply is not None:
        step("save")
        try:
            mk.save_named(root, ok.name, reply.text, replace=False)
        except FileExistsError:
            raise ConfigError(taken(pairs_file)) from None
        emit({"event": "notice", "text": f"Saved {pairs_file}."})
    step("make")
    from clarity_chat.commands import _start, make_in_chat, named_profile

    try:
        made = make_in_chat(c, ok.name, ok.maker.name, emit)
    except (ConfigError, BackendError) as e:
        where = f"saved as {pairs_file}" if reply is not None else f"in {pairs_file}, as they were"
        raise ConfigError(f"{e} The pairs are {where}.") from e
    step("profile")
    digest = hashlib.sha256((root / made.vector).read_bytes()).hexdigest()
    said = steered_description(made.vector, pairs_file, ok.maker.name, made.pairs["description"])
    text = steered_profile_text(root, ok.target, made.vector, digest, ok.block, STRENGTH, said)
    profile = f"{ok.name}-{ok.target.name}"
    written = write_profile(root, profile, text, made.record)
    emit({"event": "notice", "text": wrote_line(written, ok.target.name, STRENGTH, ok.block)})
    step("open")
    try:
        opened = _start(c, named_profile(c, profile), emit)
    except (ConfigError, BackendError) as e:
        raise ConfigError(
            f"{e} The profile {profile} is written; choose it in the picker to try again."
        ) from e
    return {
        "name": ok.name,
        "draft": draft,
        "pairs": {"path": pairs_file, "count": math.prod(made.pairs["counts"].values())},
        "vector": made.vector,
        "record": made.record,
        "profile": profile,
        "conversation_id": opened["conversation_id"],
        "ended": made.ended,
        "readout": made.readout,
        "warnings": opened["warnings"],
        "weights_note": weights_note(ok.maker.model, ok.target.model),  # its own line
    }


def drafted(c: Commands, drafter: str, description: str, emit: Emit) -> Any:
    """The draft step: a new chat on the drafter, and the prompt with the description sent
    as its first message, an ordinary call that Stop cancels. Returns the reply's turn."""
    from clarity_chat.commands import SENTENCES, _start, named_profile
    from clarity_chat.session import CancelledBeforeReply

    with c.progress:  # /state names the step while the drafter loads
        c.step = "draft"
    emit({"event": "notice", "text": f"Drafting with {drafter} in a new chat."})
    started = _start(c, named_profile(c, drafter), emit)
    dropped = ", ".join(shown(a["name"]) for a in started.get("dropped", []))
    for line in [
        *started["warnings"],
        *([SENTENCES["not_kept"].format(names=dropped)] if dropped else []),
        *([started["search_not_kept"]] if "search_not_kept" in started else []),
    ]:  # as a new chat says them
        emit({"event": "notice", "text": line})
    emit({"event": "steer", "step": "draft", "conversation_id": started["conversation_id"]})
    cancel = c.cancel_event  # a Stop while the model loaded is said by say
    session = c.session
    try:
        result = c.call(emit, lambda **kw: session.say(mk.fill(description), **kw))
    except CancelledBeforeReply:
        stopped_drafting()
    if result["call"].get("stop_type") == "cancelled" or (cancel is not None and cancel.is_set()):
        stopped_drafting()
    assert session.conversation is not None
    return session.conversation.current_reply("steer from")


def first_checks(c: Commands, words: list[str]) -> Checked:
    """Everything that can refuse the click before anything runs: the
    open chat, the model and the files stay as they were."""
    from clarity_chat.commands import is_profile_name, named_profile

    name, *names = words
    mk.check_name(name)  # as the save step would refuse it
    if not all(is_profile_name(n) for n in names):
        raise ConfigError(
            "/steer takes profile names from profiles/ or local/profiles/, not paths."
        )
    for n in names:
        named_profile(c, n)  # "not found" as /profile says it
    session, root = c.session, c.session.root
    drafter = names[0] if len(names) == 2 else None
    target = load_profile(root, names[-1], session.defaults)
    try:
        maker, held = maker_for(root, target, session.defaults), None
    except ConfigError as e:  # a taken name is said first
        maker, held = None, e
    pairs_file = f"local/pairs/{name}.toml"
    from_file = drafter is None and os.path.lexists(root / pairs_file)
    names_used = [] if from_file else [pairs_file]
    if maker is not None:  # the vector's name is the maker's
        gguf = mk.vector_path(root, name, maker.name)
        mk.check_vector_name(gguf)  # as the make would refuse it
        vector = gguf.relative_to(root).as_posix()
        names_used += [vector, vector.removesuffix(".gguf") + ".json"]
    profile = f"{name}-{target.name}.toml"
    names_used += [f"profiles/{profile}", f"local/profiles/{profile}"]
    for folder in ("pairs", "vectors", "profiles"):  # each step's writes, before the draft
        mk.local_folder(root, folder)
    for path in names_used:
        if os.path.lexists(root / path):
            raise ConfigError(taken(path))
    if held is not None:
        raise held
    assert maker is not None
    reply = None
    if drafter is None and not from_file:
        chat = session.conversation
        reply = chat.turns.get(chat.head) if chat is not None and chat.head else None
        if reply is None or reply.role != "assistant":
            raise ConfigError(
                f"{pairs_file} doesn't exist and the current turn isn't a reply, so there's "
                "nothing to steer from."
            )
    drafting = load_profile(root, drafter, session.defaults) if drafter is not None else None
    if drafting is not None and drafting.mode != "chat":
        raise ConfigError(
            f"{drafter} is in {drafting.mode} mode; a draft needs a chat-mode profile."
        )
    steered_profile_text(root, target, vector, "0" * 64, 1, STRENGTH, "A placeholder.")
    found = gathered(c, maker, drafter, target)
    if found.missing:
        raise ConfigError("\n".join(found.missing))
    assert found.maker_weights is not None and found.target_weights is not None
    config = matched(maker, found.maker_weights, target, found.target_weights)
    prepared = mk.prepare(session, maker.name)  # the tokenizer, for the check step
    # The readout's middle block: block 21 on Gemma 4 E4B, where a live run steered visibly.
    block = steering.middle_block(steering.size_section(config)["num_hidden_layers"])
    return Checked(name, drafter, target, maker, reply, block, prepared)


class Gathered(NamedTuple):
    """The setup lines, which the first checks refuse with, and the page can show before a
    click: torch and the maker's weights as a one-time setup, then the maker's weights if
    they're larger than the GPU can use, then any drafter or target not fetched. Empty when
    nothing is missing. `refused` says the first line is that refusal, which no setup
    clears."""

    missing: list[str]
    maker_weights: Path | None
    target_weights: Path | None
    refused: bool = False


def gathered(c: Commands, maker: Profile, drafter: str | None, target: Profile) -> Gathered:
    """Everything missing, at once, as Gathered's lines; nothing is said."""
    session = c.session
    problems: list[str] = []

    def weights(name: str, backend: str | None = None) -> Path | None:
        try:
            profile, _, entry = session.profile_for(name)
            return session.weights_for(backend or profile.backend, entry)
        except ConfigError as e:
            # The setup's fetch brings this model.
            fetched_by_setup = isinstance(e, NotFetched) and e.model == fetch
            # The maker's refusal is said first, so it isn't added again here.
            if not fetched_by_setup and str(e) not in (*problems, refusal):
                problems.append(str(e))
            return None

    # Before a fetch too, from the lock's sizes, so nobody downloads weights to be refused.
    refusal = memory_refusal_for(session.root, maker)
    fetch, maker_weights = None, None
    try:
        _, _, entry = session.profile_for(maker.name)
    except NotFetched as e:
        if e.model != maker.model or e.missing is not None:
            raise
        fetch = maker.model
    except ConfigError as e:
        if str(e) != refusal:
            raise
    else:
        try:
            maker_weights = session.weights_for("transformers", entry)
        except ConfigError:
            fetch, maker_weights = maker.model, None
    if drafter is not None:
        weights(drafter)
    target_weights = weights(target.name)
    torch = torch_installed()
    setup = setup_lines(session.root, fetch, torch) if fetch or not torch else []
    # A refusal replaces the setup: torch is installed, so it would only fetch the weights.
    missing = [refusal, *problems] if refusal else [*setup, *problems]
    return Gathered(missing, maker_weights, target_weights, refused=bool(refusal))


def matched(maker: Profile, maker_weights: Path, target: Profile, target_weights: Path) -> dict:
    """The maker's model and the target's file agree in type, width and block count, read
    from config.json and the GGUF's header as `load_vector` reads them (no weights load).
    Returns the maker's config."""
    from clarity_chat.session import model_config

    config = model_config(maker_weights)
    if target.backend == "llama.cpp":
        facts = steering.model_file(target_weights)
        theirs = steering.file_config(facts, config.get("model_type"))
    else:
        theirs = model_config(target_weights)
    ours, other = steering.size_section(config), steering.size_section(theirs)
    for what, a, b in (
        ("type", config["model_type"], theirs["model_type"]),
        ("width", ours.get("hidden_size"), other.get("hidden_size")),
        ("block count", ours.get("num_hidden_layers"), other.get("num_hidden_layers")),
    ):
        if a != b:
            raise ConfigError(
                f"{maker.name}'s model and {target.name}'s file don't match ({what} {a} "
                f"against {b}), so a vector made on one can't steer the other."
            )
    return config
