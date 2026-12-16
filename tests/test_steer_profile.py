"""The maker for a chat profile, the steered profile's text and its writer, and
the shipped `gemma-4-e4b-official` profile. Every root is a scratch copy of the shipped
files: nothing reads local/."""

from __future__ import annotations

import dataclasses
import importlib
import os
import shutil
import stat
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from clarity_chat import files
from clarity_chat.profiles import (
    ConfigError,
    SteeringTable,
    load_defaults,
    load_profile,
    read_models,
)
from tests.conftest import REPO
from tests.test_pairs_command import symlink

OFFICIAL = REPO / "profiles" / "gemma-4-e4b-official.toml"
VECTOR = "local/vectors/brief-gemma-4-e4b-official.gguf"
DIGEST = "0" * 64  # the check step's placeholder
RECORD = "local/vectors/brief-gemma-4-e4b-official.json"
# The fields a steered copy may change; every other field equals the target's.
CHANGED = {"name", "path", "toml_text", "description", "steering", "settings", "raw_settings"}


def steer() -> ModuleType:
    try:
        return importlib.import_module("clarity_chat.steer")
    except ModuleNotFoundError:
        raise AssertionError("no clarity_chat.steer module") from None


def shipped(root: Path) -> Path:
    """A scratch root with the shipped config, profiles and the prompts they read, and no
    local/."""
    for name in ("defaults.toml", "server.toml", "models.toml"):
        shutil.copy(REPO / name, root / name)
    for folder in ("profiles", "prompts"):
        shutil.copytree(REPO / folder, root / folder)
    return root


def qa_shaped(root: Path) -> Path:
    """A root shaped like the one `scripts/qa_session.py --init` makes for by-hand testing: the
    shipped files, plus `smol-chat-hf` (smol-chat on Transformers, on the CPU) and
    `smol-steer-hf` (that profile with a steering vector at scale 4)."""
    shipped(root)
    chat = (root / "profiles" / "smol-chat.toml").read_text(encoding="utf-8")
    hf = chat.replace('backend = "llama.cpp"', 'backend = "transformers"\ndevice = "cpu"', 1)
    steered = hf.replace("[settings]", "[settings]\nsteering_scale = 4.0", 1) + (
        f'\n[steering]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\n'
    )
    write(root / "profiles" / "smol-chat-hf.toml", hf)
    write(root / "profiles" / "smol-steer-hf.toml", steered)
    return root


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def load(root: Path, name: str):
    return load_profile(root, name, load_defaults(root))


def find(root: Path, target: str) -> str:
    return steer().maker_for(root, load(root, target), load_defaults(root)).name


def maker(root: Path, target: str) -> str:
    try:
        return find(root, target)
    except ConfigError as e:
        pytest.fail(f"maker_for refused: {e}")


def refusal(call) -> str:
    with pytest.raises(ConfigError) as e:
        call()
    return str(e.value)


def fields(profile) -> dict:
    return {
        f.name: getattr(profile, f.name)
        for f in dataclasses.fields(profile)
        if f.name not in CHANGED
    }


def copy(root: Path, target: str, description: str = "Steered: made up.", **kw) -> str:
    args = {"vector": VECTOR, "digest": DIGEST, "block": 21, "scale": 1.0} | kw
    return steer().steered_profile_text(root, load(root, target), description=description, **args)


def loaded(root: Path, name: str, text: str):
    write(root / "local" / "profiles" / f"{name}.toml", text)
    return load(root, name)


# --- The shipped profile ---------------------------------------------------------------------


def test_the_official_profile_reads_gemma_4_e4b_s_prompt():
    """CI has no Gemma tokenizer, so the prompt IDs are compared on the Gemma tier."""
    assert OFFICIAL.is_file(), "no profiles/gemma-4-e4b-official.toml"
    defaults = load_defaults(REPO)
    official = load_profile(REPO, str(OFFICIAL), defaults)
    q4 = load_profile(REPO, str(REPO / "profiles" / "gemma-4-e4b.toml"), defaults)
    assert (official.backend, official.model, official.device) == (
        "transformers",
        "gemma-4-e4b-official",
        "mps",
    )
    assert official.steering is None and official.description != q4.description
    prompt = ("mode", "system", "priming_messages", "template_repo", "template_revision")
    prompt += ("template_kwargs", "use_recommended")
    assert {k: getattr(official, k) for k in prompt} == {k: getattr(q4, k) for k in prompt}
    settings = [
        {k: v for k, v in p.raw_settings.items() if k != "samplers"} for p in (official, q4)
    ]
    assert settings[0] == settings[1]  # the order is Transformers' own
    models = read_models(REPO / "models.toml")
    a, b = models["gemma-4-e4b-official"], models["gemma-4-e4b"]
    assert (a.tokenizer_repo, a.tokenizer_revision) == (b.tokenizer_repo, b.tokenizer_revision)


# --- maker_for -------------------------------------------------------------------------------


def test_the_maker_for_gemma_4_e4b_is_the_official_profile(tmp_path):
    assert maker(shipped(tmp_path), "gemma-4-e4b") == "gemma-4-e4b-official"


def test_the_maker_for_the_official_profile_is_itself(tmp_path):
    """A power user who wants the vector on the official weights targets them."""
    assert maker(shipped(tmp_path), "gemma-4-e4b-official") == "gemma-4-e4b-official"


def test_the_maker_for_smol_chat_in_a_qa_shaped_root_is_its_transformers_copy(tmp_path):
    """The steered copy reads the same prompt too, and is passed over."""
    assert maker(qa_shaped(tmp_path), "smol-chat") == "smol-chat-hf"


@pytest.mark.parametrize("target", ["smol-chat-hf", "my-smol"])
def test_an_unsteered_transformers_target_is_its_own_maker_beside_its_twin(tmp_path, target):
    """A twin reads the same prompt, so without this rule the target would be refused as one
    of two makers."""
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    write(root / "local" / "profiles" / "my-smol.toml", hf)
    assert maker(root, target) == target


def test_a_steered_transformers_target_s_maker_is_its_unsteered_twin(tmp_path):
    """A steered profile reads a vector, so it can't make one: its maker is the unsteered
    Transformers profile that reads its prompt, not itself."""
    root = qa_shaped(tmp_path)
    assert load(root, "smol-steer-hf").backend == "transformers"
    assert maker(root, "smol-steer-hf") == "smol-chat-hf"


def test_a_tracked_copy_is_passed_over_as_a_steered_one_is(tmp_path):
    """/track writes a copy of the Transformers profile with a [[track]] table. It reads the
    same prompt, but it copies the maker, so the maker is still the one profile."""
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    table = f'\n[[track]]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\nlayers = [2]\n'
    write(root / "local" / "profiles" / "calm-smol-chat-hf-tracked.toml", hf + table)
    assert load(root, "calm-smol-chat-hf-tracked").track
    assert maker(root, "smol-chat") == "smol-chat-hf"


def test_a_tracked_twin_is_the_maker_when_no_untracked_one_reads_the_prompt(tmp_path):
    """A tracked profile reads the same prompt, and a make reads it untracked, so when the
    only twin tracks a vector, it makes the target's vector."""
    root = qa_shaped(tmp_path)
    twin = root / "profiles" / "smol-chat-hf.toml"
    table = f'\n[[track]]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\nlayers = [2]\n'
    write(twin, twin.read_text(encoding="utf-8") + table)
    assert load(root, "smol-chat-hf").track
    assert maker(root, "smol-chat") == "smol-chat-hf"


def test_a_tracked_twin_s_tracked_copy_is_not_a_second_maker(tmp_path):
    """/track on the only twin, itself tracked, writes a copy that tracks one more vector.
    The two are the same profile apart from description and tracking, and a make reads the
    prompt untracked, so they make the same vector: the twin, with fewer tables, is the
    maker."""
    root = qa_shaped(tmp_path)
    twin = root / "profiles" / "smol-chat-hf.toml"
    table = f'\n[[track]]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\nlayers = [2]\n'
    write(twin, twin.read_text(encoding="utf-8") + table)
    copy = steer().tracked_profile_text(
        root, load(root, "smol-chat-hf"), "local/vectors/brief.gguf", "2" * 64, 3, "A copy."
    )
    write(root / "local" / "profiles" / "brief-smol-chat-hf-tracked.toml", copy)
    assert len(load(root, "brief-smol-chat-hf-tracked").track) == 2
    assert maker(root, "smol-chat") == "smol-chat-hf"


def test_two_tracked_twins_that_differ_in_more_than_tracking_are_refused(tmp_path):
    """Tracked twins are taken for one maker only when they differ in nothing but
    description and tracking: two on different devices are two makers."""
    root = qa_shaped(tmp_path)
    twin = root / "profiles" / "smol-chat-hf.toml"
    table = f'\n[[track]]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\nlayers = [2]\n'
    write(twin, twin.read_text(encoding="utf-8") + table)
    other = twin.read_text(encoding="utf-8").replace('device = "cpu"', 'device = "mps"', 1)
    write(root / "local" / "profiles" / "my-smol.toml", other)
    assert load(root, "my-smol").track
    assert load(root, "my-smol").device != load(root, "smol-chat-hf").device
    said = refusal(lambda: find(root, "smol-chat"))
    assert said.startswith("Two profiles can make smol-chat's vector:")
    assert "local/profiles/my-smol.toml" in said
    assert "profiles/smol-chat-hf.toml" in said


def test_of_three_tracked_twins_the_refusal_names_one_per_maker(tmp_path):
    """The twin, its /track copy, and one on another device: the copy makes the twin's
    vector, so the refusal names the twin and the odd one, not the copy."""
    root = qa_shaped(tmp_path)
    twin = root / "profiles" / "smol-chat-hf.toml"
    table = f'\n[[track]]\nfile = "local/vectors/calm.gguf"\nsha256 = "{"1" * 64}"\nlayers = [2]\n'
    write(twin, twin.read_text(encoding="utf-8") + table)
    copy = steer().tracked_profile_text(
        root, load(root, "smol-chat-hf"), "local/vectors/brief.gguf", "2" * 64, 3, "A copy."
    )
    write(root / "local" / "profiles" / "brief-smol-chat-hf-tracked.toml", copy)
    other = twin.read_text(encoding="utf-8").replace('device = "cpu"', 'device = "mps"', 1)
    write(root / "local" / "profiles" / "my-smol.toml", other)
    said = refusal(lambda: find(root, "smol-chat"))
    assert said.startswith("Two profiles can make smol-chat's vector:"), said
    assert "brief-smol-chat-hf-tracked" not in said, said
    assert "local/profiles/my-smol.toml" in said
    assert "profiles/smol-chat-hf.toml" in said


def test_a_llama_cpp_target_with_two_transformers_twins_is_still_refused(tmp_path):
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    write(root / "local" / "profiles" / "my-smol.toml", hf)
    assert load(root, "smol-chat").backend == "llama.cpp"
    assert refusal(lambda: find(root, "smol-chat")).startswith(
        "Two profiles can make smol-chat's vector:"
    )


def test_a_twin_that_pins_another_date_doesn_t_read_the_same_prompt(tmp_path):
    """A template that writes the date writes template_date's, so two profiles that pin
    different dates send different prompts: a vector made with one can't steer the other."""
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    dated = hf.replace('device = "cpu"', 'device = "cpu"\ntemplate_date = "2025-01-01"', 1)
    write(root / "local" / "profiles" / "my-smol.toml", dated)
    assert load(root, "my-smol").template_date == "2025-01-01"
    assert load(root, "smol-chat").template_date is None
    assert maker(root, "smol-chat") == "smol-chat-hf"


def test_no_maker_is_refused(tmp_path):
    root = shipped(tmp_path)
    assert refusal(lambda: find(root, "smol-chat")) == (
        "No unsteered Transformers chat profile reads the same prompt as smol-chat, so Clarity "
        "can't make its vector. To make one, copy smol-chat's profile into local/profiles/ "
        'under a new name, with backend = "transformers" and no [steering] table.'
    )


# The Transformers backend's own sentence for Gemma's GGUF, as a start on it says.
GGUF_WHY = (
    'gemma-4-e4b is a ready-made GGUF (route = "gguf"), and the Transformers backend needs the '
    "official weights."
)


def without_official_profiles(root: Path) -> Path:
    """The shipped root with no profile on gemma-4-e4b-official: Gemma's GGUF has no maker."""
    for name in ("gemma-4-e4b-official", "gemma-4-e4b-official-think"):
        (root / "profiles" / f"{name}.toml").unlink()
    return root


def test_a_ready_made_gguf_target_is_told_to_copy_it_onto_the_official_weights(tmp_path):
    """The Transformers backend refuses a ready-made GGUF, so the plain advice, a copy with
    backend = "transformers", would only meet a second refusal. The model with the official
    weights and the same tokenizer reads the same prompt, so the copy goes on it."""
    root = without_official_profiles(shipped(tmp_path))
    assert refusal(lambda: find(root, "gemma-4-e4b")) == one_twin("gemma-4-e4b-official"), (
        "no fetch line: Steer gives it, after its memory check, once the copy exists"
    )


def one_twin(twin: str) -> str:
    """The refusal for gemma-4-e4b where `twin` is the one model to copy its profile onto."""
    return (
        "No unsteered Transformers chat profile reads the same prompt as gemma-4-e4b, so "
        f"Clarity can't make its vector. {GGUF_WHY} {twin} has the same tokenizer, and the "
        "Transformers backend loads its weights. To make one, copy gemma-4-e4b's profile into "
        'local/profiles/ under a new name, with backend = "transformers", '
        f'model = "{twin}" and no [steering] table.'
    )


def without_official_entry(root: Path) -> Path:
    """The root with no gemma-4-e4b-official in models.toml."""
    models = (root / "models.toml").read_text(encoding="utf-8")
    start, end = models.index("[gemma-4-e4b-official]"), models.index("[gpt-oss-20b]")
    write(root / "models.toml", models[:start] + models[end:])
    return root


def test_a_ready_made_gguf_target_with_no_official_weights_listed_says_so(tmp_path):
    root = without_official_entry(without_official_profiles(shipped(tmp_path)))
    assert refusal(lambda: find(root, "gemma-4-e4b")) == none_loads("gemma-4-e4b", GGUF_WHY)


GEMMA_TOKENIZER = (
    'tokenizer_repo = "google/gemma-4-E4B-it"\n'
    'tokenizer_revision = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"\n'
)


def your_models(root: Path, entries: dict[str, str]) -> Path:
    """local/models.toml with `entries`, each a name and its keys, with Gemma's tokenizer
    where the keys give none."""
    write(
        root / "local" / "models.toml",
        "".join(
            f"[{name}]\n{keys}{'' if 'tokenizer_repo' in keys else GEMMA_TOKENIZER}\n"
            for name, keys in entries.items()
        ),
    )
    return root


def weights(repo: str, revision: str = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c") -> str:
    """A safetensors entry's keys, which the Transformers backend loads."""
    return f'route = "safetensors"\nrepo = "{repo}"\nrevision = "{revision}"\n'


def test_the_model_whose_repo_is_the_target_s_tokenizer_is_named_first(tmp_path):
    """A fine-tune with Gemma's tokenizer is listed first, but the model whose repo holds that
    tokenizer is the one gemma-4-e4b's file was made from."""
    root = without_official_entry(without_official_profiles(shipped(tmp_path)))
    your_models(
        root,
        {
            "gemma-tuned": weights("made-up/gemma-4-e4b-tuned"),
            "my-gemma-official": weights("google/gemma-4-E4B-it"),
        },
    )
    assert refusal(lambda: find(root, "gemma-4-e4b")) == one_twin("my-gemma-official")


OTHER_REVISION = "0" * 40
LOOKALIKES = {
    # Another ready-made GGUF: the Transformers backend refuses it too.
    "gemma-q8": (
        f'route = "gguf"\nrepo = "made-up/gemma-4-E4B-it-GGUF"\nrevision = "{"1" * 40}"\n'
        f'file = "gemma-q8.gguf"\nsha256 = "{"2" * 64}"\nquantization = "Q8_0"\n'
    ),
    # Weights the backend loads, from another repo than the tokenizer's.
    "gemma-tuned": weights("made-up/gemma-4-e4b-tuned"),
    # The tokenizer's own repo at another revision, whose tokenizer may differ.
    "gemma-old": weights("google/gemma-4-E4B-it", OTHER_REVISION)
    + f'tokenizer_repo = "google/gemma-4-E4B-it"\ntokenizer_revision = "{OTHER_REVISION}"\n',
}


@pytest.mark.parametrize(
    ("official", "named"), [(True, "gemma-4-e4b-official"), (False, "gemma-tuned")]
)
def test_the_twin_has_the_same_tokenizer_revision_and_weights_the_backend_loads(
    tmp_path, official, named
):
    """Each lookalike breaks one rule of the lookup. With gemma-4-e4b-official listed, the
    tokenizer's own repo comes first; without it, the one model left that keeps every rule."""
    root = without_official_profiles(shipped(tmp_path))
    if not official:
        without_official_entry(root)
    your_models(root, LOOKALIKES)
    assert refusal(lambda: find(root, "gemma-4-e4b")) == one_twin(named)


def test_every_model_that_qualifies_alike_is_named(tmp_path):
    root = your_models(
        without_official_profiles(shipped(tmp_path)),
        {"gemma-copy": weights("google/gemma-4-E4B-it")},
    )
    assert refusal(lambda: find(root, "gemma-4-e4b")) == (
        "No unsteered Transformers chat profile reads the same prompt as gemma-4-e4b, so "
        f"Clarity can't make its vector. {GGUF_WHY} gemma-4-e4b-official and gemma-copy have "
        "the same tokenizer, and the Transformers backend loads their weights. To make one, "
        "copy gemma-4-e4b's profile into local/profiles/ under a new name, with "
        'backend = "transformers", model set to one of them and no [steering] table.'
    )


def test_a_target_whose_weights_transformers_refuses_is_not_told_to_copy_it_onto_them(tmp_path):
    """gpt-oss-20b's official weights are MXFP4, which the Transformers backend refuses, and no
    listed model has its tokenizer with weights the backend loads. The advice is chosen by the
    backend's own check, not by route: gpt-oss-20b is on the convert route."""
    root = shipped(tmp_path)
    assert refusal(lambda: find(root, "gpt-oss-20b")) == none_loads(
        "gpt-oss-20b",
        "gpt-oss-20b runs on llama.cpp only: its official weights are MXFP4, which its "
        "converted file keeps, and the Transformers backend loads bf16 weights.",
    )


GPT_OSS_WHY = (
    "gpt-oss-20b runs on llama.cpp only: its official weights are MXFP4, which its converted "
    "file keeps, and the Transformers backend loads bf16 weights."
)


@pytest.mark.parametrize(
    ("arch", "said"),
    [
        (
            "gpt-oss",
            "Steering hasn't been checked on llama.cpp architecture 'gpt-oss'; it runs on llama, "
            "olmo2 (model type olmo3), gemma4 and qwen3. Ask for it to be added.",
        ),
        ("llama", None),  # the advice, as without the file
    ],
)
def test_a_target_file_steering_can_t_run_on_is_refused_before_any_advice(tmp_path, arch, said):
    """No maker can help a file whose architecture steering hasn't been checked on: the vector
    would be refused against it. A file of a checked architecture gets the advice as before."""
    from clarity_chat.models import write_lock_entry
    from tests.test_model_file import model

    root = shipped(tmp_path)
    (root / "models").mkdir()
    path = model(root / "models" / "gpt-oss-20b.gguf", arch=arch)
    entry = tomllib.loads((root / "models.toml").read_text(encoding="utf-8"))["gpt-oss-20b"]
    stat_ = path.stat()
    gguf = {"path": "models/gpt-oss-20b.gguf", "size": stat_.st_size, "mtime_ns": stat_.st_mtime_ns}
    write_lock_entry(root, "gpt-oss-20b", {**entry, "gguf": gguf})
    said = said or none_loads("gpt-oss-20b", GPT_OSS_WHY)
    assert refusal(lambda: find(root, "gpt-oss-20b")) == said


def none_loads(name: str, why: str) -> str:
    """The refusal for a target whose model the Transformers backend refuses, where no listed
    model has its tokenizer with weights the backend loads. Profile and model share a name."""
    return (
        f"No unsteered Transformers chat profile reads the same prompt as {name}, so Clarity "
        f"can't make its vector. {why} No model in models.toml or local/models.toml has "
        f"{name}'s tokenizer with weights the Transformers backend loads. Steering runs on "
        "models whose config.json has model_type llama, olmo3, gemma4 or qwen3. If such weights "
        "exist, "
        f"give local/models.toml an entry for them with {name}'s tokenizer_repo and "
        f"tokenizer_revision, then copy {name}'s profile into local/profiles/ under a new name, "
        'with backend = "transformers", that model and no [steering] table.'
    )


def test_two_makers_are_refused_by_name(tmp_path):
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    write(root / "local" / "profiles" / "my-smol.toml", hf)
    assert refusal(lambda: find(root, "smol-chat")) == (
        "Two profiles can make smol-chat's vector: local/profiles/my-smol.toml and "
        "profiles/smol-chat-hf.toml both read the same prompt as smol-chat. Clarity needs exactly "
        "one, so move local/profiles/my-smol.toml out of its folder."
    ), "the refusal lets you move a shipped profile"


@pytest.mark.parametrize(
    ("name", "said"), [("my-smol", "my-smol"), ("my\u202esmol", "my\\u202esmol")]
)
def test_a_profile_that_can_t_be_read_stops_the_maker_search_by_name(tmp_path, name, said):
    """An unreadable profile could be the maker, or a second one: Clarity can't tell which
    profile makes the vector without it, so it says which file and why, not pick another.
    A control character in its name is escaped, as in every quoted name, in the reason
    too."""
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    write(root / "local" / "profiles" / f"{name}.toml", hf.replace("seed = 42", 'seed = "42"'))
    reason = refusal(lambda: load(root, name))
    assert reason.endswith('got "42".')
    assert refusal(lambda: find(root, "smol-chat")) == (
        "Clarity can't tell which profile makes smol-chat's vector, because "
        f"local/profiles/{said}.toml can't be read: {reason.replace(name, said)} Fix it, or "
        "move it out of its folder."
    )


def test_a_profile_that_isn_t_toml_stops_the_maker_search_in_sentences(tmp_path):
    """TOML's own error has no final period: the refusal adds one before its next
    sentence."""
    root = qa_shaped(tmp_path)
    write(root / "local" / "profiles" / "my-smol.toml", "seed = \n")
    said = refusal(lambda: find(root, "smol-chat"))
    assert said.endswith(
        "my-smol.toml: Invalid value (at line 1, column 8). Fix it, or move it out of its folder."
    ), said


def test_three_makers_are_all_named_and_the_shipped_one_stays(tmp_path):
    root = qa_shaped(tmp_path)
    hf = (root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8")
    write(root / "local" / "profiles" / "my-smol.toml", hf)
    write(root / "local" / "profiles" / "your-smol.toml", hf)
    assert refusal(lambda: find(root, "smol-chat")) == (
        "Three profiles can make smol-chat's vector: local/profiles/my-smol.toml, "
        "local/profiles/your-smol.toml and profiles/smol-chat-hf.toml all read the same prompt "
        "as smol-chat. Clarity needs exactly one, so move local/profiles/my-smol.toml and "
        "local/profiles/your-smol.toml out of their folder."
    ), "the refusal doesn't name every profile, or lets you move a shipped one"


def test_the_one_maker_to_move_shows_a_control_character_escaped():
    """Beside a shipped maker, the refusal names your one file to move; that name is
    escaped too."""
    from clarity_chat.steer import too_many_makers

    said = too_many_makers("calm", ["local/profiles/a\u202e.toml", "profiles/b.toml"])
    assert said == (
        "Two profiles can make calm's vector: local/profiles/a\\u202e.toml and profiles/b.toml "
        "both read the same prompt as calm. Clarity needs exactly one, so move "
        "local/profiles/a\\u202e.toml out of its folder."
    )


def test_three_makers_none_shipped_are_told_to_keep_one(tmp_path):
    root = qa_shaped(tmp_path)
    shipped_copy = root / "profiles" / "smol-chat-hf.toml"
    hf = shipped_copy.read_text(encoding="utf-8")
    shipped_copy.unlink()
    for name in ("a-smol", "b-smol", "c-smol"):
        write(root / "local" / "profiles" / f"{name}.toml", hf)
    assert refusal(lambda: find(root, "smol-chat")) == (
        "Three profiles can make smol-chat's vector: local/profiles/a-smol.toml, "
        "local/profiles/b-smol.toml and local/profiles/c-smol.toml all read the same prompt "
        "as smol-chat. Clarity needs exactly one, so move all but one of them out of their "
        "folders."
    )


@pytest.mark.parametrize(
    "change",
    [
        ('system = "You are a helpful assistant."', 'system = "You are a terse assistant."'),
        ('mode = "chat"', 'mode = "chat"\ntemplate_kwargs = { made_up = true }'),
        ('mode = "chat"', 'mode = "chat"\npriming = [{ role = "user", content = "Hi." }]'),
    ],
    ids=["system", "template_kwargs", "priming"],
)
def test_a_profile_whose_prompt_differs_isnt_the_maker(tmp_path, change):
    root = qa_shaped(tmp_path)
    path = root / "profiles" / "smol-chat-hf.toml"
    text = path.read_text(encoding="utf-8")
    assert change[0] in text
    write(path, text.replace(*change, 1))
    assert refusal(lambda: find(root, "smol-chat")).startswith("No unsteered Transformers")


# --- steered_profile_text --------------------------------------------------------------------


def test_the_copy_is_the_target_but_for_three_changes(tmp_path):
    root = shipped(tmp_path)
    text = copy(root, "gemma-4-e4b", scale=1.5)
    target, steered = load(root, "gemma-4-e4b"), loaded(root, "brief-gemma-4-e4b", text)
    assert fields(steered) == fields(target)
    assert steered.steering == SteeringTable(VECTOR, DIGEST, [21])
    assert steered.raw_settings == target.raw_settings | {"steering_scale": 1.5}
    assert steered.description == "Steered: made up."
    for line in target.toml_text.splitlines():  # its comments and lines, all kept
        if not line.startswith("description ="):
            assert line in text.splitlines()
    assert [x for x in text.splitlines() if x.startswith("description")] == [
        'description = "Steered: made up."'
    ]


def test_a_target_without_settings_or_a_description_gains_them(tmp_path):
    root = shipped(tmp_path)
    write(
        root / "local" / "profiles" / "bare.toml",
        '# A made-up bare profile.\nbackend = "llama.cpp"\nmodel = "gemma-4-e4b"\nmode = "chat"\n',
    )
    text = copy(root, "bare")
    assert text.splitlines()[0] == 'description = "Steered: made up."'
    steered = loaded(root, "steered-bare", text)
    assert steered.raw_settings == {"steering_scale": 1.0}
    assert fields(steered) == fields(load(root, "bare"))


def test_the_description_becomes_one_line_and_reads_back_as_written(tmp_path):
    root = shipped(tmp_path)
    description = 'Calm, "slow"\nreplies\x1b, made up.\r\n'
    text = copy(root, "gemma-4-e4b", description=description)
    line = next(x for x in text.splitlines() if x.startswith("description"))
    assert all(" " <= c < "\x7f" for c in line)  # nothing prints raw
    assert loaded(root, "steered", text).description == 'Calm, "slow" replies\x1b, made up.'


def test_steered_description_names_the_three_files():
    assert steer().steered_description(
        VECTOR, "local/pairs/brief.toml", "gemma-4-e4b-official", "Calm.\nBrief."
    ) == (
        "Steered by local/vectors/brief-gemma-4-e4b-official.gguf, made from "
        "local/pairs/brief.toml on gemma-4-e4b-official: Calm. Brief."
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "it's steered already"),
        (
            'backend = "llama.cpp"\nmodel = "gemma-4-e4b"\nmode = "chat"\n'
            'system = { file = "system.txt" }\n',
            "it reads a file with { file = … }",
        ),
        (
            'backend = "llama.cpp"\nmodel = "gemma-4-e4b"\nmode = "chat"\n'
            "settings = { seed = 1 }\n",
            "its settings aren't a [settings] table",
        ),
    ],
    ids=["steered", "file", "inline-settings"],
)
def test_a_target_that_cant_be_copied_is_refused(tmp_path, text, reason):
    root = qa_shaped(tmp_path)
    name = "smol-steer-hf"
    if text is not None:
        name = "odd"
        write(root / "local" / "profiles" / "odd.toml", text)
        write(root / "local" / "profiles" / "system.txt", "Made up.")
    assert refusal(lambda: copy(root, name)) == (
        f"{name} can't be copied into a steered profile: {reason}."
    )


# --- The writer ------------------------------------------------------------------------------


def write_profile(root: Path, name: str, text: str) -> str:
    return steer().write_profile(root, name, text, RECORD)


def test_the_writer_writes_the_text_in_normal_mode(tmp_path):
    root = shipped(tmp_path)
    text = copy(root, "gemma-4-e4b")
    assert write_profile(root, "brief-gemma-4-e4b", text) == "local/profiles/brief-gemma-4-e4b.toml"
    path = root / "local" / "profiles" / "brief-gemma-4-e4b.toml"
    assert path.read_bytes() == text.encode("utf-8")
    if os.name != "nt":
        umask = os.umask(0)
        os.umask(umask)
        assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask
    assert sorted(p.name for p in path.parent.iterdir()) == ["brief-gemma-4-e4b.toml"]


@pytest.mark.parametrize("where", ["profiles", "local/profiles"])
def test_the_writer_never_replaces_a_profile(tmp_path, where):
    root = shipped(tmp_path)
    path = root / where / "brief.toml"
    write(path, "# made up\n")
    assert refusal(lambda: write_profile(root, "brief", copy(root, "gemma-4-e4b"))) == (
        f"Didn't write the profile: {where}/brief.toml appeared while the vector was made. "
        f"The vector is made; its lines to add are in its record, {RECORD}."
    )
    assert path.read_text(encoding="utf-8") == "# made up\n"


def test_the_writer_refuses_a_link_at_local_profiles(tmp_path):
    root = shipped(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "local").mkdir()
    symlink(root / "local" / "profiles", elsewhere)
    assert refusal(lambda: write_profile(root, "brief", copy(root, "gemma-4-e4b"))) == (
        "local/profiles is a link or isn't a folder, so Clarity doesn't write there."
    )
    assert list(elsewhere.iterdir()) == []


def test_an_interrupted_write_leaves_nothing_at_the_name(tmp_path, monkeypatch):
    def fail(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(files.os, "link", fail)
    root = shipped(tmp_path)
    assert refusal(lambda: write_profile(root, "brief", copy(root, "gemma-4-e4b"))) == (
        "Can't write local/profiles/brief.toml: No space left on device."
    )
    assert list((root / "local" / "profiles").iterdir()) == []


def test_the_profile_steps_line():
    assert steer().wrote_line("local/profiles/brief-gemma-4-e4b.toml", "gemma-4-e4b", 1.0, 21) == (
        "Wrote local/profiles/brief-gemma-4-e4b.toml: gemma-4-e4b with the vector at strength "
        "1.0, block 21."
    )


# --- The weights note: the shipped pairs sentence and the plain one --------------------------


def test_the_shipped_pairs_sentence_and_the_plain_one():
    note = steer().weights_note
    assert note("gemma-4-e4b-official", "gemma-4-e4b") == (
        "The vector was made on Google's official weights and is added to the Q4_0 file this "
        "chat runs. One test looked at the first token only, and there the two followed it "
        "alike. Compare replies to see how it does here."
    )
    assert note("made-up-a", "made-up-b") == (
        "The vector was made on made-up-a's weights and is added to made-up-b; nobody has "
        "tested how alike they respond."
    )
    assert note("gemma-4-e4b-official", "gemma-4-e4b-official") is None
    assert note("gemma-4-e4b", "gemma-4-e4b-official") == (
        "The vector was made on gemma-4-e4b's weights and is added to gemma-4-e4b-official; "
        "nobody has tested how alike they respond."
    )


def test_tomllib_reads_the_copy_without_a_doubled_key(tmp_path):
    """A doubled key is a TOML error, so the copy parses."""
    root = shipped(tmp_path)
    data = tomllib.loads(copy(root, "gemma-4-e4b"))
    assert data["steering"] == {"file": VECTOR, "sha256": DIGEST, "layers": [21]}
