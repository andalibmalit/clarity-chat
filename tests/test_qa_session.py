"""The QA driver's limits. It runs Clarity outside the agent's sandbox, on the GPU, for a QA
agent, so it must keep it to its scratch root and to SmolLM2, bge-m3 and the fetched Gemma 4 E4B and
gpt-oss-20b whatever the agent's steps say."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qa_session", REPO / "scripts" / "qa_session.py")
assert spec and spec.loader
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)

SMOL = "smollm2-135m-instruct"
BGE = "bge-m3"  # meaning search's embedder, the drivers' second model
HUB = "~/.cache/huggingface/hub"  # in a made-up home: see home()


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    """A made-up home, so the Hugging Face cache the driver checks is the test's own."""
    folder = tmp_path / "home"
    monkeypatch.setenv("HOME", str(folder))
    return folder


def in_cache(repo_id: str, revision: str, files: dict[str, bytes], shared: bool = False) -> Path:
    """A snapshot as huggingface_hub lays it out: each file a link to ../../blobs/SHA256, one
    more ../ per subfolder, and with `shared`, that blob a link to a file in the cache's
    shared blobs, ../../blobs/AB/HASH. The snapshot folder."""
    hub = Path(HUB).expanduser()
    folder = hub / ("models--" + repo_id.replace("/", "--"))
    snapshot = folder / "snapshots" / revision
    for name, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        blob = folder / "blobs" / digest
        blob.parent.mkdir(parents=True, exist_ok=True)
        if shared and not blob.is_symlink():
            other = hashlib.sha256(b"shared " + data).hexdigest()
            content = hub / "blobs" / other[:2] / other
            content.parent.mkdir(parents=True, exist_ok=True)
            content.write_bytes(data)
            blob.symlink_to(f"../../blobs/{other[:2]}/{other}")
        elif not shared and not blob.exists():
            blob.write_bytes(data)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to("../" * (len(Path(name).parts) + 1) + f"blobs/{digest}")
    return snapshot


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A stand-in checkout: the real config files and three profiles, and three fetched
    models with tiny weights files."""
    fake = tmp_path / "repo"
    (fake / "profiles").mkdir(parents=True)
    for name in ("defaults.toml", "server.toml", "models.toml", "shortlist.toml"):
        shutil.copy(REPO / name, fake / name)
    for name in ("smol-chat", "smol-text", "olmo-3-7b-chat"):
        shutil.copy(REPO / "profiles" / f"{name}.toml", fake / "profiles" / f"{name}.toml")
    (fake / qa.QA_VECTOR).parent.mkdir(parents=True)
    shutil.copy(REPO / qa.QA_VECTOR, fake / qa.QA_VECTOR)
    models = {}
    for name in (SMOL, BGE, "olmo-3-7b-instruct"):
        weights = fake / "models" / name / f"{name}-bf16.gguf"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"GGUF " + name.encode())
        os.utime(weights, ns=(1_000_000_100, 1_000_000_100))  # Windows keeps 100 ns steps
        gguf = {
            "path": f"models/{name}/{name}-bf16.gguf",
            "size": weights.stat().st_size,
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        }
        models[name] = {"name": name, "gguf": {**gguf, "mtime_ns": 1_000_000_100}}
    lock = {"schema_version": 1, "models": models}
    (fake / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    return fake


@pytest.fixture
def root(repo: Path) -> Path:
    scratch = repo / "scratch"  # reached from the checkout, as local/qa's roots are
    qa.prepare_root(scratch, repo, init=True)
    return scratch


# --- the root ------------------------------------------------------------------------


def test_the_root_holds_only_smollm2_bge_m3_and_the_profiles(root, repo):
    lock = json.loads((root / "models.lock").read_text(encoding="utf-8"))
    assert list(lock["models"]) == [SMOL, BGE]
    toml = tomllib.loads((root / "models.toml").read_text(encoding="utf-8"))
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    assert toml == {SMOL: shipped[SMOL], BGE: shipped[BGE]}  # bge-m3's weights key and hash
    profiles = sorted(p.name for p in (root / "profiles").iterdir())
    assert profiles == [
        "smol-chat-hf.toml",
        "smol-chat.toml",
        "smol-steer-hf.toml",
        "smol-steer.toml",
        "smol-text.toml",
    ]
    hf = tomllib.loads((root / "profiles" / "smol-chat-hf.toml").read_text(encoding="utf-8"))
    assert (hf["backend"], hf["device"], hf["model"]) == ("transformers", "cpu", SMOL)
    # The root's own copy of the weights, with the time models.lock recorded: an agent can
    # rename over it without touching the checkout's.
    for name in (SMOL, BGE):
        weights = root / "models" / name / f"{name}-bf16.gguf"
        assert not (root / "models").is_symlink() and weights.stat().st_mtime_ns == 1_000_000_100
    assert not (root / "models" / "olmo-3-7b-instruct").exists()
    server = tomllib.loads((root / "server.toml").read_text(encoding="utf-8"))
    assert server["llama_cpp_dir"] == (repo / "vendor" / "llama.cpp").as_posix()


def families(root: Path) -> object:
    """Each profile the root lists with its family, or what listing them raised: a root
    whose shortlist.toml is missing, or names a model its models.toml lacks, lists none."""
    from clarity_chat.models import list_profiles

    try:
        rows = list_profiles(root)
    except Exception as e:
        return e
    return sorted((row["name"], row.get("error") or row["family"]) for row in rows)


def test_the_root_lists_its_profiles_with_smollm2_as_the_test_model(root):
    assert families(root) == [
        ("smol-chat", "smollm2-135m"),
        ("smol-chat-hf", "smollm2-135m"),
        ("smol-steer", "smollm2-135m"),
        ("smol-steer-hf", "smollm2-135m"),
        ("smol-steer-mine", "smollm2-135m"),
        ("smol-text", "smollm2-135m"),
    ]


def test_each_run_rewrites_what_an_agent_could_have_changed(root, repo):
    (root / "profiles" / "smol-chat.toml").write_text('model = "olmo-3-7b-instruct"\n', "utf-8")
    (root / "profiles" / "olmo-3-7b-chat.toml").write_text("", encoding="utf-8")
    (root / "models.lock").write_text("{}", encoding="utf-8")
    qa.prepare_root(root, repo, init=False)
    assert (root / "profiles" / "smol-chat.toml").read_bytes() == (
        repo / "profiles" / "smol-chat.toml"
    ).read_bytes()
    assert not (root / "profiles" / "olmo-3-7b-chat.toml").exists()
    assert list(json.loads((root / "models.lock").read_text(encoding="utf-8"))["models"]) == [
        SMOL,
        BGE,
    ]


def test_a_profile_qa_adds_to_local_profiles_survives_a_run(root, repo):
    """A QA step writes a profile to steer with the vector it made; the driver rewrites the
    root's profiles/ each run, and must leave local/profiles/ alone."""
    added = root / "local" / "profiles" / "made-up-steered.toml"
    added.parent.mkdir(parents=True, exist_ok=True)  # --init makes it
    added.write_text('model = "smollm2-135m-instruct"\n', encoding="utf-8")
    qa.prepare_root(root, repo, init=False)
    assert added.read_text(encoding="utf-8") == 'model = "smollm2-135m-instruct"\n'


def test_server_toml_may_change_only_its_flags(root, repo):
    path = root / "server.toml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("[flags]", "[flags]\ngpu-layers = 99"), encoding="utf-8")
    qa.prepare_root(root, repo, init=False)  # a QA step may edit the flags
    elsewhere = text.replace((repo / "vendor" / "llama.cpp").as_posix(), "/tmp/planted")
    path.write_text(elsewhere, encoding="utf-8")
    with pytest.raises(qa.Refused, match="llama_cpp_dir"):
        qa.prepare_root(root, repo, init=False)


def test_a_server_record_left_in_clarity_json_is_refused(root, repo):
    """Clarity stops the server a crashed run recorded there, outside the sandbox: the agent
    can write that file, so the driver won't run on one."""
    (root / "local").mkdir(exist_ok=True)  # --init made it, for the steering vector
    info = {"pid": 1, "server": {"pid": 1, "port": 1, "api_key": "k", "model_path": "m"}}
    (root / "local" / "clarity.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(qa.Refused, match="server"):
        qa.prepare_root(root, repo, init=False)


def test_an_embedder_record_left_in_clarity_json_is_refused(root, repo):
    """Clarity stops the embedder a crashed run recorded, outside the sandbox, as it does the
    chat server: the driver won't run on that record either."""
    (root / "local").mkdir(exist_ok=True)
    info = {"embedder": {"pid": 1, "port": 1, "api_key": "k", "model_path": "m"}}
    (root / "local" / "clarity.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(qa.Refused, match="records a embedder|records an embedder"):
        qa.prepare_root(root, repo, init=False)


def test_a_checkout_without_bge_m3_fetched_is_refused_naming_the_fetch(tmp_path, repo):
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    del lock["models"][BGE]
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    try:
        qa.prepare_root(repo / "fresh", repo, init=False)
        refused = None
    except Exception as e:
        refused = e
    assert isinstance(refused, qa.Refused), repr(refused)
    assert "uv run clarity fetch bge-m3" in str(refused)


GEMMA, GPT_OSS = "gemma-4-e4b", "gpt-oss-20b"  # read where fetched, never copied
CONVERTED = Path("models", GPT_OSS, f"{GPT_OSS}-MXFP4.gguf")  # in the checkout, as fetched


def cache_path(repo: Path, name: str) -> str:
    """Where `clarity fetch` puts a GGUF-route model's file, as models.lock writes it."""
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))[name]
    folder = "models--" + shipped["repo"].replace("/", "--")
    return f"{HUB}/{folder}/snapshots/{shipped['revision']}/{shipped['file']}"


@pytest.fixture
def cached(repo: Path, home: Path) -> Path:
    """Gemma 4 E4B fetched into the made-up home's Hugging Face cache, laid out as the Hub
    lays it (in the shared blobs), and gpt-oss-20b converted into the checkout from its
    source there; their profiles in the checkout. The home."""
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    for name in (GEMMA, GPT_OSS):
        data = b"GGUF made-up " + name.encode()
        model = shipped[name]
        if name == GEMMA:
            in_cache(model["repo"], model["revision"], {model["file"]: data}, shared=True)
            weights, path = Path(cache_path(repo, name)).expanduser(), cache_path(repo, name)
            entry = {"route": "gguf"}
        else:
            in_cache(model["repo"], model["revision"], {"config.json": b"{}"})
            weights, path = repo / CONVERTED, CONVERTED.as_posix()
            weights.parent.mkdir(parents=True)
            weights.write_bytes(data)
            source = snapshot_of(repo, name)
            entry = {"route": "convert", "repo": model["repo"], "revision": model["revision"]}
            entry |= {"source_dir": source, "tokenizer_dir": source}
        gguf = {
            "path": path,
            "size": weights.stat().st_size,
            "mtime_ns": weights.stat().st_mtime_ns,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        lock["models"][name] = {"name": name, **entry, "gguf": gguf}
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    for name in ("gemma-4-e4b", "gemma-4-e4b-think", "gpt-oss-20b"):
        shutil.copy(REPO / "profiles" / f"{name}.toml", repo / "profiles" / f"{name}.toml")
    return home


def test_fetched_gemma_and_gpt_oss_are_read_from_the_cache_with_their_profiles(cached, repo):
    """They're 5 and 14 GB: the root's models.lock keeps Gemma's cache path and gpt-oss's
    path in the checkout, and nothing is copied."""
    scratch = repo / "fresh"
    qa.prepare_root(scratch, repo, init=False)
    lock = json.loads((scratch / "models.lock").read_text(encoding="utf-8"))
    toml = tomllib.loads((scratch / "models.toml").read_text(encoding="utf-8"))
    profiles = sorted(p.name for p in (scratch / "profiles").glob("[gp]*.toml"))
    assert (
        list(lock["models"]),
        [lock["models"].get(name, {}).get("gguf", {}).get("path") for name in (GEMMA, GPT_OSS)],
        list(toml),
        profiles,
        sorted(p.name for p in (scratch / "models").iterdir()),
    ) == (
        [SMOL, BGE, GEMMA, GPT_OSS],
        [cache_path(repo, GEMMA), str(repo / CONVERTED)],
        [SMOL, BGE, GEMMA, GPT_OSS],
        ["gemma-4-e4b-think.toml", "gemma-4-e4b.toml", "gpt-oss-20b.toml"],
        [BGE, SMOL],
    )


def test_the_root_s_lock_gives_each_file_s_own_time_so_a_start_records_nothing(cached, repo):
    """models.lock records each file's time as its fetch left it, in whichever folder ran
    it, so a file here can have another. A start that finds another time hashes the file
    and records the new one in the root's local/models.lock, which QA refuses: so the
    root's lock gives the time of the file Clarity reads, its own copy or one read in
    place."""
    from clarity_chat.models import recheck_weights, weights_path

    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    for entry in lock["models"].values():
        entry["gguf"]["mtime_ns"] = 2_000_000_000  # another folder's fetch
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    scratch = repo / "fresh"
    qa.prepare_root(scratch, repo, init=False)
    built = json.loads((scratch / "models.lock").read_text(encoding="utf-8"))
    assert list(built["models"]) == [SMOL, BGE, GEMMA, GPT_OSS]
    for name, entry in built["models"].items():
        on_disk = weights_path(scratch, entry).stat()
        assert entry["gguf"]["mtime_ns"] == on_disk.st_mtime_ns, name
        assert recheck_weights(scratch, entry, "Its")[1] is None, name
    assert not (scratch / "local" / "models.lock").exists()


def test_fetched_gemma_and_gpt_oss_are_listed_under_their_shortlisted_models(cached, repo):
    """The root's shortlist keeps the entries its models.toml has: Gemma's official weights
    aren't there, so its model lists the Q4_0 file's profiles alone."""
    scratch = repo / "fresh"
    qa.prepare_root(scratch, repo, init=False)
    got = families(scratch)
    assert isinstance(got, list), got
    assert [row for row in got if not row[0].startswith("smol-")] == [
        ("gemma-4-e4b", "gemma-4-e4b"),
        ("gemma-4-e4b-think", "gemma-4-e4b"),
        ("gpt-oss-20b", "gpt-oss-20b"),
    ]


def test_a_fetched_gpt_oss_alone_brings_only_its_own_profile(cached, repo):
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    del lock["models"][GEMMA]
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    qa.prepare_root(repo / "fresh", repo, init=False)
    lock = json.loads((repo / "fresh" / "models.lock").read_text(encoding="utf-8"))
    profiles = sorted(p.name for p in (repo / "fresh" / "profiles").glob("[gp]*.toml"))
    assert (list(lock["models"]), profiles) == ([SMOL, BGE, GPT_OSS], ["gpt-oss-20b.toml"])


def test_a_cached_model_at_any_other_path_is_refused(cached, repo):
    """Outside the sandbox, the driver must not hash, or Clarity load, a file an edited
    models.lock names: only the one file models.toml's repo, revision and name pin, or, for a
    converted model, its name and quantization."""
    (cached / "elsewhere.gguf").write_bytes(b"GGUF made-up elsewhere")
    for name, pinned in ((GEMMA, cache_path(repo, GEMMA)), (GPT_OSS, CONVERTED.as_posix())):
        lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
        old, lock["models"][name]["gguf"]["path"] = (
            lock["models"][name]["gguf"]["path"],
            "~/elsewhere.gguf",
        )
        (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
        got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
        assert (type(got), pinned in str(got)) == (qa.Refused, True), repr(got)
        lock["models"][name]["gguf"]["path"] = old
        (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")


def test_a_converted_file_that_doesnt_match_models_lock_is_refused(cached, repo):
    weights = repo / CONVERTED
    info = weights.stat()
    weights.write_bytes(b"GGUF made-up other!"[: info.st_size].ljust(info.st_size, b"!"))
    os.utime(weights, ns=(info.st_atime_ns, info.st_mtime_ns))
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), "doesn't match models.lock" in str(got)) == (qa.Refused, True), repr(got)


@pytest.mark.parametrize("how", ["the file", "its folder", "a second name"])
def test_a_converted_file_reached_through_a_link_is_refused_before_it_is_hashed(
    cached, repo, tmp_path, how
):
    """Its hash alone would let the driver read one bit of any file whose sha256 is guessed,
    and Clarity would load the file the link names."""
    weights = repo / CONVERTED
    outside = tmp_path / "elsewhere" / weights.name
    outside.parent.mkdir()
    shutil.copy(weights, outside)
    if how == "the file":
        weights.unlink()
        weights.symlink_to(outside)
    elif how == "its folder":
        shutil.rmtree(weights.parent)
        weights.parent.symlink_to(outside.parent, target_is_directory=True)
    else:
        weights.unlink()
        os.link(outside, weights)
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), str(weights.parent) in str(got)) == (qa.Refused, True), repr(got)


def test_a_cached_file_that_doesnt_match_models_lock_is_refused(cached, repo):
    """Clarity checks only size and time at start, and both can be set by hand."""
    weights = Path(cache_path(repo, GEMMA)).expanduser()
    info = weights.stat()
    weights.write_bytes(b"GGUF made-up other!"[: info.st_size].ljust(info.st_size, b"!"))
    os.utime(weights, ns=(info.st_atime_ns, info.st_mtime_ns))
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), "doesn't match models.lock" in str(got)) == (qa.Refused, True), repr(got)


def lock_entry(checkout: Path, name: str, **changes) -> None:
    """Change `name`'s entry in the checkout's models.lock."""
    lock = json.loads((checkout / "models.lock").read_text(encoding="utf-8"))
    lock["models"][name].update(changes)
    (checkout / "models.lock").write_text(json.dumps(lock), encoding="utf-8")


def snapshot_of(repo: Path, name: str) -> str:
    """Where `clarity fetch` puts a convert-route model's source, as models.lock writes it."""
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))[name]
    return f"{HUB}/models--{shipped['repo'].replace('/', '--')}/snapshots/{shipped['revision']}"


def with_source_dir(repo: Path, name: str, source_dir: str) -> None:
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))[name]
    lock_entry(
        repo, name, repo=shipped["repo"], revision=shipped["revision"], source_dir=source_dir
    )


def test_a_cache_laid_out_as_the_hub_lays_it_is_accepted(cached, repo):
    """Each snapshot file a link to its blob, one more ../ per subfolder (bge-m3 has two);
    each blob a plain file, or a link into the shared blobs (huggingface_hub 2); SmolLM2's
    source_dir its own snapshot, which the Transformers backend reads."""
    shipped = tomllib.loads((repo / "models.toml").read_text(encoding="utf-8"))
    files = {"config.json": b"{}", "1_Pooling/config.json": b"{ }", "tokenizer.json": b"[]"}
    in_cache(shipped[SMOL]["repo"], shipped[SMOL]["revision"], files)
    in_cache(shipped[BGE]["repo"], shipped[BGE]["revision"], files, shared=True)
    with_source_dir(repo, SMOL, snapshot_of(repo, SMOL))
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert got is None, repr(got)


def plant(snapshot: Path, how: str, outside: Path) -> Path:
    """A chat template in `snapshot` that Clarity, outside the sandbox, would read: the
    planted path."""
    target = snapshot / "chat_template.jinja"
    blobs = snapshot.parents[1] / "blobs"
    if how == "a link out":
        target.symlink_to(outside)
    elif how == "a link up and out":
        target.symlink_to(Path("../../blobs/..", os.path.relpath(outside, snapshot.parents[1])))
    elif how == "a plain file":
        shutil.copy(outside, target)
    elif how == "a blob with a second name":
        os.link(outside, blobs / ("a" * 64))
        target.symlink_to("../../blobs/" + "a" * 64)
    elif how == "a blob that links out":
        (blobs / ("b" * 64)).symlink_to(outside)
        target.symlink_to("../../blobs/" + "b" * 64)
    elif how == "a shared blob that links out":
        shared = blobs.parents[1] / "blobs" / "cc"
        shared.mkdir(parents=True, exist_ok=True)
        (shared / ("c" * 64)).symlink_to(outside)
        (blobs / ("d" * 64)).symlink_to("../../blobs/cc/" + "c" * 64)
        target.symlink_to("../../blobs/" + "d" * 64)
    return target


PLANTS = [
    "a link out",
    "a link up and out",
    "a plain file",
    "a blob with a second name",
    "a blob that links out",
    "a shared blob that links out",
]


@pytest.mark.parametrize("how", PLANTS)
def test_a_cached_file_that_isnt_a_link_to_a_plain_blob_is_refused(cached, repo, tmp_path, how):
    """Clarity loads a tokenizer, its chat template included, from the cache outside the
    sandbox, so a link there could put a file the sandbox denies into the log. Any repo's
    snapshot counts: a log or an export can name another model's tokenizer."""
    outside = tmp_path / "denied.txt"
    outside.write_text("made-up private text", encoding="utf-8")
    snapshot = in_cache("made-up/other", "e" * 40, {"tokenizer.json": b"[]"})
    planted = plant(snapshot, how, outside)
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), str(planted) in str(got)) == (qa.Refused, True), repr(got)


def test_a_cached_gguf_that_links_out_is_refused_before_it_is_hashed(cached, repo, tmp_path):
    """The same rule holds for the weights: their hash alone would let the driver read one
    bit of any file whose sha256 is guessed."""
    weights = Path(cache_path(repo, GEMMA)).expanduser()
    outside = tmp_path / "elsewhere.gguf"
    outside.write_bytes(weights.read_bytes())
    weights.unlink()
    weights.symlink_to(outside)
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), str(weights) in str(got)) == (qa.Refused, True), repr(got)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("revision", "main"),
        ("revision", "../../../.."),
        ("file", "../../../../elsewhere.gguf"),
        ("file", "made-up/elsewhere.gguf"),
        ("repo", "../made-up"),
        ("repo", "made-up/../../x"),
        ("repo", "made-up"),
    ],
)
def test_a_cached_model_named_oddly_in_models_toml_is_refused(cached, repo, key, value):
    """A path built from these must stay in its one snapshot: the revision a commit, the
    file one name, the repo ORG/NAME."""
    path = repo / "models.toml"
    shipped = tomllib.loads(path.read_text(encoding="utf-8"))
    old = cache_path(repo, GEMMA)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            f'{key} = "{shipped[GEMMA][key]}"', f'{key} = "{value}"', 1
        ),
        encoding="utf-8",
    )
    new = cache_path(repo, GEMMA)
    assert new != old
    target = Path(new).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(old).expanduser(), target)  # so only the name check can refuse it
    lock_entry(
        repo,
        GEMMA,
        gguf={
            **json.loads((repo / "models.lock").read_text())["models"][GEMMA]["gguf"],
            "path": new,
        },
    )
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), f"{key} " in str(got)) == (qa.Refused, True), repr(got)


def test_a_cached_model_that_models_toml_doesnt_list_is_refused(cached, repo):
    path = repo / "models.toml"
    text = path.read_text(encoding="utf-8")
    start = text.index(f"[{GPT_OSS}]")
    end = text.find("\n[", start + 1)
    path.write_text(text[:start] + (text[end + 1 :] if end != -1 else ""), encoding="utf-8")
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), GPT_OSS in str(got)) == (qa.Refused, True), repr(got)


@pytest.mark.parametrize("source_dir", ["~/elsewhere", "~/.cache/huggingface/hub/../../elsewhere"])
def test_a_source_dir_other_than_its_snapshot_is_refused(cached, repo, source_dir):
    """The Transformers backend loads a convert-route model from its source_dir, outside the
    sandbox: it must be the snapshot the entry's repo and revision name."""
    with_source_dir(repo, SMOL, source_dir)
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert (type(got), snapshot_of(repo, SMOL) in str(got)) == (qa.Refused, True), repr(got)


def test_a_source_dir_changed_in_the_root_during_a_run_is_refused(cached, repo):
    """Clarity reads the root's models.lock afresh at each model start, so the check runs
    before each step too."""
    scratch = repo / "fresh"
    qa.prepare_root(scratch, repo, init=False)
    lock = json.loads((scratch / "models.lock").read_text(encoding="utf-8"))
    lock["models"][SMOL].update(repo="made-up/x", revision="f" * 40, source_dir="~/elsewhere")
    (scratch / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    got = outcome(lambda: getattr(qa, "check_cache", lambda root: None)(scratch))
    assert type(got) is qa.Refused, repr(got)


def test_clarity_reads_the_cache_the_driver_checked():
    """HF_HOME or HF_HUB_CACHE in the driver's environment would send Clarity's tokenizers
    elsewhere: both drivers set HF_HUB_CACHE to the folder checked."""
    import inspect

    env = getattr(qa, "hub_env", dict)()
    browser = (REPO / "scripts" / "qa_browser.py").read_text(encoding="utf-8")
    assert (env.get("HF_HUB_CACHE"), "hub_env()" in inspect.getsource(qa.main)) == (
        str(Path(HUB).expanduser()),
        True,
    )
    assert "hub_env()" in browser


def test_an_old_root_with_links_is_rebuilt(tmp_path, repo):
    scratch = repo / "old"
    scratch.mkdir()
    for name in ("profiles", "models"):
        (scratch / name).symlink_to(repo / name, target_is_directory=True)
    qa.prepare_root(scratch, repo, init=False)
    assert not (scratch / "profiles").is_symlink() and not (scratch / "models").is_symlink()
    assert (repo / "profiles" / "olmo-3-7b-chat.toml").exists()  # the link went, not its target


def outcome(call) -> object:
    """What `call` raised, or None: so a test fails on its own assertion, whatever it is."""
    try:
        call()
    except Exception as e:
        return e
    return None


def test_a_parent_of_the_root_that_is_a_link_is_refused_and_nothing_goes_through_it(tmp_path, repo):
    """The driver checks that the root is below local/qa with links followed, then prepares
    it. A parent swapped for a link in between mustn't receive mkdir, an unlink of a profiles,
    models or prompts link, or any write, wherever it leads."""
    outside = tmp_path / "outside"
    (outside / "scratch").mkdir(parents=True)
    (outside / "scratch" / "profiles").symlink_to(repo / "profiles", target_is_directory=True)
    (repo / "qa").symlink_to(outside, target_is_directory=True)
    got = outcome(lambda: qa.prepare_root(repo / "qa" / "scratch", repo, init=True))
    assert isinstance(got, qa.Refused), repr(got)
    assert [p.name for p in (outside / "scratch").iterdir()] == ["profiles"]
    # a profiles link, which prepare_root removes from a root it prepares, stays
    assert (outside / "scratch" / "profiles").is_symlink()


def test_a_root_outside_the_checkout_is_refused(tmp_path, repo):
    """It is reached from the checkout one folder at a time, so it must be below it."""
    got = outcome(lambda: qa.prepare_root(tmp_path / "elsewhere", repo, init=True))
    assert isinstance(got, qa.Refused), repr(got)
    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.parametrize("planted", ["a link", "a server record", "local/models.toml"])
def test_the_root_checks_read_the_folder_opened_not_the_path(root, tmp_path, planted):
    """prepare_root writes through the root's descriptor, so its checks
    read through it too. Here the root moves after it was opened, a clean folder is left at
    its path, and the planted file is in the root the descriptor holds."""
    check = {"a link": qa.no_links, "a server record": qa.left_server}.get(
        planted, qa.no_local_models
    )
    moved = tmp_path / "moved"
    with qa.Folder.open(root) as top:
        root.rename(moved)
        root.mkdir()
        if planted == "a link":
            (moved / "planted.txt").symlink_to(tmp_path / "secret.txt")
        elif planted == "a server record":
            info = {"server": {"pid": 1, "port": 1, "api_key": "k", "model_path": "m"}}
            (moved / "local" / "clarity.json").write_text(json.dumps(info), encoding="utf-8")
        else:
            (moved / "local" / "models.toml").write_text("", encoding="utf-8")
        got = outcome(lambda: check(top))
    assert isinstance(got, qa.Refused), repr(got)


@pytest.mark.parametrize(
    "path",
    ["../outside/w.gguf", "models/../../outside/w.gguf", "ABSOLUTE/w.gguf", "w.gguf"],
    ids=["dot-dot", "dot-dot inside", "absolute", "no folder"],
)
def test_a_weights_path_in_models_lock_that_isnt_models_name_file_is_refused(tmp_path, repo, path):
    """Passed to Folder.sub unchecked, a gguf.path of `..` or an absolute path would walk out
    of the root, and a path with no folder would close the root's descriptor twice."""
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    lock["models"][SMOL]["gguf"]["path"] = path.replace("ABSOLUTE", str(tmp_path / "outside"))
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    got = outcome(lambda: qa.prepare_root(repo / "fresh", repo, init=False))
    assert isinstance(got, qa.Refused) and "models/" in str(got), repr(got)
    assert not (tmp_path / "outside").exists()
    assert not (repo / "outside").exists()


def test_a_server_record_that_isnt_a_small_plain_file_is_refused(root):
    """Folder.read doesn't read whatever it opens, whole. A record of more than 1 MiB, here an
    empty one padded with spaces, is refused unread."""
    (root / "local").mkdir(exist_ok=True)
    record = '{"server": null}' + " " * (1 << 20)
    (root / "local" / "clarity.json").write_text(record, encoding="utf-8")
    got = outcome(lambda: qa.left_server(root))
    assert isinstance(got, qa.Refused) and "plain file" in str(got), repr(got)


def test_a_server_record_that_is_a_folder_is_refused_as_not_a_file(root):
    (root / "local" / "clarity.json").mkdir(parents=True)
    got = outcome(lambda: qa.left_server(root))
    assert isinstance(got, qa.Refused) and "plain file" in str(got), repr(got)


def test_an_os_error_while_the_root_is_prepared_is_a_refusal(root, repo, monkeypatch):
    """An OSError from a Folder call ends in a refusal (exit 2) that says which root, not a
    traceback."""

    def names(self):
        raise PermissionError(13, "Permission denied", str(self.path))  # made up

    monkeypatch.setattr(qa.Folder, "names", names)
    got = outcome(lambda: qa.prepare_root(root, repo, init=False))
    assert isinstance(got, qa.Refused) and str(root) in str(got), repr(got)


# --- Clarity's arguments -------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["chat", "--profile=/x/evil.toml"],
        ["chat", "--prof", "/x/evil.toml"],
        ["chat", "--profile", "../evil"],
        ["chat", "--resume=OUTSIDE/logs/a.jsonl"],
        ["chat", "--res", "OUTSIDE/logs/a.jsonl"],
        ["replay", "--logged-flags", "OUTSIDE/logs/a.jsonl", "c1"],
        ["replay", "OUTSIDE/logs/a.jsonl", "c1"],
        ["export", "OUTSIDE/logs/a.jsonl"],
        ["export", "ID", "--out", "x.jsonl"],
        ["export", "ID", "--ou", "/tmp/x.jsonl"],
        ["export", "ID", "--out=/tmp/x.jsonl"],
        ["fetch", "olmo-3-7b-instruct"],
        ["run", "--openings", "OUTSIDE/o.txt", "--profiles", "smol-chat"],
        ["mark", "OUTSIDE/logs/a.jsonl", "c1"],
        ["--root", "/elsewhere", "chat", "--profile", "smol-chat"],
    ],
)
def test_arguments_that_leave_the_root_are_refused(root, tmp_path, argv):
    argv = [a.replace("OUTSIDE", str(tmp_path / "repo")) for a in argv]
    with pytest.raises((qa.Refused, SystemExit)):
        qa.check_clarity_args(root, argv)


@pytest.mark.parametrize(
    "argv",
    [
        ["chat", "--profile", "smol-chat"],
        ["chat", "--profile", "smol-chat-hf"],
        ["chat", "--resume", "20261111-120000-abcdef"],
        ["chat", "--json"],
        ["chat", "--json", "--profile", "no-such-profile"],
        ["chats"],
        ["replay", "ROOT/logs/a.jsonl", "c1", "--logged-flags"],
        ["export", "20261111-120000-abcdef"],
    ],
)
def test_arguments_inside_the_root_are_allowed(root, argv):
    qa.check_clarity_args(root, [a.replace("ROOT", str(root)) for a in argv])


# --- steps ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "json_mode"),
    [
        ("/resume\t/abs/logs/a.jsonl", False),
        ("/profile\t/x/evil.toml", False),
        ("/resume /abs/logs/a.jsonl", False),
        ("/profile ../evil", False),
        ("/export ../../elsewhere.jsonl", False),
        ("/abs/logs/a.jsonl\x01/resume ", False),  # Ctrl-A: the line editor's start of line
        ("\x1b[A", False),  # an escape sequence: up arrow, the previous line
        ("Hi /resume /abs", False),
        ('{"command": "resume", "args": "/abs/logs/a.jsonl"}', True),
        ('{"command": "profile", "args": "/x/evil.toml"}', True),
        ("<wait forever>", False),
        ("<ctrl-z>", False),
    ],
)
def test_steps_that_could_name_a_file_outside_the_root_are_refused(tmp_path, line, json_mode):
    steps = tmp_path / "steps.txt"
    steps.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(qa.Refused):
        qa.parse_steps(steps, json_mode)


# /pairs and /vector name files in local/pairs/ by name: their arguments' first line must be
# names, as /profile's is.
@pytest.mark.parametrize(
    ("line", "json_mode"),
    [
        ("/pairs ../made-up", False),
        ("/pairs made-up ~/made-up.toml", False),
        ("/pairs save made-up/../../away", False),
        ("//pairs ../made-up", False),  # a cancelled draft comes back as /pairs
        ("/vector make made-up /x/made-up.toml", False),
        ('{"command": "pairs", "args": "save ../made-up\\nhappy: sad"}', True),
        ('{"command": "vector", "args": "make made-up ~/made-up.toml"}', True),
        ('{"command": "pairs", "args": ["made-up"]}', True),
    ],
)
def test_pairs_and_vector_arguments_that_arent_names_are_refused(tmp_path, line, json_mode):
    steps = tmp_path / "steps.txt"
    steps.write_text(line + "\n", encoding="utf-8")
    got = outcome(lambda: qa.parse_steps(steps, json_mode))
    assert isinstance(got, qa.Refused), got


def test_pairs_and_vector_names_pass_and_only_the_first_line_is_judged(tmp_path):
    lines = ["/pairs", "/pairs made-up", "/pairs made-up smol-chat", "/pairs save made-up"]
    lines += ["/vector make made-up smol-chat"]
    steps = tmp_path / "steps.txt"
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=False) == lines
    text = "save made-up\\nhappy, glad: sad, low ../not/a/path"  # the pairs, after the name
    lines = [f'{{"command": "pairs", "args": "{text}"}}', '{"command": "pairs"}']
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=True) == lines


# /steer names a pairs file, a vector and a profile, and /track a pairs file and a profile:
# the first line must be names; /steer's description after it is text for the drafter.
@pytest.mark.parametrize(
    ("line", "json_mode"),
    [
        ("/steer ../made-up smol-chat smol-chat", False),
        ("/steer made-up ~/made-up.toml", False),
        ("//steer made-up/../away smol-chat", False),  # a cancelled draft comes back
        ('{"command": "steer", "args": "made-up smol-chat ../x\\nCalm, made up."}', True),
        ('{"command": "steer", "args": ["made-up", "smol-chat"]}', True),
        ("/track made-up ../smol-chat", False),
        ('{"command": "track", "args": "made-up local/profiles/x"}', True),
    ],
)
def test_steer_arguments_that_arent_names_are_refused(tmp_path, line, json_mode):
    steps = tmp_path / "steps.txt"
    steps.write_text(line + "\n", encoding="utf-8")
    got = outcome(lambda: qa.parse_steps(steps, json_mode))
    assert isinstance(got, qa.Refused), got


# Clarity strips a step's args before its handler, so an empty first line would hide the
# names from the check; and only /steer's description and /pairs
# save's text follow a first line, so any other step's lines are all names.
@pytest.mark.parametrize(
    "args",
    [
        ("steer", " \\n../x a b"),
        ("steer", "\\n../x"),
        ("pairs", "\\n../x"),
        ("pairs", "made-up\\n../x"),
        ("vector", "make made-up\\n../x smol-chat"),
        ("track", "made-up\\n../x"),
    ],
    ids=[
        "steer, a blank first line",
        "steer, an empty one",
        "pairs, an empty one",
        "pairs, a second line",
        "vector, a second line",
        "track, a second line",
    ],
)
def test_names_after_a_blank_first_line_or_on_a_second_line_are_judged(tmp_path, args):
    command, text = args
    steps = tmp_path / "steps.txt"
    steps.write_text(f'{{"command": "{command}", "args": "{text}"}}\n', encoding="utf-8")
    got = outcome(lambda: qa.parse_steps(steps, json_mode=True))
    assert isinstance(got, qa.Refused), got


def test_steer_names_pass_and_its_description_isnt_judged(tmp_path):
    lines = ["/steer made-up smol-chat smol-chat", "/steer made-up smol-chat", "/steer"]
    steps = tmp_path / "steps.txt"
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=False) == lines
    text = "made-up smol-chat smol-chat\\nCalm replies, made up: ../not/a/path"
    lines = [f'{{"command": "steer", "args": "{text}"}}', '{"command": "steer"}']
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=True) == lines


def test_ordinary_steps_pass_as_written(tmp_path):
    lines = [
        "# a comment",
        "Hi",
        "/regen 3",
        "<ctrl-c>",
        "<wait 2>",
        "/profile smol-chat",
        "/resume 20261111-120000-abcdef",
        "/export",
        "/set logprobs 5",
        "//hello /not/a/command",  # a message; `//resume PATH` would come back as /resume
    ]
    steps = tmp_path / "steps.txt"
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=False) == lines[1:]
    lines = ['{"command": "say", "args": "Hi"}', "not json", '{"command": "export"}']
    steps.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=True) == lines


# --- links, the weights' hash, the working folder, timed Ctrl-C ------------------------


@pytest.mark.parametrize(
    "plant",
    [
        lambda root, outside: (root / "logs").symlink_to(outside, target_is_directory=True),
        lambda root, outside: (
            shutil.rmtree(root / "local")  # --init made it, for the steering vector
            or (root / "local").symlink_to(outside, target_is_directory=True)
        ),
        lambda root, outside: (
            (root / "defaults.toml").unlink()
            or (root / "defaults.toml").symlink_to(outside / "settings.json")
        ),
        lambda root, outside: (
            (root / "server.toml").unlink()
            or (root / "server.toml").symlink_to(outside / "missing.toml")
        ),
        lambda root, outside: os.link(outside / "settings.json", root / "hard.json"),
    ],
)
def test_a_link_anywhere_in_the_root_is_refused_before_anything_is_written(
    root, repo, tmp_path, plant
):
    """Clarity and the driver run outside the sandbox and follow links: a link in the root
    would let them read a private folder or overwrite a file the sandbox denies."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "settings.json").write_text("{}", encoding="utf-8")
    plant(root, outside)
    with pytest.raises(qa.Refused, match="link"):
        qa.prepare_root(root, repo, init=False)
    assert (outside / "settings.json").read_text(encoding="utf-8") == "{}"
    assert not (outside / "missing.toml").exists()


@pytest.mark.parametrize("name", ["models.toml", "models.lock"])
def test_your_own_model_entries_are_refused_before_clarity_starts(root, repo, name):
    """Clarity merges local/models.toml and local/models.lock, which the driver doesn't
    rewrite: a lock entry there could point Clarity, outside the sandbox, at any file.
    qa_browser.py prepares its root with the same prepare_root."""
    (root / "local").mkdir(exist_ok=True)
    (root / "local" / name).write_text("", encoding="utf-8")
    with pytest.raises(qa.Refused, match=f"local/{name} exists"):
        qa.prepare_root(root, repo, init=False)


@pytest.mark.parametrize("name", [SMOL, BGE])
def test_the_roots_weights_are_checked_by_hash_and_replaced(root, repo, name):
    """Clarity checks only size and time at start, and both can be set by hand."""
    weights = root / "models" / name / f"{name}-bf16.gguf"
    assert weights.is_file(), f"the root has no copy of {name}'s weights"
    lock = json.loads((repo / "models.lock").read_text(encoding="utf-8"))
    original = (repo / "models" / name / f"{name}-bf16.gguf").read_bytes()
    lock["models"][name]["gguf"]["sha256"] = hashlib.sha256(original).hexdigest()
    (repo / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    weights.write_bytes(b"GGUF other model!"[: len(original)].ljust(len(original), b"!"))
    os.utime(weights, ns=(1_000_000_100, 1_000_000_100))
    qa.prepare_root(root, repo, init=False)
    assert weights.read_bytes() == original and weights.stat().st_mtime_ns == 1_000_000_100


def test_relative_paths_are_judged_from_the_root(root, monkeypatch):
    """Clarity runs in the root, so a relative path means a file there, wherever the agent
    runs the driver from."""
    monkeypatch.chdir(root.parent)
    qa.check_clarity_args(root, ["replay", "logs/a.jsonl", "c1"])
    qa.check_clarity_args(root, ["chat", "--resume", "logs/a.jsonl"])
    with pytest.raises(qa.Refused):
        qa.check_clarity_args(root, ["chat", "--resume", "../outside.jsonl"])


def test_a_timed_ctrl_c_and_a_malformed_json_step(tmp_path):
    steps = tmp_path / "steps.txt"
    steps.write_text("/regen 3\n<ctrl-c after 1.5>\n", encoding="utf-8")
    assert qa.parse_steps(steps, json_mode=False) == ["/regen 3", "<ctrl-c after 1.5>"]
    steps.write_text('{"command": ["resume"], "args": "/abs/x"}\n', encoding="utf-8")
    with pytest.raises(qa.Refused):
        qa.parse_steps(steps, json_mode=True)


def test_the_steered_profile_names_the_roots_copy_of_the_vector(root, repo):
    from clarity_chat.profiles import load_defaults, load_profile

    profile = load_profile(root, "smol-steer-hf", load_defaults(root))
    assert profile.backend == "transformers" and profile.device == "cpu"
    assert profile.settings["steering_scale"].value == 4.0
    assert profile.steering is not None
    vector = root / profile.steering.file
    expected = hashlib.sha256((REPO / qa.QA_VECTOR).read_bytes()).hexdigest()
    assert hashlib.sha256(vector.read_bytes()).hexdigest() == profile.steering.sha256 == expected


@pytest.mark.parametrize(
    "path", ["profiles/smol-steer.toml", "local/profiles/smol-steer-mine.toml"]
)
def test_the_steered_llama_cpp_profiles_are_smol_chat_with_the_hf_one_s_steering(root, path):
    """A steered chat on llama.cpp, in profiles/ (to stand for a shipped one) and in
    local/profiles/ (one /keep may write to): each is smol-chat with the hf profile's
    strength and vector."""
    from clarity_chat.profiles import load_defaults, load_profile

    assert (root / path).is_file(), f"no {path}"
    defaults = load_defaults(root)
    profile = load_profile(root, Path(path).stem, defaults)
    hf = load_profile(root, "smol-steer-hf", defaults)
    assert (profile.backend, profile.model) == ("llama.cpp", SMOL)
    assert profile.settings["steering_scale"].value == 4.0
    assert profile.steering is not None and hf.steering is not None
    assert (profile.steering.file, profile.steering.sha256) == (
        hf.steering.file,
        hf.steering.sha256,
    )
    chat = load_profile(root, "smol-chat", defaults).settings.keys()
    assert profile.settings.keys() == chat | {"steering_scale"}


def test_only_init_puts_the_local_steered_profile_back(root, repo):
    """QA's /keep writes a strength into it, and a later run mustn't undo that; each run
    puts back the copy in profiles/, which Clarity doesn't write to."""
    mine = root / "local" / "profiles" / "smol-steer-mine.toml"
    shipped = root / "profiles" / "smol-steer.toml"
    assert mine.is_file() and shipped.is_file(), "no steered llama.cpp profiles"
    first = mine.read_text(encoding="utf-8")
    assert first == shipped.read_text(encoding="utf-8")
    kept = first.replace("steering_scale = 4.0", "steering_scale = 2.0")
    assert kept != first
    mine.write_text(kept, encoding="utf-8")
    shipped.write_text(kept, encoding="utf-8")
    qa.prepare_root(root, repo, init=False)
    assert mine.read_text(encoding="utf-8") == kept
    assert shipped.read_text(encoding="utf-8") == first
    qa.prepare_root(root, repo, init=True)
    assert mine.read_text(encoding="utf-8") == first


def test_only_init_puts_the_vector_back(root, repo):
    """QA renames the vector to see a replay refused; the next run mustn't undo that."""
    vector = root / "local" / "vectors" / qa.QA_VECTOR.name
    vector.rename(vector.with_name("moved.gguf"))
    qa.prepare_root(root, repo, init=False)
    assert not vector.exists()
    qa.prepare_root(root, repo, init=True)
    assert vector.is_file()


def test_a_link_at_the_vectors_place_is_refused_before_init_copies_onto_it(root, repo, tmp_path):
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"not yours")
    vector = root / "local" / "vectors" / qa.QA_VECTOR.name
    vector.unlink()
    vector.symlink_to(outside)
    with pytest.raises(qa.Refused, match="link"):
        qa.prepare_root(root, repo, init=True)
    assert outside.read_bytes() == b"not yours"


@pytest.mark.parametrize("folder", [True, False])
def test_something_other_than_a_file_at_the_vectors_place_is_refused(root, repo, folder):
    vectors = root / "local" / "vectors"
    if folder:  # a folder named like the vector: shutil.copy would copy into it
        (vectors / qa.QA_VECTOR.name).unlink()
        (vectors / qa.QA_VECTOR.name).mkdir()
    else:  # local/vectors itself a file
        shutil.rmtree(vectors)
        vectors.write_text("x", encoding="utf-8")
    with pytest.raises(qa.Refused, match="vector"):
        qa.prepare_root(root, repo, init=True)


def test_steering_scale_goes_under_the_settings_header_not_a_mention(root, repo):
    chat = repo / "profiles" / "smol-chat.toml"
    chat.write_text("# see [settings] below\n" + chat.read_text(encoding="utf-8"), "utf-8")
    qa.prepare_root(root, repo, init=False)
    steer = tomllib.loads((root / "profiles" / "smol-steer-hf.toml").read_text(encoding="utf-8"))
    assert steer["settings"]["steering_scale"] == 4.0


def test_each_step_is_checked_for_links_and_your_model_entries_before_typing():
    """The pseudo-terminal loop is awkward to drive in a test, so this row holds main to both
    per-step checks, beside the step's own."""
    import inspect

    loop = inspect.getsource(qa.main)
    for check in ("no_links(root)", "no_local_models(root)", "check_cache(root)", "check_step("):
        assert check in loop, check


def test_a_record_written_while_the_root_is_prepared_is_refused(root, repo, monkeypatch):
    """prepare_root checks clarity.json again as its last
    step, so a record that appears while it copies (a run started meanwhile) is refused."""
    original = qa.no_local_models

    def then_a_record(at):
        original(at)
        at = getattr(at, "path", at)  # the root's Folder, or its path
        (at / "local").mkdir(exist_ok=True)
        info = {"embedder": {"pid": 1, "port": 1, "api_key": "k", "model_path": "m"}}
        (at / "local" / "clarity.json").write_text(json.dumps(info), encoding="utf-8")

    monkeypatch.setattr(qa, "no_local_models", then_a_record)
    with pytest.raises(qa.Refused, match="records an embedder"):
        qa.prepare_root(root, repo, init=False)


# --- a link planted after the root's check ----------


def after_the_check(monkeypatch, plant) -> None:
    """Run `plant` on the root just after prepare_root's link check, as an agent's
    background loop could."""
    original = qa.no_local_models

    def then_plant(at):
        original(at)
        plant(getattr(at, "path", at))  # the root's Folder, or its path

    monkeypatch.setattr(qa, "no_local_models", then_plant)


def test_models_swapped_for_a_link_after_the_check_deletes_nothing_outside(
    root, repo, tmp_path, monkeypatch
):
    """prepare_root deletes what ROOT/models shouldn't hold. Swapped for a link to a
    folder outside, it would delete that folder's contents and copy weights there."""
    outside = tmp_path / "outside"
    (outside / "kept").mkdir(parents=True)
    (outside / "kept" / "notes.txt").write_text("made up", encoding="utf-8")
    (outside / "file.txt").write_text("made up", encoding="utf-8")

    def swap(at):
        shutil.rmtree(at / "models")
        (at / "models").symlink_to(outside, target_is_directory=True)

    after_the_check(monkeypatch, swap)
    refused = None
    try:
        qa.prepare_root(root, repo, init=False)
    except qa.Refused as e:
        refused = str(e)
    assert sorted(p.relative_to(outside).as_posix() for p in outside.rglob("*")) == [
        "file.txt",
        "kept",
        "kept/notes.txt",
    ]
    assert refused is not None and "models" in refused, refused


@pytest.mark.parametrize(
    "name",
    [
        "defaults.toml",
        "models.toml",
        "models.lock",
        "server.toml",
        f"models/{SMOL}/{SMOL}-bf16.gguf",
        f"local/vectors/{qa.QA_VECTOR.name}",
    ],
)
def test_a_link_planted_at_a_file_the_root_gets_is_replaced_not_written_through(
    root, repo, tmp_path, monkeypatch, name
):
    """Each file prepare_root writes goes to a new name beside it, then over it: a link
    planted there after the check is replaced, and the file it points to is unchanged."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"made up, not the root's")
    wanted = (root / name).read_bytes()

    def plant(at):
        (at / name).unlink()
        (at / name).symlink_to(outside)

    after_the_check(monkeypatch, plant)
    qa.prepare_root(root, repo, init=True)
    assert outside.read_bytes() == b"made up, not the root's"
    assert not (root / name).is_symlink()
    assert (root / name).read_bytes() == wanted


def test_a_root_with_dot_dot_after_a_link_is_refused_not_prepared_elsewhere(repo):
    """After a link, `..` names one folder by text and another on disk. Folder.reach mustn't
    walk the text (abspath): it would prepare the checkout's own local/, while main's check
    and Clarity, with links followed, saw local/qa/local."""
    qa_dir = repo / "local" / "qa"
    (qa_dir / "t" / "1" / "2" / "3").mkdir(parents=True)
    (qa_dir / "s").mkdir()
    (qa_dir / "s" / "a").symlink_to(qa_dir / "t" / "1" / "2" / "3")
    given = qa_dir / "s" / "a" / ".." / ".." / ".." / ".." / "local"
    assert given.resolve() == qa_dir / "local"  # inside local/qa, as main checks
    got = outcome(lambda: qa.prepare_root(given, repo, init=True))
    assert isinstance(got, qa.Refused), got
    assert [p.name for p in (repo / "local").iterdir()] == ["qa"]  # the text's folder: untouched
    assert not (qa_dir / "local").exists()


# --- what the driver runs, and a dry run of a brief


def test_each_clarity_command_is_driven_or_left_out_with_its_reason():
    from clarity_chat.cli import build_parser

    parser = build_parser()[0]
    commands = {name for action in parser._actions if action.choices for name in action.choices}
    left = getattr(qa, "LEFT_OUT", {})
    assert commands - qa.QA_COMMANDS - set(left) == set()
    assert set(left) - commands == set() and qa.QA_COMMANDS & set(left) == set()
    assert [name for name, why in left.items() if len(why.split()) < 5] == []


# Each chat command the driver types without judging its argument, and why it reads no file
# by path. The driver judges the others: /attach and /documents add by path, and NAMED's and
# NAMES' arguments as names. A new command that reads a path must be judged before QA types it.
READS_NO_PATH = {
    "say": "its text is the message, sent as written",
    "edit": "its text is the message, sent as written",
    "continue": "its text starts the reply, sent as written",
    "try": "its text is a message to search with",
    "title": "its text becomes the chat's title",
    "prompt": "takes a call ID, looked up in this chat",
    "probs": "takes a call ID, looked up in this chat",
    "compare": "takes a call ID, looked up in this chat",
    "replay": "takes a call ID, looked up in this chat",
    "mark": "takes a call ID and a label, kept as text",
    "unmark": "takes a call ID and a label, kept as text",
    "note": "takes a call ID and a note, kept as text",
    "switch": "takes a turn ID, looked up in this chat",
    "set": "takes a setting's name and a number, or a label set's name",
    "sweep": "takes a setting's name and the values to try",
    "keep": "takes steering_scale and check; it writes the chat's own profile",
    "regen": "takes a count of replies or the word same",
    "detach": "takes the number of an attachment in this chat",
    "search": "takes document names, which Clarity refuses unless they are names",
    "branches": "takes the word all or nothing",
    "settings": "shows the settings in force, taking no argument",
    "undo": "goes back past the last exchange, taking no argument",
    "history": "shows the conversation so far, taking no argument",
    "chats": "lists the saved conversations, taking no argument",
    "profiles": "lists the profiles by name, taking no argument",
    "new": "starts a new chat, taking no argument",
    "cancel": "stops the reply or making under way, taking no argument",
    "state": "shows the command running and its reply, taking no argument",
    "help": "shows the commands, taking no argument",
    "quit": "ends the session, taking no argument",
}


def chat_commands_unjudged(names: set[str]) -> list[str]:
    """The chat commands the driver neither judges nor lists as reading no path."""
    judged = {
        n for n in names if n in qa.NAMED | qa.NAMES or qa.attaches(n) or qa.adds_documents(n)
    }
    return sorted(names - judged - set(READS_NO_PATH))


def test_each_chat_command_is_judged_or_reads_no_path():
    from clarity_chat.commands import COMMANDS

    assert chat_commands_unjudged(set(COMMANDS)) == []
    assert sorted(set(READS_NO_PATH) - set(COMMANDS)) == []  # no stale entry
    judged = qa.NAMED | qa.NAMES | {"attach", "documents"}
    assert sorted(judged & set(READS_NO_PATH)) == []
    assert [name for name, why in READS_NO_PATH.items() if len(why.split()) < 5] == []


def test_a_new_chat_command_fails_until_it_is_judged_or_listed():
    from clarity_chat.commands import COMMANDS

    assert chat_commands_unjudged({*COMMANDS, "load"}) == ["load"]


def test_a_command_left_out_is_refused_with_its_reason(tmp_path):
    left = getattr(qa, "LEFT_OUT", {"verify": "a reason"})
    with pytest.raises(qa.Refused) as e:
        qa.check_clarity_args(tmp_path, ["verify"])
    assert left["verify"] in str(e.value)


def dry_steps(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "local" / "qa" / "steps.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_dry_run_gives_each_step_its_verdict_and_starts_nothing(tmp_path, capsys, monkeypatch):
    root = tmp_path / "local" / "qa" / "root"
    (root / "local").mkdir(parents=True)
    (root / "local" / "brief.txt").write_text("Made-up text.", encoding="utf-8")
    steps = dry_steps(
        tmp_path,
        [
            "# a comment",
            "Why do wrens sing?",
            "/attach local/brief.txt",
            "/attach ../outside.txt",
            "<wait 2>",
            "<sleep 2>",
            "x" * 1001,
            "/profile smol-chat",
        ],
    )
    for name in ("prepare_root", "open_transcript"):
        monkeypatch.setattr(qa, name, lambda *a, **k: pytest.fail("a dry run starts nothing"))
    dry_run = getattr(qa, "dry_run", lambda *a: None)
    code = dry_run(root, ["chat", "--profile", "smol-chat"], steps, tmp_path)
    lines = capsys.readouterr().out.splitlines()
    verdicts = [
        "allowed",
        "allowed",
        "allowed",
        "refused",
        "allowed",
        "refused",
        "refused",
        "allowed",
    ]
    assert [line.split()[0] for line in lines[:-1]] == verdicts
    assert lines[0] == "allowed  clarity chat --profile smol-chat"
    assert lines[2] == f"allowed  {steps}:3  /attach local/brief.txt"
    assert code == 2
    assert lines[3].startswith(f"refused  {steps}:4: ") and "without one" in lines[3]
    assert lines[5].startswith(f"refused  {steps}:6: ") and "<wait N>" in lines[5]
    assert lines[6].startswith(f"refused  {steps}:7: ") and "shorten it" in lines[6]
    assert lines[-1] == "Refused: 3 of 7 steps; nothing was started."


def test_a_dry_run_of_a_brief_with_nothing_refused_exits_0(tmp_path, capsys):
    root = tmp_path / "local" / "qa" / "root"
    steps = dry_steps(tmp_path, ["Hello.", "<ctrl-c after 1>", '{"command": "chats"}'])
    dry_run = getattr(qa, "dry_run", lambda *a: None)
    assert dry_run(root, ["chat", "--json"], steps, tmp_path) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "Refused: 0 of 3 steps; nothing was started."


def test_a_dry_run_judges_the_steps_even_when_the_command_is_refused(tmp_path, capsys):
    steps = dry_steps(tmp_path, ['{"command": "attach", "args": "/etc/hosts"}'])
    dry_run = getattr(qa, "dry_run", lambda *a: None)
    assert dry_run(tmp_path / "local" / "qa" / "r", ["fetch", "--json"], steps, tmp_path) == 2
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("refused  clarity fetch --json:") and "downloads" in out[0]
    assert out[1].startswith("refused") and "outside the scratch root" in out[1]
    assert out[2] == "Refused: the Clarity command and 1 of 1 steps; nothing was started."


@pytest.mark.parametrize("argv", [["chat", "-h"], ["chat", "--no-such-flag"]])
def test_a_dry_run_refuses_a_command_that_stops_clarity_s_parser(tmp_path, capsys, argv):
    """Clarity's parser exits on -h or a flag it doesn't know. The dry run still gives the
    command and each step a verdict, and exits 2."""
    steps = dry_steps(tmp_path, ["Hello."])
    try:
        code = qa.dry_run(tmp_path / "local" / "qa" / "r", argv, steps, tmp_path)
    except SystemExit as e:
        code = f"exit {e.code}"
    out = capsys.readouterr().out.splitlines()
    assert code == 2
    assert out[0].startswith(f"refused  clarity {' '.join(argv)}: ")
    assert out[-1] == "Refused: the Clarity command and 0 of 1 steps; nothing was started."


def test_dry_run_takes_a_run_s_command_line_and_writes_nothing(tmp_path, capsys, monkeypatch):
    qa_dir = (tmp_path / "local" / "qa").resolve()
    monkeypatch.setattr(qa, "QA_DIR", qa_dir)
    steps = dry_steps(tmp_path, ["Hello."])
    root, out = qa_dir / "root", qa_dir / "out.txt"
    argv = ["--root", root, "--out", out, "--steps", steps, "--dry-run", "--", "chat"]
    monkeypatch.setattr(sys, "argv", ["qa_session.py", *map(str, argv)])
    try:
        code = qa.main()
    except SystemExit as e:
        code = f"exit {e.code}"
    assert code == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("Refused: 0 of 1 steps")
    assert sorted(p.name for p in qa_dir.iterdir()) == ["steps.txt"]


def test_a_dry_run_shows_a_control_character_escaped(tmp_path, capsys):
    steps = dry_steps(tmp_path, ["Hello."])
    argv = ["note", "logs/x.jsonl", "abc", "a\x1b[2Jb"]
    getattr(qa, "dry_run", lambda *a: None)(tmp_path / "local" / "qa" / "r", argv, steps, tmp_path)
    out = capsys.readouterr().out
    assert "\x1b" not in out and "'a\\x1b[2Jb'" in out


def test_a_dry_run_shows_an_allowed_step_s_control_character_escaped(tmp_path, capsys):
    steps = dry_steps(tmp_path, ["Hello ‮olleh."])
    qa.dry_run(tmp_path / "local" / "qa" / "r", ["chat"], steps, tmp_path)
    out = capsys.readouterr().out
    assert "‮" not in out and "'Hello \\u202eolleh.'" in out


@pytest.mark.parametrize(
    "argv",
    [["chat", "--resume", "/elsewhere/x\x1b[2J"], ["replay", "/elsewhere/x\x1b[2J.jsonl", "c1"]],
)
def test_a_refused_id_or_log_is_shown_escaped(tmp_path, capsys, argv):
    steps = dry_steps(tmp_path, ["Hello."])
    qa.dry_run(tmp_path / "local" / "qa" / "r", argv, steps, tmp_path)
    out = capsys.readouterr().out
    assert "inside" in out and "\x1b" not in out
    assert "Path(" not in out  # the path as text, not as Python's repr of a Path
