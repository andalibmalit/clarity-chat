"""Fetch helpers that don't need the network."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from clarity_chat import models
from clarity_chat.models import check_weights_quick, lock_entry, portable_path, weights_path
from clarity_chat.profiles import (
    ConfigError,
    NotFetched,
    load_models,
    load_server_config,
    read_models,
)


def test_portable_path_hides_the_home_folder_and_the_repo_location(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    assert portable_path(str(root / "models" / "m.gguf"), root) == "models/m.gguf"
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    assert portable_path(str(cache), root) == "~/.cache/huggingface/hub"
    assert portable_path("--outtype", root) == "--outtype"
    assert portable_path("bf16", root) == "bf16"


# --- the GGUF-download route --------------------------------------------------------------

WEIGHTS = b"GGUF made-up weights"
WEIGHTS_SHA256 = hashlib.sha256(WEIGHTS).hexdigest()
GGUF_MODEL = """\
[ready]
route = "gguf"
repo = "test/ready-GGUF"
revision = "1123456789abcdef0123456789abcdef01234567"
file = "ready-Q8_0.gguf"
sha256 = "{sha256}"
tokenizer_repo = "test/ready"
tokenizer_revision = "2123456789abcdef0123456789abcdef01234567"
"""


@pytest.fixture
def gguf_root(root, tmp_path, monkeypatch):
    cache = tmp_path / "hf-cache"
    (cache / "tok").mkdir(parents=True)
    (cache / "tok" / "generation_config.json").write_text(
        json.dumps({"temperature": 0.5, "top_p": 0.9, "max_new_tokens": 100}), encoding="utf-8"
    )
    (cache / "ready-Q8_0.gguf").write_bytes(WEIGHTS)
    monkeypatch.setattr(models, "_download_file", lambda repo, rev, name: cache / name)
    monkeypatch.setattr(models, "_download", lambda repo, rev, patterns: cache / "tok")

    def write(sha256=WEIGHTS_SHA256):
        (root / "models.toml").write_text(GGUF_MODEL.format(sha256=sha256), encoding="utf-8")
        return load_models(root)["ready"]

    return root, write


def test_a_gguf_is_checked_and_recorded_where_it_is(gguf_root):
    root, write = gguf_root
    model = write()
    entry = models.fetch(root, model, load_server_config(root))
    assert entry["gguf"]["sha256"] == WEIGHTS_SHA256
    assert entry["recommended"]["values"] == {"temperature": 0.5, "top_p": 0.9}
    assert entry["recommended"]["source"]["repo"] == "test/ready"
    assert "converter" not in entry
    assert check_weights_quick(root, lock_entry(root, model)).read_bytes() == WEIGHTS


def test_a_gguf_with_the_wrong_sha256_is_refused(gguf_root):
    root, write = gguf_root
    model = write(sha256="0" * 64)
    with pytest.raises(ConfigError, match="sha256"):
        models.fetch(root, model, load_server_config(root))
    assert "ready" not in models.read_lock(root)["models"]


def test_a_shipped_gguf_refused_before_its_first_fetch_names_local_models_lock(gguf_root):
    """Every fetch writes local/models.lock, so a refused one says it recorded nothing there, not
    in the shipped models.lock."""
    root, write = gguf_root
    with pytest.raises(ConfigError, match=r"Not recorded in local/models\.lock\."):
        models.fetch(root, write(sha256="0" * 64), load_server_config(root))


def test_the_lock_must_match_the_gguf_in_models_toml(gguf_root):
    root, write = gguf_root
    models.fetch(root, write(), load_server_config(root))
    with pytest.raises(ConfigError, match="different sha256"):
        lock_entry(root, write(sha256="1" * 64))


def test_weights_paths_expand_the_home_folder(tmp_path):
    assert weights_path(tmp_path, {"gguf": {"path": "~/x.gguf"}}) == Path.home() / "x.gguf"
    assert weights_path(tmp_path, {"gguf": {"path": "models/x.gguf"}}) == tmp_path / "models/x.gguf"


def test_a_route_change_is_reported_as_a_route_change(gguf_root):
    root, write = gguf_root
    models.fetch(root, write(), load_server_config(root))
    (root / "models.toml").write_text(
        GGUF_MODEL.format(sha256=WEIGHTS_SHA256)
        .replace('route = "gguf"', 'route = "convert"')
        .replace('file = "ready-Q8_0.gguf"\n', "")
        .replace(f'sha256 = "{WEIGHTS_SHA256}"\n', ""),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="route"):
        lock_entry(root, load_models(root)["ready"])


@pytest.mark.parametrize("refused", ["weights", "tokenizer"])
def test_a_gated_repo_without_access_is_refused_with_what_to_do(
    root, tmp_path, monkeypatch, capsys, refused
):
    """Hugging Face answers a gated repo, without an accepted licence or a login, with
    GatedRepoError. `clarity fetch` says what to do instead of showing a traceback, and
    handles no token itself."""
    import httpx2
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    from clarity_chat import cli

    asked: list[dict] = []  # each download's keyword arguments

    def gated(repo, *args, **kwargs):
        asked.append(kwargs)
        response = httpx2.Response(401, request=httpx2.Request("GET", f"https://hf.co/{repo}"))
        raise GatedRepoError(f"Access to model {repo} is restricted.", response=response)

    weights = tmp_path / "ready-Q8_0.gguf"
    weights.write_bytes(WEIGHTS)
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        gated if refused == "weights" else lambda *a, **k: (asked.append(k), weights)[1],
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", gated)
    (root / "models.toml").write_text(GGUF_MODEL.format(sha256=WEIGHTS_SHA256), encoding="utf-8")
    try:
        code = cli.main(["--root", str(root), "fetch", "ready"])
    except GatedRepoError as e:  # what the user would see: a traceback
        code = repr(e)
    assert code == 1
    message = capsys.readouterr().err
    repo = "test/ready-GGUF" if refused == "weights" else "test/ready"
    assert f"https://huggingface.co/{repo}" in message
    assert (
        f"{repo} is gated: Hugging Face gives its files only to accounts with access. Accept its "
        f"licence at https://huggingface.co/{repo} and wait until access is granted. Then run "
        "`uv run hf auth login` (again, if your login has expired), and fetch again."
    ) in message
    assert "ready" not in models.read_lock(root)["models"]
    # Clarity passes no token: huggingface_hub finds the login itself (in both cases, the
    # weights' download and the tokenizer's).
    assert asked and all(k.get("token") is None for k in asked), asked


def test_two_writers_at_once_keep_both_records(tmp_path, monkeypatch):
    """Two fetches of different models end at once: each reads local/models.lock, adds its
    record and writes the file. Each write holds a lock from its read to its write, so the
    second reads the first's record and keeps it. The first writer waits after its read for
    the second's, which comes only when nothing holds the lock."""
    import threading

    read = models.read_lock_file
    second_read = threading.Event()

    def slow_read(path):
        lock = read(path)
        if threading.current_thread().name == "first":
            second_read.wait(timeout=1)
        else:
            second_read.set()
        return lock

    monkeypatch.setattr(models, "read_lock_file", slow_read)
    (tmp_path / "local").mkdir()
    writers = [
        threading.Thread(
            name=name, target=models.write_lock_entry, args=(tmp_path, name, {"name": name})
        )
        for name in ("first", "second")
    ]
    writers[0].start()
    writers[1].start()
    for writer in writers:
        writer.join()
    lock = json.loads((tmp_path / "local" / "models.lock").read_text(encoding="utf-8"))
    assert list(lock["models"]) == ["first", "second"]


def test_portable_path_can_keep_a_symlinks_name(tmp_path):
    root = tmp_path / "repo"
    (root / "blobs").mkdir(parents=True)
    (root / "blobs" / "abc123").write_bytes(b"x")
    (root / "model.gguf").symlink_to(root / "blobs" / "abc123")
    assert portable_path(str(root / "model.gguf"), root, resolve=False) == "model.gguf"
    assert portable_path(str(root / "model.gguf"), root) == "blobs/abc123"


def test_verify_records_a_new_time_when_the_bytes_match(gguf_root):
    import os

    root, write = gguf_root
    model = write()
    models.fetch(root, model, load_server_config(root))
    path = weights_path(root, lock_entry(root, model))
    os.utime(path, ns=(1, 1))  # same bytes, new modified time
    with pytest.raises(ConfigError, match="changed since it was fetched"):
        check_weights_quick(root, lock_entry(root, model))
    ok, message = models.verify(root, "ready")
    assert ok and "updated" in message
    check_weights_quick(root, lock_entry(root, model))


@pytest.mark.parametrize("touched", [False, True])
def test_verify_racing_a_fetch_keeps_the_fetch_s_record(gguf_root, monkeypatch, touched):
    """`verify` hashes a model's file, and a fetch of the same model replaces the file and
    records the new one before verify writes. verify mustn't then record the old sha256
    with the new file's size and time: the quick check at a server start would pass, and
    each call would log a sha256 that isn't the file's. Its size and time are the hashed
    file's, so an untouched one needs no record; when it was touched, so verify would
    record its new time, verify writes nothing and says why."""
    root, write = gguf_root
    model = write()
    models.fetch(root, model, load_server_config(root))
    entry = lock_entry(root, model)
    path = weights_path(root, entry)
    hashed = models.sha256_file
    fetched: list[dict[str, Any]] = []

    def hash_then_fetch(source):
        digest = hashed(source)
        if not fetched:  # the fetch, once: a new file by rename, then its record
            spare = path.with_name("spare.gguf")
            spare.write_bytes(b"Made-up newer weights.")
            os.replace(spare, path)
            stat = path.stat()
            new = {"sha256": hashed(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            fetched.append({**entry, "gguf": {**entry["gguf"], **new}})
            models.write_lock_entry(root, "ready", fetched[0])
        return digest

    monkeypatch.setattr(models, "sha256_file", hash_then_fetch)
    if touched:
        os.utime(path, ns=(1, 1))  # verify would record the hashed file's new time
    ok, message = models.verify(root, "ready")
    assert models.read_lock(root)["models"]["ready"]["gguf"] == fetched[0]["gguf"]
    if not touched:
        assert (ok, message) == (True, f"ready: sha256 matches ({entry['gguf']['sha256'][:16]}…)")
        return
    assert (ok, message) == (
        False,
        "ready: its entry in local/models.lock changed while its file was hashed, so "
        "nothing was recorded. Run verify again.",
    )


def test_the_shipped_models_toml_loads():
    from clarity_chat.models import read_lock_file
    from clarity_chat.profiles import read_models

    repo = Path(__file__).resolve().parents[1]
    models = read_models(repo / "models.toml")  # the shipped file only, never local/
    assert "bge-m3" in models and "olmo-3-7b-instruct" in models
    # bge-m3 replaces bge-small, whose lock entry goes with it.
    assert "bge-small-en-v1.5" not in models
    assert "bge-small-en-v1.5" not in read_lock_file(repo / "models.lock")["models"]
    bge = models["bge-m3"]
    assert (bge.route, bge.repo, bge.tokenizer_repo, bge.weights) == (
        "convert",
        "BAAI/bge-m3",
        "BAAI/bge-m3",
        "pytorch_model.bin",
    )
    assert bge.tokenizer_revision == bge.revision
    assert bge.weights_sha256 is not None and len(bge.weights_sha256) == 64


@pytest.mark.parametrize("name", ["", ".converter", "..", ".hidden", "a/b", "a\\b"])
@pytest.mark.parametrize("yours", [False, True])
def test_a_model_name_is_one_folder_name(tmp_path, name, yours):
    """A model's files go in models/NAME, beside the converter's environment in
    models/.converter: a name with a leading dot could be that folder, or the one above,
    one with a slash or backslash a folder elsewhere, and an empty one models/ itself."""
    from clarity_chat.profiles import read_models

    path = tmp_path / "models.toml"
    # a literal key, so a backslash is itself
    path.write_text(CONVERT_MODEL.replace("[embedder]", f"['{name}']"), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"one folder name"):
        read_models(path, yours=yours)


# --- the weights key ----------------------------------------------------

CONVERT_MODEL = """\
[embedder]
route = "convert"
repo = "test/embedder"
revision = "3123456789abcdef0123456789abcdef01234567"
tokenizer_repo = "test/embedder"
tokenizer_revision = "3123456789abcdef0123456789abcdef01234567"
"""
# A made-up listing laid out as bge-m3's repo is: the weights only as a pickle, beside two
# more pickles for outputs Clarity doesn't use, and an ONNX copy.
REPO_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
    "1_Pooling/config.json",
    "pytorch_model.bin",
    "colbert_linear.pt",
    "sparse_linear.pt",
    "onnx/config.json",
    "onnx/model.onnx",
    "onnx/model.onnx_data",
    "README.md",
]
WEIGHT_FILES = (".bin", ".pt", ".pth", ".onnx", ".onnx_data", ".safetensors")
PICKLE = b"made-up pickle bytes"
PICKLE_SHA256 = hashlib.sha256(PICKLE).hexdigest()
WITH_WEIGHTS = (
    CONVERT_MODEL + f'weights = "pytorch_model.bin"\nweights_sha256 = "{PICKLE_SHA256}"\n'
)


def downloaded(root: Path, model, monkeypatch, files=REPO_FILES, kept=WEIGHT_FILES) -> list[str]:
    """The files of `files` ending in `kept` that fetch_convert asks Hugging Face for; it
    stops before downloading."""
    from huggingface_hub.utils import filter_repo_objects

    asked: list[tuple[list[str], list[str] | None]] = []

    class Stop(Exception):
        pass

    def download(repo, revision, patterns, skip=None):
        asked.append((patterns, skip))
        raise Stop

    server = load_server_config(root)
    monkeypatch.setattr(models, "git_state", lambda path: {"commit": server.llama_cpp_commit})
    monkeypatch.setattr(models, "_download", download)
    with pytest.raises(Stop):
        models.fetch_convert(root, model, server)
    found = filter_repo_objects(files, allow_patterns=asked[0][0], ignore_patterns=asked[0][1])
    return [name for name in found if name.endswith(kept)]


def test_weights_adds_exactly_the_publishers_pickle_to_the_download(root, monkeypatch):
    (root / "models.toml").write_text(WITH_WEIGHTS, encoding="utf-8")
    assert downloaded(root, load_models(root)["embedder"], monkeypatch) == ["pytorch_model.bin"]


def test_an_entry_without_weights_downloads_no_pickle_as_before(root, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    smollm2 = read_models(repo / "models.toml")["smollm2-135m-instruct"]  # shipped only
    assert models.SOURCE_PATTERNS == ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]
    assert downloaded(root, smollm2, monkeypatch) == []
    (root / "models.toml").write_text(CONVERT_MODEL, encoding="utf-8")
    assert downloaded(root, load_models(root)["embedder"], monkeypatch) == []


# A made-up listing laid out as gpt-oss-20b's repo is: the weights at the top, a copy in
# another format under original/, which the converter doesn't read, and metal/model.bin,
# which no source pattern takes.
RELEASED_FILES = [
    "config.json",
    "model-00000-of-00002.safetensors",
    "model-00001-of-00002.safetensors",
    "original/config.json",
    "original/model.safetensors",
    "metal/model.bin",
]


def test_a_convert_fetch_skips_the_copy_in_original(root, monkeypatch):
    (root / "models.toml").write_text(CONVERT_MODEL, encoding="utf-8")
    model = load_models(root)["embedder"]
    assert downloaded(root, model, monkeypatch, RELEASED_FILES, kept=("",)) == [
        "config.json",
        "model-00000-of-00002.safetensors",
        "model-00001-of-00002.safetensors",
    ]
    # A module's own folder, which the converter reads, still comes.
    assert "1_Pooling/config.json" in downloaded(root, model, monkeypatch, kept=("",))


@pytest.mark.parametrize(
    "value",
    [
        '"colbert_linear.pt"',
        '"model.safetensors"',
        '"onnx/pytorch_model.bin"',
        '"./pytorch_model.bin"',
        '"Pytorch_model.bin"',
        '"pytorch_model*.bin"',
        '["pytorch_model.bin"]',
        '""',
        "true",
    ],
)
def test_weights_accepts_no_other_value(root, value):
    (root / "models.toml").write_text(CONVERT_MODEL + f"weights = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as refused:
        load_models(root)
    assert str(refused.value).endswith(f'weights can only be "pytorch_model.bin", got {value}.')


def test_a_gguf_entry_takes_no_weights_key(root):
    (root / "models.toml").write_text(
        GGUF_MODEL.format(sha256=WEIGHTS_SHA256) + 'weights = "pytorch_model.bin"\n',
        encoding="utf-8",
    )
    # the keys in words: "a, b and c", not a Python list
    with pytest.raises(ConfigError, match=r"needs exactly the keys \w+(, \w+)* and \w+\.$"):
        load_models(root)


# --- weights_sha256 --------------------------


@pytest.mark.parametrize(
    "lines",
    [
        'weights = "pytorch_model.bin"\n',  # no hash
        f'weights_sha256 = "{PICKLE_SHA256}"\n',  # a hash with no weights
    ],
)
def test_weights_and_its_hash_come_together(root, lines):
    (root / "models.toml").write_text(CONVERT_MODEL + lines, encoding="utf-8")
    with pytest.raises(ConfigError, match="needs exactly the keys"):
        load_models(root)


@pytest.mark.parametrize(
    "value", ['"0"', f'"{PICKLE_SHA256.upper()}"', '["x"]', f'"{PICKLE_SHA256}\\n"']
)
def test_weights_sha256_is_64_lowercase_hex(root, value):
    toml = WITH_WEIGHTS.replace(f'"{PICKLE_SHA256}"', value)
    (root / "models.toml").write_text(toml, encoding="utf-8")
    with pytest.raises(ConfigError, match="weights_sha256 must be 64 lowercase hex characters"):
        load_models(root)


def fetched_with(
    root: Path,
    tmp_path: Path,
    monkeypatch,
    pickle: bytes,
    files: dict[str, bytes] | None = None,
    **keys: Any,
) -> list[list[str]]:
    """fetch_convert on WITH_WEIGHTS, given `keys` too, the download holding `pickle` and
    `files` (by path in the snapshot); the converter is stubbed (it writes its outfile and
    versions file), and so is making its environment. Returns the converters started."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "pytorch_model.bin").write_bytes(pickle)
    for name, data in (files or {}).items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_bytes(data)
    (root / "models.toml").write_text(WITH_WEIGHTS, encoding="utf-8")
    server = load_server_config(root)
    monkeypatch.setattr(models, "git_state", lambda path: {"commit": server.llama_cpp_commit})
    monkeypatch.setattr(models, "_download", lambda repo, revision, patterns, skip=None: snapshot)
    started: list[list[str]] = []

    class Converted:
        def __init__(self, command, **kwargs):
            self.stdout = iter(())
            if command[1:2] == ["venv"]:  # its first word is $UV or uv
                Path(command[-1]).mkdir(parents=True)
            if "--outfile" not in command:
                return
            started.append(command)
            outfile = Path(command[command.index("--outfile") + 1])
            outfile.write_bytes(b"GGUF converted")
            versions = {"python": "3.13", "packages": {"torch": "0", "transformers": "0"}}
            (outfile.parent / "converter-versions.json").write_text(json.dumps(versions))

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Converted)
    models.fetch_convert(root, replace(load_models(root)["embedder"], **keys), server)
    return started


def test_a_pickle_with_another_hash_is_refused_before_the_converter(root, tmp_path, monkeypatch):
    started: list[list[str]] = []
    try:
        started = fetched_with(root, tmp_path, monkeypatch, b"swapped bytes")
        refused = None
    except ConfigError as e:
        refused = str(e)
    assert started == [], "the converter loaded a pickle whose hash didn't match"
    assert refused is not None and f"but models.toml says {PICKLE_SHA256}" in refused
    assert refused.endswith("Not converted or recorded in local/models.lock.")
    assert not (root / "models" / "embedder").exists()  # nothing written
    assert "embedder" not in models.read_lock(root)["models"]


def test_the_pickle_s_hash_is_written_to_the_lock(root, tmp_path, monkeypatch):
    assert len(fetched_with(root, tmp_path, monkeypatch, PICKLE)) == 1
    assert models.read_lock(root)["models"]["embedder"].get("weights_sha256") == PICKLE_SHA256


def test_a_download_with_only_a_pickle_records_no_weight_list(root, tmp_path, monkeypatch):
    """A download whose weights are a pickle alone has no file for `weight_files` to list.
    An empty list would say the download holds no weights, and setup would size it as 0
    bytes; with none, setup sizes it from its own table."""
    fetched_with(root, tmp_path, monkeypatch, PICKLE)
    entry = models.read_lock(root)["models"]["embedder"]
    assert "weight_files" not in entry, entry["weight_files"]


def index(*files: str) -> bytes:
    """A model.safetensors.index.json whose weight_map names `files`, two tensors each."""
    tensors = {f"layer.{i}.{part}": file for i, file in enumerate(files) for part in "ab"}
    return json.dumps({"metadata": {}, "weight_map": tensors}).encode()


SHARDS = {
    "model-00001-of-00002.safetensors": b"12345",
    "model-00002-of-00002.safetensors": b"123",
    "model.safetensors.index.json": index(
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    ),
    "consolidated.safetensors": b"the same weights, once more",
    "original/consolidated.safetensors": b"not at the top",
}


SHARD_1, SHARD_2 = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
PINS = {
    "name": "embedder",
    "route": "convert",
    "repo": "test/embedder",
    "revision": "3123456789abcdef0123456789abcdef01234567",
}
GGUF_BYTES = b"GGUF converted"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def listed(hashes: bool = True) -> list[dict[str, Any]]:
    """SHARDS' loaded files as a convert fetch lists them: by name, size and sha256."""
    return [
        {"file": n, "size": len(SHARDS[n]), **({"sha256": sha256(SHARDS[n])} if hashes else {})}
        for n in (SHARD_1, SHARD_2)
    ]


def ship(root: Path, **keys: Any) -> None:
    """models.lock with an entry for embedder at PINS, holding `keys`."""
    lock = {"schema_version": 1, "models": {"embedder": {**PINS, **keys}}}
    (root / "models.lock").write_text(json.dumps(lock), encoding="utf-8")


def test_a_convert_fetch_records_the_size_and_sha256_of_each_file_transformers_loads(
    root, tmp_path, monkeypatch
):
    """A repository may ship its weights twice, sharded and consolidated; Transformers loads
    the files the index names, so only those count."""
    fetched_with(root, tmp_path, monkeypatch, PICKLE, files=SHARDS)
    assert models.read_lock(root)["models"]["embedder"].get("weight_files") == listed()


@pytest.mark.parametrize(
    ("shipped", "found_as", "says"),
    [
        (
            [{"file": SHARD_1, "size": 5, "sha256": sha256(b"54321")}],
            f"{SHARD_1} at 3123456789ab has sha256 {sha256(b'12345')}",
            sha256(b"54321"),
        ),
        (
            [
                *listed(),
                {"file": "model-00003-of-00003.safetensors", "size": 1, "sha256": "0" * 64},
            ],
            "model-00003-of-00003.safetensors at 3123456789ab is missing",
            "0" * 64,
        ),
    ],
    ids=["other bytes", "missing"],
)
def test_a_convert_fetch_refuses_a_weight_file_the_shipped_lock_hashes_otherwise(
    root, tmp_path, monkeypatch, shipped, found_as, says
):
    """At the same repository and revision, before the converter loads them, as the
    safetensors route checks each file it lists."""
    ship(root, weight_files=shipped)
    with pytest.raises(ConfigError) as refused:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, files=SHARDS)
    assert str(refused.value) == (
        f"test/embedder/{found_as}, but models.lock says {says}. "
        "Not converted or recorded in local/models.lock."
    )
    assert not (root / "models" / "embedder").exists()  # nothing converted
    assert not (root / "local" / "models.lock").exists()  # nothing recorded


def test_a_convert_fetch_refuses_a_weight_file_the_shipped_lock_doesn_t_name(
    root, tmp_path, monkeypatch
):
    """Where the shipped entry hashes every file, the download loads those files alone: an
    index changed to name another would load bytes nothing checked."""
    ship(root, weight_files=[listed()[0]])
    with pytest.raises(ConfigError) as refused:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, files=SHARDS)
    assert str(refused.value) == (
        f"test/embedder at 3123456789ab would load {SHARD_1}, {SHARD_2}, but models.lock "
        f"lists {SHARD_1}. Not converted or recorded in local/models.lock."
    )
    assert not (root / "models" / "embedder").exists()  # nothing converted
    assert not (root / "local" / "models.lock").exists()  # nothing recorded


@pytest.mark.parametrize(
    "shipped",
    [
        {"revision": "4" * 40, "weight_files": [{**listed()[0], "sha256": sha256(b"54321")}]},
        {"weight_files": listed(hashes=False)},
    ],
    ids=["another revision", "no hashes"],
)
def test_a_convert_fetch_compares_weight_files_with_hashes_at_its_revision_alone(
    root, tmp_path, monkeypatch, shipped
):
    ship(root, **shipped)
    assert len(fetched_with(root, tmp_path, monkeypatch, PICKLE, files=SHARDS)) == 1


def converted(root: Path, shipped: dict[str, Any] | None = None, **keys: Any) -> dict[str, Any]:
    """embedder converted from root/snapshot (SHARDS and a config.json), its entry in
    local/models.lock holding `keys`, and models.lock's holding `shipped`, if given."""
    (root / "models.toml").write_text(CONVERT_MODEL, encoding="utf-8")
    folder = root / "snapshot"
    for name, data in {**SHARDS, "config.json": b"{}"}.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    gguf = root / "models" / "embedder" / "embedder-bf16.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(GGUF_BYTES)
    stat = gguf.stat()
    recorded = {
        "path": "models/embedder/embedder-bf16.gguf",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256(GGUF_BYTES),
        "outtype": "bf16",
    }
    models.write_lock_entry(
        root, "embedder", {**PINS, "source_dir": "snapshot", "gguf": recorded, **keys}
    )
    if shipped is not None:
        ship(root, **shipped)
    return models.read_lock(root)["models"]["embedder"]


def test_a_convert_route_start_checks_each_listed_weight_file_s_size(root):
    """As the safetensors route's start does; only `clarity verify` re-hashes."""
    entry = converted(root, weight_files=listed())
    folder = root / "snapshot"
    assert models.source_weights(root, entry) == folder
    (folder / SHARD_1).write_bytes(b"1234")
    with pytest.raises(ConfigError) as refused:
        models.source_weights(root, entry)
    assert str(refused.value) == (
        f"{folder / SHARD_1} changed since it was fetched: it has 4 bytes, and "
        f"local/models.lock says 5. {models.fetch_hint('embedder')}"
    )
    (folder / SHARD_1).unlink()
    with pytest.raises(ConfigError) as refused:
        models.source_weights(root, entry)
    assert str(refused.value) == (
        f"embedder isn't on this computer yet. {folder / SHARD_1} is missing. "
        f"{models.fetch_hint('embedder')}"
    )


def test_a_convert_route_start_with_its_official_weights_gone_says_they_aren_t_here(root):
    """Clearing the Hugging Face cache keeps the GGUF but removes the folder Transformers
    loads: the start says what a model that was never fetched says, so the page shows it as
    a notice."""
    entry = converted(root, weight_files=listed())
    folder = root / "snapshot"
    shutil.rmtree(folder)
    with pytest.raises(ConfigError) as refused:
        models.source_weights(root, entry)
    assert str(refused.value) == (
        f"embedder isn't on this computer yet. {folder / 'config.json'} is missing. "
        f"{models.fetch_hint('embedder')}"
    )
    assert isinstance(refused.value, NotFetched)


def test_a_convert_route_start_reads_the_shipped_list_at_the_same_revision(root):
    """A local entry with no `weight_files` list borrows the shipped lock's list at the same
    repository and revision, which names the same files. At another revision it doesn't."""
    entry = converted(root, shipped={"weight_files": listed()})
    (root / "snapshot" / SHARD_1).write_bytes(b"1234")
    with pytest.raises(ConfigError, match="and models.lock says 5"):
        models.source_weights(root, entry)
    ship(root, revision="4" * 40, weight_files=listed())
    assert models.source_weights(root, entry) == root / "snapshot"


def test_a_convert_route_start_refuses_a_weight_file_the_lock_doesn_t_list(root):
    """Transformers loads what the folder's index names: an index changed to name another
    file is refused, though each listed file is there at its size."""
    entry = converted(root, weight_files=listed())
    folder = root / "snapshot"
    (folder / "model.safetensors.index.json").write_bytes(index(SHARD_1, "model-extra.safetensors"))
    (folder / "model-extra.safetensors").write_bytes(b"x")
    with pytest.raises(ConfigError) as refused:
        models.source_weights(root, entry)
    assert str(refused.value) == (
        f"{folder} changed since it was fetched: Transformers would load {SHARD_1}, "
        f"model-extra.safetensors, and local/models.lock lists {SHARD_1}, {SHARD_2}. "
        f"{models.fetch_hint('embedder')}"
    )


def test_verify_re_hashes_a_converted_model_s_weight_files(root):
    converted(root, weight_files=listed())
    folder = root / "snapshot"
    assert models.verify(root, "embedder") == (
        True,
        f"embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…), and for its 2 weight files "
        f"in {folder}",
    )
    (folder / SHARD_1).write_bytes(b"54321")  # other bytes of the same size
    assert models.verify(root, "embedder") == (
        False,
        f"embedder: {SHARD_1} sha256 {sha256(b'54321')} != local/models.lock {sha256(b'12345')}",
    )
    (folder / SHARD_1).unlink()  # the GGUF still verifies, and verify says so
    assert models.verify(root, "embedder") == (
        False,
        f"embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…), but its weight file "
        f"{folder / SHARD_1} is missing",
    )


def test_verify_reports_a_hand_broken_list_of_weight_files_for_that_model_alone(root):
    """A failure, said with the GGUF's result, not an error that stops every later model."""
    converted(root, weight_files=[{"file": SHARD_1}])
    assert models.verify(root, "embedder") == (
        False,
        f"embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…), but local/models.lock's "
        "entry for embedder has no usable list of its weight files (weight_files). "
        f"{models.fetch_hint('embedder')}",
    )


def test_verify_reports_a_hand_edited_source_dir_for_that_model_alone(root):
    """A folder in a home folder that doesn't exist: a failure, said with the GGUF's
    result, not an error that stops every later model."""
    converted(root, weight_files=listed(), source_dir="~no-such-user-here/snapshot")
    assert models.verify(root, "embedder") == (
        False,
        f"embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…), but its weights' folder "
        "~no-such-user-here/snapshot is in a home folder this computer doesn't have.",
    )


def test_clarity_verify_reports_a_hand_edited_gguf_path_and_checks_the_next_model(root, capsys):
    """A model's lock entry that can't be read is that model's failure: every later model
    is still checked."""
    from clarity_chat import cli

    entry = converted(root)
    edited = CONVERT_MODEL.replace("[embedder]", "[aaa-edited]")  # first in sorted order
    with (root / "models.toml").open("a", encoding="utf-8") as f:
        f.write(edited)
    gguf = {**entry["gguf"], "path": "~no-such-user-here/x.gguf"}
    models.write_lock_entry(root, "aaa-edited", {**entry, "name": "aaa-edited", "gguf": gguf})
    assert cli.main(["--root", str(root), "verify"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "FAIL  aaa-edited: ~no-such-user-here/x.gguf is in a home folder this computer "
        "doesn't have.",
        f"ok    embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…)",
    ]


def test_verify_takes_the_weight_files_hashes_from_the_shipped_lock_at_the_same_revision(root):
    converted(root, shipped={"weight_files": listed()}, weight_files=listed(hashes=False))
    (root / "snapshot" / SHARD_1).write_bytes(b"54321")
    assert models.verify(root, "embedder") == (
        False,
        f"embedder: {SHARD_1} sha256 {sha256(b'54321')} != models.lock {sha256(b'12345')}",
    )


def test_verify_says_when_no_lock_hashes_the_weight_files(root):
    converted(root, weight_files=listed(hashes=False))
    assert models.verify(root, "embedder") == (
        True,
        f"embedder: sha256 matches ({sha256(GGUF_BYTES)[:16]}…); local/models.lock has no "
        "sha256 for its 2 weight files, so they weren't checked: fetching it again records "
        "them.",
    )


def test_a_start_s_recheck_hashes_the_gguf_alone(root):
    """A GGUF whose modified time changed is hashed at a llama.cpp start; the weight files
    it was converted from aren't, since that start doesn't read them and they may be gone."""
    entry = converted(root, weight_files=listed())
    shutil.rmtree(root / "snapshot")
    gguf = root / "models" / "embedder" / "embedder-bf16.gguf"
    os.utime(gguf, ns=(1, 1))
    path, line = models.recheck_weights(root, entry, "The model file's")
    assert path == gguf and line is not None


def sized(root: Path, shipped: dict[str, Any] | None = None, **keys: Any) -> int | None:
    """weight_size for embedder, its entry in local/models.lock holding `keys`, and in
    models.lock `shipped`, if given. Its folder, snapshot/, holds a 4-byte top-level
    .safetensors file, a nested one and an index."""
    (root / "models.toml").write_text(CONVERT_MODEL, encoding="utf-8")
    folder = root / "snapshot"
    (folder / "original").mkdir(parents=True)
    (folder / "model.safetensors").write_bytes(b"1234")
    (folder / "original" / "model.safetensors").write_bytes(b"nested")
    (folder / "model.safetensors.index.json").write_bytes(b"{}")
    models.write_lock_entry(root, "embedder", {"name": "embedder", **keys})
    if shipped is not None:
        lock = {"schema_version": 1, "models": {"embedder": {"name": "embedder", **shipped}}}
        (root / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    return models.weight_size(root, "embedder")


LISTED = [{"file": "a.safetensors", "size": 7}, {"file": "b.safetensors", "size": 2}]


@pytest.mark.parametrize(
    ("keys", "shipped", "size"),
    [
        ({"source_dir": "snapshot", "weight_files": LISTED}, None, 9),
        ({"source_dir": "snapshot"}, {"weight_files": LISTED}, 9),
        (
            {"source_dir": "snapshot", "weight_files": LISTED},
            {"weight_files": [{"file": "c.safetensors", "size": 100}]},
            9,
        ),
        (
            {
                "source_dir": "snapshot",
                "source_files": [
                    {"file": "model.safetensors", "size": 6, "sha256": "0" * 64},
                    {"file": "sub/extra.safetensors", "size": 50, "sha256": "0" * 64},
                    {"file": "config.json", "size": 100, "sha256": "0" * 64},
                ],
            },
            None,
            6,
        ),
        ({"source_dir": "snapshot"}, None, 4),
        ({"source_dir": "snapshot", "weight_files": []}, None, None),
        ({"source_dir": "elsewhere"}, None, None),
        ({}, None, None),
    ],
    ids=[
        "your lock's list",
        "the shipped lock's list",
        "your lock's list before the shipped lock's",
        "the safetensors route's list",
        "the folder",
        "an empty list",
        "no folder",
        "no source_dir",
    ],
)
def test_a_model_s_weight_size_is_the_lock_s_else_its_folder_s_else_none(root, keys, shipped, size):
    """The weight files are those Transformers loads: from the lock where it lists them,
    else from the model's folder on disk, else nothing."""
    assert sized(root, shipped, **keys) == size


@pytest.mark.parametrize(
    ("files", "size"),
    [
        ({"model.safetensors": b"1234", **SHARDS}, 4),
        (SHARDS, 8),
        ({"consolidated.safetensors": b"1234"}, None),
        (
            {
                "model-00001-of-00002.safetensors": b"12345",
                "model.safetensors.index.json": b"not json",
            },
            None,
        ),
    ],
    ids=["one file", "the files the index names", "neither", "a broken index"],
)
def test_a_folder_s_weight_size_is_what_transformers_loads_from_it(tmp_path, files, size):
    """model.safetensors when there is one, else the files its index names, as Transformers
    picks them; a consolidated copy beside them isn't loaded, so it isn't counted."""
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(data)
    assert models.folder_weight_size(tmp_path) == size


def test_a_safetensors_route_list_without_model_safetensors_sizes_from_the_folder(root):
    """The lock lists the index's hash, not what it names, so the folder's index says which
    files load. Here the folder holds a 4-byte model.safetensors."""
    listed = [
        {"file": "consolidated.safetensors", "size": 50, "sha256": "0" * 64},
        {"file": "model-00001-of-00001.safetensors", "size": 3, "sha256": "0" * 64},
        {"file": "model.safetensors.index.json", "size": 1, "sha256": "0" * 64},
    ]
    assert sized(root, source_dir="snapshot", source_files=listed) == 4


def test_a_model_not_fetched_or_listed_has_no_weight_size(root):
    (root / "models.toml").write_text(CONVERT_MODEL, encoding="utf-8")
    assert models.weight_size(root, "embedder") is None


@pytest.mark.parametrize(
    "files",
    [
        "model.safetensors",
        [{"file": "model.safetensors"}],
        [{"file": "model.safetensors", "size": "4"}],
        [{"file": "model.safetensors", "size": True}],
        [{"file": "model.safetensors", "size": -4}],
        [{"file": "original/model.safetensors", "size": 4}],
        [{"file": "../model.safetensors", "size": 4}],
        [{"file": "pytorch_model.bin", "size": 4}],
        [{"file": "model.safetensors", "size": 4, "sha256": "abc"}],
        [{"file": "model.safetensors", "size": 4, "sha256": "0" * 64 + "\n"}],
    ],
    ids=[
        "text",
        "no size",
        "size as text",
        "size true",
        "negative",
        "nested",
        "up",
        "pickle",
        "sha256 not hex",
        "sha256 with a line break",
    ],
)
def test_a_hand_broken_list_of_weight_files_is_refused_by_name(root, files):
    with pytest.raises(ConfigError) as e:
        sized(root, source_dir="snapshot", weight_files=files)
    assert str(e.value) == (
        "local/models.lock's entry for embedder has no usable list of its weight files "
        f"(weight_files). {models.fetch_hint('embedder')}"
    )


def test_every_shipped_transformers_profile_s_model_has_its_weight_sizes_in_the_lock():
    """So Clarity can size what a Transformers profile loads before you fetch it."""
    import tomllib

    repo = Path(__file__).resolve().parents[1]
    lock = models.read_lock_file(repo / "models.lock")["models"]
    profiles = [
        tomllib.loads(path.read_text("utf-8")) for path in (repo / "profiles").glob("*.toml")
    ]
    names = {p["model"] for p in profiles if p.get("backend") == "transformers"}
    assert names
    for name in sorted(names):
        files = models.weight_files(lock[name], "models.lock", name)
        assert files and all(item["size"] > 0 for item in files), name


def test_every_shipped_converted_model_s_weight_files_carry_a_sha256():
    """A fetch compares what it downloads with these, and verify re-hashes against them."""
    repo = Path(__file__).resolve().parents[1]
    lock = models.read_lock_file(repo / "models.lock")["models"]
    converted = {n: e for n, e in lock.items() if e["route"] == "convert" and "weight_files" in e}
    # Llama 3.1 8B and Qwen3 8B, base and tuned, and OLMo 3 7B's three: the models the shipped
    # Transformers profiles load. A lock that lost their lists would pass the loop unread.
    assert len(converted) >= 7
    for name, entry in sorted(converted.items()):
        files = models.weight_files(entry, "models.lock", name)
        assert files, name
        for item in files:
            assert models.SHA256_RE.match(item.get("sha256", "")), (name, item["file"])


def test_steer_sizes_the_maker_s_download_from_its_weight_files(root):
    """The Steer page's setup says how much the maker (the Transformers profile that makes the
    vector) downloads: the sum of its weight files' sizes, from the lock."""
    from clarity_chat import steer

    files = [{"file": "model.safetensors", "size": 2_850_000_000}]
    sized(root, source_dir="snapshot", weight_files=files)
    assert steer.download_gb(root, "embedder") == pytest.approx(2.85)


@pytest.mark.parametrize(
    ("keys", "name", "recorded"),
    [
        ({}, "embedder-bf16.gguf", {"outtype": "bf16"}),
        (
            {"quantization": "MXFP4", "as_released": True},
            "embedder-MXFP4.gguf",
            {"quantization": "MXFP4"},
        ),
    ],
    ids=["bf16", "quantized"],
)
def test_a_converted_file_is_named_and_recorded_by_what_it_holds(
    root, tmp_path, monkeypatch, keys, name, recorded
):
    """Asked for bf16, the converter keeps released MXFP4 experts MXFP4, so such a file is
    named and recorded by its entry's quantization; any other is bf16."""
    (started,) = fetched_with(root, tmp_path, monkeypatch, PICKLE, **keys)
    gguf = models.read_lock(root)["models"]["embedder"]["gguf"]
    held = {key: gguf[key] for key in ("outtype", "quantization") if key in gguf}
    outfile = Path(started[started.index("--outfile") + 1]).name
    assert (gguf["path"], held, outfile) == (f"models/embedder/{name}", recorded, f"{name}.partial")


def test_the_converter_record_keeps_the_version_python_imports(tmp_path, monkeypatch):
    """In the converter's environment a package can be installed twice, in uv's overlay
    (llama.cpp's pins, first on sys.path, the one Python imports) and in the base environment
    under it. The record keeps the first on sys.path, as importlib.metadata.version() does, so
    it names the version the converter imports."""
    import pickle

    from clarity_chat import convert_shim

    stand_in_dynamic_modules(monkeypatch, GUARDED)  # the guard leaves this process's alone
    for name in ("load", "loads"):  # and pickle's, which it replaces, come back after
        monkeypatch.setattr(pickle, name, getattr(pickle, name))
    for folder, version in (("overlay", "4.57.6"), ("base", "5.22.2")):
        info = tmp_path / folder / f"made_up_transformers-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: made-up-transformers\nVersion: {version}\n", "utf-8"
        )
    converter = tmp_path / "convert.py"
    converter.write_text("", "utf-8")  # runs, converts nothing
    versions = tmp_path / "versions.json"
    overlay_first = [str(tmp_path / "overlay"), str(tmp_path / "base"), *sys.path]
    monkeypatch.setattr(sys, "path", overlay_first)
    monkeypatch.setattr(sys, "argv", ["convert_shim.py", str(versions), str(converter)])
    convert_shim.main()
    packages = json.loads(versions.read_text("utf-8"))["packages"]
    assert packages["made-up-transformers"] == "4.57.6"


# --- The converter runs no model repo's code ----------------------------------------------

SHIM = Path(models.__file__).with_name("convert_shim.py")
REFUSED = "Clarity doesn't run a model repo's code"
TOKENIZER_LOAD = (
    "import sys\nfrom transformers import AutoTokenizer\n",
    "AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)",
)
# The converter's own config load: LightGlue's config then asks for trust itself.
CONFIG_LOAD = (
    "import sys\nfrom transformers import AutoConfig\n",
    "AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=False)",
)
# A converter that lets the refusal through, or one of three that try to swallow it.
HANDLERS = {
    "plain": "{load}\n",
    "except Exception": "try:\n    {load}\nexcept Exception:\n    pass\n",
    "bare except": "try:\n    {load}\nexcept:\n    pass\n",
    "exit 0": "try:\n    {load}\nexcept:\n    pass\nsys.exit(0)\n",
    # A fallback, such as another loader for the same file: it writes `fallback` if it runs.
    "fallback": "try:\n    {load}\nexcept Exception:\n    open('fallback', 'w').close()\n",
}
FORMS = ["beside the config", "another repo", "relative path", "absolute path"]
GUARDED = ["get_cached_module_file", "get_class_in_module"]


def stand_in_dynamic_modules(monkeypatch, names: list[str]) -> None:
    """A made-up transformers.dynamic_module_utils with only `names`, for the shim to find
    in place of the real one: a shim run in the test's process guards the stand-in."""
    import types

    dynamic = types.ModuleType("transformers.dynamic_module_utils")
    for name in names:
        setattr(dynamic, name, lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", dynamic)


def code_asking_folder(tmp_path: Path, form: str) -> tuple[Path, tuple[str, str]]:
    """A made-up model folder that asks transformers for code in custom.py, which writes
    tmp_path/ran when imported. Its tokenizer_config.json names the class in each form
    transformers resolves offline: beside the config, in another repo (`owner/repo--`, held
    in a scratch hub cache), or in a folder path, relative to the working folder or absolute.
    The "lightglue" form is a LightGlue config.json whose keypoint detector names a folder
    whose config.json has an auto_map. Returns the folder and the load that reaches it."""
    assert "--" not in str(tmp_path)  # the path forms split on the first "--"
    code = (
        f"from pathlib import Path\nPath({str(tmp_path / 'ran')!r}).write_text('ran')\n"
        "class Tok:\n    pass\n"
    )
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}), "utf-8")
    snapshot = tmp_path / "hub" / "models--made-up--code" / "snapshots" / ("0" * 40)
    places = {
        "beside the config": ("custom.Tok", folder),
        "another repo": ("made-up/code--custom.Tok", snapshot),
        "relative path": ("elsewhere--custom.Tok", tmp_path / "elsewhere"),
        "absolute path": (f"{tmp_path / 'elsewhere'}--custom.Tok", tmp_path / "elsewhere"),
        "lightglue": ("", tmp_path / "elsewhere"),
    }
    reference, place = places[form]
    place.mkdir(parents=True, exist_ok=True)
    (place / "custom.py").write_text(code, "utf-8")
    if form == "another repo":
        (snapshot.parents[1] / "refs").mkdir()
        (snapshot.parents[1] / "refs" / "main").write_text(snapshot.name, "utf-8")
    if form != "lightglue":
        auto_map = {"auto_map": {"AutoTokenizer": [reference, None]}}
        (folder / "tokenizer_config.json").write_text(json.dumps(auto_map), "utf-8")
        return folder, TOKENIZER_LOAD
    detector = {"model_type": "made-up", "auto_map": {"AutoConfig": "custom.Tok"}}
    (place / "config.json").write_text(json.dumps(detector), "utf-8")
    config = {
        "model_type": "lightglue",
        "trust_remote_code": True,
        "keypoint_detector_config": {"model_type": "made-up", "_name_or_path": str(place)},
    }
    (folder / "config.json").write_text(json.dumps(config), "utf-8")
    return folder, CONFIG_LOAD


def shimmed(
    tmp_path: Path, form: str, handler: str = "plain", python: list[str] | None = None
) -> subprocess.CompletedProcess:
    """Run the shim on a converter that loads a code-asking folder, from tmp_path, offline,
    with every Hugging Face folder a scratch one. Clarity's own environment has transformers
    5.22.2 (a dependency), so this runs offline; `python` runs it in the converter's."""
    folder, (imports, load) = code_asking_folder(tmp_path, form)
    return run_shim(
        tmp_path, imports + HANDLERS[handler].format(load=load), str(folder), python=python
    )


def run_shim(
    tmp_path: Path, script: str, *args: str, python: list[str] | None = None
) -> subprocess.CompletedProcess:
    """Run the shim on a converter that is `script`, with `args`, as shimmed does."""
    converter = tmp_path / "convert.py"
    converter.write_text(script, "utf-8")
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_MODULES_CACHE": str(tmp_path / "modules"),
        "HF_HUB_OFFLINE": "1",
    }
    versions = tmp_path / "versions.json"
    python = python or [sys.executable, "-I"]
    return subprocess.run(
        [*python, str(SHIM), str(versions), str(converter), *args],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def assert_refused(done: subprocess.CompletedProcess, tmp_path: Path) -> None:
    """Exit code 3 and the shim's sentence; the code never imported, and nothing written to
    the modules cache, where transformers copies code before it imports it."""
    output = done.stdout + done.stderr
    assert done.returncode == 3, output
    assert REFUSED in done.stderr, output
    assert not (tmp_path / "ran").exists(), output
    modules = tmp_path / "modules"
    assert not modules.exists() or list(modules.rglob("*")) == [], output


@pytest.mark.parametrize("form", FORMS)
def test_the_shim_refuses_a_tokenizer_s_code_in_every_form_transformers_resolves(tmp_path, form):
    """A model folder can ask for a tokenizer class from code: beside its config (a .py
    another tool left in the shared cache), from another repo the cache holds, or from a
    folder path. The converter loads tokenizers with trust_remote_code=True, so the shim
    refuses every dynamic code load: exit code 3, and the code is never imported."""
    assert_refused(shimmed(tmp_path, form), tmp_path)


@pytest.mark.parametrize("handler", ["except Exception", "bare except", "exit 0"])
def test_the_shim_s_refusal_holds_whatever_the_converter_does_with_it(tmp_path, handler):
    """Every handler on the converter's path today is `except Exception`, which the
    refusal passes through. A later converter could catch everything, or carry on and exit
    0: the shim still exits 3, since the refusal is recorded before it is raised."""
    assert_refused(shimmed(tmp_path, "beside the config", handler), tmp_path)


def test_the_converter_stops_at_a_refusal_rather_than_run_its_fallback(tmp_path):
    """The refusal isn't an Exception, so the converter's `except Exception` around a load
    lets it through rather than go on to a fallback: another way to load the same files,
    which the guard may not cover. The converter stops at the refusal."""
    done = shimmed(tmp_path, "beside the config", "fallback")
    assert_refused(done, tmp_path)
    assert not (tmp_path / "fallback").exists(), done.stdout + done.stderr


# Pickles a model's files could reach: each calls code outside tokenizers' classes, and
# writes tmp_path/ran if it runs.
UNPICKLE = (
    "import pickle, sys\n"
    "data = bytes.fromhex(sys.argv[1])\n"
    "if sys.argv[2] == 'loads':\n    pickle.loads(data)\n"
    "else:\n    pickle.load(open(sys.argv[3], 'rb'))\n"
)


def stack_global(module: str, name: str, *calls: str) -> bytes:
    """A protocol 4 pickle that looks up `name` in `module`, then calls the result with each
    of `calls` in turn, one string each: name.lookup(call1)(call2)..."""

    def text(value: str) -> bytes:
        encoded = value.encode()
        return b"X" + len(encoded).to_bytes(4, "little") + encoded

    data = b"\x80\x04" + text(module) + text(name) + b"\x93"
    for argument in calls:
        data += text(argument) + b"\x85R"
    return data + b"."


def made_up_pickle(named: str, ran: Path) -> bytes:
    """The pickle each refusal case loads: `named` is the global the refusal names. Those
    after the first four run no code under a looser check, but are refused all the same."""
    if named == "builtins.open":  # protocol 0
        return f"cbuiltins\nopen\n(V{ran}\nVw\ntR.".encode()
    if named == "os.system":
        return f"cos\nsystem\n(Vtouch {ran}\ntR.".encode()
    if named == "tokenizers.__builtins__.get":  # a dotted name: the module's builtins' eval
        write = f"__import__('pathlib').Path({str(ran)!r}).write_text('ran')"
        return stack_global("tokenizers", "__builtins__.get", "eval", write)
    if named == "tokenizers.tools.visualizer.os.system":  # a module that imports os
        return stack_global("tokenizers.tools.visualizer", "os.system", f"touch {ran}")
    if named == "tokenizersmade.Made":  # a module whose name only starts like tokenizers'
        code = f"from pathlib import Path\nPath({str(ran)!r}).write_text('ran')\n"
        code += "class Made:\n    pass\n"
        (ran.parent / "tokenizersmade.py").write_text(code, "utf-8")  # beside the converter
        return b"ctokenizersmade\nMade\n."
    if named == "tokenizers.Tokenizer":  # a tokenizers class, but not one those pickles name
        return b"ctokenizers\nTokenizer\n."
    if named == "tokenizers.pre_tokenizers.Metaspace.__base__":  # a dotted name to a class
        return stack_global("tokenizers.pre_tokenizers", "Metaspace.__base__")
    if named == "tokenizers.decoders.__class__":  # the module's type: a class, not tokenizers'
        return b"ctokenizers.decoders\n__class__\n."
    assert named == "tokenizers.pre_tokenizers.pre_tokenizers"  # a plain name, not a class
    return b"ctokenizers.pre_tokenizers\npre_tokenizers\n."


@pytest.mark.parametrize("call", ["loads", "load"])
@pytest.mark.parametrize(
    "named",
    [
        "builtins.open",
        "os.system",
        "tokenizers.__builtins__.get",
        "tokenizers.tools.visualizer.os.system",
        "tokenizersmade.Made",
        "tokenizers.Tokenizer",
        "tokenizers.pre_tokenizers.Metaspace.__base__",
        "tokenizers.pre_tokenizers.pre_tokenizers",
        "tokenizers.decoders.__class__",
    ],
)
def test_the_shim_refuses_a_pickle_that_names_anything_but_a_tokenizers_class(
    tmp_path, named, call
):
    """At the transformers llama.cpp pins, Bloom's and Cohere's fast tokenizers unpickle
    bytes made from a model's tokenizer.json, with no variable to gate it. The shim lets
    pickle.load and pickle.loads build only tokenizers' pre-tokenizer and decoder classes.
    A pickle that names any other global is refused, naming it, before the global is looked
    up: outside tokenizers, or inside it through a dotted name or another module's import."""
    data = made_up_pickle(named, tmp_path / "ran")
    (tmp_path / "made-up.pkl").write_bytes(data)
    done = run_shim(tmp_path, UNPICKLE, data.hex(), call, str(tmp_path / "made-up.pkl"))
    assert_refused(done, tmp_path)
    assert f"unpickle {named}" in done.stderr, done.stdout + done.stderr


def test_the_shim_still_unpickles_tokenizers_own_objects(tmp_path):
    """The round trip Bloom's and Cohere's tokenizers make: a pre-tokenizer and a decoder,
    pickled and unpickled, come back the same under the shim."""
    script = (
        "import pickle, sys\n"
        "from tokenizers import decoders, pre_tokenizers\n"
        "made = [pre_tokenizers.Sequence([pre_tokenizers.Digits(), pre_tokenizers.ByteLevel()]),"
        " decoders.ByteLevel(), pre_tokenizers.Metaspace()]\n"
        "back = [pickle.loads(pickle.dumps(m)) for m in made]\n"
        "assert [b.__getstate__() for b in back] == [m.__getstate__() for m in made]\n"
        "open(sys.argv[1], 'w').close()\n"
    )
    done = run_shim(tmp_path, script, str(tmp_path / "ran"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "ran").exists()


@pytest.mark.parametrize("kept", GUARDED)
def test_the_shim_stops_when_transformers_lacks_a_function_it_guards(tmp_path, monkeypatch, kept):
    """The guard replaces two functions every dynamic code load goes through. A transformers
    without either could load code another way, so the shim stops before the converter
    runs, naming what's missing, rather than convert unguarded."""
    from clarity_chat import convert_shim

    stand_in_dynamic_modules(monkeypatch, [kept])
    converter = tmp_path / "convert.py"
    converter.write_text(f"open({str(tmp_path / 'ran')!r}, 'w').close()\n", "utf-8")
    versions = tmp_path / "versions.json"
    monkeypatch.setattr(sys, "argv", ["convert_shim.py", str(versions), str(converter)])
    with pytest.raises(SystemExit) as stopped:
        convert_shim.main()
    (missing,) = set(GUARDED) - {kept}
    assert missing in str(stopped.value.code), stopped.value.code
    assert not (tmp_path / "ran").exists()


def test_fetch_turns_the_shim_s_refusal_into_its_own_sentence(tmp_path, monkeypatch):
    """Exit code 3 is the shim's refusal: fetch names the repo and revision, says why, and
    points to the ready-made GGUF route. Nothing is recorded."""
    repo = Path(__file__).resolve().parents[1]
    model = read_models(repo / "models.toml")["smollm2-135m-instruct"]
    with pytest.raises(ConfigError) as refused:
        converting(tmp_path, monkeypatch, fail="convert", code=3)
    message = str(refused.value)
    assert f"{model.repo} at {model.revision[:12]}" in message, message
    assert REFUSED in message, message
    assert 'route = "gguf"' in message, message
    assert not (tmp_path / "local" / "models.lock").exists()


@pytest.mark.parametrize("code", [1, 3])  # failed, or the shim refused
def test_a_conversion_that_doesn_t_finish_deletes_its_unfinished_file(tmp_path, monkeypatch, code):
    """The converter writes NAME.gguf.partial as it goes: up to the model's size, 13.8 GB for
    gpt-oss-20b. One that fails or is refused leaves nothing anyone can use, so it goes."""
    written = []

    def seen(command):
        if "--outfile" in command:  # the converter starts, and writes part of its file
            outfile = Path(command[command.index("--outfile") + 1])
            outfile.write_bytes(b"GGUF, half")
            written.append(outfile)

    with pytest.raises(ConfigError):
        converting(tmp_path, monkeypatch, fail="convert", seen=seen, code=code)
    assert [(path.name.endswith(".gguf.partial"), path.exists()) for path in written] == [
        (True, False)
    ]


def test_a_conversion_stopped_with_ctrl_c_deletes_its_unfinished_file(tmp_path, monkeypatch):
    """Ctrl-C while the converter runs stops the fetch as a failure does: the partial file
    goes too."""
    written = []

    def stopped(command):
        if "--outfile" in command:
            outfile = Path(command[command.index("--outfile") + 1])
            outfile.write_bytes(b"GGUF, half")
            written.append(outfile)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        converting(tmp_path, monkeypatch, seen=stopped)
    assert [(path.name.endswith(".gguf.partial"), path.exists()) for path in written] == [
        (True, False)
    ]


@pytest.mark.parametrize("name", ["TRUST_REMOTE_CODE", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"])
def test_the_converter_runs_without_a_variable_that_lets_a_model_file_s_pickle_run(
    tmp_path, monkeypatch, name
):
    """Some loads run a pickle a model file holds only when a variable says so: transformers'
    own vocabulary and index loads with TRUST_REMOTE_CODE set, and torch's loads that don't
    say weights_only with TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD set. Set for another tool, neither
    reaches the converter; the rest of the environment does, offline."""
    monkeypatch.setenv(name, "1")
    monkeypatch.setenv("MADE_UP_SETTING", "kept")
    *_, (convert, kwargs) = converting(tmp_path, monkeypatch)
    assert convert[1:3] == ["-I", str(SHIM)], convert
    left_out = {name} - kwargs["env"].keys()  # not the environment: a failure would print it
    assert left_out == {name}
    assert kwargs["env"]["MADE_UP_SETTING"] == "kept"
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"


@pytest.mark.parametrize("value", ["1", ""])
def test_a_set_no_local_gguf_stops_the_fetch_before_the_download(tmp_path, monkeypatch, value):
    """llama.cpp's converter writes the file with the installed gguf package, not the one at
    the pinned commit, when NO_LOCAL_GGUF is set at all, even empty. Set for another tool, it
    stops the fetch rather than change the bytes unseen."""
    monkeypatch.setenv("NO_LOCAL_GGUF", value)
    seen: list[list[str]] = []
    with pytest.raises(ConfigError) as stopped:
        converting(tmp_path, monkeypatch, seen=seen.append)
    message = str(stopped.value)
    assert "NO_LOCAL_GGUF is set" in message, message
    assert "Unset it, then fetch again." in message, message
    assert "Not converted or recorded in local/models.lock." in message, message
    assert seen == []
    assert not (tmp_path / "local" / "models.lock").exists()


@pytest.mark.live
@pytest.mark.parametrize("form", [*FORMS, "lightglue"])
def test_the_converter_s_own_environment_runs_no_model_repo_s_code(
    converter_python, tmp_path, form
):
    """The guard in the converter's environment, at the transformers llama.cpp pins. There
    LightGlue's config load also asks for trust, for a folder its config.json names (not so
    in Clarity's transformers 5, so this form is live only). Live: it needs the converter's
    environment."""
    assert_refused(shimmed(tmp_path, form, python=converter_python), tmp_path)


@pytest.mark.live
def test_llama_cpp_s_converter_reaches_no_tokenizer_save_through_a_repo_s_code(
    converter_python, tmp_path
):
    """At llama.cpp's pinned commit, a tokenizer_config.json naming HybridDNATokenizer makes
    the converter load the tokenizer with trust_remote_code=True and later call its
    save_pretrained, which at transformers 4.57.6 can write outside its folder
    (GHSA-xrqw-3rrv-vx5w). The tokenizer is a repo's own code, so the shim refuses the load
    before either runs: exit 3, and the code never imported. A made-up folder of JSON files
    and one .py, converted vocabulary only, so it needs no weights. Live: it needs the
    converter's environment and llama.cpp's converter."""
    folder = tmp_path / "model"
    folder.mkdir()
    hparams = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "vocab_size": 8,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6,
    }
    (folder / "config.json").write_text(json.dumps(hparams), "utf-8")
    asked = {
        "tokenizer_class": "HybridDNATokenizer",
        "auto_map": {"AutoTokenizer": ["custom.Tok", None]},
    }
    (folder / "tokenizer_config.json").write_text(json.dumps(asked), "utf-8")
    ran = str(tmp_path / "ran")
    code = f"from pathlib import Path\nPath({ran!r}).write_text('ran')\nclass Tok:\n    pass\n"
    (folder / "custom.py").write_text(code, "utf-8")
    repo = Path(__file__).resolve().parents[1]
    converter = load_server_config(repo).llama_cpp_dir / "convert_hf_to_gguf.py"
    script = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(converter.parent)!r})\n"
        f"sys.argv = [{str(converter)!r}, *sys.argv[1:]]\n"
        f"runpy.run_path({str(converter)!r}, run_name='__main__')\n"
    )
    out = str(tmp_path / "out.gguf")
    done = run_shim(
        tmp_path, script, str(folder), "--vocab-only", "--outfile", out, python=converter_python
    )
    assert_refused(done, tmp_path)


@pytest.mark.live
@pytest.mark.parametrize(
    ("model_type", "tokenizer_class"),
    [("bloom", "BloomTokenizerFast"), ("cohere", "CohereTokenizerFast")],
)
def test_bloom_and_cohere_tokenizers_still_load_under_the_shim_in_the_converter_s_environment(
    converter_python, tmp_path, model_type, tokenizer_class
):
    """At transformers 4.57.6, Bloom's and Cohere's fast tokenizers with add_prefix_space
    unpickle their pre-tokenizer and decoder. Under the shim's restricted unpickler a made-up
    folder of each still loads, with the prefix space set on both. Live: it needs the
    converter's environment."""
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    folder = tmp_path / "model"
    folder.mkdir()
    made = Tokenizer(BPE(vocab={"a": 0, "b": 1, "<unk>": 2}, merges=[], unk_token="<unk>"))
    made.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    made.decoder = decoders.ByteLevel()
    made.save(str(folder / "tokenizer.json"))
    (folder / "config.json").write_text(json.dumps({"model_type": model_type}), "utf-8")
    asked = {"tokenizer_class": tokenizer_class, "add_prefix_space": True}
    (folder / "tokenizer_config.json").write_text(json.dumps(asked), "utf-8")
    script = (
        "import json, sys\nfrom transformers import AutoTokenizer\n"
        "loaded = AutoTokenizer.from_pretrained(sys.argv[1])\n"
        "parts = [loaded.backend_tokenizer.pre_tokenizer, loaded.backend_tokenizer.decoder]\n"
        "states = [json.loads(part.__getstate__()) for part in parts]\n"
        "open(sys.argv[2], 'w').write(json.dumps([type(loaded).__name__, states]))\n"
    )
    seen = tmp_path / "seen.json"
    done = run_shim(tmp_path, script, str(folder), str(seen), python=converter_python)
    assert done.returncode == 0, done.stdout + done.stderr
    name, states = json.loads(seen.read_text("utf-8"))
    assert name == tokenizer_class
    assert [state["add_prefix_space"] for state in states] == [True, True], states


# --- The converter is given only the files fetch downloaded ------------------------------

# A snapshot as other tools can leave it: the files fetch asks for (a module's folder and
# the weights key's pickle among them), and a model card, code and a copy in original/ that
# fetch never asks for.
SNAPSHOT_FILES = {
    "config.json": b"{}",
    "tokenizer.json": b"{}",
    "sentencepiece.bpe.model": b"made-up vocabulary",
    "1_Pooling/config.json": b"{}",
    "README.md": b"---\nlicense: mit\n---\n",
    "custom.py": b"raise SystemExit('made-up code')\n",
    "original/params.json": b"{}",
    "original/tokenizer.model": b"made-up vocabulary",
    "colbert_linear.pt": b"made-up pickle",
}
REVISION = "3123456789abcdef0123456789abcdef01234567"  # CONVERT_MODEL's
CONVERTER_READS = {
    "config.json",
    "tokenizer.json",
    "sentencepiece.bpe.model",
    "1_Pooling/config.json",
    "pytorch_model.bin",
}


def converter_folder(started: list[list[str]]) -> Path:
    """The model folder the one converter started was given."""
    (command,) = started
    return Path(command[command.index("--outtype") - 1])


def files_in(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if not p.is_dir()}


def test_the_converter_reads_only_the_files_fetch_asked_for(root, tmp_path, monkeypatch):
    """The converter reads its model folder, and the snapshot folder in the Hugging Face
    cache is shared: a file another tool downloaded there (a model card, which the
    converter copies into the GGUF) would change the bytes. So it reads a folder of links to
    the files fetch's own lists select, and nothing else."""
    started = fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    assert files_in(converter_folder(started)) == CONVERTER_READS


def test_the_converter_s_folder_is_named_for_the_revision_and_links_to_the_snapshot(
    root, tmp_path, monkeypatch
):
    """The converter falls back to its folder's name for the model's name, so the folder
    keeps the snapshot's: the revision. Each link's target is absolute, so a moved Clarity
    folder keeps them."""
    started = fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    folder = converter_folder(started)
    model = load_models(root)["embedder"]
    assert folder == root / "models" / "embedder" / model.revision
    snapshot = tmp_path / "snapshot"
    for name in CONVERTER_READS:
        target = os.readlink(folder / name)
        assert Path(target).is_absolute(), target
        assert Path(target) == snapshot.absolute() / name, target


def test_a_link_left_by_an_earlier_fetch_is_gone(root, tmp_path, monkeypatch):
    """A file an earlier fetch linked, which the snapshot no longer has or fetch no longer
    asks for, isn't in the folder the converter reads."""
    folder = root / "models" / "embedder" / REVISION
    (folder / "onnx").mkdir(parents=True)
    os.symlink(tmp_path / "snapshot" / "README.md", folder / "README.md")
    os.symlink(tmp_path / "snapshot" / "onnx" / "config.json", folder / "onnx" / "config.json")
    started = fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    assert files_in(converter_folder(started)) == CONVERTER_READS


def test_a_file_fetch_didn_t_link_stops_the_fetch(root, tmp_path, monkeypatch):
    """Fetch clears its links folder before it links again, and it deletes only what it
    made: a regular file there, which fetch never writes, stops the fetch and stays."""
    folder = root / "models" / "embedder" / REVISION
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text("made-up notes", "utf-8")
    with pytest.raises(ConfigError) as stopped:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    message = str(stopped.value)
    assert f"{folder / 'notes.txt'} isn't a link" in message, message
    assert "Not converted or recorded in local/models.lock." in message, message
    assert (folder / "notes.txt").read_text("utf-8") == "made-up notes"


@pytest.mark.parametrize("kind", ["a link", "a file"])
def test_a_links_folder_that_isn_t_a_folder_stops_the_fetch(root, tmp_path, monkeypatch, kind):
    """Fetch clears only a links folder it made. A link in its place would have it clear
    the folder the link names, and a file isn't one it writes: either stops the fetch, and
    nothing is deleted."""
    folder = root / "models" / "embedder" / REVISION
    folder.parent.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "notes.txt").write_text("made-up notes", "utf-8")
    if kind == "a link":
        os.symlink(elsewhere, folder)
    else:
        folder.write_text("made-up notes", "utf-8")
    with pytest.raises((ConfigError, OSError)) as stopped:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    message = str(stopped.value)
    assert f"{folder} isn't a folder fetch made. Move it." in message, repr(stopped.value)
    assert "Not converted or recorded in local/models.lock." in message, message
    assert (elsewhere / "notes.txt").read_text("utf-8") == "made-up notes"
    assert folder.is_symlink() if kind == "a link" else folder.is_file()


def test_finder_s_ds_store_goes_with_the_links(root, tmp_path, monkeypatch):
    """Finder writes .DS_Store into a folder it shows, so fetch deletes it with the links
    rather than stop."""
    folder = root / "models" / "embedder" / REVISION
    (folder / "1_Pooling").mkdir(parents=True)
    for place in (folder, folder / "1_Pooling"):
        (place / ".DS_Store").write_bytes(b"made-up Finder settings")
    started = fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    assert files_in(converter_folder(started)) == CONVERTER_READS


def test_a_hidden_file_fetch_didn_t_link_stops_the_fetch(root, tmp_path, monkeypatch):
    """.DS_Store is the one file fetch deletes without having made it. Another hidden file
    is someone's, so it stops the fetch and stays."""
    folder = root / "models" / "embedder" / REVISION
    folder.mkdir(parents=True)
    (folder / ".notes").write_text("made-up notes", "utf-8")
    with pytest.raises(ConfigError) as stopped:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    assert f"{folder / '.notes'} isn't a link" in str(stopped.value), stopped.value
    assert (folder / ".notes").read_text("utf-8") == "made-up notes"


def test_a_link_that_can_t_be_deleted_stops_the_fetch_with_a_sentence(root, tmp_path, monkeypatch):
    """Deleting an earlier fetch's links can fail, in a folder made read-only, say. The fetch
    stops with the reason and what to do, not a traceback."""
    folder = root / "models" / "embedder" / REVISION
    folder.mkdir(parents=True)
    os.symlink(tmp_path / "snapshot" / "README.md", folder / "README.md")

    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "unlink", refuse)
    with pytest.raises((ConfigError, OSError)) as stopped:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    message = str(stopped.value)
    assert isinstance(stopped.value, ConfigError), repr(stopped.value)
    assert "couldn't delete the links an earlier fetch made" in message, message
    assert "Permission denied" in message, message
    assert "Not converted or recorded in local/models.lock." in message, message
    assert not (root / "models" / "embedder" / "converter-versions.json").exists()


def test_a_file_put_in_the_folder_while_fetch_deletes_isn_t_deleted(root, tmp_path, monkeypatch):
    """Fetch deletes only the links it made, file by file, not the folder whole: a file put
    there while it deletes them stops the fetch and stays."""
    started = fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    folder = converter_folder(started)
    unlink = os.unlink

    def delete(path, *args, **kwargs):
        if not (folder / "notes.txt").exists():
            (folder / "notes.txt").write_text("made-up notes", "utf-8")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", delete)
    with pytest.raises(ConfigError) as stopped:
        models.link_source(root, load_models(root)["embedder"], tmp_path / "snapshot", folder)
    assert "couldn't delete the links an earlier fetch made" in str(stopped.value), stopped.value
    assert (folder / "notes.txt").read_text("utf-8") == "made-up notes"


def test_the_lock_names_the_converter_s_folder_and_the_snapshot(root, tmp_path, monkeypatch):
    """The command the lock records is the one that ran, on the links folder; source_dir
    still names the snapshot, which the Transformers backend and the weights' hashes read."""
    fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    entry = models.read_lock(root)["models"]["embedder"]
    model = load_models(root)["embedder"]
    command = entry["converter"]["command"][-1]
    assert command[command.index("--outtype") - 1] == f"models/embedder/{model.revision}"
    assert entry["source_dir"] == portable_path(str(tmp_path / "snapshot"), root)


def test_a_link_that_can_t_be_made_stops_the_fetch(root, tmp_path, monkeypatch):
    """No silent fallback to the snapshot folder: a link the system refuses stops the fetch
    before the converter, with the file and the reason."""

    def refuse(target, link, *args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "symlink", refuse)
    with pytest.raises(ConfigError) as stopped:
        fetched_with(root, tmp_path, monkeypatch, PICKLE, SNAPSHOT_FILES)
    message = str(stopped.value)
    assert "Operation not permitted" in message, message
    assert "Not converted or recorded in local/models.lock." in message, message
    assert not (root / "models" / "embedder" / "converter-versions.json").exists()
    assert "embedder" not in models.read_lock(root)["models"]


# --- One fetch of a model at a time ------------------------------------------------------


def fetch_to_the_download(root: Path, monkeypatch) -> list[str]:
    """models.fetch on WITH_WEIGHTS, stopped by a made-up refusal at the download. Returns
    the repos it started to download."""
    (root / "models.toml").write_text(WITH_WEIGHTS, encoding="utf-8")
    server = load_server_config(root)
    monkeypatch.setattr(models, "git_state", lambda path: {"commit": server.llama_cpp_commit})
    monkeypatch.delenv("NO_LOCAL_GGUF", raising=False)
    started: list[str] = []

    def download(repo, revision, patterns, skip=None):
        started.append(repo)
        raise ConfigError("Made-up stop at the download.")

    monkeypatch.setattr(models, "_download", download)
    models.fetch(root, load_models(root)["embedder"], server)
    return started


def test_a_second_fetch_of_a_model_stops_while_the_first_runs(root, monkeypatch):
    """Two fetches of one model would share its converter's outfile, versions file and
    convert.log, so one could record a sha256 the other's file doesn't have. A fetch holds
    the model's lock, and a second one stops at once, before its download, rather than wait
    unseen: it never sleeps for the lock."""
    import time

    from filelock import FileLock

    def sleep(seconds):
        raise AssertionError(f"The fetch waited {seconds} s for the lock.")

    (root / "models" / "embedder").mkdir(parents=True)
    first = FileLock(root / "models" / "embedder" / "fetch.lock")
    with first.acquire(blocking=False), pytest.raises(ConfigError) as stopped:
        monkeypatch.setattr(time, "sleep", sleep)
        fetch_to_the_download(root, monkeypatch)
    message = str(stopped.value)
    assert message == "Another fetch of embedder is running; wait for it to finish.", message


@pytest.mark.parametrize("ends", ["stopped", "finished"])
def test_a_fetch_that_ended_frees_the_model_s_lock(root, monkeypatch, ends):
    """The lock goes when the fetch ends, stopped or finished, so the next fetch runs. The
    test keeps every lock fetch made, so a lock left held isn't freed by its object going."""
    import filelock

    made: list = []

    def kept(*args, **kwargs):
        lock = real(*args, **kwargs)
        made.append(lock)
        return lock

    real = filelock.FileLock
    monkeypatch.setattr(filelock, "FileLock", kept)
    if ends == "finished":
        monkeypatch.setattr(models, "fetch_convert", lambda root, model, server: None)
    for _ in range(2):
        if ends == "finished":
            (root / "models.toml").write_text(WITH_WEIGHTS, encoding="utf-8")
            models.fetch(root, load_models(root)["embedder"], load_server_config(root))
        else:
            with pytest.raises(ConfigError) as stopped:
                fetch_to_the_download(root, monkeypatch)
            assert str(stopped.value) == "Made-up stop at the download.", stopped.value
    assert len(made) == 2
    assert [lock.is_locked for lock in made] == [False, False]


# --- The converter's environment, hashed ---------------------------

REQUIREMENTS = Path(models.__file__).with_name("converter-requirements.txt")
MADE_UP_REQUIREMENTS = "made-up==1.0 --hash=sha256:" + "0" * 64 + "\n"


def made_up_requirements(root: Path) -> Path:
    """Where `converting` puts its made-up requirements file: outside the root's top level,
    since Clarity reads the file from its own code, not from the root."""
    return root / "code" / "converter-requirements.txt"


def converting(
    root: Path,
    monkeypatch,
    fail: str | None = None,
    seen=lambda command: None,
    requirements: Path | None = None,
    code: int = 1,
) -> list[tuple[list[str], dict]]:
    """fetch_convert on the shipped SmolLM2 entry, into `root`, with every command stubbed:
    `uv venv` makes its folder and python; the converter writes its outfile and versions
    file. `fail` names the command that exits `code` (venv, install or convert); `seen` is called
    with each command as it starts, and with ["download", REPO] for the download. The requirements
    file is `requirements`, or a made-up one (made_up_requirements) written unless it's
    there. Returns the commands started, with their keyword arguments."""
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    server = load_server_config(repo)
    model = read_models(repo / "models.toml")["smollm2-135m-instruct"]  # shipped only
    if requirements is None:
        requirements = made_up_requirements(root)
        requirements.parent.mkdir(parents=True, exist_ok=True)
        if not requirements.is_file():
            requirements.write_text(MADE_UP_REQUIREMENTS, "utf-8")
    monkeypatch.setattr(models, "CONVERTER_REQUIREMENTS", requirements)
    snapshot = root / "snapshot"
    snapshot.mkdir(exist_ok=True)
    monkeypatch.setattr(models, "git_state", lambda path: {"commit": server.llama_cpp_commit})

    def download(repo, revision, patterns, skip=None):
        seen(["download", repo])
        return snapshot

    monkeypatch.setattr(models, "_download", download)
    started: list[tuple[list[str], dict]] = []

    class Process:
        def __init__(self, command, **kwargs):
            seen(command)
            started.append((command, kwargs))
            kind = {"venv": "venv", "pip": "install"}.get(command[1], "convert")
            if kind == "venv":  # --clear: whatever was in the folder goes, the marker too
                shutil.rmtree(command[-1], ignore_errors=True)
                env_python(Path(command[-1])).parent.mkdir(parents=True)
                env_python(Path(command[-1])).write_text("")
            if kind == "convert" and fail != "convert":
                outfile = Path(command[command.index("--outfile") + 1])
                outfile.write_bytes(b"GGUF converted")
                versions = {"python": "3.13", "packages": {"torch": "0", "transformers": "0"}}
                (outfile.parent / "converter-versions.json").write_text(json.dumps(versions))
            self.code = code if kind == fail else 0
            self.stdout = iter(())

        def wait(self):
            return self.code

    monkeypatch.setattr(subprocess, "Popen", Process)
    models.fetch_convert(root, model, server)
    return started


def env_python(env: Path) -> Path:
    return env / "Scripts" / "python.exe" if os.name == "nt" else env / "bin" / "python"


def test_the_converter_s_environment_is_made_from_the_hashed_requirements(tmp_path, monkeypatch):
    """`uv run --with-requirements` doesn't check a file's hashes (uv 0.11.19 installed and ran
    one with a zeroed hash), so Clarity makes the environment itself: `uv venv`, then `uv pip
    install` with hashes required, then that environment's Python with -I. A fresh venv holds
    only what the file installs, not Clarity's .venv or src; --no-project and --no-config keep
    Clarity's pyproject.toml and your uv settings out. The lock records the three commands."""
    monkeypatch.delenv("UV", raising=False)  # run from a shell, not by uv: plain `uv`
    started = converting(tmp_path, monkeypatch)
    assert len(started) == 3, started  # make the environment, install, convert
    venv, install, convert = [command for command, _ in started]
    env = tmp_path / "models" / ".converter"
    assert venv[:2] == ["uv", "venv"] and venv[-1] == str(env), venv
    assert venv[venv.index("--python") + 1] == "3.13", venv
    # Only a Python uv installed, never conda's, Homebrew's or the system's
    assert "--managed-python" in venv, venv
    assert {"--clear", "--no-project", "--no-config"} <= set(venv), venv
    assert install[:3] == ["uv", "pip", "install"] and "--require-hashes" in install, install
    # --require-hashes doesn't cover an sdist's build dependencies (its build backend comes
    # unhashed from the index and runs): only wheels, every one of them hashed.
    assert "--no-build" in install, install
    assert install[install.index("-r") + 1] == str(made_up_requirements(tmp_path)), install
    assert install[install.index("--python") + 1] == str(env), install
    assert "--no-config" in install, install
    assert convert[:2] == [str(env_python(env)), "-I"], convert
    # Through the shim, which guards the converter and records its versions, on the links
    repo = Path(__file__).resolve().parents[1]
    model = read_models(repo / "models.toml")["smollm2-135m-instruct"]
    out_dir = tmp_path / "models" / model.name
    converter = load_server_config(repo).llama_cpp_dir / "convert_hf_to_gguf.py"
    expected = [SHIM, out_dir / "converter-versions.json", converter, out_dir / model.revision]
    assert convert[2:6] == [str(part) for part in expected], convert
    lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
    recorded = lock["models"]["smollm2-135m-instruct"]["converter"]["command"]
    assert recorded == [
        [portable_path(part, tmp_path, resolve=False) for part in command]
        for command in (venv, install, convert)
    ]
    assert recorded[0][-1] == "models/.converter", recorded


def test_the_lock_records_the_sha256_of_the_requirements_the_converter_ran_with(
    tmp_path, monkeypatch
):
    """The converter's lock entry holds the sha256 of the
    converter-requirements.txt its environment was installed from, so a conversion says
    which pins made it; a changed file changes it."""

    def recorded() -> str | None:
        lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
        return lock["models"]["smollm2-135m-instruct"]["converter"].get("requirements_sha256")

    requirements = made_up_requirements(tmp_path)
    converting(tmp_path, monkeypatch)
    first = hashlib.sha256(requirements.read_bytes()).hexdigest()
    assert recorded() == first
    requirements.write_text(MADE_UP_REQUIREMENTS.replace("1.0", "1.1"), "utf-8")
    converting(tmp_path, monkeypatch)
    assert recorded() == hashlib.sha256(requirements.read_bytes()).hexdigest() != first


def test_the_lock_holds_the_requirements_hash_the_environment_was_checked_against(
    tmp_path, monkeypatch
):
    """A requirements file that changes while the
    converter runs (a `git pull` during an 8B conversion, say) doesn't change what the lock
    records. The hash is the one taken when the environment was checked or made."""
    requirements = made_up_requirements(tmp_path)
    requirements.parent.mkdir(parents=True)
    requirements.write_text(MADE_UP_REQUIREMENTS, "utf-8")
    first = hashlib.sha256(requirements.read_bytes()).hexdigest()

    def seen(command):
        if command[1:2] == ["-I"]:  # the converter starts: the file changes under it
            requirements.write_text(MADE_UP_REQUIREMENTS.replace("1.0", "1.1"), "utf-8")

    converting(tmp_path, monkeypatch, seen=seen)
    lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
    recorded = lock["models"]["smollm2-135m-instruct"]["converter"]["requirements_sha256"]
    assert recorded == first


def test_the_lock_names_the_gguf_package_at_the_pinned_commit(tmp_path, monkeypatch):
    """The converter writes the file with the checkout's own gguf-py, since fetch stops on
    NO_LOCAL_GGUF, so the record names that commit, not an installed version."""
    monkeypatch.delenv("NO_LOCAL_GGUF", raising=False)
    converting(tmp_path, monkeypatch)
    lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
    commit = load_server_config(Path(__file__).resolve().parents[1]).llama_cpp_commit
    recorded = lock["models"]["smollm2-135m-instruct"]["converter"]["gguf"]
    assert recorded == f"gguf-py at llama.cpp {commit[:12]}", recorded


def test_the_converter_runs_the_uv_that_runs_clarity(tmp_path, monkeypatch):
    """install.sh runs Clarity under `env -i` with a PATH that doesn't hold ~/.local/bin,
    where uv's installer puts uv; uv sets UV to itself for what it runs, so the converter
    uses that uv, as setup does."""
    uv = "/Users/made-up/.local/bin/uv"
    monkeypatch.setenv("UV", uv)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # install.sh's PATH: no ~/.local/bin
    venv, install, _ = models.converter_commands(tmp_path)
    assert venv[0] == uv and install[0] == uv


def test_a_uv_in_the_home_folder_is_recorded_from_the_home_folder(tmp_path, monkeypatch):
    """The lock may be committed (scripts/refresh_lock.py), so a uv under the home folder is
    recorded as `~/...`, with no user name, like the lock's other paths."""
    monkeypatch.setenv("UV", str(Path.home() / ".local" / "bin" / "uv"))
    converting(tmp_path, monkeypatch)
    lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
    recorded = lock["models"]["smollm2-135m-instruct"]["converter"]["command"]
    assert [recorded[0][0], recorded[1][0]] == ["~/.local/bin/uv"] * 2, recorded


def test_the_converter_s_environment_is_said_before_it_is_made(tmp_path, monkeypatch, capsys):
    """Clarity writes files only visibly: the folder is named before `uv venv` writes it."""
    printed: dict[str, str] = {}

    def seen(command):
        printed.setdefault(command[1], capsys.readouterr().out)

    converting(tmp_path, monkeypatch, seen=seen)
    assert "venv" in printed, printed
    assert "models/.converter" in printed["venv"], printed
    # the file's path in Clarity's folder, as the Converting line gives the shim's: findable
    assert " code/converter-requirements.txt " in printed["venv"], printed


CONVERTED = hashlib.sha256(b"GGUF converted").hexdigest()  # what `converting` writes


def shipped_conversion(
    root: Path, sha256: str, same_commit: bool = True, same_revision: bool = True
) -> None:
    """A shipped models.lock in `root` with SmolLM2's real entry, converted at server.toml's
    llama.cpp commit (or another) from its revision (or another), with the GGUF sha256
    `sha256`. Its weight list is left out: the made-up download's weights aren't SmolLM2's,
    and a fetch refuses weights that don't match the list."""
    repo = Path(__file__).resolve().parents[1]
    entry = json.loads((repo / "models.lock").read_text("utf-8"))["models"]["smollm2-135m-instruct"]
    entry.pop("weight_files", None)
    commit = load_server_config(repo).llama_cpp_commit if same_commit else "f" * 40
    entry = {**entry, "gguf": {**entry["gguf"], "sha256": sha256}, "llama_cpp": {"commit": commit}}
    if not same_revision:
        entry["revision"] = "e" * 40
    lock = {"schema_version": 1, "models": {"smollm2-135m-instruct": entry}}
    (root / "models.lock").write_text(json.dumps(lock), "utf-8")


DIFFERS = "Note: smollm2-135m-instruct's GGUF (sha256 {new}) differs from the shipped one"


def test_a_conversion_unlike_the_shipped_one_is_said(tmp_path, monkeypatch, capsys):
    """A fetch records its GGUF in local/models.lock, which wins
    over the shipped entry, so a conversion that came out different (another Python, say)
    would be used without a word. Same revision, same llama.cpp commit, another sha256: one
    sentence says so. It's a flag, not a refusal: the entry is still recorded."""
    shipped_conversion(tmp_path, "1" * 64)
    converting(tmp_path, monkeypatch)
    out = capsys.readouterr().out
    said = DIFFERS.format(new=CONVERTED[:12]) + (
        " in models.lock (111111111111). Both were converted from the same revision at the same "
        "llama.cpp commit. Compare the two entries' converter records to look for what else "
        "differed."
    )
    assert said in out, out
    lock = json.loads((tmp_path / "local" / "models.lock").read_text("utf-8"))
    assert lock["models"]["smollm2-135m-instruct"]["gguf"]["sha256"] == CONVERTED


@pytest.mark.parametrize(
    "case", ["same sha256", "another llama.cpp commit", "another revision", "nothing shipped"]
)
def test_a_conversion_like_the_shipped_one_or_not_comparable_says_nothing(
    tmp_path, monkeypatch, capsys, case
):
    """The same bytes say nothing; nor does another llama.cpp commit or revision, whose
    conversion may rightly differ, or a model the shipped lock doesn't hold."""
    if case != "nothing shipped":
        sha256 = CONVERTED if case == "same sha256" else "1" * 64
        commit, revision = case != "another llama.cpp commit", case != "another revision"
        shipped_conversion(tmp_path, sha256, same_commit=commit, same_revision=revision)
    converting(tmp_path, monkeypatch)
    assert "differs from the shipped one" not in capsys.readouterr().out


def test_the_converter_s_environment_is_made_again_only_when_the_requirements_change(
    tmp_path, monkeypatch
):
    """A marker in the environment holds the sha256 of the file it was made from: while the
    file is unchanged, a fetch only converts; a changed file (a new llama.cpp pin) remakes it."""
    assert len(converting(tmp_path, monkeypatch)) == 3
    again = converting(tmp_path, monkeypatch)
    assert [command[:2] for command, _ in again] == [
        [str(env_python(tmp_path / "models" / ".converter")), "-I"]
    ]
    made_up_requirements(tmp_path).write_text(MADE_UP_REQUIREMENTS.replace("1.0", "1.1"), "utf-8")
    assert len(converting(tmp_path, monkeypatch)) == 3


def test_a_change_to_the_setup_commands_makes_the_environment_again(tmp_path, monkeypatch):
    """The marker covers the commands that made the environment as well as the file, so a
    new flag (--no-build, say) or Python version remakes an environment made without it."""
    assert len(converting(tmp_path, monkeypatch)) == 3
    monkeypatch.setattr(models, "CONVERTER_PYTHON", "3.12")
    again = [command for command, _ in converting(tmp_path, monkeypatch)]
    assert [command[1] for command in again][:2] == ["venv", "pip"], again


def test_the_venv_command_runs_without_uv_python_preference(tmp_path, monkeypatch):
    """uv refuses `--managed-python` beside
    UV_PYTHON_PREFERENCE (uv 0.11.19: "the argument `--managed-python` cannot be used with
    `--python-preference`"), so the venv command, and only it, runs without that variable.
    uv's other variables still reach it."""
    monkeypatch.setenv("UV_PYTHON_PREFERENCE", "only-managed")
    monkeypatch.setenv("UV_DEFAULT_INDEX", "https://index.example/simple")
    (venv, made), (install, installed), _ = converting(tmp_path, monkeypatch)
    assert venv[1] == "venv" and install[1] == "pip", (venv, install)
    env = made.get("env")
    assert env is not None and "UV_PYTHON_PREFERENCE" not in env, env
    assert env["UV_DEFAULT_INDEX"] == "https://index.example/simple"
    assert installed.get("env") is None  # the install inherits Clarity's environment


def test_an_environment_made_by_v0_4_5_s_commands_is_made_again(tmp_path, monkeypatch):
    """An environment made before `--managed-python`, on
    whichever Python 3.13 uv found first, is made again once, on a Python uv installed. A
    marker from today's commands is the control: with it, the fetch only converts."""
    monkeypatch.delenv("UV", raising=False)
    assert len(converting(tmp_path, monkeypatch)) == 3
    env = tmp_path / "models" / ".converter"
    _, install, _ = models.converter_commands(tmp_path)
    before = ["uv", "venv", "--clear", "--no-project", "--no-config", "--python", "3.13", str(env)]

    def mark(venv: list[str]) -> None:
        made_by = {
            "commands": [venv, install],
            "requirements": models.sha256_file(made_up_requirements(tmp_path)),
        }
        digest = hashlib.sha256(json.dumps(made_by).encode("utf-8")).hexdigest()
        (env / models.CONVERTER_MARKER).write_text(digest + "\n", "utf-8")

    mark(models.converter_commands(tmp_path)[0])
    assert len(converting(tmp_path, monkeypatch)) == 1
    mark(before)
    again = [command for command, _ in converting(tmp_path, monkeypatch)]
    assert [command[1] for command in again][:2] == ["venv", "pip"], again


def test_a_failed_remake_then_the_old_file_makes_it_again_in_full(tmp_path, monkeypatch):
    """A, then B whose install fails, then A again: `uv venv --clear` emptied the folder
    for B, so A's environment is gone and A is made again in full, not reused."""
    assert len(converting(tmp_path, monkeypatch)) == 3
    requirements = made_up_requirements(tmp_path)
    a = requirements.read_text("utf-8")
    requirements.write_text(a.replace("1.0", "1.1"), "utf-8")
    with pytest.raises(ConfigError):
        converting(tmp_path, monkeypatch, fail="install")
    requirements.write_text(a, "utf-8")
    assert len(converting(tmp_path, monkeypatch)) == 3


def test_an_environment_whose_python_is_gone_is_made_again(tmp_path, monkeypatch):
    """The marker alone doesn't make an environment usable: its python is a link to the one
    uv chose, which can be removed (`uv python uninstall`, a Homebrew upgrade)."""
    assert len(converting(tmp_path, monkeypatch)) == 3
    env_python(tmp_path / "models" / ".converter").unlink()
    again = [command for command, _ in converting(tmp_path, monkeypatch)]
    assert [command[1] for command in again][:2] == ["venv", "pip"], again


@pytest.mark.parametrize("kind", ["venv", "pip", "-I"])
def test_a_command_that_can_t_start_names_the_environment_as_safe_to_delete(
    tmp_path, monkeypatch, kind
):
    """uv missing from PATH, or the environment's python unrunnable, is a ConfigError, not a
    traceback: it names the environment and says deleting it is safe."""

    def cannot_start(command):
        if command[0] != "download" and command[1] == kind:
            raise FileNotFoundError(2, "No such file or directory", command[0])

    if kind == "-I":  # the environment exists, so only the converter runs
        converting(tmp_path, monkeypatch)
    try:
        converting(tmp_path, monkeypatch, seen=cannot_start)
    except Exception as error:  # the red is the type, asserted below
        caught = error
    else:
        pytest.fail("no error")
    assert isinstance(caught, ConfigError), repr(caught)
    assert "models/.converter" in str(caught) and "safe to delete" in str(caught), caught


@pytest.mark.parametrize("fail", ["venv", "install"])
def test_a_failed_environment_leaves_no_marker_so_the_next_fetch_makes_it_again(
    tmp_path, monkeypatch, fail
):
    """A failed `uv venv` or install stops the fetch before the converter, names
    convert.log, records nothing, and leaves no marker, so the next fetch starts over."""
    with pytest.raises(ConfigError, match=r"converter's environment.*convert\.log") as caught:
        converting(tmp_path, monkeypatch, fail=fail)
    # uv's words for a file whose sha256 isn't the pinned one: say what they mean
    assert '"Hash mismatch"' in str(caught.value), caught.value
    assert not (tmp_path / "local" / "models.lock").exists()
    assert len(converting(tmp_path, monkeypatch)) == 3


def test_the_requirements_come_from_clarity_s_code_not_the_root(tmp_path):
    """The file goes with the code that uses it, beside convert_shim.py: a root holds only what
    fetch writes (models/, local/models.lock), so a scratch root converts as is."""
    install = models.converter_commands(tmp_path)[1]
    assert install[install.index("-r") + 1] == str(REQUIREMENTS), install
    assert REQUIREMENTS.is_file(), REQUIREMENTS


def test_a_missing_requirements_file_stops_before_any_download(tmp_path, monkeypatch):
    """A checkout without the file (deleted, say) stops with a ConfigError that names it,
    before anything is downloaded or run, not with a raw FileNotFoundError."""
    missing = tmp_path / "code" / "converter-requirements.txt"
    started: list[list[str]] = []
    with pytest.raises(Exception) as raised:
        converting(tmp_path, monkeypatch, seen=started.append, requirements=missing)
    assert isinstance(raised.value, ConfigError), repr(raised.value)
    assert str(missing) in str(raised.value), raised.value
    assert started == [], started  # no download, no command


def test_the_converter_runs_offline_with_no_terminal_input(tmp_path, monkeypatch):
    """The converter needs no network (everything it reads is
    in the snapshot), so HF_HUB_OFFLINE stops a tokenizer's auto_map from fetching code
    from another repo, and with stdin closed a "run the custom code? [y/N]" prompt, which
    would go unseen to convert.log, is refused. uv's first-index strategy is passed, so
    UV_INDEX_STRATEGY in your shell can't merge indexes (the hashes would refuse another
    file anyway). Making the environment needs the network, so it keeps HF_HUB_OFFLINE."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    started = converting(tmp_path, monkeypatch)
    assert len(started) == 3, started  # make the environment, install, convert
    (_, _), (install, install_kwargs), (_, kwargs) = started
    env = kwargs.get("env") or {}
    assert env.get("HF_HUB_OFFLINE") == "1", kwargs
    assert {k: v for k, v in env.items() if k != "HF_HUB_OFFLINE"} == {
        k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"
    }
    assert kwargs.get("stdin") == subprocess.DEVNULL, kwargs
    assert install_kwargs.get("stdin") == subprocess.DEVNULL, install_kwargs
    assert install[install.index("--index-strategy") + 1] == "first-index", install


def requirement_lines() -> list[str]:
    """converter-requirements.txt's requirements, each on one line, without comments."""
    assert REQUIREMENTS.is_file(), f"{REQUIREMENTS.name} is missing"
    text = REQUIREMENTS.read_text("utf-8").replace("\\\n", " ")
    return [
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]


def test_every_converter_requirement_is_pinned_with_its_hashes():
    """Each line is NAME==VERSION, at most a platform marker, and its sha256 hashes: no index
    URL, no unpinned or unhashed package, so `--require-hashes` checks every file."""
    import re

    lines = requirement_lines()
    assert lines
    pinned = re.compile(
        r"[A-Za-z0-9._-]+==[A-Za-z0-9.+]+( ; sys_platform == '\w+')?( --hash=sha256:[0-9a-f]{64})+"
    )
    assert [line for line in lines if not pinned.fullmatch(line)] == []


def test_the_converter_requirements_are_the_versions_bge_m3_s_conversion_recorded():
    """The converter's requirements file pins the packages bge-m3's conversion recorded (the
    shipped models.lock's bge-m3 entry, converter.packages), so a conversion gets the same
    packages as before and no GGUF changes.
    Linux adds PyPI torch's NVIDIA libraries and triton, Windows colorama; macOS gets exactly
    the record. SmolLM2's record isn't compared: it was fetched before the converter ran
    isolated, so it lists Clarity's own packages (pytest, ruff, transformers 5.22.2), not what
    the converter imported. CI's live-cpu job checks its GGUF: a fetch in a scratch folder
    gives the sha256 the lock records."""
    import re

    def canonical(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    everywhere: dict[str, str] = {}
    markers: set[str] = set()
    for line in requirement_lines():
        spec, _, marker = line.split(" --hash")[0].partition(" ; ")
        name, version = spec.split("==")
        if marker:
            markers.add(marker)
        else:
            everywhere[canonical(name)] = version
    lock = json.loads((Path(__file__).resolve().parents[1] / "models.lock").read_text("utf-8"))
    record = lock["models"]["bge-m3"]["converter"]["packages"]
    assert everywhere == {canonical(name): version for name, version in record.items()}
    assert markers <= {"sys_platform == 'linux'", "sys_platform == 'win32'"}, markers


def test_the_converter_s_sentencepiece_is_pinned():
    """llama.cpp's converter requirements at the pin allow sentencepiece <0.3.0 but cap
    protobuf <5.0.0; sentencepiece 0.2.3's model_pb2 needs protobuf's runtime_version (5.26
    on), so bge-m3's vocabulary failed to load. The file pins 0.2.2, which imports with
    protobuf 4.25.9 on Python 3.13."""
    specs = {line.split(" ")[0] for line in requirement_lines()}
    assert {"sentencepiece==0.2.2", "protobuf==4.25.9"} <= specs, specs


@pytest.fixture(scope="module")
def converter_python(tmp_path_factory) -> list[str]:
    """The converter's environment, made by fetch_convert's own setup commands from Clarity's
    folder (where uv would find Clarity's .venv) in a scratch folder; the command that runs
    its python. As fetch_convert does, the venv command runs without UV_PYTHON_PREFERENCE,
    which uv refuses beside --managed-python. One per module: it installs torch. Live only:
    it needs the pinned packages (uv's cache, or the network)."""
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    venv, install, python = models.converter_commands(tmp_path_factory.mktemp("converter"))
    env = {k: v for k, v in os.environ.items() if k != "UV_PYTHON_PREFERENCE"}
    subprocess.run(venv, cwd=repo, check=True, stdin=subprocess.DEVNULL, env=env)
    subprocess.run(install, cwd=repo, check=True, stdin=subprocess.DEVNULL)
    return python


def in_converter(python: list[str], script: str, *args: str):
    """Run `script` in the converter's environment, from Clarity's folder; its last line of
    output, read as JSON."""
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [*python, "-c", script, *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.live
def test_the_converter_sees_nothing_of_claritys_environment_and_imports_its_pinned_packages(
    converter_python,
):
    """The converter's isolation: no .venv or src on sys.path, none of Clarity's dev tools
    installed, the transformers llama.cpp pins imported, and sentencepiece's protobuf module,
    which failed to load with sentencepiece 0.2.3 and protobuf 4 (bge-m3's vocabulary). Live:
    it needs the llama.cpp checkout and the converter's environment."""
    repo = Path(__file__).resolve().parents[1]
    server = load_server_config(repo)
    probe = (
        "import json, sys, transformers, sentencepiece\n"
        "from sentencepiece import sentencepiece_model_pb2\n"
        "from importlib.metadata import distributions\n"
        "names = sorted({d.metadata['Name'].lower() for d in distributions()})\n"
        "print(json.dumps({'path': sys.path, 'names': names,"
        " 'transformers': transformers.__version__}))\n"
    )
    seen = in_converter(converter_python, probe)
    venv_dir, src = str(repo / ".venv"), str(repo / "src")
    assert [p for p in seen["path"] if p.startswith((venv_dir, src))] == []
    assert {"pytest", "ruff", "ty", "clarity-chat"} & set(seen["names"]) == set()
    pinned = server.llama_cpp_dir / "requirements" / "requirements-convert_legacy_llama.txt"
    assert f"transformers=={seen['transformers']}" in pinned.read_text("utf-8"), seen


def requirements_of(path: Path) -> list[str]:
    """The requirement lines of a pip requirements file, following its `-r` lines (relative
    to the file's folder) and leaving out comments and option lines such as
    --extra-index-url: what it asks for, not where from."""
    lines = []
    for line in path.read_text("utf-8").splitlines():
        line = line.split(" #")[0].strip()
        if line.startswith("-r "):
            lines += requirements_of(path.parent / line.removeprefix("-r ").strip())
        elif line and not line.startswith(("#", "-")):
            lines.append(line)
    return lines


def test_requirements_of_follows_r_lines_and_leaves_out_options(tmp_path):
    (tmp_path / "reqs").mkdir()
    (tmp_path / "reqs" / "base.txt").write_text(
        'numpy~=2.2.6; python_version < "3.14"\n\n# a comment\ngguf>=0.1.0  # trailing\n'
    )
    (tmp_path / "reqs" / "top.txt").write_text(
        "-r ./base.txt\n--extra-index-url https://example.org/whl\n## torch\ntorch==2.11.0\n"
    )
    assert requirements_of(tmp_path / "reqs" / "top.txt") == [
        'numpy~=2.2.6; python_version < "3.14"',
        "gguf>=0.1.0",
        "torch==2.11.0",
    ]


@pytest.mark.live
def test_the_converter_s_pins_meet_llama_cpp_s_convert_requirements(converter_python):
    """converter-requirements.txt pins what a conversion ran with; llama.cpp's own file at the
    pinned commit says what its converter needs. Each of its requirements that applies to
    the converter's Python must be met by the installed pin, so a new llama.cpp pin that
    moves a range fails here, not in a conversion. Checked in the environment with its own
    `packaging` (a transformers dependency): Clarity adds none."""
    repo = Path(__file__).resolve().parents[1]
    server = load_server_config(repo)
    wanted = requirements_of(
        server.llama_cpp_dir / "requirements" / "requirements-convert_hf_to_gguf.txt"
    )
    check = (
        "import json, sys\n"
        "from importlib.metadata import PackageNotFoundError, version\n"
        "from packaging.requirements import Requirement\n"
        "checked, unmet = [], []\n"
        "for line in json.loads(sys.argv[1]):\n"
        "    wanted = Requirement(line)\n"
        "    if wanted.marker is not None and not wanted.marker.evaluate():\n"
        "        continue\n"
        "    try:\n"
        "        have = version(wanted.name)\n"
        "    except PackageNotFoundError:\n"
        "        have = None\n"
        "    checked.append(wanted.name)\n"
        "    if have is None or not wanted.specifier.contains(have, prereleases=True):\n"
        "        unmet.append([line, have])\n"
        "print(json.dumps({'checked': checked, 'unmet': unmet}))\n"
    )
    seen = in_converter(converter_python, check, json.dumps(wanted))
    assert seen["unmet"] == [], seen
    # numpy once (the other line is for Python 3.14), then the rest of what the files name
    assert sorted(seen["checked"]) == [
        "gguf",
        "numpy",
        "protobuf",
        "sentencepiece",
        "torch",
        "transformers",
    ], seen


def test_a_convert_fetch_refuses_a_llama_cpp_folder_whose_git_can_t_be_read(
    root, repo_around, monkeypatch
):
    """fetch_convert refuses a llama.cpp folder inside a repository whose own .git can't be read,
    not taking the commit of the repository around it. Real git."""
    server = load_server_config(root)
    (server.llama_cpp_dir / ".git").mkdir(parents=True)
    monkeypatch.setattr(models, "_download", lambda *args: pytest.fail("downloaded"))
    model = next(iter(load_models(root).values()))
    with pytest.raises(ConfigError) as refused:
        models.fetch_convert(root, model, server)
    assert repo_around[:12] not in str(refused.value)
    assert "not a git checkout of its own" in str(refused.value)
    assert str(refused.value).endswith(
        "), so Clarity can't check it against the commit server.toml pins, "
        f"{server.llama_cpp_commit}. Check out that commit there and rebuild."
    )
