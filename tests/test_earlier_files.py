"""A fetch that replaces a chat model's GGUF with other bytes keeps the earlier file and
names it in the lock's `earlier` list; the search model's file is replaced. `clarity replay`
runs a call on the file it was made with, when that file is kept and passes a start's
check; `clarity verify` hashes each earlier file; a hand-broken list is refused by name.

A scratch root with made-up model entries and bytes; made-up text only.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from clarity_chat import cli, models
from clarity_chat.models import lock_entry, read_lock
from clarity_chat.profiles import LOCAL_LOCK, ConfigError, load_models, load_server_config
from clarity_chat.replay import model_for_call
from clarity_chat.session import Session
from tests.fakes import FakeBackend

ONE, TWO, THREE = b"GGUF made-up one", b"GGUF made-up two", b"GGUF made-up 3rd"  # one size
FOUR = b"GGUF made-up 4th"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def kept_name(data: bytes) -> str:
    """Where a kept convert-route file of tiny's goes: its sha256's first 12 characters
    before the extension."""
    return f"models/tiny/tiny-bf16.{sha(data)[:12]}.gguf"


def convert(
    root: Path, monkeypatch, data: bytes, name: str = "tiny", versions: bool = True
) -> dict:
    """`clarity fetch` of `name`, on the convert route, with every command stubbed: the
    converter writes `data`, and its versions file unless `versions` is False."""
    server = load_server_config(root)
    snapshot = root / "snapshot"
    snapshot.mkdir(exist_ok=True)
    monkeypatch.setattr(models, "git_state", lambda path: {"commit": server.llama_cpp_commit})
    monkeypatch.setattr(models, "_download", lambda repo, revision, patterns, skip=None: snapshot)
    monkeypatch.setattr(models, "_make_converter_environment", lambda *args: "2" * 64)

    def converter(command, log, env=None):
        out = Path(command[command.index("--outfile") + 1])
        out.write_bytes(data)
        if versions:
            found = {"python": "3.13", "packages": {"torch": "0", "transformers": "0"}}
            (out.parent / "converter-versions.json").write_text(json.dumps(found), "utf-8")
        return 0

    monkeypatch.setattr(models, "_logged", converter)
    (root / "models" / name / "converter-versions.json").unlink(missing_ok=True)
    return models.fetch(root, load_models(root)[name], server)


def local_entry(root: Path, name: str = "tiny") -> dict:
    return json.loads((root / LOCAL_LOCK).read_text("utf-8"))["models"][name]


def edit_local(root: Path, change, name: str = "tiny") -> None:
    """Change local/models.lock's entry for `name` in place, as a hand edit would."""
    path = root / LOCAL_LOCK
    lock = json.loads(path.read_text("utf-8"))
    change(lock["models"][name])
    path.write_text(json.dumps(lock, indent=2), "utf-8")


def gguf_files(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "models" / "tiny").glob("*.gguf"))


def misfiled(root: Path) -> list[str]:
    """tiny's GGUFs that local/models.lock doesn't name, as the current file or an earlier
    one, and the files it names that don't hold the bytes it says."""
    entry = local_entry(root)
    records = [entry["gguf"], *(record["gguf"] for record in entry.get("earlier", []))]
    wrong = [
        r["path"]
        for r in records
        if (root / r["path"]).is_file() and sha((root / r["path"]).read_bytes()) != r["sha256"]
    ]
    named = {r["path"] for r in records}
    files = sorted((root / "models" / "tiny").glob("*.gguf"))
    return wrong + [p.name for p in files if p.relative_to(root).as_posix() not in named]


def moved_to(root: Path, name: str) -> str:
    """tiny's current GGUF moved to `name` in its folder, and its record with it, as when a
    later release names its output otherwise. Returns its new path."""
    current = root / "models" / "tiny" / "tiny-bf16.gguf"
    current.rename(current.with_name(name))  # a rename keeps its time
    path = f"models/tiny/{name}"
    edit_local(root, lambda entry: entry["gguf"].update(path=path))
    return path


# --- the fetch keeps a chat model's earlier file ---------------------------------------------


def test_a_conversion_with_new_bytes_keeps_the_earlier_file_and_names_it(root, monkeypatch, capsys):
    first = convert(root, monkeypatch, ONE)
    capsys.readouterr()
    second = convert(root, monkeypatch, TWO)
    kept = root / kept_name(ONE)
    assert kept.is_file()
    assert kept.read_bytes() == ONE
    assert (root / "models/tiny/tiny-bf16.gguf").read_bytes() == TWO
    assert second["gguf"]["sha256"] == sha(TWO)
    assert local_entry(root).get("earlier") == [
        {
            "gguf": {**first["gguf"], "path": kept_name(ONE)},
            "llama_cpp": first["llama_cpp"],
            "converter": first["converter"],
        }
    ]
    assert kept.stat().st_mtime_ns == first["gguf"]["mtime_ns"]  # the rename keeps its time
    assert (
        f"Kept the earlier tiny as {kept_name(ONE)} (0.0 GB). Delete it when you no longer "
        "need to replay its calls."
    ) in capsys.readouterr().out


def test_a_conversion_to_the_same_bytes_keeps_nothing(root, monkeypatch, capsys):
    convert(root, monkeypatch, ONE)
    capsys.readouterr()
    convert(root, monkeypatch, ONE)
    assert "tiny converted to the same file as before." in capsys.readouterr().out
    assert gguf_files(root) == ["tiny-bf16.gguf"]
    assert "earlier" not in local_entry(root)


def test_two_moves_keep_two_earlier_files(root, monkeypatch):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    convert(root, monkeypatch, THREE)
    earlier = local_entry(root).get("earlier", [])
    assert [e["gguf"]["sha256"] for e in earlier] == [sha(ONE), sha(TWO)]
    assert [e["gguf"]["path"] for e in earlier] == [kept_name(ONE), kept_name(TWO)]
    assert (root / kept_name(ONE)).read_bytes() == ONE
    assert (root / kept_name(TWO)).read_bytes() == TWO
    assert len(gguf_files(root)) == 3


def test_a_touched_file_is_kept_with_the_time_it_has(root, monkeypatch):
    """Same bytes, a new time: it matches by hash, and its record takes the file's time, so a
    start's check doesn't hash the whole file again."""
    convert(root, monkeypatch, ONE)
    current = root / "models/tiny/tiny-bf16.gguf"
    stat = current.stat()
    os.utime(current, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    convert(root, monkeypatch, TWO)
    (record,) = local_entry(root)["earlier"]
    assert record["gguf"]["mtime_ns"] == (root / kept_name(ONE)).stat().st_mtime_ns


def test_the_search_model_s_file_is_replaced_and_not_kept(root, monkeypatch, capsys):
    from clarity_chat import models

    monkeypatch.setattr(models, "SEARCH_MODEL", "tiny")
    convert(root, monkeypatch, ONE)
    capsys.readouterr()
    convert(root, monkeypatch, TWO)
    assert gguf_files(root) == ["tiny-bf16.gguf"]
    assert "earlier" not in local_entry(root)
    assert (
        "tiny, the search model, was converted again. Its earlier file isn't kept: no call "
        "replays on it."
    ) in capsys.readouterr().out


def test_an_earlier_file_unlike_its_record_isn_t_kept(root, monkeypatch, capsys):
    """Bytes of the same size with a new time: hashed, unlike the record, so not kept."""
    convert(root, monkeypatch, ONE)
    current = root / "models/tiny/tiny-bf16.gguf"
    current.write_bytes(THREE)
    capsys.readouterr()
    convert(root, monkeypatch, TWO)
    assert gguf_files(root) == ["tiny-bf16.gguf"]
    assert "earlier" not in local_entry(root)
    assert (
        "models/tiny/tiny-bf16.gguf differs from its record in local/models.lock, so it isn't kept."
    ) in capsys.readouterr().out


def test_a_record_whose_sha256_has_a_line_break_isn_t_kept(root, monkeypatch, capsys):
    """The file is as recorded, by size and time, but its record's sha256 isn't 64 hex
    digits alone, so the record can't name a kept file."""
    convert(root, monkeypatch, ONE)
    edit_local(root, lambda entry: entry["gguf"].update(sha256=sha(ONE) + "\n"))
    capsys.readouterr()
    convert(root, monkeypatch, TWO)
    assert gguf_files(root) == ["tiny-bf16.gguf"]
    assert "earlier" not in local_entry(root)
    assert (
        "models/tiny/tiny-bf16.gguf differs from its record in local/models.lock, so it isn't kept."
    ) in capsys.readouterr().out


def test_a_deleted_gguf_has_nothing_to_keep(root, monkeypatch):
    convert(root, monkeypatch, ONE)
    (root / "models/tiny/tiny-bf16.gguf").unlink()
    convert(root, monkeypatch, TWO)
    assert gguf_files(root) == ["tiny-bf16.gguf"]
    assert "earlier" not in local_entry(root)


def test_a_fetch_with_the_same_bytes_keeps_the_earlier_list(root, monkeypatch):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    convert(root, monkeypatch, TWO)
    assert [e["gguf"]["sha256"] for e in local_entry(root).get("earlier", [])] == [sha(ONE)]


GGUF_ROUTE = """\
[ready]
route = "gguf"
repo = "test/ready-gguf"
revision = "{revision}"
file = "ready.gguf"
sha256 = "{sha256}"
tokenizer_repo = "test/ready"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
"""


def fetch_ready(root: Path, monkeypatch, data: bytes, revision: str) -> dict:
    """fetch_gguf on `ready` at `revision`, from a made-up Hugging Face cache that keeps
    each revision's file at its own path."""
    toml = GGUF_ROUTE.format(revision=revision, sha256=sha(data))
    (root / "models.toml").write_text(toml, "utf-8")
    cache = root / "hf-cache"

    def download_file(repo, rev, filename):
        path = cache / "snapshots" / rev / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    tokenizer = cache / "tokenizer"
    tokenizer.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(models, "_download_file", download_file)
    monkeypatch.setattr(models, "_download", lambda repo, rev, patterns, skip=None: tokenizer)
    return models.fetch_gguf(root, load_models(root)["ready"])


def test_a_ready_made_gguf_s_earlier_record_keeps_its_own_path(root, monkeypatch, capsys):
    first = fetch_ready(root, monkeypatch, ONE, "a" * 40)
    fetch_ready(root, monkeypatch, TWO, "b" * 40)
    old = root / "hf-cache" / "snapshots" / ("a" * 40) / "ready.gguf"
    assert old.read_bytes() == ONE
    assert local_entry(root, "ready").get("earlier") == [{"gguf": first["gguf"]}]
    assert f"Kept the earlier ready as {first['gguf']['path']} (0.0 GB)." in (
        capsys.readouterr().out
    )


def test_the_kept_line_gives_the_earlier_file_s_size(root, monkeypatch, capsys):
    """A 1.5 GB earlier file (sparse: its size, not its blocks), not the new file's size."""
    convert(root, monkeypatch, ONE)
    current = root / "models/tiny/tiny-bf16.gguf"
    with current.open("r+b") as f:
        f.truncate(1_500_000_000)
    stat = current.stat()
    edit_local(root, lambda e: e["gguf"].update(size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    capsys.readouterr()
    convert(root, monkeypatch, TWO)
    assert f"Kept the earlier tiny as {kept_name(ONE)} (1.5 GB)." in capsys.readouterr().out


@pytest.mark.parametrize("fails", ["replace", "lock"], ids=["new file", "lock write"])
@pytest.mark.parametrize("kept", [ONE, TWO], ids=["current file", "earlier file"])
def test_a_conversion_that_fails_after_the_rename_still_lists_the_moved_file(
    root, monkeypatch, kept, fails
):
    """The disk fills as the new file takes the old one's place, or as local/models.lock is
    written after the rename. The file that moved aside, the current one or an earlier one
    listed where the new one goes, is listed at its new name already, so its calls still
    replay."""
    convert(root, monkeypatch, ONE)
    if kept == TWO:
        listed_where_the_new_one_goes(root)
    replace, write = os.replace, models.write_lock_entry
    renamed = []

    def full(src, dst):
        if fails == "replace" and str(src).endswith(".partial"):
            raise OSError(28, "No space left on device (made up)")
        replace(src, dst)
        if str(src).endswith(".gguf"):
            renamed.append(dst)

    def full_lock(*args):
        if fails == "lock" and renamed:
            raise OSError(28, "No space left on device (made up)")
        write(*args)

    monkeypatch.setattr(models.os, "replace", full)
    monkeypatch.setattr(models, "write_lock_entry", full_lock)
    with pytest.raises(OSError):
        convert(root, monkeypatch, THREE)
    assert (root / kept_name(kept)).read_bytes() == kept
    assert kept_name(kept) in [e["gguf"]["path"] for e in local_entry(root).get("earlier", [])]


def test_a_conversion_that_fails_before_its_file_is_ready_leaves_the_earlier_one(root, monkeypatch):
    """The converter wrote no versions file: nothing is renamed or recorded."""
    convert(root, monkeypatch, ONE)
    with pytest.raises((ConfigError, OSError)):
        convert(root, monkeypatch, TWO, versions=False)
    assert (root / "models/tiny/tiny-bf16.gguf").read_bytes() == ONE
    assert gguf_files(root) == ["tiny-bf16.gguf"]


def listed_where_the_new_one_goes(root: Path, listed: bytes = TWO) -> dict:
    """tiny's current file (ONE) moved to tiny-q8_0.gguf, as after a release that named its
    output otherwise, and TWO at the path the next conversion takes, listed there as an
    earlier file with `listed`'s sha256: for other bytes, at another time too, so a start's
    check hashes it. Returns the record."""
    moved_to(root, "tiny-q8_0.gguf")
    there = root / "models/tiny/tiny-bf16.gguf"
    there.write_bytes(TWO)
    stat = there.stat()
    record = {
        "gguf": {
            "path": "models/tiny/tiny-bf16.gguf",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns + (0 if listed == TWO else 1),
            "sha256": sha(listed),
        }
    }
    edit_local(root, lambda entry: entry.update(earlier=[record]))
    return record


def test_a_kept_file_where_the_new_one_goes_is_moved_aside(root, monkeypatch):
    """An earlier file listed at the path the new file takes: it moves aside as the current
    file would, and its record with it."""
    convert(root, monkeypatch, ONE)
    listed_where_the_new_one_goes(root)
    convert(root, monkeypatch, THREE)
    assert misfiled(root) == []
    assert (root / kept_name(TWO)).read_bytes() == TWO
    assert (root / "models/tiny/tiny-bf16.gguf").read_bytes() == THREE


def test_a_record_where_the_new_one_goes_that_the_file_doesn_t_match_stays_put(root, monkeypatch):
    """The file there holds other bytes than the earlier record there says: it isn't that
    file, so it doesn't move aside, and the record stays listed where it is."""
    convert(root, monkeypatch, ONE)
    record = listed_where_the_new_one_goes(root, listed=FOUR)
    convert(root, monkeypatch, THREE)
    assert gguf_files(root) == ["tiny-bf16.gguf", "tiny-q8_0.gguf"]
    assert record in local_entry(root)["earlier"]


@pytest.mark.parametrize("kept", [ONE, TWO], ids=["current file", "earlier file"])
def test_a_rename_that_fails_leaves_the_file_listed_where_it_is(root, monkeypatch, kept):
    """The file that moves aside, the current one or an earlier one listed where the new one
    goes, can't be renamed (another program holds it). The fetch stops with the file still
    listed at its path, so the next one moves it aside instead of writing over it."""
    convert(root, monkeypatch, ONE)
    if kept == TWO:
        listed_where_the_new_one_goes(root)
    replace = os.replace
    failed = []

    def held(src, dst):
        if str(src).endswith(".gguf") and not failed:
            failed.append(src)
            raise PermissionError(1, "Operation not permitted (made up)")
        replace(src, dst)

    monkeypatch.setattr(models.os, "replace", held)
    with pytest.raises(PermissionError):
        convert(root, monkeypatch, THREE)
    assert misfiled(root) == []
    convert(root, monkeypatch, THREE)
    listed = [e["gguf"]["path"] for e in local_entry(root)["earlier"]]
    assert [p for p in listed if (root / p).is_file() and (root / p).read_bytes() == kept]


def test_a_kept_copy_with_the_same_bytes_at_another_path_stays_listed(root, monkeypatch):
    """ONE, TWO, then ONE again, from a file named otherwise: ONE's first copy stays
    listed beside its second."""
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    convert(root, monkeypatch, ONE)
    path = moved_to(root, "tiny-q8_0.gguf")
    convert(root, monkeypatch, THREE)
    assert misfiled(root) == []
    paths = [e["gguf"]["path"] for e in local_entry(root)["earlier"]]
    assert sorted(paths) == sorted([kept_name(ONE), kept_name(TWO), path])


def test_a_kept_file_moved_to_where_it_was_kept_before_is_listed_once(root, monkeypatch):
    """ONE, TWO, ONE, TWO: ONE moves aside to the name its first copy was kept at, and that
    copy's record goes."""
    for data in (ONE, TWO, ONE, TWO):
        convert(root, monkeypatch, data)
    paths = [e["gguf"]["path"] for e in local_entry(root)["earlier"]]
    assert sorted(paths) == sorted([kept_name(ONE), kept_name(TWO)])
    assert misfiled(root) == []


def test_a_ready_made_gguf_kept_again_at_its_own_path_is_listed_once(root, monkeypatch):
    """Revisions a, b, a, b: the file at a's path is kept twice, and listed once."""
    first = fetch_ready(root, monkeypatch, ONE, "a" * 40)
    second = fetch_ready(root, monkeypatch, TWO, "b" * 40)
    fetch_ready(root, monkeypatch, ONE, "a" * 40)
    fetch_ready(root, monkeypatch, TWO, "b" * 40)
    paths = [e["gguf"]["path"] for e in local_entry(root, "ready")["earlier"]]
    assert sorted(paths) == sorted([first["gguf"]["path"], second["gguf"]["path"]])


def test_replay_takes_the_kept_copy_still_there_when_one_has_gone(root, monkeypatch):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    gone = {**local_entry(root)["earlier"][0]["gguf"], "path": "models/tiny/gone.gguf"}
    edit_local(root, lambda entry: entry["earlier"].insert(0, {"gguf": gone}))
    _, gguf, left = models.on_earlier_file(root, local_entry(root), sha(ONE))
    assert gguf is not None and gguf["path"] == kept_name(ONE)
    assert left is None  # a copy was used, so replay has nothing to explain


def test_a_replay_s_check_racing_a_fetch_keeps_the_fetch_s_record(root, monkeypatch):
    """A replay's check hashes a kept file whose time changed, and a fetch records a new
    file meanwhile. The kept file still serves the replay; its new time isn't recorded over
    the fetch's entry."""
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    os.utime(root / kept_name(ONE), ns=(1, 1))  # the check hashes it, and would record it
    fetched = fetch_while_hashing(root, monkeypatch)
    _, gguf, left = models.on_earlier_file(root, local_entry(root), sha(ONE))
    assert (gguf and gguf["path"], left) == (kept_name(ONE), None)
    assert local_entry(root) == fetched[0]


# --- the lock ---------------------------------------------------------------------------------


def test_read_lock_and_a_start_s_check_still_read_an_entry_with_earlier(root, monkeypatch):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    model = load_models(root)["tiny"]
    assert len(lock_entry(root, model).get("earlier", [])) == 1
    assert read_lock(root)["models"]["tiny"]["gguf"]["sha256"] == sha(TWO)


@pytest.mark.parametrize(
    "broken",
    [
        {},
        "models/tiny/x.gguf",
        [1],
        [{}],
        [{"gguf": {"path": 1, "size": 1, "mtime_ns": 1, "sha256": "0" * 64}}],
        [{"gguf": {"path": "x.gguf", "size": "1", "mtime_ns": 1, "sha256": "0" * 64}}],
        [{"gguf": {"path": "x.gguf", "size": 1, "mtime_ns": 1, "sha256": "../../x"}}],
        [{"gguf": {"path": "x.gguf", "size": 1, "mtime_ns": 1, "sha256": "0" * 64 + "\n"}}],
        [{"gguf": {"path": "x.gguf", "size": 1, "mtime_ns": "1", "sha256": "0" * 64}}],
        [
            {
                "gguf": {"path": "x.gguf", "size": 1, "mtime_ns": 1, "sha256": "0" * 64},
                "llama_cpp": "made up",
            }
        ],
        [
            {
                "gguf": {"path": "x.gguf", "size": 1, "mtime_ns": 1, "sha256": "0" * 64},
                "converter": ["made up"],
            }
        ],
    ],
    ids=[
        "table",
        "text",
        "number",
        "no-gguf",
        "path",
        "size",
        "sha256",
        "sha256-line-break",
        "mtime_ns",
        "llama_cpp",
        "converter",
    ],  # fmt: skip
)
def test_a_hand_broken_earlier_is_refused_by_name(root, monkeypatch, broken):
    convert(root, monkeypatch, ONE)
    edit_local(root, lambda entry: entry.update(earlier=broken))
    with pytest.raises(ConfigError) as refused:
        lock_entry(root, load_models(root)["tiny"])
    assert str(refused.value) == BROKEN


BROKEN = (
    "local/models.lock's entry for 'tiny' has a broken earlier list. Fix the list, or remove "
    "its earlier key: calls made on the files it lists then replay on the current file."
)


def test_a_fetch_refuses_a_broken_earlier_list_before_it_downloads(root, monkeypatch):
    """A fetch would write the entry again without the list, and the kept files it names
    would be listed nowhere."""
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    edit_local(root, lambda entry: entry["earlier"].append(1))
    before = (root / LOCAL_LOCK).read_text("utf-8")
    with pytest.raises(ConfigError) as refused:
        convert(root, monkeypatch, THREE)
    assert str(refused.value) == BROKEN
    assert (root / LOCAL_LOCK).read_text("utf-8") == before
    assert (root / "models/tiny/tiny-bf16.gguf").read_bytes() == TWO


# --- clarity verify ---------------------------------------------------------------------------


def verify(root: Path, capsys) -> tuple[int, list[str]]:
    status = cli.main(["--root", str(root), "verify", "tiny"])
    return status, capsys.readouterr().out.splitlines()


def test_verify_hashes_each_earlier_file_on_disk(root, monkeypatch, capsys):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    convert(root, monkeypatch, THREE)
    assert (root / kept_name(TWO)).is_file()
    (root / kept_name(TWO)).unlink()  # one deleted: nothing to hash, no line
    capsys.readouterr()
    status, lines = verify(root, capsys)
    assert status == 0
    assert lines[1:] == [
        f"ok    tiny: earlier file {Path(kept_name(ONE)).name} matches its sha256."
    ]


def test_verify_fails_an_earlier_file_whose_bytes_changed(root, monkeypatch, capsys):
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    (root / kept_name(ONE)).write_bytes(THREE)
    capsys.readouterr()
    status, lines = verify(root, capsys)
    assert status == 1
    assert lines[1:] == [
        f"FAIL  tiny: earlier file {Path(kept_name(ONE)).name} sha256 {sha(THREE)} != "
        f"local/models.lock {sha(ONE)}"
    ]


def fetch_while_hashing(root: Path, monkeypatch) -> list[dict]:
    """sha256_file hashes, then once stands in for a fetch of tiny that ends meanwhile: a new
    current file, recorded. The list gets the entry the fetch recorded."""
    hashed = models.sha256_file
    fetched: list[dict] = []

    def hash_then_fetch(source):
        digest = hashed(source)
        if not fetched:
            entry = local_entry(root)
            fetched.append({**entry, "gguf": {**entry["gguf"], "sha256": sha(FOUR)}})
            models.write_lock_entry(root, "tiny", fetched[0])
        return digest

    monkeypatch.setattr(models, "sha256_file", hash_then_fetch)
    return fetched


def test_verify_of_an_earlier_file_racing_a_fetch_keeps_the_fetch_s_record(root, monkeypatch):
    """verify hashes an earlier file whose time changed, and a fetch records a new file
    meanwhile. verify mustn't write back the entry it read before: the fetch's record would
    be lost. It records nothing and says why."""
    convert(root, monkeypatch, ONE)
    convert(root, monkeypatch, TWO)
    os.utime(root / kept_name(ONE), ns=(1, 1))  # verify would record its new time
    fetched = fetch_while_hashing(root, monkeypatch)
    lines = models.verify_earlier(root, "tiny")
    assert local_entry(root) == fetched[0]
    assert lines == [
        (True, f"tiny: earlier file {Path(kept_name(ONE)).name} matches its sha256."),
        (
            False,
            "tiny: its entry in local/models.lock changed while its earlier files were "
            "hashed, so nothing was recorded. Run verify again.",
        ),
    ]


# --- clarity replay ---------------------------------------------------------------------------


def test_a_call_s_file_found_in_an_earlier_record_picks_that_entry():
    pins = {"route": "convert", "repo": "test/tiny", "revision": "0" * 40}
    call = {"name": "tiny", **pins, "gguf_sha256": sha(ONE)}
    kept = {"path": kept_name(ONE), "size": len(ONE), "mtime_ns": 1, "sha256": sha(ONE)}
    moved = {**pins, "gguf": {"sha256": sha(TWO)}, "earlier": [{"gguf": kept}]}
    plain = {**pins, "gguf": {"sha256": sha(THREE)}}
    assert model_for_call(call, "llama.cpp", {"tiny": plain, "zed": moved}) == "zed"
    current = {**pins, "gguf": {"sha256": sha(ONE)}}  # a current file beats an earlier one
    assert model_for_call(call, "llama.cpp", {"aaa": moved, "zed": current}) == "zed"


@pytest.fixture
def logged_on_one(root, monkeypatch, tiny_tokenizer):
    """tiny converted to ONE, a call logged on it, then converted again to TWO, which keeps
    ONE. Returns (root, log path, call ID)."""
    convert(root, monkeypatch, ONE)
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(
        root, backend=backend, logs_dir=root / "logs", tokenizer_loader=lambda r, v: tiny_tokenizer
    )
    conversation = session.new_conversation("text")
    call_id = session.say("Hi").record["call_id"]
    session.close()
    convert(root, monkeypatch, TWO)
    return root, conversation.log.path, call_id


def replay(monkeypatch, tokenizer, root, log, call_id, capsys):
    """`clarity replay LOG CALL_ID` on the fake backend: (exit status, output, the replay
    record, the file the last start loaded)."""
    backend = FakeBackend([" Hello!"], tokenizer=tokenizer)

    def session(root, logs_dir, on_server=None):
        return Session(
            root, backend=backend, logs_dir=logs_dir, tokenizer_loader=lambda r, v: tokenizer
        )

    monkeypatch.setattr(cli, "Session", session)
    status = cli.main(["--root", str(root), "replay", str(log), call_id])
    rows = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    record = [r for r in rows if r["type"] == "replay"][-1]
    started = [r for r in rows if r["type"] == "server_start"][-1]["argv"][1]
    return status, capsys.readouterr(), record, Path(started)


def test_replay_runs_a_call_on_the_earlier_file_it_was_made_with(
    logged_on_one, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged_on_one
    status, out, record, started = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 0 and record["identical"]
    assert started == root / kept_name(ONE)
    assert record["earlier_gguf"] == {"path": kept_name(ONE), "sha256": sha(ONE)}
    assert "gguf_sha256" not in record["differences"]
    assert (
        f"Replayed on tiny's earlier file, {kept_name(ONE)}, the one this call was made with."
    ) in out.out


def test_replay_hashes_an_earlier_file_whose_time_changed_and_records_it(
    logged_on_one, monkeypatch, tiny_tokenizer, capsys
):
    root, log, call_id = logged_on_one
    kept = root / kept_name(ONE)
    assert kept.is_file()
    os.utime(kept, ns=(kept.stat().st_atime_ns, kept.stat().st_mtime_ns + 10**9))
    status, _, record, started = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert status == 0 and started == kept and "earlier_gguf" in record
    assert local_entry(root)["earlier"][0]["gguf"]["mtime_ns"] == kept.stat().st_mtime_ns


@pytest.mark.parametrize("change", ["deleted", "size", "bytes"])
def test_a_kept_file_gone_or_changed_replays_on_the_current_file(
    logged_on_one, monkeypatch, tiny_tokenizer, capsys, change
):
    root, log, call_id = logged_on_one
    kept = root / kept_name(ONE)
    assert kept.is_file()
    if change == "deleted":
        kept.unlink()
    elif change == "size":
        kept.write_bytes(ONE + b"!")
    else:  # the same size, a new time: hashed, and unlike the record
        kept.write_bytes(THREE)
    status, _, record, started = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert started == root / "models/tiny/tiny-bf16.gguf"
    assert "earlier_gguf" not in record
    assert record["differences"]["gguf_sha256"] == [
        {"path": "(value)", "logged": sha(ONE), "now": sha(TWO)}
    ]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("deleted", "is gone"),
        ("size", "has another size than its record in local/models.lock"),
        ("bytes", "doesn't match its sha256 in local/models.lock"),
        ("home", "is in a home folder this computer doesn't have"),
    ],
)
def test_replay_says_why_it_left_a_kept_file(
    logged_on_one, monkeypatch, tiny_tokenizer, capsys, change, why
):
    """The difference list shows the call ran on another file; this line says why the kept
    one wasn't used."""
    root, log, call_id = logged_on_one
    kept = root / kept_name(ONE)
    path = kept_name(ONE)
    if change == "deleted":
        kept.unlink()
    elif change == "size":
        kept.write_bytes(ONE + b"!")
    elif change == "bytes":  # the same size, a new time: hashed, and unlike the record
        kept.write_bytes(THREE)
    else:
        path = "~made-up-nobody/tiny.gguf"
        edit_local(root, lambda entry: entry["earlier"][0]["gguf"].update(path=path))
    _, out, _, _ = replay(monkeypatch, tiny_tokenizer, root, log, call_id, capsys)
    assert (
        f"Replayed on tiny's current file: the earlier file this call was made with, {path}, {why}."
    ) in out.out.splitlines()


def test_replay_inside_a_chat_runs_on_the_chat_s_file(logged_on_one, tiny_tokenizer):
    root, log, call_id = logged_on_one
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    session.resume(log)
    record = session.replay(log, call_id)
    assert backend.record is not None
    assert backend.record["argv"][1] == str(root / "models/tiny/tiny-bf16.gguf")
    assert "earlier_gguf" not in record and "gguf_sha256" in record["differences"]
