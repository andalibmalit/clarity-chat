"""The demo video's recorder (scripts/demo_record.py), its parts that run without Chrome: its
folders, the chapters it refuses, its step refusals, the demo root and the output token IDs it
compares. The page itself is driven by the recorder's own dry pass (`demo_record.py dry CHAPTER`),
run by hand with Chrome."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))  # it imports qa_browser, beside it
spec = importlib.util.spec_from_file_location("demo_record", REPO / "scripts" / "demo_record.py")
assert spec and spec.loader
demo = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = demo  # as a script it is __main__; its dataclass looks itself up
spec.loader.exec_module(demo)

FIX = "made up for these tests"


def opened(path: Path):
    """The run's folder as record() holds it: opened once, a Folder."""
    return demo.qa.qa_session().Folder.open(path)


def test_a_missing_folder_is_made_for_its_owner_alone(tmp_path):
    demo.own_folder(tmp_path / "demo")
    assert (tmp_path / "demo").stat().st_mode & 0o777 == 0o700
    demo.own_folder(tmp_path / "demo")  # and taken as it is the next time


@pytest.mark.skipif(sys.platform == "win32", reason="the recorder runs on macOS")
def test_a_link_or_a_folder_others_can_read_is_refused(tmp_path):
    (tmp_path / "open").mkdir(mode=0o755)
    os.chmod(tmp_path / "open", 0o755)
    with pytest.raises(demo.qa.Refused, match="only you can read"):
        demo.own_folder(tmp_path / "open")
    (tmp_path / "real").mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(tmp_path / "real")
    with pytest.raises(demo.qa.Refused, match="not a link"):
        demo.own_folder(tmp_path / "link")


BUILD = "tools/demo-video/build.py"
BUILT = {BUILD: hashlib.sha256((REPO / BUILD).read_bytes()).hexdigest()}  # as build.py records


def shots(
    pending=None, steps=("click #send",), inputs: dict | None = BUILT, setup: tuple = ()
) -> str:
    chapter = {
        "name": "quick-start",
        "profiles": ["gemma-4-e4b"],
        "shots": [
            {"name": "install", "steps": [], "cuts": {}, "card": "Install"},
            {"name": "first-reply", "steps": list(steps), "cuts": {}},
        ],
        **({"setup": list(setup)} if setup else {}),
    }
    record = {} if inputs is None else {"inputs": inputs}
    return json.dumps({"chapters": [chapter], "pending": pending or {}, **record})


def test_a_chapter_is_refused_while_a_docs_row_waits_or_a_shot_has_no_steps():
    assert demo.chapter("quick-start", shots())["name"] == "quick-start"
    with pytest.raises(demo.qa.Refused, match="wait for their shot: guides.md#labels"):
        demo.chapter("quick-start", shots(pending={"guides.md#labels": "v0.4.9"}))
    with pytest.raises(demo.qa.Refused, match="no steps yet: first-reply"):
        demo.chapter("quick-start", shots(steps=()))
    with pytest.raises(demo.qa.Refused, match="no chapter 'settings'"):
        demo.chapter("settings", shots())


def test_steps_parse_in_the_qa_grammar_and_copy_download_and_key_fields_are_refused():
    """Each keeps its number in the shot list, which a cut or a cue names, so a comment
    shifts no number."""
    shot = {"name": "s", "steps": ["# a comment", "click #send", "fill #message :: Hi"]}
    assert demo.steps(shot) == [(1, "click", "#send"), (2, "fill", "#message :: Hi")]
    for line in (
        'click .tb [data-action="copy"]',
        "click text=Download",
        "fill #endpoint :: http://example.org",
        "fill input[type=password] :: hunter2",
        "click #api-key",
    ):
        with pytest.raises(demo.qa.Refused, match="never"):
            demo.steps({"name": "s", "steps": [line]})
    assert demo.steps({"name": "s", "steps": ["click text=The keyboard"]})  # not a key field
    with pytest.raises(demo.qa.Refused, match="unknown step 'scroll'"):
        demo.steps({"name": "s", "steps": ["scroll down"]})


def call(time: str, ids: list[int]) -> str:
    return json.dumps({"type": "call", "time": time, "output_ids": ids})


def test_output_ids_are_each_calls_in_the_order_the_calls_ended(tmp_path):
    (tmp_path / "logs" / "exports").mkdir(parents=True)
    (tmp_path / "logs" / "a.jsonl").write_text(
        "\n".join([call("2026-11-29T10:00:03Z", [3]), json.dumps({"type": "turn"})]) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "logs" / "b.jsonl").write_text(
        call("2026-11-29T10:00:01Z", [1, 2]) + '\n{"type": "ca', encoding="utf-8"
    )  # its last line still being written
    (tmp_path / "logs" / "exports" / "a.jsonl").write_text(call("0", [9]), encoding="utf-8")
    assert demo.output_ids(tmp_path) == [[1, 2], [3]]


def test_a_take_stops_on_the_first_call_whose_output_differs_from_the_dry_pass():
    dry = [[1, 2], [3]]
    demo.compare([[1, 2]], dry)  # a call still to come
    with pytest.raises(demo.Stop, match="call 2's output token IDs differ"):
        demo.compare([[1, 2], [4]], dry)
    with pytest.raises(demo.Stop, match="call 3's"):
        demo.compare([[1, 2], [3], [5]], dry)
    with pytest.raises(demo.Stop, match="the take made 1 calls and the dry pass 2"):
        demo.compare([[1, 2]], dry, done=True)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A stand-in checkout: the real config files, two profiles, and the demo's three
    models with tiny weights, one in a cache outside the checkout as Gemma's is."""
    fake = tmp_path / "repo"
    (fake / "profiles").mkdir(parents=True)
    for name in ("defaults.toml", "server.toml", "models.toml", "shortlist.toml"):
        shutil.copy(REPO / name, fake / name)
    for name in ("gemma-4-e4b", "smol-chat"):
        shutil.copy(REPO / "profiles" / f"{name}.toml", fake / "profiles" / f"{name}.toml")
    models = {}
    for name in demo.MODELS:
        cached = name.startswith("gemma")
        weights = (tmp_path / "cache" if cached else fake / "models" / name) / f"{name}.gguf"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(f"GGUF {name}, {FIX}".encode())
        os.utime(weights, ns=(1_000_000_100, 1_000_000_100))
        gguf = {
            "path": str(weights) if cached else f"models/{name}/{name}.gguf",
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "mtime_ns": 1_000_000_100,
        }
        models[name] = {"name": name, "gguf": gguf}
    (fake / "models.lock").write_text(json.dumps({"models": models}), encoding="utf-8")
    (tmp_path / "own").mkdir()  # the demo's own files, as tools/demo-video/root is
    return fake


def refusal(chap, repo: Path, base: Path, own: Path) -> str | None:
    """prepare()'s refusal, with the test's folder as TMP; None when it builds the root."""
    try:
        demo.prepare(chap, repo, base, own)
    except (demo.qa.Refused, demo.qa.qa_session().Refused) as e:
        return str(e).replace(str(base.parent), "TMP")
    return None


def test_the_demo_root_is_rebuilt_with_its_own_weights_profiles_and_no_old_logs(tmp_path, checkout):
    base, own = tmp_path / "demo", tmp_path / "own"
    (base / "root" / "logs").mkdir(parents=True)
    (base / "root" / "logs" / "old.jsonl").write_text(call("0", [1]), encoding="utf-8")
    (own / "profiles").mkdir()
    (own / "profiles" / "brief-limit.toml").write_text(f"# {FIX}\n", encoding="utf-8")
    chap = {"profiles": ["gemma-4-e4b", "brief-limit"]}
    demo.prepare(chap, checkout, base, own)
    root = base / "root"
    assert not (root / "logs").exists()
    lock = json.loads((root / "models.lock").read_text(encoding="utf-8"))
    for name in demo.MODELS:
        gguf = lock["models"][name]["gguf"]
        assert gguf["path"] == f"models/{name}/{name}.gguf"
        weights = root / gguf["path"]
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == gguf["sha256"]
        assert weights.stat().st_mtime_ns == 1_000_000_100
    assert sorted(p.name for p in (root / "profiles").iterdir()) == [
        "brief-limit.toml",
        "gemma-4-e4b.toml",
    ]
    assert (root / "profiles" / "brief-limit.toml").read_text(encoding="utf-8") == f"# {FIX}\n"
    assert '[gemma-4-e4b]\nroute = "gguf"' in (root / "models.toml").read_text(encoding="utf-8")
    assert "vendor/llama.cpp" in (root / "server.toml").read_text(encoding="utf-8")


def test_the_root_s_lock_gives_each_copy_s_own_time_so_a_start_records_nothing(tmp_path, checkout):
    """models.lock records each file's time as its fetch left it, in whichever folder ran
    it, so this checkout's file can have another. A start that finds another time hashes
    the file and records the new one in the root's local/models.lock, which the page's
    steps refuse: so the root's lock gives the time its own copy has, on a first build
    and on a rebuild that keeps the copy."""
    from clarity_chat.models import recheck_weights

    lock = json.loads((checkout / "models.lock").read_text(encoding="utf-8"))
    for entry in lock["models"].values():
        weights = Path(entry["gguf"]["path"])
        size = (weights if weights.is_absolute() else checkout / weights).stat().st_size
        entry["gguf"] |= {"size": size, "mtime_ns": 2_000_000_000}  # another folder's fetch
    (checkout / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    base = tmp_path / "demo"
    base.mkdir()
    for _ in range(2):
        demo.prepare({"profiles": []}, checkout, base, tmp_path / "own")
        built = json.loads((base / "root" / "models.lock").read_text(encoding="utf-8"))
        for name in demo.MODELS:
            entry = built["models"][name]
            copy = (base / "root" / entry["gguf"]["path"]).stat()
            assert (entry["gguf"]["mtime_ns"], entry["gguf"]["size"]) == (
                copy.st_mtime_ns,
                copy.st_size,
            )
            assert recheck_weights(base / "root", entry, "Its")[1] is None
        assert not (base / "root" / "local" / "models.lock").exists()


def test_clarity_reads_the_profiles_of_a_root_the_recorder_built(tmp_path, checkout):
    """The root must hold every file Clarity needs to list its profiles, as the page does
    when it opens, so a file Clarity starts to need fails here before a take does."""
    from clarity_chat.models import list_profiles

    (tmp_path / "demo").mkdir()
    demo.prepare(
        {"profiles": ["gemma-4-e4b", "smol-chat"]}, checkout, tmp_path / "demo", tmp_path / "own"
    )
    rows = list_profiles(tmp_path / "demo" / "root")
    assert [(r["name"], r.get("error")) for r in rows] == [
        ("gemma-4-e4b", None),
        ("smol-chat", None),
    ]


def uploading(*names: str) -> dict:
    """A chapter whose one shot uploads these files."""
    steps = [f"upload #attach-file :: {name}" for name in names]
    return {"profiles": [], "shots": [{"name": "s", "steps": steps, "cuts": {}}]}


def test_the_documents_a_chapter_uploads_are_copied_into_the_root(tmp_path, checkout):
    """An upload takes only a file in the root. Only the files the chapter's steps name are
    read: a Finder .DS_Store or a draft beside them is neither read nor copied."""
    own = tmp_path / "own"
    (own / "documents").mkdir()
    for name in ("a.md", "b.md", "draft.md"):
        (own / "documents" / name).write_text(f"# {name}\n\n{FIX}\n", encoding="utf-8")
    (own / "documents" / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\xff\xfe")
    (tmp_path / "demo").mkdir()
    chap = uploading("documents/a.md", "documents/b.md")
    assert refusal(chap, checkout, tmp_path / "demo", own) is None
    copied = tmp_path / "demo" / "root" / "documents"
    assert {p.name: p.read_text(encoding="utf-8") for p in copied.glob("*")} == {
        "a.md": f"# a.md\n\n{FIX}\n",
        "b.md": f"# b.md\n\n{FIX}\n",
    }


@pytest.mark.parametrize(
    ("upload", "why"),
    [
        ("documents/missing.md", "documents/missing.md isn't in"),
        ("local/labels.toml", "uploads only documents/NAME"),
        ("documents/inner/a.md", "uploads only documents/NAME"),
        ("documents/.a.md", "uploads only documents/NAME"),
    ],
)
def test_an_upload_the_demo_s_documents_don_t_hold_is_refused(tmp_path, checkout, upload, why):
    own = tmp_path / "own"
    (own / "documents" / "inner").mkdir(parents=True)
    for name in ("a.md", ".a.md", "inner/a.md"):
        (own / "documents" / name).write_text(f"# {FIX}\n", encoding="utf-8")
    (tmp_path / "demo").mkdir()
    assert why in (refusal(uploading(upload), checkout, tmp_path / "demo", own) or "")


@pytest.mark.parametrize("planted", ["link", "folder link", "subfolder", "hard link"])
def test_a_demo_document_that_isnt_a_plain_file_of_its_folder_is_refused(
    tmp_path, checkout, planted
):
    """Copy files only, and none from outside the demo's own folder."""
    own, outside = tmp_path / "own", tmp_path / "outside"
    outside.mkdir()
    (outside / "private.md").write_text(f"# {FIX}\n", encoding="utf-8")
    docs = own / "documents"
    docs.mkdir()
    if planted == "link":
        (docs / "a.md").symlink_to(outside / "private.md")
    elif planted == "folder link":
        shutil.rmtree(docs)
        docs.symlink_to(outside)
        (outside / "a.md").write_text(f"# {FIX}\n", encoding="utf-8")
    elif planted == "subfolder":
        (docs / "a.md").mkdir()
    else:
        os.link(outside / "private.md", docs / "a.md")
    (tmp_path / "demo").mkdir()
    assert refusal(uploading("documents/a.md"), checkout, tmp_path / "demo", own) is not None
    assert not list((tmp_path / "demo" / "root").glob("documents/*"))


def test_the_demo_label_sets_are_copied_into_the_root(tmp_path, checkout):
    """Clarity reads label sets only from local/labels.toml, which ships with no checkout."""
    own = tmp_path / "own"
    (own / "local").mkdir()
    (own / "local" / "labels.toml").write_text(f'[made_up]\nfine = "{FIX}"\n', "utf-8")
    (tmp_path / "demo").mkdir()
    demo.prepare({"profiles": []}, checkout, tmp_path / "demo", own)
    copied = tmp_path / "demo" / "root" / "local" / "labels.toml"
    assert copied.is_file() and copied.read_text("utf-8") == f'[made_up]\nfine = "{FIX}"\n'


def test_the_label_sets_are_read_by_name_whatever_else_local_holds(tmp_path, checkout):
    """Only labels.toml is read: a folder or a file that isn't text beside it, such as
    Clarity's own local/profiles/ or a Finder .DS_Store, stops no chapter."""
    own = tmp_path / "own"
    (own / "local" / "profiles").mkdir(parents=True)
    (own / "local" / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\xff\xfe")
    (own / "local" / "labels.toml").write_text(f'[made_up]\nfine = "{FIX}"\n', "utf-8")
    (tmp_path / "demo").mkdir()
    assert refusal({"profiles": []}, checkout, tmp_path / "demo", own) is None
    assert [p.name for p in (tmp_path / "demo" / "root" / "local").iterdir()] == ["labels.toml"]


def test_a_demo_label_file_through_a_link_is_refused(tmp_path, checkout):
    own, outside = tmp_path / "own", tmp_path / "outside.toml"
    outside.write_text(f'[made_up]\nfine = "{FIX}"\n', "utf-8")
    (own / "local").mkdir()
    (own / "local" / "labels.toml").symlink_to(outside)
    (tmp_path / "demo").mkdir()
    with pytest.raises((demo.qa.Refused, demo.qa.qa_session().Refused)):
        demo.prepare({"profiles": []}, checkout, tmp_path / "demo", own)
    assert not (tmp_path / "demo" / "root" / "local" / "labels.toml").exists()


@pytest.mark.parametrize("planted", ["profile link", "folder link"])
def test_a_demo_profile_through_a_link_is_refused(tmp_path, checkout, planted):
    """A demo profile is copied as the documents are: never through a link, so a link
    left in the demo's folder can't put an outside file on the page as a profile."""
    own, outside = tmp_path / "own", tmp_path / "outside"
    outside.mkdir()
    (outside / "brief-limit.toml").write_text(f"# {FIX}\n", encoding="utf-8")
    if planted == "profile link":
        (own / "profiles").mkdir()
        (own / "profiles" / "brief-limit.toml").symlink_to(outside / "brief-limit.toml")
    else:
        (own / "profiles").symlink_to(outside)
    (tmp_path / "demo").mkdir()
    with pytest.raises((demo.qa.Refused, demo.qa.qa_session().Refused)):
        demo.prepare({"profiles": ["brief-limit"]}, checkout, tmp_path / "demo", own)
    assert not (tmp_path / "demo" / "root" / "profiles" / "brief-limit.toml").exists()


def test_weights_that_dont_match_the_lock_are_refused(tmp_path, checkout):
    (checkout / "models" / "bge-m3" / "bge-m3.gguf").write_bytes(b"changed")
    (tmp_path / "demo").mkdir()
    with pytest.raises(demo.qa.Refused, match="bge-m3's weights don't match models.lock"):
        demo.prepare({"profiles": []}, checkout, tmp_path / "demo", tmp_path / "own")


def test_a_chapter_name_that_could_leave_the_demo_folder_is_refused():
    """The name names DRY/NAME and TAKES/NAME, and an agent in its sandbox can write shots.json."""
    planted = shots().replace('"quick-start"', '"../../elsewhere"')
    with pytest.raises(demo.qa.Refused, match="isn't a chapter name"):
        demo.chapter("../../elsewhere", planted)


def test_a_lock_path_under_the_home_folder_is_read_as_clarity_reads_it(
    tmp_path, checkout, monkeypatch
):
    """models.lock writes a cached GGUF as `~/...`, so the copy must expand it."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    lock = json.loads((checkout / "models.lock").read_text(encoding="utf-8"))
    gguf = lock["models"]["gemma-4-e4b"]["gguf"]
    cached = home / ".cache" / "gemma-4-e4b.gguf"
    cached.parent.mkdir(parents=True)
    shutil.move(gguf["path"], cached)
    gguf["path"] = "~/.cache/gemma-4-e4b.gguf"
    (checkout / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    (tmp_path / "demo").mkdir()
    try:
        demo.prepare({"profiles": []}, checkout, tmp_path / "demo", tmp_path / "own")
    except FileNotFoundError as e:
        pytest.fail(f"the lock's ~/ path wasn't expanded: {e.filename}")
    copied = tmp_path / "demo" / "root" / "models" / "gemma-4-e4b" / "gemma-4-e4b.gguf"
    assert copied.read_bytes() == cached.read_bytes()


def test_the_recorder_loads_the_guard_as_a_module_of_its_own(monkeypatch):
    """guard.py's Denied is a dataclass, which needs its module in sys.modules. The guard's
    own tests register it there, so it's taken out for this one."""
    monkeypatch.delitem(sys.modules, "demo_guard", raising=False)
    try:
        checks = demo.guard()
    except AttributeError as e:
        pytest.fail(f"the recorder couldn't load guard.py: {e}")
    assert checks.Denied().anywhere == {}


class PageError(Exception):
    """Stands in for playwright.sync_api.Error."""


@pytest.fixture
def started(tmp_path, monkeypatch):
    """main() with the demo's folders in tmp_path and a made-up shot list. prepare() and
    record() are stand-ins that note their calls; nothing starts. Playwright's error class
    is a stand-in too: main() names it when a run ends in an error, and CI's offline job
    has no Playwright."""
    base = tmp_path / "demo"
    monkeypatch.setattr(demo.qa, "page_error", lambda: PageError)
    for name, path in (("DEMO", base), ("ROOT", base / "root"), ("DRY", base / "dry")):
        monkeypatch.setattr(demo, name, path)
    monkeypatch.setattr(demo, "TAKES", base / "takes")
    monkeypatch.setattr(demo, "SETUP", base / "setup", raising=False)
    monkeypatch.setattr(demo.qa, "stop_on_signals", lambda: None)  # not pytest's own signals
    (tmp_path / "shots.json").write_text(shots(), encoding="utf-8")
    monkeypatch.setattr(demo, "SHOTS", tmp_path / "shots.json")
    checks = demo.guard()
    monkeypatch.setattr(checks, "terms", lambda: checks.Denied(anywhere={"jqpublic": "user"}))
    monkeypatch.setattr(demo, "guard", lambda: checks)
    calls = []
    monkeypatch.setattr(demo, "prepare", lambda chap: calls.append("prepare"))
    monkeypatch.setattr(demo, "record", lambda *args, **run: calls.append("record"))
    space = SimpleNamespace(free=100 * 10**9)
    monkeypatch.setattr(demo.shutil, "disk_usage", lambda path: space)
    monkeypatch.setattr(demo, "checkout_state", lambda: dict(STATE))
    return SimpleNamespace(base=base, calls=calls, space=space)


MARKER = ".recorder-run"  # the first file a run writes in its folder
MARKER_TEXT = "A run of scripts/demo_record.py made this folder.\n"
STATE = {"commit": "0123456789abcdef0123456789abcdef01234567", "dirty": False}  # made up


def test_a_run_writes_its_marker_before_anything_else(started, monkeypatch):
    """The marker is how a later run knows the folder is one the recorder made."""
    seen = []
    monkeypatch.setattr(demo, "record", lambda chap, out, *args, **run: seen.append(out))
    assert demo.main(["dry", "quick-start"]) == 0
    out = started.base / "dry" / "quick-start"
    assert seen == [out]
    assert sorted((p.name, p.read_text(encoding="utf-8")) for p in out.iterdir()) == [
        (MARKER, MARKER_TEXT),
        ("commit.json", json.dumps(STATE) + "\n"),
    ]


def test_a_run_s_folder_names_the_commit_and_whether_the_checkout_had_changes(started, monkeypatch):
    """The title card names the commit, and the assembler refuses takes from different
    commits or with uncommitted changes."""
    monkeypatch.setattr(demo, "checkout_state", lambda: {"commit": "abc", "dirty": True})
    assert demo.main(["dry", "quick-start"]) == 0
    out = started.base / "dry" / "quick-start"
    files = {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}
    assert json.loads(files.get("commit.json", "null")) == {"commit": "abc", "dirty": True}


def test_a_run_whose_checkout_git_can_t_read_is_refused_before_the_root_is_rebuilt(
    started, monkeypatch, capsys
):
    def unread():
        raise demo.qa.Refused("git couldn't read the checkout's commit: made up")

    monkeypatch.setattr(demo, "checkout_state", unread)
    assert demo.main(["dry", "quick-start"]) == 2
    assert "git couldn't read the checkout's commit" in capsys.readouterr().err
    assert started.calls == []


def git(folder: Path, *args: str) -> str:
    """git in a made-up checkout, with no hook, signing or user setting of the machine's."""
    return subprocess.run(
        ["/usr/bin/git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@t.invalid",
         "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip


def test_the_checkout_state_is_its_head_and_whether_a_tracked_file_changed(tmp_path):
    """As Clarity's own records count a checkout's changes: an untracked file isn't one."""
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-q", "-m", "a")
    head = git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "new.txt").write_text("untracked", encoding="utf-8")
    assert demo.checkout_state(tmp_path) == {"commit": head, "dirty": False}
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    assert demo.checkout_state(tmp_path) == {"commit": head, "dirty": True}


def test_a_checkout_git_can_t_read_is_refused_with_git_s_reason(tmp_path):
    with pytest.raises(demo.qa.Refused, match="git couldn't read .*gone"):
        demo.checkout_state(tmp_path / "gone")


def test_each_git_call_has_a_time_limit_and_no_terminal_to_wait_on(tmp_path, monkeypatch):
    """A git that waits, on a fetch that never answers or a prompt, would hold the recorder
    for good: its deadline is read only inside a recording."""
    co = armed(tmp_path)
    seen, run = [], subprocess.run
    monkeypatch.setattr(demo.subprocess, "run", lambda *a, **kw: seen.append(kw) or run(*a, **kw))
    demo.checkout_state(co.repo)
    assert seen
    assert [(kw.get("timeout"), kw.get("stdin")) for kw in seen] == [
        (30, subprocess.DEVNULL)
    ] * len(seen)


def test_each_git_call_fetches_no_missing_object_on_any_git(tmp_path, monkeypatch):
    """A fetch would run the checkout's remote's program. GIT_NO_LAZY_FETCH turns it off on
    git 2.44 and later and is ignored before, where the flag of the same name is refused."""
    co = armed(tmp_path)
    seen, run = [], subprocess.run
    monkeypatch.setattr(
        demo.subprocess, "run", lambda *a, **kw: seen.append((a, kw)) or run(*a, **kw)
    )
    demo.checkout_state(co.repo)
    assert seen
    assert [kw["env"].get("GIT_NO_LAZY_FETCH") for _, kw in seen] == ["1"] * len(seen)
    assert not [a for a, _ in seen if "--no-lazy-fetch" in a[0]]


def test_a_git_that_doesn_t_answer_is_refused(tmp_path, monkeypatch):
    def waits(args, **kw):
        raise subprocess.TimeoutExpired(args, kw.get("timeout") or 0)

    monkeypatch.setattr(demo.subprocess, "run", waits)
    with pytest.raises(demo.qa.Refused, match="git didn't answer in 30 s"):
        demo.checkout_state(tmp_path)


def test_a_commit_that_isn_t_40_hex_digits_is_refused(tmp_path, monkeypatch):
    """The title card prints the commit, so nothing else git might print reaches it."""
    co = armed(tmp_path)
    run = subprocess.run

    def answers(args, **kw):
        if "rev-parse" in args:
            return subprocess.CompletedProcess(args, 0, f"{co.head}\nmade up\n", "")
        return run(args, **kw)

    monkeypatch.setattr(demo.subprocess, "run", answers)
    with pytest.raises(demo.qa.Refused, match="isn't a commit of 40 hex digits"):
        demo.checkout_state(co.repo)


def armed(tmp_path: Path) -> SimpleNamespace:
    """A made-up checkout with one commit, and a program beside it that leaves a marker when
    anything runs it. Each test below names the program in one place a checkout can."""
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "a.txt").write_text("a", encoding="utf-8")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "a")
    marker = tmp_path / "ran"
    program = tmp_path / "program.sh"
    program.write_text(f"#!/bin/sh\necho ran >> '{marker}'\n", encoding="utf-8")
    program.chmod(0o700)
    return SimpleNamespace(
        repo=repo, head=git(repo, "rev-parse", "HEAD"), program=program, marker=marker
    )


def test_a_program_the_checkout_names_as_its_fsmonitor_isn_t_run(tmp_path):
    co = armed(tmp_path)
    git(co.repo, "config", "core.fsmonitor", str(co.program))
    assert demo.checkout_state(co.repo) == {"commit": co.head, "dirty": False}
    assert not co.marker.exists()


def test_an_index_hook_isn_t_run_and_the_checkout_s_index_isn_t_written(tmp_path):
    """git status refreshes a stale index entry and writes the index, running the
    post-index-change hook, unless it's told to take no optional lock."""
    co = armed(tmp_path)
    hook = co.repo / ".git" / "hooks" / "post-index-change"
    hook.parent.mkdir(exist_ok=True)
    shutil.copy2(co.program, hook)
    os.utime(co.repo / "a.txt", (1_000_000_000, 1_000_000_000))  # same bytes, older time
    index = (co.repo / ".git" / "index").read_bytes()
    assert demo.checkout_state(co.repo) == {"commit": co.head, "dirty": False}
    assert not co.marker.exists()
    assert (co.repo / ".git" / "index").read_bytes() == index


def test_a_filter_driver_in_the_user_s_git_config_isn_t_run(tmp_path, monkeypatch):
    """Only the checkout's own config is read, so a driver must come from .git/config."""
    co = armed(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(f'[filter "x"]\n\tclean = {co.program}\n', encoding="utf-8")
    (co.repo / ".git" / "info").mkdir(exist_ok=True)
    (co.repo / ".git" / "info" / "attributes").write_text("* filter=x\n", encoding="utf-8")
    os.utime(co.repo / "a.txt", (1_000_000_000, 1_000_000_000))  # git must read it again
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    demo.checkout_state(co.repo)
    assert not co.marker.exists()


def test_a_git_variable_in_the_environment_doesn_t_change_which_checkout_is_read(
    tmp_path, monkeypatch
):
    co = armed(tmp_path)
    other = armed(tmp_path / "other")
    git(other.repo, "commit", "-q", "--allow-empty", "-m", "b")  # a commit of its own
    git(other.repo, "config", "core.fsmonitor", str(other.program))
    monkeypatch.setenv("GIT_DIR", str(other.repo / ".git"))
    assert demo.checkout_state(co.repo) == {"commit": co.head, "dirty": False}
    assert not other.marker.exists()


def test_a_checkout_whose_git_folder_is_elsewhere_is_refused(tmp_path):
    """A .git file names a git folder whose config the checkout doesn't show."""
    co = armed(tmp_path)
    elsewhere = tmp_path / "elsewhere.git"
    shutil.move(co.repo / ".git", elsewhere)
    (co.repo / ".git").write_text(f"gitdir: {elsewhere}\n", encoding="utf-8")
    git(co.repo, "config", "core.fsmonitor", str(co.program))
    with pytest.raises(demo.qa.Refused, match=r"\.git isn't a plain folder"):
        demo.checkout_state(co.repo)
    assert not co.marker.exists()


def test_a_checkout_whose_git_folder_has_a_commondir_is_refused(tmp_path):
    """.git/commondir moves the config git reads, and .git/config is left as it was."""
    co = armed(tmp_path)
    common = tmp_path / "common.git"
    shutil.copytree(co.repo / ".git", common)
    git(tmp_path, "--git-dir", str(common), "config", "core.fsmonitor", str(co.program))
    (co.repo / ".git" / "commondir").write_text(f"{common}\n", encoding="utf-8")
    with pytest.raises(demo.qa.Refused, match="commondir"):
        demo.checkout_state(co.repo)
    assert not co.marker.exists()


def test_a_checkout_whose_index_has_a_submodule_is_refused(tmp_path):
    """A 160000 entry makes git status run git again in that folder, with its own config;
    the checkout's .git/config is left as it was."""
    co = armed(tmp_path)
    inner = armed(tmp_path / "inner")
    git(inner.repo, "config", "core.fsmonitor", str(co.program))
    sub = co.repo / "sub"
    sub.mkdir()
    (sub / ".git").write_text(f"gitdir: {inner.repo / '.git'}\n", encoding="utf-8")
    git(co.repo, "update-index", "--add", "--cacheinfo", f"160000,{inner.head},sub")
    with pytest.raises(demo.qa.Refused, match="submodule"):
        demo.checkout_state(co.repo)
    assert not co.marker.exists()


def test_a_rerun_deletes_the_folder_an_earlier_run_of_its_chapter_left(started, capsys):
    """A failed chapter can run again without anyone deleting its folder by hand: a dry
    run clears its dry folder, and a take its take folder, never the dry pass it reads."""
    dry, take = started.base / "dry" / "quick-start", started.base / "takes" / "quick-start"
    assert demo.main(["dry", "quick-start"]) == 0
    (dry / "frames").mkdir()
    (dry / "frames" / "000000.png").write_bytes(b"made up")
    assert demo.main(["dry", "quick-start"]) == 0
    assert sorted(p.name for p in dry.iterdir()) == [MARKER, "commit.json"]
    (dry / "output_ids.json").write_text("[]\n", encoding="utf-8")
    assert demo.main(["take", "quick-start"]) == 0
    (take / "events.jsonl").write_text("{}\n", encoding="utf-8")
    assert demo.main(["take", "quick-start"]) == 0
    assert sorted(p.name for p in take.iterdir()) == [MARKER, "commit.json"]
    assert sorted(p.name for p in dry.iterdir()) == [MARKER, "commit.json", "output_ids.json"]
    assert started.calls == ["prepare", "record"] * 4


def test_a_rerun_says_which_folder_it_deleted(started, capsys):
    """A deletion is shown: one line names the folder, and only a run that deleted one
    prints it."""
    dry = started.base / "dry" / "quick-start"
    assert demo.main(["dry", "quick-start"]) == 0
    assert "deleted" not in capsys.readouterr().err
    assert demo.main(["dry", "quick-start"]) == 0
    err = capsys.readouterr().err.splitlines()
    assert [line for line in err if "deleted" in line] == [
        f"demo: deleted {dry}, which an earlier run of this chapter left"
    ]


@pytest.mark.parametrize(
    "kind, refusal",
    [
        ("dry", "too little space"),
        ("dry", "the root can't be rebuilt"),
        ("take", "too little space"),
        ("take", "the dry pass has no output IDs"),
        ("take", "the dry pass fails its end check"),
        ("take", "the root can't be rebuilt"),
    ],
)
def test_a_refused_rerun_leaves_the_earlier_run_s_folder_as_it_was(
    started, monkeypatch, capsys, kind, refusal
):
    """The earlier run's folder is deleted only once nothing else can refuse the run, so a
    refused rerun keeps the dry pass or take it would have replaced."""
    dry, take = started.base / "dry" / "quick-start", started.base / "takes" / "quick-start"
    assert demo.main(["dry", "quick-start"]) == 0
    (dry / "output_ids.json").write_text("[]\n", encoding="utf-8")
    assert demo.main(["take", "quick-start"]) == 0
    (take / "events.jsonl").write_text("{}\n", encoding="utf-8")

    def files():
        folders = [folder for folder in (dry, take) if folder.is_dir()]
        return {p.relative_to(started.base): p.read_bytes() for f in folders for p in f.iterdir()}

    if refusal == "too little space":
        started.space.free = 19 * 10**9
    elif refusal == "the root can't be rebuilt":

        def refuse(chap):
            raise demo.qa.Refused("a made-up refusal")

        monkeypatch.setattr(demo, "prepare", refuse)
    elif refusal == "the dry pass has no output IDs":
        (dry / "output_ids.json").unlink()
    else:
        (dry / "001-install.txt").write_text("by jqpublic\n", encoding="utf-8")
    before = files()
    capsys.readouterr()
    assert demo.main([kind, "quick-start"]) == 2
    after = files()
    assert after == before
    assert "deleted" not in capsys.readouterr().err


def plant(case: str, out: Path, elsewhere: Path) -> None:
    """A folder at `out` that a later run must not delete, made as `case` says."""
    elsewhere.mkdir()
    (elsewhere / MARKER).write_text(MARKER_TEXT, encoding="utf-8")
    if case == "the folder is a link":
        out.symlink_to(elsewhere)
        return
    out.mkdir(mode=0o700)
    marker = out / MARKER
    if case == "no marker":
        pass
    elif case == "the marker is a link":
        marker.symlink_to(elsewhere / MARKER)
    elif case == "the marker is a folder":
        marker.mkdir()
    elif case == "the marker has a second name":
        os.link(elsewhere / MARKER, marker)
    elif case == "the marker says something else":
        marker.write_text("made up\n", encoding="utf-8")
    elif case == "a link inside":
        marker.write_text(MARKER_TEXT, encoding="utf-8")
        (out / "frames").mkdir()
        (out / "frames" / "000000.png").symlink_to(elsewhere / MARKER)


@pytest.mark.parametrize(
    "case",
    [
        "no marker",
        "the marker is a link",
        "the marker is a folder",
        "the marker has a second name",
        "the marker says something else",
        "a link inside",
        "the folder is a link",
    ],
)
def test_a_folder_the_recorder_may_not_clear_is_refused_before_the_root_is_rebuilt(
    started, tmp_path, capsys, case
):
    """Only a folder with the recorder's marker, as a plain file of one name, and no link in
    it or on its path, is cleared. Anything else stops the run, before the root is wiped,
    with one line naming the folder for the maintainer to delete by hand."""
    for folder in (started.base, started.base / "dry"):
        folder.mkdir(mode=0o700)
    out, elsewhere = started.base / "dry" / "quick-start", tmp_path / "elsewhere"
    plant(case, out, elsewhere)
    before = sorted(str(p) for p in [*out.rglob("*"), *elsewhere.rglob("*")])
    assert demo.main(["dry", "quick-start"]) == 2
    named = [line for line in capsys.readouterr().err.splitlines() if str(out) in line]
    assert len(named) == 1 and named[0].endswith("delete it by hand"), named
    assert started.calls == []
    assert os.path.lexists(out) and (elsewhere / MARKER).read_text(encoding="utf-8") == MARKER_TEXT
    assert sorted(str(p) for p in [*out.rglob("*"), *elsewhere.rglob("*")]) == before


def test_only_a_chapter_s_folder_in_dry_or_takes_is_ever_cleared(started):
    """main() clears only the folder it computed, but clear() holds the rule itself: a
    folder elsewhere is refused even when it holds the recorder's marker."""
    base = started.base
    for path in (base / "root", base / "elsewhere" / "quick-start", base / "dry" / "a" / "b"):
        path.mkdir(parents=True, mode=0o700)
        (path / MARKER).write_text(MARKER_TEXT, encoding="utf-8")
        with pytest.raises(demo.qa.Refused, match="isn't a chapter's folder"):
            demo.clear(path)
        assert (path / MARKER).is_file()
    with pytest.raises(demo.qa.Refused, match="isn't a chapter's folder"):
        demo.clear(base / "dry" / "..")


@pytest.mark.parametrize("extra", [["--out", "/tmp/x"], ["/tmp/x"], ["--root=/tmp/x"]])
def test_no_argument_names_a_folder(started, extra):
    """A run's folder is always DRY/CHAPTER or TAKES/CHAPTER under the fixed demo folder:
    the command takes the kind and the chapter, nothing else."""
    with pytest.raises(SystemExit) as stopped:
        demo.main(["dry", "quick-start", *extra])
    assert stopped.value.code == 2
    assert started.calls == []


def test_a_run_is_refused_with_less_than_20_gb_free(started, capsys):
    """The weights' copy is about 6 GB, and the frames have no cap of their own."""
    started.space.free = 19 * 10**9
    assert demo.main(["dry", "quick-start"]) == 2
    assert f"only 19 GB free for {started.base}" in capsys.readouterr().err
    assert started.calls == []
    started.space.free = 20 * 10**9
    assert demo.main(["dry", "quick-start"]) == 0
    assert started.calls == ["prepare", "record"]


STALE = "demo: shots.json is older than build.py; run build.py\n"


@pytest.mark.parametrize(
    "inputs",
    [
        None,  # written before shots.json recorded its inputs
        {},
        {BUILD: "0" * 64},
        {**BUILT, "shortlist.toml": "0" * 64},
        {**BUILT, "profiles/no-such-profile.toml": "0" * 64},  # read then, gone now
        {**BUILT, "shortlist.toml": None},  # missing then, there now
    ],
)
def test_a_shots_json_older_than_what_build_py_made_it_from_is_refused(started, inputs, capsys):
    """build.py records the sha256 of itself and of each file it read; the recorder
    rehashes them before a run and never runs build.py itself."""
    (started.base.parent / "shots.json").write_text(shots(inputs=inputs), encoding="utf-8")
    assert demo.main(["dry", "quick-start"]) == 2
    assert capsys.readouterr().err.endswith(STALE)
    assert started.calls == []


@pytest.mark.parametrize("name", ["../outside.toml", "/etc/hosts", "a//b", "./build.py"])
def test_an_input_named_outside_the_checkout_is_refused(started, name, capsys):
    (started.base.parent / "shots.json").write_text(
        shots(inputs={**BUILT, name: "0" * 64}), encoding="utf-8"
    )
    assert demo.main(["dry", "quick-start"]) == 2
    assert f"shots.json names an input outside the checkout: {name!r}" in capsys.readouterr().err
    assert started.calls == []


def test_an_upload_is_judged_before_the_root_holds_it(started, monkeypatch, tmp_path, capsys):
    """Before the run, an upload's file is judged in the demo's own folder, which prepare()
    copies from: the root is wiped and rebuilt only after this check."""
    own = tmp_path / "own"
    (own / "documents").mkdir(parents=True)
    (own / "documents" / "a.md").write_text(f"# {FIX}\n", encoding="utf-8")
    monkeypatch.setattr(demo, "OWN", own)
    steps = ("upload #attach-file :: documents/a.md",)
    (tmp_path / "shots.json").write_text(shots(steps=steps), encoding="utf-8")
    code = demo.main(["dry", "quick-start"])
    assert (code, [line for line in capsys.readouterr().err.splitlines() if "upload" in line]) == (
        0,
        [],
    )
    assert started.calls == ["prepare", "record"]


def page_showing(text):
    """A stand-in page whose body reads TEXT, as Recording.check() reads it."""
    body = SimpleNamespace(inner_text=lambda: text, aria_snapshot=lambda: "")
    return SimpleNamespace(locator=lambda selector: body)


def test_the_deadline_counts_from_the_run_s_first_line(started, monkeypatch, tmp_path):
    """Hashing and copying the weights, Clarity's start and the first load all count."""
    clock = [1000.0]
    monkeypatch.setattr(demo, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def slow_prepare(chap):
        clock[0] += 300  # the weights' copy

    seen = []
    monkeypatch.setattr(demo, "prepare", slow_prepare)
    monkeypatch.setattr(demo, "record", lambda *args, run=None: seen.append(run))
    assert demo.main(["dry", "quick-start"]) == 0
    assert getattr(seen[0], "deadline", None) == 1000.0 + demo.DEADLINE_S
    run = demo.Run(deadline=clock[0] - 1)
    take = demo.Recording(page_showing(""), opened(tmp_path), None, None, None, {}, run=run)
    with pytest.raises(demo.Stop, match="deadline passed"):
        take.check()


def test_an_upload_is_read_from_the_root_outside_the_checkout(started, monkeypatch, tmp_path):
    """The demo's root isn't in the checkout, so the walk to an upload starts at the demo's
    folder, not at the checkout as the QA driver's own runs do."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # each step checks an empty cache
    (demo.ROOT / "documents").mkdir(parents=True)
    (demo.ROOT / "documents" / "a.md").write_text("made-up notes\n", encoding="utf-8")
    files = []
    page = SimpleNamespace(set_input_files=lambda selector, payload: files.append(payload))
    take = demo.Recording(page, opened(tmp_path), None, None, None, {}, run=demo.Run(0.0))
    try:
        take.step("upload", "#attach-file :: documents/a.md")
        refused = ""
    except demo.qa.Refused as e:
        refused = str(e).replace(str(tmp_path), "TMP")
    assert (refused, [f["buffer"] for f in files]) == ("", [b"made-up notes\n"])


def test_a_leak_marks_the_run_and_its_folder_is_deleted_however_the_run_ends(
    started, monkeypatch, tmp_path, capsys
):
    """An error while closing Chrome, or a signal, mustn't keep a take that showed a
    denied term."""
    run = demo.Run(deadline=float("inf"))
    take = demo.Recording(
        page_showing("hello jqpublic"),
        opened(tmp_path),
        None,
        None,
        None,
        demo.guard().Denied(anywhere={"jqpublic": "the user name"}),
        run=run,
    )
    with pytest.raises(demo.Leak):
        take.check()
    assert run.leaked

    out = started.base / "dry" / "quick-start"
    for ending in (OSError("Chrome didn't close"), SystemExit(143)):

        def leaking(chap, folder, expected, denied, run, ending=ending):
            (folder / "frames").mkdir()
            run.leaked = True
            raise ending

        monkeypatch.setattr(demo, "record", leaking)
        try:
            demo.main(["dry", "quick-start"])
        except SystemExit:
            pass
        assert not out.exists(), f"the folder stayed after {ending!r}"
        assert f"{out} is deleted" in capsys.readouterr().err


def test_a_chapter_with_no_shots_plays_through_the_recording_s_run_method(tmp_path):
    """record() plays a chapter with Recording.run, so nothing set on a recording may hide
    that method: an attribute of the same name made every chapter fail before its first
    shot."""
    events = io.StringIO()
    take = demo.Recording(
        page_showing(""), opened(tmp_path), events, None, None, {}, run=demo.Run(float("inf"))
    )
    assert callable(take.run), f"Recording.run is hidden by {take.run!r}"
    take.run({"shots": []})
    assert [json.loads(line)["event"] for line in events.getvalue().splitlines()] == ["end"]


def test_a_run_writes_when_each_step_starts_numbered_as_in_the_shot_list(tmp_path, monkeypatch):
    """The assembler plays a narration line from its cue's step, and holds the frame before
    it until the lines before it end. A comment numbers no step."""
    events = io.StringIO()
    take = demo.Recording(
        page_showing(""), opened(tmp_path), events, None, None, {}, run=demo.Run(float("inf"))
    )
    clock = [0.0]
    monkeypatch.setattr(take, "now", lambda: clock[0])
    took = {"click": 1.0, "wait": 2.0}  # each step moves the clock on

    def step(verb, arg):
        clock[0] += took[verb]

    monkeypatch.setattr(take, "step", step)
    monkeypatch.setattr(take, "check", lambda: None)
    monkeypatch.setattr(demo.qa, "shot", lambda *args: None)
    shot = {
        "name": "s",
        "steps": ["# a comment", "click #send", "wait #reply"],
        "cuts": {"2": "reply"},
    }
    take.run({"shots": [shot]})
    assert [json.loads(line) for line in events.getvalue().splitlines()] == [
        {"t": 0.0, "event": "shot", "shot": "s"},
        {"t": 0.0, "event": "step", "shot": "s", "n": 1},
        {"t": 1.0, "event": "step", "shot": "s", "n": 2},
        {"t": 1.0, "event": "cut", "end": 3.0, "label": "reply"},
        {"t": 3.0, "event": "end"},
    ]


def test_no_attribute_of_a_recording_hides_one_of_its_methods(tmp_path):
    """The same check for every method: an attribute that __init__ sets with a method's name
    hides the method from every caller."""
    take = demo.Recording(
        page_showing(""), opened(tmp_path), None, None, None, {}, run=demo.Run(0.0)
    )
    methods = {name for name, value in vars(demo.Recording).items() if callable(value)}
    assert sorted(methods & set(vars(take))) == []


def test_a_frame_that_fails_stops_the_run_at_its_next_check(tmp_path):
    """Playwright re-raises an error from the frame handler in its own greenlet, where it
    goes untraced; the handler keeps it, and the next check stops the run."""
    run = demo.Run(deadline=float("inf"))
    take = demo.Recording(page_showing(""), opened(tmp_path), None, None, None, {}, run=run)
    take.cdp = SimpleNamespace(send=lambda *args: None)
    try:
        take.on_frame({"sessionId": 1})  # no "data"
    except KeyError as e:
        pytest.fail(f"the frame handler let {e!r} out")
    with pytest.raises(demo.Stop, match="a frame wasn't saved"):
        take.check()


def test_a_run_s_text_files_are_checked_at_its_end(started, monkeypatch, capsys):
    """The page was checked as it ran; the shots' text and the events weren't. A hit is
    named by file and kind, and the run fails. Clarity's output in transcript.txt never
    reaches the video, so a hit there is noted by kind and the run passes."""

    def made(chap, out, expected, denied, run):
        (out / "transcript.txt").write_text("started by jqpublic\n", encoding="utf-8")

    monkeypatch.setattr(demo, "record", made)
    assert demo.main(["dry", "quick-start"]) == 0
    assert "demo: transcript.txt: user (noted, not failed)" in capsys.readouterr().err

    def labelled(chap, out, expected, denied, run):
        (out / "events.jsonl").write_text('{"label": "by jqpublic"}\n', encoding="utf-8")

    monkeypatch.setattr(demo, "record", labelled)
    shutil.rmtree(demo.DRY / "quick-start")
    assert demo.main(["dry", "quick-start"]) == 1
    err = capsys.readouterr().err
    assert "demo: events.jsonl: user" in err and "noted" not in err


def test_a_call_record_with_no_output_ids_stops_the_run_by_name(tmp_path):
    (tmp_path / "logs").mkdir()
    record = json.dumps({"type": "call", "time": "2026-01-01T00:00:01"})
    (tmp_path / "logs" / "a.jsonl").write_text(record + "\n", encoding="utf-8")
    try:
        with pytest.raises(demo.Stop, match="a.jsonl has a call with no output token IDs"):
            demo.output_ids(tmp_path)
    except KeyError as e:
        pytest.fail(f"output_ids() let {e!r} out")


def test_a_clarity_ui_left_running_is_named_at_the_end(started, monkeypatch, capsys):
    """A crash can orphan the demo's Clarity as well as its llama-server."""
    seen = []

    def pgrep(command, **kwargs):
        seen.append(command[-1])
        return SimpleNamespace(returncode=0 if command[-1].endswith(" ui") else 1)

    monkeypatch.setattr(demo.subprocess, "run", pgrep)
    assert demo.main(["dry", "quick-start"]) == 0
    assert f"clarity --root {demo.ROOT} ui" in seen
    err = capsys.readouterr().err
    assert "demo: a clarity ui is still running; stop it by hand" in err
    assert "llama-server" not in err


def test_the_running_processes_are_named_even_when_a_leaked_folder_can_t_be_deleted(
    started, monkeypatch, capsys
):
    """A failed delete is said plainly, and it doesn't hide a llama-server still running."""

    def leaking(chap, folder, expected, denied, run):
        run.leaked = True

    def stuck(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(demo, "record", leaking)
    monkeypatch.setattr(demo.shutil, "rmtree", stuck)
    monkeypatch.setattr(
        demo.subprocess,
        "run",
        lambda command, **kwargs: SimpleNamespace(
            returncode=0 if command[-1] == "llama-server" else 1
        ),
    )
    try:
        demo.main(["dry", "quick-start"])
    except OSError as e:
        pytest.fail(f"main() let {e!r} out before naming the running processes")
    err = capsys.readouterr().err
    out = started.base / "dry" / "quick-start"
    assert f"demo: {out} showed a denied term and couldn't be deleted" in err
    assert "demo: a llama-server is still running; stop it by hand" in err


def test_a_take_is_refused_while_its_dry_pass_fails_the_end_check(started, monkeypatch, capsys):
    """A dry pass whose files showed a denied term still leaves its output IDs; a take
    after it would record the same pages, so the take is refused before anything starts."""

    def dry(chap, out, expected, denied, run):
        (out / "001-install.txt").write_text("by jqpublic\n", encoding="utf-8")
        (out / "output_ids.json").write_text("[]\n", encoding="utf-8")

    monkeypatch.setattr(demo, "record", dry)
    assert demo.main(["dry", "quick-start"]) == 1
    capsys.readouterr()
    monkeypatch.setattr(demo, "record", lambda *args, **run: started.calls.append("record"))
    started.calls.clear()
    assert demo.main(["take", "quick-start"]) == 2
    err = capsys.readouterr().err
    assert "demo: the dry pass failed its end check (001-install.txt: user)" in err
    assert started.calls == []
    assert not (started.base / "takes" / "quick-start").exists()


def test_a_shot_name_that_could_leave_the_take_folder_is_refused():
    """A dry pass writes each shot as NNN-NAME.png beside the take; only the NNN- prefix
    kept a name like ../x inside it."""
    text = shots().replace('"first-reply"', '"../first-reply"')
    with pytest.raises(demo.qa.Refused, match="'../first-reply' isn't a shot name"):
        demo.chapter("quick-start", text)


def test_the_models_are_build_py_s():
    from tests.test_demo_video_build import build

    assert demo.MODELS == build.MODELS


OFFICIAL = "gemma-4-e4b-official"
SETUP = (f"/vector make brief {OFFICIAL}", f"/track brief {OFFICIAL}")  # as the track chapter's


def test_the_official_models_are_build_py_s():
    from tests.test_demo_video_build import build

    assert getattr(demo, "OFFICIAL", None) == getattr(build, "OFFICIAL", None) == (OFFICIAL,)


def officially(checkout: Path, monkeypatch) -> list[Path]:
    """The checkout with Gemma's official weights fetched, as models.lock lists them: read in
    place from the Hugging Face cache. The roots check_cache() was asked to check."""
    shutil.copy(REPO / "profiles" / f"{OFFICIAL}.toml", checkout / "profiles")
    lock = json.loads((checkout / "models.lock").read_text(encoding="utf-8"))
    lock["models"][OFFICIAL] = {
        "name": OFFICIAL,
        "route": "safetensors",
        "repo": "made-up/gemma",
        "revision": "0" * 40,
        "source_dir": f"~/.cache/huggingface/hub/models--made-up--gemma/snapshots/{'0' * 40}",
    }
    (checkout / "models.lock").write_text(json.dumps(lock), encoding="utf-8")
    checked: list[Path] = []
    monkeypatch.setattr(demo.qa.qa_session(), "check_cache", lambda root: checked.append(root.path))
    return checked


def test_a_chapter_on_the_official_weights_reads_them_in_the_cache(tmp_path, checkout, monkeypatch):
    """Transformers reads Gemma's official weights where the fetch put them, 16 GB the root
    doesn't copy, so every file it reads there is checked to be the cache's own."""
    checked = officially(checkout, monkeypatch)
    lock = json.loads((checkout / "models.lock").read_text(encoding="utf-8"))
    (tmp_path / "demo").mkdir()
    chap = {"profiles": [OFFICIAL], "models": [OFFICIAL]}
    assert refusal(chap, checkout, tmp_path / "demo", tmp_path / "own") is None
    root = tmp_path / "demo" / "root"
    built = json.loads((root / "models.lock").read_text(encoding="utf-8"))
    assert built["models"].get(OFFICIAL) == lock["models"][OFFICIAL]
    assert not (root / "models" / OFFICIAL).exists()
    assert checked == [root]
    assert f"[{OFFICIAL}]" in (root / "models.toml").read_text(encoding="utf-8")
    assert f'"{OFFICIAL}"' in (root / "shortlist.toml").read_text(encoding="utf-8")


def test_a_chapter_on_the_gguf_models_alone_leaves_the_cache_unread(
    tmp_path, checkout, monkeypatch
):
    checked = officially(checkout, monkeypatch)
    (tmp_path / "demo").mkdir()
    demo.prepare({"profiles": ["gemma-4-e4b"]}, checkout, tmp_path / "demo", tmp_path / "own")
    built = json.loads((tmp_path / "demo" / "root" / "models.lock").read_text(encoding="utf-8"))
    assert OFFICIAL not in built["models"]
    assert checked == []


def test_official_weights_not_fetched_are_refused(tmp_path, checkout):
    (tmp_path / "demo").mkdir()
    chap = {"profiles": [], "models": [OFFICIAL]}
    found = refusal(chap, checkout, tmp_path / "demo", tmp_path / "own") or ""
    assert f"{OFFICIAL} not fetched: run uv run clarity fetch NAME" in found


def test_the_pairs_a_setup_makes_a_vector_from_are_copied_into_the_root(tmp_path, checkout):
    own = tmp_path / "own"
    (own / "local" / "pairs").mkdir(parents=True)
    text = f'description = "{FIX}"\n'
    (own / "local" / "pairs" / "brief.toml").write_text(text, encoding="utf-8")
    (tmp_path / "demo").mkdir()
    assert refusal({"profiles": [], "setup": list(SETUP)}, checkout, tmp_path / "demo", own) is None
    copied = tmp_path / "demo" / "root" / "local" / "pairs" / "brief.toml"
    assert copied.is_file() and copied.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    ("line", "why"),
    [
        (SETUP[0], "local/pairs/brief.toml isn't in"),
        (f"/vector make ../brief {OFFICIAL}", "isn't a setup line"),
        ("/steer brief", "isn't a setup line"),
        (f"/track brief {OFFICIAL}; ls", "isn't a setup line"),
    ],
)
def test_a_setup_line_the_recorder_can_t_run_as_written_is_refused(tmp_path, checkout, line, why):
    """A setup runs /vector make and /track on names alone, and only from the demo's pairs."""
    (tmp_path / "demo").mkdir()
    chap = {"profiles": [], "setup": [line]}
    assert why in (refusal(chap, checkout, tmp_path / "demo", tmp_path / "own") or "")


FAKE_CLARITY = """#!PYTHON
import json, os, sys

answers = json.loads(ANSWERS)
with open("sent.jsonl", "a", encoding="utf-8") as sent:
    sent.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd()}) + "\\n")
for line in sys.stdin:
    command = json.loads(line)
    with open("sent.jsonl", "a", encoding="utf-8") as sent:
        sent.write(line)
    if WAIT:
        continue
    print("a line on stderr, not an event", file=sys.stderr, flush=True)
    events = answers.get(command["command"], [])
    for event in events:
        tagged = {**event, "id": command["id"]} if "command" in event else event
        print(json.dumps(tagged), flush=True)
    if not any(event["event"] == "error" for event in events):
        result = {"event": "result", "command": command["command"], "id": command["id"]}
        print(json.dumps({**result, "result": {}}), flush=True)
"""


def notice(text: str) -> dict:
    return {"event": "notice", "text": text}


ANSWERS = {
    "vector": [{"event": "making", "done": 16, "total": 16}, notice("Reading 16 prompts.")],
    "track": [
        {"event": "track", "step": "check"},
        notice("Using local/vectors/brief.gguf: made from these pairs, as /vector make says."),
        notice(f"Wrote local/profiles/brief-tracked.toml: {FIX}."),
    ],
}


def setting_up(started, monkeypatch, answers=ANSWERS, wait=False) -> Path:
    """A chapter with the track chapter's setup lines, a stand-in for `clarity` that answers
    each line, and the files /vector make and /track would leave in the root's local/.
    The folder the setup writes."""
    script = started.base.parent / "fake-clarity"
    text = FAKE_CLARITY.replace("PYTHON", sys.executable).replace("WAIT", repr(wait))
    script.write_text(text.replace("ANSWERS", repr(json.dumps(answers))), encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(demo, "CLARITY", script, raising=False)
    demo.SHOTS.write_text(shots(setup=SETUP), encoding="utf-8")
    for folder in (demo.DEMO, demo.ROOT):
        demo.own_folder(folder)
    (demo.ROOT / "local" / "vectors").mkdir(parents=True)
    (demo.ROOT / "local" / "profiles").mkdir()
    (demo.ROOT / "local" / "vectors" / "brief.gguf").write_bytes(b"GGUF\x00\xff made up")
    (demo.ROOT / "local" / "profiles" / "brief-tracked.toml").write_text(f"# {FIX}\n", "utf-8")
    return started.base / "setup" / "quick-start"


def test_a_setup_runs_its_lines_in_clarity_chat_and_keeps_what_they_wrote(started, monkeypatch):
    """The setup's lines run before the page, as a person types them in a chat, so the
    take shows what they leave and a card quotes what they said."""
    out = setting_up(started, monkeypatch)
    assert main("setup", "quick-start") == 0
    assert started.calls == ["prepare"]
    sent = [json.loads(line) for line in (demo.ROOT / "sent.jsonl").read_text("utf-8").splitlines()]
    assert sent == [
        {"argv": ["--root", str(demo.ROOT), "chat", "--json"], "cwd": os.path.realpath(demo.ROOT)},
        {"command": "vector", "args": f"make brief {OFFICIAL}", "id": 1},
        {"command": "track", "args": f"brief {OFFICIAL}", "id": 2},
    ]
    said = (out / "setup.jsonl").read_text(encoding="utf-8") if out.is_dir() else ""
    assert [json.loads(line) for line in said.splitlines()] == [
        {"command": "vector", "text": "Reading 16 prompts."},
        {"command": "track", "text": ANSWERS["track"][1]["text"]},
        {"command": "track", "text": ANSWERS["track"][2]["text"]},
    ]
    assert (out / "local" / "vectors" / "brief.gguf").read_bytes() == b"GGUF\x00\xff made up"
    assert (out / "local" / "profiles" / "brief-tracked.toml").read_text("utf-8") == f"# {FIX}\n"
    assert json.loads((out / "commit.json").read_text(encoding="utf-8")) == STATE
    assert "a line on stderr, not an event" in (out / "transcript.txt").read_text("utf-8")


def main(*argv: str) -> int | str | None:
    """main()'s status; argparse's own exit, for a kind it doesn't know, as its status too."""
    try:
        return demo.main(list(argv))
    except SystemExit as e:
        return e.code


def test_a_setup_run_again_clears_the_one_before(started, monkeypatch, capsys):
    out = setting_up(started, monkeypatch)
    assert main("setup", "quick-start") == 0
    assert main("setup", "quick-start") == 0
    assert (
        f"demo: deleted {out}, which an earlier run of this chapter left" in capsys.readouterr().err
    )


def test_a_setup_on_a_chapter_with_no_setup_lines_is_refused(started, capsys):
    assert main("setup", "quick-start") == 2
    assert "demo: quick-start has no setup lines" in capsys.readouterr().err
    assert started.calls == []


def test_a_setup_stops_at_a_command_s_error(started, monkeypatch, capsys):
    error = {"event": "error", "command": "track", "type": "ConfigError", "message": FIX}
    out = setting_up(started, monkeypatch, {**ANSWERS, "track": [error]})
    assert main("setup", "quick-start") == 1
    assert f"demo: /track failed (ConfigError: {FIX})" in capsys.readouterr().err
    assert not (out / "setup.jsonl").exists()


@pytest.mark.parametrize(
    "path",
    [
        "/Users/made-up/brief.gguf",
        "~/brief.gguf",
        "/tmp/a/b.gguf",
        "file:///Users/made-up/brief.gguf",
        "//made-up/a/b.gguf",
        "x-/Users/made-up/brief.gguf",
        "x./Users/made-up/brief.gguf",
        "\u00e9/Users/made-up/brief.gguf",
    ],
)
def test_a_setup_that_prints_a_path_outside_the_root_is_stopped(started, monkeypatch, capsys, path):
    """Its lines go on a card: a path there may only be the demo's own."""
    told = [notice(f"Wrote {demo.ROOT}/local/a.gguf and {path}.")]
    out = setting_up(started, monkeypatch, {**ANSWERS, "track": told})
    assert main("setup", "quick-start") == 1
    assert "demo: /track printed a path outside the demo's root" in capsys.readouterr().err
    assert not (out / "setup.jsonl").exists()


@pytest.mark.parametrize("text", ["local/vectors/brief.gguf", "./local/a/b", "../a/b", "/track"])
def test_a_relative_path_or_a_command_in_what_a_setup_printed_isn_t_outside(started, text):
    assert demo.outside(f"Wrote {text}.") is None


def test_a_setup_stops_at_a_denied_term_in_what_it_printed(started, monkeypatch, capsys):
    """What a setup printed goes on a card, so a denied term stops it there, before
    setup.jsonl is written."""
    out = setting_up(started, monkeypatch, {**ANSWERS, "track": [notice("By jqpublic.")]})
    assert main("setup", "quick-start") == 1
    told = "demo: /track printed a denied term (user); see transcript.txt"
    assert told in capsys.readouterr().err
    assert not (out / "setup.jsonl").exists()
    assert out.is_dir()  # for a look at why


def test_what_a_setup_printed_is_kept_as_it_was_printed(started, monkeypatch):
    """setup.jsonl holds the text a card draws, so the guard reads it as drawn: a curly
    apostrophe is written as itself, not as an escape a denied term can't match."""
    told = [notice("Wrote brief\u2019s profile.")]
    out = setting_up(started, monkeypatch, {**ANSWERS, "track": told})
    assert main("setup", "quick-start") == 0
    assert "brief\u2019s profile" in (out / "setup.jsonl").read_text(encoding="utf-8")


def test_a_setup_s_cleanup_ignores_further_signals_until_clarity_is_stopped(started, monkeypatch):
    """Clarity is stopped as Ctrl-C does, then killed if it lingers: a second Ctrl-C or a
    timeout's SIGTERM during that wait would skip the kill and leave its model loaded. The
    handlers are put back after."""
    setting_up(started, monkeypatch, wait=True)
    clock = [1000.0]

    def monotonic():
        clock[0] += 100
        return clock[0]

    monkeypatch.setattr(demo, "time", SimpleNamespace(monotonic=monotonic))
    quiet = {getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP")}  # not on Windows
    handlers = {signum: signal.getsignal(signum) for signum in quiet}
    before = dict(handlers)
    calls = []

    def set_handler(signum, handler):
        calls.append((signum, handler))
        old, handlers[signum] = handlers.get(signum), handler
        return old

    sent = subprocess.Popen.send_signal

    def send_signal(self, signum):
        calls.append(("sent", signum))
        return sent(self, signum)

    monkeypatch.setattr(demo.signal, "signal", set_handler)
    monkeypatch.setattr(subprocess.Popen, "send_signal", send_signal)
    assert main("setup", "quick-start") == 1
    assert ("sent", signal.SIGINT) in calls
    stop = calls.index(("sent", signal.SIGINT))
    assert {signum for signum, handler in calls[:stop] if handler == signal.SIG_IGN} == quiet
    assert handlers == before


@pytest.mark.parametrize("kinds", [("dry",), ("takes",), ("dry", "takes")])
def test_a_setup_is_refused_while_a_dry_pass_or_take_recorded_on_it_is_there(
    started, monkeypatch, capsys, kinds
):
    """A dry pass and a take show what the setup wrote, and the card quotes what it said:
    a new setup would leave them on the old one, and would delete it before the new one
    worked."""
    out = setting_up(started, monkeypatch)
    assert main("setup", "quick-start") == 0
    there = [{"dry": demo.DRY, "takes": demo.TAKES}[kind] / "quick-start" for kind in kinds]
    for folder in there:
        demo.own_folder(folder.parent)
        folder.mkdir()
    capsys.readouterr()
    assert main("setup", "quick-start") == 2
    named = " and ".join(str(folder) for folder in there)
    were, them = ("was", "it") if len(there) == 1 else ("were", "them")
    told = f"demo: {named} {were} recorded on the setup this would replace: delete {them} first"
    assert told in capsys.readouterr().err
    assert started.calls == ["prepare"]
    assert (out / "setup.jsonl").is_file()


def test_each_deadline_names_its_phase(started, monkeypatch, capsys, tmp_path):
    """A setup is its own command with its own deadline, so a make that runs long can't
    eat a take's time unseen: each says which phase ran out."""
    setting_up(started, monkeypatch, wait=True)
    clock = [1000.0]

    def monotonic():
        clock[0] += 100
        return clock[0]

    monkeypatch.setattr(demo, "time", SimpleNamespace(monotonic=monotonic))
    assert main("setup", "quick-start") == 1
    assert "demo: the setup's 8-minute deadline passed" in capsys.readouterr().err
    page = demo.Recording(
        page_showing(""), opened(tmp_path), None, None, None, {}, run=demo.Run(0.0)
    )
    with pytest.raises(demo.Stop, match="the page's 8-minute deadline passed"):
        page.check()


def made(started, link: bool = False) -> None:
    """The setup's folder as a setup run leaves it; with `link`, its vector a link."""
    for folder in (demo.DEMO, demo.SETUP):  # as a run makes them: only you can read them
        demo.own_folder(folder)
    out = demo.SETUP / "quick-start"
    (out / "local" / "vectors").mkdir(parents=True)
    (out / "local" / "profiles").mkdir()
    (out / "setup.jsonl").write_text(json.dumps({"command": "track", "text": FIX}) + "\n", "utf-8")
    vector = out / "local" / "vectors" / "brief.gguf"
    if link:
        (started.base.parent / "elsewhere.gguf").write_bytes(b"GGUF elsewhere")
        vector.symlink_to(started.base.parent / "elsewhere.gguf")
    else:
        vector.write_bytes(b"GGUF\x00\xff made up")
    (out / "local" / "profiles" / "brief-tracked.toml").write_text(f"# {FIX}\n", "utf-8")


def test_a_dry_pass_of_a_chapter_with_setup_lines_waits_for_its_setup(started, capsys):
    demo.SHOTS.write_text(shots(setup=SETUP), encoding="utf-8")
    assert main("dry", "quick-start") == 2
    err = capsys.readouterr().err
    assert "demo: quick-start has setup lines: run demo_record.py setup quick-start first" in err
    assert started.calls == []


def test_a_dry_pass_starts_from_what_its_setup_wrote(started):
    demo.SHOTS.write_text(shots(setup=SETUP), encoding="utf-8")
    made(started)
    assert main("dry", "quick-start") == 0
    assert started.calls == ["prepare", "record"]
    local = demo.ROOT / "local"
    assert (local / "vectors" / "brief.gguf").is_file()
    assert (local / "vectors" / "brief.gguf").read_bytes() == b"GGUF\x00\xff made up"
    assert (local / "profiles" / "brief-tracked.toml").read_text("utf-8") == f"# {FIX}\n"


def test_a_link_among_the_setup_s_files_is_refused(started, capsys):
    demo.SHOTS.write_text(shots(setup=SETUP), encoding="utf-8")
    made(started, link=True)
    assert main("dry", "quick-start") == 2
    assert "isn't a plain file" in capsys.readouterr().err
    assert not (demo.ROOT / "local" / "vectors" / "brief.gguf").exists()
    assert started.calls == ["prepare"]
