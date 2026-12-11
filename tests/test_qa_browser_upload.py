"""The browser QA driver's `upload` step: it gives the page only a file under the scratch root.
The driver reads the file outside the agent's sandbox, so a path or link outside the root would
carry a file the sandbox denies into the page, the log and the transcript. The path is judged
when the steps are read and again when the step runs, with links followed. End to end it needs
the page's `/upload` route; this is the guard alone."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qa_browser", REPO / "scripts" / "qa_browser.py")
assert spec and spec.loader
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Each step's checks walk the Hugging Face cache in HOME: an empty, made-up one here."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def checkout(tmp_path, monkeypatch):
    """An upload is reached from the checkout down: tmp_path here."""
    monkeypatch.setattr(qa, "QA_DIR", tmp_path / "qa")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "notes.md").write_text("made-up notes\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("not for the page\n", encoding="utf-8")
    (root / "docs" / "away.md").symlink_to(outside)
    return root


def steps(root: Path, *lines: str) -> Path:
    path = root.parent / "steps.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class FakePage:
    def __init__(self):
        self.files = []

    def set_input_files(self, selector, files):
        self.files.append((selector, files))


def test_an_upload_inside_the_root_parses_and_gives_the_page_that_file(root):
    try:
        parsed = qa.parse_steps(steps(root, "upload #attach-file :: docs/notes.md"), root=root)
    except qa.Refused as e:  # what the driver did before it had the step
        parsed = [("refused", str(e))]
    assert parsed == [("upload", "#attach-file :: docs/notes.md")], parsed
    # A run's root holds no link (prepare_root refuses one, and each step checks again).
    (root / "docs" / "away.md").unlink()
    page = FakePage()
    qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
    payload = {"name": "notes.md", "mimeType": "text/markdown", "buffer": b"made-up notes\n"}
    assert page.files == [("#attach-file", payload)]  # the bytes, read by the driver


@pytest.mark.parametrize(
    "path", ["../secret.txt", "docs/away.md", "~/made-up-qa-file.md", "/etc/hosts", "docs/none.md"]
)
def test_an_upload_outside_the_root_or_of_no_file_is_refused_when_read(root, path):
    with pytest.raises(qa.Refused, match="scratch root"):
        qa.parse_steps(steps(root, f"upload #attach-file :: {path}"), root=root)


def test_a_link_planted_after_the_steps_were_read_is_refused_when_the_step_runs(root, tmp_path):
    """Refused before the upload is judged: each step scans the root for links first."""
    (root / "docs" / "later.md").symlink_to(tmp_path / "secret.txt")
    page = FakePage()
    with pytest.raises(qa.Refused, match="is a link"):
        qa.run_step(page, "upload", "#attach-file :: docs/later.md", root.parent, 1, root=root)
    assert page.files == []


@pytest.mark.skipif(not hasattr(os, "link"), reason="no hard links")
def test_a_file_with_a_second_name_is_refused(root, tmp_path):
    os.link(tmp_path / "secret.txt", root / "docs" / "twin.md")
    with pytest.raises(qa.Refused, match="scratch root"):
        qa.parse_steps(steps(root, "upload #attach-file :: docs/twin.md"), root=root)


# --- paths the guard must judge exactly: a trailing space, an unknown ~user, `..`


def test_a_link_whose_name_ends_in_a_space_is_refused_when_the_step_runs(root, tmp_path):
    """The page must get the very path that was judged, unstripped."""
    (root / "docs" / "later.md ").symlink_to(tmp_path / "secret.txt")
    page = FakePage()
    try:
        qa.run_step(page, "upload", "#attach-file :: docs/later.md ", root.parent, 1, root=root)
    except qa.Refused:
        pass
    assert page.files == []


@pytest.mark.parametrize("path", ["~nosuchuser-for-qa/x.md", "docs/notes.md/../notes.md"])
def test_a_path_the_guard_cant_judge_or_with_dot_dot_is_refused(root, path):
    """An unknown ~user and `..` are refused; neither crashes the driver."""
    try:
        got = qa.parse_steps(steps(root, f"upload #attach-file :: {path}"), root=root)
    except Exception as e:  # a crash is what the driver did, not what it should
        got = e
    assert isinstance(got, qa.Refused), got


# --- the page gets the bytes the driver read, not a path -----------------


class PlaywrightPage(FakePage):
    """set_input_files as Playwright's: a path it opens itself, links followed."""

    def set_input_files(self, selector, files):
        got = files["buffer"] if isinstance(files, dict) else Path(files).read_bytes()
        self.files.append((selector, got))


def test_a_link_planted_after_the_upload_s_check_isnt_followed(root, tmp_path, monkeypatch):
    """upload_file judged the file, then the page got its path, which Playwright opens
    outside the sandbox, following a link planted at it since."""
    (root / "docs" / "away.md").unlink()
    real_upload_file = qa.upload_file

    def upload_file(where, arg, root):
        path = real_upload_file(where, arg, root)
        path.unlink()
        path.symlink_to(tmp_path / "secret.txt")  # just after the check
        return path

    monkeypatch.setattr(qa, "upload_file", upload_file)
    page = PlaywrightPage()
    try:
        qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
    except qa.Refused:
        pass
    assert not any(b"not for the page" in got for _, got in page.files), page.files


def test_a_folder_swapped_for_a_link_after_the_upload_s_check_isnt_followed(
    root, tmp_path, monkeypatch
):
    """The upload is opened through its folders, from the root down, not by its whole path:
    a folder above it swapped for a link since upload_file's check is refused."""
    (root / "docs" / "away.md").unlink()
    (tmp_path / "away").mkdir()
    (tmp_path / "away" / "notes.md").write_text("not for the page\n", encoding="utf-8")
    real_upload_file = qa.upload_file

    def upload_file(where, arg, root):
        path = real_upload_file(where, arg, root)
        (root / "docs").rename(root / "docs-before")
        (root / "docs").symlink_to(tmp_path / "away", target_is_directory=True)
        return path

    monkeypatch.setattr(qa, "upload_file", upload_file)
    page = FakePage()
    try:
        qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
    except qa.Refused:
        pass
    assert page.files == []


def test_a_root_swapped_for_a_link_before_the_upload_s_check_isnt_followed(
    root, tmp_path, monkeypatch
):
    """The run checked the root for links before the step. A root swapped for one since is
    followed by upload_file's check, which resolves it, so the upload must be inside the
    root as the run was given it."""
    (root / "docs" / "away.md").unlink()
    (tmp_path / "away" / "docs").mkdir(parents=True)
    (tmp_path / "away" / "docs" / "notes.md").write_text("not for the page\n", encoding="utf-8")
    real_upload_file = qa.upload_file

    def upload_file(where, arg, given):
        root.rename(tmp_path / "root-before")
        root.symlink_to(tmp_path / "away", target_is_directory=True)
        return real_upload_file(where, arg, given)

    monkeypatch.setattr(qa, "upload_file", upload_file)
    page = FakePage()
    try:
        qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
    except qa.Refused:
        pass
    assert page.files == []


def test_an_upload_over_the_limit_is_refused(root, monkeypatch):
    """Playwright refuses a buffer of 50 MiB or more; the driver says so first."""
    (root / "docs" / "away.md").unlink()
    monkeypatch.setattr(qa, "UPLOAD_MAX", len(b"made-up notes\n") - 1, raising=False)
    page = FakePage()
    try:
        qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
        got = None
    except qa.Refused as e:
        got = e
    assert isinstance(got, qa.Refused) and page.files == [], (got, page.files)


# --- where the walk to the upload starts: the checkout, or a base the caller names ---------


def notes_root(folder: Path) -> Path:
    root = folder / "root"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "notes.md").write_text("made-up notes\n", encoding="utf-8")
    return root


def test_by_default_an_upload_is_walked_to_from_the_checkout(root, tmp_path_factory):
    """The QA driver's own runs: a root below the checkout gives its file, and a root
    elsewhere is refused, as before the caller could name a base."""
    (root / "docs" / "away.md").unlink()
    page = FakePage()
    qa.run_step(page, "upload", "#attach-file :: docs/notes.md", root.parent, 1, root=root)
    assert [files["buffer"] for _, files in page.files] == [b"made-up notes\n"]
    elsewhere = notes_root(tmp_path_factory.mktemp("elsewhere"))
    with pytest.raises(qa.Refused, match="must be inside"):
        qa.run_step(page, "upload", "#attach-file :: docs/notes.md", elsewhere, 1, root=elsewhere)
    assert len(page.files) == 1


def test_an_upload_is_walked_to_from_a_base_outside_the_checkout(tmp_path_factory):
    """The demo recorder's root is outside the checkout: it names the folder above it."""
    base = tmp_path_factory.mktemp("demo")
    root = notes_root(base)
    page = FakePage()
    qa.run_step(page, "upload", "#attach-file :: docs/notes.md", base, 1, root=root, base=base)
    assert [files["buffer"] for _, files in page.files] == [b"made-up notes\n"]


def test_an_upload_in_a_root_that_escapes_its_base_is_refused(tmp_path_factory):
    """The walk starts at the base: a root that isn't below it is refused, not opened."""
    base = tmp_path_factory.mktemp("demo")
    root = notes_root(tmp_path_factory.mktemp("other"))
    with pytest.raises(qa.Refused, match="must be inside"):
        qa.upload_payload(root / "docs" / "notes.md", root, base=base)
    with pytest.raises(qa.Refused, match="must be inside"):
        qa.upload_payload(root / "docs" / ".." / ".." / ".." / "x.md", root, base=root)
