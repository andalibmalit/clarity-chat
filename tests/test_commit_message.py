"""The commit message checker, scripts/commit_message.py: CONTRIBUTING.md's rules for a commit
message, on made-up messages. The commit-msg hook runs it on one message, and CI on each commit a
push or a pull request adds. Only commits after the one that added the checker are held to the
rules, so the history before it isn't refused."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO

spec = importlib.util.spec_from_file_location(
    "commit_message", REPO / "scripts" / "commit_message.py"
)
assert spec and spec.loader
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

AREAS = cm.read_areas()
WHY = "A made-up reason: the reply lost its last token, so a count was short."
TRAILER = "Assisted-by: Claude Code:claude-opus-5-5"
CHECKS = "Checks:\nruff, ruff format, ty: clean\npytest: 12 passed"

# Made-up lines for the label and role word shapes. They look like what tests/test_comments.py
# refuses in a tracked file, so it keeps these lines by their text, and a real label anywhere
# else in this file is still caught.
NOTES_PATH = "notes/made-up.md"
PRIVATE_REFERENCES = [
    "As notes/plans/made-up.md says, the mark warns.",
    "See (notes/research/made-up.md).",
    "This is decision 17 of the plan.",
    "It answers Decisions 4 and 5.",
    "Fixes should 3 from the review.",
    "Fixes must 2 and could 4.",
    "Ruling 43 said so.",
    "As Findings 6 and 7 found.",
    "Mutation 12 survived.",
    "The install script's State 3 comment.",
    "Under sprint rule 13, it waits.",
    "This builds v0.4.7 K1.",
    "This builds v0.4.7's K1 fully.",
    "As planned (K1).",
    "As planned (K1, the second half).",
    "As planned (v0.3.1, E2).",
]
HONEST_LINES = [
    "Measured on an M2 Max with 32 GB.",
    "The Q8 file (Q8) loads, as does the F16 one (F16).",
    "Its word rule 1 and input rule 1 stay.",
    "The release checklist's item 7 says so.",
    "After finding 3 matches, the search stops.",
    "A random state 42 gives the same draw.",
    "It states 3 things.",
    "The user asks Question 399? in the made-up text.",
    "Gemma 4 E4B and v0.5.2 E4B load.",
    "The drivers refuse a C1 control character.",
    "The embed tier's T1 to T8 hold.",
    "The builders write the same tokenizer files.",
    "The checkpoint's weights load.",
    "The fix review reads them.",
    "It reads local/documents/notes/manifest.json.",
    "The maintainer decides; a review reads it.",
    "Only the owner of the folder can write to it.",
    "chown changed the owner of the models folder.",
    "The guides use second-level headings (H2).",
    "Since v0.5.2 H2 headings start each section.",
    "Finding 3 matches in one file was slow.",
    "A larger batch could 2x the speed.",
    "The sampler makes decision 2 of 3.",
]
PRIVATE_ROLES = [
    ("As the owner asked.", "the maintainer"),
    ("As the\nowner asked, on a wrapped line.", "the maintainer"),
    ("The main session ran it.", "the AI-assisted build"),
    ("An advisor read it.", "a review"),
]


def message(subject: str, *paragraphs: str) -> str:
    return "\n\n".join([subject, *paragraphs]) + "\n"


def found(text: str, files: tuple[str, ...] = ("docs/guides.md",)) -> list[str]:
    return cm.problems(text, list(files), AREAS)


def test_a_message_that_follows_every_rule_passes():
    text = message("Labels: a mark outside the set is made with a warning", WHY, CHECKS, TRAILER)
    assert found(text, ("src/clarity_chat/keep.py", "CHANGELOG.md")) == []


# The subject starts with an area, in 72 characters or fewer.


def test_the_areas_file_lists_one_lowercase_word_per_area():
    assert {"labels", "tests", "docs", "page", "chat", "contributing"} <= AREAS
    assert all(area.isalpha() and area.islower() for area in AREAS), sorted(AREAS)


def test_a_subject_without_an_area_is_refused():
    problems = found(message("A mark outside the set is made with a warning", WHY))
    assert any("area" in p for p in problems), problems


def test_a_subject_with_an_unknown_area_is_refused_and_the_areas_listed():
    """The refusal names the unknown word and lists every area on one line, so the writer
    needn't open the file."""
    [problem] = found(message("Colour: replies are shown in blue", WHY))
    assert "'Colour'" in problem
    assert ", ".join(sorted(AREAS)) in problem
    assert "\n" not in problem and "did you mean" not in problem


@pytest.mark.parametrize(
    ("area", "meant"), [("Test", "tests"), ("Doc", "docs"), ("Model", "models"), ("Pages", "page")]
)
def test_an_area_in_the_wrong_number_is_refused_with_the_one_meant(area, meant):
    [problem] = found(message(f"{area}: a made-up change", WHY))
    assert f"did you mean '{meant}'?" in problem


def test_a_test_commit_puts_its_area_second_and_both_are_checked():
    assert found(message("Tests, labels: a mark outside the set warns, red", WHY)) == []
    problems = found(message("Tests, colour: replies are blue, red", WHY))
    assert any("colour" in p for p in problems), problems


def test_an_area_is_read_whatever_its_case():
    assert found(message("DOCS: the guide names the area list", WHY)) == []


def test_a_subject_over_72_characters_is_refused_with_its_length():
    subject = "Docs: " + "a" * 67
    assert len(subject) == 73
    problems = found(message(subject, WHY))
    assert any("73" in p for p in problems), problems
    assert found(message(subject[:-1], WHY)) == []


def test_merge_and_revert_subjects_are_left_alone():
    long = 'Revert "Docs: the guide names the area list, and a second clause to pass 72"'
    assert found(message(long, "This reverts commit 0123456789ab.")) == []
    assert (
        found(message("Merge branch 'made-up' into sprint", ""), ("src/clarity_chat/keep.py",))
        == []
    )


# The body: a commit that changes src/ has one beyond its Checks block.


def test_a_src_commit_with_only_checks_and_a_trailer_is_refused():
    text = message("Labels: a mark warns", CHECKS, TRAILER)
    problems = found(text, ("src/clarity_chat/keep.py", "CHANGELOG.md"))
    assert any("why" in p for p in problems), problems


def test_a_src_commit_whose_only_other_line_is_no_changelog_line_is_refused():
    text = message(
        "Labels: a mark warns", "No changelog line: a rename inside one module.", CHECKS, TRAILER
    )
    problems = found(text, ("src/clarity_chat/keep.py",))
    assert any("why" in p for p in problems), problems


@pytest.mark.parametrize(
    "body",
    [
        "Before: a typo passed silently.\nAfter: the mark warns.",
        "Fixes: the reply lost a token.",
    ],
)
def test_a_why_paragraph_shaped_like_trailers_is_a_body(body):
    """Only keys joined by hyphens, as git's own trailers are (Assisted-by, Signed-off-by), make a
    paragraph a block of trailers."""
    for text in (
        message("Labels: a mark warns", body),
        message("Labels: a mark warns", body, CHECKS),
    ):
        assert found(text, ("src/clarity_chat/keep.py", "CHANGELOG.md")) == [], text


def test_a_commit_outside_src_needs_no_body():
    assert found(message("Docs: one heading reworded"), ("docs/guides.md",)) == []


# The changelog: a commit that changes src/ edits CHANGELOG.md or says why not.


def test_a_src_commit_without_a_changelog_line_is_refused():
    problems = found(message("Labels: a mark warns", WHY, TRAILER), ("src/clarity_chat/keep.py",))
    assert any("CHANGELOG.md" in p for p in problems), problems


def test_a_src_commit_that_says_why_it_has_no_changelog_line_passes():
    text = message("Labels: a mark warns", WHY, "No changelog line: a rename inside one module.")
    assert found(text, ("src/clarity_chat/keep.py",)) == []


def test_no_changelog_line_needs_a_reason():
    text = message("Labels: a mark warns", WHY, "No changelog line:")
    problems = found(text, ("src/clarity_chat/keep.py",))
    assert any("CHANGELOG.md" in p for p in problems), problems


def test_a_changelog_edit_outside_src_needs_nothing_more():
    assert found(message("Tests: a made-up case"), ("tests/test_keep.py",)) == []


# Only public references. The shapes are kept narrow, so an honest message isn't refused.


@pytest.mark.parametrize("line", PRIVATE_REFERENCES)
def test_a_private_reference_is_refused(line):
    problems = found(message("Docs: a made-up change", line))
    assert problems, line


@pytest.mark.parametrize("line", HONEST_LINES)
def test_an_honest_line_that_looks_like_a_label_passes(line):
    assert found(message("Docs: a made-up change", line)) == []


def test_the_docs_and_readme_have_no_label_or_role_word_shape():
    """The shapes are tried on the public prose, which a test already keeps free of labels: a
    hit here is a shape that would refuse an honest message."""
    paths = [
        "README.md",
        "CONTRIBUTING.md",
        "ROADMAP.md",
        "CHANGELOG.md",
        *(str(p.relative_to(REPO)) for p in sorted((REPO / "docs").rglob("*.md"))),
    ]
    hits = {path: cm.label_problems((REPO / path).read_text(encoding="utf-8")) for path in paths}
    assert {path: shapes for path, shapes in hits.items() if shapes} == {}


# Public words for private roles.


@pytest.mark.parametrize(("line", "public"), PRIVATE_ROLES)
def test_a_private_role_word_is_refused_with_the_public_one(line, public):
    problems = found(message("Docs: a made-up change", line))
    assert any(public in p for p in problems), problems


# Each refusal ordinary prose can trip, and the rewording its hint gives, which passes.
REWORDS = {
    "a numbered entry": "'decision 2 of 3'",
    "a release plan's item code": "'A4 paper'",
    "a private role word: 'the owner'": "'the folder's owner'",
}


@pytest.mark.parametrize("line", PRIVATE_REFERENCES + [line for line, _ in PRIVATE_ROLES])
def test_only_a_refusal_ordinary_prose_can_trip_says_how_to_reword_it(line):
    """A role word or a label shape that ordinary prose can take gets an example that fits it;
    a path or a role word prose doesn't take gets no hint."""
    problems = found(message("Docs: a made-up change", line))
    assert problems
    for problem in problems:
        fits = [example for shape, example in REWORDS.items() if problem.startswith(shape)]
        if fits:
            assert problem.endswith(f"for example {fits[0]}."), problem
        else:
            assert "ordinary prose" not in problem, problem


@pytest.mark.parametrize("example", sorted(set(REWORDS.values())))
def test_each_rewording_a_hint_gives_passes(example):
    assert found(message("Docs: a made-up change", f"It reads {example.strip("'")}.")) == []


# The trailers: Assisted-by names a model; no AI co-author; no session link.


@pytest.mark.parametrize("line", ["Assisted-by: Claude Code", "Assisted-By: Claude Code"])
def test_an_assisted_by_trailer_without_a_model_is_refused(line):
    """In any case of its key, since git reads a trailer's key without regard to case."""
    problems = found(message("Docs: a made-up change", line))
    assert any("Assisted-by" in p for p in problems), problems


@pytest.mark.parametrize(
    "line",
    [
        "Assisted-by: Claude Code:claude-opus-5-5",
        "Assisted-by: llama.cpp:Qwen3-Coder-30B-A3B",
        "Assisted-by: Ollama:qwen2.5-coder:32b",
    ],
)
def test_an_assisted_by_trailer_may_name_a_local_models_id(line):
    assert found(message("Docs: a made-up change", line)) == []


def test_an_ai_tool_as_co_author_is_refused():
    for line in (
        "Co-authored-by: Claude <noreply@anthropic.com>",
        "Co-Authored-By: Copilot <x@example.com>",
    ):
        problems = found(message("Docs: a made-up change", line))
        assert any("co-author" in p for p in problems), (line, problems)


def test_a_person_named_like_a_tool_may_co_author():
    assert (
        found(message("Docs: a made-up change", "Co-authored-by: Claude Smith <cs@example.com>"))
        == []
    )


def test_a_session_link_is_refused():
    problems = found(
        message("Docs: a made-up change", "Claude-Session: https://claude.ai/code/made-up")
    )
    assert any("session" in p.lower() for p in problems), problems


# What git hands the hook: its comment lines, and everything below the scissors line, are dropped.


def test_git_s_comment_lines_and_the_diff_below_the_scissors_are_not_read():
    text = (
        "Docs: a made-up change\n\n"
        f"# Please enter the commit message. {PRIVATE_ROLES[0][0]}\n"
        "# ------------------------ >8 ------------------------\n"
        f"diff --git a/{NOTES_PATH} b/{NOTES_PATH}\n"
    )
    assert cm.cleaned(text).strip() == "Docs: a made-up change"


@pytest.mark.parametrize(
    "text",
    [
        "   \nDocs: a made-up change\n",
        "Docs: " + "a" * 66 + " \n",
    ],
)
def test_trailing_spaces_and_a_blank_first_line_are_dropped_as_git_drops_them(text):
    assert found(cm.cleaned(text)) == []


def test_an_indented_comment_in_the_areas_file_is_not_an_area(tmp_path):
    path = tmp_path / "areas.txt"
    path.write_text("  # a made-up comment\nlabels  marks and label sets\n", encoding="utf-8")
    assert cm.read_areas(path) == {"labels"}


def test_the_checker_runs_on_the_python_macos_ships():
    """The hook runs it with the system's python3, which is 3.9 on a Mac without another one."""
    source = (REPO / "scripts" / "commit_message.py").read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 9))
    assert "tomllib" not in source and "clarity_chat" not in source


# Which commits CI checks: those after the one that added the checker, in the pushed range.

ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Made Up",
    "GIT_AUTHOR_EMAIL": "made-up@example.com",
    "GIT_COMMITTER_NAME": "Made Up",
    "GIT_COMMITTER_EMAIL": "made-up@example.com",
}


def git(repo: Path, *args: str, stdin: str | None = None) -> str:
    out = subprocess.run(
        ["git", *args], cwd=repo, input=stdin, capture_output=True, text=True, env=ENV, check=True
    )
    return out.stdout.strip()


def commit(repo: Path, text: str, files: dict[str, str], parents: tuple[str, ...] = ()) -> str:
    """A commit made with git's plumbing, which runs no hook, on top of PARENTS."""
    for path, content in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(content, encoding="utf-8")
        git(repo, "add", path)
    tree = git(repo, "write-tree")
    flags = [flag for parent in parents for flag in ("-p", parent)]
    return git(repo, "commit-tree", tree, *flags, stdin=text)


@pytest.fixture
def history(tmp_path: Path) -> dict[str, str]:
    """old (no area, before the checker) -> adopt (adds it, no area either) -> good -> bad, with
    a side branch from old that a merge brings in after bad."""
    repo = tmp_path
    git(repo, "init", "-q", "-b", "main")
    old = commit(repo, "an old subject with no area\n", {"src/a.py": "1\n"})
    git(repo, "update-ref", "refs/heads/main", old)
    adopt = commit(repo, "adopt the checker\n", {cm.CHECKER: "# made-up\n"}, (old,))
    good = commit(repo, message("Docs: a made-up change"), {"docs/a.md": "a\n"}, (adopt,))
    bad = commit(repo, message("no area here"), {"docs/b.md": "b\n"}, (good,))
    git(repo, "read-tree", old)
    side = commit(repo, "a side commit from before, with no area\n", {"docs/c.md": "c\n"}, (old,))
    git(repo, "read-tree", bad)
    merged = commit(repo, "Merge a made-up side branch\n", {"docs/c.md": "c\n"}, (bad, side))
    return {
        "repo": str(repo),
        "old": old,
        "adopt": adopt,
        "good": good,
        "bad": bad,
        "side": side,
        "merged": merged,
    }


def test_ci_checks_only_the_commits_after_the_checker_was_added(history):
    repo = Path(history["repo"])
    checked = cm.commits_to_check(history["old"], history["merged"], "main", repo)
    assert checked == [history["good"], history["bad"]]


def test_a_range_that_starts_after_the_checker_checks_only_its_own_commits(history):
    repo = Path(history["repo"])
    assert cm.commits_to_check(history["good"], history["merged"], "main", repo) == [history["bad"]]


@pytest.mark.parametrize("base", ["0" * 40, "1" * 40])
def test_a_first_push_or_an_unknown_base_checks_what_the_default_branch_lacks(history, base):
    repo = Path(history["repo"])
    assert cm.commits_to_check(base, history["merged"], "main", repo) == [
        history["good"],
        history["bad"],
    ]


def test_a_range_from_before_the_checker_checks_nothing_and_says_so(history, capsys):
    repo = Path(history["repo"])
    assert cm.commits_to_check(history["old"], history["side"], "main", repo) == []
    out = capsys.readouterr().out
    assert "no commit that added scripts/commit_message.py" in out and out.count("\n") == 1, out


@pytest.mark.parametrize("base", ["0" * 40, "1" * 40])
def test_a_forced_push_to_the_default_branch_checks_every_commit_since_the_checker(history, base):
    """The default branch then already holds HEAD, so what it lacks is nothing."""
    repo = Path(history["repo"])
    git(repo, "update-ref", "refs/heads/main", history["merged"])
    assert cm.commits_to_check(base, history["merged"], "main", repo) == [
        history["good"],
        history["bad"],
    ]


def test_ci_says_how_many_commits_it_checked_when_all_pass(history, monkeypatch, capsys):
    monkeypatch.chdir(history["repo"])
    assert cm.main(["--range", history["old"], history["good"], "--new-branch-base", "main"]) == 0
    assert "1 commit(s) checked" in capsys.readouterr().out


def test_ci_prints_a_refused_subject_escaped(history, monkeypatch, capsys):
    """A subject could carry a terminal escape, or text the runner reads as a command."""
    repo = Path(history["repo"])
    odd = commit(repo, "no area \x1b[31m here\n", {"docs/a.md": "b\n"}, (history["good"],))
    monkeypatch.chdir(repo)
    assert cm.main(["--range", history["good"], odd, "--new-branch-base", "main"]) == 1
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\\x1b[31m" in out, out


def test_ci_reports_each_refused_commit_and_fails(history, monkeypatch, capsys):
    monkeypatch.chdir(history["repo"])
    status = cm.main(["--range", history["old"], history["merged"], "--new-branch-base", "main"])
    out = capsys.readouterr().out
    assert status == 1
    assert history["bad"][:12] in out and "no area here" in out
    assert history["good"][:12] not in out and history["old"][:12] not in out


def test_the_hook_reads_the_staged_files(tmp_path, monkeypatch, capsys):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("1\n", encoding="utf-8")
    git(tmp_path, "add", "src/a.py")
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(message("Labels: a mark warns", WHY), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert cm.main([str(path)]) == 1
    assert "CHANGELOG.md" in capsys.readouterr().err
    (tmp_path / "CHANGELOG.md").write_text("- a line\n", encoding="utf-8")
    git(tmp_path, "add", "CHANGELOG.md")
    assert cm.main([str(path)]) == 0


# The CI job: it checks each commit a push or a pull request adds, with the whole history fetched.


def ci_job() -> str:
    workflow = (REPO / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert "\n  commit-messages:\n" in workflow
    return workflow.split("\n  commit-messages:\n", 1)[1].split("\n\n  ", 1)[0]


def test_the_ci_job_fetches_the_history_and_skips_tags():
    job = ci_job()
    assert "fetch-depth: 0" in job
    assert "if: ${{ !startsWith(github.ref, 'refs/tags/') }}" in job
    # A pull request's own range, or a push's; the values go in by env, not into the script.
    assert (
        "BASE: ${{ github.event_name == 'pull_request' && github.event.pull_request.base.sha "
        "|| github.event.before }}"
    ) in job
    assert "HEAD: ${{ github.event.pull_request.head.sha || github.sha }}" in job
    assert "DEFAULT_BRANCH: ${{ github.event.repository.default_branch }}" in job


@pytest.mark.parametrize("base", ["old", "zeros"])
def test_the_ci_jobs_command_refuses_the_bad_commit(history, base):
    """The job's own run line, in a made-up repository: from a push's base, and from a first
    push's base of zeros, which falls back to what the default branch lacks."""
    repo = Path(history["repo"])
    for name in (cm.CHECKER, "scripts/commit_areas.txt"):
        (repo / name).write_text((REPO / name).read_text(encoding="utf-8"), encoding="utf-8")
    git(repo, "update-ref", "refs/remotes/origin/main", history["old"])
    [line] = [row for row in ci_job().splitlines() if row.strip().startswith("run: python3")]
    env = {
        **ENV,
        "BASE": history["old"] if base == "old" else "0" * 40,
        "HEAD": history["merged"],
        "DEFAULT_BRANCH": "main",
    }
    run = subprocess.run(
        ["sh", "-c", line.strip().removeprefix("run: ")],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
    )
    assert run.returncode == 1, run.stdout + run.stderr
    assert history["bad"][:12] in run.stdout and history["good"][:12] not in run.stdout


# The tracked commit-msg hook: it runs the checker on the message, and nothing else.

HOOK = REPO / "scripts" / "hooks" / "commit-msg"


def install_line() -> str:
    """The hook's install line, as CONTRIBUTING.md gives it."""
    text = (REPO / "CONTRIBUTING.md").read_text(encoding="utf-8")
    [line] = [row for row in text.splitlines() if row.startswith("cp scripts/hooks/commit-msg ")]
    return line


def hooked_repo(tmp_path: Path, checker: bool = True) -> Path:
    """A made-up repository with the hook installed as CONTRIBUTING.md says, and a staged file."""
    assert HOOK.is_file(), "scripts/hooks/commit-msg"
    tmp_path.mkdir(parents=True, exist_ok=True)
    git(tmp_path, "init", "-q", "-b", "main")
    names = ["scripts/hooks/commit-msg"]
    if checker:
        names += [cm.CHECKER, "scripts/commit_areas.txt"]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((REPO / name).read_bytes())
    (tmp_path / "scripts/hooks/commit-msg").chmod(0o755)
    subprocess.run(["sh", "-c", install_line()], cwd=tmp_path, check=True, env=ENV)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("a\n", encoding="utf-8")
    git(tmp_path, "add", "docs/a.md")
    return tmp_path


def git_commit(repo: Path, text: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "commit", "-q", "-m", text], cwd=repo, capture_output=True, text=True, env=ENV
    )


def test_the_hook_refuses_a_message_that_breaks_a_rule(tmp_path):
    repo = hooked_repo(tmp_path)
    done = git_commit(repo, "a made-up change with no area")
    assert done.returncode == 1
    assert "commit-msg: the subject starts with an area" in done.stderr
    assert git(repo, "rev-list", "--all") == ""


def test_the_hook_lets_a_good_message_through(tmp_path):
    repo = hooked_repo(tmp_path)
    done = git_commit(repo, message("Docs: a made-up change", TRAILER))
    assert done.returncode == 0, done.stderr
    assert git(repo, "log", "-1", "--format=%s") == "Docs: a made-up change"


def amend(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "commit", "-q", "--amend", *args], cwd=repo, capture_output=True, text=True, env=ENV
    )


def test_the_hook_reads_an_amend_as_the_whole_commit(tmp_path):
    """An amend that changes src/ again stages only src/, but the commit it makes still holds
    its changelog line, so it isn't refused. The commit before it holds a changelog too, so the
    hook must read the amend from that commit, not from an empty tree."""
    repo = hooked_repo(tmp_path)
    (repo / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
    git(repo, "add", "CHANGELOG.md")
    first = git_commit(repo, message("Docs: a made-up change"))
    assert first.returncode == 0, first.stderr
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("1\n", encoding="utf-8")
    (repo / "CHANGELOG.md").write_text("- a made-up line\n", encoding="utf-8")
    git(repo, "add", "src/a.py", "CHANGELOG.md")
    done = git_commit(repo, message("Labels: a mark warns", WHY))
    assert done.returncode == 0, done.stderr
    (repo / "src" / "a.py").write_text("2\n", encoding="utf-8")
    git(repo, "add", "src/a.py")
    done = amend(repo, "--no-edit")
    assert done.returncode == 0, done.stderr
    # A new commit with its own subject is still held to the changelog rule.
    (repo / "src" / "a.py").write_text("3\n", encoding="utf-8")
    git(repo, "add", "src/a.py")
    done = git_commit(repo, message("Labels: a second change", WHY))
    assert done.returncode == 1 and "CHANGELOG.md" in done.stderr
    # An amend that drops the reason for no changelog line is refused: the changelog is in the
    # commit before, not in the one the amend makes.
    (repo / "src" / "b.py").write_text("1\n", encoding="utf-8")
    git(repo, "add", "src/b.py")
    reason = "No changelog line: a made-up reason."
    done = git_commit(repo, message("Labels: a third change", WHY, reason))
    assert done.returncode == 0, done.stderr
    (repo / "src" / "b.py").write_text("2\n", encoding="utf-8")
    git(repo, "add", "src/b.py")
    done = amend(repo, "-m", message("Labels: a third change", WHY))
    assert done.returncode == 1 and "CHANGELOG.md" in done.stderr, done.stderr


def test_the_hooks_second_read_of_a_reused_subject_adds_no_refusal(tmp_path):
    """A commit that reuses HEAD's subject is read again in whole, as an amend; that read may
    drop a refusal but never add one."""
    repo = hooked_repo(tmp_path)
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("1\n", encoding="utf-8")
    (repo / "CHANGELOG.md").write_text("- a line\n", encoding="utf-8")
    git(repo, "add", "src/a.py", "CHANGELOG.md")
    first = git_commit(repo, message("Labels: a mark warns", WHY, TRAILER))
    assert first.returncode == 0, first.stderr
    (repo / "docs" / "b.md").write_text("b\n", encoding="utf-8")
    git(repo, "add", "docs/b.md")
    done = git_commit(repo, message("Labels: a mark warns", "Assisted-by: Claude Code"))
    assert done.returncode == 1 and "names no model" in done.stderr, done.stderr
    assert "src/" not in done.stderr, done.stderr


@pytest.mark.parametrize("kind", ["fixup", "squash", "amend"])
def test_the_hook_lets_a_fixup_through(tmp_path, kind):
    """git commit --fixup and --squash write their own subjects, to be squashed before a push."""
    repo = hooked_repo(tmp_path)
    done = git_commit(repo, f"{kind}! Docs: a made-up change")
    assert done.returncode == 0, done.stderr


def test_the_hook_runs_the_checker_isolated_from_files_beside_it(tmp_path):
    """Python puts a script's folder first on its import path, so a scripts/argparse.py would run
    in place of the standard library's, unless the hook runs Python in isolated mode."""
    repo = hooked_repo(tmp_path)
    (repo / "scripts" / "argparse.py").write_text(
        'raise SystemExit("a made-up module ran")\n', encoding="utf-8"
    )
    done = git_commit(repo, message("Docs: a made-up change", TRAILER))
    assert done.returncode == 0, done.stderr


def test_the_hook_reads_a_message_that_isnt_utf_8(tmp_path):
    """git itself takes such a message, so the checker reads it as public_leaks.py does, with
    each bad byte replaced, rather than ending in a traceback."""
    repo = hooked_repo(tmp_path)
    path = repo / "message.txt"
    path.write_bytes(b"Docs: a caf\xe9 made-up change\n")
    run = subprocess.run(
        ["python3", "-I", cm.CHECKER, str(path)], cwd=repo, capture_output=True, text=True, env=ENV
    )
    assert (run.returncode, run.stderr) == (0, "")


def test_ci_reads_a_stored_line_that_starts_with_a_hash(history, monkeypatch, capsys):
    """git keeps a # line in a message given with -m or -F, so CI checks the stored message
    whole."""
    repo = Path(history["repo"])
    hashed = commit(
        repo,
        message("Docs: a made-up change", f"#12 was it. {PRIVATE_ROLES[0][0]}"),
        {"docs/a.md": "b\n"},
        (history["good"],),
    )
    monkeypatch.chdir(repo)
    assert cm.main(["--range", history["good"], hashed, "--new-branch-base", "main"]) == 1
    assert "the maintainer" in capsys.readouterr().out


def test_ci_refuses_a_fixup_that_wasnt_squashed(history, monkeypatch, capsys):
    repo = Path(history["repo"])
    fixup = commit(
        repo, "fixup! Docs: a made-up change\n", {"docs/a.md": "b\n"}, (history["good"],)
    )
    monkeypatch.chdir(repo)
    assert cm.main(["--range", history["good"], fixup, "--new-branch-base", "main"]) == 1
    out = capsys.readouterr().out
    assert "  - a fixup! commit: squash it into its commit before you push.\n" in out
    assert "area" not in out


def test_the_hook_in_a_checkout_without_the_checker_says_so_and_lets_the_commit_through(tmp_path):
    repo = hooked_repo(tmp_path, checker=False)
    done = git_commit(repo, "a made-up change with no area")
    assert done.returncode == 0
    assert "scripts/commit_message.py isn't in this checkout" in done.stderr


def test_the_hook_is_executable_and_contributing_gives_its_install_line():
    assert os.access(HOOK, os.X_OK)
    assert f"#   {install_line()}\n" in HOOK.read_text(encoding="utf-8")


def test_the_install_line_makes_a_hook_already_there_executable(tmp_path):
    """cp keeps the mode of a file it overwrites, and git skips a hook that isn't executable."""
    git(tmp_path, "init", "-q", "-b", "main")
    old = Path(git(tmp_path, "rev-parse", "--git-path", "hooks/commit-msg"))
    old = old if old.is_absolute() else tmp_path / old
    old.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    old.chmod(0o644)
    (tmp_path / "scripts" / "hooks").mkdir(parents=True)
    (tmp_path / "scripts/hooks/commit-msg").write_bytes(HOOK.read_bytes())
    subprocess.run(["sh", "-c", install_line()], cwd=tmp_path, check=True, env=ENV)
    assert old.read_bytes() == HOOK.read_bytes() and os.access(old, os.X_OK)


def test_the_install_line_works_in_a_worktree(tmp_path):
    """In a worktree .git is a file, not a folder, so the line asks git where its hooks go."""
    main = hooked_repo(tmp_path / "main")
    git(main, "add", "scripts")
    git(main, "commit", "-q", "-m", "Docs: a made-up change")
    git(main, "worktree", "add", "-q", str(tmp_path / "tree"))
    tree = tmp_path / "tree"
    install = subprocess.run(
        ["sh", "-c", install_line()], cwd=tree, capture_output=True, text=True, env=ENV
    )
    assert install.returncode == 0, install.stderr
    (tree / "docs" / "b.md").write_text("b\n", encoding="utf-8")
    git(tree, "add", "docs/b.md")
    done = git_commit(tree, "a made-up change with no area")
    assert done.returncode == 1 and "commit-msg: the subject starts with an area" in done.stderr


# Dependabot's pull requests: their subjects start with an area, so CI passes them.


def test_each_dependabot_update_prefixes_its_subjects_with_an_area():
    config = (REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    entries = config.split("\n  - package-ecosystem:")[1:]
    assert len(entries) == 2
    for entry in entries:
        prefix = re.search(r'\n    commit-message:\n      prefix: "([^"]+)"\n', entry)
        assert prefix, entry
        assert prefix.group(1).lower() in AREAS
        # Dependabot's docs: it adds a colon after a prefix that ends with a letter, a number, or
        # a closing parenthesis or bracket. Only the length is then over.
        assert re.search(r"[A-Za-z0-9)\]]$", prefix.group(1))
        subject = f"{prefix.group(1)}: {DEPENDABOT_SUBJECT}"
        assert all("characters" in p for p in cm.subject_problems(subject, AREAS))


DEPENDABOT_SUBJECT = "Bump actions/checkout from 5.1.0 to 7.0.1 in the actions group"


def bot_commit(repo: Path, author: str, subject: str, parent: str) -> str:
    """A commit by AUTHOR, as Dependabot's are, made with plumbing."""
    (repo / "uv.lock").write_text(subject + "\n", encoding="utf-8")
    git(repo, "add", "uv.lock")
    tree = git(repo, "write-tree")
    env = {**ENV, "GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": "made-up@example.com"}
    return subprocess.run(
        ["git", "commit-tree", tree, "-p", parent],
        cwd=repo,
        input=subject + "\n",
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout.strip()


@pytest.mark.parametrize(
    ("author", "subject", "refused"),
    [
        ("dependabot[bot]", f"Dependencies: {DEPENDABOT_SUBJECT}", None),
        ("Made Up", f"Dependencies: {DEPENDABOT_SUBJECT}", "characters"),
        ("dependabot", f"Dependencies: {DEPENDABOT_SUBJECT}", "characters"),
        ("dependabot[bot]", DEPENDABOT_SUBJECT, None),
        ("Made Up", DEPENDABOT_SUBJECT, "area"),
        (
            "dependabot[bot]",
            f"Dependencies: {DEPENDABOT_SUBJECT}, see {NOTES_PATH}",
            "notes folder",
        ),
    ],
)
def test_ci_skips_the_subject_rules_for_dependabot(
    history, monkeypatch, capsys, author, subject, refused
):
    """Dependabot writes its own subjects: a long one can't be shortened, and a grouped pull
    request's title, which a squash merge makes the subject, may lack the prefix dependabot.yml
    gives. Every other rule still holds."""
    repo = Path(history["repo"])
    bump = bot_commit(repo, author, subject, history["good"])
    monkeypatch.chdir(repo)
    status = cm.main(["--range", history["good"], bump, "--new-branch-base", "main"])
    out = capsys.readouterr().out
    if refused is None:
        assert status == 0, out
    else:
        assert status == 1 and refused in out, out


def test_the_tracked_claude_code_settings_write_no_credit():
    """Claude Code reads .claude/settings.json in a contributor's checkout and in a cloud
    session. Left unset, attribution writes its co-author line on commits and its "Generated
    with" line on pull requests, and a cloud session adds its session trailer and link. The
    empty strings and sessionUrl turn each off. `false` would too, but versions before 2.1.281
    reject it and skip the whole file, its deny rules included."""
    settings = json.loads((REPO / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert settings.get("attribution") == {"commit": "", "pr": "", "sessionUrl": False}
    assert "Read(/logs/**)" in settings["permissions"]["deny"]
