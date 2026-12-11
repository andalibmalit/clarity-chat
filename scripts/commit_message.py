"""Check commit messages against CONTRIBUTING.md's rules (Commit messages).

    python3 scripts/commit_message.py MESSAGE_FILE
    python3 scripts/commit_message.py --range BASE HEAD --new-branch-base REF

With a file, as the commit-msg hook runs it, it checks that message against the files staged
for the commit. With --range, as CI runs it, it checks each commit HEAD has that BASE lacks,
other than merges. A BASE of all zeros (a branch's first push) or one this clone lacks (after a
force push) is replaced by REF, the default branch. Either way, only commits made after the one
that added this file are checked, so the history from before the rules isn't refused.

It checks what a script can: the subject's area and length; a body beyond the Checks block, and
a changelog line or the reason for none, when a commit changes src/; references and role words
that only a private plan uses, by their shape; and the trailers. Whether the body says why is
left to a reviewer. It prints each problem and exits 1, or exits 0.

It uses only Python's standard library and runs on Python 3.9, the python3 macOS ships.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

CHECKER = "scripts/commit_message.py"
AREAS_FILE = Path(__file__).with_name("commit_areas.txt")
RULES = "CONTRIBUTING.md's Commit messages section has the rules."
MAX_SUBJECT = 72

# git writes these lines into the message file for the writer; they aren't part of the message.
SCISSORS = "# ------------------------ >8 ------------------------"

# A reference to a private plan, by shapes that real prose rarely takes. Each was tried on the
# docs, the README and the last 300 messages, and a shape that hit an honest line was left out:
# a checklist's numbered item, a search's numbered rule, a blind test's numbered question,
# "finding" before a count, a Mac's chip, a quantization or a heading level in brackets, a
# modal verb before a multiple, as in "twice as fast" written with a digit and an x, and a count
# of a number, "the second of three" in digits. Missing a label is better than refusing an
# honest message.
CODE = r"(?![QFLMH][0-9])[A-Z][0-9]{1,2}[a-z]?\b"  # not Q8, F16, L2, M2 or H2
NOT_A_COUNT = r"(?!\s+of\s+[0-9])"  # a number followed by "of" and a number counts
# A shape ordinary prose can take gets a hint: a rewording that fits it and passes.
NUMBERED = ("a numbered entry from a plan or a review", "'decision 2 of 3'")
ITEM_CODE = ("a release plan's item code", "'A4 paper'")
REFERENCES = [
    (r"(?:^|[\s(`'\"])notes/", ("a path into a private notes folder", "")),
    (r"(?i:\b(?:decisions?|rulings?|mutations?)\s+#?[0-9]+[a-z]?\b)" + NOT_A_COUNT, NUMBERED),
    (r"(?i:\b(?:musts?|shoulds?|coulds?)\s+#?[0-9]+\b)" + NOT_A_COUNT, NUMBERED),
    (r"\b(?:States?|Findings)\s+#?[0-9]+[a-z]?\b" + NOT_A_COUNT, NUMBERED),
    (r"(?i:\bsprint\s+rules?\s+[0-9]+)", NUMBERED),
    (r"\bv[0-9]+\.[0-9]+\.[0-9]+(?:'s)?,?\s+" + CODE, ITEM_CODE),
    (r"\(" + CODE + r"(?:[,;:]\s[^)]*)?\)", ITEM_CODE),
]
# A private role word, the public words to use instead, and a hint where prose can trip it.
ROLES = [
    # Not a file's or a folder's owner.
    (r"(?i:\bthe\s+owner\b(?!\s+of\b))", "the maintainer", "'the folder's owner'"),
    (r"(?i:\bmain\s+session\b)", "the AI-assisted build", ""),
    (r"(?i:\badvisors?\b)", "a review", ""),
]
# An AI tool as a co-author: Anthropic's no-reply address, or a tool's name as the value's first
# word. A person named Claude, or one at a company's address, isn't matched.
TOOLS = "claude code|codex|chatgpt|gemini|copilot|cursor|opencode|aider|antigravity"
CO_AUTHOR = re.compile(
    rf"(?im)^co-authored-by:\s*(?:(?:{TOOLS})(?:[^a-z]|$)|.*<noreply@anthropic\.com>)"
)
SESSION_LINK = re.compile(r"(?im)^claude-session:\s*https?://claude\.ai/")
# Git reads a trailer's key in any case. A model's ID may hold capitals, a colon or an
# underscore, as local models' IDs do: "llama.cpp:Qwen3-Coder-30B-A3B", "Ollama:qwen2.5-coder:32b".
ASSISTED_BY = re.compile(r"(?im)^Assisted-by:.*$")
ASSISTED_BY_FORM = re.compile(r"(?i:Assisted-by): [^:]+:\S+")
NO_CHANGELOG = re.compile(r"(?m)^No changelog line:[ \t]*\S")
# A trailer's key joins words with hyphens, as git's own do (Assisted-by, Signed-off-by), so a
# why paragraph of "Before: ..." and "After: ..." lines isn't taken for trailers.
TRAILER = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)+: \S")


# The author name Dependabot's commits carry.
DEPENDABOT = "dependabot[bot]"


def read_areas(path: Path = AREAS_FILE) -> set[str]:
    """The areas: the first word of each line that isn't blank or a comment."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.split()[0] for line in lines if line.strip() and not line.lstrip().startswith("#")}


def cleaned(text: str) -> str:
    """The message as git will store it: without the comment lines git adds, the diff that
    `git commit -v` shows below its scissors line, or trailing spaces.

    Only the hook's message file is cleaned. The hook can't tell a comment line git added from
    a "#" line given with -m or -F, which git keeps, so it drops both. CI reads the stored
    message, so it checks every line of it, a "#" line included."""
    kept = []
    for line in text.splitlines():
        if line == SCISSORS:
            break
        if not line.startswith("#"):
            kept.append(line.rstrip())
    return "\n".join(kept).strip("\n") + "\n"


def label_problems(text: str) -> list[str]:
    """Each private reference or role word the text holds, found by its shape."""
    found = []
    for pattern, (what, example) in REFERENCES:
        for match in re.finditer(pattern, text):
            said = f"{what}: {match.group(0).strip()!r}. Use only public references."
            found.append(said + reword(example))
    for pattern, public, example in ROLES:
        for match in re.finditer(pattern, text):
            word = " ".join(match.group(0).split())
            found.append(f"a private role word: {word!r}. Say {public!r}." + reword(example))
    return found


def reword(example: str) -> str:
    """The hint for a refusal ordinary prose can trip, or nothing."""
    return f" If this is ordinary prose, reword it, for example {example}." if example else ""


def body_paragraphs(lines: Sequence[str]) -> list[str]:
    """The body's paragraphs that say something: not the Checks block, the No changelog line,
    or the trailers that end a message."""
    paragraphs = []
    for paragraph in "\n".join(lines).split("\n\n"):
        rows = [row for row in paragraph.splitlines() if row.strip()]
        rows = [row for row in rows if not row.startswith("No changelog line:")]
        if rows and not rows[0].startswith("Checks:"):
            paragraphs.append(rows)
    if paragraphs and all(TRAILER.match(row) for row in paragraphs[-1]):
        paragraphs.pop()
    return ["\n".join(rows) for rows in paragraphs]


def subject_problems(subject: str, areas: set[str]) -> list[str]:
    """The subject: an area, or several joined by ", ", then a colon and the change, in 72
    characters at most."""
    found = []
    if len(subject) > MAX_SUBJECT:
        found.append(
            f"the subject is {len(subject)} characters; keep it to {MAX_SUBJECT} or fewer."
        )
    listed = f"The areas are: {', '.join(sorted(areas))}."
    head, colon, change = subject.partition(": ")
    if not colon or not change.strip():
        found.append(
            "the subject starts with an area, then a colon: 'Labels: a mark outside the set "
            f"warns'. {listed}"
        )
        return found
    for area in head.split(", "):
        word = area.strip().lower()
        if word in areas:
            continue
        # The same word in the other number: "Test" for tests, "Pages" for page.
        meant = [other for other in (word + "s", word[:-1]) if other in areas and word]
        hint = f": did you mean {meant[0]!r}?" if meant else "."
        found.append(
            f"the subject's area {area!r} isn't one of the areas{hint} {listed} Use one of "
            "those, or propose a new one in your pull request."
        )
    return found


def problems(
    message: str,
    files: Sequence[str],
    areas: set[str],
    pushed: bool = False,
    author: str = "",
) -> list[str]:
    """Each rule the message breaks, for a commit by AUTHOR that changes FILES. PUSHED is CI's
    check of a pushed commit, rather than the hook's of one being made."""
    lines = message.strip("\n").splitlines()
    if not lines:
        return []  # git refuses an empty message itself
    subject = lines[0]
    found = []
    # git commit --fixup and --squash write their own subjects, for a rebase to squash before
    # the push; CI refuses one that was pushed.
    fixup = re.match(r"(fixup|squash|amend)! ", subject)
    if fixup and pushed:
        found.append(
            f"a {fixup.group(0).strip()} commit: squash it into its commit before you push."
        )
    # Merges and reverts write their own subjects, from other commits.
    own_subject = not fixup and not subject.startswith(("Merge ", "Revert "))
    # Dependabot writes its own subjects: versions and all, so a long one can't be shortened,
    # and a grouped pull request's title, which a squash merge makes the subject, may lack the
    # prefix dependabot.yml gives.
    if own_subject and author != DEPENDABOT:
        found += subject_problems(subject, areas)
    if own_subject and any(path.startswith("src/") for path in files):
        if not body_paragraphs(lines[1:]):
            found.append(
                "a commit that changes src/ says why in its body, beyond the Checks block."
            )
        if "CHANGELOG.md" not in files and not NO_CHANGELOG.search(message):
            found.append(
                "a commit that changes src/ edits its line in CHANGELOG.md, or carries a line "
                "'No changelog line: REASON'."
            )
    found += label_problems(message)
    if CO_AUTHOR.search(message):
        found.append(
            "the message credits an AI tool as a co-author. Remove the Co-authored-by line; "
            "the Assisted-by trailer discloses the tool."
        )
    if SESSION_LINK.search(message):
        found.append("the message carries a Claude-Session link. Remove that line.")
    for line in ASSISTED_BY.findall(message):
        if not ASSISTED_BY_FORM.fullmatch(line.rstrip()):
            found.append(
                f"{line.strip()!r} names no model: write 'Assisted-by: TOOL:MODEL', such as "
                "'Assisted-by: Claude Code:claude-opus-5-5'."
            )
    return found


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, encoding="utf-8", check=True
    ).stdout


def exists(repo: Path, commit: str) -> bool:
    probe = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, capture_output=True
    )
    return probe.returncode == 0


def is_ancestor(repo: Path, commit: str, of: str) -> bool:
    probe = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, of], cwd=repo, capture_output=True
    )
    return probe.returncode == 0


def adopting_commit(repo: Path, head: str) -> str | None:
    """The commit that added this checker, in HEAD's history, or None if HEAD has none."""
    added = git(repo, "log", "--diff-filter=A", "--format=%H", head, "--", CHECKER).split()
    return added[-1] if added else None


def commits_to_check(base: str, head: str, new_branch_base: str, repo: Path) -> list[str]:
    """The commits CI checks, oldest first: those HEAD has and BASE lacks, other than merges,
    made after the checker was added."""
    adopt = adopting_commit(repo, head)
    if adopt is None:
        print(
            f"commit_message: {head[:12]}'s history has no commit that added {CHECKER}, so "
            "none of its commits is held to the rules."
        )
        return []
    if set(base) == {"0"} or not exists(repo, base):
        if not exists(repo, new_branch_base):
            raise SystemExit(f"commit_message: {new_branch_base} isn't a commit here.")
        if is_ancestor(repo, head, new_branch_base):
            # A forced push to the default branch: it already holds HEAD, so it lacks nothing.
            print(
                f"commit_message: no commit {base[:12]} here, and {new_branch_base} holds "
                f"{head[:12]}; checking every commit since the checker was added."
            )
            base = adopt
        else:
            print(
                f"commit_message: no commit {base[:12]} here; checking what {new_branch_base} "
                "lacks."
            )
            base = new_branch_base
    after = set(git(repo, "rev-list", "--ancestry-path", f"{adopt}..{head}").split())
    pushed = git(repo, "rev-list", "--no-merges", "--reverse", head, f"^{base}").split()
    return [commit for commit in pushed if commit in after]


def check_range(base: str, head: str, new_branch_base: str) -> int:
    repo = Path.cwd()
    areas = read_areas()
    failed = 0
    commits = commits_to_check(base, head, new_branch_base, repo)
    for commit in commits:
        message = git(repo, "log", "-1", "--format=%B", commit)
        author = git(repo, "log", "-1", "--format=%an", commit).strip()
        files = git(repo, "diff-tree", "-z", "--no-commit-id", "--name-only", "-r", commit)
        found = problems(message, files.split("\0")[:-1], areas, pushed=True, author=author)
        if found:
            failed += 1
            # repr, so a subject's terminal escape or runner command is printed, not acted on.
            print(f"{commit[:12]} {message.splitlines()[0]!r}")
            for problem in found:
                print(f"  - {problem}")
    if failed:
        print(f"{failed} commit(s) break the rules. {RULES}")
    else:
        print(f"commit_message: {len(commits)} commit(s) checked; each follows the rules.")
    return 1 if failed else 0


def staged(repo: Path, *against: str) -> list[str]:
    """The paths the index changes from AGAINST, or from HEAD."""
    return git(repo, "diff", "-z", "--cached", "--name-only", *against).split("\0")[:-1]


def check_file(path: str) -> int:
    repo = Path.cwd()
    # git takes a message that isn't UTF-8; read it as public_leaks.py does, bad bytes replaced.
    with open(path, encoding="utf-8", errors="replace") as stream:
        message = cleaned(stream.read())
    areas = read_areas()
    found = problems(message, staged(repo), areas)
    # An amend that keeps its subject stages only what it changes again, so read the commit it
    # makes in whole: what the index changes from HEAD's parent. A refusal stands only if both
    # reads make it, so a new commit that reuses HEAD's subject gains none.
    if found and exists(repo, "HEAD"):
        if message.splitlines()[0] == git(repo, "log", "-1", "--format=%s").strip():
            if exists(repo, "HEAD^"):
                parent = "HEAD^"
            else:
                parent = git(repo, "hash-object", "-t", "tree", os.devnull).strip()
            again = problems(message, staged(repo, parent), areas)
            found = [problem for problem in found if problem in again]
    for problem in found:
        print(f"commit-msg: {problem}", file=sys.stderr)
    if found:
        print(f"commit-msg: {RULES}", file=sys.stderr)
    return 1 if found else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check commit messages against CONTRIBUTING.md.")
    parser.add_argument("message_file", nargs="?", help="a commit message file, from the hook")
    parser.add_argument("--range", nargs=2, metavar=("BASE", "HEAD"))
    parser.add_argument("--new-branch-base", default="origin/main", metavar="REF")
    args = parser.parse_args(argv)
    if args.range:
        return check_range(args.range[0], args.range[1], args.new_branch_base)
    if args.message_file:
        return check_file(args.message_file)
    parser.error("give a message file, or --range BASE HEAD")
    return 2


if __name__ == "__main__":
    sys.exit(main())
