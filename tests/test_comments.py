"""Comments and docstrings explain the code as it is; they don't cite plans, reviews or notes.

Each test reads one folder's tracked text files and fails on a line that looks like a citation of
the maintainer's planning records: a numbered entry ("decision 17", "State 10a"), an item code in
brackets ("(K1)") or in a sentence ("P2 sends", "T3:"), a review stage ("the fix review") or run
("QA 3"), "the owner", or a path into the private notes folder. KEPT lists the lines that match a
pattern but cite nothing: real paths, PDF encryption versions, Clarity's own numbered terms (a
search's word rule 1, the embed tier's T1 to T8), and strings that a test or a user matches,
which change only with that test. This file holds the patterns themselves, so it isn't read. A file's name is held to the
same patterns, with its underscores read as spaces and as hyphens, and to SHORT_CODE, since a name
has no spaces: "cut1" or "c2" is a stage's code, where a line would say "cut 1".
"""

# ruff: noqa: E501 (the patterns and KEPT's lines are verbatim text)

from __future__ import annotations

import itertools
import re
import subprocess

import pytest

from tests.conftest import REPO

CODE = r"\b(?![QFLM][0-9])[A-Z][0-9]{1,2}[a-z]?"
PATTERNS = [
    r"(?i:\b(decisions?|states?|findings?|items?|musts?|shoulds?|coulds?|mutations?|questions?|rules?|rulings?|cuts?|batch(es)?) #?[0-9]+[a-z]?\b)",
    r"\bnotes/",
    r"\bthe owner\b|(?i:\bowner('s)? (steps?|decision))",
    r"\badvisors?\b|audit|whole-branch|fix review|fix batch|close batch|the builder|main session|[Cc]heckpoint [0-9]",
    r"\bv0\.[0-9]+\.[0-9]+('s)? [A-Z][0-9]+\b",
    r"\([A-Z][0-9]{1,2}[a-z]?([,;:] [^)]*)?\)",
    r"\(v0\.[0-9]+\.[0-9]+ [A-Z][0-9]*\)",
    r"\bthe plan'?s\b|\bthe records finder\b|\bthe close's\b|\bdata walk\b",
    r"\bQA [0-9]+\b|\(run[0-9]+\)",
    # An item's code ("P2", "S1"), but not a quantization (Q8), a float width (F16), a norm (L2)
    # or a Mac (M2): with "'s", before a colon at a line's or a string's start, or as a
    # sentence's subject.
    CODE + r"'s\b",
    r"(^\s*|[\"'#(]\s*)" + CODE + r": ",
    CODE + r" (is|isn't|are|stays|sends|can't|not|needs?|was|cut|says|said|holds)\b",
]
LABEL = re.compile("|".join(f"(?:{p})" for p in PATTERNS))
# A plan's or a review's word and its number ("ruling43", "cut45", "qa3").
STAGE = r"(decision|state|finding|item|must|should|could|mutation|question|rule|ruling|cut|batch|fix|check|checkpoint|part|round|stage|qa|run|line|deletion)s?[0-9]+[a-z]?"
# One word of a file name, between underscores: a stage; a letter and a number ("b2"), but not a
# release ("v045"), a quantization ("q8"), a float width ("f32") or a norm ("l2"), and not
# Gemma's size ("e4b"); a review, its findings by severity ("coulds") or its tidy-up; or what a
# mutation run left ("survivors").
SHORT_CODE = re.compile(
    STAGE
    + r"|(?!v[0-9]|q[0-9]|f(16|32|64)$|l[12]$)[a-z][0-9]+"
    + r"|reviews?|musts|shoulds|coulds|nits|tidy|survivors"
)
# Two words joined ("fix_42") count only as a stage: "top_k_1" names a sampler's value.
JOINED_STAGE = re.compile(STAGE)
# Real names that look like a letter-and-number code, each a word of a file name Clarity has or
# is likely to have.
NAMES = {
    "m3",  # bge-m3, the embedder Clarity's documents use
}
SUFFIXES = {".py", ".js", ".css", ".html", ".jinja", ".sh", ".md"}
FOLDERS = ["src", "tests", "scripts", "tools", "docs"]
THIS = "tests/test_comments.py"

KEPT = {
    "docs/reference.md": {
        "- **The words (word rule 1):** your message, its accents composed (Unicode NFC, so a decomposed accent that has a composed form stays in its word, as FTS5 reads it; a combining mark with no composed form, such as U+0302 on `x`, splits the word, while FTS5 keeps it whole), split into runs of letters and digits (so `_` and punctuation split words), lowercased. One-character words, the common words below, and repeats are dropped; the turn records the words searched for and the words dropped.",
        "- **The input (input rule 1):** a part's input is its title, a blank line, then its text; the text alone when it has no title. The message's input is the message as you typed it.",
    },
    "scripts/qa_browser.py": {
        "can't launch Chrome), so the root, DIR and STEPS must be in folders below notes/qa/.",
    },
    "scripts/qa_session.py": {
        "from notes/ the same way, and the file is read without following a link, and refused if it",
    },
    "src/clarity_chat/documents/embedder.py": {
        '"""A part\'s input, rule 1: its title, a blank line, then its text; the text',
    },
    "tests/test_search_refusals_page.py": {
        '(root / "local/documents/notes/manifest.json").write_text("{garbage", encoding="utf-8")',
    },
    "tests/test_documents_edge_cases.py": {
        'data = (root / "local/documents/notes/parts.jsonl").read_bytes()',
        'path = root / "local/documents/notes/manifest.json"',
    },
    "tests/test_documents_extract.py": {
        '"""AES (V5, and V4 with /AESV2) is refused by Clarity\'s own check of the',
    },
    "tests/test_documents_library.py": {
        '(root / "local/documents/notes/manifest.json").write_text(\'{"schema": 1}\', encoding="utf-8")',
        'mine = root / "local/documents/notes/my-own.txt"',
    },
    "tests/test_embed.py": {
        '"T1: the same text did not give the same vector every time (three times on one "',
        '"T2: a text\'s vector changed with the other texts in the same request, or their "',
        'assert same, "T8: llama-server tokenized no text like bge-m3\'s tokenizer (see the echo)."',
        '"T8: for texts the server tokenizes exactly as bge-m3\'s tokenizer does, the string "',
    },
    "tests/test_embedder.py": {
        "tests/test_embed.py (`-m embed`): one input per request (T2), the token count (T2's",
    },
    "tests/test_meaning_runs.py": {
        'said = "Preparing notes for meaning search: 3 parts, saved in local/documents/notes/.\\n"',
    },
    "tests/test_meaning_terminal.py": {
        'said = "Preparing notes for meaning search: 3 parts, saved in local/documents/notes/.\\n"',
    },
    "tests/test_qa_browser_session.py": {
        'self.elsewhere = qa_dir.parent / "elsewhere"  # outside notes/qa, and the sandbox\'s limits',
    },
    "tests/test_qa_session.py": {
        '"""The driver checks that the root is below notes/qa with links followed, then prepares',
        'and Clarity, with links followed, saw notes/qa/local."""',
        'assert given.resolve() == qa_dir / "local"  # inside notes/qa, as main checks',
        'scratch = repo / "scratch"  # reached from the checkout, as notes/qa\'s roots are',
    },
    "tests/test_qa_session_paths.py": {
        '"""A hard link may be a file outside notes/qa, as read_own refuses in qa_browser."""',
        '"""A made-up notes/qa, so main\'s scratch-path check passes."""',
        '"""`..` after a link is the checkout\'s local/ by text and notes/qa/local on disk.',
        "and the transcript and the steps are reached from notes/, the QA folder's parent, one folder at",
        "def check_clarity_args(root, argv):  # after the notes/qa check, before the read",
    },
    "tests/test_session_attach.py": {
        'assert "Made-up line." in prompt.text and "Question 399?" in prompt.text',
    },
    "tests/test_web_found.py": {
        'assert re.search(r"Search words, titles weighted double \\(word rule 1 · common words 1 · "',
    },
    "tests/test_web_meaning.py": {
        '"herons Ignored any Search words, titles weighted double (word rule 1 · common words 1 · "',
        '"words, titles weighted double (word rule 1 · common words 1 · SQLite 3.52.0) Considered 1 "',
    },
}


def tracked(folder: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", folder], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout
    return [p for p in out.splitlines() if p != THIS and p[p.rfind(".") :] in SUFFIXES]


def readable(line: str) -> str:
    """The line with a string's escaped newline or tab read as a space, so "\\nDecision 14:"
    starts a word."""
    return line.replace("\\n", " ").replace("\\t", " ")


@pytest.mark.parametrize("folder", FOLDERS)
def test_no_line_cites_a_plan_or_a_review(folder):
    found = []
    for path in tracked(folder):
        for number, line in enumerate((REPO / path).read_text(encoding="utf-8").splitlines(), 1):
            if LABEL.search(readable(line)) and line.strip() not in KEPT.get(path, ()):
                found.append(f"{path}:{number}: {line.strip()[:120]}")
    assert not found, (
        "These lines cite a plan, a review or private notes. Say what the code does and why, "
        "in words a reader without the notes can follow:\n" + "\n".join(found)
    )


def test_every_kept_line_is_still_there():
    gone = [
        f"{path}: {line[:120]}"
        for path, lines in KEPT.items()
        for line in lines
        if line not in {t.strip() for t in (REPO / path).read_text(encoding="utf-8").splitlines()}
    ]
    assert not gone, "KEPT lists lines that changed or went; take them out:\n" + "\n".join(gone)


def named_for_a_stage(path: str) -> bool:
    """Whether a file's name cites a plan or a review stage."""
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    words = stem.split("_")
    pairs = [first + second for first, second in itertools.pairwise(words)]
    return (
        any(LABEL.search(stem.replace("_", gap)) for gap in (" ", "-"))
        or any(SHORT_CODE.fullmatch(word) and word not in NAMES for word in words)
        or any(JOINED_STAGE.fullmatch(pair) for pair in pairs)
    )


def test_no_file_is_named_for_a_plan_or_a_review():
    out = subprocess.run(["git", "ls-files", *FOLDERS], cwd=REPO, capture_output=True, text=True)
    found = [path for path in out.stdout.splitlines() if named_for_a_stage(path)]
    assert not found, (
        "These files are named for a plan or a review stage. Name each for what it holds:\n"
        + "\n".join(found)
    )


@pytest.mark.parametrize(
    "name",
    [
        "test_ruling43.py",
        "test_item28.py",
        "test_decision18.py",
        "test_state57.py",
        "test_fix42.py",
        "test_qa3.py",
        "test_mutation7.py",
        "test_search_b2.py",
        "test_cut45.py",
        "test_checkpoint2.py",
        "test_attach_review.py",
        "test_fix_42.py",
        "test_qa_3.py",
        "test_part_1.py",
        "test_stage_2.py",
        "test_round_3.py",
        "test_check_0.py",
        "test_run_7.py",
        "test_line18.py",
        "test_deletion1.py",
        "test_search_coulds.py",
        "test_attach_shoulds.py",
        "test_steer_musts.py",
        "test_page_nits.py",
        "test_browser_tidy.py",
    ],
)
def test_a_name_with_a_stage_s_code_is_caught(name):
    assert named_for_a_stage(f"tests/{name}")


@pytest.mark.parametrize(
    "name",
    [
        "test_q8_0_weights.py",
        "test_l2_norm.py",
        "test_f32_logits.py",
        "test_cut_reply.py",
        "test_whole_word_search.py",
        "test_gemma_e4b.py",
        "test_v045_logs.py",
        "test_bge_m3.py",
        "test_top_k_1.py",
        "test_min_p_0.py",
        "test_a_reply_must_stop.py",
    ],
)
def test_a_name_whose_words_only_look_like_a_code_passes(name):
    assert not named_for_a_stage(f"tests/{name}")


@pytest.mark.parametrize(
    "line",
    [
        "the page sends no profile to /pairs yet; P2 sends a listed name",
        '+ ("under 15 s, so D3 is cut (5.2)." if took < 15 else "15 s or more: D3 stays.")',
        '"counts the running chat server (A4 not needed)."',
        'assert differs[8192] == 0, "a new server at the same size differs: G2 can\'t be read"',
        '"""T3: the guide\'s Python lines, run on the golden log."""',
        'print(f"  G2: 4,096 differs in {differs[4096]} of {len(calls)}")',
        "# T3: the guide's Python lines",
        "# Each reply's shape, as S1's labels cover them; the fake adds the end token.",
        'said.append(f"X2\'s verdict: {result}")',
        '"""Owner\'s decision (2026-11-11): only the one space after /say is dropped."""',
        '"REVISION to the snapshot (an owner step)."',
        "Ask the advisor before the close.",
    ],
)
def test_a_line_citing_a_plans_code_is_caught(line):
    assert LABEL.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "`pypdf` has had advisories for unbounded memory use and infinite loops on crafted PDFs,",
        'f"{PREFIX}print_info: file format = GGUF V3 (latest)\\n"',
        '"""The dot product of two vectors, which for L2-normalized ones is their similarity,',
        "Q8 is twice the size of Q4, and F16 is twice Q8.",
        "M2 Max: 30 GPU cores; M2's memory is shared.",
        "Gemma 4 E4B is the small one; E4B's context is 128K.",
        'FOUR = (" R1.", " R2.", " R3.", " R4.")',
        "The apostrophe is U+2019: it isn't U+0027.",
    ],
)
def test_a_line_whose_words_only_look_like_a_code_passes(line):
    assert not LABEL.search(line)
