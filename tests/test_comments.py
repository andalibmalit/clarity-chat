"""Tracked files explain the code as it is; they don't cite plans or reviews, or name local paths.

Each test reads the tracked text files under one top-level folder, or one file at the root, and
fails on a line that looks like a citation of a planning record: a numbered entry ("decision 17",
"State 10a"), an item code in brackets ("(K1)") or in a sentence ("P2 sends", "T3:"), a review
stage ("the fix review") or run ("QA 3"), "the owner", or a path into a local `notes/` folder.
KEPT lists the lines that match a pattern but cite nothing: real paths, the contributing guide's
account of how releases are reviewed, PDF encryption versions, Clarity's own numbered terms (a
search's word rule 1, the embed tier's T1 to T8, which tests/test_embed.py defines), and strings
that a test or a user matches, which change only with that test. Every tracked file is read but
binary ones (BINARY's suffixes), this one, which holds the patterns themselves, and those
EXCLUDED names, each with its reason. A file's name is held to the same patterns, with its
underscores read as spaces and as hyphens, and to SHORT_CODE, since a name has no spaces: "cut1"
or "c2" is a stage's code, where a line would say "cut 1".

The same files must not name a contributor's own machine: a home folder other than the made-up
ones tests use (MADE_UP_HOMES), macOS's per-user temporary folder, or a user's Claude Code
folder. An agent in `.claude/agents/` names no model, so it runs on the one its user chose.
"""

# ruff: noqa: E501 (the patterns and KEPT's lines are verbatim text)

from __future__ import annotations

import ast
import itertools
import re
import subprocess
from pathlib import Path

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
    r"\(v0\.[0-9]+\.[0-9]+,? [A-Z][0-9]*\)",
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
# One word of a function's or a constant's name that is an item's code ("v4", "g10", "v9b"):
# a letter and one or two numbers, but not a release's major (v0), a quantization (q4), a float
# width (f32), a norm (l2) or an integer type (u32). The embedder's name (bge_m3) is read as one
# word, so a bare "m3" is still a code.
NAME_CODE = re.compile(r"(?!v0$|q[0-9]|f(16|32|64)$|l[12]$|u(8|16|32|64)$)[a-z][0-9]{1,2}[a-z]?")
# Gemma's size, as a constant's name says it ("E4B").
NAME_WORDS = {"e4b"}
# Names that use a file's own numbered terms: the embed tier's T1 to T8, which
# tests/test_embed.py's docstring defines.
KEPT_NAMES = {
    "tests/test_embed.py": {
        "test_t1_vectors_repeat_back_to_back_and_after_a_restart",
        "test_t2_vectors_dont_depend_on_what_else_the_request_holds",
        "test_t8_the_server_s_tokenization_is_printed_not_gated",
        "test_t8_ids_and_the_string_give_the_same_vector_where_they_agree",
    },
}
# Tracked files left unread, each with its reason. A file or a folder ("name/").
EXCLUDED = {
    "uv.lock": "generated: its package names aren't Clarity's words",
    "models.lock": "generated: its model names aren't Clarity's words",
    "tests/fixtures/olmo3-instruct/tokenizer.json": "a tokenizer's vocabulary, which holds words the patterns refuse",
}
THIS = "tests/test_comments.py"
# Home folders the tests and docs use: made-up users, and macOS's folder that every user shares.
MADE_UP_HOMES = ("made-up", "made up", "someone", "me", "a b", "Shared")
# A path on someone's own machine: a home folder that isn't one of MADE_UP_HOMES, macOS's
# per-user temporary folder (/private/tmp/, where a shell's $TMPDIR may point), or Claude Code's
# per-user folder.
LOCAL = re.compile(
    r"/(?:Users|home)/(?!(?:" + "|".join(map(re.escape, MADE_UP_HOMES)) + r")(?![\w-]))[\w.-]"
    r"|/private/tmp/"
    r"|~/\.claude\b"
)
# Binary files, which have no lines to read: images, fonts, steering vectors and a PDF.
BINARY = {".png", ".woff2", ".ttf", ".gguf", ".pdf"}


def left_out_by(entry: str, path: str) -> bool:
    return path == entry or (entry.endswith("/") and path.startswith(entry))


def excluded(path: str) -> bool:
    return any(left_out_by(entry, path) for entry in EXCLUDED)


def tracked_files() -> list[str]:
    """The checkout's tracked files. NUL-separated, git gives a path outside ASCII as itself."""
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return out.stdout.split("\0")[:-1]


def text_lines(path: str) -> list[str]:
    """A file's lines, or none for a binary file, known by its suffix. Any other file that isn't
    UTF-8 or holds a NUL byte fails, rather than go unread. The path is in the checkout, or
    absolute."""
    if Path(path).suffix in BINARY:
        return []
    data = (REPO / path).read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AssertionError(
            f"{path} isn't UTF-8 ({error}). Save it as UTF-8, or add its suffix to BINARY if "
            "it's a binary format"
        ) from None
    assert "\0" not in text, f"{path} holds a NUL byte. Take it out, or add its suffix to BINARY"
    return text.splitlines()


def read(part: str) -> list[str]:
    """The tracked files read under a top-level folder, or a file at the root."""
    return [p for p in tracked_files() if p.split("/")[0] == part and p != THIS and not excluded(p)]


# Each top-level folder, and each file at the root, as one test.
PARTS = sorted({p.split("/")[0] for p in tracked_files() if not excluded(p)})

KEPT = {
    # The ignore rule that keeps a local notes folder out of the repository.
    ".gitignore": {
        "notes/",
    },
    # The commit message checker's pattern for a path into a notes folder, which it refuses, and
    # the rewording its hint gives for a numbered entry, which passes.
    "scripts/commit_message.py": {
        """(r"(?:^|[\\s(`'\\"])notes/", ("a path into a private notes folder", "")),""",
        """NUMBERED = ("a numbered entry from a plan or a review", "'decision 2 of 3'")""",
    },
    # The contributing guide says how releases are planned and reviewed, in public.
    "CONTRIBUTING.md": {
        "Clarity is built with AI assistance: the maintainer sets the plans' direction and reads the review findings. From v0.2.3 to 0.8.0, the releases are built back to back:",
        "- A whole-branch review before the release is used",
        "An extra review is due when the diff since the last one passes about 400 source lines. Review fixes don't count: the fix review reads them.",
    },
    "docs/reference.md": {
        "- **The words (word rule 1):** your message, its accents composed (Unicode NFC, so a decomposed accent that has a composed form stays in its word, as FTS5 reads it; a combining mark with no composed form, such as U+0302 on `x`, splits the word, while FTS5 keeps it whole), split into runs of letters and digits (so `_` and punctuation split words), lowercased. One-character words, the common words below, and repeats are dropped; the turn records the words searched for and the words dropped.",
        "- **The input (input rule 1):** a part's input is its title, a blank line, then its text; the text alone when it has no title. The message's input is the message as you typed it.",
    },
    "src/clarity_chat/documents/embedder.py": {
        '"""A part\'s input, rule 1: its title, a blank line, then its text; the text',
    },
    # The commit message checker's made-up labels and role words, which it must refuse, and the
    # honest lines shaped like them, which it must pass.
    "tests/test_commit_message.py": {
        'NOTES_PATH = "notes/made-up.md"',
        '"As notes/plans/made-up.md says, the mark warns.",',
        '"See (notes/research/made-up.md).",',
        '"This is decision 17 of the plan.",',
        '"It answers Decisions 4 and 5.",',
        '"Fixes should 3 from the review.",',
        '"Fixes must 2 and could 4.",',
        '"Ruling 43 said so.",',
        '"As Findings 6 and 7 found.",',
        '"Mutation 12 survived.",',
        '"The install script\'s State 3 comment.",',
        '"Under sprint rule 13, it waits.",',
        '"This builds v0.4.7 K1.",',
        '"This builds v0.4.7\'s K1 fully.",',
        '"As planned (K1).",',
        '"As planned (K1, the second half).",',
        '"As planned (v0.3.1, E2).",',
        '"The Q8 file (Q8) loads, as does the F16 one (F16).",',
        '"Its word rule 1 and input rule 1 stay.",',
        '"The release checklist\'s item 7 says so.",',
        '"After finding 3 matches, the search stops.",',
        '"A random state 42 gives the same draw.",',
        '"It states 3 things.",',
        '"The user asks Question 399? in the made-up text.",',
        '"The fix review reads them.",',
        '"It reads local/documents/notes/manifest.json.",',
        '"Only the owner of the folder can write to it.",',
        '"chown changed the owner of the models folder.",',
        '"The guides use second-level headings (H2).",',
        '"Since v0.5.2 H2 headings start each section.",',
        '"Finding 3 matches in one file was slow.",',
        '"A larger batch could 2x the speed.",',
        '"The sampler makes decision 2 of 3.",',
        '("As the owner asked.", "the maintainer"),',
        '("As the\\nowner asked, on a wrapped line.", "the maintainer"),',
        '("The main session ran it.", "the AI-assisted build"),',
        '("An advisor read it.", "a review"),',
        '"a numbered entry": "\'decision 2 of 3\'",',
        "\"a private role word: 'the owner'\": \"'the folder's owner'\",",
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
    "tests/test_browser_meaning.py": {
        'said = "Preparing notes for meaning search: 3 parts, saved in local/documents/notes/."',
    },
    "tests/test_meaning_runs.py": {
        'said = "Preparing notes for meaning search: 3 parts, saved in local/documents/notes/.\\n"',
    },
    "tests/test_meaning_terminal.py": {
        'said = "Preparing notes for meaning search: 3 parts, saved in local/documents/notes/.\\n"',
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


def readable(line: str) -> str:
    """The line with a string's escaped newline or tab read as a space, so "\\nDecision 14:"
    starts a word."""
    return line.replace("\\n", " ").replace("\\t", " ")


@pytest.mark.parametrize("part", PARTS)
def test_no_line_cites_a_plan_or_a_review(part):
    paths = read(part)
    assert paths, f"no tracked file read under {part}"
    found = []
    for path in paths:
        for number, line in enumerate(text_lines(path), 1):
            if LABEL.search(readable(line)) and line.strip() not in KEPT.get(path, ()):
                found.append(f"{path}:{number}: {line.strip()[:120]}")
    assert not found, (
        "These lines cite a plan, a review or private notes. Say what the code does and why, "
        "in words a reader without the notes can follow:\n" + "\n".join(found)
    )


@pytest.mark.parametrize("part", PARTS)
def test_no_line_names_a_local_path(part):
    found = [
        f"{path}:{number}: {line.strip()[:120]}"
        for path in read(part)
        for number, line in enumerate(text_lines(path), 1)
        if LOCAL.search(line)
    ]
    assert not found, (
        "These lines name a path on someone's own machine. Use a made-up home folder "
        f"({', '.join(MADE_UP_HOMES)}) or a path relative to the checkout:\n" + "\n".join(found)
    )


def test_no_agent_names_a_model():
    """A model line would run the agent on a model its user may not have chosen."""
    found = [
        f"{path}:{number}: {line.strip()}"
        for path in tracked_files()
        if path.startswith(".claude/agents/") and path.endswith(".md")
        for number, line in enumerate(text_lines(path), 1)
        if re.match(r"model\s*:", line)
    ]
    assert not found, "These agents name a model; take the line out:\n" + "\n".join(found)


@pytest.mark.parametrize(
    "line",
    [
        "Saved in /Users/alex/clarity/logs.",
        "HOME=/home/sam",
        "/Users/someone2/project",
        "/home/meg/.cache",
        "out = /private/tmp/scratch/run.txt",
        "See ~/.claude/settings.json.",
    ],
)
def test_a_local_path_is_caught(line):
    assert LOCAL.search(line)


@pytest.mark.parametrize(
    "line",
    [
        'home=Path("/Users/made-up")',
        'bench.env = {"HF_HUB_CACHE": "/Users/made up/cache"}',
        'uv="/Users/a b/.local/bin/uv"',
        "export HOME=/home/me/",
        "/Users/Shared/clarity-demo",
        r'A_HOME = re.compile(r"/Users/(?!Shared(/|\b))[^/\s]+")',
        "uv installs itself in ~/.local/bin.",
        "The sandbox writes under $TMPDIR, not /tmp/.",
    ],
)
def test_a_made_up_or_shared_path_passes(line):
    assert not LOCAL.search(line)


def test_every_excluded_name_is_still_tracked():
    files = tracked_files()
    gone = [entry for entry in EXCLUDED if not any(left_out_by(entry, p) for p in files)]
    assert not gone, "EXCLUDED names files that went; take them out: " + ", ".join(gone)


def test_a_path_outside_ascii_is_listed_as_itself(tmp_path, monkeypatch):
    """git quotes such a path in its list unless asked for NUL-separated names."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "café.md").write_text("Made-up text.\n", encoding="utf-8")
    subprocess.run(["git", "add", "café.md"], cwd=tmp_path, check=True)
    monkeypatch.setattr("tests.test_comments.REPO", tmp_path)
    assert tracked_files() == ["café.md"]


def test_a_text_file_that_isnt_utf8_fails(tmp_path):
    latin1 = tmp_path / "notes.txt"
    latin1.write_bytes("café".encode("latin-1"))
    with pytest.raises(AssertionError, match="isn't UTF-8"):
        text_lines(str(latin1))


def test_a_text_file_with_a_nul_byte_fails(tmp_path):
    nul = tmp_path / "notes.txt"
    nul.write_bytes(b"one\0two\n")
    with pytest.raises(AssertionError, match="NUL"):
        text_lines(str(nul))


def test_a_binary_file_is_skipped_by_its_suffix(tmp_path):
    image = tmp_path / "shot.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n\0\xff")
    assert text_lines(str(image)) == []
    notes = tmp_path / "notes.md"
    notes.write_text("Made-up first line.\nMade-up second line.\n", encoding="utf-8")
    assert text_lines(str(notes)) == ["Made-up first line.", "Made-up second line."]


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
    found = [path for path in tracked_files() if named_for_a_stage(path)]
    assert not found, (
        "These files are named for a plan or a review stage. Name each for what it holds:\n"
        + "\n".join(found)
    )


def named_for_a_code(name: str) -> bool:
    """Whether a function's or a constant's name holds an item's code as one of its words."""
    return any(
        NAME_CODE.fullmatch(word) and word not in NAME_WORDS
        for word in name.lower().replace("bge_m3", "bge-m3").split("_")
    )


def defined_names(source: str) -> list[tuple[int, str]]:
    """Each function and class, and each name a module or a class body assigns (a test's
    constants), with its line. A function's own variables aren't read: "r2" may be a reply."""
    tree = ast.parse(source)
    found = []
    bodies = [tree.body]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.append((node.lineno, node.name))
        if isinstance(node, ast.ClassDef):
            bodies.append(node.body)
    for node in itertools.chain(*bodies):
        targets = node.targets if isinstance(node, ast.Assign) else []
        targets += [node.target] if isinstance(node, ast.AnnAssign) else []
        found += [(node.lineno, t.id) for t in targets if isinstance(t, ast.Name)]
    return found


def test_no_test_function_or_constant_is_named_for_a_code():
    found = [
        f"{path}:{line}: {name}"
        for part in PARTS
        for path in read(part)
        if path.endswith(".py")
        for line, name in defined_names((REPO / path).read_text(encoding="utf-8"))
        if named_for_a_code(name) and name not in KEPT_NAMES.get(path, ())
    ]
    assert not found, (
        "These functions or constants are named for an item's code. Name each for what it "
        "checks or holds:\n" + "\n".join(found)
    )


def test_every_kept_name_is_still_there():
    gone = [
        f"{path}: {name}"
        for path, names in KEPT_NAMES.items()
        for name in names
        if name not in {n for _, n in defined_names((REPO / path).read_text(encoding="utf-8"))}
    ]
    assert not gone, "KEPT_NAMES lists names that changed or went; take them out:\n" + "\n".join(
        gone
    )


@pytest.mark.parametrize(
    "name",
    [
        "test_v4_the_mark_score_shows",
        "test_v9b_html_in_an_opening",
        "test_v12_what_inspect_view_writes",
        "test_gate_g1_where_a_start_shows",
        "test_m3_backend_speed",
        "G2_PROMPTS",
        "X2_MESSAGES",
        "a5_documents",
        "test_try_in_a_text_mode_chat_says_n71",
        "T1",
    ],
)
def test_a_defined_name_with_an_item_s_code_is_caught(name):
    assert named_for_a_code(name)


@pytest.mark.parametrize(
    "name",
    [
        "test_the_v0_2_0_golden_log_holds_every_new_record_type",
        "test_the_q4_0_file_on_llama_cpp",
        "test_bge_m3_reads_each_part",
        "E4B",
        "u32",
        "test_f32_logits",
        "test_l2_norm",
        "test_top_k_1",
    ],
)
def test_a_defined_name_whose_words_only_look_like_a_code_passes(name):
    assert not named_for_a_code(name)


def test_a_function_s_own_variables_are_not_read():
    source = "R1 = 1\nclass Kept:\n    G2 = 2\ndef test_x():\n    r2 = 3\n"
    assert [name for _, name in defined_names(source)] == ["Kept", "test_x", "R1", "G2"]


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


# Sample lines the guard must flag: the guard's inputs, each citing a planning record
# (an item's code, the owner, the advisor).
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
        "# Each job runs at the pin (v0.3.1, E2).",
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
