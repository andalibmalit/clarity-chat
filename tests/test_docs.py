"""The docs name everything a user can set or type, and their links lead somewhere."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

from clarity_chat.cli import HELP_TAIL, main
from clarity_chat.commands import COMMANDS
from clarity_chat.profiles import (
    CHAT_KEYS,
    PROFILE_KEYS_CHAT,
    PROFILE_KEYS_COMMON,
    PROFILE_KEYS_TEXT,
    SETTING_HELP,
    SETTING_NAMES,
)
from tests.conftest import REPO

REFERENCE = (REPO / "docs" / "reference.md").read_text(encoding="utf-8")
DOCS = [REPO / "README.md", REPO / "CONTRIBUTING.md", *sorted((REPO / "docs").glob("*.md"))]


def cli_commands(capsys: pytest.CaptureFixture[str]) -> list[str]:
    with pytest.raises(SystemExit):
        main(["--help"])
    usage = capsys.readouterr().out
    match = re.search(r"\{([a-z,]+)\}", usage)
    assert match, usage
    return match.group(1).split(",")


def test_reference_names_every_cli_command(capsys):
    commands = cli_commands(capsys)
    assert "chat" in commands
    missing = [c for c in commands if f"`clarity {c}" not in REFERENCE]
    assert not missing, f"docs/reference.md doesn't describe: {missing}"


def test_reference_names_every_chat_command():
    extra = re.findall(r"^  (/{1,2}\w+)", HELP_TAIL, flags=re.MULTILINE)
    commands = sorted({f"/{name}" for name in COMMANDS} | set(extra))
    assert "/prompt" in commands and "//text" in commands
    missing = [c for c in commands if f"`{c}" not in REFERENCE]
    assert not missing, f"docs/reference.md doesn't describe: {missing}"


def test_the_chat_commands_table_has_a_row_for_every_chat_command():
    """A command's own heading isn't enough: the table is where a reader looks for one."""
    table = REFERENCE.split("\n## Chat commands\n")[1].split("\n## ")[0]
    cells = [line.split(" | ")[0] for line in table.splitlines() if line.startswith("| `/")]
    listed = {m for cell in cells for m in re.findall(r"`(/{1,2}\w+)", cell)}
    extra = re.findall(r"^  (/{1,2}\w+)", HELP_TAIL, flags=re.MULTILINE)
    commands = sorted({f"/{name}" for name in COMMANDS} | set(extra))
    assert "/prompt" in listed and "//text" in listed
    missing = [c for c in commands if c not in listed]
    assert not missing, f"docs/reference.md's Chat commands table has no row for: {missing}"


def test_reference_names_every_profile_key_and_setting():
    names = PROFILE_KEYS_COMMON | PROFILE_KEYS_CHAT | PROFILE_KEYS_TEXT | set(SETTING_NAMES)
    missing = sorted(n for n in names if f"`{n}`" not in REFERENCE)
    assert not missing, f"docs/reference.md doesn't describe: {missing}"


def settings_table() -> dict[str, dict[str, str]]:
    """docs/reference.md's Settings table, by setting: each column's text."""
    section = REFERENCE.split("\n## Settings\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    table = {}
    for line in rows[1:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        table[cells[0].strip("`")] = dict(zip(header, cells, strict=True))
    return table


def test_every_setting_has_one_line_of_help_and_the_docs_show_the_same():
    """AGENTS.md: each explanation lives in one place, the settings table, which the UI and
    the docs reuse. profiles.SETTING_HELP is that place; the docs' column repeats it."""
    names = {*SETTING_NAMES, *CHAT_KEYS, "ctx_size", "label_set"}  # what /set takes
    assert names <= set(SETTING_HELP), "a setting has no help"
    table = settings_table()
    assert set(table) == names
    for name, help_text in SETTING_HELP.items():
        assert table[name].get("What it does") == help_text, name
    # The profile's [documents] row points to the table, which holds their explanation.
    (documents,) = [
        line for line in REFERENCE.splitlines() if line.startswith("| `documents` | A table")
    ]
    assert "explained in [Settings](#settings)" in documents


def written_checks() -> set[str]:
    """Every check name the code writes into a call record's `checks`: `checks["NAME"]`,
    `checks = {"NAME": …}`, or a `"NAME": {"ok": …}` entry, in src/clarity_chat."""
    src = REPO / "src" / "clarity_chat"
    found: set[str] = set()
    for path in [*src.glob("*.py"), *(src / "backends").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        found |= set(re.findall(r'checks\["(\w+)"\]', text))
        found |= set(re.findall(r'checks = \{"(\w+)"', text))
        found |= set(re.findall(r'"(\w+)": \{"ok"', text))
    return found


# Every check the code writes, and server_props, which logs before v0.2.1 have.
CHECK_NAMES = written_checks() | {"server_props"}


def test_the_check_names_are_found_in_the_code():
    """CHECK_NAMES comes from a scan of the code, not a hand-made list; the scan finds each
    backend's checks."""
    assert {"prompt_echo", "settings_echo", "server_running", "generation_config"} <= (
        written_checks()
    )


def checks_table() -> dict[str, dict[str, str]]:
    """docs/reference.md's table of checks after each call, by check: each column's text."""
    found = re.search(r"\nChecks after each call:\n\n((?:\|.*\n)+)", REFERENCE)
    if not found:
        return {}
    rows = [line for line in found.group(1).splitlines() if not line.startswith("|---")]
    header = [cell.strip() for cell in rows[0].strip("|").split("|")]
    table = {}
    for line in rows[1:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        table[cells[0].strip("`")] = dict(zip(header, cells, strict=True))
    return table


def test_every_check_has_its_lines_and_the_docs_show_the_same():
    """What a check checks and what its failure means live in one
    place, backends.CHECK_HELP, which Details shows; the docs' table repeats it."""
    from clarity_chat import backends

    check_help = getattr(backends, "CHECK_HELP", {})
    assert set(check_help) == CHECK_NAMES
    table = checks_table()
    assert set(table) == CHECK_NAMES
    for name, (checks, fails) in check_help.items():
        assert table[name]["What it checks"] == checks, name
        assert table[name]["A failure means"] == fails, name


def test_what_a_reading_says_lives_in_one_place_and_the_docs_show_the_same():
    """Every sentence the terminal and the page show about a tracked reading lives in
    track.TRACK_HELP; the docs' table repeats it."""
    from clarity_chat import track

    found = re.search(r"\nWhat a reading says:\n\n((?:\|.*\n)+)", REFERENCE)
    assert found, "docs/reference.md has no table of what a reading says"
    table = {}
    for row in found.group(1).splitlines()[2:]:
        name, sentence = (cell.strip().strip("`") for cell in row.strip("|").split("|"))
        table[name] = sentence
    assert table == getattr(track, "TRACK_HELP", {})


def test_the_llama_cpp_commit_in_the_docs_is_the_pinned_one():
    pinned = tomllib.loads((REPO / "server.toml").read_text(encoding="utf-8"))["llama_cpp_commit"]
    for path in (REPO / "README.md", REPO / "docs" / "getting-started.md"):
        commits = re.findall(r"checkout ([0-9a-f]{40})", path.read_text(encoding="utf-8"))
        assert commits, f"{path.name} names no llama.cpp commit"
        assert set(commits) == {pinned}, f"{path.name}: {commits} != server.toml's {pinned}"


def outside_code(text: str) -> str:
    """The text with fenced code blocks removed, so `# comments` in them aren't headings."""
    return re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL)


def heading_anchors(text: str) -> list[str]:
    """GitHub's heading anchors: lower case, punctuation dropped, spaces as hyphens."""
    headings = re.findall(r"^#+ (.+)$", outside_code(text), re.M)
    return [re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings]


def anchors(path: Path) -> set[str]:
    return set(heading_anchors(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_lead_to_a_file_and_heading(doc):
    broken = []
    for target in re.findall(r"\]\(([^)\s]+)\)", outside_code(doc.read_text(encoding="utf-8"))):
        if re.match(r"[a-z]+:", target):
            continue  # a web link
        file_part, _, anchor = target.partition("#")
        path = (doc.parent / file_part).resolve() if file_part else doc
        if not path.exists():
            broken.append(target)
        elif anchor and path.suffix == ".md" and anchor not in anchors(path):
            broken.append(target)
    assert not broken, f"{doc.name} has broken links: {broken}"


# The blocks allowed over the limit, by file and the block's first words: a list that must be
# whole and exact to be useful.
KEPT_LONG = {
    ("reference.md", "**Common words, version 1**"),  # the search's pinned word list
}


def prose_blocks(text: str) -> list[str]:
    """Paragraphs and list items outside code, headings and tables, each joined into one line."""
    blocks, block = [], []
    for line in outside_code(text).splitlines():
        line = line.strip()
        starts_item = re.match(r"(?:[-*+]|\d+\.)\s", line)
        if not line or line.startswith(("#", "|")) or starts_item:
            if block:
                blocks.append(" ".join(block))
            block = [line] if starts_item else []
        else:
            block.append(line)
    if block:
        blocks.append(" ".join(block))
    return blocks


def table_cells(text: str) -> list[str]:
    return [
        cell.strip()
        for line in outside_code(text).splitlines()
        if line.strip().startswith("|")
        for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))
    ]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_no_long_block_or_cell_and_no_shared_anchor(doc):
    """A prose block over 150 words or a table cell over 60 is hard to read and to scan.
    Two headings with one anchor send every link to the first of them."""
    text = doc.read_text(encoding="utf-8")
    kept = {start for name, start in KEPT_LONG if name == doc.name}
    long = [
        f"block of {len(block.split())} words: {block[:60]}"
        for block in prose_blocks(text)
        if len(block.split()) > 150 and not any(block.startswith(start) for start in kept)
    ] + [
        f"cell of {len(cell.split())} words: {cell[:60]}"
        for cell in table_cells(text)
        if len(cell.split()) > 60
    ]
    slugs = heading_anchors(text)
    shared = sorted({slug for slug in slugs if slugs.count(slug) > 1})
    assert not long and not shared, f"{doc.name}: {long + [f'shared anchor #{s}' for s in shared]}"


def test_the_readmes_screenshots_have_alt_text_and_stay_small():
    """Each screenshot the README shows has alt text and is under about 300 KB.
    The link test checks that each one exists."""
    text = outside_code((REPO / "README.md").read_text(encoding="utf-8"))
    images = [
        (alt, target)
        for alt, target in re.findall(r"!\[([^\]]*)\]\(([^)\s]+)\)", text)
        if not re.match(r"[a-z]+:", target)  # the DOI badge, a web image
    ]
    assert images, "the README shows no screenshot"
    for alt, target in images:
        assert alt.strip(), f"{target} has no alt text"
        size = (REPO / target).stat().st_size
        assert size < 300_000, f"{target} is {size:,} bytes"


def test_the_readmes_bibtex_agrees_with_citation_cff():
    """GitHub's "Cite this repository" reads CITATION.cff, and people copy the README's
    BibTeX: the two give the same title, author, link, version and DOI, and the DOI is
    Zenodo's."""
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    block = re.search(r"^```bibtex\n(.*?)^```", readme, re.M | re.S)
    assert block, "the README has no BibTeX block"
    bib = {
        k: v.replace("{", "").replace("}", "")
        for k, v in re.findall(r"(\w+)\s*= \{(.*)\},?$", block[1], re.M)
    }

    def top(key: str) -> str | None:  # a top-level key's value, quotes removed
        found = re.search(rf"^{key}: (.+)$", cff, re.M)
        return found[1].strip().strip('"') if found else None

    family = re.findall(r"family-names: (.+)", cff)
    given = re.findall(r"given-names: (.+)", cff)
    assert bib["title"] == top("title")
    assert bib["author"] == " and ".join(f"{f}, {g}" for f, g in zip(family, given, strict=True))
    assert bib["url"] == top("repository-code")
    if "version" in bib and top("version"):
        assert bib["version"] == top("version")
    assert bib["doi"] == top("doi")
    assert bib["doi"].startswith("10.5281/"), "Zenodo's DOIs start 10.5281/"


def test_the_readmes_dois_are_citation_cffs():
    """The README gives the DOI in its badge, its citation sentence and its BibTeX. Each is
    one CITATION.cff lists, and the badge and the sentence that says it covers all versions
    give the all-versions DOI, CFF's top-level `doi`. A release's DOI there would have readers
    cite one version as all of them."""
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    concept = re.search(r"^doi: (\S+)$", cff, re.M)
    assert concept, "CITATION.cff has no top-level doi"
    all_versions = re.findall(r"^\s+value: (\S+)\n\s+description: \"All versions", cff, re.M)
    assert all_versions == [concept[1]], "CFF's top-level doi isn't its all-versions DOI"
    every = set(re.findall(r"^\s+value: (10\.\S+)$", cff, re.M)) | {concept[1]}
    zenodo = r"10\.5281/zenodo\.\d+"
    assert set(re.findall(zenodo, readme)) <= every
    badge = readme.split("\n", 3)[2]  # the line under the title
    assert badge.startswith("[![DOI]"), badge
    assert set(re.findall(zenodo, badge)) == {concept[1]}, badge
    sentences = re.split(r"(?<=\.) ", readme)
    (sentence,) = [s for s in sentences if "covers all versions" in s and re.search(zenodo, s)]
    assert re.findall(zenodo, sentence) == [concept[1]] * 2, sentence
