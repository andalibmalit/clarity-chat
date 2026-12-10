"""Each setting's help text was checked against its sources, and tests/teaching_checked.toml
records the check: one row per setting, with the text as it was checked, the sources and the date.
A reworded help text no longer matches its row, so it fails here until someone checks the new
sentences against their sources and updates the row. Since the row holds the words, the table's
diff shows a reworded sentence beside its sources and date. The table also shows a reader where
each explanation comes from."""

from __future__ import annotations

import datetime
import re
import subprocess
import tomllib

from clarity_chat.profiles import SETTING_HELP
from tests.conftest import REPO

TABLE = "tests/teaching_checked.toml"
# A file in this repo and its line or lines: "src/clarity_chat/session.py:1664" or "…:271-286".
REPO_LINE = re.compile(r"(?P<path>[^:\s]+):(?P<first>[0-9]+)(-(?P<last>[0-9]+))?")


def tracked_files() -> set[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return set(out.stdout.splitlines())


def rows() -> dict:
    return tomllib.loads((REPO / TABLE).read_text(encoding="utf-8"))


def test_every_help_text_has_a_row_for_its_words_as_they_read():
    table = rows()
    unchecked = [
        f"{name}: the help reads {text!r}"
        + (
            f"\n  but the row has {table[name]['text']!r}"
            if "text" in table.get(name, {})
            else ", and no row has its text"
        )
        for name, text in SETTING_HELP.items()
        if table.get(name, {}).get("text") != text
    ]
    assert not unchecked, (
        f"These settings' help texts weren't checked as they read now. Check each sentence "
        f"against its sources (the library's docs, the paper, the model card or the code), then "
        f"update the setting's row in {TABLE}: its text, sources and checked date.\n"
        + "\n".join(unchecked)
    )


def test_every_row_names_a_setting():
    gone = sorted(set(rows()) - set(SETTING_HELP))
    assert not gone, f"{TABLE} has rows for settings with no help text; take them out: " + (
        ", ".join(gone)
    )


def test_every_row_has_its_text_sources_and_date():
    tracked = tracked_files()
    wrong = []
    for name, row in rows().items():
        if set(row) != {"text", "sources", "checked"}:
            wrong.append(f"{name}: keys {sorted(row)}, not checked, sources and text")
            continue
        if type(row["checked"]) is not datetime.date:
            wrong.append(f"{name}: checked {row['checked']!r} isn't a date")
        if not row["sources"]:
            wrong.append(f"{name}: no sources")
        for source in row["sources"]:
            if source.startswith("https://"):
                continue
            where = REPO_LINE.fullmatch(source)
            if not where or where["path"] not in tracked:
                wrong.append(f"{name}: {source!r} is neither a URL nor a tracked file's line")
                continue
            lines = len((REPO / where["path"]).read_text(encoding="utf-8").splitlines())
            if int(where["last"] or where["first"]) > lines:
                wrong.append(f"{name}: {source!r} is past the file's {lines} lines")
    assert not wrong, f"{TABLE}'s rows:\n" + "\n".join(wrong)


def test_no_other_source_file_copies_the_token_gloss():
    """max_tokens' help says what a token is, and Details' note under a shaded reply says it
    too. Both take the words from profiles.TOKEN_GLOSS, so max_tokens' row checks them once."""
    said = re.search(r"\(a token is (.+?)\)", SETTING_HELP["max_tokens"])
    assert said, "max_tokens' help no longer says what a token is"
    gloss = said[1]
    copies = [
        path
        for path in tracked_files()
        if path.startswith("src/")
        and path != "src/clarity_chat/profiles.py"
        and gloss in (REPO / path).read_text(encoding="utf-8", errors="replace")
    ]
    assert not copies, (
        f"These files copy max_tokens' token gloss ({gloss!r}); use profiles.TOKEN_GLOSS: "
        + ", ".join(copies)
    )
