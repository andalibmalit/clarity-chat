"""Each setting's help text was checked against its sources, and tests/teaching_checked.toml
records the check: one row per setting, with a hash of the text as it was checked, the sources and
the date. A reworded help text has a new hash, so it fails here until someone checks the new
sentences against their sources and updates the row. The table also shows a reader where each
explanation comes from."""

from __future__ import annotations

import datetime
import hashlib
import re
import subprocess
import tomllib

from clarity_chat.profiles import SETTING_HELP
from tests.conftest import REPO

TABLE = "tests/teaching_checked.toml"
# A file in this repo and its line or lines: "src/clarity_chat/session.py:1664" or "…:271-286".
REPO_LINE = re.compile(r"(?P<path>[^:\s]+):(?P<first>[0-9]+)(-(?P<last>[0-9]+))?")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def rows() -> dict:
    return tomllib.loads((REPO / TABLE).read_text(encoding="utf-8"))


def test_every_help_text_has_a_row_for_its_words_as_they_read():
    table = rows()
    unchecked = [
        f"{name}: sha256 {digest(text)}"
        + (f", the row has {table[name]['sha256']}" if name in table else ", no row")
        for name, text in SETTING_HELP.items()
        if table.get(name, {}).get("sha256") != digest(text)
    ]
    assert not unchecked, (
        f"These settings' help texts weren't checked as they read now. Check each sentence "
        f"against its sources (the library's docs, the paper, the model card or the code), then "
        f"update the setting's row in {TABLE}: its sha256, sources and checked date.\n"
        + "\n".join(unchecked)
    )


def test_every_row_names_a_setting():
    gone = sorted(set(rows()) - set(SETTING_HELP))
    assert not gone, f"{TABLE} has rows for settings with no help text; take them out: " + (
        ", ".join(gone)
    )


def test_every_row_has_its_hash_sources_and_date():
    tracked = set(
        subprocess.run(
            ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    )
    wrong = []
    for name, row in rows().items():
        if set(row) != {"sha256", "sources", "checked"}:
            wrong.append(f"{name}: keys {sorted(row)}, not checked, sha256 and sources")
            continue
        if not re.fullmatch(r"[0-9a-f]{16}", row["sha256"]):
            wrong.append(f"{name}: sha256 {row['sha256']!r} isn't 16 hex characters")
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
