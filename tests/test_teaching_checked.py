"""Each setting's help text was checked against its sources, and tests/teaching_checked.toml
records the check: one row per setting, with the text as it was checked, the sources and the date.
A reworded help text no longer matches its row, so it fails here until someone checks the new
sentences against their sources and updates the row. Since the row holds the words, the table's
diff shows a reworded sentence beside its sources and date. A source in this repo is a file's
lines with a short quote from them, and fails here when the lines no longer hold the quote, so
the row can't point at other code after an edit moves it. The table also shows a reader where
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
# Each comes with a quote from those lines, so an edit that moves the code shows here.
REPO_LINE = re.compile(r"(?P<path>[^:\s]+):(?P<first>[0-9]+)(-(?P<last>[0-9]+))?")
# A quote is at least this long, not counting spaces, and appears once in its file, so it can
# match only the lines it was taken from.
QUOTE_LEAST = 12


def tracked_files() -> set[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return set(out.stdout.splitlines())


def squeezed(text: str) -> str:
    """The text with each run of spaces and newlines as one space: a quote may span lines."""
    return " ".join(text.split())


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
            if isinstance(source, str) and source.startswith("https://"):
                continue
            if not isinstance(source, dict) or set(source) != {"lines", "quote"}:
                wrong.append(f"{name}: {source!r} is neither a URL nor a file's lines and a quote")
                continue
            where = REPO_LINE.fullmatch(source["lines"])
            if not where or where["path"] not in tracked:
                wrong.append(f"{name}: {source['lines']!r} isn't a tracked file's line or lines")
                continue
            lines = (REPO / where["path"]).read_text(encoding="utf-8").splitlines()
            first, last = int(where["first"]), int(where["last"] or where["first"])
            quote = squeezed(source["quote"])
            if len(quote.replace(" ", "")) < QUOTE_LEAST:
                wrong.append(
                    f"{name}: {source['quote']!r} is too short to pin {source['lines']}: quote "
                    f"at least {QUOTE_LEAST} characters, not counting spaces"
                )
            elif (copies := squeezed("\n".join(lines)).count(quote)) > 1:
                wrong.append(
                    f"{name}: {source['quote']!r} is in {where['path']} {copies} times, so it "
                    "can't tell its lines from the others: quote more of them"
                )
            elif last > len(lines):
                wrong.append(f"{name}: {source['lines']} is past the file's {len(lines)} lines")
            elif quote not in squeezed("\n".join(lines[first - 1 : last])):
                wrong.append(
                    f"{name}: {source['lines']} doesn't hold {source['quote']!r}. The code moved "
                    "or changed: find it, check the sentence still holds, and update the lines"
                )
    assert not wrong, f"{TABLE}'s rows:\n" + "\n".join(wrong)


# A llama.cpp source at a commit, and Transformers' docs or code at a release.
LLAMA_CPP_URL = re.compile(r"https://github\.com/ggml-org/llama\.cpp/blob/(?P<commit>[^/]+)/")
TRANSFORMERS_URL = re.compile(
    r"https://(huggingface\.co/docs/transformers|github\.com/huggingface/transformers/blob)"
    r"/v(?P<version>[^/]+)/"
)


def test_every_url_names_the_llama_cpp_and_transformers_clarity_pins():
    """A row's sentence was checked against llama.cpp at server.toml's commit and Transformers
    at uv.lock's version. Either one's change can change what the code does, so a pin's change
    fails here until each row that cites it is read again at the new pin."""
    commit = tomllib.loads((REPO / "server.toml").read_text(encoding="utf-8"))["llama_cpp_commit"]
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    version = next(p["version"] for p in lock["package"] if p["name"] == "transformers")
    stale = []
    for name, row in rows().items():
        for source in row["sources"]:
            if not isinstance(source, str):
                continue
            llama = LLAMA_CPP_URL.match(source)
            if "llama.cpp" in source and not llama:
                stale.append(f"{name}: {source} isn't llama.cpp's code at a commit")
            elif llama and llama["commit"] != commit:
                stale.append(f"{name}: llama.cpp {llama['commit']}, not {commit}")
            hf = TRANSFORMERS_URL.match(source)
            if "/transformers" in source and not hf:
                stale.append(f"{name}: {source} isn't Transformers' docs or code at a release")
            elif hf and hf["version"] != version:
                stale.append(f"{name}: Transformers {hf['version']}, not {version}")
    assert not stale, (
        f"These rows in {TABLE} were checked against another llama.cpp or Transformers than the "
        "one Clarity pins. Read each source again at the pin, then update its URL and the row's "
        "checked date:\n" + "\n".join(stale)
    )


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
