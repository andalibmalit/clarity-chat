"""Each setting's help text, and each sentence about a tracked reading that says how readings
behave, was checked against its sources, and tests/teaching_checked.toml records the check: one
row per setting or sentence, with the text as it was checked, the sources and the date.
A reworded help text no longer matches its row, so it fails here until someone checks the new
sentences against their sources and updates the row. Since the row holds the words, the table's
diff shows a reworded sentence beside its sources and date. A source in this repo is a file's
lines with a short quote from them, and fails here when the lines no longer hold the quote, so
the row can't point at other code after an edit moves it. The table also shows a reader where
each explanation comes from.

Each check is a function that takes a table, so a planted bad row shows it still fails."""

from __future__ import annotations

import datetime
import re
import tomllib

import pytest

from clarity_chat.profiles import SETTING_HELP
from clarity_chat.track import TRACK_HELP
from tests.conftest import REPO
from tests.test_comments import tracked_files

TABLE = "tests/teaching_checked.toml"
# A file in this repo and its line or lines: "src/clarity_chat/session.py:1664" or "…:271-286".
# Each comes with a quote from those lines, so an edit that moves the code shows here.
REPO_LINE = re.compile(r"(?P<path>[^:\s]+):(?P<first>[0-9]+)(-(?P<last>[0-9]+))?")
# A quote is at least this long, not counting spaces, and appears once in its file, so it can
# match only the lines it was taken from.
QUOTE_LEAST = 12


def squeezed(text: str) -> str:
    """The text with each run of spaces and newlines as one space: a quote may span lines."""
    return " ".join(text.split())


# The TRACK_HELP sentences that say how readings behave or what the try measured. Each has a
# row in the table's [track] table. The rest name a label, a value or an outcome: the three
# labels, the no-reading lines, "not finite", the try's lead and result lines, and the bar's
# solid and faint keys.
TRACK_TAUGHT = (
    "steered",
    "placed",
    "before",
    "no fraction",
    "side",
    "try read",
    "try beat",
    "try rule",
    "hollow",
)


def rows() -> dict:
    """The settings' rows."""
    table = tomllib.loads((REPO / TABLE).read_text(encoding="utf-8"))
    table.pop("track", None)
    return table


def track_rows() -> dict:
    """The rows for TRACK_HELP's sentences, by their TRACK_HELP name."""
    return tomllib.loads((REPO / TABLE).read_text(encoding="utf-8")).get("track", {})


def every_row() -> dict:
    """The settings' rows and the [track] table's, each by the name a problem is reported under."""
    return rows() | {f"track {name}": row for name, row in track_rows().items()}


def unchecked(table: dict, help_texts: dict[str, str]) -> list[str]:
    """Each help text that no row holds word for word."""
    return [
        f"{name}: the help reads {text!r}"
        + (
            f"\n  but the row has {table[name]['text']!r}"
            if "text" in table.get(name, {})
            else ", and no row has its text"
        )
        for name, text in help_texts.items()
        if table.get(name, {}).get("text") != text
    ]


def test_every_help_text_has_a_row_for_its_words_as_they_read():
    found = unchecked(rows(), SETTING_HELP)
    assert not found, (
        f"These settings' help texts weren't checked as they read now. Check each sentence "
        f"against its sources (the library's docs, the paper, the model card or the code), then "
        f"update the setting's row in {TABLE}: its text, sources and checked date.\n"
        + "\n".join(found)
    )


def test_every_track_sentence_that_teaches_has_a_row_for_its_words_as_they_read():
    found = unchecked(track_rows(), {name: TRACK_HELP[name] for name in TRACK_TAUGHT})
    assert not found, (
        f"These sentences about a tracked reading weren't checked as they read now. Check each "
        f"against its sources, then update its row under [track] in {TABLE}: its text, sources "
        "and checked date.\n" + "\n".join(found)
    )


def test_a_reworded_help_text_fails_its_row():
    table = {"top_k": {"text": "Picks only from the k likeliest tokens. 0 is off."}}
    found = unchecked(table, {"top_k": "Picks only from the k likeliest tokens. 0 is off, always."})
    assert found == [
        "top_k: the help reads 'Picks only from the k likeliest tokens. 0 is off, always.'\n"
        "  but the row has 'Picks only from the k likeliest tokens. 0 is off.'"
    ]


def test_every_row_names_a_setting():
    gone = sorted(set(rows()) - set(SETTING_HELP))
    assert not gone, f"{TABLE} has rows for settings with no help text; take them out: " + (
        ", ".join(gone)
    )
    untaught = sorted(set(track_rows()) - set(TRACK_TAUGHT))
    assert not untaught, f"{TABLE}'s [track] rows that TRACK_TAUGHT doesn't name: " + (
        ", ".join(untaught)
    )


def source_problem(source: object, tracked: set[str]) -> str | None:
    """What's wrong with a source, or None: a URL, or a tracked file's lines that hold the quote."""
    if isinstance(source, str) and source.startswith("https://"):
        return None
    if not isinstance(source, dict) or set(source) != {"lines", "quote"}:
        return f"{source!r} is neither a URL nor a file's lines and a quote"
    where = REPO_LINE.fullmatch(source["lines"])
    if not where or where["path"] not in tracked:
        return f"{source['lines']!r} isn't a tracked file's line or lines"
    lines = (REPO / where["path"]).read_text(encoding="utf-8").splitlines()
    first, last = int(where["first"]), int(where["last"] or where["first"])
    quote = squeezed(source["quote"])
    if len(quote.replace(" ", "")) < QUOTE_LEAST:
        return (
            f"{source['quote']!r} is too short to pin {source['lines']}: quote at least "
            f"{QUOTE_LEAST} characters, not counting spaces"
        )
    if (copies := squeezed("\n".join(lines)).count(quote)) > 1:
        return (
            f"{source['quote']!r} is in {where['path']} {copies} times, so it can't tell its "
            "lines from the others: quote more of them"
        )
    if last > len(lines):
        return f"{source['lines']} is past the file's {len(lines)} lines"
    if quote not in squeezed("\n".join(lines[first - 1 : last])):
        return (
            f"{source['lines']} doesn't hold {source['quote']!r}. The code moved or changed: "
            "find it, check the sentence still holds, and update the lines"
        )
    return None


def row_problems(table: dict, tracked: set[str]) -> list[str]:
    """Each row's wrong keys, date or sources."""
    wrong = []
    for name, row in table.items():
        if set(row) != {"text", "sources", "checked"}:
            wrong.append(f"{name}: keys {sorted(row)}, not checked, sources and text")
            continue
        if type(row["checked"]) is not datetime.date:
            wrong.append(f"{name}: checked {row['checked']!r} isn't a date")
        if not row["sources"]:
            wrong.append(f"{name}: no sources")
        wrong += [
            f"{name}: {problem}"
            for source in row["sources"]
            if (problem := source_problem(source, tracked))
        ]
    return wrong


def test_every_row_has_its_text_sources_and_date():
    wrong = row_problems(every_row(), set(tracked_files()))
    assert not wrong, f"{TABLE}'s rows:\n" + "\n".join(wrong)


# Sources a row mustn't have, each against a real file: README.md starts "# Clarity", and the
# Apache License says "of this License" many times.
@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("README.md:1", "is neither a URL nor a file's lines and a quote"),
        ({"lines": "README.md:1", "quote": "# Clarity"}, "is too short to pin"),
        ({"lines": "README.md:1", "quote": "a sentence not in the file"}, "doesn't hold"),
        ({"lines": "README.md:99999", "quote": "a sentence not in the file"}, "is past the file"),
        ({"lines": "nowhere.md:1", "quote": "a sentence not in the file"}, "isn't a tracked"),
        ({"lines": "LICENSE:1", "quote": "of this License"}, "times, so it can't tell"),
    ],
)
def test_a_bad_source_fails_its_row(source, problem):
    table = {"top_k": {"text": "", "sources": [source], "checked": datetime.date(2026, 1, 1)}}
    found = row_problems(table, set(tracked_files()))
    assert len(found) == 1 and found[0].startswith("top_k: ") and problem in found[0], found


# A llama.cpp source at a commit, and Transformers' docs or code at a release.
LLAMA_CPP_URL = re.compile(r"https://github\.com/ggml-org/llama\.cpp/blob/(?P<commit>[^/]+)/")
TRANSFORMERS_URL = re.compile(
    r"https://(huggingface\.co/docs/transformers|github\.com/huggingface/transformers/blob)"
    r"/v(?P<version>[^/]+)/"
)


def stale_pins(table: dict, commit: str, version: str) -> list[str]:
    """Each URL that names another llama.cpp commit or Transformers version, or none."""
    stale = []
    for name, row in table.items():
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
    return stale


def test_every_url_names_the_llama_cpp_and_transformers_clarity_pins():
    """A row's sentence was checked against llama.cpp at server.toml's commit and Transformers
    at uv.lock's version. Either one's change can change what the code does, so a pin's change
    fails here until each row that cites it is read again at the new pin."""
    commit = tomllib.loads((REPO / "server.toml").read_text(encoding="utf-8"))["llama_cpp_commit"]
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    version = next(p["version"] for p in lock["package"] if p["name"] == "transformers")
    stale = stale_pins(every_row(), commit, version)
    assert not stale, (
        f"These rows in {TABLE} were checked against another llama.cpp or Transformers than the "
        "one Clarity pins. Read each source again at the pin, then update its URL and the row's "
        "checked date:\n" + "\n".join(stale)
    )


@pytest.mark.parametrize(
    ("url", "problem"),
    [
        ("https://github.com/ggml-org/llama.cpp/blob/0000/src/a.cpp", "llama.cpp 0000, not 1111"),
        ("https://github.com/ggml-org/llama.cpp/blob/master/src/a.cpp", "llama.cpp master, not"),
        ("https://github.com/ggml-org/llama.cpp/tree/1111/src", "isn't llama.cpp's code at a"),
        ("https://huggingface.co/docs/transformers/v5.0.0/en/a", "Transformers 5.0.0, not 5.1.0"),
        ("https://huggingface.co/docs/transformers/main/en/a", "isn't Transformers' docs or code"),
    ],
)
def test_a_url_off_the_pins_fails_its_row(url, problem):
    found = stale_pins({"top_k": {"sources": [url]}}, commit="1111", version="5.1.0")
    assert len(found) == 1 and found[0].startswith("top_k: ") and problem in found[0], found


def gloss_copies(gloss: str, files: dict[str, str]) -> list[str]:
    """The files, by path, that hold the gloss, other than profiles.py."""
    return [
        path
        for path, text in files.items()
        if path != "src/clarity_chat/profiles.py" and gloss in text
    ]


def test_no_other_source_file_copies_the_token_gloss():
    """max_tokens' help says what a token is, and Details' note under a shaded reply says it
    too. Both take the words from profiles.TOKEN_GLOSS, so max_tokens' row checks them once."""
    said = re.search(r"\(a token is (.+?)\)", SETTING_HELP["max_tokens"])
    assert said, "max_tokens' help no longer says what a token is"
    gloss = said[1]
    files = {
        path: (REPO / path).read_text(encoding="utf-8", errors="replace")
        for path in tracked_files()
        if path.startswith("src/")
    }
    assert "src/clarity_chat/profiles.py" in files, "the list of source files is empty"
    copies = gloss_copies(gloss, files)
    assert not copies, (
        f"These files copy max_tokens' token gloss ({gloss!r}); use profiles.TOKEN_GLOSS: "
        + ", ".join(copies)
    )


def test_a_copied_gloss_fails():
    files = {
        "src/clarity_chat/profiles.py": "TOKEN_GLOSS = 'a short piece of text'",
        "src/clarity_chat/web_templates/details.html": "Per token: a short piece of text.",
        "src/clarity_chat/web.py": "token_gloss=TOKEN_GLOSS",
    }
    found = gloss_copies("a short piece of text", files)
    assert found == ["src/clarity_chat/web_templates/details.html"]
