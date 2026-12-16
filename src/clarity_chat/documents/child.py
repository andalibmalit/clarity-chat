"""Extraction's child process: `python -I -m clarity_chat.documents.child`.

It reads a request line (JSON: the file's name and kind) and then the file's bytes on stdin,
extracts the text, and writes one JSON object on stdout: the document's units and facts, or
`{"refused": SENTENCE}`. A watchdog thread ends it past its memory cap or its own deadline,
so a parser stuck on a hostile file can't freeze Clarity or outlive it.
"""

from __future__ import annotations

import io
import json
import os
import platform
import re
import sys
import threading
import time
from html.parser import HTMLParser
from typing import Any

if sys.platform != "win32":  # Windows: no memory guard; the deadline holds
    import resource

MEMORY_EXIT = 70  # the watchdog's exit codes, which the parent turns into sentences
DEADLINE_EXIT = 71
ROOT_RECOVERY_LIMIT = 10_000  # pypdf's default, set here so a moved default can't widen it


def memory_used() -> int:
    """This process's resident memory, in bytes. On Linux, the current figure from
    /proc/self/statm: a new process's peak (getrusage) starts at its parent's, so Clarity's
    own memory would count. On macOS, the peak, which is the process's own. 0 where there's
    no way to tell (Windows)."""
    if sys.platform == "win32":
        return 0
    if sys.platform == "linux":
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def limit_address_space(memory_cap: int) -> bool:
    """On Linux, RLIMIT_AS at twice the cap, which the kernel enforces; whether it's set."""
    if sys.platform != "linux":
        return False
    resource.setrlimit(resource.RLIMIT_AS, (memory_cap * 2, memory_cap * 2))
    return True


def watch(memory_cap: int, seconds: float, interval: float = 0.02) -> bool:
    """End this process past `memory_cap` bytes or `seconds`. Polling lets memory overshoot by
    what's allocated between polls; on Linux, RLIMIT_AS stops the process at twice the cap
    as well. Returns whether that limit is set."""
    deadline = time.monotonic() + seconds
    limited = limit_address_space(memory_cap)

    def loop() -> None:
        while True:
            if memory_used() > memory_cap:
                os._exit(MEMORY_EXIT)
            if time.monotonic() > deadline:
                os._exit(DEADLINE_EXIT)
            time.sleep(interval)

    try:
        threading.Thread(target=loop, daemon=True).start()
    except RuntimeError:  # under the address-space limit, no room for the thread's stack
        if limited:
            os._exit(MEMORY_EXIT)
        raise
    return limited


# Two refusals that SENTENCES lists (insert.py imports them).
PROTECTED = (
    "{name} is protected, even if it opens without a password. Export or print it to a new "
    "PDF and use that."
)
NO_TEXT = (
    "{name} has no text Clarity can read. Its pages may be scanned images, which Clarity "
    "doesn't read. Use a PDF app's text recognition (OCR) to add the text, then use that "
    "copy."
)


class Refused(Exception):
    """A sentence for the user: what's wrong with the file, and what to do."""


def utf8(data: bytes, name: str) -> tuple[str, bool]:
    """The bytes as UTF-8 text, and whether a leading byte-order mark was removed."""
    if b"\x00" in data:
        raise Refused(f"{name} isn't text Clarity can read. {SAVE_AS}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{name} isn't UTF-8 text. {SAVE_AS}") from None
    bom = text.startswith("\ufeff")
    return (text[1:] if bom else text), bom


SAVE_AS = "Save it as PDF or as UTF-8 text and use that copy."


# Clarity's HTML rules, as docs/reference.md lists them. A read logs their version, and a
# change to what they make is a new one.
HTML_RULES = 2
HTML_SPACE = " \t\n\r\f"  # HTML's whitespace: a no-break space is kept, as text
# title, not head: a page may omit </head> (valid HTML5), and head holds no other text.
HTML_SKIPPED = {"title", "script", "style", "template", "noscript"}
HTML_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
HTML_BLOCKS = {
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption",
    "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li",
    "main", "nav", "ol", "p", "pre", "section", "table", "td", "th", "tr", "ul",
}  # fmt: skip


class HtmlText(HTMLParser):
    """Text by Clarity's HTML rules (HTML_RULES): skipped elements leave nothing; each block
    element ends a paragraph (a blank line), `br` a line; h1 to h6 become Markdown headings,
    so a saved web page gets paragraphs and titled parts; whitespace
    collapses to one space inside a line, which is then stripped, and empty lines are
    dropped; text inside `pre` is kept as written; entities are decoded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []  # "" between paragraphs
        self.line: list[str] = []
        self.skipping = 0
        self.pre = 0
        self.heading = 0  # inside h1 to h6: its level

    def end_line(self, paragraph: bool = False) -> None:
        text = "".join(self.line)
        self.line = []
        if not self.pre:  # collapsed as a whole line: whitespace around an inline tag is one
            text = re.sub(f"[{HTML_SPACE}]+", " ", text).strip(HTML_SPACE)
            if text and self.heading:
                text = f"{'#' * self.heading} {text}"
        if text:
            self.lines.append(text)
        if paragraph and self.lines and self.lines[-1]:
            self.lines.append("")

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in HTML_SKIPPED:
            self.skipping += 1
        elif not self.skipping and tag in HTML_BLOCKS:
            self.end_line(paragraph=tag != "br")
            if tag == "pre":
                self.pre += 1
            if tag in HTML_HEADINGS:
                self.heading = int(tag[1])

    def handle_endtag(self, tag: str) -> None:
        if tag in HTML_SKIPPED:
            self.skipping = max(0, self.skipping - 1)
        elif not self.skipping and tag in HTML_BLOCKS:
            self.end_line(paragraph=tag != "br")
            if tag == "pre":
                self.pre = max(0, self.pre - 1)
            if tag in HTML_HEADINGS:
                self.heading = 0

    def handle_data(self, data: str) -> None:
        if self.skipping:
            return
        self.line.append(data)


def html_text(data: bytes, name: str) -> str:
    text, _ = utf8(data, name)
    parser = HtmlText()
    parser.feed(text)
    parser.close()
    parser.end_line()
    lines = parser.lines[:-1] if parser.lines and not parser.lines[-1] else parser.lines
    return "".join(line + "\n" for line in lines)


def pdf_pages(data: bytes, name: str) -> tuple[list[str], dict]:
    """Each page's text, pypdf's plain mode, and the extractor's facts."""
    import pypdf
    from pypdf.errors import DependencyError, PdfReadError

    protected = PROTECTED.format(name=name)
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), root_object_recovery_limit=ROOT_RECOVERY_LIMIT)
    except (DependencyError, NotImplementedError) as e:  # an encryption pypdf can't open
        raise Refused(protected) from e
    encrypted = reader.is_encrypted
    # AES needs a crypto provider Clarity doesn't add: refused from the dictionary, so a
    # provider some other package installed (which would open it) changes nothing.
    if encrypted and protection(reader.trailer["/Encrypt"]) == "aes":
        raise Refused(protected)
    if encrypted and not reader.decrypt(""):
        raise Refused(f"{name} needs a password. Save a copy without one and use that.")
    try:
        pages = [page.extract_text(extraction_mode="plain") for page in reader.pages]
    except PdfReadError as e:
        if encrypted:
            raise Refused(protected) from e
        raise
    extractor = {"name": "pypdf", "version": pypdf.__version__, "mode": "plain"}
    return pages, {**extractor, "encrypted": encrypted}


def protection(encrypt: Any) -> str:
    """ "aes" or "rc4", from the encryption dictionary alone: AES needs the `cryptography`
    package, which Clarity doesn't add, so it's refused whether or not another package
    happens to have installed it."""
    encrypt = encrypt.get_object()
    if encrypt.get("/V", 0) >= 5:
        return "aes"
    filters = encrypt.get("/CF", {})
    methods = {str(f.get_object().get("/CFM", "")) for f in filters.values()}
    return "aes" if methods & {"/AESV2", "/AESV3"} else "rc4"


def can_travel(text: str, name: str) -> None:
    """Text holding a NUL or a lone surrogate can't be sent or logged as it is, and replacing
    them would change it silently."""
    if "\x00" in text or re.search("[\ud800-\udfff]", text):
        raise Refused(
            f"{name} holds characters that can't be sent as text (a NUL or a lone surrogate)."
        )


def extract(kind: str, data: bytes, name: str) -> dict:
    """The document's units and facts. Text and HTML are split into lines on "\\n" only; a
    PDF into its pages."""
    if kind == "pdf":
        pages, extractor = pdf_pages(data, name)
        if not pages:
            raise Refused(f"{name} has no pages.")
        empty = sum(1 for page in pages if not page.strip())
        if empty == len(pages):
            raise Refused(NO_TEXT.format(name=name))
        units, unit = pages, "page"
    else:
        if kind == "html":
            # html.parser is Python's own, and has changed between releases: say which ran.
            extractor = {
                "name": "clarity-html",
                "version": HTML_RULES,
                "python": platform.python_version(),
            }
            text = html_text(data, name)
        else:
            text, bom = utf8(data, name)
            extractor = {"name": "clarity-text", "version": 1, "bom_removed": bom}
        units, unit, empty = lines(text), "line", 0
        if not units:
            raise Refused(f"{name} is empty.")
    for unit_text in units:
        can_travel(unit_text, name)
    return {"unit": unit, "units": units, "extractor": extractor, "empty_units": empty}


def lines(text: str) -> list[str]:
    """Lines split on "\\n" only, each keeping its "\\n": they join into the text exactly."""
    pieces = text.split("\n")
    units = [piece + "\n" for piece in pieces[:-1]]
    return [*units, pieces[-1]] if pieces[-1] else units


def main() -> None:
    request = json.loads(sys.stdin.buffer.readline())
    limited = watch(request["memory_cap"], request["seconds"])
    # On Linux the address-space limit turns going past twice the cap into a MemoryError,
    # wherever it happens: it's the memory refusal, as the watchdog's exit is (CI at c6bd51a).
    # Without the limit (macOS, Windows), one impossible allocation isn't the process using
    # its cap: it's the reader failing.
    try:
        data = sys.stdin.buffer.read()
        try:
            answer = extract(request["kind"], data, request["name"])
        except Refused as e:
            answer = {"refused": str(e)}
        except MemoryError:
            if limited:
                raise
            answer = {"failed": "MemoryError"}
        except Exception as e:  # noqa: BLE001 - a hostile file, or the reader's bug: the
            # parent says which error, with its message (from the file's bytes, perhaps: the
            # parent escapes it and cuts it shorter still)
            answer = {"failed": type(e).__name__, "message": str(e)[:1000]}
        sys.stdout.buffer.write(json.dumps(answer).encode("ascii"))
    except MemoryError:
        if not limited:
            raise
        os._exit(MEMORY_EXIT)


if __name__ == "__main__":
    main()
