"""The demo video's cards: a title card for each chapter, the card shots in shots.json, and
the cut cards the assembler asks for, drawn in the page's own IBM Plex fonts.

    uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/cards.py [CHAPTER ...]

writes tools/demo-video/out/cards/CHAPTER/SHOT.png at the recorder's viewport size. A card's
first line is its title, and each line after it a paragraph; a line in backticks is code, in
the mono font, and consecutive code lines are one block, as a command and its output are in
a terminal. The title card names the commit the chapter's take was recorded at, from its
commit.json in /Users/Shared/clarity-demo/takes/CHAPTER/; a chapter with no take yet gets
no title card, and a line says so. A setup card quotes what its command printed in the
chapter's setup run, from setup.jsonl in /Users/Shared/clarity-demo/setup/CHAPTER/, as code
lines under the command's own; it waits for that run. Pillow is imported only to draw, so
the tests read the layout without it.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"
TAKES = Path("/Users/Shared/clarity-demo/takes")
SETUP = Path("/Users/Shared/clarity-demo/setup")

WIDTH, HEIGHT, MARGIN = 1280, 900, 96  # the recorder's viewport, so cards and frames match
GAP = 24  # between paragraphs
FONT_DIR = REPO / "src" / "clarity_chat" / "web_static" / "fonts"
SIZES = {"title": (48, 64), "text": (30, 44), "code": (26, 38)}  # font size, line height
FONTS = {
    "title": (FONT_DIR / "ibm-plex-sans" / "IBMPlexSans-SemiBold.woff2", SIZES["title"][0]),
    "text": (FONT_DIR / "ibm-plex-sans" / "IBMPlexSans-Regular.woff2", SIZES["text"][0]),
    "code": (FONT_DIR / "ibm-plex-mono" / "IBMPlexMono-Regular.woff2", SIZES["code"][0]),
}
# The page's light theme (clarity-ds.css's --paper, --ink and --muted), in sRGB.
COLOURS = {"paper": "#f8f3e6", "ink": "#0e1218", "muted": "#4f565e"}
INK = {"title": "ink", "text": "muted", "code": "ink"}
OPTION = re.compile(r"-[-A-Za-z]")  # "-1.0" is a value

Measure = Callable[[str, str], float]  # (text, font kind) -> width in pixels


@dataclass(frozen=True)
class Placed:
    text: str
    font: str
    x: int
    y: int
    colour: str


def parse(text: str) -> list[tuple[str, str]]:
    """Each line as (kind, text): the first is the title, a line in backticks is code."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    out = [("title", lines[0])] if lines else []
    for line in lines[1:]:
        code = len(line) > 1 and line.startswith("`") and line.endswith("`")
        out.append(("code", line[1:-1]) if code else ("text", line))
    return out


def wrap(text: str, font: str, width: int, measure: Measure) -> list[str]:
    """Greedy at spaces; a command wraps before its last option instead, when that keeps
    the option and its arguments on one line. A word wider than the card is refused if it's
    text: a clipped word would show something else. If it's code, it breaks after its last
    slash that fits, past a scheme's "//" and a path's first "/", so a link keeps its parts
    whole, and where no slash fits, where a terminal would."""
    lines: list[str] = []
    line = ""
    for word in text.split(" "):
        joined = f"{line} {word}" if line else word
        if measure(joined, font) <= width:
            line = joined
            continue
        if line:
            words = line.split(" ")
            option = max((n for n, w in enumerate(words) if n and OPTION.match(w)), default=0)
            moved = " ".join([*words[option:], word])
            if font == "code" and option and measure(moved, font) <= width:
                lines.append(" ".join(words[:option]))
                line = moved
                continue
            lines.append(line)
            line = ""
        while measure(word, font) > width:
            if font != "code":
                raise ValueError(f"{word!r} is wider than the card")
            cut = max(n for n in range(1, len(word) + 1) if measure(word[:n], font) <= width)
            scheme = word.find("://")  # no break inside it, nor after a path's first slash
            start = scheme + 3 if scheme >= 0 else word.find("/") + 1
            cut = word.rfind("/", start, cut) + 1 or cut
            lines.append(word[:cut])
            word = word[cut:]
        line = word
    return [*lines, line] if line else lines


def layout(
    text: str, measure: Measure, width: int = WIDTH, height: int = HEIGHT, margin: int = MARGIN
) -> list[Placed]:
    """Every line at the left margin, the block centred top to bottom."""
    rows = []
    for kind, part in parse(text):
        # A code line keeps its indent, as a terminal prints it, on each line it wraps to.
        indent = part[: len(part) - len(part.lstrip(" "))] if kind == "code" else ""
        room = width - 2 * margin - measure(indent, kind)
        rows.append(
            [(kind, indent + line) for line in wrap(part[len(indent) :], kind, room, measure)]
        )
    # Consecutive code lines are one block, a command and its output; other rows have a gap.
    gaps = [0 if a[0][0] == b[0][0] == "code" else GAP for a, b in pairwise(rows)]
    tall = sum(SIZES[k][1] for row in rows for k, _ in row) + sum(gaps)
    if tall > height - 2 * margin:
        raise ValueError(
            f"the text is {tall} px tall, taller than the card's {height - 2 * margin}"
        )
    y = (height - tall) // 2
    placed = []
    for row, gap in zip(rows, [*gaps, 0], strict=True):
        for kind, line in row:
            placed.append(Placed(line, kind, margin, y, COLOURS[INK[kind]]))
            y += SIZES[kind][1]
        y += gap
    return placed


def title_text(title: str, commit: str, dirty: bool) -> str:
    return f"Clarity\n{title}\nAt commit {commit[:12]}" + (
        ", with uncommitted changes" if dirty else ""
    )


def cut_text(label: str, seconds: float) -> str:
    n = round(seconds)
    length = "under a second" if seconds < 1 else f"{n} {'second' if n == 1 else 'seconds'}"
    return f"Cut\n{label}: {length} left out"


def load_fonts(image_font: Any) -> dict[str, Any]:
    """Pillow's fonts from the page's files. No fallback: a card in another font isn't the
    page's. Pillow reads WOFF2 only when its FreeType has Brotli; without it, loading stops here."""
    fonts = {}
    for kind, (path, size) in FONTS.items():
        try:
            fonts[kind] = image_font.truetype(str(path), size)
        except OSError as error:
            raise SystemExit(f"cards: can't load {path.name}: {error}") from error
    return fonts


def take_commit(chapter: str) -> tuple[str, bool] | None:
    """The commit the chapter's take was recorded at and whether the checkout had changes,
    from the recorder's commit.json; None before the take."""
    path = TAKES / chapter / "commit.json"
    if not path.is_file():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    return state["commit"], state["dirty"]


def with_setup(text: str, chapter: str, command: str) -> str | None:
    """A setup card's text with each line its command printed in the chapter's setup run
    as a code line under the command's own, as the terminal shows them; None before the
    run."""
    path = SETUP / chapter / "setup.jsonl"
    if not path.is_file():
        return None
    said = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    printed = [f"`{line['text']}`" for line in said if line["command"] == command]
    lines = text.splitlines()
    at = next(n for n, line in enumerate(lines) if line.startswith(f"`/{command} ")) + 1
    return "\n".join([*lines[:at], *printed, *lines[at:]])


def render(text: str, path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    fonts = load_fonts(ImageFont)
    image = Image.new("RGB", (WIDTH, HEIGHT), COLOURS["paper"])
    draw = ImageDraw.Draw(image)
    for p in layout(text, lambda line, kind: fonts[kind].getlength(line)):
        draw.text((p.x, p.y), p.text, font=fonts[p.font], fill=p.colour)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main(argv: list[str]) -> int:
    """Draws every card of the named chapters, or of all; refuses a card not written yet."""
    chapters = json.loads(SHOTS.read_text(encoding="utf-8"))["chapters"]
    chosen = [c for c in chapters if not argv or c["name"] in argv]
    empty = [f"{c['name']}/{s['name']}" for c in chosen for s in c["shots"] if s.get("card") == ""]
    for name in empty:
        print(f"cards: {name} has no text yet", file=sys.stderr)
    if empty:
        return 2
    texts = {}
    for c in chosen:
        for s in c["shots"]:
            if s.get("card"):
                text = (
                    s["card"] if "setup" not in s else with_setup(s["card"], c["name"], s["setup"])
                )
                if text is None:
                    print(
                        f"cards: {c['name']}/{s['name']} waits for its setup:"
                        f" demo_record.py setup {c['name']}",
                        file=sys.stderr,
                    )
                texts[c["name"], s["name"]] = text
    if None in texts.values():
        return 2
    for c in chosen:
        where = OUT / "cards" / c["name"]
        if (state := take_commit(c["name"])) is None:
            print(f"cards: {c['name']} has no take yet, so no title card", file=sys.stderr)
        else:
            render(title_text(c["title"], *state), where / "title.png")
        for s in c["shots"]:
            if (text := texts.get((c["name"], s["name"]))) is not None:
                render(text, where / f"{s['name']}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
