"""The demo video's cards (tools/demo-video/cards.py): their text, wrapping and layout, read
with a made-up measure, since Pillow isn't one of Clarity's dependencies. The pilot checks
the drawn cards."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


cards = load("demo_cards", REPO / "tools" / "demo-video" / "cards.py")


def measure(text: str, font: str) -> float:
    """10 pixels a character in every font."""
    return 10.0 * len(text)


def test_a_card_is_a_title_line_then_text_and_code_lines():
    text = "Install\n`curl x | sh`\n\nFrom the docs, not run here."
    assert cards.parse(text) == [
        ("title", "Install"),
        ("code", "curl x | sh"),
        ("text", "From the docs, not run here."),
    ]


def test_the_shipped_quick_start_cards_show_their_commands_as_code():
    build = load("demo_build", REPO / "tools" / "demo-video" / "build.py")
    texts = {s.name: s.card for c in build.CHAPTERS for s in c.shots if c.name == "quick-start"}
    assert ("code", build.install_command()) in cards.parse(texts["install"] or "")
    assert ("code", "uv run clarity ui") in cards.parse(texts["start"] or "")


def test_text_wraps_at_spaces():
    assert cards.wrap("one two three four", "text", 100, measure) == ["one two", "three four"]
    assert cards.wrap("short", "text", 100, measure) == ["short"]


def test_code_breaks_a_word_too_wide_for_the_card_after_a_slash_else_where_a_terminal_would():
    assert cards.wrap("curl https://example.org/abc | sh", "code", 100, measure) == [
        "curl",
        "https://ex",
        "ample.org/",
        "abc | sh",
    ]
    # Not after a scheme's slashes or a path's first slash, such as "~/": none should stand alone.
    assert cards.wrap("cat /averyveryverylongname/file", "code", 150, measure) == [
        "cat",
        "/averyveryveryl",
        "ongname/file",
    ]
    assert cards.wrap("cat ~/averyveryverylongname/file", "code", 150, measure) == [
        "cat",
        "~/averyveryvery",
        "longname/file",
    ]
    assert cards.wrap("curl https://example.org/v1/install.sh | sh", "code", 250, measure) == [
        "curl",
        "https://example.org/v1/",
        "install.sh | sh",
    ]


def test_a_command_wraps_before_an_option_so_it_keeps_its_arguments():
    assert cards.wrap("run --in a.txt --as one two", "code", 200, measure) == [
        "run --in a.txt",
        "--as one two",
    ]
    assert cards.wrap("curl -s https://x -o out.txt", "code", 200, measure) == [
        "curl -s https://x",
        "-o out.txt",
    ]
    # Output has no options, and text never moves one.
    assert cards.wrap("Wrote one file to a folder", "code", 200, measure) == [
        "Wrote one file to a",
        "folder",
    ]
    assert cards.wrap("Use --as one two three", "text", 200, measure) == [
        "Use --as one two",
        "three",
    ]


def test_a_negative_number_is_an_option_s_value_not_an_option():
    assert cards.wrap("clarity set --scale -1.0 brief-vector", "code", 200, measure) == [
        "clarity set",
        "--scale -1.0",
        "brief-vector",
    ]


def test_a_text_word_too_wide_for_the_card_is_refused_not_clipped():
    with pytest.raises(ValueError, match="'unbreakableword' is wider than the card"):
        cards.wrap("an unbreakableword", "text", 100, measure)


def test_layout_centres_the_block_and_starts_each_line_at_the_margin():
    placed = cards.layout("Title\nsome words here", measure, width=150, height=300, margin=25)
    title, text = cards.SIZES["title"][1], cards.SIZES["text"][1]
    top = (300 - (title + cards.GAP + 2 * text)) // 2
    ink, muted = cards.COLOURS["ink"], cards.COLOURS["muted"]
    assert placed == [
        cards.Placed("Title", "title", 25, top, ink),
        cards.Placed("some words", "text", 25, top + title + cards.GAP, muted),
        cards.Placed("here", "text", 25, top + title + cards.GAP + text, muted),
    ]


def test_consecutive_code_lines_are_one_block_as_a_terminal_shows_them():
    """A command and its output read as one block: no gap between code lines, a gap after."""
    placed = cards.layout("T\n`$ cmd`\n`out`\nwords", measure, width=150, height=400, margin=25)
    title, code = cards.SIZES["title"][1], cards.SIZES["code"][1]
    ys = [p.y for p in placed]
    assert ys[2] - ys[1] == code
    assert ys[3] - ys[2] == code + cards.GAP
    assert ys[1] - ys[0] == title + cards.GAP


def test_a_code_line_keeps_its_indent_as_a_terminal_prints_it():
    placed = cards.layout("T\n`  1. a part`", measure, width=400, height=300, margin=25)
    assert placed[1].text == "  1. a part"


def test_layout_refuses_a_card_taller_than_the_frame():
    with pytest.raises(ValueError, match="taller than the card"):
        cards.layout("T\n" + " ".join(["word"] * 400), measure, width=400, height=300, margin=50)


def test_the_title_card_names_the_commit_and_says_when_the_tree_was_dirty():
    assert cards.title_text("Quick start", "0123456789abcdef", dirty=False) == (
        "Clarity\nQuick start\nAt commit 0123456789ab"
    )
    assert cards.title_text("Quick start", "0123456789abcdef", dirty=True) == (
        "Clarity\nQuick start\nAt commit 0123456789ab, with uncommitted changes"
    )


def test_a_cut_card_says_what_was_cut_and_how_long_it_ran():
    assert cards.cut_text("model start", 41.6) == "Cut\nmodel start: 42 seconds left out"
    assert cards.cut_text("model start", 1.2) == "Cut\nmodel start: 1 second left out"
    assert cards.cut_text("vector make", 0.3) == "Cut\nvector make: under a second left out"
    assert cards.cut_text("vector make", 0.7) == "Cut\nvector make: under a second left out"


class FakeFont:
    def __init__(self, fail: bool):
        self.fail = fail

    def truetype(self, path: str, size: int):
        if self.fail:
            raise OSError("unknown file format")
        return (Path(path).name, size)


def test_fonts_load_from_the_pages_own_files_or_stop_with_why():
    fonts = cards.load_fonts(FakeFont(fail=False))
    assert fonts["title"] == ("IBMPlexSans-SemiBold.woff2", cards.SIZES["title"][0])
    assert fonts["code"] == ("IBMPlexMono-Regular.woff2", cards.SIZES["code"][0])
    assert all(path.is_file() for path, _ in cards.FONTS.values())
    with pytest.raises(SystemExit, match="IBMPlexSans-SemiBold.woff2.*unknown file format"):
        cards.load_fonts(FakeFont(fail=True))


def shots(tmp_path: Path, cli_text: str) -> Path:
    path = tmp_path / "shots.json"
    chapter = {
        "name": "made-up",
        "title": "Made up",
        "shots": [
            {"name": "intro", "steps": [], "card": "Hello\nA made-up card."},
            {"name": "page", "steps": ["wait #send"]},
            {"name": "cli", "steps": [], "card": cli_text},
        ],
    }
    path.write_text(json.dumps({"chapters": [chapter], "pending": {}}), encoding="utf-8")
    return path


def take(tmp_path: Path, state: dict | None) -> Path:
    """The takes folder, with made-up-chapter's take and its commit.json, or none."""
    takes = tmp_path / "takes"
    (takes / "made-up").mkdir(parents=True)
    if state is not None:
        (takes / "made-up" / "commit.json").write_text(json.dumps(state), encoding="utf-8")
    return takes


def test_main_draws_each_chapters_title_card_and_its_card_shots(tmp_path, monkeypatch):
    """The title card names the commit the take was recorded at, from its commit.json."""
    drawn = []
    monkeypatch.setattr(cards, "render", lambda text, path: drawn.append((text, path)))
    state = {"commit": "0123456789abcdef", "dirty": False}
    monkeypatch.setattr(cards, "TAKES", take(tmp_path, state))
    monkeypatch.setattr(cards, "OUT", tmp_path / "out")
    monkeypatch.setattr(cards, "SHOTS", shots(tmp_path, "Commands\n`clarity --help`"))
    assert cards.main([]) == 0
    where = tmp_path / "out" / "cards" / "made-up"
    assert drawn == [
        ("Clarity\nMade up\nAt commit 0123456789ab", where / "title.png"),
        ("Hello\nA made-up card.", where / "intro.png"),
        ("Commands\n`clarity --help`", where / "cli.png"),
    ]


def test_main_draws_no_title_card_for_a_chapter_with_no_take_yet(tmp_path, monkeypatch, capsys):
    """Its card shots can be read before the take; the title card would name a guess."""
    drawn = []
    monkeypatch.setattr(cards, "render", lambda text, path: drawn.append((text, path)))
    monkeypatch.setattr(cards, "TAKES", take(tmp_path, None))
    monkeypatch.setattr(cards, "OUT", tmp_path / "out")
    monkeypatch.setattr(cards, "SHOTS", shots(tmp_path, "Commands\n`clarity --help`"))
    assert cards.main([]) == 0
    assert [path.name for _, path in drawn] == ["intro.png", "cli.png"]
    assert "cards: made-up has no take yet, so no title card" in capsys.readouterr().err


def test_main_refuses_a_card_with_no_text_yet(tmp_path, monkeypatch, capsys):
    drawn = []
    monkeypatch.setattr(cards, "render", lambda text, path: drawn.append((text, path)))
    monkeypatch.setattr(cards, "TAKES", take(tmp_path, None))
    monkeypatch.setattr(cards, "OUT", tmp_path / "out")
    monkeypatch.setattr(cards, "SHOTS", shots(tmp_path, ""))
    assert cards.main([]) == 2
    assert drawn == []
    assert "made-up/cli has no text yet" in capsys.readouterr().err


def set_up(tmp_path: Path, said: list[dict] | None) -> Path:
    """made-up's cli card as a setup card, and the setup's folder, with what it said."""
    path = shots(tmp_path, "Made up\n`/track brief made-up-profile`\nA line after.")
    written = json.loads(path.read_text(encoding="utf-8"))
    written["chapters"][0]["shots"][2]["setup"] = "track"
    path.write_text(json.dumps(written), encoding="utf-8")
    setup = tmp_path / "setup"
    (setup / "made-up").mkdir(parents=True)
    if said is not None:
        lines = "".join(json.dumps(line) + "\n" for line in said)
        (setup / "made-up" / "setup.jsonl").write_text(lines, encoding="utf-8")
    return setup


def test_a_setup_card_quotes_what_its_command_printed_under_it(tmp_path, monkeypatch):
    """The card shows the setup run's own lines, as the terminal printed them, not a
    paraphrase: those of its command alone, in order."""
    drawn = []
    monkeypatch.setattr(cards, "render", lambda text, path: drawn.append((text, path)))
    monkeypatch.setattr(cards, "TAKES", take(tmp_path, None))
    monkeypatch.setattr(cards, "OUT", tmp_path / "out")
    said = [
        {"command": "vector", "text": "Made up by the make."},
        {"command": "track", "text": "Made up first."},
        {"command": "track", "text": "Made up second."},
    ]
    monkeypatch.setattr(cards, "SETUP", set_up(tmp_path, said), raising=False)
    monkeypatch.setattr(cards, "SHOTS", tmp_path / "shots.json")
    assert cards.main([]) == 0
    assert drawn[-1] == (
        "Made up\n`/track brief made-up-profile`\n`Made up first.`\n`Made up second.`\n"
        "A line after.",
        tmp_path / "out" / "cards" / "made-up" / "cli.png",
    )


def test_a_setup_card_waits_for_its_setup(tmp_path, monkeypatch, capsys):
    drawn = []
    monkeypatch.setattr(cards, "render", lambda text, path: drawn.append((text, path)))
    monkeypatch.setattr(cards, "TAKES", take(tmp_path, None))
    monkeypatch.setattr(cards, "OUT", tmp_path / "out")
    monkeypatch.setattr(cards, "SETUP", set_up(tmp_path, None), raising=False)
    monkeypatch.setattr(cards, "SHOTS", tmp_path / "shots.json")
    assert cards.main([]) == 2
    assert drawn == []
    assert "cards: made-up/cli waits for its setup: demo_record.py setup made-up" in (
        capsys.readouterr().err
    )
