"""The demo video's assembly (tools/demo-video/assemble.py): the stills and their durations,
where each narration line plays, the ffmpeg and ffprobe commands, the captions and the
chapter marks. ffmpeg is faked; the times, frames and narration are made up."""

from __future__ import annotations

import importlib.util
import json
import os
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


asm = load("demo_assemble", REPO / "tools" / "demo-video" / "assemble.py")
Still = asm.Still
FRAMES = [(float(t), Path(f"f{t}.jpg")) for t in range(5)]


def test_page_stills_hold_each_frame_until_the_next_and_put_a_card_in_place_of_a_cut():
    cut = Path("cut.png")
    assert asm.page_stills(FRAMES, 0.0, 5.0, [(1.5, 3.5, cut)]) == [
        Still(Path("f0.jpg"), 1.0),
        Still(Path("f1.jpg"), 0.5),
        Still(cut, asm.CUT_SECONDS),
        Still(Path("f3.jpg"), 0.5),
        Still(Path("f4.jpg"), 1.0),
    ]


def test_page_stills_refuse_a_shot_that_starts_before_any_frame():
    with pytest.raises(ValueError, match="no frame at 0.00 s"):
        asm.page_stills(FRAMES[1:], 0.0, 2.0, [])


def test_a_held_frame_before_any_frame_is_refused_not_taken_from_the_end():
    """A line at the very start of a shot with no frame yet holds nothing: the frame before
    it would be the take's last."""
    with pytest.raises(ValueError, match="no frame at 0.00 s"):
        asm.page_plan(FRAMES[1:], 0.0, 0.0, [], [0.0], [1.0])


def held(stills: list) -> list[tuple[str, float]]:
    return [(s.path.name, round(s.seconds, 6)) for s in stills]


def test_a_line_waits_at_its_step_until_the_line_before_it_ends():
    """The page plays to the step a line's cue names, and the frame there holds until the
    earlier line and the gap are over, so the line plays over the screen it describes."""
    stills, at, length = asm.page_plan(FRAMES, 0.0, 5.0, [], [0.0, 2.5], [3.0, 1.0])
    assert held(stills) == [
        ("f0.jpg", 1.5),  # LEAD, then the page from 0.0
        ("f1.jpg", 1.0),
        ("f2.jpg", 1.9),  # 0.5 to the step, 0.9 held for the first line, 0.5 after it
        ("f3.jpg", 1.0),
        ("f4.jpg", 1.0),
    ]
    assert [round(x, 6) for x in at] == [0.5, 3.9]  # 3.9: the first line's end and GAP
    assert round(length, 6) == 6.4


def test_a_line_whose_step_comes_after_the_line_before_it_starts_with_its_step():
    """No hold then: the page runs on, and the line starts as its step does, here the step
    a cut card stands in for."""
    cut = Path("cut.png")
    stills, at, length = asm.page_plan(FRAMES, 0.0, 5.0, [(1.5, 3.5, cut)], [0.0, 1.5], [0.5, 4.0])
    assert held(stills) == [
        ("f0.jpg", 1.5),
        ("f1.jpg", 0.5),
        ("cut.png", asm.CUT_SECONDS),
        ("f3.jpg", 0.5),
        ("f4.jpg", 1.5),  # held to the second line's end and TAIL: 2.0 + 4.0 + 0.5
    ]
    assert [round(x, 6) for x in at] == [0.5, 2.0]
    assert round(length, 6) == 6.5


def test_a_hold_keeps_the_frame_before_its_step_until_the_lines_before_it_end():
    """A cue no line names, such as one on the step that closes a panel, holds the page
    there, so the last line about the panel doesn't play over the page behind it."""
    stills, at, length = asm.page_plan(FRAMES, 0.0, 5.0, [], [0.0], [3.0], holds=[2.5])
    assert held(stills) == [
        ("f0.jpg", 1.5),
        ("f1.jpg", 1.0),
        ("f2.jpg", 1.9),  # 0.5 to the hold, 0.9 more until the line ends and GAP, 0.5 after
        ("f3.jpg", 1.0),
        ("f4.jpg", 1.0),
    ]
    assert at == [0.5]
    assert round(length, 6) == 6.4


def test_a_chapter_plan_holds_at_a_cue_no_line_names(tmp_path):
    shot = {
        "name": "page",
        "cues": {"close": 1},
        "narration": [{"text": "A panel.", "source": "screen", "cue": None}],
    }
    events = [
        {"t": 10.0, "event": "shot", "shot": "page"},
        {"t": 10.0, "event": "step", "shot": "page", "n": 0},
        {"t": 11.0, "event": "step", "shot": "page", "n": 1},
        {"t": 12.0, "event": "end"},
    ]
    frames = [(10.0, Path("f10.jpg")), (11.5, Path("f11.jpg"))]
    plan = asm.chapter_plan(
        {**chapter(), "shots": [shot]}, frames, events, {"page-1": 3.0}, tmp_path, tmp_path
    )
    assert plan.stills[1:] == [
        Still(Path("f10.jpg"), 4.4),  # LEAD, 1.0 to the close, held to 3.9, 0.5 after
        Still(Path("f11.jpg"), 0.5),
    ]


def test_a_chapter_plan_refuses_a_take_with_no_step_a_cue_names(tmp_path):
    shot = {
        "name": "page",
        "cues": {"enter": 1},
        "narration": [{"text": "Enter sends it.", "source": "screen", "cue": "enter"}],
    }
    made = {**chapter(), "shots": [shot]}
    events = [
        {"t": 10.0, "event": "shot", "shot": "page"},
        {"t": 10.5, "event": "step", "shot": "page", "n": 0},
        {"t": 12.0, "event": "end"},
    ]
    with pytest.raises(
        ValueError, match="page line 1: the take has no step 1, which cue 'enter' names"
    ):
        asm.chapter_plan(made, FRAMES, events, {"page-1": 1.0}, tmp_path, tmp_path)


def shown_at(stills: list[Still], x: float) -> Path:
    """The still on screen x seconds into the clip."""
    t = 0.0
    for still in stills:
        t += still.seconds
        if x < t:
            return still.path
    raise AssertionError(f"the clip ends before {x} s")


def cued(steps: list[float], cue: int, cut: tuple[float, float] | None = None) -> tuple:
    """A shot whose one line plays from step `cue`, its steps at these take times, and the
    events a take would log for it, ending at 13.0."""
    shot = {
        "name": "page",
        "cues": {"it": cue},
        "narration": [{"text": "Text shows it.", "source": "screen", "cue": "it"}],
    }
    events = [{"t": 10.0, "event": "shot", "shot": "page"}]
    events += [{"t": t, "event": "step", "shot": "page", "n": n} for n, t in enumerate(steps)]
    if cut:
        events.append({"t": cut[0], "event": "cut", "shot": "page", "end": cut[1], "label": "x"})
    return {**chapter(), "shots": [shot]}, [*events, {"t": 13.0, "event": "end"}]


def test_a_cued_line_plays_over_the_page_once_its_step_s_result_has_settled(tmp_path):
    """The cue names the step after a wait, so the result is in the page as that step starts,
    but the screencast's frame of it lands 10 to 70 ms later."""
    made, events = cued([10.0, 10.2, 12.4], cue=1)  # wait, then a pause the line cues
    frames = [(10.0, Path("before.jpg")), (10.213, Path("result.jpg")), (12.45, Path("x.jpg"))]
    plan = asm.chapter_plan(made, frames, events, {"page-1": 1.0}, tmp_path, tmp_path)
    ((_, start),) = plan.voice
    assert shown_at(plan.stills, start) == Path("result.jpg")


@pytest.mark.parametrize("comes", ["step", "cut", "end"])
def test_a_cued_line_starts_over_the_page_before_the_next_step(tmp_path, comes):
    """A cue on an action, with the next step, a cut or the shot's end 30 ms on: the line
    plays over the page as it is when that comes, not 0.3 s on."""
    cut = (10.23, 11.5) if comes == "cut" else None
    made, events = cued([10.0, 10.2] + ([10.23] if comes == "step" else []), cue=1, cut=cut)
    if comes == "end":
        events[-1]["t"] = 10.23
    frames = [(10.0, Path("before.jpg")), (10.21, Path("clicked.jpg"))]
    frames.append((10.25, Path("next.jpg")))
    plan = asm.chapter_plan(made, frames, events, {"page-1": 1.0}, tmp_path, tmp_path)
    ((_, start),) = plan.voice
    # The frame held until the line starts; with a cut there, its card follows as it does.
    assert shown_at(plan.stills, start - 0.01) == Path("clicked.jpg")


def test_a_line_cued_on_a_cut_s_step_starts_with_its_card(tmp_path):
    """The recorder logs a cut at its step's start; the line about the cut plays from it."""
    made, events = cued([10.0, 10.2, 12.4], cue=1, cut=(10.2, 12.0))
    frames = [(10.0, Path("before.jpg")), (12.1, Path("after.jpg"))]
    plan = asm.chapter_plan(made, frames, events, {"page-1": 1.0}, tmp_path, tmp_path)
    ((_, start),) = plan.voice
    assert shown_at(plan.stills, start) == tmp_path / "page-cut-0.png"


def test_a_cut_under_a_second_has_no_card_and_its_page_plays_through(tmp_path):
    """A model already loaded starts in a fraction of a second: a card saying "0 seconds
    left out" would stand in for a page that hardly changed."""
    made, events = cued([10.0, 10.2, 12.4], cue=2, cut=(10.2, 10.9))
    frames = [(10.0, Path("before.jpg")), (10.5, Path("during.jpg")), (11.0, Path("after.jpg"))]
    plan = asm.chapter_plan(made, frames, events, {"page-1": 1.0}, tmp_path, tmp_path)
    assert plan.cut_cards == []
    assert [s.path for s in plan.stills[1:]] == [
        Path("before.jpg"),
        Path("during.jpg"),
        Path("after.jpg"),
    ]


@pytest.mark.parametrize("cut", [(10.2, 10.9), (10.2, 10.4)])
def test_a_cut_a_line_is_cued_on_keeps_its_card_however_short(tmp_path, cut):
    """A line cued on a cut's step can say the video cuts there, so the card must show."""
    made, events = cued([10.0, 10.2, 12.4], cue=1, cut=cut)
    frames = [(10.0, Path("before.jpg")), (10.5, Path("during.jpg")), (11.0, Path("after.jpg"))]
    plan = asm.chapter_plan(made, frames, events, {"page-1": 1.0}, tmp_path, tmp_path)
    assert plan.cut_cards == [("x", pytest.approx(cut[1] - cut[0]), tmp_path / "page-cut-0.png")]


def chapter() -> dict:
    return {
        "name": "made-up",
        "title": "Made up",
        "shots": [
            {"name": "intro", "card": "Hi", "narration": [{"text": "A card.", "source": "screen"}]},
            {"name": "page", "narration": [{"text": "A page.", "source": "screen"}]},
        ],
    }


def test_a_chapter_is_its_title_card_then_each_shot_held_long_enough_for_its_lines(tmp_path):
    events = [
        {"t": 10.0, "event": "shot", "shot": "page"},
        {"t": 12.0, "event": "end"},
    ]
    frames = [(10.0, Path("f10.jpg")), (11.0, Path("f11.jpg"))]
    plan = asm.chapter_plan(
        chapter(), frames, events, {"intro-1": 2.0, "page-1": 3.0}, tmp_path, tmp_path
    )
    assert plan.stills == [
        Still(tmp_path / "title.png", asm.TITLE_SECONDS),
        Still(tmp_path / "intro.png", 3.0),  # LEAD + 2.0 + TAIL
        Still(Path("f10.jpg"), 1.5),  # LEAD, then the page
        Still(Path("f11.jpg"), 2.5),  # held 1.5 s more for its line and TAIL
    ]
    assert plan.voice == [(tmp_path / "intro-1.wav", 3.5), (tmp_path / "page-1.wav", 6.5)]
    assert plan.captions == [(3.5, 5.5, "A card."), (6.5, 9.5, "A page.")]
    assert plan.seconds == 10.0


def test_a_chapter_plan_gives_each_shot_s_start_in_the_clip(tmp_path):
    """The chapter's JSON carries these, so a reviewer can go straight to a shot."""
    events = [{"t": 10.0, "event": "shot", "shot": "page"}, {"t": 12.0, "event": "end"}]
    frames = [(10.0, Path("f10.jpg"))]
    plan = asm.chapter_plan(
        chapter(), frames, events, {"intro-1": 2.0, "page-1": 3.0}, tmp_path, tmp_path
    )
    assert plan.starts == {"intro": asm.TITLE_SECONDS, "page": asm.TITLE_SECONDS + 3.0}


def test_the_concat_list_gives_each_still_its_duration_and_repeats_the_last():
    stills = [Still(Path("/a/one.jpg"), 1.0), Still(Path("/a/it's.jpg"), 0.5)]
    assert asm.ffconcat(stills) == (
        "ffconcat version 1.0\n"
        "file '/a/one.jpg'\nduration 1.000\n"
        "file '/a/it'\\''s.jpg'\nduration 0.500\n"
        "file '/a/it'\\''s.jpg'\n"
    )


def test_the_encode_keeps_no_metadata_and_places_each_line_at_its_time():
    command = asm.encode(
        Path("list.txt"), [(Path("a.wav"), 3.5), (Path("b.wav"), 6.25)], Path("o.mp4"), 12.3456
    )
    joined = " ".join(command)
    assert command[0] == str(asm.FFMPEG)
    assert "-map_metadata -1" in joined and "-fflags +bitexact" in joined
    assert "[1]adelay=3500:all=1[a1];[2]adelay=6250:all=1[a2]" in joined
    assert "[a1][a2]amix=inputs=2:normalize=0[a]" in joined
    assert "-c:v libx264 -pix_fmt yuv420p" in joined and "-c:a aac" in joined
    assert command[-1] == "o.mp4"


def test_the_encode_ends_the_clip_at_its_planned_length():
    """ffmpeg 8.1 holds the concat list's repeated last file for the still before it, so
    the clip runs one still long unless -t ends it at the planned length."""
    command = asm.encode(Path("list.txt"), [(Path("a.wav"), 0.5)], Path("o.mp4"), 95.0304)
    assert command[-3:] == ["-t", "95.030", "o.mp4"]


def test_captions_are_an_srt_from_the_lines_times():
    assert asm.srt([(3.5, 5.5, "A card."), (61.25, 3723.0, "Later.")]) == (
        "1\n00:00:03,500 --> 00:00:05,500\nA card.\n\n2\n00:01:01,250 --> 01:02:03,000\nLater.\n\n"
    )


def probe(seconds: float = 10.0, tags: dict | None = None, audio: bool = True) -> dict:
    streams = [{"codec_type": "video", "codec_name": "h264", "width": 1280, "height": 900}]
    if audio:
        streams.append({"codec_type": "audio", "codec_name": "aac"})
    format_tags = {"major_brand": "isom", "encoder": "Lavf"} if tags is None else tags
    return {"format": {"duration": str(seconds), "tags": format_tags}, "streams": streams}


def test_the_probe_check_names_a_tag_a_length_or_a_stream_out_of_place():
    assert asm.probe_problems(probe(), 10.2) == []
    assert asm.probe_problems(probe(tags={"title": "x", "encoder": "Lavf"}), 10.0) == [
        "a tag ffmpeg was told to drop: title"
    ]
    assert asm.probe_problems(probe(seconds=12.0), 10.0) == ["12.00 s long, not 10.00 s"]
    assert asm.probe_problems(probe(audio=False), 10.0) == ["streams: video h264 1280x900"]


def test_the_full_video_marks_each_chapter_and_offsets_its_captions():
    assert asm.ffmetadata([("Quick start", 10.0), ("Settings", 2.5)]) == (
        ";FFMETADATA1\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=10000\ntitle=Quick start\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=10000\nEND=12500\ntitle=Settings\n"
    )
    assert asm.shifted([(1.0, 2.0, "x")], 10.0) == [(11.0, 12.0, "x")]


def test_main_refuses_a_chapter_with_no_take(tmp_path, monkeypatch, capsys):
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps({"chapters": [chapter()], "pending": {}}), encoding="utf-8")
    monkeypatch.setattr(asm, "SHOTS", shots)
    monkeypatch.setattr(asm, "TAKES", tmp_path / "takes")
    monkeypatch.setattr(asm, "run", lambda command: pytest.fail(f"ran {command}"))
    assert asm.main(["made-up"]) == 2
    assert "made-up has no take" in capsys.readouterr().err


def test_main_runs_the_guard_on_its_inputs_before_it_reads_a_take(tmp_path, monkeypatch, capsys):
    """Narration, cards and the take's cut labels reach the video; a denied term in any of
    them stops it before the first frame is read."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "shots.json").write_text(json.dumps({"chapters": [chapter()]}), encoding="utf-8")
    take = tmp_path / "takes" / "made-up"
    take.mkdir(parents=True)
    (take / "events.jsonl").write_text('{"t": 0, "label": "by jqpublic"}\n', encoding="utf-8")
    for name, value in (("OUT", out), ("SHOTS", out / "shots.json"), ("TAKES", take.parent)):
        monkeypatch.setattr(asm, name, value)
    guard = load("demo_guard", REPO / "tools" / "demo-video" / "guard.py")
    monkeypatch.setattr(
        guard, "terms", lambda: guard.Denied(anywhere={"jqpublic": "the user name"})
    )
    monkeypatch.setattr(asm, "checks", lambda: guard)
    monkeypatch.setitem(sys.modules, "cards", object())  # Pillow isn't needed to refuse
    monkeypatch.setattr(asm, "lines", lambda path: pytest.fail(f"read {path.name} first"))
    assert asm.main(["made-up"]) == 2
    assert "assemble: made-up/events.jsonl: the user name" in capsys.readouterr().err


def test_main_skips_a_take_s_transcript_which_never_reaches_the_video(
    tmp_path, monkeypatch, capsys
):
    """Clarity's output in transcript.txt was noted when the take was recorded; the
    assembler reads only what it draws, so a hit there doesn't stop the video."""
    takes = assembling(tmp_path, monkeypatch, {"made-up": CLEAN})
    (takes / "made-up" / "transcript.txt").write_text("started by jqpublic\n", encoding="utf-8")
    with pytest.raises(Reached, match="frames.jsonl"):
        asm.main(["made-up"])
    assert "transcript" not in capsys.readouterr().err


def voiced(out: Path, name: str, texts: dict[str, str]) -> None:
    """The texts tts.py voiced the chapter's clips from."""
    voice = out / "voice" / name
    voice.mkdir(parents=True, exist_ok=True)
    (voice / "texts.json").write_text(json.dumps(texts), encoding="utf-8")


class Reached(Exception):
    """main() passed its checks and read a take's frames."""


def assembling(tmp_path, monkeypatch, takes: dict[str, dict | None]) -> Path:
    """main()'s inputs in tmp_path: a chapter and take for each name, with its commit.json
    (or none) and a title card drawn after the take. Reading frames raises Reached."""
    out = tmp_path / "out"
    chapters = [{**chapter(), "name": name} for name in takes]
    out.mkdir()
    (out / "shots.json").write_text(json.dumps({"chapters": chapters}), encoding="utf-8")
    for name, state in takes.items():
        take = tmp_path / "takes" / name
        take.mkdir(parents=True)
        (take / "events.jsonl").write_text("", encoding="utf-8")
        if state is not None:
            (take / "commit.json").write_text(json.dumps(state), encoding="utf-8")
        title = out / "cards" / name / "title.png"
        title.parent.mkdir(parents=True)
        title.write_bytes(b"made up")
        os.utime(title, (2_000_000_000, 2_000_000_000))  # drawn after the take
        voiced(out, name, {"intro-1": "A card.", "page-1": "A page."})
    for name, value in (("OUT", out), ("SHOTS", out / "shots.json"), ("TAKES", tmp_path / "takes")):
        monkeypatch.setattr(asm, name, value)
    monkeypatch.setattr(asm, "SETUP", tmp_path / "setup", raising=False)
    guard = load("demo_guard", REPO / "tools" / "demo-video" / "guard.py")
    monkeypatch.setattr(guard, "terms", lambda: guard.Denied(anywhere={"jqpublic": "user"}))
    monkeypatch.setattr(asm, "checks", lambda: guard)
    monkeypatch.setitem(sys.modules, "cards", object())

    def reached(path):
        raise Reached(path.name)

    monkeypatch.setattr(asm, "lines", reached)
    return tmp_path / "takes"


def code(argv: list[str]) -> int | None:
    """main()'s exit code, or None when it got as far as a take's frames."""
    try:
        return asm.main(argv)
    except Reached:
        return None


CLEAN = {"commit": "0123456789abcdef", "dirty": False}  # made up


def test_main_runs_the_guard_on_what_a_setup_said_which_its_card_quotes(
    tmp_path, monkeypatch, capsys
):
    """A setup card quotes setup.jsonl's text as decoded, so the guard reads it so: an
    escape can't hide a term. The setup's transcript never reaches the video."""
    assembling(tmp_path, monkeypatch, {"made-up": CLEAN})
    setup = tmp_path / "setup" / "made-up"
    setup.mkdir(parents=True)
    said = '{"command": "track", "text": "By \\u006aqpublic."}\n'  # "j", escaped
    (setup / "setup.jsonl").write_text(said, encoding="utf-8")
    (setup / "transcript.txt").write_text("started by jqpublic\n", encoding="utf-8")
    assert code(["made-up"]) == 2
    err = capsys.readouterr().err
    assert "assemble: setup/made-up/setup.jsonl: user" in err
    assert "transcript" not in err


def test_main_reads_the_frames_of_takes_from_one_clean_commit(tmp_path, monkeypatch):
    assembling(tmp_path, monkeypatch, {"made-up": CLEAN, "other": CLEAN})
    assert code([]) is None


def test_main_refuses_a_take_with_no_step_a_cue_names(tmp_path, monkeypatch, capsys):
    """A take recorded before the shot list gained the cue has no step to play it from."""
    assembling(tmp_path, monkeypatch, {"made-up": CLEAN})
    shot = {
        "name": "page",
        "cues": {"enter": 1},
        "narration": [{"text": "Enter sends it.", "source": "screen", "cue": "enter"}],
    }
    shots = {"chapters": [{**chapter(), "shots": [shot]}]}
    (tmp_path / "out" / "shots.json").write_text(json.dumps(shots), encoding="utf-8")
    voice = tmp_path / "out" / "voice" / "made-up"
    voiced(tmp_path / "out", "made-up", {"page-1": "Enter sends it."})
    (voice / "durations.json").write_text(json.dumps({"page-1": 1.0}), encoding="utf-8")
    read = {
        "frames.jsonl": [{"t": 10.0, "file": "f10.jpg"}],
        "events.jsonl": [
            {"t": 10.0, "event": "shot", "shot": "page"},
            {"t": 12.0, "event": "end"},
        ],
    }
    monkeypatch.setattr(asm, "lines", lambda path: read[path.name])
    assert asm.main([]) == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "assemble: made-up: page line 1: the take has no step 1, which cue 'enter' names"
    )


def test_main_refuses_a_voice_clip_voiced_from_other_text(tmp_path, monkeypatch, capsys):
    """A line changed since tts.py ran would play its old voice under its new caption."""
    assembling(tmp_path, monkeypatch, {"made-up": CLEAN, "other": CLEAN})
    voiced(tmp_path / "out", "made-up", {"intro-1": "A card.", "page-1": "An old page."})
    (tmp_path / "out" / "voice" / "other" / "texts.json").unlink()
    assert code([]) == 2
    err = capsys.readouterr().err
    assert "assemble: made-up's page-1 was voiced from other text; run tts.py made-up" in err
    assert "assemble: other's voice has no texts.json; run tts.py other" in err


def test_main_refuses_a_take_with_no_commit_or_with_uncommitted_changes(
    tmp_path, monkeypatch, capsys
):
    """The title card names the take's commit, and a dirty tree's code isn't that commit's."""
    assembling(tmp_path, monkeypatch, {"made-up": None, "other": {**CLEAN, "dirty": True}})
    assert code([]) == 2
    err = capsys.readouterr().err
    assert "assemble: made-up's take has no commit.json; record it again" in err
    assert "assemble: other's take was recorded with uncommitted changes" in err


def test_main_refuses_takes_from_different_commits(tmp_path, monkeypatch, capsys):
    assembling(tmp_path, monkeypatch, {"made-up": CLEAN, "other": {**CLEAN, "commit": "fe" * 20}})
    assert code([]) == 2
    assert (
        "assemble: the takes are from different commits: made-up at 0123456789ab, "
        "other at fefefefefefe" in capsys.readouterr().err
    )


def test_main_refuses_a_title_card_drawn_before_its_take(tmp_path, monkeypatch, capsys):
    """A take recorded again after cards.py ran would show the earlier take's commit."""
    takes = assembling(tmp_path, monkeypatch, {"made-up": CLEAN})
    os.utime(takes / "made-up" / "commit.json", (2_000_000_100, 2_000_000_100))
    assert code([]) == 2
    assert (
        "assemble: made-up's title card was drawn before its take; run cards.py made-up"
        in capsys.readouterr().err
    )


def test_the_full_video_refuses_clips_from_different_commits(tmp_path, monkeypatch, capsys):
    """A clip assembled from an earlier take stays in out/video until it's made again."""
    chapters = [{**chapter(), "name": name} for name in ("made-up", "other")]
    for c, commit in zip(chapters, ("0123456789abcdef", "fe" * 20), strict=True):
        clip = {"seconds": 1.0, "starts": {}, "captions": [], "commit": commit}
        (tmp_path / f"{c['name']}.json").write_text(json.dumps(clip), encoding="utf-8")

    def ffmpeg(command):
        raise Reached(command[0])

    monkeypatch.setattr(asm, "run", ffmpeg)
    try:
        result = asm.full(chapters, tmp_path)
    except Reached:
        result = None  # it joined them
    assert result == 2
    assert (
        "assemble: the clips are from different commits: made-up at 0123456789ab, "
        "other at fefefefefefe; assemble them again" in capsys.readouterr().err
    )


CHAPTER_TRACK = {"codec_type": "data", "codec_name": "bin_data", "codec_tag_string": "text"}


def test_the_full_video_has_a_chapter_track_and_a_clip_has_none():
    """mp4 keeps chapter titles in a QuickTime text track, which ffprobe shows as data."""
    full = probe(10.0)
    full["streams"].append(CHAPTER_TRACK)
    full["chapters"] = [{"tags": {"title": "One"}}]
    assert asm.probe_problems(full, 10.0, ["One"]) == []
    assert asm.probe_problems(full, 10.0) == [
        "streams: video h264 1280x900, audio aac, data bin_data"
    ]
    trackless = {**probe(10.0), "chapters": full["chapters"]}
    assert asm.probe_problems(trackless, 10.0, ["One"]) == [
        "streams: video h264 1280x900, audio aac"
    ]


def test_the_full_video_is_refused_with_a_stream_tag_beyond_the_muxers():
    """The join copies the clips' stream tags, the encoder among them, unless told not to."""
    full = probe(10.0)
    full["streams"].append(CHAPTER_TRACK)
    full["chapters"] = [{"tags": {"title": "One"}}]
    for stream in full["streams"]:
        stream["tags"] = {"language": "und", "handler_name": "VideoHandler"}
    assert asm.probe_problems(full, 10.0, ["One"]) == []
    full["streams"][0]["tags"]["encoder"] = "Lavc libx264"
    assert asm.probe_problems(full, 10.0, ["One"]) == [
        "a stream tag ffmpeg was told to drop: encoder"
    ]


def joining(tmp_path, monkeypatch, titles: list[str]) -> tuple[list[dict], list[list[str]]]:
    """full()'s inputs in tmp_path: two clips from one commit, and a fake ffmpeg that writes
    its output and a fake ffprobe that reads the full video's chapters with these titles."""
    chapters = [{**chapter(), "name": n, "title": t} for n, t in (("one", "One"), ("two", "Two"))]
    for c in chapters:
        clip = {"seconds": 1.0, "starts": {}, "captions": [], "commit": "0123456789abcdef"}
        (tmp_path / f"{c['name']}.json").write_text(json.dumps(clip), encoding="utf-8")
    commands = []

    def run(command):
        commands.append(command)
        if command[0] == str(asm.FFPROBE):
            joined = probe(2.0)
            joined["streams"].append(CHAPTER_TRACK)
            return json.dumps({**joined, "chapters": [{"tags": {"title": t}} for t in titles]})
        Path(command[-1]).write_bytes(b"made up")
        return ""

    monkeypatch.setattr(asm, "run", run)
    return chapters, commands


def test_the_full_video_takes_its_chapter_titles_from_the_chapter_marks(tmp_path, monkeypatch):
    """-map_metadata -1 drops the chapter file's titles along with the clips' tags; taking
    the metadata from the chapter file, which has no other tag, keeps them."""
    chapters, commands = joining(tmp_path, monkeypatch, ["One", "Two"])
    assert asm.full(chapters, tmp_path) == 0
    join = commands[0]
    assert join[0] == str(asm.FFMPEG)
    assert join[join.index("-map_metadata") + 1] == "1"
    assert " -map_metadata:s -1 " in " ".join(join)  # not the clips' stream tags


def test_the_full_video_is_refused_when_its_chapter_titles_differ(tmp_path, monkeypatch):
    """The check that passed a video whose ten chapters had no titles."""
    chapters, _ = joining(tmp_path, monkeypatch, ["", ""])
    with pytest.raises(SystemExit, match="chapter titles '', '', not 'One', 'Two'"):
        asm.full(chapters, tmp_path)
    assert not (tmp_path / "clarity-demo.mp4").exists()
