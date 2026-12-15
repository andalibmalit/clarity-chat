"""The demo video's assembly: each chapter's take, cards and voice as one mp4 with its SRT,
then the full video with a chapter mark for each.

    uv run --no-project --python 3.12 --with pillow==11.3.0 \\
        tools/demo-video/assemble.py [CHAPTER ...]

reads the takes in /Users/Shared/clarity-demo/takes/CHAPTER/ (frames.jsonl, events.jsonl and
the frames), out/cards/ and out/voice/, and writes out/video/. ffmpeg keeps no metadata
(`-map_metadata -1`, bitexact) but the full video's chapter marks, which it takes from a
chapter file with no other tag, and ffprobe checks each file before it counts. Every still
is a PNG, frames and cards alike: the concat demuxer takes one codec. A cut event in
events.jsonl gives its start `t`, `end` and `label`; a step event gives a step's start `t`
and its number `n` in the shot list, which a narration line's cue names. Every take must
come from one commit with no uncommitted changes, as its commit.json says, with its title
card drawn after it.
"""

from __future__ import annotations

import bisect
import itertools
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "tools" / "demo-video"
OUT = HERE / "out"
SHOTS = OUT / "shots.json"
TAKES = Path("/Users/Shared/clarity-demo/takes")
SETUP = Path("/Users/Shared/clarity-demo/setup")
FFMPEG, FFPROBE = Path.home() / "homebrew/bin/ffmpeg", Path.home() / "homebrew/bin/ffprobe"

TITLE_SECONDS, CUT_SECONDS, CARD_SECONDS = 3.0, 2.5, 3.0
LEAD, GAP, TAIL = 0.5, 0.4, 0.5  # silence before a shot's first line, between lines, after
SETTLE = 0.3  # after a cued step starts: its result's frame lands 10 to 70 ms after
SHORTEST_CUT = 1.0  # a shorter cut gets no card, unless a line is cued on its step
TAGS = {"major_brand", "minor_version", "compatible_brands", "encoder"}
STREAM_TAGS = {"language", "handler_name"}  # the mp4 muxer's own, on every stream

Caption = tuple[float, float, str]


@dataclass(frozen=True)
class Still:
    path: Path
    seconds: float


@dataclass
class Plan:
    stills: list[Still] = field(default_factory=list)
    voice: list[tuple[Path, float]] = field(default_factory=list)
    captions: list[Caption] = field(default_factory=list)
    cut_cards: list[tuple[str, float, Path]] = field(default_factory=list)  # label, seconds
    starts: dict[str, float] = field(default_factory=dict)  # shot name: its start in the clip
    seconds: float = 0.0


def page_stills(
    frames: list[tuple[float, Path]],
    start: float,
    end: float,
    cuts: list[tuple[float, float, Path]],
) -> list[Still]:
    """What the page showed from start to end: each frame until the next, and in place of
    each cut's frames, its card."""
    times = [t for t, _ in frames]
    inside = [x for c0, c1, _ in cuts for x in (c0, c1)] + times
    points = sorted({start, end, *(x for x in inside if start < x < end)})
    out: list[Still] = []
    for x, y in itertools.pairwise(points):
        cut = next((c for c in cuts if c[0] <= x < c[1]), None)
        if cut:
            if x == max(cut[0], start):
                out.append(Still(cut[2], CUT_SECONDS))
            continue
        shown = bisect.bisect_right(times, x) - 1
        if shown < 0:
            raise ValueError(f"no frame at {x:.2f} s")
        path = frames[shown][1]
        if out and out[-1].path == path:
            out[-1] = Still(path, out[-1].seconds + y - x)
        else:
            out.append(Still(path, y - x))
    return out


def page_plan(
    frames: list[tuple[float, Path]],
    start: float,
    end: float,
    cuts: list[tuple[float, float, Path]],
    anchors: list[float],
    durations: list[float],
    holds: list[float] | None = None,
) -> tuple[list[Still], list[float], float]:
    """A page shot's stills, when each line starts, and its length, all from the shot's
    start in the clip. Each line has an anchor, the take's time of the step it plays from:
    the page plays to it, and the frame there holds until the line before has ended and
    GAP passed (LEAD for the first line), so a line plays over the screen it describes.
    A hold, the time of a step no line plays from, keeps its frame in the same way until
    the lines before it have ended, then the page plays on; at the same time as an anchor
    it comes after that line. After the last line the page plays on, its last still held
    until that line ends and TAIL passes."""
    times = [t for t, _ in frames]
    stills: list[Still] = []

    def show(path: Path, seconds: float) -> None:
        if stills and stills[-1].path == path:
            stills[-1] = Still(path, stills[-1].seconds + seconds)
        else:
            stills.append(Still(path, seconds))

    # Each stop: its time, and the line that starts there, or None for a hold.
    stops = sorted(
        [(x, n) for n, x in enumerate(anchors)] + [(x, None) for x in holds or []],
        key=lambda stop: (stop[0], stop[1] is None),
    )
    at: list[float] = []
    t, ready = 0.0, LEAD  # the clip's time from the shot's start; when a line may start

    def play(a: float, b: float) -> float:
        shown = page_stills(frames, a, b, cuts) if b > a else []
        for s in shown:
            show(s.path, s.seconds)
        return sum(s.seconds for s in shown)

    a = start
    for b, line in stops:
        t += play(a, b)
        a = b
        if any(c0 < b < c1 for c0, c1, _ in cuts):
            raise ValueError(f"a step starts {b:.2f} s in, inside a cut")
        if (line is not None or at) and ready > t:  # a hold before any line holds nothing
            shown = bisect.bisect_right(times, b) - 1
            if shown < 0:
                raise ValueError(f"no frame at {b:.2f} s")
            show(frames[shown][1], ready - t)
            t = ready
        if line is not None:
            at.append(t)
            ready = t + durations[line] + GAP
    t += play(a, end)
    if at and (over := at[-1] + durations[-1] + TAIL - t) > 0:
        stills[-1] = Still(stills[-1].path, stills[-1].seconds + over)
        t += over
    return stills, at, t


def chapter_plan(
    chapter: dict[str, Any],
    frames: list[tuple[float, Path]],
    events: list[dict[str, Any]],
    durations: dict[str, float],
    cards: Path,
    voice: Path,
) -> Plan:
    """The chapter's title card, then each shot, held long enough for its narration. A page
    shot's line plays from its cue's step, read from the take's step events: over the page
    SETTLE after the step starts, or as it is when the next step or a cut comes, if sooner.
    So a line cued on the pause after a wait plays over the result, and one cued on an
    action plays over the page before the action's result."""
    plan = Plan(stills=[Still(cards / "title.png", TITLE_SECONDS)])
    starts = {e["shot"]: e["t"] for e in events if e["event"] == "shot"}
    ends = sorted(e["t"] for e in events if e["event"] in ("shot", "end"))
    t = TITLE_SECONDS
    for shot in chapter["shots"]:
        plan.starts[shot["name"]] = t
        narration = shot.get("narration", [])
        keys = [f"{shot['name']}-{n}" for n in range(1, len(narration) + 1)]
        if shot.get("card"):
            speech = LEAD + sum(durations[k] for k in keys) + GAP * max(len(keys) - 1, 0) + TAIL
            stills = [Still(cards / f"{shot['name']}.png", max(speech, CARD_SECONDS))]
            at = [LEAD + sum(durations[k] + GAP for k in keys[:n]) for n in range(len(keys))]
            length = max(speech, CARD_SECONDS)
        else:
            start = starts[shot["name"]]
            end = next(x for x in ends if x > start)
            steps = {
                e["n"]: e["t"] for e in events if e["event"] == "step" and e["shot"] == shot["name"]
            }
            cued = {steps.get(shot["cues"][line["cue"]]) for line in narration if line.get("cue")}
            cued.discard(None)
            cuts = []
            for n, e in enumerate(
                e
                for e in events
                if e["event"] == "cut"
                and start <= e["t"] < end
                and (
                    e["end"] - e["t"] >= SHORTEST_CUT
                    or max((y for y in steps.values() if y <= e["t"]), default=None) in cued
                )
            ):
                path = cards / f"{shot['name']}-cut-{n}.png"
                plan.cut_cards.append((e["label"], e["end"] - e["t"], path))
                cuts.append((e["t"], e["end"], path))
            anchors = []
            for n, line in enumerate(narration, 1):
                cue = line.get("cue")
                step = None if cue is None else shot["cues"][cue]
                if step is not None and step not in steps:
                    raise ValueError(
                        f"{shot['name']} line {n}: the take has no step {step}, "
                        f"which cue {cue!r} names"
                    )
                if step is None:
                    anchors.append(start)
                else:
                    x = steps[step]  # a cut from this step on plays from its start
                    sooner = [y for y in steps.values() if y > x] + [end]
                    sooner += [c0 for c0, _, _ in cuts if c0 >= x]
                    anchors.append(min(x + SETTLE, *sooner))
            named = {line.get("cue") for line in narration}
            holds = []
            for cue, step in shot.get("cues", {}).items():
                if cue not in named:
                    if step not in steps:
                        raise ValueError(f"{shot['name']}: the take has no step {step}, "
                                         f"which cue {cue!r} names")  # fmt: skip
                    holds.append(steps[step])
            stills, at, length = page_plan(
                frames, start, end, cuts, anchors, [durations[k] for k in keys], holds
            )
        for key, line, x in zip(keys, narration, at, strict=True):
            plan.voice.append((voice / f"{key}.wav", t + x))
            plan.captions.append((t + x, t + x + durations[key], line["text"]))
        plan.stills += stills
        t += length
    plan.seconds = t
    return plan


def ffconcat(stills: list[Still]) -> str:
    """ffmpeg's concat list. The last still is named again: the demuxer drops the last
    file's duration otherwise."""

    def quoted(path: Path) -> str:
        return "'" + str(path).replace("'", "'\\''") + "'"

    lines = ["ffconcat version 1.0"]
    for s in stills:
        lines += [f"file {quoted(s.path)}", f"duration {s.seconds:.3f}"]
    return "\n".join([*lines, f"file {quoted(stills[-1].path)}"]) + "\n"


def encode(listing: Path, voice: list[tuple[Path, float]], out: Path, seconds: float) -> list[str]:
    """The ffmpeg command for one chapter: the stills at 30 fps and each line at its time,
    with no metadata and nothing that varies run to run. `-t` ends it at the planned length:
    ffmpeg 8.1 holds the list's repeated last file for the still before it."""
    inputs = [x for wav, _ in voice for x in ("-i", str(wav))]
    delays = ";".join(
        f"[{n}]adelay={round(at * 1000)}:all=1[a{n}]" for n, (_, at) in enumerate(voice, 1)
    )
    mix = "".join(f"[a{n}]" for n in range(1, len(voice) + 1))
    return [
        str(FFMPEG), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
        *inputs,
        "-filter_complex", f"{delays};{mix}amix=inputs={len(voice)}:normalize=0[a]",
        "-map", "0:v", "-map", "[a]", "-vf", "fps=30,scale=1280:900",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact",
        "-t", f"{seconds:.3f}", str(out),
    ]  # fmt: skip


def stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def srt(captions: list[Caption]) -> str:
    return "".join(
        f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}\n\n" for n, (a, b, text) in enumerate(captions, 1)
    )


def probe_problems(
    probe: dict[str, Any], seconds: float, titles: list[str] | None = None
) -> list[str]:
    """What's out of place in ffprobe's JSON for a file meant to be `seconds` long, and for
    the full video, with a chapter mark titled for each chapter."""
    problems = [
        f"a tag ffmpeg was told to drop: {tag}"
        for tag in probe["format"].get("tags", {})
        if tag not in TAGS
    ]
    length = float(probe["format"]["duration"])
    if abs(length - seconds) > 0.5:
        problems.append(f"{length:.2f} s long, not {seconds:.2f} s")
    kinds = [
        f"{s['codec_type']} {s['codec_name']}"
        + (f" {s['width']}x{s['height']}" if s["codec_type"] == "video" else "")
        for s in probe["streams"]
    ]
    chapter_track = ["data bin_data"] if titles is not None else []  # QuickTime's, for titles
    if kinds != ["video h264 1280x900", "audio aac", *chapter_track]:
        problems.append(f"streams: {', '.join(kinds)}")
    if titles is not None:  # the full video; a clip keeps the encoder's name on its video
        problems += [
            f"a stream tag ffmpeg was told to drop: {tag}"
            for s in probe["streams"]
            for tag in s.get("tags", {})
            if tag not in STREAM_TAGS
        ]
    marks = [c.get("tags", {}).get("title", "") for c in probe.get("chapters", [])]
    if titles is not None and marks != titles:
        said = ", ".join(map(repr, marks)) or "none"
        problems.append(f"chapter titles {said}, not {', '.join(map(repr, titles))}")
    return problems


def ffmetadata(chapters: list[tuple[str, float]]) -> str:
    """The full video's chapter marks, one per chapter, in milliseconds."""
    lines, t = [";FFMETADATA1"], 0.0
    for title, seconds in chapters:
        start, t = round(t * 1000), t + seconds
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={round(t * 1000)}"]
        lines.append(f"title={title}")
    return "\n".join(lines) + "\n"


def shifted(captions: list[Caption], by: float) -> list[Caption]:
    return [(a + by, b + by, text) for a, b, text in captions]


def run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def checked(path: Path, seconds: float, titles: list[str] | None = None) -> None:
    probe = json.loads(run([str(FFPROBE), "-v", "error", "-show_format", "-show_streams",
                            "-show_chapters", "-of", "json", str(path)]))  # fmt: skip
    problems = probe_problems(probe, seconds, titles)
    if problems:
        path.unlink()
        raise SystemExit(f"assemble: {path.name}: " + "; ".join(problems))


def at_commits(named: dict[str, str | None]) -> str:
    """Which names are at which commit, as "a and b at 0123456789ab, c at fefefefefefe"."""
    by: dict[str | None, list[str]] = {}
    for name, commit in named.items():
        by.setdefault(commit, []).append(name)
    return ", ".join(f"{' and '.join(names)} at {(c or 'none')[:12]}" for c, names in by.items())


def commit_problems(chosen: list[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """The one commit the chosen takes were recorded at, from each take's commit.json, and
    what stops them: a take with no commit.json, one recorded with uncommitted changes,
    takes from different commits, and a title card drawn before its take, which would
    name another commit."""
    problems, commits = [], {}
    for c in chosen:
        name, path = c["name"], TAKES / c["name"] / "commit.json"
        if not path.is_file():
            problems.append(f"{name}'s take has no commit.json; record it again")
            continue
        state = json.loads(path.read_text(encoding="utf-8"))
        commits[name] = state["commit"]
        if state["dirty"] is not False:
            problems.append(f"{name}'s take was recorded with uncommitted changes")
        title = OUT / "cards" / name / "title.png"
        if not title.is_file() or title.stat().st_mtime_ns < path.stat().st_mtime_ns:
            problems.append(f"{name}'s title card was drawn before its take; run cards.py {name}")
    if len(set(commits.values())) > 1:
        problems.append(f"the takes are from different commits: {at_commits(commits)}")
    return (next(iter(commits.values())) if commits else None), problems


def voice_problems(chosen: list[dict[str, Any]]) -> list[str]:
    """Each chosen chapter whose voice wasn't made from its lines as they are now, by the
    texts.json tts.py writes: a clip from an older line would play under the new caption."""
    problems = []
    for c in chosen:
        name, path = c["name"], OUT / "voice" / c["name"] / "texts.json"
        if not path.is_file():
            problems.append(f"{name}'s voice has no texts.json; run tts.py {name}")
            continue
        texts = json.loads(path.read_text(encoding="utf-8"))
        for shot in c["shots"]:
            for n, line in enumerate(shot.get("narration", []), 1):
                if texts.get(key := f"{shot['name']}-{n}") != line["text"]:
                    problems.append(f"{name}'s {key} was voiced from other text; run tts.py {name}")
    return problems


def checks() -> Any:
    """guard.py, beside this file, as the module the checks run from."""
    import guard

    return guard


def setup_hits(chapter: str, guard: Any, denied: Any) -> list[str]:
    """What the guard finds in what the chapter's setup printed, which its card quotes: the
    text of each line of setup.jsonl, decoded as cards.py draws it. The setup's transcript
    and files never reach the video."""
    path = SETUP / chapter / "setup.jsonl"
    if not path.is_file():
        return []
    said = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]
    return [f"setup/{chapter}/setup.jsonl: {kind}" for kind in guard.hits("\n".join(said), denied)]


def main(argv: list[str]) -> int:
    """Assembles the named chapters, or all, then the full video from every chapter."""
    chapters = json.loads(SHOTS.read_text(encoding="utf-8"))["chapters"]
    chosen = [c for c in chapters if not argv or c["name"] in argv]
    missing = [c["name"] for c in chosen if not (TAKES / c["name"] / "events.jsonl").is_file()]
    for name in missing:
        print(f"assemble: {name} has no take in {TAKES}", file=sys.stderr)
    if missing:
        return 2
    guard = checks()
    try:
        denied = guard.terms()
    except guard.Refused as e:
        print(f"assemble: {e}", file=sys.stderr)
        return 2
    found, _ = guard.check(OUT, denied)
    for c in chosen:  # the cut labels in events.jsonl reach the cards; transcript.txt doesn't
        failed, _ = guard.check(TAKES / c["name"], denied, noted=("transcript.txt",))
        found += [f"{c['name']}/{hit}" for hit in failed]
        found += setup_hits(c["name"], guard, denied)
    for line in [*guard.set_aside(denied), guard.counted(denied), *found]:
        print(f"assemble: {line}", file=sys.stderr)
    if found:
        return 2
    commit, problems = commit_problems(chosen)
    problems += voice_problems(chosen)
    for line in problems:
        print(f"assemble: {line}", file=sys.stderr)
    if problems:
        return 2
    import cards  # Pillow, for the cut cards

    video = OUT / "video"
    video.mkdir(parents=True, exist_ok=True)
    for c in chosen:
        take = TAKES / c["name"]
        frames = [(f["t"], take / "frames" / f["file"]) for f in lines(take / "frames.jsonl")]
        durations = json.loads((OUT / "voice" / c["name"] / "durations.json").read_text("utf-8"))
        try:
            plan = chapter_plan(
                c, frames, lines(take / "events.jsonl"), durations,
                OUT / "cards" / c["name"], OUT / "voice" / c["name"],
            )  # fmt: skip
        except ValueError as e:
            print(f"assemble: {c['name']}: {e}", file=sys.stderr)
            return 2
        for label, seconds, path in plan.cut_cards:
            cards.render(cards.cut_text(label, seconds), path)
        listing = video / f"{c['name']}.ffconcat"
        listing.write_text(ffconcat(plan.stills), encoding="utf-8")
        run(encode(listing, plan.voice, video / f"{c['name']}.mp4", plan.seconds))
        checked(video / f"{c['name']}.mp4", plan.seconds)
        (video / f"{c['name']}.srt").write_text(srt(plan.captions), encoding="utf-8")
        (video / f"{c['name']}.json").write_text(
            json.dumps(
                {
                    "seconds": plan.seconds,
                    "starts": plan.starts,
                    "captions": plan.captions,
                    "commit": commit,
                }
            ),
            encoding="utf-8",
        )
    return full(chapters, video)


def full(chapters: list[dict[str, Any]], video: Path) -> int:
    """The full video, once every chapter has its clip: the clips joined without
    re-encoding, a mark per chapter, and the captions shifted to match."""
    done = [c for c in chapters if (video / f"{c['name']}.json").is_file()]
    if len(done) < len(chapters):
        return 0
    parts = [json.loads((video / f"{c['name']}.json").read_text("utf-8")) for c in done]
    commits = {c["name"]: p.get("commit") for c, p in zip(done, parts, strict=True)}
    if len(set(commits.values())) > 1:
        print(
            f"assemble: the clips are from different commits: {at_commits(commits)};"
            " assemble them again",
            file=sys.stderr,
        )
        return 2
    (video / "full.ffconcat").write_text(
        "ffconcat version 1.0\n" + "".join(f"file '{c['name']}.mp4'\n" for c in done), "utf-8"
    )
    marks = [(c["title"], p["seconds"]) for c, p in zip(done, parts, strict=True)]
    (video / "full.ffmetadata").write_text(ffmetadata(marks), encoding="utf-8")
    run([str(FFMPEG), "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(video / "full.ffconcat"), "-i", str(video / "full.ffmetadata"),
         "-map", "0", "-map_metadata", "1", "-map_metadata:s", "-1", "-map_chapters", "1",
         "-c", "copy", "-fflags", "+bitexact", str(video / "clarity-demo.mp4")])  # fmt: skip
    checked(video / "clarity-demo.mp4", sum(p["seconds"] for p in parts), [t for t, _ in marks])
    captions, t = [], 0.0
    for p in parts:
        captions += shifted([tuple(x) for x in p["captions"]], t)
        t += p["seconds"]
    (video / "clarity-demo.srt").write_text(srt(captions), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
