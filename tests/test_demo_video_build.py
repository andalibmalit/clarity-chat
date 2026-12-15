"""The demo video's shot list (tools/demo-video/build.py): the keys its coverage table must
map, a source for every narration sentence, step lines in the QA driver's grammar, and the
shots.json the recorder reads. The docs and chapters here are made up."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path
from unittest.mock import ANY

import pytest

from clarity_chat.profiles import SETTING_HELP

REPO = Path(__file__).resolve().parents[1]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


build = load("demo_build", REPO / "tools" / "demo-video" / "build.py")
qa = load("qa_browser", REPO / "scripts" / "qa_browser.py")
# The recorder imports qa_browser, loaded above; test_demo_record.py may have loaded it first.
demo = sys.modules.get("demo_record") or load("demo_record", REPO / "scripts" / "demo_record.py")

GUIDES = """\
# Guides

## Write a profile

A profile is a setup.

```
## Not a heading: inside a code block
```

### Change a document

Edit your file.
"""

REFERENCE = """\
# Reference

## Commands

| Command | What it does |
|---|---|
| `clarity chat --profile NAME` | Chat. |
| `clarity chat --resume ID` | Continue. |
| `clarity document add FILE [--name NAME]` | Add a file. |
| `clarity verify [NAME …]` | Re-hash. |

## Chat commands

| Command | What it does |
|---|---|
| `/set NAME [VALUE]` | Change a setting. |
| `/attach PATH pages A-B`, `/attach PATH lines A-B` | Attach an excerpt. |
| `/attach` | List the attachments. |
| `//text` | Send a slash. |

## The web interface

The page is local.

| Method | Path | Returns |
|---|---|---|
| GET | `/` | the shell |

### The page's routes

The views read only through the command table.

#### View parameters

- `thread`: the conversation.

### The thread

The `thread` view is the conversation.

### The replies pop-out

`replies?call=CALL_ID` is the pop-out.

### The facts line

Plain facts, from the call record.

### Start the model again

It sends `/resume`.

### Quit Clarity

The page first cancels a reply.

## Profile keys

- `model`: not a page part.
"""


def docs(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guides.md").write_text(GUIDES, encoding="utf-8")
    (tmp_path / "docs" / "reference.md").write_text(REFERENCE, encoding="utf-8")
    return tmp_path


def test_doc_keys_are_every_heading_command_chat_command_and_page_part(tmp_path):
    assert build.doc_keys(docs(tmp_path)) == [
        "guides: Write a profile",
        "guides: Change a document",
        "command: clarity chat",
        "command: clarity document add",
        "command: clarity verify",
        "chat: /set",
        "chat: /attach",
        "chat: //text",
        "page: The page's routes",
        "page: The thread",
        "page: The replies pop-out",
        "page: The facts line",
        "page: Start the model again",
        "page: Quit Clarity",
    ]


def test_the_shipped_docs_give_keys_of_every_kind():
    kinds = {key.partition(": ")[0] for key in build.doc_keys(REPO)}
    assert kinds == {"guides", "command", "chat", "page"}


def test_slug_is_the_anchor_github_gives_a_heading():
    assert build.slug("Use another repo's chat template") == "use-another-repos-chat-template"
    assert build.slug("Run and rate a blind test") == "run-and-rate-a-blind-test"
    assert build.slug("Steer a chat with a vector") == "steer-a-chat-with-a-vector"


def chapter(*lines):
    shot = build.Shot(name="first", steps=("click #send",), narration=tuple(lines))
    return build.Chapter(
        name="made-up",
        title="Made up",
        models=("smollm2-135m-instruct",),
        profiles=("smol-chat",),
        needs="nothing",
        shots=(shot,),
    )


def test_every_narration_line_names_a_source_that_exists(tmp_path):
    root = docs(tmp_path)
    good = (
        build.Line("Lower is steadier.", "settings:temperature"),
        build.Line("A profile is one setup.", "docs/guides.md#write-a-profile"),
        build.Line("Here is the page.", "screen"),
    )
    bad = (
        build.Line("The seed fixes the reply.", ""),
        build.Line("Top-k keeps k tokens.", "settings:no_such_setting"),
        build.Line("Branches keep every reply.", "docs/guides.md#follow-branches"),
        build.Line("The design says so.", "docs/design.md#anything"),
    )
    found = build.unsourced((chapter(*good, *bad),), {"temperature"}, root)
    assert found == [
        "made-up/first: 'The seed fixes the reply.' has no source",
        "made-up/first: 'Top-k keeps k tokens.' names settings:no_such_setting, not a row "
        "of the settings table",
        "made-up/first: 'Branches keep every reply.' names docs/guides.md#follow-branches, "
        "not a heading there",
        "made-up/first: 'The design says so.' names docs/design.md#anything, not a heading there",
    ]


def test_the_shipped_narration_has_a_source_for_every_line():
    assert build.unsourced(build.CHAPTERS, set(SETTING_HELP), REPO) == []


def test_chapter_and_shot_names_are_plain_and_unique():
    names = [c.name for c in build.CHAPTERS]
    assert len(names) == len(set(names))
    for c in build.CHAPTERS:
        assert re.fullmatch(r"[a-z0-9-]+", c.name)
        shots = [s.name for s in c.shots]
        assert len(shots) == len(set(shots)), c.name
        assert all(re.fullmatch(r"[a-z0-9-]+", s) for s in shots), c.name


def test_every_step_line_parses_in_the_qa_grammar():
    for c in build.CHAPTERS:
        for s in c.shots:
            for n, step in enumerate(s.steps):
                if step.startswith("upload "):  # its file is judged against the demo's root
                    assert qa.fill_parts(step.partition(" ")[2]), (c.name, s.name, n)
                else:
                    assert qa.parse_line(step, f"{c.name}/{s.name}:{n}", None), step
            assert all(0 <= n < len(s.steps) for n, _ in s.cuts), (c.name, s.name)


def test_no_step_is_one_the_recorder_refuses():
    """It never clicks Copy or Download, nor fills or clicks a key or endpoint field."""
    refused = []
    for c in build.CHAPTERS:
        for s in c.shots:
            # An upload is judged in the demo's own folder, as the recorder does before a run.
            try:
                demo.steps({"name": f"{c.name}/{s.name}", "steps": list(s.steps)}, demo.OWN)
            except demo.qa.Refused as refusal:
                refused.append(str(refusal))
    assert refused == []


def test_no_chapter_closes_the_picker_its_first_screen_opens():
    """A chapter starts on a fresh page with no chat, where the picker opens by itself: a
    click on its button there would close it, and the next step would wait on a hidden row."""
    closing = []
    for c in build.CHAPTERS:
        first = next(s for s in c.shots if s.card is None)
        if first.steps[0] == "click #picker-button":
            closing.append(f"{c.name}/{first.name}")
    assert closing == []


def test_the_steer_view_opens_on_a_target_its_root_can_make_a_vector_for():
    """Steer's drafter and target default to gemma-4-e4b when the root holds it, else to the
    first chat profile by name. The steering root's only Transformers profile is
    smol-chat-hf, which makes its own vector; a default target on llama.cpp opens the view on
    a warning about copying that profile for the Transformers backend, which can't load
    gemma-4-e4b's GGUF file."""
    steering = next(c for c in build.CHAPTERS if c.name == "steering")
    names = steering.profiles
    default = "gemma-4-e4b" if "gemma-4-e4b" in names else min(names)
    profile = tomllib.loads(build.profile_file(default).read_text(encoding="utf-8"))
    assert (default, profile["backend"]) == (default, "transformers")


def test_after_a_switch_the_replies_pop_out_is_opened_again():
    """Showing another reply redraws the thread, and the pop-out stays only under the reply
    it was opened from, which is gone: the next step that reads it must open it again. The
    redraw comes after the click returns, so that step first waits for the old pop-out to
    go; opened before, it would be reply 4's, and the click would close it."""
    unopened = []
    for c in build.CHAPTERS:
        lines = [(s.name, step) for s in c.shots for step in s.steps]
        for n, (name, step) in enumerate(lines):
            if step.startswith("click .listpop .go[data-switch]"):
                after = [
                    line
                    for _, line in lines[n + 1 :]
                    if ".listpop" in line or line == build.REPLIES_OPEN
                ]
                if after[:2] != ["gone .listpop", build.REPLIES_OPEN]:
                    unopened.append(f"{c.name}/{name}: {after[:2]}")
    assert unopened == []


def test_a_page_step_paired_with_a_label_is_a_marked_cut():
    shot = build.page("first", "click #message", ("wait #send", "model start"), "press Enter")
    assert shot.steps == ("click #message", "wait #send", "press Enter")
    assert shot.cuts == ((1, "model start"),)


def test_a_cue_names_the_step_after_it_and_isn_t_a_step():
    """A narration line plays from its cue: the page holds the frame before that step
    until the lines before it end."""
    shot = build.page(
        "first",
        build.Cue("open"),
        "click #message",
        ("wait #send", "model start"),
        build.Cue("enter"),
        "press Enter",
    )
    assert shot.steps == ("click #message", "wait #send", "press Enter")
    assert shot.cuts == ((1, "model start"),)
    assert shot.cues == (("open", 0), ("enter", 2))


def test_a_cue_with_no_step_after_it_or_a_cue_named_twice_is_refused():
    with pytest.raises(ValueError, match="first: cue 'end' has no step after it"):
        build.page("first", "click #message", build.Cue("end"))
    with pytest.raises(ValueError, match="first: cue 'a' is named twice"):
        build.page("first", build.Cue("a"), "click #message", build.Cue("a"), "press Enter")


def test_a_line_s_cue_must_be_one_its_shot_has_in_step_order():
    shot = build.page(
        "first",
        build.Cue("open"),
        "click #message",
        build.Cue("enter"),
        "press Enter",
        narration=(
            build.Line("The page.", "screen"),
            build.Line("Enter sends it.", "screen", cue="enter"),
            build.Line("The box.", "screen", cue="open"),
            build.Line("Gone.", "screen", cue="closed"),
        ),
    )
    made = build.Chapter(
        **{
            **chapter().__dict__,
            "shots": (
                shot,
                build.card("c", "C", narration=(build.Line("A card.", "screen", cue="open"),)),
            ),
        }
    )
    assert build.cue_problems((made,)) == [
        "made-up/first line 3: cue 'open' comes before line 2's",
        "made-up/first line 4: no cue 'closed'",
        "made-up/c line 1: no cue 'open'",
    ]


def test_lines_that_share_a_cue_share_a_page_that_has_settled():
    """Lines that play from one step hold the page there for all but the last. Held on an
    action, it's the page before that action's result, even after a wait: the frame of the
    wait's result can land after the next step starts. Held on a pause, the result is in."""
    shot = build.page(
        "later",
        "click #a",
        build.Cue("press"),
        "press Enter",
        "wait #reply",
        build.Cue("shown"),
        "click #details",
        build.Cue("waited"),
        "wait #panel",
        build.Cue("read"),
        "sleep 2",
        narration=(
            build.Line("One.", "screen"),
            build.Line("Two.", "screen"),
            build.Line("Three.", "screen", cue="press"),
            build.Line("Four.", "screen", cue="press"),
            build.Line("Five.", "screen", cue="shown"),
            build.Line("Six.", "screen", cue="shown"),
            build.Line("Seven.", "screen", cue="waited"),
            build.Line("Eight.", "screen", cue="waited"),
            build.Line("Nine.", "screen", cue="read"),
            build.Line("Ten.", "screen", cue="read"),
        ),
    )
    opening = build.page(  # a chapter's first screen is the picker the page opened
        "first", "click #b", narration=(build.Line("A.", "screen"), build.Line("B.", "screen"))
    )
    made = build.Chapter(**{**chapter().__dict__, "shots": (opening, shot)})
    assert build.cue_problems((made,)) == [
        "made-up/later line 2: plays from the shot's start, as line 1 does, so line 1 holds "
        "the page before the result of step 0 (click #a); cue a pause instead",
        "made-up/later line 4: plays from cue 'press', as line 3 does, so line 3 holds the "
        "page before the result of step 1 (press Enter); cue a pause instead",
        "made-up/later line 6: plays from cue 'shown', as line 5 does, so line 5 holds the "
        "page before the result of step 3 (click #details); cue a pause instead",
        "made-up/later line 8: plays from cue 'waited', as line 7 does, so line 7 holds the "
        "page before the result of step 4 (wait #panel); cue a pause instead",
    ]


def test_every_shipped_line_plays_from_a_cue_its_shot_has():
    assert build.cue_problems() == []


def test_pick_opens_the_model_row_and_waits_for_the_chat_to_start():
    # The model row starts a profile alone in its family; with two, its own row is clicked.
    assert build.pick("smol-chat", ("smol-chat", "gemma-4-e4b")) == (
        "click #picker-button",
        'click .pk-model[data-model="smollm2-135m"]',
        ('wait .intro .pname:text-is("smol-chat")', "model start"),
    )
    assert build.pick("smol-chat", ("smol-chat", "smol-text"), cut=False) == (
        "click #picker-button",
        'click .pk-model[data-model="smollm2-135m"]',
        'click .pk-p[data-profile="smol-chat"]',
        'wait .intro .pname:text-is("smol-chat")',
    )
    # On a chapter's first screen the picker is open already.
    assert build.pick("smol-chat", ("smol-chat",), cut=False, first=True) == (
        'click .pk-model[data-model="smollm2-135m"]',
        'wait .intro .pname:text-is("smol-chat")',
    )


def test_say_waits_for_send_then_for_the_new_reply():
    assert build.say("Hello there.") == (
        "click #message",
        "type Hello there.",
        'wait #send:not([disabled]):not([aria-disabled="true"])',
        "press Enter",
        "gone #stop",
        build.REPLY_DONE,
    )
    assert build.REPLY_DONE == 'wait .reply.last .tb [data-action="details"]'


def test_pick_and_say_can_name_their_wait_and_their_send():
    """A line about the model starting plays from the cut; one about the reply, from the
    press of Enter."""
    assert build.pick("smol-chat", ("smol-chat",), first=True, cue="started") == (
        'click .pk-model[data-model="smollm2-135m"]',
        build.Cue("started"),
        ('wait .intro .pname:text-is("smol-chat")', "model start"),
    )
    assert build.say("Hi.", cue="send")[3:5] == (build.Cue("send"), "press Enter")


def test_every_chapter_names_its_models_from_the_list_and_profiles_that_exist():
    assert build.CHAPTERS, "the shot list has chapters"
    for c in build.CHAPTERS:
        known = {*build.MODELS, *getattr(build, "OFFICIAL", ())}
        assert c.models and set(c.models) <= known, c.name
        for name in c.profiles:
            assert build.profile_file(name).is_file(), (c.name, name)


def test_shots_json_holds_each_chapter_shot_step_cut_and_line():
    made = chapter(build.Line("Here is the page.", "screen"))
    made = build.Chapter(
        **{
            **made.__dict__,
            "shots": (
                build.Shot(
                    "first",
                    ("wait #send",),
                    narration=(build.Line("Go.", "screen", cue="go"),),
                    cuts=((0, "start"),),
                    cues=(("go", 0),),
                ),
            ),
        }
    )
    assert build.shots_json((made,)) == {
        "chapters": [
            {
                "name": "made-up",
                "title": "Made up",
                "models": ["smollm2-135m-instruct"],
                "profiles": ["smol-chat"],
                "needs": "nothing",
                "shots": [
                    {
                        "name": "first",
                        "steps": ["wait #send"],
                        "cuts": {"0": "start"},
                        "cues": {"go": 0},
                        "narration": [{"text": "Go.", "source": "screen", "cue": "go"}],
                    }
                ],
            }
        ],
        "pending": build.pending_rows(),  # the table's own; test_a_pending_row_… checks them
        "inputs": ANY,  # test_shots_json_records_the_sha256_… checks them
    }


def test_main_writes_shots_json_in_out(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "OUT", tmp_path / "out")
    assert build.main() == 0
    path = tmp_path / "out" / "shots.json"
    assert path.is_file()
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == build.shots_json()


def test_shots_json_records_the_sha256_of_build_py_and_of_each_file_its_steps_read():
    """The recorder rehashes these before a run, so a shots.json older than its sources is
    refused. A file the build looked for and didn't find is recorded as null."""
    inputs = build.shots_json().get("inputs", {})
    assert inputs.get("tools/demo-video/build.py") == sha256(REPO / "tools/demo-video/build.py")
    assert "shortlist.toml" in inputs and "docs/getting-started.md" in inputs
    # A pick reads its profile for the picker's key, then waits for its intro; a profile
    # the chapter makes on the page (plain-smol-chat-hf) or its setup writes has no file
    # to read.
    picked = {
        m.group(1)
        for c in build.CHAPTERS
        for s in c.shots
        for line in s.steps
        if (m := re.search(r'\.intro \.pname:text-is\("([^"]+)"\)', line))
    }
    assert picked, "the chapters pick profiles"
    for name in picked - {"plain-smol-chat-hf", *getattr(build, "WRITTEN", {})}:
        assert build.profile_file(name).relative_to(REPO).as_posix() in inputs, name
    for name, digest in inputs.items():
        path = REPO / name
        assert (digest is None and not path.exists()) or digest == sha256(path), name


def test_the_recorder_accepts_the_shots_json_build_py_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "OUT", tmp_path / "out")
    assert build.main() == 0
    written = json.loads((tmp_path / "out" / "shots.json").read_text(encoding="utf-8"))
    demo.current(written)  # refuses, as a run would, if it finds the record stale


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FIX = (
    "The commit that changes the docs adds or removes its row in COVERAGE in "
    'tools/demo-video/build.py: a shot, NOT_SHOWN + why, or pending("vX.Y.Z").'
)


def test_the_coverage_table_maps_every_docs_key_to_a_shot_or_a_reason():
    """A release that adds a guides heading, a command or a page part adds its row."""
    assert build.unmapped(REPO) == [], FIX
    assert build.stale(REPO) == [], FIX
    assert build.bad_targets() == [], FIX


def test_a_pending_row_maps_a_key_until_the_close(monkeypatch):
    rows = {
        "guides: New": build.pending("v0.4.9"),
        "guides: Bare": build.pending(""),
        "guides: Wrong": "nowhere/at-all",
    }
    monkeypatch.setattr(build, "COVERAGE", rows)
    assert build.bad_targets() == ["guides: Bare -> pending: ", "guides: Wrong -> nowhere/at-all"]
    # shots.json lists them, and the recorder refuses a take while any is listed.
    assert build.shots_json(())["pending"] == {"guides: New": "v0.4.9"}


def test_the_brief_vector_profile_steers_with_the_vector_its_chapter_makes():
    """The brief chapter types a pairs file on the page, names it and makes its vector with
    one profile; brief-vector.toml names the file that make writes, local/vectors/NAME-MAKER."""
    import tomllib

    brief = next(c for c in build.CHAPTERS if c.name == "brief")
    shots = {shot.name: shot.steps for shot in brief.shots}
    assert {"pairs", "vector", "steered"} <= set(shots)
    name = next(s.split(" :: ")[1] for s in shots["pairs"] if s.startswith("fill #pairs-name"))
    reads = [m[1] for s in shots["vector"] if (m := re.search(r'data-reads="([^"]+)"', s))]
    assert len(reads) == 1, "the vector shot picks the profile that reads the pairs"
    maker = reads[0]
    typed = [s.removeprefix("type ") for s in shots["pairs"] if s.startswith("type ")]
    assert typed == list(build.BRIEF_PAIRS)
    pairs = tomllib.loads("\n".join(typed))
    assert (len(pairs["systems"]), len(pairs["messages"]), len(pairs["openings"])) == (2, 2, 2)
    profile = tomllib.loads(build.profile_file("brief-vector").read_text(encoding="utf-8"))
    assert profile["steering"]["file"] == f"local/vectors/{name}-{maker}.gguf"
    assert maker in brief.profiles and "brief-vector" in brief.profiles


def test_the_brief_chapter_marks_a_reply_with_a_label_from_its_profiles_set():
    """Label sets live in local/labels.toml, which the recorder copies from the demo's own
    folder. Each brief profile names one set, and the label shot presses a label of it."""
    import tomllib

    from clarity_chat.profiles import label_sets

    brief = next(c for c in build.CHAPTERS if c.name == "brief")
    names = {n for n in brief.profiles if n.startswith("brief-")}
    profiles = [tomllib.loads(build.profile_file(n).read_text("utf-8")) for n in sorted(names)]
    in_force = {p.get("label_set") for p in profiles}
    assert len(in_force) == 1 and None not in in_force, "one set for the experiment's profiles"
    sets = label_sets(build.HERE / "root", "the demo's labels")
    label = next(c for c in brief.shots if c.name == "label")
    pressed = [
        m[1] for s in label.steps if (m := re.match(r'click .*\.ltog\[data-label="(.+?)"\]', s))
    ]
    (name,) = in_force
    assert name is not None
    assert pressed and set(pressed) <= {row["label"] for row in sets[name]}


def test_each_upload_is_a_document_the_recorder_copies_and_the_readme_credits():
    """An upload takes only a file in the root, and the recorder copies the ones the steps
    name from the demo's documents/. The README names each and says where it came from."""
    uploads = [
        Path(step.split(" :: ", 1)[1])
        for chapter in build.CHAPTERS
        for shot in chapter.shots
        for step in shot.steps
        if step.startswith("upload ")
    ]
    assert uploads, "the documents chapter uploads its texts"
    folder = build.HERE / "root" / "documents"
    readme = (build.HERE / "README.md").read_text(encoding="utf-8")
    for path in uploads:
        assert path.parent == Path("documents") and (folder / path.name).is_file(), path
    for document in folder.iterdir():
        assert f"`root/documents/{document.name}`" in readme, f"README.md names {document.name}"


def test_the_documents_chapter_shows_a_part_found_by_each_search_method():
    """The README says a word search and a meaning search each find a part on camera. A
    chat's documents start on meaning, so a shot that shows a found part after the chat
    is set to words is the word search."""
    documents = next(c for c in build.CHAPTERS if c.name == "documents")
    steps = [step for shot in documents.shots for step in shot.steps]
    found = "wait .reply.last .found .parts .part"
    words = next(
        (n for n, step in enumerate(steps) if 'data-set="search_method words"' in step), None
    )
    assert found in steps[:words], "a part found by meaning, before the switch to words"
    assert words is not None and found in steps[words:], "a part found by words"


def test_the_template_system_shot_shows_the_templates_own_system_message():
    """Details remembers the pane last pressed, and the shot before leaves it on Token IDs,
    where the system message SmolLM2's chat template writes for a chat without one is only
    numbers. The shot presses Text once Details is open and waits for that message there."""
    exactness = next(c for c in build.CHAPTERS if c.name == "exactness")
    steps = next(s for s in exactness.shots if s.name == "template-system").steps
    text = 'click #panel button[data-pane="text"]'
    shown = (
        'wait #panel pre[data-pane="text"]:has-text("You are a helpful AI assistant named SmolLM")'
    )
    assert text in steps and shown in steps
    assert steps.index(build.DETAILS) < steps.index(text) < steps.index(shown)
    assert steps.index(shown) < steps.index(build.CLOSE)


def test_the_blind_tests_profiles_share_max_tokens_as_clarity_run_requires():
    """clarity run refuses profiles whose max_tokens differ, since reply length would give a
    setup away, so the blind test's profiles must all stop at the same length."""
    blind = next(c for c in build.CHAPTERS if c.name == "blind-test")
    default = tomllib.loads((REPO / "defaults.toml").read_text(encoding="utf-8"))["max_tokens"]
    limits = {
        name: tomllib.loads(build.profile_file(name).read_text(encoding="utf-8"))
        .get("settings", {})
        .get("max_tokens", default)
        for name in blind.profiles
    }
    assert len(set(limits.values())) == 1, limits


def test_the_launcher_card_quotes_what_setups_launcher_step_prints(tmp_path, monkeypatch):
    """The card shows setup's output, not a paraphrase: its launcher step, run twice on a
    made-up Desktop, prints each code line the card has, in order."""
    from clarity_chat.setup import Setup

    monkeypatch.delenv("CLARITY_REQUIRE_LLAMA_CPP_DIR", raising=False)
    (tmp_path / "server.toml").write_bytes((REPO / "server.toml").read_bytes())
    (tmp_path / "Desktop").mkdir()
    said: list[str] = []
    setup = Setup(
        tmp_path,
        None,  # ty: ignore[invalid-argument-type]
        None,  # ty: ignore[invalid-argument-type]
        input,
        said.append,
        home=tmp_path,
        desktop=tmp_path / "Desktop",
        uv="/Users/made-up/.local/bin/uv",
        cmake="cmake",
    )
    setup.launcher()
    setup.launcher()
    text = next(s.card for s in build.CHAPTERS[-1].shots if s.name == "launcher") or ""
    code = [line.strip()[1:-1] for line in text.splitlines() if line.strip().startswith("`")]
    assert code == said


def test_every_shot_has_narration():
    """The voice refuses a chapter with no narration, and a silent shot is a gap in it. The
    closing credits card alone is silent."""
    silent = [f"{c.name}/{s.name}" for c in build.CHAPTERS for s in c.shots if not s.narration]
    assert silent == ["around/credits"]


def test_the_last_card_credits_the_voice():
    """Kokoro-82M's licence, Apache-2.0, asks no credit for its audio: this one is a courtesy."""
    last = build.CHAPTERS[-1].shots[-1]
    assert last.card is not None, "the video ends on a card"
    assert last.card.splitlines()[-1] == "Voice: Kokoro-82M (Apache-2.0)"


def test_no_card_quotes_a_placeholder_for_a_real_id():
    """A card's commands are the ones that ran, with the IDs they ran with, so their output
    under them is that run's."""
    found = [
        f"{c.name}/{s.name}: {word}"
        for c in build.CHAPTERS
        for s in c.shots
        if s.card
        for word in ("RUN_ID", "CALL_ID")
        if word in s.card
    ]
    assert found == []


TRACKED = "brief-gemma-4-e4b-official-tracked"  # what the track chapter's /track writes


def test_the_track_chapter_follows_blind_test_and_tracks_brief_s_pairs_on_the_official_weights():
    """Tracking runs on Transformers only, so the chapter runs Gemma's official weights; its
    vector is made from the pairs the brief chapter types, before the page is recorded. It
    follows blind-test, which brief's last line calls the next chapter."""
    names = [c.name for c in build.CHAPTERS]
    assert "track" in names and names.index("track") == names.index("blind-test") + 1
    track = build.CHAPTERS[names.index("track")]
    assert track.models == getattr(build, "OFFICIAL", None) == ("gemma-4-e4b-official",)
    assert getattr(track, "setup", None) == (
        "/vector make brief gemma-4-e4b-official",
        "/track brief gemma-4-e4b-official",
    )
    assert getattr(build, "WRITTEN", {}).get(TRACKED) == "gemma-4-e4b-official"
    assert build.family(TRACKED) == build.family("gemma-4-e4b-official")


def test_the_demo_s_brief_pairs_are_the_ones_the_brief_chapter_types():
    """The track chapter's setup makes its vector from the demo's own copy of the pairs."""
    path = REPO / "tools" / "demo-video" / "root" / "local" / "pairs" / "brief.toml"
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == "\n".join(build.BRIEF_PAIRS) + "\n"


def test_a_setup_card_names_the_setup_line_whose_output_it_quotes():
    found = [
        (c, s) for c in build.CHAPTERS for s in c.shots if getattr(s, "setup", None) is not None
    ]
    assert [(c.name, s.name) for c, s in found] == [("track", "setup")]
    for c, s in found:
        code = [line[1:-1] for line in (s.card or "").splitlines() if line.startswith("`")]
        assert code[:1] == [f"/{s.setup} brief gemma-4-e4b-official"]
        assert code[0] in c.setup


def test_shots_json_gives_a_chapter_its_setup_lines_and_a_card_its_setup():
    """The recorder runs a chapter's setup lines; cards.py quotes a setup card's command's
    output. Without them, shots.json is as test_shots_json_holds_… gives it."""
    assert "setup" in {f.name for f in dataclasses.fields(build.Chapter)}
    assert "setup" in {f.name for f in dataclasses.fields(build.Shot)}
    made = build.Chapter(
        **{
            **chapter(build.Line("Here.", "screen")).__dict__,
            "setup": ("/track brief smol-chat",),
            "shots": (
                build.Shot("said", (), card="Said\n`/track brief smol-chat`", setup="track"),
            ),
        }
    )
    (written,) = build.shots_json((made,))["chapters"]
    assert written["setup"] == ["/track brief smol-chat"]
    assert written["shots"][0]["setup"] == "track"


def test_no_docs_row_waits_for_its_shot():
    assert build.pending_rows() == {}
