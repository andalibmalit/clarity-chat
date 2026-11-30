# The demo video's tools

These make Clarity's demo video: chapter clips of at most about 2.5 minutes, the full video with chapter marks, and captions as an SRT file beside it. `walkthrough.md` for the page pass is written by hand at the close. The plan is `notes/plans/demo-video.md` (local only). Users never run these; their packages never enter Clarity's dependencies.

Everything here runs inside the sandbox, on the CPU. The one script that drives Chrome, `scripts/demo_record.py`, runs outside it. Outputs go to `tools/demo-video/out/`, which git ignores; recordings go to `/Users/Shared/clarity-demo/`.

## The order

1. `build.py` writes `out/shots.json`: the chapters, their models, each shot's step lines and narration.
2. A dry pass records each chapter's call output token IDs and one screenshot per action.
3. The narration is written from those replies, each sentence with its source.
4. The voice, then the recording, which stops when a call's output token IDs differ from the dry pass's.
5. The assembly.

## build.py

```
uv run python tools/demo-video/build.py
```

A shot is page steps in the QA driver's grammar (`scripts/qa_browser.py`), or a card. The coverage table maps every heading of `docs/guides.md`, every command, every chat command and every page part in the reference's "The web interface" to a shot, or to `not shown: ` and why. A test fails on a key the table doesn't map, so the commit that adds a heading or a command adds its row here. Until the release's close writes the shot, that row can be `pending("v0.4.9")`: the test accepts it, shots.json lists it under `pending`, and the recorder refuses a take while any row is pending.

Each narration sentence names its source: `settings:NAME` for a row of the settings table, `docs/FILE.md#ANCHOR` for a heading, or `screen` for a sentence that only says what is on screen. A test fails on one without.

## guard.py

```
uv run --no-project --python 3.12 tools/demo-video/guard.py
```

Checks every text file in `out/` (shots.json with its cards and narration, the SRT, `walkthrough.md`) and exits 1 on a hit. The denylist is built at run time and never written down: the user name, the home path, the hostname, the Mac's ComputerName and LocalHostName, and git's `user.name` and `user.email`, each matched inside any word, and the guard refuses to run when one comes back empty; the folder names under `~/git`, each only as a path part (right after a `/`); and the owner's own terms in `local/demo-denylist.txt`, one a line, matched inside any word. Put a private word that isn't a folder's name in that file. A folder name the checkout's top level also has, such as `logs` or `scripts`, is left out, since the demo's own paths hold it; the guard prints how many names each rule left out, by kind. Any link key and any home path but `/Users/Shared` are hits too. A hit names its kind, never the word. The recorder runs the same check over the page.

## scripts/demo_record.py

```
uv run --group browser python scripts/demo_record.py dry CHAPTER
uv run --group browser python scripts/demo_record.py take CHAPTER
```

Runs outside the sandbox, one chapter a run. It refuses a chapter whose name isn't a to z, 0 to 9 and hyphens, and one with a coverage row pending or a page shot with no steps. It rebuilds the demo's root in `/Users/Shared/clarity-demo/root/` (gemma-4-e4b, SmolLM2 and bge-m3, each copy checked by hash; the chapter's profiles; empty logs), starts `clarity ui` and Chrome through the QA driver's guards, and runs each shot's steps while Chrome's screencast saves the page's frames. The dry pass writes `dry/CHAPTER/`, with a screenshot after each action and each call's output token IDs; a take writes `takes/CHAPTER/` and stops when a call's output token IDs differ from the dry pass's. Delete an old folder before a new run. The page's text goes through the guard each second and after each action, and a hit deletes the folder. The recorder never clicks Copy or Download, never fills an endpoint or key field, stops after 8 minutes, and says when a llama-server is still running.

## cards.py

```
uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/cards.py [CHAPTER ...]
```

Draws each chapter's title card and its card shots into `out/cards/CHAPTER/`, at the recorder's 1280 by 900, in the page's own IBM Plex fonts and light theme. A card's first line is its title; a line in backticks is code. The title card names the commit, and says when the tree had changes. A cut card says what was cut and how long it ran. A word too wide for the card, a card too tall, a card with no text yet, or a font Pillow can't read stops the run.

## tts.py

```
uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 \
    tools/demo-video/tts.py [CHAPTER ...]
```

Voices each narration line in Kokoro's `am_michael` at speed 1.0, into `out/voice/CHAPTER/SHOT-N.wav`, with each line's duration in `durations.json`. The voice says BOS, GGUF, llama.cpp, top_p and sha256 as people do; the captions keep the written form. Nothing downloads. Three owner steps come first, and the script names any still to do: fetch Kokoro-82M's `config.json`, `kokoro-v1_0.pth` and `voices/am_michael.pt` and set `REVISION` to that snapshot; add spaCy's `en_core_web_sm` to the same `uv run`, pinned; and install Python 3.12, which Kokoro needs. A chapter with no narration yet is refused.

## assemble.py

```
uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/assemble.py [CHAPTER ...]
```

Makes each chapter's clip from its take in `/Users/Shared/clarity-demo/takes/CHAPTER/`, its cards and its voice: the title card, then each shot held long enough for its narration, a cut card in place of a cut's frames. It writes `out/video/CHAPTER.mp4` and `CHAPTER.srt`, and once every chapter has a clip, `clarity-demo.mp4` with a chapter mark for each and `clarity-demo.srt`. ffmpeg keeps no metadata, and ffprobe checks each file's tags, length and streams; a file that fails is deleted. A chapter with no take is refused.
