# The demo video's tools

These make Clarity's demo video: chapter clips of at most about 2.5 minutes, the full video with chapter marks, and captions as an SRT file beside it. `walkthrough.md` is a review of the page, control by control. For each page control, it holds a screenshot from the dry pass, its time in the video, the step that used it, and a line for the reviewer's answer. It's written by hand at the end of a release, when its reviews, test tiers and [release checklist](../../CONTRIBUTING.md#release-checklist) run before the tag. Users never run these; their packages never enter Clarity's dependencies.

Everything here runs on the CPU and can run inside an AI agent's sandbox: a restricted environment for the agent's shell commands, with limited file and network access, such as Claude Code's sandbox. The one script that drives Chrome, `scripts/demo_record.py`, is meant to run outside it. Outputs go to `tools/demo-video/out/`, which git ignores; recordings go to `/Users/Shared/clarity-demo/`.

## Make the video

1. `build.py` writes `out/shots.json`: the chapters, their models, each shot's step lines and narration, and the sha256 of `build.py` and of each file the steps were made from. The recorder refuses a `shots.json` older than any of them: run `build.py` again after a change.
2. A dry pass records each chapter's call output token IDs and one screenshot per action.
3. The narration is written from those replies, each sentence with its source.
4. The voice, then the recording, which stops when a call's output token IDs differ from the dry pass's.
5. The assembly.

## build.py

```
uv run python tools/demo-video/build.py
```

A shot is page steps in the QA driver's grammar (`scripts/qa_browser.py`), or a card. A step given with a label, such as `(line, "model start")`, is a cut: a wait the video replaces with a card that says what ran and for how long. `pick()` starts a chat from the picker, with the model's start as a cut; on a chapter's first screen, where the page opens the picker itself, `first=True` leaves out the click on its button, which would close it. `say()` sends a message and waits for its reply. Each takes a `cue`: `pick()`'s names the model's start, and `say()`'s the press of Enter. The coverage table maps every heading of `docs/guides.md`, every command, every chat command and every page part in the reference's "The web interface" to a shot, or to `not shown: ` and why. A test fails on a key the table doesn't map, so the commit that adds a heading or a command adds its row here. Until the shot is written at the end of the release, that row can be `pending("v0.4.9")`. The test accepts it, shots.json lists it under `pending`, and the recorder refuses a take while any row is pending.

Each narration sentence names its source: `settings:NAME` for a row of the settings table, `docs/FILE.md#ANCHOR` for a heading, or `screen` for a sentence that only says what is on screen. A test fails on one without.

A narration line plays from its shot's start, or from a step its `cue` names. A `Cue("name")` among a page shot's steps names the step after it. The assembler holds the page 0.3 s after that step starts, or as it is when the next step or a cut comes if that's sooner, until the lines before it end. So a line about a result cues the pause after the wait for it, and plays over the result once its frame has landed; a line about an action cues the action. A cue no line names holds the frame before its step, so a panel stays up until the lines about it end. A test refuses a cue the shot doesn't have, lines whose cues come out of step order, and lines that share a step unless it is a pause, since all but the last would hold the page before that step's result. Lines with no cue share the shot's start, which counts as a pause only in a chapter's first shot. Every shot has narration but the last, a credits card held for a card's shortest time.

The documents chapter uploads `root/documents/kitchen-notes.md` and `root/documents/wendle-river-birds.md`. Both were written for the demo, with no outside source: the river and the kitchen are made up, and so are a few of the birds, but most are real species, such as the grey heron and the lapwing. They are short and plain, so a word search and a meaning search each find a part on camera.

## guard.py

```
uv run --no-project --python 3.12 tools/demo-video/guard.py
```

Checks every text file in `out/` (shots.json with its cards and narration, the SRT, `walkthrough.md`) and exits 1 on a hit.

The denylist is built at run time and never written down. It holds:
- The user name, the home path, the hostname, the Mac's ComputerName and LocalHostName, and git's `user.name` and `user.email`, each matched inside any word. The guard refuses to run when one comes back empty.
- The folder names under `~/git`, each only as a whole path part: right after a `/`, and not followed by a letter, digit or `_`, so `/dataset` isn't `data`.
- Your own terms in `local/demo-denylist.txt`, one a line, matched inside any word however short. Put a private word that isn't a folder's name in that file.

Two kinds of name are left out:
- Other terms shorter than 4 characters, since they would match common words.
- A folder name the checkout's top level also has, such as `logs` or `scripts`, since the demo's own paths hold it.

The guard prints how many names each rule left out, by kind.

The guard cuts the links to Clarity's own repository before matching, since the account can hold a word of your name. They are `github.com/ACCOUNT/clarity-chat` and `raw.githubusercontent.com/ACCOUNT/clarity-chat`, with `ACCOUNT` read from the shipped `index.html`. The guard prints how many it cut, and the account anywhere else still hits. Any link key and any home path but `/Users/Shared` are hits too. A hit names its kind, never the word.

The recorder runs the same check over the page as it runs, and over the take's text files at its end. The assembler runs it over `out/`, each take, and what each setup printed before it encodes.

## scripts/demo_record.py

Sync first, then run the recorder as a command of its own, outside the agent's sandbox, with the checkout's absolute path for `REPO`:

```
uv sync --extra hf --group browser
uv run --project REPO --no-sync python REPO/scripts/demo_record.py setup CHAPTER
uv run --project REPO --no-sync python REPO/scripts/demo_record.py dry CHAPTER
uv run --project REPO --no-sync python REPO/scripts/demo_record.py take CHAPTER
```

An allowlist that lets a command past the sandbox matches the command's text exactly, so the paths are absolute: a relative `scripts/demo_record.py` would run whatever file has that path under the caller's folder. `--no-sync` runs the environment as the sync left it.

One chapter a run. The recorder refuses:
- a chapter or shot whose name isn't a to z, 0 to 9 and hyphens
- a chapter with a coverage row pending, or a page shot with no steps
- a run's folder that is already there, unless an earlier run of the same chapter left it (below)
- a take whose dry pass fails the guard's end check
- a run with less than 20 GB free

A run does three things:
1. It rebuilds the demo's root in `/Users/Shared/clarity-demo/root/`:
   - gemma-4-e4b, SmolLM2 and bge-m3, each copy checked by hash
   - for a chapter that names them, Gemma 4 E4B's official weights, read in place in the Hugging Face cache once every file there is checked as the cache's own
   - the chapter's profiles, and `shortlist.toml` with only the demo's models
   - the files in `root/documents/` here that the chapter's upload steps name, each `documents/NAME`, and no other file there
   - `root/local/labels.toml` here, the label sets the brief chapter marks with
   - for a chapter whose setup makes a vector, its pairs from `root/local/pairs/` here: `brief.toml` is the pairs the brief chapter types
   - empty logs

   The weights' copy, about 6 GB in `root/models/`, stays until you delete it. A run keeps a copy whose hash matches.
2. It starts `clarity ui` and Chrome through the QA driver's guards.
3. It runs each shot's steps while Chrome's screencast saves the page's frames.

A chapter can have setup lines: files its page starts from that take longer to make than a take's deadline allows. The track chapter's make a vector on Gemma and try it, several minutes on its own. `setup CHAPTER` rebuilds the root, then runs those lines in `clarity chat --json`, as a person types them, each once the one before has its result. It runs `/vector make NAME PROFILE` and `/track NAME PROFILE` on names alone, and refuses any other line. It writes `setup/CHAPTER/`: Clarity's output in `transcript.txt`, the files the lines wrote below `local/vectors/` and `local/profiles/`, and `setup.jsonl`, what each command printed, which the setup card quotes. A command's error stops it, and so does a line it prints with a term the guard denies or a path outside the demo's root, since that line goes on a card. A setup is refused while `dry/CHAPTER/` or `takes/CHAPTER/` is there, naming them: they show the setup it would replace, and it deletes that setup before the new one has worked. A dry pass or a take of the chapter is refused until its setup has run and passes the guard's end check, and then copies those files into the root it rebuilds, refusing a link or a file with more than one name.

A run's first file in its folder, `setup/CHAPTER/`, `dry/CHAPTER/` or `takes/CHAPTER/`, is a marker, `.recorder-run`. So a chapter that failed can run again: the next run of the same kind and chapter deletes the folder, and prints a line naming it, once nothing else can refuse the run. It does so only when the marker is a plain file of yours, with one name and the recorder's text, and no link is in the folder or on its path. Anything else stops the run before the root is rebuilt, with one line naming the folder, for you to delete by hand. A take clears its own folder, never the dry pass it compares against.

The dry pass writes `dry/CHAPTER/`, with a screenshot after each action and each call's output token IDs. Each run's folder holds `commit.json`: the checkout's commit, and whether a tracked file had changes, as Clarity's own records count them. git reads them with no hook, fsmonitor program, index write, fetch or user git config, and the recorder refuses a checkout whose `.git` isn't a plain folder or has a `commondir`, or whose index has a submodule, since each brings a git config of its own. A git call that doesn't answer in 30 seconds, or a commit that isn't 40 hex digits, is refused. A take writes `takes/CHAPTER/`, and stops when a call's output token IDs differ from the dry pass's.

The page's text goes through the guard each second and after each action. A hit deletes the folder however the run then ends. If the delete fails, the recorder says it failed, and the folder is yours to delete.

At the end, the guard reads the folder's text files:
- A hit in the screenshots' text or the events fails the run and names the file. The folder stays for a look.
- A hit in Clarity's output in `transcript.txt`, which never reaches the video, is noted by kind and doesn't fail the run.
- So is a hit in the files a setup copied: a vector's record names the weights it was made from, in your cache. The page that shows them is checked live.

The recorder never clicks Copy or Download, and never fills an endpoint or key field. Each run, a setup's included, stops 8 minutes after it starts and says which ran out, then names any llama-server or demo `clarity ui` or `clarity chat` still running.

## cards.py

```
uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/cards.py [CHAPTER ...]
```

Draws each chapter's title card and its card shots into `out/cards/CHAPTER/`, at the recorder's 1280 by 900, in the page's own IBM Plex fonts and light theme. A card's first line is its title; a line in backticks is code. The title card names the commit the chapter's take was recorded at, from the take's `commit.json`, and says when a tracked file had changes. A chapter with no take yet gets no title card, and a line says so. A cut card says what was cut and how long it ran. A setup card quotes, under its command's line, what that command printed in the chapter's setup run, from `setup/CHAPTER/setup.jsonl`; before that run it stops the run, naming the command to run. A word too wide for the card, a card too tall, a card with no text yet, or a font Pillow can't read stops the run.

## tts.py

```
uv run --offline --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 \
    --with "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
    tools/demo-video/tts.py [CHAPTER ...]
```

Voices each narration line in Kokoro's `am_michael` at speed 1.0, into `out/voice/CHAPTER/SHOT-N.wav`, with each line's duration in `durations.json` and the text it was voiced from in `texts.json`. The voice says BOS, GGUF, IDs, JSON, llama.cpp, top_p and sha256 as people do, and says the dot in a file name such as `key.json`; the captions keep the written form. Nothing downloads: uv's `--offline` refuses a package missing from its cache, Kokoro's files come from the snapshot `REVISION` names, and spaCy's `en_core_web_sm` comes from its pinned wheel, so misaki doesn't fetch it. The script names any file still missing.

Fetch Kokoro's three files at `REVISION`, and fill uv's cache with the same packages, once, from any folder:

```
uv run --no-project --with huggingface_hub==2.4.0 hf download hexgrad/Kokoro-82M config.json kokoro-v1_0.pth voices/am_michael.pt --revision f3ff3571791e39611d31c381e3a41a3af07b4987 && uv run --no-project --python 3.12 --with kokoro==0.9.4 --with soundfile==0.13.1 --with "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" python -c "import kokoro, soundfile, en_core_web_sm; print('voice ready')"
```

Neither command uses Clarity's environment. `hf` comes from `huggingface_hub` 2.4.0, the version Clarity's lock pins, and puts the files in the default Hugging Face cache. uv installs Python 3.12 if it isn't there. It downloads about 570 MB: Kokoro's files are 328 MB, spaCy's model 12 MB, and the packages, mostly torch, about 230 MB.

A chapter with no narration yet is refused.

## assemble.py

```
uv run --no-project --python 3.12 --with pillow==11.3.0 tools/demo-video/assemble.py [CHAPTER ...]
```

Makes each chapter's clip from its take in `/Users/Shared/clarity-demo/takes/CHAPTER/`, its cards and its voice: the title card, then each shot held long enough for its narration, a cut card in place of a cut's frames. A cut under a second, such as a model that was already loaded, gets no card, and its page plays through, unless a line is cued on its step: that line may name the cut, so its card stays. A page shot plays to 0.3 s after the step each line's cue names, from the take's step events, or to the next step or cut if that's sooner, and holds the frame there until the line before has ended; a take with no step a cue names is refused. It writes `out/video/CHAPTER.mp4`, `CHAPTER.srt`, and `CHAPTER.json` with the clip's length, each shot's start in seconds and the captions. Once every chapter has a clip, it writes `clarity-demo.mp4` with a chapter mark for each, and `clarity-demo.srt`. ffmpeg keeps no metadata but the full video's chapter marks, and ffprobe checks each file's tags, length and streams, and the full video's stream tags and chapter titles, which mp4 keeps in a QuickTime chapter track of their own; a file that fails is deleted. A chapter with no take is refused, and so is a chapter whose `texts.json` is missing or differs from a line in `shots.json`, since that line's voice is from older text; run `tts.py CHAPTER` again. So is any run while the guard finds a hit in `out/`, a chosen take, its `transcript.txt` aside, or the text in its `setup/CHAPTER/setup.jsonl`, as the setup card draws it.
