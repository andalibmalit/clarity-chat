# Reference

Every command, key and record field a user sees. For task-based instructions, see [Guides](guides.md); for the reasons behind these rules, see [Design](design.md).

## Commands

| Command | What it does |
|---|---|
| `clarity chat --profile NAME` | Chats with `profiles/NAME.toml` or `local/profiles/NAME.toml`. [`--profile NAME`](#--profile-name) |
| `clarity chat --resume ID` | Continues a logged conversation, as it was logged, and says what differs today. [`--resume ID`](#--resume-id) |
| `clarity chat … --attach FILE` | Attaches FILE, whole, to your first message, once the model is ready. [`--attach FILE`](#--attach-file) |
| `clarity chat --json [--profile NAME \| --resume ID]` | Chats from a script or another program: commands in as JSON lines, events out as JSON lines. [`--json`](#--json) |
| `clarity ui` | Starts the web interface: a page on this computer, at `http://127.0.0.1:8765`. [`clarity ui`](#clarity-ui) |
| `clarity chats` | Lists your conversations in `logs/`, newest first. [`clarity chats`](#clarity-chats) |
| `clarity run --openings FILE --profiles A B … [--seeds N] [--scales S …]` | Collects replies for a blind test into `runs/RUN_ID/`. [`clarity run`](#clarity-run) |
| `clarity replay LOG CALL_ID [--logged-flags]` | Re-sends a logged call and compares the output. [`clarity replay`](#clarity-replay) |
| `clarity mark LOG CALL_ID [LABEL] [--remove]` | Labels a logged call's reply while reviewing, in `logs/` or a run's `calls.jsonl`. [`clarity mark`](#clarity-mark) |
| `clarity note LOG CALL_ID TEXT` | Adds a note to a logged call's reply while reviewing, replacing its note. [`clarity note`](#clarity-note) |
| `clarity export ID [--out PATH] [--format jsonl\|inspect]` | Writes a conversation to `logs/exports/ID.jsonl`, or PATH, for a notebook. [`clarity export`](#clarity-export) |
| `clarity fetch NAME` | Downloads a model from `models.toml` or `local/models.toml`, converts it for the `convert` route, and records it in `local/models.lock`. [`clarity fetch`](#clarity-fetch) |
| `clarity setup` | Sets up a Mac with Apple silicon: llama.cpp's source and `llama-server`, the first chat model and bge-m3, torch, and a launcher on the Desktop. [`clarity setup`](#clarity-setup) |
| `clarity verify [NAME …]` | Re-hashes fetched models against their lock entries. [`clarity verify`](#clarity-verify) |
| `clarity document add FILE [--name NAME]` | Adds a file to the documents Clarity searches, in `local/documents/NAME/`. [`clarity document add`](#clarity-document-add) |
| `clarity document list [--json]` | Lists the library's folder, then each document. [`clarity document list`](#clarity-document-list) |
| `clarity document try NAME … --profile P TEXT [--json]` | Shows what a first message with TEXT would find in these documents, in a new chat on profile P. [`clarity document try`](#clarity-document-try) |
| `clarity vector make PAIRS --profile NAME` | Makes a steering vector from PAIRS, a file of contrasting prompt pairs, by reading the model of NAME, a Transformers chat profile. [`clarity vector make`](#clarity-vector-make) |

### Conversation IDs

A conversation's ID is its log file's name: `logs/ID.jsonl`. `clarity chats` lists it. `--resume`, `/resume`, `clarity export` and the `status` event's `log` use it, and `/state` gives it as `log_id`. The ID inside the log (`conversation_id` in its records) is the same, unless the file was copied or renamed.

### The project folder

`--root PATH` sets the project folder. It goes before the command: `clarity --root PATH chat --profile NAME`.

- By default, the project folder is the nearest folder, from the current one upwards, that holds both `defaults.toml` and `server.toml`.
- `mark` and `note` don't need a project folder, only the log file.

### Output and exit status

Output sent to a file or a pipe is UTF-8 on every system. On Windows, Python would otherwise use the system's code page, which can't hold every title or reply.

Clarity exits with one of four statuses:

- `0`: success, or `replay` found the output identical
- `1`: a configuration or backend error (printed as `clarity: …`), a stopped `run`, a `replay` whose output differs, a `verify` that failed, a `setup` whose question you declined, or a `chat --json` session whose `--profile` or `--resume` failed or that an unexpected error ended
- `2`: wrong command-line arguments
- `130`: interrupted with Ctrl-C

### `clarity chat`

Chats in the terminal, or with a script or another program through `--json`. The options below choose the profile or conversation, and attach files.

#### `--profile NAME`

Chats with `profiles/NAME.toml` or `local/profiles/NAME.toml`. NAME can also be a path to a `.toml` file.

#### `--resume ID`

Continues a logged conversation, as it was logged, and says what differs today. ID is an ID from `clarity chats`, or a log file's path. See the [`/resume` command](#resume-command).

#### `--attach FILE`

Attaches FILE, whole, to your first message, once the model is ready. It needs `--profile` or `--resume`, and works with `--json` too.

- FILE is a path, used exactly as given. Unlike [`/attach`](#attach-command), nothing in it is read as a range or `check`. The file-name rule is in [What Clarity reads from a file](#what-clarity-reads-from-a-file).
- Repeat `--attach` for more files. Clarity refuses a file named twice.
- Clarity reads each file before the model starts. The terminal says "Reading NAME…". A file that can't be attached stops Clarity before the long load. Only its count waits for the model.

#### `--json`

Chats from a script or another program: commands in as JSON lines, events out as JSON lines. [Scripting with --json](#scripting-with---json) describes both.

### `clarity ui`

Starts the web interface: a page on this computer, at `http://127.0.0.1:8765`. [The web interface](#the-web-interface) describes the page.

- Clarity opens the page in your browser through `local/clarity-open.html`, a private file that's deleted once the page it opens connects.
- The link it prints holds a secret made for this start, and works until Clarity stops.
- In the terminal, Enter opens the link again, and Ctrl-C stops Clarity.
- If another Clarity runs in the project, or another program holds the port, Clarity doesn't start, and says why.
- Like `clarity chat`, it first stops a llama-server that a killed Clarity left running.

### `clarity chats`

Lists your conversations in `logs/`, newest first. Each row gives:

- The [conversation ID](#conversation-ids), which starts with the local date and time
- The profile, with its description if it has one
- The title

### `clarity run`

Collects replies for a blind test into `runs/RUN_ID/`.

- FILE holds openings separated by lines that are exactly `---`.
- `--seeds N` (default 1) gives N replies per opening and profile, with seeds 42, 43 and so on.
- A thinking model's replies are their answers. The reasoning stays in the log.
- The terminal says how many calls and model starts the run makes before it begins.

#### Strengths: `--scales`

`--scales 0 4 8` runs each profile at each strength on the same openings and seeds, so `--profiles calm --scales 0 4 8` compares one vector at three strengths. Each call's `steering_scale` is the strength, logged with the origin `run`.

- Every profile needs a `[steering]` table. The run refuses one without it, by name, before any model loads, and refuses a strength given twice.
- On llama.cpp the vector is added when the model starts, so each profile and strength is its own server start. A strength whose product with the vector isn't finite in float32 is refused before any start.
- `key.json` gives each label its `steering_scale`, and the `run` record and `key.json` keep `scales`. `blind.md` stays blind: it names no profile or strength.
- The Inspect export writes one log per profile and strength ([A run's logs](#a-runs-logs)).

When a profile searches documents:

- It searches once per opening, and sends the same parts with every seed.
- The check before any model loads searches every opening. A profile that searches by meaning prepares each document's vectors then, if its vectors file isn't there or doesn't read. The terminal prints "Preparing NAME for meaning search: N parts, saved in local/documents/NAME/." once for each document it prepares.
- The run stops if a document is added again meanwhile.
- When two profiles got different parts for an opening, the run warns. The warning names each profile's parts. It also names which of these differ between the profiles, if any do: tokenizers, budgets, search lists, placements, search methods, and minimum similarities for meaning search. `key.json` keeps the warning as the opening's `notice`.

### `clarity replay`

Re-sends a logged call and compares the output.

Replay runs the call on the model entry that has the call's file. The file is the GGUF's sha256 on llama.cpp, and the source weights' `repo` and `revision` on Transformers. Replay chooses the entry this way:

- It uses the entry in `models.toml` or `local/models.toml` with the call's file. That's the call's own name if its entry has it, else the first name in sorted order that does. Equal pins mean the same bytes, so the choice can't change the output. When it isn't the call's own name, a line under the result names the entry it used.
- If no entry has the file, replay uses the call's own name, and lists the file among the differences. If that name is gone too, replay stops and lists the call's pins.
- The entry it uses must match its lock entry's pins. If a pin in `models.toml` moved since the fetch, replay refuses with the fetch hint, as a start does, even though the lock still has the call's file.
- On llama.cpp, a call made on an earlier file a fetch kept ([Earlier files](#earlier-files)) runs on that file, after a start's check. Replay says "Replayed on NAME's earlier file, PATH, the one this call was made with."
- A kept file that's gone or changed is listed among the differences, and the call runs on the current file. Replay says why, such as "Replayed on NAME's current file: the earlier file this call was made with, PATH, is gone." A changed file has another size than its record in `local/models.lock`, or doesn't match its sha256 there.
- A replay in a chat runs on the chat's model.

Replay can take three more things from the call's record:

- With `--logged-flags`, llama-server's flags. llama-server then starts with the call's logged flags instead of `server.toml`'s. They get the same checks `server.toml`'s get, so a log can't add, drop or change a flag in a way `server.toml` couldn't.
- On a steered llama.cpp call, the vector, scale and blocks. llama-server starts with them, checked like a profile's ([Steering vectors](#steering-vectors)).
- The tokenizer, read from the Hugging Face cache by its logged commit. Replay refuses a `tokenizer_revision` that isn't a commit hash.

Replay refuses these calls:

- A call that was stopped or failed, since it has no whole reply to compare. A stopped call "was cancelled, so its reply is incomplete". One stopped before its reply, or that failed, "has no reply to compare with".
- A call from an edited log. Replay refuses it before the model runs when its `message_spans`, `prompt_text` or `bos` isn't one Clarity writes. It also refuses a chat-mode call with stop strings, since Clarity never sends them: "Call CALL_ID can't be replayed: its stop isn't one Clarity writes."

### `clarity mark`

Labels a logged call's reply while reviewing, in `logs/` or a run's `calls.jsonl`. The default label is `interesting`.

- It appends one record and starts no server.
- With `--remove`, it appends an `unmark` for each mark it removes: those with that label, or the reply's only label.
- A label outside the [label set](#label-sets) in force at the end of that call's conversation, as for a mark made now, is still marked. A line after the mark names the set and its labels. `local/labels.toml` isn't read.
- Clarity refuses a log whose set isn't as Clarity writes it, and appends nothing.

### `clarity note`

Adds a note to a logged call's reply while reviewing, replacing its note. Quote TEXT if it has spaces.

### `clarity export`

Writes a conversation to `logs/exports/ID.jsonl`, or PATH, for a notebook ([Export](#export)).

- ID is an ID from `clarity chats`, or a log file's path, whose name then names the export.
- A new export replaces the old file. The line Clarity prints then says "replaced the earlier export".
- It starts no server.

With `--format inspect`, Clarity refuses `--out`. It writes Inspect logs ([Export for Inspect](#export-for-inspect)):

- A conversation becomes one Inspect log, `logs/exports/ID.eval`.
- A finished batch run becomes Inspect logs in `runs/RUN_ID/inspect/`. Give the run by its folder, `runs/RUN_ID`, or its `calls.jsonl`, not by its ID.

### `clarity fetch`

Downloads a model from `models.toml` or `local/models.toml`, converts it for the `convert` route, and records it in `local/models.lock`.

The fetch keeps a chat model's recorded GGUF for replay ([Earlier files](#earlier-files)) when the new one has other bytes, and the recorded file is still there and matches its record. Then:

- A converted model's file is renamed with the first 12 characters of its sha256 before `.gguf` (`NAME-bf16.SHA12.gguf`).
- A ready-made GGUF stays in the Hugging Face cache.
- A kept file listed where the new file goes moves aside the same way.
- The fetch says "Kept the earlier NAME as PATH (X GB). Delete it when you no longer need to replay its calls."

The fetch keeps no earlier file in these cases:

- The bytes are the same. The fetch says "NAME converted to the same file as before." for a converted model, and "NAME fetched to the same file as before." for a ready-made GGUF.
- The recorded file differs from its record.
- The model is the search model, whose file is replaced.

A hand-broken `earlier` list in `local/models.lock` stops the fetch before it downloads anything: "local/models.lock's entry for 'NAME' has a broken earlier list. Fix the list, or remove its earlier key: calls made on the files it lists then replay on the current file."

A conversion that fails, is refused or is stopped with Ctrl-C deletes its unfinished `models/NAME/NAME-….gguf.partial`; `convert.log` stays.

A model whose files ask the converter to run code stops the fetch: "REPO at REVISION asks the converter to run code from a model repo, and Clarity doesn't run a model repo's code. Not converted or recorded in local/models.lock; PATH names the code. If the model is published as a GGUF, fetch that instead, with route = "gguf"." REVISION is the revision's first 12 characters, and PATH is the model's `convert.log`. A config or tokenizer file can name a class in a `.py` file: beside it, in another repo in the Hugging Face cache, or in a folder. The converter loads such classes with `trust_remote_code=True`, so Clarity refuses each one before its code is imported ([Models and files](design.md#models-and-files)). If the converter's transformers lacks either function the refusal replaces, the converter stops before it runs, and `convert.log` names the one missing.

A pickle that names anything but a tokenizers pre-tokenizer or decoder class stops the fetch with the same sentence, and `convert.log` names the global: "convert_shim: refused to unpickle MODULE.NAME. Clarity doesn't run a model repo's code." Two tokenizers at the converter's pinned transformers, Bloom's and Cohere's, unpickle their own parts and still load. A numpy load of a pickled object array is refused the same way; llama.cpp's converter loads none.

The converter runs without `TRUST_REMOTE_CODE` and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`, even if your shell sets them: with either, a model file's pickle could run. A fetch that converts stops if `NO_LOCAL_GGUF` is set, even empty: "NO_LOCAL_GGUF is set, which makes llama.cpp's converter write the file with an installed gguf package instead of the one at the pinned commit. Unset it, then fetch again. Not converted or recorded in local/models.lock."

The converter reads `models/NAME/REVISION`, a folder of links to the files the fetch downloaded, not the snapshot folder in the Hugging Face cache, which other tools share ([Models and files](design.md#models-and-files)). The fetch deletes an earlier fetch's links there, then says "Linking N downloaded files into models/NAME/REVISION …". It stops if the folder holds a file that isn't a link (Finder's `.DS_Store` aside): "PATH isn't a link fetch made, so fetch won't delete it to link NAME's files again. Move it out of FOLDER. Not converted or recorded in local/models.lock." A link the system won't make or delete stops the fetch too, with the reason.

One fetch of a model converts at a time. A converting fetch holds a lock on `models/NAME/fetch.lock`, and a second fetch of the model stops at once: "Another fetch of NAME is running; wait for it to finish." Fetches of different models can run at once. Each write to `local/models.lock` holds a lock on `local/models.lock.lock`, so each keeps the others' records.

A gated repo needs your own Hugging Face login first ([Fetch a gated model](guides.md#fetch-a-gated-model)). Without access, the fetch stops and says how to get it. Accept the repo's licence on its Hugging Face page, and wait until access is granted. Then run `uv run hf auth login` and fetch again.

### `clarity setup`

Sets up a Mac with Apple silicon: llama.cpp's source and `llama-server`, the first chat model and bge-m3, torch, and a launcher on the Desktop. Setup says each download and build step before it runs, and skips it when it's already done.

#### How setup runs

Run setup with the `setup` group:

```
uv run --group setup clarity setup
```

- Setup needs uv, which runs it.
- It takes no arguments but `--steering`.
- It refuses while Clarity runs.

#### What setup checks and asks first

Setup checks the platform and the disk first, and says nothing unless one stops it. The disk needs what's left to keep, plus 5 GB to spare.

Then setup asks one question, before it downloads anything. The question gives:

- This Mac's memory
- What the first model and bge-m3 used together: about 4.4 GB of GPU memory and 3.2 GB of other memory, on the 32 GB Mac they were measured on
- What's left to download and keep, with the converter's share marked as an estimate when it's needed
- The disk's free space

Memory is a recommendation: setup refuses no Mac for it. With no answer (the end of input), the answer is no.

#### llama.cpp's source

Setup fetches llama.cpp's source at the commit in `server.toml` into `vendor/llama.cpp.partial`. It renames that to `vendor/llama.cpp` once it's at that commit and clean. git runs with its global and system config off.

A `vendor/llama.cpp` that setup made at another commit, an earlier release's, is moved to the new one:

1. The question says llama.cpp moves from one commit to the other, and gives the size of the source and build that setup deletes.
2. Setup fetches the new source and checks it.
3. Setup reads the old checkout's shape again, and says it's deleting it.
4. Setup deletes the old checkout with its build, and renames the new one in its place.
5. Setup builds `llama-server` again.

A checkout that setup made has this shape:

- Its own `.git` folder
- HEAD detached at its one shallow commit
- No branch, tag, stash or remote
- No tracked file changed or marked to hide a change
- Nothing untracked or ignored but `build/` without a `.gguf` in it, `__pycache__/` folders that hold only `.pyc` files, and Finder's `.DS_Store` files

[Design's Setup section](design.md#setup) says why setup reads this shape.

#### The `llama-server` build

Setup builds `llama-server`, unless one built from that commit is there. It uses:

- Getting started's two build lines
- The `setup` group's `cmake`
- An environment of `PATH`, `HOME`, `TMPDIR` and `LANG` only. Setup names the variables it leaves out that can change a build, such as `CC`.

The build's output goes to `vendor/llama.cpp/build/clarity-build.log`, which starts with cmake's version. A failed build stops setup, and so does a `llama-server --version` that doesn't report the pin.

#### The models setup fetches

Setup fetches each model it sets up that isn't fetched, Gemma 4 E4B and then bge-m3, with `clarity fetch`'s steps and refusals. A model counts as fetched when its lock entry matches and its file's size does too.

When this release moved a shipped model's pins or its conversion, setup fetches or converts your copy of it again. A conversion moved when the shipped `models.lock` has another sha256 for it, from another llama.cpp commit or other converter requirements. Setup keeps the earlier GGUF, so calls made on it still replay. It replaces bge-m3's, since no call replays on it.

- The question has a line for each, such as "NAME was converted with llama.cpp OLD; this release converts it with NEW. Setup converts it again and keeps the earlier file (X GB), so calls made on it still replay."
- When the Hugging Face cache no longer holds the model's weights, the line says "Setup downloads its weights (X GB), converts it again …". The sums count the weights too.
- An entry from a release that didn't record a pin, llama.cpp commit or converter says "an earlier release's pins" (or llama.cpp, or converter) in place of the old value.
- The question's sums count what each downloads and its new file, and the converter's environment when anything is converted.

Some models stop setup, and some are left as they are:

- If a model that setup sets up or fetches again has a hand-broken `earlier` list, setup stops before its question, with `clarity fetch`'s words.
- A model setup can't size stops it: "models.lock doesn't list NAME's files, so setup can't size it. Run clarity fetch NAME, then run setup again."
- When the disk has no room for a conversion's new file beside its earlier one, setup leaves that model as it is. It leaves the largest such model first, then the next largest, until the rest fits. Then it goes on: "There isn't room to convert NAME again (X GB) and keep its earlier file, so setup leaves it as it is. To convert it later, run: clarity fetch NAME. Or delete a model you don't use, then run setup again."
- A model whose pins moved is never left, since it wouldn't start. Nor is bge-m3, which keeps no earlier file. A disk without room for either stops setup.
- Setup leaves alone a model whose file you deleted, and your own models (`local/models.toml`).

#### The launcher

Setup writes the launcher, `~/Desktop/Clarity.command`, with mode 755. Its three lines are `#!/bin/sh`, a `cd` to Clarity's folder, then `exec` with uv's absolute path and `run --locked --no-dev clarity ui`.

- Setup replaces a launcher an earlier release's setup wrote (`run clarity ui`, for this folder and this uv).
- Setup leaves alone any other file of that name that it didn't write, or one it can't read.
- When setup can't write to the Desktop, or there's none, it says it couldn't write the file.
- In each of these last two cases, setup prints the three lines.
- Setup's last line names the launcher only when it's setup's own.

The launcher and the install stop when `pyproject.toml` and `uv.lock` disagree. To put the two files back, run `git restore pyproject.toml uv.lock` in `~/Clarity`, then start Clarity again. Don't run `uv lock` instead.

#### Torch for the Transformers backend

Setup installs torch for the Transformers backend with the `hf` extra, in Clarity's folder: `uv sync --locked --inexact --no-dev --extra hf`.

- Its download, 0.15 GB, joins the question's sums. Setup says "already done" when torch is there.
- Setup installs it after the models and the launcher, so a failed install stops setup with the chat working. Run setup again to go on.

#### The `--steering` option

With `--steering`, setup also fetches `gemma-4-e4b-official`, after torch: the weights one click makes Gemma's vector on.

- The weights' download, 16.0 GB (the model's weight files' size, as [models.toml](#modelstoml) gives it), joins the question's sums. Setup says "already done" when they're there.
- A failed torch install stops setup before the fetch.
- Once torch is installed, weights larger than Metal's recommended maximum stop setup before they're fetched, with both figures, as one click would refuse them. When torch was installed already, they stop it before its question.
- The refusal says to run `clarity setup` without `--steering` to set up the chat.
- A torch that's there but won't import (after an interrupted sync, say) stops setup at the same check. Setup gives the import's error and the line that reinstalls it, to run in Clarity's folder: `uv sync --locked --inexact --no-dev --extra hf --reinstall-package torch`.

#### Where setup stops and leaves things alone

Setup stops, and leaves the folder alone, at a `vendor/llama.cpp` it didn't make:

- One at another commit without setup's shape
- One with changes
- One that isn't a git checkout of its own

A link to a checkout at the commit is used, and setup names where it points. A dangling link is refused.

Setup also stops and leaves things alone at a `vendor/llama.cpp.partial` that:

- Is a link
- Is outside Clarity's folder, where `llama_cpp_dir` names a folder outside it
- Holds files but no `.git`
- Has a `.git` that isn't a git repository of its own
- Is a checkout at another commit

When setup has to fetch, it also stops at a link on the way to `vendor/llama.cpp` (`vendor/` itself, say).

When setup has to build, it also stops at either of these, and prints the two build lines to run yourself:

- A link at `vendor/llama.cpp`, on the way to it, or at its `build/`
- A `build/` that holds files but no `clarity-build.log`

### `clarity verify`

Re-hashes fetched models against their lock entries: `local/models.lock`'s, else the shipped `models.lock`'s. See also [What `clarity verify` checks](#what-clarity-verify-checks).

- It hashes the GGUF, or, for a `safetensors`-route model, each file in its `source_files`. When the GGUF's bytes match and its time changed, it records the hashed file's size and time. If a fetch changed the model's entry meanwhile, it records nothing and fails that model: "NAME: its entry in local/models.lock changed while its file was hashed, so nothing was recorded. Run verify again."
- It then hashes each earlier file the entry lists, and says "NAME: earlier file FILE matches its sha256." It records a changed time when the bytes match, unless a fetch changed the entry meanwhile: then it records nothing and fails that model: "NAME: its entry in local/models.lock changed while its earlier files were hashed, so nothing was recorded. Run verify again." It skips an earlier file you deleted.
- With no names, it checks every fetched model. A failure doesn't stop the next.

### `clarity document add`

Adds a file to the documents Clarity searches, in `local/documents/NAME/` ([The library](#the-library)).

- Clarity reads the file as [`/attach`](#attach-command) reads it, and says where it writes, before and after.
- NAME defaults to the file's name. A document of that name is replaced.

### `clarity document list`

Lists the library's folder, then each document.

- Each document has its name, kind, size, parts (and how many have a title) and state.
- The state is `ready`, or `unreadable` with why: `why`, the reason, and `add_again`, true when adding the file again is the way out, as the line says.
- `--json` adds `original` and `added`.

### `clarity document try`

Shows what a first message with TEXT would find in these documents, in a new chat on profile P. It counts with P's tokenizer, and runs no model.

- It shows the words searched and ignored, each part added and why, and what was left out.
- The names and the text may sit on either side of `--profile`. The last word is the text, so quote it if it has spaces.
- `--json` prints the whole object, as a turn's `found`.
- It searches by words only, and refuses a profile that searches by meaning. In a chat, [`/try`](#try-command) searches by meaning.

### `clarity vector make`

Makes a steering vector from PAIRS, a file of contrasting prompt pairs, by reading the model of NAME, a Transformers chat profile ([Making a vector](#making-a-vector)).

- It writes the vector and its record to `local/vectors/`, and prints a readout and the lines to add to a profile.
- `docs/pairs-prompt.md` is a prompt that has a coding agent or a chat app write a pairs file.
- Like `clarity chat`, it refuses while another Clarity runs in the project.

### The install command

`install.sh`, in the repository's root, is the command that Getting started's [Install with one command](getting-started.md#install-with-one-command) pipes into `sh`. It's POSIX `sh` with `set -eu`. Its whole body is one function called on its last line, so a download cut short runs nothing. It takes no options, and nothing changes where it installs.

It reads `HOME` and `PATH`, and `TMPDIR` for the folder that holds uv's installer while it's checked. The installer sits in a file only you can read, removed however the install ends.

In order, it:

1. Stops if there's no terminal (`/dev/tty`) to ask setup's question on.
2. Stops unless this is macOS on Apple silicon (`uname`) with 16 GB free in your home folder (`df`, in GB of 10^9 bytes). That's about 11 GB for the whole install (setup's 10.4 GB, and about 0.2 GB for uv, Python, Clarity and its packages), plus 5 GB to spare.
   - It doesn't check memory: setup's question says it.
   - Each refusal names the figure. The install also refuses a figure from `df` that isn't a number.
   - It writes nothing before these checks pass.
   - It doesn't check the space when `~/Clarity` holds Clarity: setup checks what it still needs to keep.
3. Runs `xcode-select -p`. If Apple's command line tools are missing, it runs `xcode-select --install`, which opens Apple's installer, and stops.
4. If `~/Clarity` exists, reads it. A folder that doesn't hold Clarity (`defaults.toml`, `server.toml`, and a `pyproject.toml` naming `clarity-chat`) stops the install, which leaves the folder alone. If `VERSION` is among the tags at its commit, nothing moves. Otherwise the highest release tag there (`vN.N.N`, compared as three numbers) is the release it moves from. The install stops, leaving the folder as it was, in these cases:
   - No tag at the commit is a release tag. The folder may be your own work, so the install links Getting started's [Move to a new release](getting-started.md#move-to-a-new-release).
   - That release is newer than `VERSION`.
   - A tracked file has changes (`git status --porcelain --untracked-files=no`). The install names up to three, a renamed file by its new name, then a count. It gives the command that sets them aside (`git stash`, with a name and email for the stash's commit) and the one that brings them back (`git stash pop`).
   - Clarity is running from the folder, or the install can't tell. Clarity's own Python tries the lock on `local/clarity.lock` without waiting, as Clarity does when it starts. With no `.venv` or no lock file, Clarity never ran there. If that Python stops with an error, the install names its status and stops too.
5. If `uv` isn't on `PATH` or in `~/.local/bin`, gets uv. `~/.local/bin` is where an earlier run put it, before a new Terminal window reads the shell profile.
   - The install downloads uv's installer for the version in `UV_VERSION` from `astral.sh`, and checks it against `UV_INSTALLER_SHA256`. It deletes an installer with another sha256 unrun, and stops. It runs the installer with `/usr/sbin:/sbin` added to the end of `PATH`, so the installer finds macOS's `sha256sum` to check uv's own download.
   - If there's no `sha256sum` even there, the install stops before downloading the installer, and names Homebrew (`brew install uv`) instead. A Homebrew bottle's sha256 is in its manifest, and Homebrew refuses a download that doesn't match it.
6. Acts on what `~/Clarity` holds:
   - If `~/Clarity` doesn't exist, it clones Clarity at the tag in `VERSION`.
   - If `~/Clarity` is at an older release, it says it's moving it, with the URL of `CHANGELOG.md` at the new tag. It fetches only that tag from the release's own URL, never the clone's remote, and checks it out with HEAD detached:
     - The fetch is shallow (`--depth 1`) only when the clone already is, so a full clone keeps its history.
     - The checkout (`--no-overwrite-ignore`) stops rather than overwrite a file git ignores where the release has one.
     - The folder's own git config still applies: a `url.insteadOf` there can send the fetch elsewhere, though only over the release URL's protocol.
     - A branch that was checked out stays at the old release, and the install says so.
     - A fetch that fails stops with git's last line. A checkout that fails stops after git's message. Either way, the folder is still at the old release.
   - If `~/Clarity` is at `VERSION`'s tag already, it says so and goes on.
7. In `~/Clarity`, runs `uv sync --locked --inexact --no-dev --group setup`, then `uv run --locked --no-dev --group setup clarity setup`, then `uv run --locked --no-dev clarity ui`.
   - The sync keeps anything installed beyond the setup group (the `hf` extra, say), and leaves out the dev group.
   - Setup and `clarity ui` both read the terminal, not the pipe.
   - `--locked` stops at a `uv.lock` that doesn't match `pyproject.toml`, instead of rewriting it.
   - After a move, a sync that fails stops with a sentence that says `~/Clarity` is at the new tag now, so the next paste goes on from there.

The programs the install runs get these environments and settings:

- uv's installer and git get an environment of `HOME` and `PATH` only (`env -i`).
- git runs with its global and system config off (`GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM=1`), and no password prompt (`GIT_TERMINAL_PROMPT=0`). `GIT_CEILING_DIRECTORIES` is set to `HOME`, so a home folder that is a repository is never read as Clarity's. `GIT_ALLOW_PROTOCOL` is set to the release URL's protocol (`https`). In `~/Clarity`, git runs no hooks, file monitor, credential helper or password program (`core.askPass`) that the folder's config names.
- The lock check runs Clarity's Python with `-I -S`, in the same environment of `HOME` and `PATH` only.
- uv and Clarity also get `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `XDG_CACHE_HOME`, each only if it's set, even to an empty value, so the install puts the models where Clarity, started from your shell, looks for them.
- `uname`, `sysctl`, `df`, `xcode-select`, `curl` and `shasum` run in your shell's environment.
- The script's own download, uv's installer, uses `curl --proto '=https' --tlsv1.2`. The clone, uv and setup download from `https://` addresses with their own settings.

[Design's Setup section](design.md#setup) says why the install passes on only these variables, and what that costs.

## Chat commands

| Command | What it does |
|---|---|
| `/help` | Lists the commands. [`/help` command](#help-command) |
| `/say TEXT` | Sends a message, exactly as written after the one space that follows `/say`. [`/say` command](#say-command) |
| `/prompt [CALL_ID]` | Shows the exact prompt text of the current reply's call (or of your last message, if its call failed), the BOS decision, and the token IDs. [`/prompt` command](#prompt-command) |
| `/prompt [CALL_ID] repr` | Shows the same, with each line shown as a Python string, so spaces, tabs and newlines are visible. [`/prompt` command](#prompt-command) |
| `/probs [CALL_ID]` | Shows a summary of the current reply's token probabilities, or the named call's, if `logprobs` was on. [`/probs` command](#probs-command) |
| `/settings` | Shows every setting, with its value and origin. [`/settings` command](#settings-command) |
| `/set NAME [VALUE]` | Changes a setting for this chat only, for example `/set temperature 0.7`, `/set seed random` or `/set samplers top_k temperature`. [`/set` command](#set-command) |
| `/regen [N]` | Makes N more replies to your last message (default 1), one after another, each a new branch. [`/regen` command](#regen-command) |
| `/regen same` | Answers your last message again, with the seeds its replies already used, under the current settings. [`/regen` command](#regen-command) |
| `/sweep NAME [VALUE …]` | Answers your last message again at each value of one setting, in the order given. [`/sweep` command](#sweep-command) |
| `/keep steering_scale [check]` | Writes this chat's strength into its profile file, which must be in `local/profiles/` and reached through no link. [`/keep` command](#keep-command) |
| `/edit [--drop N]... [--] [TEXT]` | Replaces your last message and gets a new reply, as a new branch. [`/edit` command](#edit-command) |
| `/continue [TEXT]` | Replaces the current reply's answer with TEXT and lets the model go on from it, as a new branch. Alone, it fills the input with the answer to edit. [`/continue` command](#continue-command) |
| `/attach PATH` | Attaches a file to your next message, whole, if it fits. [`/attach` command](#attach-command) |
| `/attach PATH pages A-B`, `/attach PATH lines A-B` | Attaches an excerpt: pages of a PDF, counted from the file's first page, or lines of anything else. [`/attach` command](#attach-command) |
| `/attach PATH check` | Reads the file and counts it, attaching nothing. [`/attach` command](#attach-command) |
| `/attach` | Lists the attachments waiting for your next message. [`/attach` command](#attach-command) |
| `/detach [N]` | Removes waiting attachment N, or all of them. [`/detach` command](#detach-command) |
| `/search` | Shows the documents this chat searches, each with its state. [`/search` command](#search-command) |
| `/search NAME …` | Searches these documents from now on, replacing the list. [`/search` command](#search-command) |
| `/documents` | Shows the library, as `clarity document list` gives it. [`/documents` command](#documents-command) |
| `/documents add PATH [NAME]` | Adds a file to the library, as `clarity document add` does. [`/documents` command](#documents-command) |
| `/try TEXT` | Shows what a message with TEXT would find in this chat's documents now, with no model call and nothing logged. [`/try` command](#try-command) |
| `/undo` | Goes back past the last exchange. [`/undo` command](#undo-command) |
| `/history` | Shows the conversation so far on the current branch, from its start to where you are, with each reply's marks, reading and notes. [`/history` command](#history-command) |
| `/branches` | Shows where the conversation branches along the current path. [`/branches` command](#branches-command) |
| `/compare [CALL_ID]` | Shows the replies to your last message, or to the message the named call answered, on every branch, oldest first. [`/compare` command](#compare-command) |
| `/branches all` | Shows every branch end in the conversation, newest first, wherever it is, then every marked reply. [`/branches` command](#branches-command) |
| `/switch TURN_ID` | Goes to another branch, at its newest reply. [`/switch` command](#switch-command) |
| `/mark [CALL_ID] [LABEL]` | Labels the current reply, or the reply of the call named, for example `landed` or `dropped`. A first word shaped like a call ID names a call. [`/mark` command](#mark-command) |
| `/unmark [CALL_ID] [LABEL]` | Removes a reply's mark. [`/unmark` command](#unmark-command) |
| `/note [CALL_ID] TEXT` | Adds a note to a reply. [`/note` command](#note-command) |
| `/replay [CALL_ID]` | Re-sends the current reply's call, or the call named, on the running server, and compares the output. [`/replay` command](#replay-command) |
| `/export [inspect]` | Writes this conversation for a notebook to `logs/exports/ID.jsonl`. [`/export` command](#export-command) |
| `/resume ID` | Continues a logged conversation, by its ID from `/chats`. [`/resume` command](#resume-command) |
| `/title TEXT` | Names this conversation in the chat list. [`/title` command](#title-command) |
| `/chats` | Lists your conversations in `logs/`, newest first, with their titles. [`/chats` command](#chats-command) |
| `/profiles [check NAME]` | Lists every profile, grouped by model. With `check NAME`, shows what one profile sends before your first message. [`/profiles` command](#profiles-command) |
| `/pairs [NAME [PROFILE]]` | Lists the pairs files in `local/pairs/`, by name, and the profiles a make can use. [`/pairs` command](#pairs-command) |
| `/pairs save NAME` | Saves the text on the lines after the first as `local/pairs/NAME.toml`. [`/pairs` command](#pairs-command) |
| `/vector make NAME PROFILE` | Makes a vector from `local/pairs/NAME.toml` with a Transformers chat profile. [`/vector make` command](#vector-make-command) |
| `/steer NAME DRAFTER TARGET` | Steers TARGET, a chat profile, in one click. [`/steer` command](#steer-command) |
| `/steer NAME TARGET` | Goes on to steer TARGET from `local/pairs/NAME.toml` if it exists, and from this chat's current reply if it doesn't. [`/steer` command](#steer-command) |
| `/track NAME TARGET` | Tries the vector made from pairs NAME on TARGET's model on new messages, and opens a chat that tracks it. [`/track` command](#track-command) |
| `/new` | Starts a new conversation (and log file) with the same profile, re-read from its file. [`/new` command](#new-command) |
| `/profile NAME` | Starts a new conversation with another profile, by its name in `profiles/` or `local/profiles/`. [`/profile` command](#profile-command) |
| `/state` | Shows where things are. [`/state` command](#state-command) |
| `/cancel` | Stops the call in progress, like Ctrl-C. [`/cancel` command](#cancel-command) |
| `/quit` | Stops the server and exits. `/exit`, `/q` and Ctrl-D also work. [`/quit` command](#quit-command) |
| `//text` | Sends a message that starts with `/`. [`//text` command](#text-command) |

### Typing and cancelling in the terminal

Enter sends a message. Alt+Enter, or Esc then Enter, starts a new line. Pasted text keeps its newlines.

Ctrl-C while the model works cancels the call. If part of the reply has arrived, it's kept and logged. If nothing has, no reply is added, and the call is logged like a failed one.

Your message comes back in the input, to edit or send again, in these cases:

- Ctrl-C cancelled its call before any of the reply arrived.
- It's too long for the context.
- Its call fails.

An edit comes back as `/edit TEXT`, so Enter edits again.

### Naming a call

`/prompt`, `/probs`, `/mark`, `/unmark`, `/note`, `/replay` and `/compare` act on the current reply, or on another call when their first word is its call ID. A call ID is `call-` and 12 lowercase hex digits, as the status line and `/prompt` show it. The ID must be one of this conversation's calls, failed ones included, or Clarity refuses the command; it's never read as text. A first word that only looks like an ID, such as `call-me`, is the command's own text. For example, `/mark call-me` labels the current reply "call-me".

### The status line

After each reply, a status line shows:

- The stop reason
- The reply length in tokens
- The time ("time unknown" when the record has none, as for a llama.cpp reply cancelled mid-stream)
- The seed, with its origin unless it came from the profile
- The context used: prompt plus reply tokens, of the context size
- The call ID
- For a steered reply, `steered ×S` with the scale it was steered at, or `not steered` on a profile with a vector
- For a prefilled reply, `starts with your text`

Warnings and [call flags](#call-flags) appear above it, marked `!`. A warning appears when the prompt uses more than 80% of the context.

### Control characters and quoted labels

In the terminal, `/prompt`, `/history` and the streamed reply show each of these characters as its code point, in the form ⟨U+001B⟩:

- Each control character but newline and tab
- The line and paragraph separators (U+2028, U+2029)
- Each text-direction control

No line that a chat, `clarity chats`, `clarity mark` or `clarity replay` prints sends one of these characters raw. Nor does a refusal, or a line saying why `clarity run` stopped. Most of these lines show it as ⟨U+001B⟩ too, a mark's warning among them. But a name, a path or a definition quoted in a sentence (`/settings`' definitions, a document's name) shows it as Python writes it in a string: `\x1b`.

The text sent, logged and given by `--json` is unchanged. `/prompt repr` shows Python's repr.

The terminal quotes a label with a space, a comma or a quote in it: in single quotes, or double quotes when it holds an apostrophe. It does so wherever it lists a reply's labels:

- `/history`
- `/branches all`
- `/compare`
- The Marked and Unmarked lines
- `/unmark`'s refusal

### `/help` command

Lists the commands.

### `/say` command

Sends a message, exactly as written after the one space that follows `/say`.

- Typing the message without a command does the same. Scripts use `/say`.
- Other commands ignore spaces around their arguments.
- With no text, or only spaces and line breaks, it refuses: "Type a message to send."
- In continuation mode, it sends them as your part, and a bare Enter in the terminal sends an empty part, so the model continues the document ([A continuation-mode prompt](#a-continuation-mode-prompt)). To end a part with a line break in the terminal, press Alt+Enter (or Esc then Enter) before Enter.

### `/prompt` command

Shows the exact prompt text of the current reply's call (or of your last message, if its call failed), the BOS decision, and the token IDs.

- With a call ID, it shows that call's, failed calls included.
- `/prompt [CALL_ID] repr` shows the same, with each line shown as a Python string, so spaces, tabs and newlines are visible.
- In the terminal, control characters show by their code point ([Control characters and quoted labels](#control-characters-and-quoted-labels)).
- On a continuation-mode call, a list of the document's parts follows: `priming`, `you` and `model`, each with its text, quoted. A BOS token isn't listed; the lines above say whether one was added. An empty part shows as "(nothing added)". A model's part that came back as other tokens than it wrote says "(tokenized differently from the tokens the model wrote)". Under `--json`, each model part's `as_written` in `message_spans` says the same ([A call's message spans](#a-calls-message-spans)).

### `/probs` command

Shows a summary of the current reply's token probabilities, or the named call's, if `logprobs` was on. The summary gives:

- How many tokens
- The 10 least likely chosen tokens in reply order, each with its probability and the model's likeliest other tokens

Without probabilities, it says why. Under `--json`, it returns the [`probs` result](#probs-result).

### `/settings` command

Shows every setting, with its value and origin. It also shows:

- The fixed values sent for the backend's other fields
- The model's recommended values, with the lock's notes on them, such as greedy decoding where `do_sample` is false, or a model without a `generation_config.json`
- What wasn't applied
- The context size and, on a Mac's GPU, the GPU memory the model measured at that size
- The stop strings
- The date the chat template is given, if it writes one
- On a model with a thinking format in chat mode, what its chat template does with earlier replies' reasoning
- The end-of-reply tokens llama.cpp read from the model file
- A steered profile's vector: its file, the first 12 characters of its sha256, and its blocks, marked off at `steering_scale` 0
- The chat's label set, with each label and its definition

### `/set` command

Changes a setting for this chat only, for example `/set temperature 0.7`, `/set seed random` or `/set samplers top_k temperature`. Clarity checks the value like a profile's value, gives it the origin `chat`, and logs it. With no value, the setting goes back to the profile's. See also [The Settings panel](#the-settings-panel).

It also takes the search keys `search_method`, `min_similarity` and `budget` ([Settings](#settings)), from your next message:

- With no value, a search key goes back to its base: the profile's value, else, for the method in a resumed chat that never set one, the last searched message's (origin `log`), else Clarity's default.
- `/set search_method words` stops bge-m3.
- `/set search_method meaning` warns when bge-m3 isn't fetched, as `/search` does.

`/set ctx_size N` starts the model again at N tokens and, on a Mac, says the GPU memory it measured. The Transformers backend only checks the size. A size is refused when, for example, it's over the model's trained context or over the GPU's memory, or when the chat's model file was deleted or changed since it was fetched. On llama.cpp the start checks the model file and its lock entry as a new chat does ([What a start checks](#what-a-start-checks)). A refused size leaves the old size running, unless the model's file was written in place: then the model stops. With no value, `ctx_size` goes back to the profile's or `server.toml`'s, or in a resumed chat to the logged one.

`/set label_set NAME` chooses a [label set](#label-sets) from `local/labels.toml`, and prints its labels. Clarity refuses a second word after the name. With no value, the chat goes back to the set it started with, as logged.

### `/regen` command

`/regen N` makes N more replies to your last message (default 1), one after another, each a new branch.

- Each uses the highest seed used for the message so far, plus 1, so the k-th regeneration uses the first reply's seed plus k, unless `/regen same` reused seeds.
- A cancel stops the reply being written and the rest.
- A failure stops the rest, and is reported with the replies already made.

The current reply is then the last one made.

`/regen same` answers your last message again, with the seeds its replies already used, under the current settings. It makes one reply for each seed that has no reply under those settings yet, in the order the seeds were first used.

- Use it after `/set` to see what the change does with the randomness held fixed, then `/compare`.
- If every seed already has a reply under the current settings, it says so and makes nothing.

### `/sweep` command

Answers your last message again at each value of one setting, in the order given. At each value, it runs `/set NAME VALUE`, then makes what `/regen same` would make, so every value gets the same seeds. [`/compare`](#compare-command) then shows the replies. Under `--json`, it returns the [`sweep` result](#sweep-result).

Values are split at spaces. A `prefill` value can hold spaces: quote it, as in `/sweep prefill "Well," " So, then"`. Values are split where TOML strings end, and each is read exactly as `/set prefill` reads it, so a quoted value is one TOML string: `"Sure.\n"` ends with a line break. An unclosed quote, or text right after a closing quote, is refused.

With no values, `/sweep steering_scale` tries 0, half the chat's strength, the strength itself and 1.5 times it. It uses the profile's strength when the chat's is 0. Half and 1.5 times are rounded to 6 significant digits. Any other setting needs its values, and so does a strength of 0 in the chat and the profile. With no vector, there's no strength to try.

Clarity checks each value, given or not, before anything is made. It refuses:

- A value the setting refuses, or one given twice, by name
- A reply that wouldn't fit the context, at each `max_tokens` or `prefill` swept or at the chat's own for any other setting, with the call's own sentence

`/sweep` doesn't take these settings:

- `seed`: `/regen N` makes new seeds.
- `ctx_size`: `/regen same` doesn't compare it.
- `label_set` and the search keys: a regenerated reply sends your message as it stands.

A value whose seeds all have a reply makes nothing. If every value is like that, the sweep says so, and the chat doesn't move.

On llama.cpp, a sweep of `steering_scale` starts the model again for each new strength, and once more at the end. It says how many starts before the first.

The terminal heads each value, as in "— steering_scale 2.0 (2 of 4) —", and prints each reply's status line under its value's heading as the reply ends.

When the sweep ends, after a cancel or a failure too, the setting is back as it was, with its origin. The current reply is the one it started from. Cancels and failed starts work like this:

- A cancel keeps the reply it cut short, and `/compare` lists it with the others, its stop `cancelled`. The terminal says where it stopped ("Cancelled at steering_scale 8.0 (2 of 3).").
- If the model doesn't start again at the strength the chat had, the sweep says the strength the chat is at now, and the `/set` that puts it back.
- If a start fails, and the model doesn't start again at the strength before it either, the chat ends with that error, as for `/set`. Resuming the chat opens on the reply the sweep started from, with the setting as it was.

### `/keep` command

Writes this chat's strength into its profile file, which must be in `local/profiles/` and reached through no link. It changes one number, on the file's one `steering_scale` line, and keeps every other byte and the file's mode. See also [Steered copies of a profile](#steered-copies-of-a-profile).

- `check` writes nothing. It gives the file, the line's number, and the line before and after.
- The terminal and the web page show what `check` gives, and ask before they write.
- Under `--json`, the plain form writes at once, and `check` shows the change without writing.

Clarity refuses these profiles and files, and writes nothing:

- A profile with no `[steering]` vector
- A profile in `profiles/`: copy it to `local/profiles/` under a new name.
- A profile outside `local/profiles/` (a chat started with `--profile PATH`)
- A file that's gone, reached through a link, read-only or unreadable
- A file without one `steering_scale` line of its own. A line inside a multi-line string, an inline table or another table isn't the setting.
- A file that differs from the profile this chat logged in more than that line, or whose `{ file = … }` texts differ from the ones it logged
- A file that doesn't load now

A write that fails leaves the file as it was. A file that already says the chat's strength isn't written, and the result says so.

The log keeps the profile's full path, so after the project folder moves, a resumed chat's profile counts as outside `local/profiles/`. Start a new chat on it to keep a strength.

New chats on the profile start at the new strength. The chat itself, and every chat already logged, keep the profile they started with.

### `/edit` command

Replaces your last message and gets a new reply, as a new branch. With no text, the input is prefilled with your last message. Text of only spaces and line breaks is refused, as `/say` refuses it.

- The new message keeps your message's attachments. `--drop N` leaves out its Nth (from 1). Give it once for each, with one space before the text.
- `--` ends the drops: what follows it, after one space, is your message as typed, even if it starts with `--drop`.
- The new message uses the chat's seed: the profile's, unless you changed it with `/set`.

In continuation mode, `/edit` replaces your last part. With no text, your new part is empty, so the model continues from the part before it.

### `/continue` command

`/continue TEXT` replaces the current reply's answer with TEXT and lets the model go on from it, as a new branch. TEXT is taken exactly, spaces at its ends included, as a message is. In the terminal, `/continue` alone fills the input with the reply's answer to edit; clear it to cancel.

- The call's prefill is the reply's text before its answer, then TEXT. It's logged in the call's `settings` with origin `continue`. The chat's own `prefill` setting doesn't change.
- A reply with reasoning keeps it: the reasoning and its markers go in the prefill, so the new reply's reasoning is the old one's, all of it counted as `prefilled`. A reply that was itself prefilled keeps its prefill's part and the model's.
- It uses the seed `/regen` would use next.
- The new reply's turn has `continues`, the ID of the reply you edited, and `regen_of`, as a regenerated reply does.
- TEXT and the reasoning the reply keeps are checked for control-token text, since both go in as text. The reply's markers before its answer are the model's own, so they don't flag the call `special_tokens_in_content`.
- A failed or cancelled `/continue` leaves you on the reply you edited.

In continuation mode, `/continue TEXT` is an edit: your new part is your part before the model's, then TEXT, and the model continues the document from there. It uses the seed `/regen` would use next, with origin `regen`, as in a chat. What differs: your new part has `edit_of`, as `/edit`'s does; the model's new part has no `continues` or `regen_of`, since it answers your new part; and no prefill is set.

Clarity refuses it, and sends nothing, when:

- There's no text, under `--json` or from the page: it gives the usage line.
- There's no reply yet, or the reply has no answer to edit, such as one that ended after its reasoning. To start the reasoning another way, set a prefill.
- The reply was split into reasoning and answer, and some of its output token IDs are missing, so where the answer starts isn't known.
- The prefill would end with the start of a stop string, as [`/set prefill`](#the-prefill-setting) refuses it.

### `/attach` command

`/attach PATH` attaches a file to your next message, whole, if it fits. It works in a chat-mode profile only. See also [`--attach FILE`](#--attach-file). The file-name rule is in [What Clarity reads from a file](#what-clarity-reads-from-a-file).

- It takes plain text, Markdown, code, HTML (a name ending `.html` or `.htm`) or PDF.
- The file goes at the start of the message, after the profile's framing line if it sets one, and stays in the chat.
- If it doesn't fit, the refusal gives the numbers, the start that still leaves `max_tokens` for your message as a command to copy, and how far the start that fits goes.
- A `~` at the start of PATH is your home folder.

`/attach PATH pages A-B` and `/attach PATH lines A-B` attach an excerpt: pages of a PDF, counted from the file's first page, or lines of anything else.

`/attach PATH check` reads the file and counts it, attaching nothing. It gives what the whole costs and leaves, the start that fits, the start that still leaves `max_tokens` for your message, and whether it would fit a new chat. A range before `check` counts that range too. The path is everything before an optional range and `check`, so a file whose name ends in " check" can't be attached by name.

`/attach` alone lists the attachments waiting for your next message. `/new`, `/profile` and `/resume` drop them, and say so. In a text-mode profile it refuses, as attaching does; the page asks this before its file picker opens.

### `/detach` command

Removes waiting attachment N, or all of them.

### `/search` command

`/search` alone shows the documents this chat searches, each with its state (`ready`, `missing` or `unreadable`). It also shows whether the list is the profile's or set in this chat, and whether the chat searches by meaning or by words. A chat that searches by meaning warns when bge-m3 isn't fetched, before you send.

`/search NAME …` searches these documents from now on, replacing the list.

- Each one added must be in your library and readable.
- One already in the list stays, whatever its state, and a message is refused until you stop searching it or fix it.
- Clarity logs the list as a `search` record, and keeps it when the chat is resumed.
- `/search none` searches nothing.

### `/documents` command

Shows the library, as [`clarity document list`](#clarity-document-list) gives it. It needs no chat.

`/documents add PATH [NAME]` adds a file to the library, as [`clarity document add`](#clarity-document-add) does. It says where it writes, before and after. A document of that name is replaced. The last word is NAME only when the whole isn't a file and the rest is, so a path with a space reads as one.

### `/try` command

Shows what a message with TEXT would find in this chat's documents now, with no model call and nothing logged. It shows the object the message's turn would hold.

When the chat searches by meaning and no part reaches the minimum, `/try` says how close the best part came: "Nothing matched; the closest was 0.48, and the minimum is 0.5." That shows whether to lower `min_similarity`.

### `/undo` command

Goes back past the last exchange. Your next message starts a new branch. Nothing is deleted. A message's attachments go with it, and the terminal names them.

### `/history` command

Shows the conversation so far on the current branch, from its start to where you are, with each reply's marks and notes. A reply's reasoning shows under "— reasoning —" and its answer under "— answer —", as the reply streamed. [Control characters and quoted labels](#control-characters-and-quoted-labels) says how control characters and labels show.

In continuation mode, `/history` shows each part as Python writes a string, in quotes with its spaces and line breaks, since they're part of the document. An empty part shows as "(nothing added)", in `/history` and `/branches`.

In a tracked chat, `/history` first names each tracked vector, as `/settings` does, and gives each reply's reading after its marks ([A reply's reading](#a-replys-reading)).

### `/branches` command

Shows where the conversation branches along the current path: each regenerated reply and edited message. Each is numbered ("reply 2 of 3") with its turn ID, and the current one is starred. Branches you went back from with `/undo` are listed too.

`/branches all` shows every branch end in the conversation, newest first, wherever it is. For each end, it shows:

- Where it left the rest: the reply or message it started from ("reply 2 of 4"), with its seed
- Whether it went on past that point
- Its length in turns
- How many of its replies are marked
- Its seed

Then it shows every marked reply, newest mark first, with its note.

### `/compare` command

Shows the replies to your last message, or to the message the named call answered, on every branch, oldest first. It reads only: the current reply stays.

Replies whose settings (all but the seed) agree form a group. `/compare` shows:

- The settings that differ between groups. A long value shows its end, where a `/continue` prefill differs.
- What's the same in all
- Each reply's output token count: its `output_ids`, as the status line counts them. [Log records](#log-records) says when the end token is among them.
- For two replies with the same seed in different groups, the token and character where they part
- For your last message, which seeds `/regen same` would make again

On a thinking model, where two replies part shows like this:

- The character is counted from the answer's start ("character 5 of the answer").
- When the two replies' reasoning differs, it says "These replies' reasoning differs." and gives no character, since where the answers part then tells you little.
- When the reasoning and the answers are equal, it says they part outside the reasoning and the answer.

When the groups differ in one setting and every value is a number, as after [`/sweep`](#sweep-command), the terminal and the page list the groups by value, lowest first, and number them in that order. Otherwise, they list them in the order they were made. Under `--json`, `groups` and each reply's `group` keep the order they were made.

A setting that a call from an older Clarity didn't record counts as off (`logprobs` 0, `steering_scale` 0), which it was.

### `/switch` command

Goes to another branch, at its newest reply. Nothing is sent. In a resumed conversation, it also checks that reply's prompt still renders to the same token IDs.

### `/mark` command

Labels the current reply, or the reply of the call named, for example `landed` or `dropped`. Without a label, the mark is `interesting`.

- A label outside the [label set](#label-sets) in force now, for an earlier reply too, is still marked. A line after the mark names the set and its labels.
- A first word shaped like a call ID names a call ([Naming a call](#naming-a-call)). Clarity refuses one that isn't this conversation's, and never takes it as a label.

### `/unmark` command

Removes a reply's mark. If it has marks with different labels, name the one to remove. The log keeps the mark, and records its removal.

### `/note` command

Adds a note to a reply. A reply has one note: a new one replaces it, and the log keeps both. Notes from before v0.2.0 have no ID, so they all stay.

### `/replay` command

Re-sends the current reply's call, or the call named, on the running server, and compares the output.

### `/export` command

Writes this conversation for a notebook to `logs/exports/ID.jsonl`, as [`clarity export`](#clarity-export) does.

- With `inspect`, it writes an Inspect log to `logs/exports/ID.eval`, as `clarity export ID --format inspect` does. The page refuses it.
- It takes no path. `clarity export --out` writes elsewhere.

### `/resume` command

Continues a logged conversation, by its ID from `/chats`. It takes an ID, not a path; [`--resume`](#--resume-id) takes an ID or a log file's path.

The conversation goes on with its profile, settings, `/set` values and context size as logged, starting where it left off. Clarity shows what differs today:

- A changed profile file
- Settings today's files would set differently
- Server, machine or library changes since its last call
- Whether the current reply's prompt still renders to the same token IDs
- That new messages go without the framing line Clarity put before documents by default before v0.5.4, when earlier messages have it

Resuming the conversation that's open starts its model again if its server stopped. It writes a `resume` record like any resume, so `/new` then reads the profile by its logged name.

If that start fails, the conversation stays open with its model stopped (`status: stopped`), so it can be tried again; so does a `/replay` or `/new` that would start the same model.

### `/title` command

Names this conversation in the chat list. Without a title, the list shows the first eight words of its first message. In continuation mode, it's the document's first eight words, your parts and the model's together, along its first branch, and none until the document has a word. Clarity never asks a model for one.

### `/chats` command

Lists your conversations in `logs/`, newest first, with their titles.

### `/profiles` command

Lists every profile, grouped by model. It runs before any conversation.

Models and profiles come in this order:

- The models in [shortlist.toml](#shortlisttoml), in its order, then your own models, then the test model
- Within a model, profiles go by checkpoint. Each checkpoint's Transformers profiles come before its llama.cpp ones, in the same order, so twins line up. Then come yours (`local/profiles/`) on that model.
- A profile that doesn't load is listed last, with the reason.

Each row says its model, backend and description, whether it's steered, whether its model is fetched, and its checkpoint, weights, thinking setting and weight size. The [`profiles` result](#profiles-result) gives each row's fields.

In a terminal chat, the list reads like this:

- Each model's line gives its name and why line. Then "All of these: …" gives the values every profile of the model shares, joined with " · " ("llama.cpp · Q4_0, quantized"). It's left out for a model with one profile, or when none is shared.
- A heading per checkpoint follows when the model has several.
- The date NDIF last listed a model goes on its checkpoint's heading, or on the model's line when there's no heading. Where the entries a line covers have different dates, the line gives the latest.
- Each profile follows with the values that differ, in brackets, joined with " · " (checkpoint for yours, steered, backend, weights, mode, thinking). The mode reads "chat", "transcript" (text mode) or "continuation". A profile in text or continuation mode has no thinking setting, since no chat template runs. Then come its size in GB, a mark when it's too large, and "(not fetched: clarity fetch MODEL)".
- The mark is ", larger than Metal's recommended maximum for this Mac's GPU" when the size is larger than `gpu_limit_bytes`. Where that figure can't be read, it's ", larger than this computer's memory", against `memory_bytes`.
- Among the profiles that don't load is a Transformers profile on a ready-made GGUF, or on official weights in a format only llama.cpp loads. A start refuses it in the same words, before it checks the model is fetched.

Then a line gives this computer's memory as the computer is sold (16 GB), and Metal's recommended limit for its GPU in the decimal GB the sizes use (11.5 GB). A start on the GPU refuses weights larger than that limit, on either backend. A profile without the mark can still be refused, since a start also needs memory for the context.

Where Clarity can't read the limit, because torch isn't installed or won't import, the line gives the memory in decimal GB too (34.4 GB for a 32 GB Mac). A profile without the mark can still be refused when it starts, since the GPU can use only part of the memory. A torch that won't import (after an interrupted sync, say) is named first, with its error: "Clarity couldn't import torch (REASON), so Clarity can't read Metal's recommended maximum for this Mac's GPU. The marks compare with this computer's memory instead."

Where Clarity can't read either, as on Windows, the line says so and that no row is marked.

A profile is fetched when two things hold. The lock (`local/models.lock` or `models.lock`) has an entry for its model that matches the model's entry in `models.toml`. And its weights are on disk: the GGUF at its fetched size, or the official weights for Transformers. [`clarity verify`](#clarity-verify) says more about one that isn't. A GGUF whose time alone changed counts as fetched: it isn't hashed here.

`/profiles` reads the profile's file, its model entry and the weights' file facts only. A refusal that needs the model's tokenizer or the server comes when a conversation starts.

`/profiles check NAME` shows one profile's first prompt: what the model gets for a chat's first message. That is everything before your message, a placeholder for it, and what follows it to open the reply. It runs before any chat and during a reply, and changes nothing. It reads the tokenizer from the Hugging Face cache only, so it never downloads.

Clarity finds the first prompt by rendering with a placeholder message, as it finds a call's parts, never from a list of models. In a chat profile it comes from the chat template: the profile's `template_repo`, else its model's tokenizer. The terminal prints a plain line, then the prompt with "[your first message]" and "[the reply]" in place, then any text the tokenizer reads as a single token. The plain line says whose system message the template writes:

- "Your system message, as the chat template places it."
- "No system message of yours. The chat template writes its own." Some templates write a system message when the profile sets none.
- "No system message." The template writes none.

Every chat line ends "The roles are the chat template's." Where the template drops a system message's outer spaces, as Gemma's does, the line says so. A transcript (text mode) and a continuation show at once, since no template runs.

When the first prompt can't be shown, the line says why instead, and the terminal shows the profile's system message as written:

- "The chat template isn't on this computer yet, so Clarity can't show what it writes." Fetch the model to see it.
- "Clarity can't show this profile's first prompt: REASON." The template changes, leaves out, repeats or reorders the placeholder message, or fails on it.
- The sentence a start gives when the tokenizer has no chat template, or when the template writes today's date and the profile sets no `template_date`.

A profile that doesn't load shows the loader's sentence. NAME is a name from `profiles/` or `local/profiles/`, not a path.

### `/pairs` command

Lists the pairs files in `local/pairs/`, by name, and the profiles a make can use. [The pairs file](#the-pairs-file) says what a file holds.

- With NAME, it checks `local/pairs/NAME.toml` as `make` would, and gives its counts and description, or its problem.
- With PROFILE too, it shows the first pair as that profile would send it. Under `--json`, the result holds every prompt.
- A PROFILE a make would refuse is refused, one too large for this Mac's GPU included.
- It reads each file by name, never through a link: a link at `local`, `local/pairs` or the file is refused.
- It changes no chat, model or file, and runs before any conversation.
- Only `/pairs save` reads lines after the first: text there is refused with the usage.

`/pairs save NAME` saves the text on the lines after the first as `local/pairs/NAME.toml`. It saves the text exactly as sent, readable only by you on Linux and macOS (mode 0600).

- In the terminal, Alt+Enter (or Escape, then Enter) starts each new line, and Enter sends it all.
- It says whether it replaced a file.
- A text that isn't a pairs file is still saved, so `/pairs NAME` can say why.
- It changes no chat or model.

`/pairs save` refuses:

- An empty text, or one over 4 MB
- A NAME other than letters, digits, `-` and `_`, and the name `save`
- A link at `local`, `local/pairs` or the file

### `/vector make` command

Makes a vector from `local/pairs/NAME.toml` with a Transformers chat profile, as `clarity vector make local/pairs/NAME.toml --profile PROFILE` does. It makes the same files, progress and readout ([Making a vector](#making-a-vector)). It runs before any conversation.

- It reads the pairs file by name, never through a link.
- Everything the file or the profile can refuse is checked before the model starts, and a refusal changes nothing.
- Once the model has started, the open chat ends, since Clarity keeps one model loaded. The chat is saved whole, and `/resume` opens it as it was.
- Attachments waiting are dropped and named.
- When the make ends, made, refused or stopped, its model is freed, so no chat and no model are loaded.

Ctrl-C (or `/cancel`) stops the make between prompts and writes nothing. A model that's loading stops once it has started. A stop before the model starts leaves the chat open.

### `/steer` command

`/steer NAME DRAFTER TARGET` steers TARGET, a chat profile, in one click. Write the description on the lines after the first. It runs these steps:

1. DRAFTER writes the pairs in a new chat, from the prompt in `docs/pairs-prompt.md`, filled with the description.
2. Clarity checks the reply as `/pairs NAME` would.
3. Clarity saves the reply as `local/pairs/NAME.toml`.
4. Clarity makes a vector as `/vector make` does, with the target's maker.
5. Clarity writes `local/profiles/NAME-TARGET.toml`.
6. Clarity opens a chat on that profile.

DRAFTER is a chat-mode profile whose `max_tokens` leaves room for the pairs file. The shipped `smol-chat`'s 128 stops before the file ends.

TARGET must be a chat-mode profile; `/steer` refuses a text-mode one first. The maker is found, not named: the one unsteered Transformers chat profile that reads the same prompt as TARGET (for `gemma-4-e4b`, `gemma-4-e4b-official`). Reading the same prompt means the same tokenizer, chat template, `template_kwargs`, `template_date` as written, `system` and `priming`.

A profile with `[[track]]` tables, such as the copy `/track` writes, is passed over when an untracked one reads the same prompt; when none does, it's the maker, since a make reads the prompt untracked. Tracked profiles that differ only in their description and `[[track]]` tables count as one, the one with fewest tables, so `/track` on a tracked maker doesn't add a second. A TARGET that is itself an unsteered Transformers chat profile is its own maker, even when another profile reads the same prompt. With none, the refusal says how to make one: a copy of TARGET's profile in `local/profiles/` under a new name, with `backend = "transformers"` and no `[steering]` table.

When the Transformers backend can't load TARGET's model, such as a ready-made GGUF or gpt-oss's MXFP4 weights, the refusal gives the backend's reason. The copy then needs a model the backend loads with the same tokenizer, which reads the same prompt. The refusal names such a model from `models.toml` or `local/models.toml`, or says there's none, which model types steering runs on, and how to add one. A model whose `repo` is TARGET's `tokenizer_repo`, such as `gemma-4-e4b-official` for `gemma-4-e4b`, comes first; a fine-tune or base model with the same tokenizer is named only when no such model is listed. When several models qualify alike, it names them all. It gives no fetch line: once the copy exists, one click gives the fetch as setup, after its memory check.

With no maker, when TARGET's GGUF is on this computer and steering hasn't been checked on its architecture, as for `gpt-oss-20b`, the refusal says only that: no maker could help.

Everything that can refuse is checked before the draft. Clarity says these three problems at once, with the commands that set up what's missing:

- A model not fetched
- Torch not installed
- With torch installed, a maker on `device = "mps"` whose weight files are larger than Metal's recommended maximum. This is checked from the lock's sizes, before the maker is fetched too.

A torch that's there but won't import is refused at the check against Metal's recommended maximum. The refusal gives its error and the line that reinstalls it, to run after quitting Clarity.

Clarity says the rest one at a time:

- A name that's taken in `local/pairs/`, `local/vectors/`, `profiles/` or `local/profiles/`, or that the save or the make would refuse
- A link at `local/pairs`, `local/vectors` or `local/profiles`
- No maker, or more than one, or a maker that doesn't match the target's file in type, width and block count
- A profile in `profiles/` or `local/profiles/` that can't be read, since it could be the maker. The refusal names the file and why.

Nothing is ever replaced. Attachments waiting in the open chat are dropped and named when the draft chat starts.

A draft that fails the check, or didn't end at the model's own end (it stopped at `max_tokens`, a full context or a stop word), saves nothing and leaves the draft chat open. **Regenerate** there, then run `/steer NAME TARGET`. The check's sentences name the draft, not the file it would be saved as. The draft is an ordinary call, logged and replayable.

The steered profile is the target's file with its description, `steering_scale = 1.0` and a `[steering]` table for the middle block.

Ctrl-C (or `/cancel`) stops the draft with nothing saved, or the make with the pairs file saved. `/steer` runs before any conversation.

`/steer NAME TARGET` goes on to steer TARGET from `local/pairs/NAME.toml` if it exists, and from this chat's current reply if it doesn't. It makes the same checks and files as `/steer NAME DRAFTER TARGET`, from the check step. Use it after a stopped make, after a draft that failed (**Regenerate** first), or with a pairs file of your own.

### `/track` command

`/track NAME TARGET` tries the vector made from pairs NAME on TARGET's model on new messages, then opens a chat that tracks it. TARGET is a Transformers chat profile, steered or not. It runs these steps:

1. `check`: Clarity finds the vector by its make record: the one in `local/vectors/` made from pairs NAME on TARGET's model. It says "Using FILE: it was made from these pairs on this model."
2. `held_out`: Clarity loads TARGET's model unsteered and tries the vector on new messages ([Tried on new messages](#tried-on-new-messages)). It says "Trying it on new messages: reading the vector's N prompts again, then 16 new messages under each side, M prompts, about as long as the make.", counts the prompts as a make does, then says how the vector did, in the try line's words ([A reply's reading](#a-replys-reading)), and writes the try's record, `STEM.held-out.json`, beside the vector. A record from an earlier try is replaced, and the line says so.
3. `profile`: Clarity writes `local/profiles/NAME-TARGET-tracked.toml`: TARGET's file with its description replaced and a `[[track]]` table added at the block the try picked, or came closest at. A TARGET that already ends in `-tracked` doesn't get the suffix twice, so a tracked profile can track a second vector. A steered TARGET whose name starts with `NAME-`, as one click's copy does, gets `TARGET-steered-tracked.toml` instead, so NAME isn't written twice. When the vector didn't pass, the line adds "Its readings will say it didn't pass."
4. `open`: Clarity opens a chat on that profile.

A chat open when the model loads ends, as a make ends it. Everything else that can refuse is checked before the model loads, and a refusal changes nothing:

- A llama.cpp TARGET: "TARGET runs on llama.cpp, which can't be tracked. Track PROFILE, the Transformers profile that reads the same prompt." With no such profile, the refusal says how to make one, as `/steer`'s does.
- No vector made from NAME on TARGET's model: "No vector named NAME was made on MODEL. Make one with /steer, then run this again." A make record whose vector is gone, or a record named after NAME that can't be read, isn't a vector made from NAME, but the refusal names it and says why: "No vector named NAME was made on MODEL that Clarity can use: RECORD says it was made from these pairs on this model, but VECTOR isn't there." With more than one, Clarity names them all and asks for exactly one.
- A text-mode TARGET, a name that's taken in `profiles/` or `local/profiles/`, a TARGET that tracks the vector already, a vector whose file changed since its record, that doesn't fit TARGET's model or whose direction at one of its blocks is all zeros, a vector in TARGET's `[steering]` or `[[track]]` tables that a chat on TARGET would refuse, in that chat's words (one that's gone or changed, say), and a link or anything but a plain file where the try's record goes.
- A make record the try can't use, since Clarity reads it as a file it didn't write: "RECORD isn't a make record Clarity can use: REASON." The record needs its vector's sha256; its pairs' file, sha256 and text; prompts on both sides, each a pair number and a list of one or more token IDs that TARGET's tokenizer has; and a readout whose blocks each have a block number and a gap, finite at each of the vector's blocks.
- A prompt longer than TARGET's context size, which can happen when the vector was made at a larger one. For the vector's own prompts: "Pair P's SIDE prompt in RECORD is N tokens, more than TARGET's context size, CTX. Raise ctx_size in TARGET." For the try's: "The try's new message K of 16, under the SIDE side of the first system pair whose sides differ, is N tokens, more than TARGET's context size, CTX. Raise ctx_size in TARGET."
- Pairs with nothing to try: pairs that differ only in the message, or that hold one of the try's messages. The refusal says which, then "Nothing is tracked. To read it anyway, add this to a Transformers profile; its readings will say they weren't tried:" and a `[[track]]` table at the vector's middle block.

Once the model has loaded, the try still stops if the pairs read differently than when the vector was made. Then nothing is written.

Ctrl-C (or `/cancel`) stops it at the next step or prompt, and the line says what's kept: before the try's record is written, nothing; at the `profile` step, the record; at the `open` step, the record and the profile.

### `/new` command

Starts a new conversation (and log file) with the same profile, re-read from its file.

### `/profile` command

Starts a new conversation with another profile, by its name in `profiles/` or `local/profiles/`. It takes a name, not a path; [`--profile`](#--profile-name) takes a file.

- The server restarts only if the model file, the context size or the backend changes.
- When the profile's model isn't fetched, it says "MODEL isn't on this computer yet.", then the file it looked for, if any, and the line that fetches it. Every command that needs the model says this.
- The page shows this as a notice, not as a start that failed.

### `/state` command

Shows where things are. The terminal prints one line:

- The conversation and its profile
- How many turns the current branch has
- Whether the model is starting, ready or stopped (or none is loaded)
- Your last message, if its call failed

Under `--json`, it returns the [`state` result](#state-result). `/state` runs during another command, as `/cancel` does, so a page that reloads mid-reply can draw itself.

### `/cancel` command

Stops the call in progress, like Ctrl-C: a reply (`/say`, `/regen`, `/edit`, `/continue`), a `/replay`, a `/sweep`, a `/vector make`, a `/steer` or a `/track`. It also stops an `/attach` reading a file.

- It runs during another command, as `/state` does, for scripts and the web interface.
- It says which command it stopped, or why it stopped nothing: nothing was running, or the running command (such as a model start) can't be stopped.
- From the page, `/cancel UPLOAD_ID` names an upload. Its read stops if it's running, and is refused with "Stopped reading NAME." if it hasn't started yet.

[The message box](#the-message-box) describes the page's **Stop**.

### `/quit` command

Stops the server and exits. `/exit`, `/q` and Ctrl-D also work.

### `//text` command

Sends a message that starts with `/`.

## Scripting with --json

`clarity chat --json` reads one command per line on stdin, and writes one event per line on stdout, both as JSON. It runs every command in [Chat commands](#chat-commands) except the terminal's own forms: `/exit`, `/q`, `//text`, `/prompt repr` and `/edit` with no text. With `--profile` or `--resume`, it starts with that, and if that fails it sends the error and quits, as the terminal does. Without either, send a `profile` or `resume` command first.

A command is `{"command": "say", "args": "Hello", "id": 1}`. `command` is a chat command's name without the slash, `args` is the text that would follow it, and `id` (optional, any JSON value) is copied into the command's `result` or `error`. Ctrl-C ends a `--json` session; to stop a running command, send `cancel`.

### How commands run

Commands run one at a time, in order. Some run as soon as they're read:

- `cancel`, `state`, `chats` and `profiles` always do, so `cancel` can stop a reply that's being written, and the others can answer during one.
- `settings`, `prompt` and `pairs` do too while a reply is being written or replayed, or a file is read (not while a model starts).

`cancel`'s result names the command it stopped (`"cancelled": true, "command": "say"`), or gives a `reason` it stopped nothing. Send it after the command has started, after its first event: a `cancel` read while the command is still queued finds nothing running.

A record that `history`, `branches`, `compare`, `prompt`, `probs` or `settings` can't use is a `ConfigError`, and the session goes on: "/NAME: Can't read this chat's records (TYPE: MESSAGE). A log another program wrote or edited can cause this; if not, it's a bug in Clarity." `/resume` and export say the same of "the records of PATH". `replay` checks the call's record before anything starts, and names what's missing.

End of input quits, like `quit`. With attachments waiting, it sends `quit`'s result, which lists them as `dropped`.

Input is UTF-8, whatever the console's encoding. A line that isn't is an `InputError`. Output is ASCII: other characters are written as `\u` escapes.

### Events

| `event` | Sent when | Other fields |
|---|---|---|
| `text` | reply text streams in | `text`, `at` and `end`, and on a model with a thinking format in chat mode, `part`. [`text` event](#text-event) |
| `reply_start` | before each reply of `/regen N`, and before `/continue`'s one | `k` (which reply, from 1), `n`, `seed` |
| `sweep_value` | before each value of `/sweep`. The terminal prints "— steering_scale 0.0 (1 of 3) —". A value whose seeds all have a reply, such as the chat's own strength in a default sweep, makes nothing and isn't counted | `name`, `value`, `k` (which value, from 1), `n`, `from_reply` (the reply the sweep started from and ends on); with the first, on llama.cpp, `starts`, the model starts the sweep needs |
| `status` | a model is starting, ready, or has stopped. Stopped means its server exited: the call that found it fails, and resuming the conversation starts it again | `status`, and `profile` (its name), `log` or `conversation_id`. `log` is as `/resume` was given it: a log file's name, or for `--resume` the ID or path you typed |
| `building` | a meaning search prepares a document whose vectors file isn't there or doesn't read: one before the first part, and one after each. The terminal prints "Preparing NAME for meaning search: N parts, saved in local/documents/NAME/." once, and the page shows it above the message box | `name`, `done`, `total` |
| `making` | `/vector make` or `/track`'s try has read a prompt, at the steps the terminal prints ("4 of 16"): up to ten, the last at the total | `done`, `total` |
| `steer` | `/steer` begins a step, in this order: `draft` (once the draft chat has started), `check`, `save`, `make`, `profile`, `open`. The second form skips `draft`, and skips `save` when it reads `local/pairs/NAME.toml`. Between them come `notice` events and the make's `making` events | `step`; for `draft`, `conversation_id` (the draft chat's) |
| `track` | `/track` begins a step, in this order: `check`, `held_out`, `profile`, `open`. Between them come `notice` events and the try's `making` events | `step` |
| `notice` | Clarity says a line: from a meaning search's embedder, `/vector make`, `/steer` or `/track` | `text`. [`notice` event](#notice-event) |
| `reading` | `/attach` starts reading a file (the terminal prints "Reading NAME…"); not when it reuses the text it read last, for the same bytes. With `--json --attach`, a `reading` line for each file comes before the session starts. `/documents add` sends one too. | `name` |
| `writing` | `/documents add` is about to write the document's folder | `folder` (relative to the project) and `replacing` (whether a document of that name is there) |
| `record` | a record is appended to the log | `record`: exactly what was written. Record events are the log, in order. |
| `result` | a command finished | `command`, `id`, and `result`: what the command returns. It may repeat records already sent as `record` events. See [Command results](#command-results). |
| `error` | a command failed, or a line wasn't a command | `command` and `id` (for a command), `type` and `message`; for a `SearchRefused`, `problems`. [`error` event](#error-event) |

#### `text` event

Beside `text`, a `text` event has these fields:

- `at` and `end` give where the piece sits in the reply being written, in characters (Unicode code points), so a reader that joins mid-reply keeps the pieces at or past `/state`'s `reply_end`.
- On a model with a thinking format (gpt-oss, and Gemma 4 with thinking on or off) in chat mode, it also has `part`: `reasoning` or `answer`. There, marker and header text, and text the format's rule can't place, reaches no event. That means a reply's events, joined by part, are its turn's reasoning and answer.

#### `notice` event

A `notice` event's `text` is a line Clarity says. It comes in these cases:

- A meaning search starts the embedder, and finds its file's modified time changed and its bytes the same. The `text` is "The embedding model's file's modified time changed since it was fetched; its bytes still match, so the new time is recorded in local/models.lock." The terminal prints the line; the page doesn't show it.
- `/vector make` says each line before it reads: the profile's warnings, then "Reading N prompts (n pairs) with MODEL on DEVICE…". Then come "This chat has ended: …", once its model has started with a chat open, and `not_kept` ([The attach sheet's sentences](#the-attach-sheets-sentences)) if attachments were waiting.
- `/steer` names the drafter before its `draft` step, then the saved file and the profile written. The draft chat's warnings and the make's lines come as notices too.
- `/track` names the vector it uses, the prompts its try reads and "This chat has ended: …", then how the vector did, the record written and the profile written.

#### `error` event

`type` takes one of these values:

- `ConfigError`, or one of its kinds:
  - `DocumentRefused`, for a file or document Clarity can't read or write
  - `DoesntFit`, for an attachment that doesn't fit
  - `Stale`, for a document that isn't in your documents (`missing`)
  - `Unreadable`, for a file in a document's folder Clarity can't read, such as a `parts.jsonl` that isn't the one Clarity built
  - `SearchRefused`, for a search refusal. At **Send**, nothing was sent, and the message stays unanswered.
  - `NotCached`, for a tokenizer that isn't in the Hugging Face cache
  - `NotFetched`, for a command whose model isn't fetched. Meaning search without its embedder is a `SearchRefused`, with the problem `no_embedder`.
- `ContextError`
- `BackendError` or `CancelledBeforeReply`
- `InputError`

Any other type is an unexpected error, after which the session quits.

A `SearchRefused` also has `problems`, why as data. A problem with a document is `{"document", "state"}`, where `state` is one of these values:

- `missing`
- `unreadable`, with `why`, the reason, and `add_again`, whether adding the file again is the way out, as for a `parts.jsonl` that isn't the one Clarity built
- `profile_missing`, with `profile`
- `control_tokens`, with the part's `ordinal`, `title`, `page` and `tokens`
- `too_long`: a part past 8,192 tokens, with its `ordinal`, `title`, `page` and `tokens`

A problem with no document is one of these values:

- `no_fts5`
- `too_long`: the message, with its `tokens`
- `no_embedder`: bge-m3 isn't fetched
- `embedder`, with `why`, the embedder's reason

The message names the chat's commands, such as `/documents add PATH NAME`. It names `clarity document …` only on the command line: a run, `document try`, or a chat that didn't start.

### Command results

Each command's `result` holds the fields below. Two shapes recur:

- A SUMMARY is an attachment's record without its `text`, plus `n`, its number in the list.
- A RANGE has `unit`, `range`, `tokens`, `tokens_at_least`, `left` and `marker`.

| Command | `result` holds |
|---|---|
| `say`, `edit` | `call` (the call record) and `warnings`; and `reasoning`, the reply's reasoning, when it has some ([Log records](#log-records)' `turn`) |
| `continue` | `replies`, a list of one `call` and its `warnings` (and `reasoning`), as `regen` gives them |
| `regen` | `replies`, a list of `call` and `warnings` (and `reasoning`, as `say` has it), and `stopped` (why it stopped early) if a reply failed. A cancel ends it without `stopped`, whenever it comes. `/regen same` adds `seeds`, the seeds it set out to make. `server_stopped` is true when the reply that failed found the model's server stopped. |
| `sweep` | `name`, `values`, `from_reply` and `setting`; on an early end, `cancelled`, or `stopped` and `server_stopped`; `not_back`. [`sweep` result](#sweep-result) |
| `keep` | `name`, `path`, `line`, `before`, `after` and `wrote`, and `already` when nothing needed writing. [`keep` result](#keep-result) |
| `prompt` | `call`, `replays`, `prompt_attachments`, `found`, `placement` and `control_runs`. [`prompt` result](#prompt-result) |
| `probs` | `call_id`, `logprobs`, `tokens` and `least_likely`, and with no probabilities, `reason` and `unavailable`. [`probs` result](#probs-result) |
| `settings` | Every setting and the facts `/settings` shows, and the chat's `sweep`, `documents` and `label_set`. [`settings` result](#settings-result) |
| `set` | `record` and `setting`, and for some settings `warnings`, `memory` or `labels`. [`set` result](#set-result) |
| `undo`, `switch` | `head` and `head_text`, null at the start; `undo` adds `attachments` (the undone message's, as SUMMARYs, which went with it); `switch` adds `render` |
| `history` | `head`, `track` and `turns`, with attachments, search results, reasoning and readings. [`history` result](#history-result) |
| `compare` | `message`, `replies`, `groups`, `same`, `same_prompt`, `pairs` and `again`. [`compare` result](#compare-result) |
| `branches` | `head` and `forks`; with `all`, `head`, `ends` and `marked`. [`branches` result](#branches-result) |
| `mark`, `unmark`, `note` | `records`: the records appended. `warnings`, only for a mark whose label isn't in the label set in force. It's one line that names the set and its labels. It gives the label as the record has it, quoted as on the Marked line when the label holds a space, a comma or a quote. |
| `title` | `record` |
| `replay` | `replay`: the replay record |
| `export` | `path`, `format`, `replaced`, the call counts, `steered`, `steered_on_transformers`, `attachments`, `found` and `unavailable`. [`export` result](#export-result) |
| `chats` | `chats`, each with `log_id` (the log file's name: see [Conversation IDs](#conversation-ids)), `openable`, `conversation_id` (the ID inside the log; null if it can't be read), `path`, `profile`, `description` (the profile's), `model`, `started`, `title`, `title_set` and `error`. `openable` says whether `/resume` takes that name: letters, digits, `_`, `-`, and dots after the first character |
| `profiles` | `profiles`, `families`, `memory_bytes`, `gpu_limit_bytes`, `torch_error` and `not_checked`; with `check NAME`, `profile`, `toml`, `problem`, `chat_template` and `first_prompt`. [`profiles` result](#profiles-result) |
| `pairs` | Without NAME, `files` and `profiles`; with NAME, the file's fields and `problem`; with PROFILE too, its `prompts`; for `save`, `saved` and `replaced`. [`pairs` result](#pairs-result) |
| `vector` | The files written, the pairs, readout and snippet, and `ended`, the chat the make ended. [`vector` result](#vector-result) |
| `steer` | `name`, `draft`, `pairs`, the vector's files, the steered profile and chat, and `weights_note`. [`steer` result](#steer-result) |
| `track` | `name`, the vector, the try's record and verdict, the tracked profile and chat. [`track` result](#track-result) |
| `attach` | `attached`, `pending`, `free`, `left` and `already_in_chat`; alone, `pending`; with `check`, `check`. [`attach` result](#attach-result) |
| `detach` | `detached` and `pending`, as SUMMARYs |
| `search` | `searching`, `origin`, `method` and `warnings`. [`search` result](#search-result) |
| `try` | `found`, as a searched message's turn holds it ([Log records](#log-records)). `refused`: the sentence a message that found these parts would be refused with (a part holding this model's control token), worded as the [`error` event](#error-event)'s `message`, or null. `closest`: when a meaning search matched nothing, the best part's similarity, else null |
| `documents` | Alone: `documents` and `folder` (the library's absolute path, for showing; it's never logged), as `clarity document list --json` gives them. With `add`: `added` (the manifest), `written` (the paths, relative to the project) and `replaced` (whether it replaced a document of that name), after a `reading` and a `writing` event (`folder`, `replacing`). |
| `quit` | `quit` (true), and `dropped` when attachments were waiting: they aren't kept, since an attachment is logged only with its message |
| `profile`, `new` | `conversation_id`, `profile`, `model`, `mode` and `warnings`; `dropped` when attachments were waiting in the chat it replaced: each one's record without its `text`, plus `n`; `search_not_kept`, a sentence, when that chat's own search list (set with `/search`) isn't the new chat's |
| `resume` | The fields of `profile` and `new`, plus `resume`, `head_text` and `differ`. [`resume` result](#resume-result) |
| `cancel` | `cancelled`, and `command` or `reason`; for `/cancel UPLOAD_ID`, `upload` |
| `state` | What's running, the model, Clarity's version, and the conversation's state. [`state` result](#state-result) |
| `help` | `commands`, each with `usage` and `help` |

#### `prompt` result

`/prompt` returns these fields:

- `call`: the latest call record, or the one named, which can be a failed one; null before any. It's the record as logged, the same before and after a resume.
- `replays`: the call's `replay` records, oldest first, read from the log
- `prompt_attachments`: each message in the call's prompt that had attachments, on whatever branch, as `turn_id`, `text` and `attachments` (SUMMARYs). Empty for none.
- `found`: what search found for the message the call answered, as its turn logged it ([Log records](#log-records)). Null for a message that wasn't searched.
- `placement`: where that message's block went, `start` or `end`. Null for a message that wasn't searched.
- `control_runs`: for a reply with no thinking format that wrote control tokens (the `control_tokens_in_output` flag), its output IDs in runs; null for any other call. Each run has its `text`, its `tokens` (a half-open range of output positions, as in `output_spans`) and `kind`. `kind` is `marker` for a run of control tokens, decoded with them shown, and null for the text between.

#### `probs` result

`/probs` returns these fields:

- `call_id` and `logprobs` (the call's record)
- `tokens`: each has `index`, `id`, `text`, `start` and `end` (its characters in the reply's text), `logprob` and `top` (each `id`, `text`, `logprob`).
  - `text` is the token's own text, special tokens included. A character split across tokens belongs to the token that completes it.
  - `start` and `end` index the reply as written (`output_text`, which holds a thinking model's reasoning too), without special tokens, so a special token or a stop string has `start` equal to `end`.
  - `start` and `end` are null for every token if the tokenizer's decoder doesn't build the text up token by token, or its text doesn't begin with the reply's.
- `least_likely`: up to 10 of the same entries, in reply order

With no probabilities, both lists are empty, `reason` is a code (`no_reply`, `failed`, `off`, `cancelled` or `other`), and `unavailable` says why.

#### `settings` result

`/settings` returns these fields:

- `profile`
- `settings`: each with its value and origin. A row set with `/set` also has `profile`, the profile's own value and origin.
- `model_name`: the last part of the model's tokenizer repo
- `backend`, `backend_settings`, `eog_tokens` and `recommended`
- `not_applied`: what the backend can't apply at the current values, as the next call will report. Empty on llama.cpp.
- `ctx_size`: its value, origin and `base`, the value and origin `/set ctx_size` goes back to, and `trained`, the size the running model was trained on, as its start recorded it (`n_ctx_train` on llama.cpp, `max_position_embeddings` on Transformers). Null before a model runs.
- `memory`: on a Mac's GPU, what the running model measured at its start: `total_mib`, `model_mib`, `kv_mib`, `compute_mib`, `limit_mib` and `text`, the sentence `/set ctx_size` says. Null elsewhere.
- `stop`: the stop strings each call sends, and `stop_origin`, `profile` when the profile's `stop` key sets them, or `default`
- `template_date`: the date the chat template is given, as `value` and `origin` (`today` or `profile`). Null when the template writes no date.
- `earlier_reasoning`: on a thinking model, what its chat template does with an earlier reply's reasoning, as the `conversation` record logs it. Null on other models and in text mode.
- `steering`: `file`, `sha256` and `layers` of the profile's vector, or null
- `track`: one entry per `[[track]]` table, in order, or null with none: `file`, `sha256`, `layers`, and `held_out`, how the vector did when tried on new messages ([Tried on new messages](#tried-on-new-messages)).
- `sweep`: what `/sweep steering_scale` would make with no values, as `name`, `values` and `starts`. Each of `values` has `value` and `seeds`, the seeds it would make a reply at, none where every seed has one. `starts` is the model starts the sweep would take, 0 off llama.cpp. `sweep` is null when the strength is 0 in the chat and the profile, or the current turn isn't a reply.
- `documents` (null in text mode): each search key, `search_method`, `min_similarity` and `budget`, with its value, origin and `base`, the value and origin `/set NAME` goes back to
- `label_set`: its `value` (the set's name, or null), `origin` and `base`, as `ctx_size` has them, and `labels` (each `label` and `definition`; empty with no set), from the chat's own state. From `local/labels.toml` as it is now, it also has `sets` (its sets' names, in the file's order; empty with no file or one Clarity can't read) and `problem` (why it can't be read, or null; no file is no problem).

#### `set` result

`/set` returns `record` (the `setting` record) and `setting` (its value and origin). Some settings add more:

- `search_method`: `warnings`, as the [`search` result](#search-result) has them
- `ctx_size`: `memory`, as the [`settings` result](#settings-result) has it, and `status` events, `starting` then `ready`
- `label_set`: `labels`, as the `settings` result has them
- A new `steering_scale` on llama.cpp: the same `status` events as `ctx_size`
- `prefill`: `notices`, what `/set` says of the new prefill: control-token text in it, in text mode no leading space, and in chat mode a part the model's reply format can't place

Because the events come once the value's checks pass, a value refused before any start sends none, and on llama.cpp neither does the size already running.

#### `sweep` result

`/sweep` returns these fields:

- `name`
- `values`: in order, the values it went to. Each has `value`, `seeds` (those it set out to make, as `/regen same`'s) and `replies` (as `regen`'s).
  - A value whose seeds all had a reply isn't listed.
  - When a cancel or a failure ended the sweep early, the last value listed is where. Its `replies` may be empty.
  - `values` is empty when every value already had a reply for every seed.
- `from_reply`: the reply it started from and ends on
- `setting`: the setting at the end, with its value and origin
- `cancelled`: true when a cancel ended it
- `stopped`, when a failure ended it: the failure's sentence. It leaves out "Start the model again to go on." once the sweep's ending has started the model.
- `server_stopped`, when a failure ended it: true when the model is still stopped once the sweep has ended
- `not_back`, when the setting couldn't go back: `value`, `origin` (`chat` or `profile`) and `reason`

#### `keep` result

`/keep` returns these fields:

- `name`: `steering_scale`
- `path`: the profile file, such as `local/profiles/mine.toml`
- `line`: its number, from 1
- `before` and `after`: the line as it is and as it will be, without its line end
- `wrote`: true once the plain form wrote it; false for `check`

When the file already says the chat's strength, `before` and `after` are the same, `wrote` is false, and `already` is the sentence that says so.

#### `history` result

`/history` returns `head`, `mode`, `track` and `turns`. `mode` is the profile's, `chat`, `text` or `continuation`. `track` is each tracked vector as `/settings` gives it, or null in a chat that tracks none. Some turns have more fields:

- A message sent with attachments has `attachments`, as SUMMARYs (no text).
- A message searched by words has `found`, with no text: `method` (`words`), `words`, `ignored`, `documents` (names), `matched`, `tokens`, `budget`, `parts`, `left_out` and `considered`. Each of `parts` has `id`, `title`, `page`, `rank`, `title_words`, `words` and `tokens`. `left_out` gives how many matches were left out for each `why`, every one, not only the 50 a turn lists: `budget`, `already in the chat`, `not considered`.
- A message searched by meaning has `found`, with no text: `method` (`meaning`), `documents`, `matched`, `tokens`, `budget`, `considered`, `min_similarity` and `parts`. Each of `parts` has `id`, `title`, `page`, `rank` and `score`, its similarity.
- A reply with reasoning has `reasoning`, `reasoning_tokens` (the reasoning's own tokens, markers left out) and its call's `stop_type`.
- A prefilled reply has `prefilled`: how many characters of its `text` (`answer`) and of its `reasoning` (`reasoning`) the prefill supplied. They're the start of each.
- A reply from `/continue` has `continues`, the turn ID of the reply it edited.
- A reply whose call tracked a vector has `track`, its reading ([A reply's reading](#a-replys-reading)).

#### `compare` result

`/compare` returns these fields:

- `message`: `turn_id` and `text`
- `replies`, oldest first. Each has `k`, `call_id`, `turn_id`, `text`, `seed`, `steering_scale`, `stop_type`, `output_tokens`, `group`, `marks`, `notes`, `current` and `later_turns`. With reasoning, it also has `reasoning` and `reasoning_tokens`, and a prefilled reply has `prefilled` and a reply from `/continue` has `continues`, as in `history`.
  - `output_tokens`: how many `output_ids` the call has, as [Log records](#log-records) describes them
  - `group`: its place in `groups`
  - `current`: on the path to head
  - `later_turns`: turns after it on its branch. 0 means it wasn't continued.
- `groups`, in the order they were made. Each has `settings`, the values that differ between groups.
- `same`: the settings equal in every reply (the seed left out)
- `same_prompt`: true when every call sent the same prompt token IDs
- `pairs`: each two replies with the same `seed` in different groups (`a` the earlier, `b`). Each pair has:
  - `first_different_token` and `first_different_char` (in `b`'s text), both null if the replies are identical
  - `reasoning_differs`, on a model with a thinking format only. There, `first_different_char` is counted in `b`'s answer, and is null when the reasoning differs or the answers are equal.
  - `prefix`: true when one reply's text begins the other's (it stopped where the other went on)
  - On prefilled replies, both places count from the reply's start, the prefill included: `first_different_token` in the prefill's prompt tokens and then `output_ids`, and `first_different_char` in the turn's text. Two replies with different prefills are in different groups.
- `again`, for your last message only: the `seeds` `/regen same` would make, and `now`, the current values that differ from some reply's. Null when there's nothing to make.

#### `branches` result

Plain `/branches` returns `head` and `forks`. With `all`, it returns `head`, `ends` and `marked`:

- Each of `ends` has `turn_id` and `call_id` (its newest reply's), `text`, `turns` (on its path, priming left out), `marked` (how many of those replies are marked), `seed`, `steering_scale` and `from`. It also has `continued`, false when the end is the reply its fork made, and `current`, the end the head is on.
- `from` is the deepest fork on the path: `kind`, `k` and `n` ("2 of 4"), and the seed of the reply it made. `kind` is `reply`, a regenerated reply, or `edit`, a message beside another, edited or sent after `/undo`. `from` is null on a path with no fork.
- Each of `marked` has `turn_id`, `call_id`, `text`, `marks` (each `mark_id` and `label`), `notes` (each `note_id` and `text`, as `history` gives them), `from` and `current` (on the path to head).

#### `export` result

`/export` returns these fields:

- `path`
- `format`: `jsonl` or `inspect`
- `replaced`
- `calls`, `failed_calls_left_out` and `calls_without_a_turn_left_out`
- `steered`: each vector the calls were steered with (`file`, `sha256`) and its `call_ids`. Empty if none was.
- `steered_on_transformers`: true when a steered call ran on Transformers, so the file's note says to apply its vector before recomputing
- `attachments`: true when the file holds the text of attached documents
- `found`: true when it holds the text of parts search added
- `unavailable`: what the file lacks for a call, and why. Each has `call_id`, `field` (`message_spans`, or `template_own_text` for an inspect sample) and `reason`. The terminal and the page say each one, a line for each reason; a line names the first five calls and how many more.

#### `profiles` result

`/profiles` returns these fields:

- `profiles`: the rows, with the fields below
- `families`: the families in the rows' order. One of your own models is a family of its own, with `family` null. Each family has `family`, `name`, `why`, `shortlisted` (false for your own and the test model) and `entries`. Each entry has `model`, `checkpoint`, `line`, `thinking` and `ndif_checked`.
- `memory_bytes`: this computer's memory (null where it can't be read)
- `gpu_limit_bytes`: Metal's recommended maximum for this Mac's GPU, read with torch, the figure above which a start's memory check refuses. Null without torch or an Apple GPU.
- `torch_error`: the first line of the error where torch is installed but won't import, else null
- `not_checked`: a sentence on what isn't checked until a start

Each of `profiles` has:

- `name` and `model`
- `model_name`: the last part of the model's tokenizer repo
- `backend`
- `mode`: `chat`, `text` or `continuation`
- `description` and `steered`
- `local`: in `local/profiles/`
- `fetched`
- `quantization` and `as_released`: its model entry's keys, null and false when it has none
- `error`: null, or why it doesn't load
- `family` and `checkpoint`: from `shortlist.toml`; null for a model it doesn't name
- `weights`: `official weights` on Transformers. On llama.cpp, it's `official weights, converted to bf16`, `FORMAT, quantized`, `FORMAT, as released`, or a downloaded GGUF's file name.
- `thinking`. On a model the shortlist names, it's `key` and `value`. `key` is the template key, and `value` is the profile's value, or the template's default when the profile sets none. A model that always thinks has no `key`, and its `value` is `always`. With another repo's template (`template_repo`), it's null unless the value is `always`. On another model, it's the profile's `template_kwargs`. It's null in text mode, where no template runs, and when there's no thinking setting: none in the shortlist, or no `template_kwargs` on another model.
- `size_bytes`: the official weights' size on Transformers, the GGUF's on llama.cpp. It comes from the lock entry that matches the model's entry, else, for a shipped model, from the shipped lock. Null when it isn't known.

On a row that doesn't load, `family`, `checkpoint`, `weights`, `thinking` and `size_bytes` are null.

`/profiles check NAME` returns these fields instead:

- `profile`: the profile's row, as above
- `toml`: the profile file's text, null if it can't be read
- `problem`: null, or why the profile doesn't load. Then `chat_template` and `first_prompt` are null.
- `chat_template`: whether the template the profile would use has a chat template: true, false, or null when its tokenizer isn't on this computer. It's given in every mode.
- `first_prompt`, with the fields below

`first_prompt` has:

- `mode`: the profile's mode
- `line`: the plain line, or null when `unavailable` is set
- `pieces`: the first prompt in order, each with `text` and `kind`. `kind` is `template` (text the chat template wrote), `profile` (a transcript's names and line ends), `header`, `system`, `priming`, `prefill`, `message` or `reply`. The `message` and `reply` pieces are empty: they mark where yours and the model's go. A system message the template trimmed has `trimmed`, and its text as the template wrote it. When the template isn't here, the pieces are the profile's system message and priming only.
- `template_text`: the template's own text before the first message, such as a system message it writes itself. Empty when there's none, null in a transcript or continuation, or when Clarity can't tell.
- `bos`: whether the prompt's token IDs start with the start token (BOS), null without the tokenizer
- `flags`: the text read as a single token, each with `in` and `tokens`, as a call's `special_tokens_in_content` gives them; null without the tokenizer
- `unavailable`: null, or why the first prompt can't be shown

#### `pairs` result

Without NAME, `/pairs` returns:

- `files`: the names in `local/pairs/`, each `.toml` whose name follows the name rule, not a folder
- `profiles`: the Transformers chat profiles

With NAME, it returns:

- `name`
- `text`: the file's text; null when it isn't UTF-8 or is over 4 MB
- `sha256`: of its bytes; null over 4 MB
- `form`: `crossed` or `list`
- `counts`, `description` and `author`
- `problem`: null, or the sentence `make` would refuse it with. The fields from `form` to `author` are null when the file has one.

With PROFILE too:

- `profile`
- `prompts`: every one. Each has `pair` (its number), `side`, `text` (as the model reads it), `ids` (its token IDs) and `entries` (the names of its system, message and opening entries).
- `vector`: `file`, the vector a make would write, and `exists`
- `model` and `device`: what a make would read the prompts with

A problem the profile's check finds (a control token, a prompt longer than the context) is the `problem`, with `prompts` empty.

`/pairs save NAME`, then the text after a newline, returns `saved` (`local/pairs/NAME.toml`) and `replaced` (true when a file was there).

#### `vector` result

`/vector make` returns these fields:

- `vector` and `record`: the files written, relative to the project
- `pairs` and `readout`: as the record holds them
- `seconds`
- `first_pair`: its positive and negative prompts, as the model read them
- `snippet`: the `[steering]` lines to add to a profile
- `unsteered`: true when the profile's own `[steering]` wasn't applied
- `model`
- `transformers_only`: true for a model only Transformers runs
- `ended`: the chat the make ended, with `log_id` (what `/resume` takes), `title` and `dropped` (the attachments that were waiting, as SUMMARYs). Null with no chat open.

`notice` and `making` events come before the result.

#### `steer` result

`/steer` returns these fields:

- `name`
- `draft`: `conversation_id` and `call_id` of the reply the pairs came from, or null when they came from the file
- `pairs`: `path`, and `count`, the pairs made
- `vector` and `record`: as the [`vector` result](#vector-result) gives them
- `profile`: the steered profile's name
- `conversation_id`: the steered chat's
- `ended`: the chat the make ended, as the `vector` result gives it
- `readout`
- `warnings`: the steered chat's
- `weights_note`: a sentence when the vector was made on other weights than the target runs, saying what is known of how alike they respond. Null when they're the same.

`steer`, `notice` and `making` events come before the result.

#### `track` result

`/track` returns these fields:

- `name`
- `vector`: the vector's path
- `record`: the try's record's path
- `passed` and `block`: the try's verdict, and the block the profile tracks
- `profile`: the tracked profile's name
- `conversation_id`: the tracked chat's
- `ended`: the chat the try ended, as the `vector` result gives it
- `warnings`: the tracked chat's

`track`, `notice` and `making` events come before the result. The terminal ends with "Tracked chat open on PROFILE."

#### `attach` result

`/attach PATH` returns these fields:

- `attached`: a SUMMARY
- `pending`: every waiting one, as SUMMARYs
- `free`: the free context before it
- `left`: what's left after it
- `already_in_chat`: a file with the same bytes was already waiting or sent on this branch. It's a note, as the sheet says it, not a refusal.

`/attach` alone returns `pending`. With `check`, it returns `check`, which holds:

- `name`, `kind`, `bytes`, `unit`, `total`, `empty_units` and `encrypted`
- `tokens_whole`, `tokens_whole_at_least`, `free`, `fits` and `left_whole`
- `start_that_fits` and `preselected`: each a RANGE or null
- `chosen`: the range given, as a RANGE with its `text` as well, or null
- `max_tokens`: the value its numbers were counted with
- `aside`: a searching chat's budget, which the preselected start leaves free as well; 0 otherwise
- `aside_origin`: `profile` or `default`, where that budget comes from; null when `aside` is 0
- `free_new_chat`, `fits_new_chat`, `tokens_new_chat` and `left_new_chat`: the whole in the chat `/new` would start, from today's profile file. They're null, and `fits_new_chat` false, when that file can't start one.
- `already_in_chat`, `control_tokens`, `has_closing_tag`, `framing` and `framing_origin`
- `excerpt_marker_origin`: `default`, `profile`, or `none` when the profile sets an empty marker
- `text`: the whole extracted text

A document that surely doesn't fit isn't counted whole. Then `tokens_whole` and `left_whole` (a RANGE's `tokens` and `left`) are null, and `tokens_whole_at_least` (`tokens_at_least`) is the least it can cost, which is more than is free; otherwise those are null. [Design](design.md#attached-documents) says why.

#### `search` result

`/search` returns these fields:

- `searching`: each document this chat searches, with `name` and `state` (`ready`, `missing` or `unreadable`). When unreadable, it also has `why`, the reason, and `add_again`, whether adding the file again is the way out, as for a `parts.jsonl` that isn't the one Clarity built.
- `origin`: `profile`, or `chat` once `/search` has changed it
- `method`: `words` or `meaning`, the chat's
- `warnings`: `[{"state": "no_embedder"}]` when the chat searches by meaning and bge-m3 isn't fetched, a file check; else empty

#### `resume` result

`/resume` returns the fields of `profile` and `new`, plus these fields:

- `resume`: the record
- `head_text`
- `differ`: `count`, how many things differ today, and `items`. Each item is a sentence the terminal also prints, with the `count` of things it covers. The item for facts changed since the last call also has `call` and `changes` (the resume record's `differences`). The web interface lists those changes one a line, old → new, as Details does.

`count` counts a changed profile file, each changed `models.toml` key, each setting today's files would set differently, each fact changed since the last call, a prompt that renders differently, and a context size the log doesn't give. It doesn't count an unanswered message, a guessed head, restored `/set` values or facts the log doesn't record.

#### `state` result

`/state` returns these fields about what's running, the model and Clarity:

- `running`: null, or the command running, with `command` and `args`
  - For `/regen N`, it also has `k` and `n`: which reply of how many is being written.
  - For `/steer` and `/track`, it has `step`, as its last `steer` or `track` event gave it.
  - For `/sweep`, it has `sweep`, with `name`, `value`, `k`, `n` and `from_reply` as its last `sweep_value` event gave them, and `back`, true once the sweep is going back to the chat's setting.
- `reply_so_far`, and `reply_end`, its length in code points. They're empty and 0 when nothing runs.
- `reply_parts`: on a model with a thinking format, the same text by part, as `reasoning` and `answer`. Null until the reply's first piece, and when nothing runs.
- `model`: `none`, `starting`, `ready` or `stopped`, read from the backend when `state` runs
- `model_name`
- `start`: a random value made when Clarity starts, the same in every `state` until it stops. The web page stops when it reads another, which means another program answers on its port.
- `clarity` (`version`, `commit`, `dirty`) and `llama_cpp_commit`

The rest are the conversation's. Before any conversation, they're null or empty:

- `conversation_id`
- `log_id`: its log file's name without `.jsonl`, which `/resume` takes. A copied or renamed log's differs from its conversation ID ([Conversation IDs](#conversation-ids)).
- `title` and `profile`
- `head`. During a `/sweep`, it's the reply being made, which isn't in `turns`.
- `turns`: as `history` gives them. During a `/sweep`, it's the path to `from_reply`, so the sweep's replies aren't in it.
- `unanswered`: `turn_id` and `text` of your last message if its call failed, else null
- `warnings`
- `resume_differ`: after a resume, what differs today, as `/resume`'s `differ`; else null. It lasts until your next message, answered or not. A **Regenerate** or **Edit** that fails keeps it.
- `mode`: the chat's profile mode, `chat`, `text` or `continuation`
- `priming`: in continuation mode, the profile's `priming`, the document's start; else ""
- `pending`: the attachments waiting for your next message, as SUMMARYs
- `reading`: `name`, while `/attach` reads a file; else null
- `searching`: as the [`search` result](#search-result) gives it
- `searching_origin`: `profile` or `chat`
- `search_method`: `words` or `meaning`
- `budget`: `tokens` and `origin` (`default` or `profile`): what search may add to a message
- `min_similarity`: `value` and `origin` (`default` or `profile`): the lowest similarity meaning search adds
- `keep`: the file `/keep steering_scale` would write, as `path`, and `value`, the strength it says now, null when `/keep` would refuse the file. `keep` is null when the chat isn't steered or its profile isn't in `local/profiles/`.
- `prefill`: the chat's `prefill` setting, as `/settings` gives a setting: `value`, `origin`, and for one `/set` changed, `profile`, the profile's own. It's null before a chat.

## The web interface

The web interface (from v0.3.0) is a local page over the same command table as `--json`. Its server listens on `127.0.0.1:8765` only.

The views read only through the command table, the way a script would. While a model starts or a reply is written, they ask only the commands that answer at once, which [How commands run](#how-commands-run) lists. A read that waits its turn (another view's `/branches`, say) doesn't count as a command running. [The web layer](design.md#the-web-layer) says why the page is built this way.

### The page's routes

| Method | Path | Needs the secret | Returns |
|---|---|---|---|
| GET | `/` | no | the page's shell, which holds no data |
| GET | `/static/FILE` | no | the page's script and styles, from a fixed list |
| POST | `/command` | yes | `{"command", "args", "id", "tab"}` in, and `--json`'s result for that command out, as `{"id", "result"}` or `{"id", "error", "type"}`. After an unexpected error has stopped Clarity, every command answers `{"id", "error", "type": "Stopped", "stopped": true}`, with that error's sentence |
| GET | `/events?tab=TAB` | yes | a stream of JSON lines, listed in [The event stream](#the-event-stream) |
| GET | `/view/NAME` | yes | an HTML fragment of one part of the page, such as `thread`. [View parameters](#view-parameters) gives each view's parameters |
| POST | `/tab` | yes | `{"tab"}`: makes that tab the live one |
| GET | `/export` | yes | the newest export this start made of the log that's open, if any, under its own file name. The page exports for a notebook only: `/export` with `inspect` from the page is refused |
| POST | `/upload?tab=TAB&name=NAME` | yes | a file's bytes in, and `{"upload", "name", "bytes"}` out, as [Uploads](#uploads) says |

#### The event stream

`/events` sends these JSON lines:
- `{"event": "hello"}`, first
- `--json`'s events
- `{"event": "heartbeat"}`, when nothing has happened for 15 seconds
- `{"event": "stopped"}`, when Clarity stops for Ctrl-C in its terminal, or SIGTERM
- `{"event": "stopped", "reason"}`, when Clarity stops after an unexpected error. The reason is a sentence.
- `{"event": "error", "type": "NotJSON", "message"}`, in place of an event holding a number JSON can't carry (NaN or infinity, from a log another program wrote)
- `{"event": "not_live", "live"}`, to a tab that isn't the live one. `live` names the live tab, and the stream ends.

#### View parameters

A view answers 400 when one of its parameters breaks its rule:
- `call`, on any view: a call ID. `details`, `compare` and `replies` take one.
- `upload`, on `attach`: an upload ID
- `unit`, `first` and `last`, on `attach`: `pages` or `lines`, then two whole numbers of at most 9 digits
- `name`, on `pairs`: a pairs file's name, which must follow the name rule. The 400 gives the rule.
- `profile`, `drafter` and `target`, on `pairs`: a profile's name, not a path

Two parameters change how a view reads:
- `library=1`, on `picker`: the view reads the rest of the library for the **Searching** chooser. The page asks for it when the chooser opens.
- `redraw=1`, on `settings` and `details`: a redraw while a command runs. It answers 204 when `/settings` would wait until the command ends, and the page keeps the panel as drawn. Details does the same for `/prompt` and `/settings`.

#### Uploads

`POST /upload?tab=TAB&name=NAME` holds a file for the page's `/attach`:
- The body is the file's bytes, with `Content-Type: application/octet-stream` and `Content-Length`, at most 64 MB (67,108,864 bytes).
- Only the live tab can upload.
- The answer is `{"upload", "name", "bytes"}`. The upload ID is `upload-` and 12 hex digits, which the page's `/attach` takes in place of a path.
- The file stays in memory, never on disk. The app holds one, replaced by the next upload and dropped once attached.
- NAME keeps only what follows its last `/` or `\`. The file-name rule in [What Clarity reads from a file](#what-clarity-reads-from-a-file) applies to it.
- Every check runs before any of the body is read.
- While one upload's body is being read, another is refused with 409.

### Security and status codes

Every data route needs `Authorization: Bearer SECRET`. The secret is made for each start. It reaches the page in the link's fragment (`#key=…`), which browsers never send to a server. A POST also needs the exact `Origin`, and `Content-Type: application/json` (`application/octet-stream` for `/upload`). [The web layer](design.md#the-web-layer) names the threats these checks are built against.

Refusals use these status codes:

| Code | When |
|---|---|
| 400 | a request that isn't valid |
| 401 | no secret, or a wrong one |
| 403 | a wrong Host, Origin or fetch site |
| 404 | an unknown route or view |
| 405 | a method a route doesn't take, OPTIONS included |
| 409 | a tab that isn't the live one, an export not made yet, or a second upload while one is read |
| 411 | an upload without `Content-Length` |
| 413 | a body over the limit: 8 MB for `/command`, 64 MB for `/upload`, 64 KB for any other route. The sentence names the limit. |
| 415 | the wrong content type |
| 500 | a result holding a number JSON can't carry (NaN or infinity, from a log another program wrote) |
| 503 | a view whose read the command table refused (after the session stopped, for one), with the sentence |

A refused request never ends the session.

One tab at a time is live. A tab is live when it opens if no live tab is listening. Another tab takes over with `POST /tab`.

### The thread

The `thread` view is the conversation, from `/state`'s `turns`, `/branches` and `/prompt`.

#### The first screen and messages

With no messages yet, the view is the first screen instead:
- With no chat, a pointer to earlier chats
- While a profile starts, the profile being started
- In a new chat, the chat's profile, model and backend, its steering and what it tracks ("steered ×4.0 · tracking calm"), with its start warnings

Messages are plain text. Each reply shows its marks and note. Each message shows its attachments, with what each cost when attached. **Edit** shows the attachments it keeps as chips, and each chip's **×** leaves its attachment out (`/edit --drop N`, N its place in the message).

While a command runs, messages come without their controls. A reply, or a failed message's line, also comes without its controls when its call ID isn't one Clarity writes, as in a log another program wrote. Otherwise, `/branches` gives your message's version ("2 / 3") and a reply's count of replies. `/prompt` gives the last reply's [facts line](#the-facts-line), and a failed message's line: the last call, when its message is back in the box (`unanswered`).

#### From documents and search refusals

A reply to a searched message opens with "From documents", from the message's `found` in `/state`'s turns. It shows above a reply being written too. It lists these parts:
- What was added
- A list, closed at first, of each part with its rank and why. Each part's tokens are in Details.
- How many were left out, and why
- The words searched

A **Send** that search refused says "Nothing was sent." It has a line for each problem from the command's answer, with its button. **Stop searching it** sends `/search` without that document. A line goes once its document is ready or no longer searched, and the box goes with the last.

A full context in a chat that searches offers **New chat with these documents**. It sends `/new`, then `/search` with the same names.

#### Reasoning, control characters and Copy

A reply with reasoning has it above the answer, in a disclosure labelled "Reasoning · N tokens", closed at first. Control characters in it show as ⟨U+0007⟩. While the reply is written, the disclosure is open and labelled "Reasoning…". It closes once, when the answer starts, and after that stays as you leave it. A reload draws it open while the reply reasons and closed after.

A reply's answer shows control characters the same way, here, in Compare and while it streams, and so does your message. **Copy** gives the answer as the model wrote it, and **Edit** your message as it was sent.

A reply with reasoning and no answer has no **Copy**. A box under it says why: "The reply stopped at the token limit before its answer began." or "The reply ended without an answer."

#### Edit on the reply, and the prefill

The last reply's toolbar has **Edit** when the reply has an answer and nothing is running. It opens a box headed "Editing the reply" in place of the answer, with the answer in it. **Continue** sends what `/continue` sends: the model goes on from the end of your text, as a new reply. **Cancel** closes the box and sends nothing. A refused Continue opens the box again with your text.

The part of a reply you wrote is shaded, with the tooltip "You wrote this part": a prefill, or Continue's text. Reasoning that Continue kept is shaded in the Reasoning block, with the tooltip "Kept from the reply you edited". Compare's cards shade them the same way, from `prefilled` and `continues`.

While the chat has a prefill, a line above the message box says "Replies start with:" and the text, on one line, with line breaks as ↵ and a long one cut. **Clear** removes it: a prefill `/set` changed goes back to the profile's, or to none (`/set prefill ""`) when the profile has one. It waits while a command changes the chat. The notices `/set prefill` gives show on the page too.

#### Continuation mode: one document

In continuation mode the thread is one document, as the model got it and wrote it: the profile's `priming`, then every part in order, with nothing between them. Spaces and line breaks show as they are. The `priming` is muted, with the tooltip "From the profile". Your parts are shaded, with the tooltip "You wrote this part"; a part with no text is in the document as nothing. A reply being written shows at the end of the document, and a **Regenerate** writes in place of the model's last part.

Each of the model's parts keeps a reply's mark and note in the margin, at the line where it starts. Its actions show under its last line on hover, or when it or one of its controls has the focus: **Copy**, **Replies** and **Details**. The last part's actions stay under the document, with **Edit** and **Regenerate**. Your last part has **Edit** the same way.

**Edit** on your last part opens a box headed "Editing your part". Sent empty, it leaves your part out, and the model goes on from the part before it. **Edit** on the model's last part opens a box headed "Editing the model’s last part". **Continue** sends what `/continue` sends: your text takes its place as part of yours, and the model goes on from its end.

#### The bookmark

Each reply's bookmark opens its marks and note. With a label set in force (`/settings`' `label_set`), it lists these parts, in order:
- "Labels from NAME": a button per label, in the set's order, pressed when the reply has that mark. Each label's definition is beside its button as text, never on hover. A control character in a definition shows as its code point, such as ⟨U+001B⟩.
- **Another label…**, a box for a label outside the set
- The note

Without a set, it has **Add note**, **Another label…** and, on an unmarked reply, **Mark as interesting**.

A label button marks the reply (`/mark CALL_ID LABEL`). Pressed, it removes every mark with its label (`/unmark CALL_ID LABEL`), and the focus stays on it. A mark outside the set shows only in the top line, with its ×. Tab past the popover closes it.

### The facts line

The facts line sits under the last reply and comes from its call record. Its plain facts share one line, joined by " · ":
- "steered ×S", or "not steered" on a profile with a vector
- "the chat template removed spaces and line breaks from the ends of N messages", when the call's [message spans](#a-calls-message-spans) mark them `trimmed`. The model read those messages without that whitespace.
- `cut at "\nUser:"`, when a stop string ended the reply (`stop_type` `word`), with the string as a profile writes it. The rest was never generated.
- "stopped at the token limit (max_tokens N)", with **raise max_tokens in Settings**, which opens Settings
- "stopped: the context is full"
- "stopped by you during the reply", or "before the reply started" (a log from before v0.2.0 doesn't say which, so the line says "stopped by you")
- "empty reply (nothing, or only blank space)". A reply with reasoning never says it.

Each `!` item gets a line of its own:
- Settings not applied, counting those that could change the reply
- "text read as a single token", unless the call's warning about your message or an attachment says it, naming the tokens
- "some output token IDs are missing, so replay compares text"
- "the text differs from its token IDs"
- "Clarity couldn't tell where this prompt's messages end, so this reply isn't split into reasoning and answer."
- "part of this reply is neither reasoning nor answer"
- "this reply holds a control token before its end, which its text doesn't show"
- The failed checks, by name
- The call's warnings, but not the no-answer sentences, which the box under the reply says
- "steered with a vector made on NAME, not on this model's weights", when the call's `vector_made_on` names another model entry than the one that answered

Settings not applied, the failed checks, and the "part of this reply…" and "control token" lines link to Details. [Call flags](#call-flags) says what each flag means. A failed `server_running` check offers [**Start the model again**](#start-the-model-again).

### After a resume

After a resume, the thread says how many things differ today, from `/state`'s `resume_differ`:
- It shows until your next message, answered or not. A **Regenerate** or **Edit** that fails keeps it.
- It says "2 things differ from when this chat was written", with **Show what changed** to list its sentences.
- When nothing differs, it says "Nothing Clarity checks differs from when this chat was written."

A resumed chat whose last message got no reply says so once, in place of the failed line. The message is back in the box.

### Start the model again

**Start the model again** sends `/resume` with the open chat's `log_id`:
- A refusal shows "! The model didn’t start again." with the sentence's first line. The rest (llama-server's output) is in a box that scrolls.
- A model that isn't on this computer any more is a notice with the line that fetches it, as at a start.

### The replies pop-out

`replies?call=CALL_ID` is the replies pop-out for the message that call answers, from `/compare CALL_ID`. It opens under the reply and its toolbar.
- Each row is "reply k of n", its first words, and only what differs: the seed, the settings when the replies fall in groups, how it stopped, and "continued, N more turns" for a reply that went on.
- A divider names each group's settings where it starts ("At strength 0.0").
- For your last message, where `/regen` acts, it adds **More replies** (`/regen N`). Its button is **Make N**, with the box's number.
- There too, when `again` isn't null, it adds **Again with the same N seeds, now at …** ("the same seed" for one; `/regen same`).

### The Compare view

`compare?call=CALL_ID` is the Compare view, from `/compare`. It shows the replies side by side.

#### The grid and the cards

Replies with matched seeds line up in rows, one column per group of settings. A marker shows where each reply first differs from the first column's reply (`first_different_char`, which holds for either reply of a pair). A line under the lead sentence says what the marker means. When `/compare` finds no pairs with matched seeds, the replies are cards instead, with a sentence when both the seed and a setting differ.

These pairs have no marker. The cell's foot says why instead:
- A `prefix` pair: "the same until the shorter one ends"
- Identical replies: "the same text"
- A pair whose reasoning differs and whose answers match: "the same answer; the reasoning differs"
- A pair whose reasoning differs and whose answers don't: "the reasoning differs, so the answers aren’t marked"
- A pair whose reasoning and answers are equal but whose IDs differ (in a tool call, say): "parts outside the reasoning and the answer"

The columns go by value, lowest first, when the groups differ in one setting and every value is a number. A strength column is headed "Strength 0.0", so strength 0 comes first. Otherwise the columns go in the order they were made.

When every cell is filled and every reply had the same prompt, the lead sentence names the replies that reused the first replies' seeds. An example is "Replies 2–4 reused the seed of reply 1, so each row differs only in strength." When only strength differs and there's more than one row, it's "Each row reuses one seed, so its replies differ only in strength."

Each foot gives the reply's output token count. Columns keep a width of at least 180 px. More columns than fit scroll sideways, the seed labels with them, so each cell's foot names its seed too ("reply 2 of 8 · seed 43 · 12 tokens"). A control that gets the focus comes into view whole.

A card shows its reply's reasoning as the thread does, in a disclosure above the answer, closed at first. It stays open when you mark or note that reply. A card with reasoning and no answer has the thread's box saying why.

Each card or cell has the thread's bookmark, with its popover and the label set in force. It marks or notes that reply (`/mark`, `/unmark`, `/note` with its call ID) without leaving Compare. There's none while a command changes the chat.

#### Use V in this chat

When the columns differ only in strength, each head says which is this chat's: "In this chat", or "In this chat, from the next reply" when the current reply was made at another. The others have **Use V in this chat**. It sends `/set steering_scale V`, or `/set steering_scale` when V is the profile's strength, and draws Compare again. A change from Settings, or its **Reset all**, while Compare is open draws it again too.

On llama.cpp the seed line says "Starting the model at strength V…" until the model has started. Meanwhile **Use**, **Add a seed** and **Save** wait.

A **Use**, **Try strengths** or **Add a seed** can fail to start the model, and then fail to start it back. That ends the chat, as Settings' rows do: the profiles open, with the failure above them.

#### Save V to the profile…

When the chat's profile is in `local/profiles/` and its file says another strength (or one `/keep` can't read), the chat's own column also has **Save V to the profile…**. It sends `/keep steering_scale check` and asks first, at Compare's top. The question shows these lines, in order:
- "Save strength V to the profile?"
- "PATH, line N changes from", then the line as it is
- "to", then the line after
- What the save changes

Its **Save** sends `/keep steering_scale`. **Cancel** or Escape writes nothing. A **Use**, an **Add a seed**, a strength set in Settings or Settings' **Reset all** closes the question.

After **Save**, Compare's top shows one of these messages:
- "Saved to PATH: steering_scale = V."
- "PATH already says steering_scale = V.", when nothing needed writing
- The refusal

Under 700 px, where the heads are hidden, the heads' "In this chat", **Use** and **Save** go in the first row's cards.

#### The seed line and Add a seed

A line above the grid gives the seeds. It reads like one of these examples:
- "1 seed: one sample at each strength."
- "3 seeds at each strength."
- By strength, when they differ: "2 seeds at strength 0.0 and 4.0, 1 at 2.0 and 6.0."
- When the rows don't line up, as after **Use 3.0** and **Regenerate**: "1 seed at each strength, 2 in all."

For your last message, where `/regen` acts, the line has **Add a seed**. It sends `/regen` and then `/sweep steering_scale` with the columns' own strengths, so each strength gets the new seed. The line says what that makes: "Add a seed makes 4 more replies, one at each strength; on llama.cpp, 4 model starts." That's one start for each other strength and one to come back. On Transformers the starts are left out.

The sweep also makes each seed's reply at a strength where that seed has none. After **Use 3.0** and **Regenerate**, for example, the line says "Add a seed makes 10 more replies: one at each strength, and 5 where a seed has none yet; on llama.cpp, 6 model starts."

**Add a seed** waits in these cases:
- While a command runs. It says why when pressed.
- While the chat's strength isn't one of the columns'. The reason shows under it: "This chat is at strength 5.0, which has no reply here. Add a seed waits until the chat is at one of these strengths."
- While another setting differs from Compare's. The reason shows under it: "Waits until this chat is back at temperature 0.6."

In the last two cases, the line leaves out what it would make.

While **Add a seed** runs, the line gives its place, counting the first reply as 1 ("Adding a seed: strength 2.0 (3 of 4)…"), and a **Stop**. **Use**, **Add a seed** and **Save** wait. A **Stop** during the first reply ends it there, with no other strength tried. A reply it cut short stays in its row. The seed line's **Stop** hides while the model starts again at the chat's strength.

However **Add a seed** ends, the tab that pressed it puts the thread back on the reply it showed before. A reload mid-way, or a chat that ends, leaves the thread on the new reply.

#### Same in all

"Same in all" lists the profile, model and backend, then the settings in `same`, then "the prompt" when `same_prompt` is true. It leaves out these settings:
- The sampler list
- Settings at their neutral or off values. "not steered" stays on a profile with a vector.
- `repeat_last_n`, when every penalty is neutral

### The Details panel

`details?call=CALL_ID` is the Details panel for one call, from `/prompt CALL_ID`. Its last section is the whole record. A failed call shows its error and no Replay or Probabilities.

The heading names the reply "reply k of n" among the replies to its message, or "this reply" when it's the only one.

#### What the model got

This section comes first. It shows the prompt three ways:
- As **Text**, with what the template or the profile wrote highlighted. The framing line and documents Clarity put in your message are highlighted apart (`message_spans` and their `added`), and so is a prefill (its `prefill` span), with a key line: "The prefill: the start of the reply." In continuation mode, a part of the model's that came back as other tokens than it wrote (a span's `as_written` is `retokenized`) is underlined, with a key line: "Tokenized differently from the tokens the model wrote." Without them, the prompt is unhighlighted and the panel says why.
- As **Whitespace**, with each line end shown
- As **Token IDs**, with the count and whether the prompt starts with the start token. That's its first ID against `bos.bos_token_id`. It isn't said for a call with no `bos` record or prompt IDs.

In Text and Whitespace, control characters show as the thread shows them, ⟨U+001B⟩ or ⟨U+202E⟩, so none can rewrite or reorder the text on screen. The sheet's extracted text shows a text-direction control the same way.

Under the prompt, a line gives the date the chat template wrote into this call's prompt (its `template.date`). It reads "The template’s date: {date} (from the profile)" or "(today, when this chat started)". There's no line when the template didn't ask.

Next is a line on what the template does with earlier reasoning. It's the line `/settings` prints, with the page's apostrophes. A reason the template gave shows its control characters as ⟨U+001B⟩.

#### What the model wrote

This section follows, for a reply with a thinking format (its `output_spans`). It shows too for a reply with no format that wrote control tokens (`/prompt`'s `control_runs`).

It's the reply decoded with its markers, the end token included. The markers or control tokens are highlighted. On a format, each part is labelled reasoning, answer or other. The page draws the labels, and they aren't in the text.

Two switches change only the view:
- **Text**, **Whitespace** or **Token IDs**, as the prompt's switch does, with control characters shown the same way. Token IDs are the call's `output_ids`, drawn as the text is: a marker's or control token's IDs highlighted, and each part's labelled.
- **Labelled** or **One plain block**: the same characters, with no highlight or label

Each switch stays as you left it when the panel redraws, as each section's open state does. Details closes when another chat takes the screen, such as a new chat.

#### The Track section

A reply on a profile with [`[[track]]` tables](#the-track-tables) has a Track section next. Its heading repeats the reply's main reading, the line `/history` gives it ([A reply's reading](#a-replys-reading)). The main reading is the first table and block whose vector passed on new messages, or the first.

When the call's `track` check failed, the section's first line says so: a reading may sit beside the wrong token.

For the main reading, the section shows these, in the sentences under [A reply's reading](#a-replys-reading):
- When the vector passed, a bar. Its axis is the reading itself. Each side is a band from the lowest to the highest reading of that side's prompts in the pairs, with a line at its mean. The reading before the reply is a solid dot, and the reply's mean, when the reply has one and it's finite, a hollow one; the key under the bar names only the dots drawn. Each earlier reply on this branch, read on the same table and block, is a faint mark at its reading before the reply, and a line under the bar lists their fractions, oldest first: "Faint: the replies before this one, oldest first: 0.91 · 0.85 of the way." The marks are drawn from the log when Details opens; they don't move.
- The reading before the reply. When the vector passed, it's placed between the sides, with the arithmetic. On a prefilled call, a line says it was read at the prefill's last token.
- Each side's mean and range, when the vector was tried
- The reply's mean. When the vector passed, a line says why its dot has no fraction.
- The try's line: what the new messages read at the block under the first system pair whose sides differ, and the rule it passed or failed: more than the pairs' own spread and more than every random direction. A vector that wasn't tried gives the reason.
- The steering's line, when the call is steered at the block or below it

Every other table and block is one line, as `/history` gives it. A stopped reply's section says so in its heading, as does a failed call's, and an untracked reply has none.

#### The Attachments and Documents sections

- Attachments lists each document in the prompt, with the message it was sent with and its block's first and last token positions (from 0). Without spans, it says why it can't give the positions.
- Documents, for a searched message, is `/prompt`'s `found`. It gives the words searched and ignored, where the found parts sit and the framing line search brought, and the engine's versions. It gives how many matched, what was left out and why, each part with its rank, why and token positions, and each document's build ID.

#### The summary

The summary gives these facts:
- How the reply stopped, with the end token's text from `/settings`' `eog_tokens`, or its ID
- Its length and time ("time unknown" when the record has no timings)
- The model, profile and call
- A failed check, shown first, with what failing means
- Settings not applied

#### The Replay section

**Replay** sends `/replay CALL_ID`. A line under it says what that does. It waits while another command changes the chat, and says why, as the settings rows do. **Stop** sends `/cancel`.

The result shows these parts:
- A short label from the replay record
- The replay's own flags, in the words of the reply's facts line ("stopped at the token limit (max_tokens 16)", "! 1 check failed: settings_echo")
- Each fact that changed since the call (logged value → now, up to five per fact)
- What the log didn't record, in the terminal's sentences
- When the reply differs, **Show both** gives the logged and the new `output_text`. On a thinking model, `output_text` holds the reasoning too, and on llama.cpp it also holds the format's markers.

The section's heading counts the call's replays.

A reply you stopped can't be replayed. Its section says so ("can’t be replayed") with `/replay`'s own refusal, and has no **Replay**.

#### Settings as logged

This section comes next. It's closed at first, and gives each setting with its origin. A sampler at its neutral value is marked "(neutral)". `logprobs` or `steering_scale` at 0 is marked "(off)". A long prefill shows its end, where your text is; What the model got shows it whole. A prefill from `/continue` has origin `continue`.

#### The Probabilities section

Probabilities comes from `/probs CALL_ID`. While the section is open, the reply is shaded token by token: under 10%, 10–30% and 30–60%, with over 60% unshaded. The two lowest steps are also underlined, solid and dotted, so they differ by more than colour. When the tokens can't be placed in the reply's text, they're listed in the panel, unshaded.

The probabilities cover the model's part of a prefilled reply. The prefill leads the shaded reply, shaded as the part you wrote, and a line says "The prefill has no probabilities: its tokens were part of the prompt, so the model didn’t choose them."

Picking a token, or moving with the arrow keys, shows its chance, its log-probability and the likeliest tokens the record holds.

Without probabilities, the section says why, by `reason`. When they were off, it offers to record them from the next reply (`/set logprobs 5`). `/probs` runs once per call while the server runs, since the record doesn't change.

A record another program wrote can be refused:
- If `/probs` refuses it, the section says "can’t be read" with the sentence.
- If `/compare` does, the heading leaves out "reply k of n".

The rest of Details draws as usual.

### The Settings panel

`settings` is the Settings panel, from `/settings`. Each row's line on what the setting does is its "What it does" in [Settings](#settings).

#### Rows and their way back

Each row shows the setting's value, its origin and its line. Temperature, top_p and min_p have sliders, with the neutral value and the model's recommended one marked. A row changed in this chat has one way back:

| Way back | When |
|---|---|
| **Neutral (X)** | the profile's value is a sampler's neutral one |
| **Off (0)** | the profile's `logprobs` is 0 |
| **Back to X (origin)** | any other row |

A row sends [`/set NAME VALUE`](#set-command) when a slider is released, or on Enter in a box or leaving it. **Back to** and **Off** send `/set NAME` (or `/set steering_scale 0`). A refused value keeps the backend's sentence under its row until you type in its box again. The page refuses an empty box ("Type a value; an empty box changes nothing.") and sends nothing, since `/set NAME` would put the setting back.

Amounts of 1,000 or more that the page writes itself have separators ("Back to 1,500 (default)"). A box keeps the plain number, and so does an ID, such as a seed or a token ID, so it can be copied.

The seed box takes `random` as well as a number. A continuation-mode chat has no prefill row, since it has no prefill. Without `penalties` in the samplers, the four penalty rows are one line. On Transformers, the logprobs row adds its memory sentence, and every entry in `not_applied` is listed with its reason, the sampler order included.

#### Steering and Try strengths

Steering shows the vector's file, 12 characters of its sha256 and its blocks. It has **Off (0)** whenever the strength isn't 0.

The Strength row has **Try strengths**, which sends `/sweep steering_scale` with no values. The line under it comes from `sweep`: the strengths with seeds to make, the replies that makes ("with the same seed (3 replies)"), and the model starts on llama.cpp. When every strength already has its replies, the line says so and the button opens Compare.

With no `sweep`, the button waits and the line says why. That's one of two cases:
- The strength is 0 in the chat and the profile.
- Your last message has no reply yet.

While a sweep runs, the line gives its place from `/state` ("Trying strength 0.5 (2 of 3)… The strength goes back when it's done."). While another command runs, or while a strength typed in the row starts the model, there's no line, and **Try strengths** waits with the rest of the panel.

Settings closes when a sweep starts. The thread stays as it was, with the place under the last reply ("Trying strength 0.5 (2 of 3)…", then "Going back to this chat's strength…") and **Stop**. **Stop** is labelled **Stop the rest** before the last strength. The start back can't be stopped, so **Stop** hides while it runs.

At the end, Compare opens in the tab that started the sweep, on your last message's replies. A notice at its top says when there was a stop, a failure or a strength the model didn't start again at.

A stop during a reply keeps that reply, cut short, in its row, and the notice says so ("The reply at strength 0.0 is cut short and stays in its row."). When nothing was made, the notice shows in the thread, whole, and Compare doesn't open. When the model didn't start again at the profile's strength, the way back is the Strength row's **Back to V (profile)**.

#### The Track group

In a tracked chat, a Track group after Steering names each tracked vector, its blocks and its label, then 12 characters of its sha256: "block 21, passed on new messages · sha256 1a2b3c4d5e6f…". It's the line `/settings` gives (`track`), so a vector that didn't pass shows before any reply. A profile needn't be steered to be tracked. The group has no controls: a profile's `[[track]]` tables change only in its file, and [`/track`](#track-command) writes a new profile.

#### The Documents group

In a chat-mode chat, a Documents group after Common has the search keys. Its line says "A change applies from your next message. Regenerate keeps the parts a message already has."
- `search_method` is two buttons, `meaning` and `words`.
- `min_similarity` and `budget` are boxes. The minimum's row shows only for meaning.
- A changed row's way back is **Back to X (origin)**, its base. The base is the profile's value, Clarity's default, or, in a resumed chat whose profile sets no method, the last searched message's method (`log`).
- Choosing meaning when bge-m3 isn't fetched shows `/set`'s warning under the row.

#### The Context group

A Context group before More settings has `ctx_size`. Its buttons are 4,096, 8,192, 16,384 and 32,768, up to the size the running model was trained on, since a larger size is refused. When the size in use isn't one of them, it joins them, in size order.

On llama.cpp, choosing one starts the model again. The chat stays, and **Send** and the panel wait ("Waits until the model has started."). Then, on a Mac's GPU, the row says the memory the model measured at its start, as `/set ctx_size` does.

A refused size shows its sentence under the row, and the old size keeps running, unless the model's file was written in place: then the model stops. If the old size can't start again either, the chat ends:
- Settings closes.
- The sentence shows above the message box.
- The profiles open.

#### The Stop group

In text and continuation mode, a Stop group after Context has `stop`: "Stop strings:" and each string as a profile writes it, or "none". Its tag says `profile` when the profile's `stop` key sets them, or `default`. Chat mode sends no stop strings, so the group isn't there.

#### The Labels group

A Labels group, last before More settings, shows when `local/labels.toml` has a set or the chat has one. Its line says "A chat keeps a label set as it was when you chose it, and logs it. Choose the set again to take an edit to local/labels.toml."

`label_set` has a button per set in the file, with the one in force pressed, and the set's labels with their definitions. Pressing a set sends `/set label_set NAME`, so pressing the one in force takes an edit to the file. When the chat changed the set, its way back is **Back to NAME (origin)**, or **Back to no set**. When the file can't be read, `problem` shows under the row.

#### Reset all and waiting

**Reset all** sends `/set NAME` for each changed row, the Documents rows and `label_set` included and `ctx_size` not. Its refusals show together in one notice. If a model restart for `steering_scale` fails and so does the start back, the chat is gone: the rest aren't sent, and the profiles open with the failure above them, as Settings' rows do.

While a reply is written, the controls wait: "Changes wait until this reply is done."

### The Branches panel

`branches` is the Branches panel, from `/branches all`.
- It lists every branch end, newest first. Each is headed by where its branch left the rest: "From reply 2 of 4 · seed 43", "From your message 1 of 2 · seed 42", or "Reply 4 of 4 · seed 45, not continued".
- Each end gives its last reply's text, its length in turns and how many replies on it are marked.
- With **Marked only** on (a filter in the page), it lists the marked replies, with their labels, note and branch.
- **Show this reply** sends `/switch`. For a marked reply, the page then scrolls to it and outlines it.
- The top bar's **Branches N** counts the branch ends, from the second one.
- While another command changes the chat, the panel waits and gives the Chats drawer's reason: one of the sentences in [The Chats drawer](#the-chats-drawer).

### The message box

The message box sends messages. It has one rule `--json` doesn't have, since its commands are named. [The web layer](design.md#the-web-layer) says why.
- A message whose first word is `/` and a command's name (`/mark sunny`, say) isn't sent. The text stays in the box. The line above it says where that control is on the page: the bookmark beside each reply for `mark`, `unmark` and `note`, the **Settings** button for `set` and `settings`. For `track`, which has no control on the page, it says the command runs in a terminal chat.
- Two slashes send the message with one removed, as in the terminal: `//mark sunny` sends "/mark sunny".
- Any other text goes as typed, `/usr/bin` and the terminal's `/exit` and `/q` included.
- The rule is `POST /command`'s, for `say`: a script that posts a `say` there gets it too.
- A message given back to the box after a resume, one that wasn't answered, comes back with one more `/` when it starts with one, so sending it sends the same message.

In continuation mode the box's placeholder is "Add to the document, or send nothing to continue". **Send** sends the box as it is: with no text, or only spaces or line breaks, the model goes on from the document so far.

While a model starts, **Send** waits. Enter or **Send** shows "Waits until the model has started." beside **Send** and keeps the text, and the line goes once the model is ready. Enter waits the same way while a reply is written ("Waits until the reply is done.") or a **Replay** runs ("Waits until the command is done.").

**Stop** shows in **Send**'s place. The page shows **Stop** as soon as you send, before the command's turn comes. A **Stop** pressed while the page's command waits its turn is kept, and the command starts stopped.

### The picker

`picker` is the row under the message box. The picker button names the profile and model (`profile · model_name` from `/state`).

#### The profile dialog

The picker button opens a dialog of two screens, from `/profiles`, read again each time it opens.

If the read returns within 300 ms, the dialog opens filled, with focus on its usual row. A press elsewhere, or Escape, during those 300 ms cancels the open. A slower read opens it at 300 ms on the list drawn last, which can't be pressed until the read returns. It says "Reading the profiles…", once. A read that fails opens it on the list drawn last, which says "The profiles couldn't be read again, so this is the list read last:" and the reason. The **Searching** chooser says the same of the documents.

When the list arrives, the focus goes to its usual row. If a key other than Shift, Control, Alt or Command was pressed while it read, the focus stays on the dialog instead, and an arrow key pressed meanwhile moves from there.

The first screen, the model list, gives the models in `/profiles`' order, under "Your models" and "Test model" past the shortlist. Each model gives:
- Its why line
- How many profiles it has ("11 profiles, 1 of them yours")
- Its size, or the range of its profiles' sizes, with the mark when every one of them is marked

A model with one profile starts it from there: "Starts NAME", or "In this chat: NAME" when it's the chat's, then its size. Each value `/profiles` gives it shows as a tag on a line of its own (llama.cpp, "MXFP4, as released", chat, "thinks, always"). Then comes "on NDIF, checked DATE" if NDIF serves it.

A model with no fetched profile says "not on this computer yet". When no model has one, the note above the list says so once instead. Profiles that don't load are last, on a screen of their own, each as its name and error, with nothing to press.

A model with more than 8 profiles has a filter box. A row stays when each typed word is part of its name, description, checkpoint or values, or of "yours" for a row under "Yours". For example, "off" also finds "official". "Yours · N" then counts the rows left.

Focus opens on the chat's profile, else the first that's fetched. The keys work like this:
- Arrows, Home and End move. ↑ from the first row goes to the filter box when there is one.
- → opens a model, and ← goes back.
- Escape in the filter box empties it. Otherwise Escape goes back, then closes.
- Focus leaving both the dialog and the picker button closes it.

#### A model's screen

A model's screen lists its profiles under their checkpoints, then yours under "Yours". It says once the values every profile shares, after "All of these:", each as a tag, as the rows show them. The date NDIF last listed the model goes on each checkpoint's heading, or under the model's name when there's no heading. Each row leads with the description, then the name, the values that differ, and the size with the mark beside it.

When some of the model isn't fetched, the screen gives the line to fetch each checkpoint (or each weights) that isn't here, then says to open the list again. When some of the model is here, it leaves out a line whose missing profiles are all larger than Metal's limit, since a start refuses them fetched too. When none of it is here and every profile is marked, the screen first says that every profile here is too large for this computer.

#### The settings count and the context figure

**Settings · N changed** counts the rows **Reset all** would change: the sampling settings, the Documents rows and `label_set`, with origin `chat`. It doesn't count `ctx_size`, which has its own way back.

The context figure ("Context 5% · 412 of 8,192 tokens") is the last call's prompt as a share of its context (`n_prompt_client` of `n_ctx`). It's in the warning colour over 80%. A message refused because it didn't fit isn't counted, so the figure counts the reply at the head.

While a command runs, Settings and the context figure are left out when their reads would wait until the command ends. Their reads wait that way once a model start has begun, as at a sweep's next strength. In a sweep, they wait for the rest of the sweep. A later redraw shows them.

#### The Searching chooser

In a chat, **Searching: N documents** opens the chooser. It lists these parts:
- A line saying a change applies from your next message
- The chat's documents, ticked, each with its state and its way out
- The rest of the library, read when the chooser opens (`library=1`)

A row ticked or unticked sends `/search` with the new list (`/search none` for none).

### Attachments waiting for your next message

`pending` is the list of attachments waiting for your next message, from `/state`'s `pending`, shown as chips. Each has a **×** that sends `/detach N`.

### The attach sheet

`attach?upload=ID[&unit=pages|lines&first=A&last=B]` is the attach sheet for an upload, from `/attach ID [range] check`, or its refusal. [View parameters](#view-parameters) gives its parameters' rules, and [The attach sheet's sentences](#the-attach-sheets-sentences) its sentences. It shows these parts:
- The file's facts and the free context
- Its choices:
  - **Attach whole**
  - **Attach part of it**, with the range, its count and what it leaves. Without a range, a file that doesn't fit opens on the preselected part.
  - In a chat-mode chat, a third choice, **Search it**
  - **New chat with this document**, when only an empty chat has room
- The framing line and marker, with their sources
- The extracted text's start and end, each line cut at 2,000 characters

A range the file doesn't have shows its sentence in the part.

**Search it** says what search does, where the copy goes, and that a document of the name in the box is replaced. Its **Name** box is always shown, filled in with the name Clarity makes from the file's. When Clarity can't make one, the box is empty, with the naming rule. A control token is said when a message finds the part that holds it.

**Search it** sends `/documents add ID NAME` with the box's name, then `/search` with the chat's list and the name. The notice says so, and says when it replaced a document.

### The Chats drawer

`chats` is the Chats drawer, from `/chats`.
- It lists every chat, newest first, under Today and Earlier, by the local time at the start of its ID. Today's give the time they started (14:25), and earlier ones the date.
- Each row is the title (or "No messages" before the first one) and the profile. The open chat (`/state`'s `log_id`) is marked.
- A log that can't be read is listed by its ID with "! can’t be read". One whose file name `/resume` won't take (starting with a dot, say) shows "! its file name can’t be opened from here". Neither can be picked.
- Picking a row sends `/resume ID`. The open chat's row just closes the drawer.
- A refusal shows under its row as "! Didn’t open." with the sentence, and the open chat stays as it was. A refusal is a `ConfigError`, such as a log that can't be resumed, a model that isn't fetched, or a changed steering vector.
- A failed model start shows above the message box.
- **New chat** sends `/new`.

While another command changes the chat, the rows wait and say why. A model start gives "Waits until the model has started.", a reply "Waits until the reply is done.", a sweep "Waits until the strengths are tried.", and any other command "Waits until the command is done."

### The title menu

The title menu shows once the chat has a message.

| Item | What it does |
|---|---|
| **Rename…** | Turns the title into a box, with "At most 120 characters." beside it (the box takes no more). **Save** sends `/title TEXT`, and waits while the box is empty. **Cancel**, Escape or leaving the box keeps the title. |
| **Export for a Python notebook** | Sends `/export`. |

While another command changes the chat, the title menu waits.

### The export sheet

`export` is the sheet after **Export**, from this start's last `/export` of the open log. Without one it's refused with 409. A copied log has its own. [Export](#export) and [Export for Inspect](#export-for-inspect) describe the files. The sheet shows these parts:
- **Download** (`GET /export`, saved under the export's file name)
- The file's path, and whether it replaced an earlier export
- The calls left out (`failed_calls_left_out` plus `calls_without_a_turn_left_out`)
- When `steered` isn't empty, the vector files to send with it. A path with control or invisible characters shows them as escapes, such as `\x1b`, with no **Copy**.

The sheet also says how to read the file with pandas and to run the recompute check first. When a Transformers call was steered, it says to apply the same vector before recomputing it. It says the file records facts about this computer and the model file's path, which can include your user name. The terminal says what the sheet says, with the vector files on one line.

A refused export shows the sentence with **Try again**.

### Steer a model

`pairs[?name=NAME[&profile=PROFILE]][&drafter=DRAFTER][&target=TARGET]` is Steer a model, from `/pairs`. **Steer a model** in the Clarity menu opens it in the thread's place. **Back** (**Back to the chat** when a chat is open) or Escape returns, with the focus where it was.

#### The one-click form

The view leads with one click, `/steer`. It has these controls:
- A box for the description
- **Draft with**: the chat-mode profiles that load, a steered one marked "· steered". It leaves out a name `/steer` can't take: one with whitespace, which it would read as two words, or one that isn't a profile name, such as `.hidden`.
- "Steers TARGET as NAME.", with **Change**, which opens **Name** and the profiles to steer (the unsteered ones)

Each choice has a default:
- The drafter defaults to `gemma-4-e4b` when it's listed, else the first.
- The profile to steer defaults to `gemma-4-e4b-official` where torch is installed and its weights are no larger than Metal's recommended maximum, by the lock's sizes, whether fetched or not. A size or maximum Clarity can't read, or a torch that won't import, doesn't count as fitting. Elsewhere it defaults to `gemma-4-e4b` when it's listed, else the first.

The view's `drafter` and `target` parameters choose them.

**Name** fills from the description's first words (letters and digits joined by `-`, up to 32 characters) until you type one. It holds while an alert shows how the last click ended (so after a reload, a name you typed lasts until your next change). A name `/steer` would refuse as taken for the target, in upper or lower case, gets `-2`, `-3` and so on.

A line under **Steer** says the files it writes, and that it ends an open chat (which stays in Chats). For the shipped pair, it says it takes 2 to 10 minutes.

If torch, the maker's weights or a model is missing, the list says so with the commands, and **Steer** waits. Where the maker's weights are larger than Metal's recommended maximum, the list says so in place of the setup, and **Steer** says "Clarity can’t make this vector on this Mac."

**Steer** also waits for these conditions:
- A description
- A name that follows the rule. Pressed, it opens **Change** to show **Name**.
- A name no file it would write already has. Pressed, it names that file.
- Saved pairs
- A running command to end

**Steer** sends `/steer NAME DRAFTER TARGET` with the description.

#### How Steer runs

While it runs, the view shows these parts:
- The steps (Draft, Check, Save the pairs, Make the vector, Write the profile, Open the chat), and which is running
- The draft in a read-only box as it's written: a thinking drafter's answer, not its reasoning. Control characters show as the thread shows them, ⟨U+001B⟩.
- The make, with its count
- **Stop**
- Once the drafter has started, a line naming the chat it ended

A **Stop** pressed while a model loads acts once the model has started, and says so.

#### How Steer ends

When it stops or fails, an alert says why. The description, **Name** and choices are kept until you change one of them. Your change then stays when the view is drawn again, as when you open a file.
- After a draft that failed the check, the alert says the draft is the open chat's last reply, which **Back to the chat** shows. **Draft again** sends `/regen` and then `/steer NAME TARGET`. A **Stop** during its `/regen` ends the click there, as one while drafting does.
- After a stopped or refused make, **Make the vector and open the chat** sends `/steer NAME TARGET`.

If you closed the view meanwhile, a notice says why it ended.

When it's done, the view returns to the thread on the steered chat with one notice. The notice's **Read the pairs** opens the editor on the file, and the box is empty when opened again.

A reload while it runs opens this view on its steps, with no choices and **Name** read-only.

#### Write or edit pairs yourself

**Write or edit pairs yourself** unfolds when a file is open. [The pairs file](#the-pairs-file) gives the file's form.
- **Open** lists each file in `local/pairs/`. One opens with `/pairs NAME`, filling the **Name** box and the text exactly as the file holds them. A file that can't be read shows its sentence, with the box empty.
- A name that's taken says that **Save** replaces it.
- **Save** waits until there's a name and a text, and while a reply or command runs. It sends `/pairs save NAME` with the text. For a name `/pairs save` would refuse, it shows the naming rule and sends nothing.
- After a save, it says "Saved as local/pairs/NAME.toml." or "Replaced local/pairs/NAME.toml."
- A change shows "Not saved" and **Discard changes**, which opens the file again (or empties the boxes). **Open** waits until you save or discard.
- Unsaved text stays when you leave and come back. A reload loses it.
- Under **Save**, an open file shows its check from `/pairs NAME`: the counts and description lines the readout prints, or the file's problem.

**What the model reads** and **Make** show once the saved file passes its check.

#### What the model reads

**What the model reads** offers each profile `/pairs` lists. Choosing one shows `/pairs NAME PROFILE`'s prompts, one row per pair with the first open, or the profile's problem.

Each row opens to its two prompts, side by side or stacked on a narrow screen. Each prompt is as the readout prints it, with its token count. A crossed file's rows say where each pair's parts came from.

The prompts come from the saved file. While the box holds unsaved text, a line over them says so.

#### Make the vector

Under the prompts, **Make** sends `/vector make NAME PROFILE`. Before it, a line says the file it writes, and the prompts, model and device it reads with. With a chat open, it says that the make ends that chat, which stays in Chats.

**Make** waits, with the reason beside it, in these cases:
- The text isn't saved.
- No profile is chosen.
- The profile has a problem.
- The vector exists (its lines to add are in its record).
- A reply is running.
- A start is running.

While it makes, the page shows the reading line, the count of prompts read and **Stop**. Every other control waits until the vector is made. Once the model has started, a line names the chat it ended. **Stop** stops between prompts and writes nothing. While the model loads, it stops once the model has started.

When it's made, the page shows the readout: its head, a table of each block's activation size, gap and agreement, the legend, and that these are facts about the pairs, not a score. [What make writes and prints](#what-make-writes-and-prints) describes each part. Then come the `[steering]` lines to add to a profile, with **Copy**. Lines holding a character you can't see are shown escaped, with no **Copy**.

An alert under **Make** says why after a stop, refusal or failure. A reload during a make opens this view on it, with the count from the next prompt.

With no Transformers chat profile, a line under the lead says a make needs one, and links to how to add one.

### The Clarity menu

The Clarity menu holds these items:

| Item | What it does |
|---|---|
| **New chat** | Sends `/new`. With no chat open, it opens [the profile dialog](#the-profile-dialog), or says why it waits while a model starts. |
| **Chats** | Opens [the Chats drawer](#the-chats-drawer). |
| **Steer a model** | Opens [Steer a model](#steer-a-model). |
| **Appearance…** | Opens [Appearance](#appearance). |
| **Help and docs** | Opens these docs on GitHub at the running commit (or at the version's tag, outside a git checkout), so it needs the network. |
| **About Clarity** | Shows the version, the commit and the llama.cpp commit, from `/state` (the `about` view). |
| **Quit Clarity** | Stops Clarity, as [Quit Clarity](#quit-clarity) says. |

### Appearance

Appearance sets the look of the page:
- The theme: **Notebook**, **Neutral**, **Sky**, **Space** or **High contrast**
- **Light**, **Dark** or **Match system**
- In Sky and Space, **Motion**

Changes apply at once and are kept in the browser's own storage, so Clarity writes no file for them, and they aren't logged. Only the scenery around the page in Sky and Space moves. It starts off when the system asks for reduced motion, and the **Motion** switch overrides that either way.

### The keyboard

| Key | What it does |
|---|---|
| Enter | Sends. Not while an input method is composing. |
| Shift+Enter | Starts a new line. Not while an input method is composing. |
| Tab | A reply's toolbar and the replies pop-out's rows are one Tab stop each. The arrow keys move inside, and Tab comes back to the control last used. |
| Tab, in Safari | Skips buttons unless Safari's Advanced setting "Press Tab to highlight each item on a webpage" is on. Option+Tab reaches them either way. |

The focus moves like this:
- Picking a profile, or **New chat**, puts the focus in the message box as soon as it takes text.
- Sent from the message box, a reply leaves the focus there.
- Started from a toolbar or the pop-out, the focus goes to **Stop**, then to the button that started it on the new reply, and "Reply finished" is announced.

Some views have their own keys: [the profile dialog](#the-profile-dialog), [the title menu](#the-title-menu), [Save V to the profile…](#save-v-to-the-profile) and [Steer a model](#steer-a-model). [The message box](#the-message-box) says when Enter waits.

Below 1,100 px wide, a side panel opens over the thread. Below 760 px, **Branches** shows as its icon and count.

### Quit Clarity

**Quit Clarity** in the page first cancels a reply being written (a step of the page's own), then sends `quit`. `quit` over `/command` answers, then stops `clarity ui`, as Ctrl-C does. It doesn't cancel anything itself.

A page that loses its connection says "Clarity isn't answering. Trying again…" after a few seconds, and keeps trying every 2 seconds. A control whose command got no answer says "Clarity didn't answer (REASON)." where it shows a refusal, and a Stop where it shows a notice. Once Clarity answers, it loads the page again. "Clarity has stopped" is for **Quit Clarity**, or a Clarity that stopped after an unexpected error.

A load that fails after Clarity answered says "The page didn't finish loading", with the reason: on its own page if nothing was drawn yet, else above the message box. A redraw that fails says why above the message box, on the first load too. After a reload while a reply is written, the page checks each second whether the reply has ended; after three checks that fail, it says it stopped checking, so the reply shown may be out of date.

## Profile keys

A profile is a TOML file in `profiles/` (shipped with Clarity) or `local/profiles/` (yours; git ignores it). Every profile follows these rules:
- Its name is the file name without `.toml`. A name in both folders is an error.
- Unknown keys are errors, and the allowed keys depend on `mode`.
- A `{ file = "PATH" }` names a file relative to the profile. The file must be inside the project folder, after following links.
- Clarity reads such a file byte for byte, so its line endings and a trailing newline are part of the prompt.
- Clarity refuses a file that isn't UTF-8 text, or can't be read, and gives the reason.

All profiles:

| Key | Required | Value |
|---|---|---|
| `mode` | yes | `"chat"` (the model's chat template), `"text"` (a `User:`/`Assistant:` transcript in plain text) or `"continuation"` (your text and the model's, with nothing added). |
| `backend` | yes | `"llama.cpp"` or `"transformers"`. |
| `model` | yes | A model name from `models.toml` or `local/models.toml`. |
| `description` | no | One line saying what the profile is for, shown by `/profiles` and `clarity chats`. It's logged with the profile's file, like every key. |
| `settings` | no | A table of [settings](#settings). Unset ones come from `defaults.toml`. |
| `use_recommended` | no | `true` fills unset settings from the model's `generation_config.json` before `defaults.toml`, and logs their origin as `model` ([Settings](#settings)). A model without that file recommends nothing, so its settings keep origin `default`, and `/settings` says it has no file. Default `false`. |
| `device` | no | Transformers backend only: `"mps"` (default), `"cpu"` or `"cuda"`. [The `device` key](#the-device-key) |
| `ctx_size` | no | The context size in tokens, explained in [Settings](#settings). Default: `ctx-size` in `server.toml`. |
| `label_set` | no | A [label set](#label-sets)'s name, explained in [Settings](#settings). Default: none. |
| `steering` | no | A table naming a [steering vector](#steering-vectors): `file`, `sha256` and `layers`. [The `[steering]` table](#the-steering-table) |
| `track` | no | Transformers backend only: a list of tables, each naming a [steering vector](#steering-vectors) to read during a chat and the blocks to read it at: `file`, `sha256` and `layers`. [The `[[track]]` tables](#the-track-tables) |

Chat mode, all optional:

| Key | Value |
|---|---|
| `system` | The system message: a string, or `{ file = "PATH" }`. Without it, no system message is sent, and some templates then write their own. |
| `priming` | Earlier messages placed after the system message and before the conversation: a list of `{ role, content }` tables (role `"user"` or `"assistant"`), or `{ file = "PATH" }` naming a TOML file that holds only `[[messages]]` tables. |
| `template_repo`, `template_revision` | Render with another Hugging Face repo's chat template, at a full 40-character commit. Set both or neither. Default: the model's tokenizer repo. |
| `template_kwargs` | A table of extra arguments for the chat template, such as `enable_thinking`. Clarity's own arguments (`tokenize`, `add_generation_prompt`, `chat_template` and similar) are refused. A key the template never reads is a warning when the conversation starts. |
| `template_date` | The date given to a chat template that writes today's date, such as gpt-oss-20b's: `"YYYY-MM-DD"` or `"today"`. [The `template_date` key](#the-template_date-key) |
| `documents` | A table for attached documents, with seven keys: `framing`, `excerpt_marker`, `search`, `budget`, `placement`, `search_method` and `min_similarity`. `budget`, `search_method` and `min_similarity` are explained in [Settings](#settings). [The `[documents]` table](#the-documents-table) |

Text mode:

| Key | Required | Value |
|---|---|---|
| `user_name` | yes | The user's name in the document, without outer spaces. By default, generation stops at a new line starting with `user_name:`. |
| `assistant_name` | yes | The assistant's name, without outer spaces. |
| `stop` | no | The stop strings each call sends: a list of different, non-empty strings. Generation stops where the reply writes one, and the string is left out of the reply. Default `["\nUSER_NAME:"]`, from `user_name`; `[]` sends none. Each shipped text profile writes it. |
| `header` | no | Text at the top of the document: a string or `{ file = "PATH" }`. Default empty. |
| `priming` | no | Text placed after the header, before the conversation: a string or `{ file = "PATH" }`. Default empty. |

Continuation mode, all optional:

| Key | Value |
|---|---|
| `priming` | The start of the document, before your first part: a string or `{ file = "PATH" }`. Default empty. |
| `stop` | The stop strings each call sends, as in text mode. Default `[]`: a reply ends at `max_tokens`, at one of the model's end tokens, or when you press Stop. |

A continuation profile refuses `header`, `user_name` and `assistant_name`, and a `prefill` in its settings: "Continuation mode has no prefill: what you send is the start of the model's text." `/set prefill` and a resume refuse one the same way.

### The `device` key

`device` applies to the Transformers backend only. Its values are `"mps"` (default), `"cpu"` and `"cuda"`.

On `"mps"`, Clarity checks that the weights fit before it loads them:
- It refuses a start whose weight files are larger than Metal's recommended maximum (`torch.mps.recommended_max_memory()`) before anything loads, and gives both figures.
- When torch is installed, it makes the same check before the weights are fetched, from the lock's sizes.

If a start is refused before its weights load, a model already loaded stays loaded. A start refused after they load (a missing tensor, say) has already freed it, so Clarity loads the chat's model again. A make's start makes the same checks.

Other devices' memory isn't checked. On any device, a torch that's there but won't import stops the start, a replay's and a resume's too. Clarity gives its error and the line that reinstalls it.

### The `template_date` key

`template_date` is the date Clarity gives a chat template that writes today's date, such as gpt-oss-20b's. It takes one of two values:
- A date as `"YYYY-MM-DD"`. TOML's date without quotes is taken too.
- `"today"`: the date when each chat starts. A batch run takes it once, when the run starts.

The template gets midnight of that day.

On a template that writes the date, the key is required: without it, the chat doesn't start. When a chat starts, Clarity renders a made-up chat of one message and one of five to see whether the template asks for the date. A template that asks for the date only later than that stops that call with nothing sent. On a template that writes no date, setting the key gives a warning when the conversation starts.

### The `[documents]` table

The `[documents]` table can hold these keys:
- `framing`: the line that goes before the documents in your message. It may span lines. Default: none; `""` also sends none.
- `excerpt_marker`: the first line inside an excerpt. It can use `{units}`, `{first}`, `{last}` and `{total}`, and no other fields and no format. Default: "Excerpt: {units} {first} to {last} of {total}". `""` sends none.
- `search`: the documents a chat on this profile searches, as a list of names in your library, each once. A name not in the library stops the chat from starting, and the error names this key.
- `budget`: the tokens search may add to a message, a positive whole number. Default 1,500.
- `placement`: where the block of documents goes in your message. `"start"` (default) puts it at the start. `"end"` puts it after your message and a blank line.
- `search_method`: how a message's search chooses parts. `"meaning"` (default) chooses the parts closest in meaning to your message, by bge-m3's similarity, from -1 to 1. Run `clarity fetch bge-m3` first. `"words"` uses [Word search](#word-search).
- `min_similarity`: for meaning search only, the lowest similarity a part can have and still be added, a number from -1 to 1. The default is 0.5 ([how it was measured](design.md#meaning-search)). A true match can score just under it. If a search finds nothing you expected, `/try` shows how close the best part came, and you can lower the value with `/set min_similarity`.

A chat you resume searches by its own `/set` method, else by its logged profile's. If neither names one and the chat never set a method, it searches by its last searched message's method.

Clarity refuses a `[documents]` table in a text-mode profile.

### A text-mode prompt

A text-mode prompt has three parts, in this order:
1. `header + priming`
2. `user_name: MESSAGE` and `assistant_name:REPLY` lines. The reply keeps the leading space the model wrote.
3. A final `assistant_name:`

### A continuation-mode prompt

A continuation-mode prompt is the document, with nothing else:
1. `priming`, if the profile sets it.
2. Every part on the path to this call, yours and the model's, with nothing between them.

BOS goes first where the tokenizer adds one, as in text mode. Your part is your text exactly as typed, leading and trailing spaces and line breaks included. The model's part is its `output_text` exactly as returned. The whole text is tokenized again for each call.

A send with no text is a part with no text: the model continues the document so far. A first send with no text, or an `/edit` of the first part with no text, is refused when there's nothing to send, with no `priming` and a tokenizer that adds no BOS: "There's nothing to continue yet. Type the start of the document." A document that ends with the start of a stop string the profile sets is refused at the call, as a prefill is ([The `prefill` setting](#the-prefill-setting)), with "document" for "prefill".

The reply isn't split into reasoning and answer, as in text mode. `empty_reply` means no characters at all: a reply of only spaces or line breaks is text the next call sends. Attachments, search, one-click steering, `/track` and making pairs need chat mode, and their refusals name the chat's mode.

## What Clarity reads from a file

`/attach` and `--attach` read three kinds of file. Clarity never guesses from the content beyond this:
- **PDF:** a file whose first bytes are `%PDF-`, whatever its name. Clarity takes each page's text from `pypdf` in its plain mode. Pages are joined by a blank line, and a page with no text counts as empty. A PDF that opens with an empty password (an RC4 file with only an owner password) is read, and its record says `encrypted: true`. Clarity refuses one that needs a password, and one that uses AES, whatever packages are installed.
- **HTML:** a name ending `.html` or `.htm`, in any case, that isn't a PDF. It's read as UTF-8, with Python's `html.parser`, by version 2 of Clarity's rules:
  - `title`, `script`, `style`, `template` and `noscript` leave nothing.
  - Each block element (`p`, `div`, `li`, the headings, `tr` and the like) starts and ends a paragraph, with a blank line between paragraphs. `br` starts a line.
  - `h1` to `h6` become Markdown headings (`# `, `## ` and so on), so a saved web page's parts get titles.
  - Whitespace collapses to one space inside a line, across inline tags, and empty lines are dropped.
  - `pre` is kept as written.
  - Entities are decoded.
- **Text:** anything else, such as plain text, Markdown or code. It's read as UTF-8, exactly as decoded. A leading byte-order mark is removed and recorded. Clarity refuses a file with a NUL byte, or one that isn't UTF-8.

**File names:** Clarity refuses a file name that's empty or over 255 characters. It also refuses one that holds a control character, a line or paragraph separator, a text-direction control (U+061C, U+200E, U+200F, U+202A to U+202E, U+2066 to U+2069) or a lone surrogate. The rule covers an upload's name, the file name at the end of an `/attach` or `--attach` path, and file names in a log, which `/resume` and `clarity export` refuse.

A **line** is text split on `\n` only, each keeping its `\n`, so excerpts join back into the whole text and a CRLF file keeps its `\r`. A PDF's units are its pages, counted from the file's first page, not its printed page numbers.

## The attach sheet's sentences

The page, the terminal and this list share these sentences and phrases, from one table in the code. Clarity fills in the braces:
- `{tokens}`, `{free}`, `{left}`, `{max_tokens}`, `{first}` and `{last}`: numbers.
- `{unit}`: `page` or `line`.
- `{units}` and `{Units}`: the unit's plural.
- `{count}`: how many units, lines or characters.
- `{name}` and `{names}`: file names.
- `{origin}`: one of the origin phrases below.
- `{framing}`: the framing line.
- `{how}`: `whole`, or an excerpt's range ("pages 1–23 of 131").
- `{over}`: how many tokens a prompt is over.
- `{seconds}` and `{memory}`: the reader's time limit (120) and memory cap ("1 GB").

- `whole`: It takes up {tokens} tokens in every later prompt of this chat.
- `excerpt`: Only the {units} you choose are sent, after a line that says they're an excerpt unless the profile sets no marker.
- `no_marker`: No excerpt marker (this profile).
- `free`: {free} tokens free in this chat, after setting aside {max_tokens} for the reply (your max_tokens).
- `left`: That leaves {left} tokens for your messages and the replies.
- `reply_share`: Each later reply can use up to {max_tokens} of them (your max_tokens).
- `filled_in`: Clarity filled in {units} 1 to {last}. That's the largest start it found that leaves at least {max_tokens}.
- `at_most`: At most {units} 1 to {last} fit, leaving {left}.
- `longer_chat`: For a longer chat, attach fewer {units}.
- `pdf_pages`: Pages are counted from the file's first page, not the numbers printed on them.
- `doesnt_fit`: Doesn't fit: needs {tokens} tokens, {free} free.
- `start_that_fits`: The start that fits: {units} 1 to {last} ({tokens} tokens).
- `fits_up_to`: {Units} 1 to {last} fit.
- `none_fits`: Not even its first {unit} fits.
- `preselected`: The largest start found that still leaves at least {max_tokens} tokens (your max_tokens) for your message and the rest of the chat.
- `no_start`: Not even its first {unit} leaves at least {max_tokens} tokens (your max_tokens) for your message and the rest of the chat.
- `chosen`: {Units} {first} to {last}:
- `new_chat`: The whole fits a new chat on this profile, with {free} tokens free there.
- `already`: This file is already in this chat.
- `control_tokens`: Holds text the tokenizer reads as single tokens ({tokens}); it's sent as it is, and the call is flagged. The model may read them as its own markers, such as the end of a message.
- `closing_tag`: Holds </document>, which ends Clarity's wrapper early; it's sent as it is.
- `framing`: Framing line ({origin}): {framing}
- `framing_label`: Clarity introduces the document to the model with this line ({origin}):
- `marker_label`: The excerpt starts with this line, which says it's partial ({origin}):
- `new_chat_does`: Starts a new chat on this profile with the whole file attached, waiting for your first message. This chat stays in Chats.
- `not_kept`: Not kept: {names}, waiting for your next message. An attachment is logged only with the message it's sent with.
- `more_lines`: … and {count} more lines, ending with:
- `more_characters`: … {count} more characters on this line
- `choose`: Choose how to attach it.
- `stopped`: Stopped reading {name}.
- `attached_line`: Attached: {name} · {how} · {tokens} tokens when attached
- `chip_tokens`: {tokens} tokens when attached
- `keeps`: Keeps: {names}. An edit can't add attachments.
- `keeps_none`: Keeps no attachments.
- `keeps_drop`: Remove {name} from the edited message
- `keeps_group`: Attachments this edit keeps
- `stays_waiting`: {names} stays waiting for your next message.
- `stay_waiting`: {names} stay waiting for your next message.
- `highlight_added`: Highlighted: the framing line, documents and parts Clarity put in your messages.
- `attachments_caption`: Your message's line counts each attachment as it cost when it was attached: its block and the blank line after it (not highlighted here). The first attachment in a message also counts the framing line then in use and its blank line. A later change to the framing line doesn't recount them, and neither does an edit that leaves an attachment out. This table shows what each span holds.
- `too_long`: It's {over} tokens too long.
- `stop_advice`: Shorten your message, start a new chat, lower max_tokens, or raise ctx_size.
- `remove_waiting`: Shorten your message, remove an attachment and attach a shorter part, start a new chat, lower max_tokens, or raise ctx_size.
- `slow_read`: A long file can take a minute to read. Clarity stops reading at {seconds} seconds.
- `empty_message`: Type a message to send.
- `empty_with_attachments`: Type a message to send with {names}.
- `box_command`: The message box sends messages, and this one starts with a command's name.{place} To send it as a message, add one more / in front.
- `box_marks`: Marks and notes are on the bookmark beside each reply.
- `box_settings`: Settings are under the Settings button below the message box.
- `box_track`: A tracked chat starts in a terminal chat; its readings show in Details.
- `labels_keep`: A chat keeps a label set as it was when you chose it, and logs it. Choose the set again to take an edit to local/labels.toml.
- `stopped_counting`: Stopped counting {name}.
- `empty_excerpt`: {Units} {first} to {last} of {name} have no text Clarity can read.
- `left_search`: That leaves {left} tokens for your messages, the parts search adds, and the replies.
- `filled_in_search`: Clarity filled in {units} 1 to {last}. That's the largest start it found that leaves at least {max_tokens} for a reply and {budget} for the parts search can add to your next message ({origin}).
- `preselected_search`: The largest start found that leaves at least {max_tokens} tokens for a reply and {budget} for the parts search can add to your next message ({origin})
- `budget_profile`: the profile's budget
- `budget_default`: Clarity's default budget
- `budget_chat`: this chat's budget
- `undone_attachments`: Its attachments went with it: {names}.
- `too_slow`: {name} took longer than {seconds} seconds to read. Use a smaller file, or split it and use the part you need.
- `too_much_memory`: {name} took more than {memory} of memory to read. Use a smaller file, or split it and use the part you need.
- `protected`: {name} is protected, even if it opens without a password. Export or print it to a new PDF and use that.
- `no_text`: {name} has no text Clarity can read. Its pages may be scanned images, which Clarity doesn't read. Use a PDF app's text recognition (OCR) to add the text, then use that copy.
- `no_room`: This chat has no room left for a file: its messages and max_tokens already fill the context. Lower max_tokens or start a new chat.
- `no_framing`: No framing line ({origin}).
- `origin_default`: Clarity's default
- `origin_profile`: this profile
- `origin_chat`: this chat
- `search_not_kept`: Not kept: this chat's search list ({names}). The new chat searches its profile's: {searched}.
- `encrypted`: encrypted (it opens without a password)
- `empty_units`: {count} with no text

## The documents sentences

The attach sheet's "Search it", the Searching chooser, a reply's "From documents" line and Details' Documents section say these, from the same table. Clarity fills in the braces:
- `{name}`: a document's name.
- `{names}` and `{documents}`: the documents a chat searches.
- `{profile}`: the chat's profile.
- `{parts}`: a count of parts.
- `{n}`: a count.
- `{tokens}` and `{budget}`: token counts.
- `{words}`: the words.
- `{considered}`: how many matches search considers.
- `{how}`: how parts are chosen (`search_it_words` or `search_it_meaning`).
- `{score}`: a part's similarity.
- `{minimum}`: the minimum similarity.
- `{model}`: the embedding model.

- `keeps_copy`: Clarity keeps a copy in local/documents/, under the name in the box. A document that already has that name is replaced.
- `searches_next`: This chat searches {name} from your next message.
- `replaced`: Clarity replaced {name} in your documents with this file.
- `text_mode_search`: Searching needs a chat-mode profile; {profile} is in {mode} mode.
- `found_parts`: {parts} · {tokens} tokens
- `found_already_more`: {n} more already in the chat
- `found_nothing_words`: nothing to search for
- `found_nothing_matched`: nothing matched
- `found_nothing_new`: nothing new · {n} already in the chat
- `found_nothing_fit`: nothing added · {n} didn't fit the budget
- `found_nothing_added`: nothing added
- `found_in_title`: in its title: {words}
- `found_in_text`: in its text: {words}
- `found_similar`: similar in meaning: {score} (rounded down to two places, or to the minimum's own when it has more; a part at or above the minimum never reads below it)
- `found_below_minimum`: No part of {documents} reached the minimum similarity of {minimum}, so nothing was added.
- `found_left_budget`: {n} more matched but were left out: Clarity adds parts in order and stops at the first that doesn't fit the budget of {budget} tokens.
- `found_left_budget_none`: {n} matched but were left out: Clarity adds parts in order and stops at the first that doesn't fit the budget of {budget} tokens.
- `found_unconsidered`: {n} more matched but weren't considered: Clarity considers only the best {considered} matches.
- `found_words`: Words searched: {words}.
- `found_ignored`: Ignored (common words and single letters or digits): {words}.
- `found_all_common`: Every word in your message is a common word or a single letter or digit, so nothing was searched and nothing was added.
- `found_no_words`: Your message has no words to search for, so nothing was added.
- `found_no_match`: No part of {documents} has any of the words searched, so nothing was added. Search matches words and close forms of them ("sing" finds "singing"), not meaning.
- `search_it`: For each message you send, Clarity adds the parts of this document {how}. A message gets at most {considered} parts and {budget} tokens ({origin}), shared by every document this chat searches. Added parts stay in the chat with that message.
- `searching_some`: Searching: {documents}
- `searching_none`: Searching: no documents
- `searching_off`: Searching: off ({mode} mode)
- `search_it_words`: that share a word with your message, best match first; common words such as "the" don't count
- `search_it_meaning`: whose meaning is close enough to your message (similarity at least {minimum}, {origin}), best match first
- `searching_head`: Searched by words for each message you send
- `searching_head_meaning`: Searched by meaning for each message you send
- `searching_applies`: A change applies from your next message. Regenerate keeps the parts a message already has.
- `searching_profile`: From this chat's profile, {profile}. A change here applies to this chat only.
- `searching_chat`: Changed in this chat.
- `searching_others`: Your other documents
- `searching_missing`: Its folder in local/documents/ is gone. To search it again, add the file again with the paperclip's Search it.
- `searching_empty`: No documents yet. Press the paperclip and choose "Search it".
- `edit_searched`: The new text will be searched again. The parts found before stay with the old version.
- `found_footer`: Found when you sent this message. Regenerating reuses these parts; it doesn't search again.
- `searched_footer`: Searched when you sent this message. Regenerating doesn't search again.
- `new_with_documents`: New chat with these documents
- `new_with_documents_does`: Starts a new chat on this profile that searches {names}. This chat stays in Chats.
- `details_where`: {placement} of your message · tokens {first} to {last}
- `details_framing`: tokens {first} to {last} · {n} tokens, counted in the budget
- `details_search`: words, titles weighted double (word rule {rule} · common words {common} · SQLite {sqlite})
- `details_considered`: {parts} matched; Clarity considers the best {considered} at most.
- `details_budget`: the budget ({budget}, {origin})
- `details_search_meaning`: meaning, by {model} (minimum similarity {minimum}, {origin})
- `details_caption`: Rank 1 is the best match; a word in a title counts more than one in the text. Searched: {builds} (each document’s build). Each part’s text and score are in this message’s log record.

## Settings

Settings use the same names on every backend. A chat changes them with the [`/set` command](#set-command) or [the Settings panel](#the-settings-panel). Each resolved value records its origin. The origins are these:
- `profile`: from the profile
- `model`: from [`use_recommended`](#profile-keys)
- `default`: from `defaults.toml`
- `server.toml`: `ctx_size` only, for a profile without one
- `chat`: set with `/set` for one conversation
- `log`: a resumed conversation's context size or label set, from its log
- `regen`: a `/regen` seed, or a `/continue` one
- `continue`: one call's prefill, from `/continue`
- `run`: a batch-run seed

Fixed values Clarity sends for a backend's other fields have origin `backend`. On llama.cpp, `n_probs` isn't one: it follows `logprobs`. On llama.cpp, a model file that bans tokens adds `suppress_tokens` to `backend_settings` with origin `model file`.

| Setting | What it does | Value | Neutral (`defaults.toml`) | Needs sampler |
|---|---|---|---|---|
| `temperature` | Lower is steadier, higher more varied. 0 always picks the likeliest token. | number ≥ 0; 0 is greedy | 1.0 | `temperature` |
| `top_k` | Picks only from the k likeliest tokens. 0 is off. | integer ≥ 0; 0 is off | 0 | `top_k` |
| `top_p` | Picks only from the fewest likeliest tokens whose chances add up to this share. 1 is off. | number from 0 to 1 | 1.0 | `top_p` |
| `min_p` | Drops tokens less than this fraction as likely as the top one. 0 is off. | number from 0 to 1 | 0.0 | `min_p` |
| `repeat_penalty` | Makes tokens already used less likely, counting the prompt as well as the reply so far. On Transformers it looks at everything; on llama.cpp only the last tokens set by repeat_last_n. 1 is off; below 1, it makes them likelier instead. | number > 0 | 1.0 | `penalties` |
| `repeat_last_n` | How many of the latest tokens, prompt included, the penalties look at (64 by default). 0 turns all three penalties off. | integer ≥ 0 | 64 | |
| `presence_penalty` | Lowers the chance of every token that appeared in the last repeat_last_n tokens, by the same amount however often it appeared. 0 is off; below 0, it raises their chance instead. | number | 0.0 | `penalties` |
| `frequency_penalty` | Lowers a token’s chance more for each time it appeared in the last repeat_last_n tokens. 0 is off; below 0, it raises the chance instead. | number | 0.0 | `penalties` |
| `seed` | The same seed, settings and conversation give the same reply on the same computer and software. Used for the next message you send or edit. Regenerate, More replies and Continue take the next seed up instead. To run a reply again with its own seed, use Replay in Details. At temperature 0 nothing is random, so the seed changes nothing. | integer from 0 to 4294967294, or `"random"` (Clarity draws one per call and logs it) | `42` | |
| `max_tokens` | The most tokens a reply can have (a token is a short piece of text, often a word or part of one). It can stop sooner. | integer ≥ 1: the longest reply | 1024 (a cap, not a neutral value) | |
| `samplers` | The samplers that run, in order. A sampler not listed doesn’t run. | the order and membership of the sampler chain, from `penalties`, `top_k`, `top_p`, `min_p`, `temperature`. [Samplers and neutral values](#samplers-and-neutral-values) | all five, in that order | |
| `logprobs` | 0 is off. N records, for each token of the reply, its log-probability and the N likeliest tokens with theirs. | integer from 0 to 20, recorded in the call's `logprobs` field. [The `logprobs` setting](#the-logprobs-setting) | 0 | |
| `steering_scale` | Strength: the profile’s vector is multiplied by it before it’s added. | 0, or a number from about 1.2e-38 to 3.4e38 in size; 0 is off, and a negative number steers the other way. [The `steering_scale` setting](#the-steering_scale-setting) | 0.0 | |
| `prefill` | Text each reply starts with: it ends the prompt, and the model writes on from it. Empty is off. | text; `""` is off. A profile writes it as a TOML string. [The `prefill` setting](#the-prefill-setting) | `""` | |
| `ctx_size` | The context size in tokens: the prompt and the reply together must fit in it. A larger context usually takes more memory. | integer ≥ 1; a size above what the model was trained on is refused. A profile sets it at the top, not in `[settings]`. Starting a profile with another size, or changing it in a chat, starts llama-server again; the Transformers backend only checks the new size. | none; `ctx-size` in `server.toml` | |
| `label_set` | The label set this chat offers when you mark a reply: a named list of labels, each with a one-line definition, from local/labels.toml. | a set's name in `local/labels.toml` ([Label sets](#label-sets)). A profile sets it at the top, not in `[settings]`. [The `label_set` setting](#the-label_set-setting) | none | |
| `search_method` | How search picks the parts of your documents to add to a message. By meaning, search picks the parts closest in meaning to your message. By words, it picks the parts that share a word with your message. | `"meaning"` or `"words"`. [Search keys](#search-keys) | none; Clarity's default is `"meaning"` | |
| `min_similarity` | For meaning search: the lowest similarity, from -1 to 1, a part can have and still be added. Lower adds more parts, some less related. | number from -1 to 1. [Search keys](#search-keys) | none; Clarity's default is 0.5 | |
| `budget` | The most tokens search may add to a message, shared by every document this chat searches. | integer ≥ 1. [Search keys](#search-keys) | none; Clarity's default is 1500 | |

### The `logprobs` setting

A log-probability is the natural log of the probability the model gave the token, so 0 is certain and more negative is less likely. The probabilities come from the model's raw scores (logits) before any sampler, so they don't show what temperature, `top_k` or the penalties did.

On llama.cpp, Clarity sends `logprobs` as `n_probs`, with `post_sampling_probs` off, so llama-server also reports the probabilities from the raw scores. On Transformers, the scores take memory while a reply is written: about 0.4 MB per token for a model with a 100,000-token vocabulary.

### The `steering_scale` setting

`steering_scale`'s range, about 1.2e-38 to 3.4e38 in size, is float32's normal range, since llama-server reads it as a float32. A profile with `[steering]` must set it, and one without must leave it at 0. On llama.cpp, a new strength starts the model again, since llama.cpp reads a vector when the model starts.

### The `prefill` setting

The prefill is put after the generation prompt, the text the chat template writes to open the reply, and the whole prompt is tokenized as one text. In text mode it follows `AssistantName:` with nothing between. A steering pair's opening goes in the same place, so a prefill and an opening with the same text give the same token IDs.

The prefill's first characters can join the generation prompt's last token into one token, such as a line break after a template that ends with one. The model then starts from a token it wouldn't see there otherwise, and the span before the prefill has `edge_token: "end"` ([A call's inputs](#a-calls-inputs)). [When the first character joins the prompt](guides.md#when-the-first-character-joins-the-prompt) lists which characters join on each shipped model.

`/set prefill TEXT` takes the text as typed, so `/set prefill 42` is the text `42`. To keep spaces at the ends or a line break, write a TOML string: `/set prefill "  two\n"`. A value that starts with a quote must be one TOML string, with nothing after it, not even a comment, or it's refused. In double quotes a backslash is written `\\`; single quotes take every character as typed. `/set prefill ""` turns it off, and `/set prefill` alone goes back to the profile's. `/settings` writes the text as a quoted TOML string.

The call records the prefill in `settings`, and `prompt_text` and `prompt_ids` include it. Its `message_spans` end with a `prefill` span. The fit check counts it.

A prefill is checked at the profile's load and at `/set`:
- One that ends with the start of a stop string, such as `"\nUs"` with the stop string `"\nUser:"`, is refused. Transformers looks for a stop string in the end of the whole text, prompt included, and llama-server in the reply alone, so the two backends would stop in different places. A prefill that ends with a whole stop string is taken, unless it also ends with the start of one, as `"Hi\n\n"` does with the stop string `"\n\n"`. A chat that resumes is checked the same way.
- One with text the tokenizer reads as a control token is taken, with a notice, and the call is flagged `special_tokens_in_content`. A steering pair's opening with that text is refused.
- In text mode, one that doesn't start with a space gets a notice: a reply there usually starts with one.
- In chat mode, on a model with a thinking format, one whose part reads as neither answer nor reasoning gets a notice. gpt-oss's plain text outside a channel is such a part: start a prefill there with `<|channel|>final<|message|>`. A prefill that ends partway through a Gemma block's label, such as `<|channel>thou`, gets none: the reply's first tokens decide it.

The reply is the prefill and then the model's part. The turn's `text` holds both, and the next prompt sends both, as the model's own reply. The call's `output_text` and `output_ids` hold the model's part only.

On a model with a thinking format, the reply is split as if the model wrote all of it. A prefill that opens a think block, such as `<think>\n`, or a channel, such as gpt-oss's `<|channel|>analysis<|message|>`, puts the model's part in it. The call's `prefill_parts` gives the prefill's parts, and `output_spans` the model's ([A call's thinking fields](#a-calls-thinking-fields)). The stream sends the prefill's parts first, a part at a time. A marker split across the seam, such as `<thi` from you and `nk>` from the model, is read as one on think tags, since their split reads characters. The other formats read IDs, and there it isn't.

Whatever rebuilds a prefilled call's prompt uses the call's own prefill, not the chat's: replay, the render check at resume and at a `switch`, and the plain export's message spans for a call logged without them. A replay record copies `prefill_parts`. `/regen same` compares the prefill with the other settings. `clarity run` checks each opening's fit with the profile's prefill before the model loads.

Two checks run on a prefilled call. `prefill_placed` fails when part of the prefill is outside the answer and reasoning, which then shows in neither. `reply_seam`, on Transformers, fails when decoding the reply alone changes its start, such as a leading space a tokenizer drops, so the reply wouldn't join the prefill as the model wrote it ([Call flags](#call-flags)).

### Search keys

`search_method`, `min_similarity` and `budget` are search keys. A profile sets them in its `[documents]` table, not in `[settings]`, and a chat changes them with `/set`. They change what a message's search adds, not the call, so a call's `settings` doesn't hold them. Instead, the message's `found` logs them: `method`, `budget` with `budget_origin`, and on a meaning search `min_similarity` with `min_similarity_origin`. Each origin is `default`, `profile` or `chat`. A text-mode chat refuses them, as it refuses search.

### The `label_set` setting

`label_set` isn't a setting of a call. No call's `settings` or request holds it, and a reply's prompt is the same with any set. Its origin is `profile`, `chat`, `default` (no set) or, in a resumed chat, `log`.

### Samplers and neutral values

A setting whose sampler isn't listed in `samplers` must keep its neutral value, from the table's Neutral column. Any other value is an error when the profile loads.

### Settings on the Transformers backend

The Transformers backend applies its samplers in a fixed order: penalties, temperature, `top_k`, `top_p`, `min_p`. It has no `presence_penalty`, `frequency_penalty` or `repeat_last_n`. These are recorded as not applied, and a call is flagged `not_applied` when the difference can change the reply.

The most common case is sampler order. `defaults.toml` and many profiles list temperature last. As a result, on Transformers, with temperature above 0 and not 1, and `top_p` below 1, every call on such a profile is flagged. The `-transformers` twins list Transformers' order, so they aren't flagged.

## Label sets

A label set is a named list of labels for marking replies, each with a one-line definition. Your sets live in `local/labels.toml`, one table per set, with a line for each label and its definition:

```toml
[weather]
sunny = "No cloud in the sky."
cloudy = ""
```

Clarity only reads the file: it never writes it, and ships none. The file follows these rules:
- A set's name and a label are 1 to 64 characters: `a` to `z`, `0` to `9`, `-` and `_`, starting with a letter or a digit. A label that is a whole call ID (`call-` and 12 hex digits) is refused, since `/mark` reads that as a call.
- A definition is one line of text, and may be empty.
- The file holds at least one set, and each set at least one label. A file over 64 KB is refused before it's parsed. Clarity shows labels in the order the file lists them. The TOML spec doesn't promise that order, but Python's `tomllib`, which Clarity uses, keeps it.

**When it's read.** A chat on a profile with `label_set = "NAME"` reads the file when it starts, before the model starts, and a batch run reads it for each profile before any model loads. `/set label_set NAME` reads it, and so does `/new`. Clarity refuses a name the file doesn't have, and lists the names it has. `/settings` reads it only for the names of its sets, so the Settings panel can offer them; the set in force stays as the chat read it. Resume reads it only to compare.

**What's logged.** The set as read: `{"name": NAME, "labels": [{"label": …, "definition": …}, …]}`, in the file's order, as `tomllib` keeps it. The `conversation` record holds the profile's set, or null, and each `/set label_set` record holds the set then in force, or null. The set in force at any point in a log is the `label_set` of the latest earlier `conversation` or `settings` record that has the key. That record must be of the same conversation, since a run's `calls.jsonl` holds many conversations. A log from before v0.4.8 has no such record. A resumed chat uses the logged set, not today's file. A log whose set isn't as Clarity writes it can't be resumed.

**On resume.** Clarity compares the set in force with the file's set of that name, and says once when it has changed or the file has no such set it can read. A file it can't read never stops a resume.

**Taking an edited file.** `/set label_set` with no name goes back to the set the chat started with, as logged, not as the file has it today. `/set label_set NAME` reads the file again: it's the one way to take an edit into a running or resumed chat.

## models.toml

Each table is one model. Its name is the model's name in profiles and `clarity fetch`. Your own entries go in `local/models.toml`, with the same keys except `weights` and `weights_sha256`. Their lock entries are read from `local/models.lock` only.

A model's name follows these rules:
- A name in both files is an error.
- A name is one folder name, since the model's files go in `models/NAME` beside the converter's environment in `models/.converter`. It can't be empty, start with a dot or contain `/` or `\`.
- Quote a name with a dot in it, such as `["llama-3.1-8b-instruct"]`. In TOML, a bare dot starts a nested table.

Every revision is a full 40-character commit hash.

| Key | Routes | Value |
|---|---|---|
| `route` | all | `"convert"`: download the repo and convert it to a bf16 GGUF. `"gguf"`: download a ready-made GGUF. `"safetensors"`: download the repo's official weights as they are, for the Transformers backend only. [Model routes](#model-routes) |
| `repo`, `revision` | all | The Hugging Face repo and commit to download. |
| `tokenizer_repo`, `tokenizer_revision` | all | The tokenizer (and chat template and recommended settings) Clarity uses. For a converted model, usually the same as `repo` and `revision`. |
| `file` | `gguf` | The GGUF file's name in the repo. |
| `sha256` | `gguf` | The file's sha256, 64 lowercase hex characters. A mismatch stops the fetch. |
| `weights` | `convert` | Optional, and only `"pytorch_model.bin"`: also download that file, for a model whose publisher ships its weights only in PyTorch's pickle format. Without it, `clarity fetch` downloads no pickle (`.bin` or `.pt` file). The converter loads it with PyTorch's restricted loader (`weights_only`). Only the shipped `models.toml` has it, for a file that was reviewed; your own entries can't. |
| `weights_sha256` | `convert` | With `weights`, and only with it: the file's sha256, 64 lowercase hex characters. `clarity fetch` checks it before the converter loads the file; a mismatch stops the fetch, and nothing is converted or recorded. |
| `quantization` | `gguf`, `convert` | Optional: the file's own name for its weights' format, one line of text, such as `"Q4_0"`. [The `quantization` and `as_released` keys](#the-quantization-and-as_released-keys) |
| `as_released` | `gguf`, `convert` | Optional (required on a `convert` entry with `quantization`), only `true`, and only beside `quantization`: the file is in the format its maker released. [The `quantization` and `as_released` keys](#the-quantization-and-as_released-keys) |

### Model routes

`route` says what `clarity fetch` downloads and makes:
- `"convert"`: download the repo, except its `original/` folder (a copy of the weights in another format, which the converter doesn't read). Then convert it to a bf16 GGUF, `models/NAME/NAME-bf16.gguf`.
- `"gguf"`: download a ready-made GGUF.
- `"safetensors"`: download the repo's official weights as they are, with no pickle, and make no GGUF. That means only the Transformers backend runs it, and Clarity refuses a llama.cpp profile on it. A `safetensors` entry takes the five keys marked "all", and no others.

### The `quantization` and `as_released` keys

The picker and `/profiles` in a terminal chat show `quantization` in each profile's weights, and every call logs it in the record's `model`. Clarity doesn't read the format from the file, so a wrong value isn't caught. Without the key, the model shows no flag.

On a `convert` entry, `quantization` names the official weights' format, which the converter keeps even when asked for bf16, such as gpt-oss's MXFP4 experts. It needs `as_released = true` beside it. Then the GGUF is `NAME-FORMAT.gguf`, and its lock entry records `quantization` in place of `outtype`. Clarity refuses a Transformers profile on it, since that backend loads bf16 weights.

A `safetensors` entry's weights are as published, so it refuses the key.

With `as_released`, the picker and `/profiles` show the model's weights as "FORMAT, as released". Without it, they show "FORMAT, quantized".

### The shipped models

Clarity ships these models:
- Gemma 4 E4B, the one `clarity setup` fetches
- Gemma 4 E4B's official weights
- gpt-oss-20b, on llama.cpp only
- SmolLM2-135M-Instruct
- OLMo 3 7B Instruct, Think and base
- Llama 3.1 8B Instruct and base, which are gated
- Qwen3 8B and Qwen3 8B Base
- bge-m3, the embedding model for meaning search. A profile can't chat with it.

Every convert-route model keeps both files: the download in the Hugging Face cache and the converted GGUF in `models/NAME`. `gemma-4-e4b-official` is on the `safetensors` route: it has no GGUF, and runs on the Transformers backend only.

Each OLMo 3 and Llama 3.1 profile has a Transformers twin on the official weights, named with `-transformers`, such as `olmo-3-7b-chat-transformers` and `llama-3.1-8b-base-transformers`. A twin has the same prompt and values, with the samplers in the order Transformers applies them. The llama.cpp profile applies `top_p` and `min_p` before the temperature, and Transformers after it. Where temperature is above 0 and isn't 1, and either is on, the two sample from different probabilities. To compare the backends alone, copy the llama.cpp profile and give it the twin's `samplers` line.

Qwen3 8B's, Qwen3 8B Base's and OLMo 3 7B Think's profiles are the other way round: the plain name is on Transformers and its twin on llama.cpp adds `-llamacpp`. That twin lists Transformers' order, so the two apply the same samplers in the same order. The seed still draws differently on each backend, so their replies can differ.

| Model | Licence | File | Profile |
|---|---|---|---|
| `gemma-4-e4b`: Gemma 4 E4B, a Q4_0 file from llama.cpp's ggml-org. Its weights differ from the official ones by more than Q4_0's rounding, so it isn't `gemma-4-e4b-official` quantized | Apache 2.0, not gated | `gemma-4-E4B-it-Q4_0.gguf`, 4.59 GB, kept in the Hugging Face cache | `gemma-4-e4b`: thinking off, the model's recommended settings; `gemma-4-e4b-think`: the same with thinking on, `max_tokens` 4,096 and a context of 16,384 tokens |
| `gemma-4-e4b-official`: Google's own Gemma 4 E4B weights, fetched as they are, for the Transformers backend and `clarity vector make`. They aren't converted: llama.cpp's converter can't read Gemma 4's tokenizer config at the pin. Its tokenizer revision is `gemma-4-e4b`'s, so both render the same prompt | Apache 2.0, not gated | no GGUF: the 16.0 GB download, kept in the Hugging Face cache | `gemma-4-e4b-official`: `gemma-4-e4b`'s prompt and settings, on the Transformers backend on MPS; `gemma-4-e4b-official-think`: `gemma-4-e4b-think`'s |
| `gpt-oss-20b`: OpenAI's gpt-oss-20b, converted from the weights OpenAI released: the experts in 4-bit MXFP4, as released; the attention weights, token embeddings and output layer in bf16; and the norms, biases, router and attention sinks in F32. It runs on llama.cpp only: the Transformers backend loads bf16 weights | Apache 2.0, not gated | `gpt-oss-20b-MXFP4.gguf`, 13.8 GB, from a 13.8 GB download | `gpt-oss-20b`: reasoning effort medium, a fixed date, and OpenAI's recommended temperature 1.0 and top_p 1.0 |
| `qwen3-8b`: Qwen3 8B, Alibaba's post-trained model, with a thinking switch that its template reads, `enable_thinking`. With the key unset, thinking is on | Apache 2.0, not gated | `qwen3-8b-bf16.gguf`, converted from the official bf16 weights | `qwen3-8b` on Transformers and `qwen3-8b-llamacpp` on llama.cpp: thinking off, with the model card's settings for thinking off (temperature 0.7, top_p 0.8, top_k 20, min_p 0) written out, since the model's `generation_config.json` holds thinking on's. `qwen3-8b-think` and `qwen3-8b-think-llamacpp`: thinking on, with the model card's settings for it (temperature 0.6, top_p 0.95, top_k 20, min_p 0) and `max_tokens` 4,096 |
| `qwen3-8b-base`: Qwen3 8B Base, pretrained only, not tuned for chat | Apache 2.0, not gated | `qwen3-8b-base-bf16.gguf`, converted from the official bf16 weights | `qwen3-8b-base` on Transformers and `qwen3-8b-base-llamacpp` on llama.cpp: continuation mode, as `olmo-3-7b-base` is, with `max_tokens` 256 and the post-trained model's settings for thinking off, so it samples as `qwen3-8b` does; its own file asks for greedy decoding (`do_sample` false) |

### Memory each model takes

The table below gives the memory each model takes, measured on a 32 GB Mac with Apple silicon at the pinned llama.cpp commit. What it measures depends on the backend:
- On llama.cpp, it's the figure `/settings` shows: the GPU memory llama-server reports for the model, its cache and its compute buffers, at a context of 8,192 tokens.
- On Transformers, it's the memory torch has allocated on the GPU once the model has started, before any reply.

A figure is a recommendation: Clarity refuses no Mac for its memory, and a Transformers start refuses weights larger than Metal recommends for the GPU ([The `device` key](#the-device-key)).

| Model | llama.cpp, at 8,192 tokens | Transformers on MPS, after the start |
|---|---|---|
| `gemma-4-e4b` | 3.3 GB on the GPU, plus about 2.3 GB of input embeddings in host memory; with bge-m3 beside it, about 4.4 GB on the GPU | doesn't run: a GGUF only |
| `gemma-4-e4b-official` | doesn't run: no GGUF | 14.9 GB, for the text model only |
| `gpt-oss-20b` | not measured | doesn't run: its weights aren't bf16 |
| `qwen3-8b` | 16.5 GB | 16.4 GB |
| `qwen3-8b-base` | 16.5 GB | 16.4 GB |
| `olmo-3-7b-think` | 18.1 GB, at its profiles' 16,384 tokens | 14.6 GB |
| `olmo-3-7b-instruct` | not measured | not measured |
| `olmo-3-7b-base` | not measured | not measured |
| `llama-3.1-8b-instruct` | 16.2 GB | 16.1 GB |
| `llama-3.1-8b-base` | not measured | not measured |
| `smollm2-135m-instruct` | not measured | not measured |
| `bge-m3` | not measured alone | doesn't run: meaning search runs it on llama.cpp |

## models.lock

Clarity never edits `models.toml` or `models.lock`. `clarity fetch` writes what it resolved to `local/models.lock` (JSON, not committed). An entry in `local/models.lock` wins over the shipped `models.lock`'s entry of the same name.

### What a fetch records

An entry records the GGUF's paths, size, modification time and sha256, the converter's package versions, and the model's recommended settings. The converter's versions come with the sha256 of the `converter-requirements.txt` its environment was installed from (`converter.requirements_sha256`).

Two routes record more:
- A `safetensors`-route entry has no GGUF. It has `source_dir`, `tokenizer_dir`, the recommended settings and `source_files`. `source_files` lists each file fetch downloaded from `repo`, with its `file` (its path in the repo, never absolute and with no `..` part), `size` and `sha256`.
- A `convert`-route entry has `weight_files`: the `file`, `size` and `sha256` of each weight file Transformers would load from the download, hashed before the converter runs. A download whose weights are a pickle alone, such as bge-m3's, has none, and its entry has no `weight_files`. Its `converter.command` names the folder the converter read, `models/NAME/REVISION`, and `source_dir` names the snapshot in the Hugging Face cache.

### Weight files and the shipped lock

When the shipped `models.lock` has an entry for the model being fetched, with the same route, repo and revision, a fetch checks the download against it:
- On the `safetensors` route, each file it lists must come down with the same sha256, or the fetch stops and records nothing.
- On the `convert` route, each file it lists with a sha256 must come down with the same one. When it hashes every file, the download must load no file it doesn't list. Otherwise the fetch stops, converts nothing and records nothing.

A fetch checks nothing when the model is your own, or when the shipped `models.lock` has no entry for it at the same route, repo and revision. It records the download either way. When a conversion's GGUF has another sha256 than the shipped entry's, though both were converted from the same revision at the same llama.cpp commit, fetch says so in one sentence and still records it.

A model's weight files are the ones Transformers loads: `model.safetensors` when there is one, else the top-level files `model.safetensors.index.json` names. A consolidated copy beside the shards isn't counted. Their size comes from the first of these that has it, else it isn't known:
1. The lock, where it lists them: `weight_files`, or `model.safetensors` in `source_files`. `local/models.lock`'s entry comes first, then the shipped `models.lock`'s.
2. The model's folder on disk (`source_dir`)

One click and `clarity setup --steering` give that size as the weights' download. A hand-broken list stops them, and the refusal names the lock.

### What a start checks

A Transformers start on any device refuses a folder with neither `model.safetensors` nor an index naming files that are there. It loads the tokenizer next, before the model, and refuses a folder whose tokenizer Transformers can't load, quoting Transformers' reason; the model already loaded stays. It also checks that each listed file is there at its size. On a converted model, it also checks that the folder loads no weight file the list doesn't name. A converted model's entry from an earlier fetch, which lists no weight files, is checked against the shipped `models.lock`'s list at the same revision. With neither list, no size is checked.

A llama.cpp start that finds a GGUF's modified time changed hashes the GGUF alone.

### What `clarity verify` checks

Only [`clarity verify`](#clarity-verify) re-hashes the files, so other bytes of the same size aren't caught until then. On a converted model it re-hashes the GGUF and then the weight files, with the shipped hashes at the same revision when the entry has none. It says so when no lock hashes them.

Any of these fails that model after the GGUF's result, and verify goes on to the next:
- A missing weight file
- A hand-broken list of them
- A `source_dir` in a home folder this computer doesn't have

### Earlier files

`earlier` lists the files a fetch kept for replay, oldest first. Each is `{gguf: {path, size, mtime_ns, sha256}}` with the `llama_cpp` and `converter` it was made with. A fetch with the same bytes keeps the list. A broken list stops the entry's use, and stops a fetch, with the same refusal. The shipped `models.lock` never has one. See also [`clarity fetch`](#clarity-fetch) and [`clarity replay`](#clarity-replay).

### Refreshing the shipped lock

The shipped `models.lock` (committed) changes only when the maintainer copies entries into it. `uv run python scripts/refresh_lock.py NAME …` copies each named entry from `local/models.lock`. It refuses these names and entries:
- A name that isn't there or isn't in the shipped `models.toml`
- An entry that `models.toml` no longer pins
- An entry with a path outside Clarity's folder and the home folder

## shortlist.toml

The shipped `shortlist.toml` names the models `/profiles` leads with, in its order, and says what each one is for. It's for display only: no prompt, setting or log record reads it.

Clarity refuses these files, entries and values:
- A missing file, or one with no `[[models]]` table. For a missing one, the error says that a folder made by hand, for `--root`, needs a copy from Clarity's own folder, keeping only the models in its `models.toml`.
- An entry whose model isn't in `models.toml`. The error says to delete it.
- A text value with a line break, a tab, or any other control or format character. Each text value (`family`, `name`, `why`, `checkpoint`, `line` and a string `thinking` default) is one line, so no value can print a line of its own.

A file that can't be read stops every list of profiles with one error: `/profiles`, `/pairs` with no name, the picker, the Steer page and the starting view. A TOML error names the line. A wrong value names its table, by `family` or place, and its entry, by `model` or place.

Each `[[models]]` table is one model. It takes `family` (a short ID, listed once), `name`, `why` (one line on what the model is good for), optional `test = true` for the test model, which is listed after your own models, and `[[models.entries]]` tables. Each entry takes:

| Key | Value |
|---|---|
| `model` | A name in the shipped `models.toml`, listed once in the whole file. Your own models are listed after the shortlisted ones. |
| `checkpoint` | Optional: the checkpoint's name, such as `"Instruct"` or `"Base"`. Entries with the same checkpoint share a heading. Every entry of a model has one, or none does. |
| `line` | Optional: one line on what the checkpoint is. |
| `thinking` | Optional: `{ key = "TEMPLATE_KEY", default = VALUE }`, the chat template's thinking switch and the value the template acts on when the key isn't set (true, false, a number or a string); or `"always"` for a model that reasons before every answer. Leave it out for a model that doesn't think. |
| `ndif_checked` | Optional: a date, such as `2026-12-06`, when NDIF last listed the model as one it serves, loaded or not. On that date, the head of the model's repository was the commit Clarity pins. |

## server.toml

| Key | Value |
|---|---|
| `llama_cpp_dir` | The llama.cpp checkout, relative to the project folder. |
| `llama_cpp_commit` | The commit the checkout must be at. Any other commit stops the server from starting. |
| `startup_timeout_s` | Seconds to wait for the server to become healthy. |
| `[flags]` | llama-server flags by long name, without dashes. `true` passes a bare flag; `false` leaves it out. |

The `[flags]` table holds the chat server's flags. Meaning search's embedder has its own ([The embedder's flags](#the-embedders-flags)). Every flag that affects output must be set explicitly. The shipped `server.toml` sets them all, with comments, and Clarity names any that is missing or has the wrong value.

These values are fixed:
- One slot (`parallel = 1`)
- No prompt cache
- No context shift
- `fit = "off"`

Unless `n-gpu-layers` is 0, Clarity stops if llama.cpp puts the model on the CPU.

### Allowed flags

Only these flags are allowed:
- The ones the shipped `server.toml` sets: `ctx-size`, `n-gpu-layers`, `flash-attn`, `cache-type-k`, `cache-type-v`, `batch-size`, `ubatch-size`, `fit`, `parallel`, `no-context-shift`, `swa-full`, `ctx-checkpoints`, `cache-ram`, `no-cache-idle-slots`, `cache-reuse`, `threads`, `threads-batch`, `log-verbosity`, `no-jinja` and `chat-template`
- `kv-unified` or `no-kv-unified`, exactly one

Clarity refuses any other flag, including another name for an allowed one, so a new flag is added on purpose, with a test. Clarity passes `--model`, `--host`, `--port`, `--no-slots` and `--no-webui` itself, and for a steered profile `--control-vector-scaled` and `--control-vector-layer-range`.

The values follow these rules:
- Clarity refuses `auto` and `-1` as values.
- `kv-unified`, `no-kv-unified` and `no-jinja` must be `true` when set, since `false` would leave the flag out.
- `threads` and `threads-batch` must be positive, since llama-server reads 0 or less as every core.

### `CLARITY_REQUIRE_LLAMA_CPP_DIR`

When the environment variable `CLARITY_REQUIRE_LLAMA_CPP_DIR` is set, Clarity refuses a `server.toml` whose `llama_cpp_dir` resolves, links followed, to any folder but that one. Its value must be an absolute path.

The QA drivers in `scripts/` set it to the checkout's `vendor/llama.cpp`. They check `server.toml`, then start Clarity, which reads the file again and runs the `llama-server` it names. No record logs the variable, since it can stop a start but can't change a reply.

## The library

The documents Clarity searches live in `local/documents/NAME/`, four files each, and a fifth once a meaning search has read it:

| File | Contents |
|---|---|
| `original.pdf`, `original.html` or `original.txt` | The bytes you added. The extension comes from the kind Clarity read, never from the file's name. |
| `text.md` | The text Clarity read from it, as `/attach` reads a file ([What Clarity reads from a file](#what-clarity-reads-from-a-file)); a PDF's pages are joined by a blank line. The parts are cut from it when the file is added; editing it changes nothing. |
| `parts.jsonl` | Its parts, one a line: `ordinal` (from 1), `title` (or null), `text`, `chars` (its range in `text.md`), `page` (the page it starts on, for a PDF; else null), `words` and `sha256` (of its text). |
| `vectors-KEY.f32` | Meaning search's vectors for its parts: one little-endian float32 vector of 1,024 values per part, in part order, with no header. [Meaning search's vectors file](#meaning-searchs-vectors-file) |
| `manifest.json` | `schema` (1), `name`, `added`, `original` (`name`, `kind`, `bytes`, `sha256`), `extractor`, `text` (`sha256`, `bytes`, and `page_starts`, for a PDF), `chunker` (`name`, `version`, `max_words`, `title_chars`), `build_id` (the sha256 of `parts.jsonl`), `parts` and `titled`. |

### Meaning search's vectors file

`vectors-KEY.f32` holds meaning search's vectors for a document's parts. KEY is the sha256 of the build ID, a newline and the embedder's `setup` ([Log records](#log-records)), so a new build, model, library or machine is a new file.

The embedder doesn't start with a `GGML_*` or `LLAMA_*` variable inherited from your environment, or with a llama.cpp checkout that has uncommitted changes. Either can change a vector without changing the setup. The refusal names the variables, or says the checkout has uncommitted changes.

A model file written in place while the embedder runs (a `cp` over it) changes the bytes its vectors come from. Before and after each vector, Clarity checks the file's size and modified time against its start's. A change stops the embedder and fails that search, saying the file changed. The next search checks the file before it starts the embedder again.

Clarity builds the file the first time a meaning search needs it. It builds it again when the file is missing, or when it doesn't read for one of these reasons:
- It's a link.
- It's the wrong size.
- It holds a value that isn't finite.
- It holds a vector whose length isn't 1.

Writing one deletes the folder's other `vectors-*` files.

### Document names

A document's name is 1 to 64 characters: `a` to `z`, `0` to `9`, `-` and `_`, starting with a letter or a digit. Clarity refuses `none` and the names Windows reserves (`con`, `prn`, `aux`, `nul`, `com1` to `com9`, `lpt1` to `lpt9`).

The default is the file's name, changed in these ways:
- Its extension is dropped.
- Its accents are dropped: `été.md` is `ete`.
- It's lowercased.
- Other characters become `-`.
- It starts from its first letter or digit.

When none is left, as with a name in another script, you give one.

### Adding and replacing a document

- A document is built in a temporary folder beside its own and renamed into place, so a crash leaves no half document. The next add of that name removes the temporary folder a crash left.
- Adding under an existing name replaces that document, and Clarity says so before and after. Replacing deletes only the files Clarity wrote, and keeps anything else in the folder.
- If the new folder can't be renamed into place, the old one is put back whole. If the old folder's leftovers can't be moved across, Clarity names the hidden folder they're in.
- Clarity refuses a file whose `parts.jsonl` would pass 256 MB, four times the largest file Clarity reads, since a search reads it whole.
- Nothing is written when a file is refused.

### A document's state

A document is `ready`, `missing` (its folder is gone) or `unreadable`.

Because each search reads `parts.jsonl` whole and hashes it against the manifest's `build_id`, Clarity refuses a `parts.jsonl` that isn't the file it built. The way out is to add the file again.

A document is also unreadable when it has any of these faults:
- A manifest or `parts.jsonl` Clarity didn't write
- A folder or file that's a link (or a Windows junction), which Clarity never follows: replacing through it could delete files elsewhere, and reading through it could send them to the model.
- A file that isn't a regular one, such as a FIFO

The library's own folder, `local/documents/`, may be a link, to keep it on another disk, say. That one is followed.

### Parts, version 1

`text.md` is split at blank lines into paragraphs. A blank line inside a fenced code block doesn't split it.

A line of one to six `#`, a space and text is a heading. That holds outside a fenced code block (between ` ``` ` lines), and except in a code file: a text file whose name ends in a common code extension, such as `.py` or `.js`.

A heading starts a part. Its text, up to 120 characters, titles the parts under it until the next heading. The heading line stays in the part's text.

Paragraphs under one title are packed into a part of up to 250 words. A longer paragraph is split at sentence ends, and a longer sentence at word boundaries.

Parts don't overlap, and what lies between them is only whitespace, so they rebuild `text.md`. A part holding `</part>` or `</document>` is sent as it is.

## Word search

Search finds the parts of the chat's documents that share words with your message. Version 1 of the rules:

- **The words (word rule 1):** your message, its accents composed (Unicode NFC, so a decomposed accent that has a composed form stays in its word, as FTS5 reads it; a combining mark with no composed form, such as U+0302 on `x`, splits the word, while FTS5 keeps it whole), split into runs of letters and digits (so `_` and punctuation split words), lowercased. One-character words, the common words below, and repeats are dropped; the turn records the words searched for and the words dropped.
- **The query:** each word quoted, joined with `OR`, in SQLite's FTS5 with the `porter unicode61` tokenizer, which matches a word's stem (`singing` matches `sings`). A part matches if it shares any one of the words.
- **The order:** FTS5's `bm25`, with the title weighted 2 and the text 1, rounded to six places. A part's text holds its heading line, so a word in its title is counted in both columns. It counts as 3 occurrences, where a word only in the text counts 1. Ties go by the document's name, then the part's number. A word found in more than half the parts scores almost nothing, so those parts tie. Each match records the words it matched in its title and in its text, as FTS5 matched them.
- **The same result** comes from the same text, the same build and the same SQLite version.
- **Contractions:** a contraction splits into its parts (`don't` into `don` and `t`), so the parts that carry no subject are common words too. The cost: `won` and `re` are never searched for, as in "who won?" or "re: the budget". The turn lists them among the words dropped.

**Common words, version 1** (182): a, about, above, after, again, against, all, also, am, an, and, any, are, aren, as, at, be, because, been, before, being, below, between, both, but, by, can, cannot, could, couldn, did, didn, do, does, doesn, doing, don, done, down, during, each, either, else, ever, every, few, for, from, further, get, gets, got, had, hadn, has, hasn, have, haven, having, he, hello, her, here, hers, herself, hi, him, himself, his, how, i, if, in, into, is, isn, it, its, itself, just, let, lets, like, ll, many, may, me, might, mightn, more, most, much, must, mustn, my, myself, needn, no, nor, not, now, of, off, ok, okay, on, once, only, or, other, our, ours, ourselves, out, over, own, please, re, really, same, say, says, shall, shan, she, should, shouldn, so, some, such, tell, than, thank, thanks, that, the, their, theirs, them, themselves, then, there, these, they, this, those, through, to, too, under, until, up, us, ve, very, was, wasn, we, well, were, weren, what, when, where, which, while, who, whom, whose, why, will, with, won, would, wouldn, yes, yet, you, your, yours, yourself, yourselves.

## Meaning search

Search by meaning finds the parts of the chat's documents closest in meaning to your message, with bge-m3 on a second llama-server, the embedder. Version 1 of the rules:

- **The input (input rule 1):** a part's input is its title, a blank line, then its text; the text alone when it has no title. The message's input is the message as you typed it.
- **The tokens:** bge-m3's own tokenizer, at the revision in `models.toml`, with `<s>` and `</s>` around the IDs. Clarity sends the IDs, one input per request. An input past 8,192 tokens is refused, never cut.
- **The checks:** each reply must hold one vector of 1,024 finite values whose length is within 1e-3 of 1, and count the tokens sent. At start, the server must report one slot and a context of 8,192, and its weights must be on the GPU. Any failure refuses the search, and the next search starts the embedder again.
- **The order:** similarity is the dot product of the two vectors, from -1 to 1. It gives the same bits for the same vectors on every 64-bit system with IEEE 754 double arithmetic, round-half-even and no extended-precision addition (x86-64 with SSE2 and arm64, the platforms CI checks the golden order on). Parts at or above `min_similarity` match, highest first. Ties go by the document's name, then the part's number.
- **The same result** comes from the same message, documents and setup on one machine, OS and build.

### The embedder's flags

The embedder's flags are constants in `src/clarity_chat/documents/embedder.py`, not in `server.toml`, so a change to the chat server's flags never changes a vector. Each searched message logs them in `found.engine.flags`.

| Flag | Value | Why |
|---|---|---|
| `embedding` | on | Serves `/v1/embeddings`. |
| `pooling` | `cls` | bge-m3's pooling. |
| `embd-normalize` | 2 | L2 length 1, as bge-m3's own code gives. |
| `parallel` | 1 | One slot: each input is evaluated alone. |
| `no-kv-unified` | on | One cache per slot. |
| `ctx-size`, `batch-size`, `ubatch-size` | 8,192 | bge-m3 reads 8,192 tokens, and its attention needs the whole input in one ubatch. |
| `n-gpu-layers` | `all` | Every layer on the GPU. |
| `flash-attn` | `on` | No full attention matrix at 8,192 tokens. |
| `cache-type-k`, `cache-type-v` | `f16` | |
| `cache-ram`, `cache-reuse`, `ctx-checkpoints` | 0 | No prompt cache. |
| `no-cache-idle-slots`, `no-context-shift` | on | |
| `fit` | `off` | Layers never move to the CPU on a tight machine. |
| `threads`, `threads-batch` | 4 | |
| `log-verbosity` | 4 | The placement check reads lines logged at level 4. |
| `no-jinja`, `chat-template` | on, `chatml` | The server never parses the model's own template; the embedder uses none. |

The embedder writes its own output to `server-ID.log`, as the chat server does ([Files Clarity writes](#files-clarity-writes)). At verbosity 4 it holds no token text.

## Files Clarity writes

| Path | Contents |
|---|---|
| `local/models.lock` | What `fetch` resolved for each model, with the sizes of a `convert`-route model's weight files, the earlier files it kept, and the new time `verify` records, or a start that finds the file's time changed and its bytes the same. Not committed. [models.lock](#modelslock) |
| `models/NAME/` | A converted model's GGUF, plus `convert.log` and the converter's package versions, and the earlier GGUFs a fetch kept, each the file's name with the first 12 characters of its sha256 before `.gguf`, which you can delete. A downloaded GGUF stays in the Hugging Face cache instead. |
| `models/.converter/` | The converter's Python environment, made from `src/clarity_chat/converter-requirements.txt` with every file's hash checked. Made again when that file or the commands that make it change, or when its Python is gone; safe to delete. |
| `logs/CONVERSATION_ID.jsonl` | One chat conversation, one record per line. The ID is the start time and a random suffix, such as `20261108-142530-a1b2c3`. |
| `server-ID.log` | One llama-server's own output, the chat server's or meaning search's embedder's, next to the log it serves: in `logs/` for a chat, in `runs/RUN_ID/` for a batch run. |
| `runs/RUN_ID/calls.jsonl` | Every call of a batch run, after a first `run` record. |
| `runs/RUN_ID/blind.md` | Openings and shuffled, labelled replies (a thinking model's answers), for raters. Written only if the whole run succeeds. |
| `runs/RUN_ID/key.json` | Which label is which profile, strength (with `--scales`), seed and call, and the shuffle seed. |
| `logs/exports/ID.jsonl` | A conversation exported for a notebook (`clarity export`, `/export`), named by its log file, so a copied log's export doesn't replace the original's. `clarity chats` doesn't list it. [Export](#export) |
| `logs/exports/ID.eval` | A conversation exported for Inspect (`clarity export ID --format inspect`, `/export inspect`), named by its log file. Readable only by you on Linux and macOS (mode 0600). [Export for Inspect](#export-for-inspect) |
| `runs/RUN_ID/inspect/N-PROFILE.eval` | A finished batch run exported for Inspect (`clarity export runs/RUN_ID --format inspect`), one log per profile (and strength, with `--scales`), N its place in the run's `--profiles`. Readable only by you on Linux and macOS (mode 0600). Nothing else in the folder is touched. [Export for Inspect](#export-for-inspect) |
| `local/pairs/NAME.toml` | A pairs file `/pairs save NAME` wrote, exactly as sent ([The pairs file](#the-pairs-file)). Readable only by you on Linux and macOS (mode 0600). A second save with the same name replaces it, through a temporary file, so an interrupted save leaves the old file whole. |
| `local/vectors/NAME.gguf` | A steering vector `clarity vector make` wrote ([Making a vector](#making-a-vector)). NAME is the pairs file's name without its extension, a hyphen, and the profile's name. Never replaced: a second make with the same names is refused. |
| `local/vectors/NAME.json` | The vector's record: the pairs file, every prompt as the model read it, the numbers the readout printed, and what a log records about the model and the machine. Readable only by you on Linux and macOS (mode 0600). |
| `local/profiles/NAME-TARGET.toml` | A steered copy of the profile TARGET that one click (`/steer`) wrote: TARGET's file with its description replaced, `steering_scale` added to its `[settings]` and a `[steering]` table added for the vector. [Steered copies of a profile](#steered-copies-of-a-profile) |
| `local/vectors/STEM.held-out.json` | The record of `/track`'s try of the vector `STEM.gguf` on new messages ([Tried on new messages](#tried-on-new-messages)). Readable only by you on Linux and macOS (mode 0600). A second try replaces it, through a temporary file. |
| `local/profiles/NAME-TARGET-tracked.toml` | A tracked copy of the profile TARGET that `/track` wrote: TARGET's file with its description replaced and a `[[track]]` table added for the vector. A steered TARGET already named `NAME-…` gets `TARGET-steered-tracked.toml`. Written as a steered copy is, and never replaced. [Steered copies of a profile](#steered-copies-of-a-profile) |
| `local/models.lock.lock` | Locked while a fetch, `verify` or a start writes `local/models.lock`, so two writes at once keep both records. Empty. |
| `local/clarity.lock` | Locked while `chat`, `ui`, `run`, `replay`, `vector make` or `setup` runs, so only one of them runs in a project at a time. Empty. [The project lock](#the-project-lock) |
| `local/clarity.json` | Who holds the lock: process ID, command and start time, and the running llama-server's port, process ID and key (`server`), and meaning search's embedder's (`embedder`). [The project lock](#the-project-lock) |
| `local/documents/NAME/` | A document Clarity searches ([The library](#the-library)). |
| `local/clarity-open.html` | The private page that opens `clarity ui`'s link, with that start's secret. Readable only by you on Linux and macOS (mode 0600). Deleted when the page it opened connects, and when Clarity stops; Enter in Clarity's terminal writes it again. |

`logs/`, `runs/`, `models/` and `local/` are gitignored. Logs are append-only: a line is never rewritten. Clarity creates the files in `logs/` and `runs/` readable only by you on Linux and macOS (mode 0600); on Windows they get your folder's permissions. Files from before v0.2.1 keep the mode they had.

### Steered copies of a profile

A steered copy has the normal file mode, since it holds no pair. Clarity writes it through no link and never replaces it: it refuses a name already in `profiles/` or `local/profiles/`. A tracked copy is written the same way. Before writing either, Clarity loads the copy back and checks that it differs from TARGET only by what was added.

[`/keep steering_scale`](#keep-command) changes one number in it, or in any steered profile in `local/profiles/`: the number on its `steering_scale` line. Every other byte and the file's mode are kept. Clarity refuses a read-only file.

### The project lock

`local/clarity.lock` is locked while `chat`, `ui`, `run`, `replay`, `vector make` or `setup` runs, so only one of them runs in a project at a time. `local/clarity.json` says who holds it.

`local/clarity.json` is readable only by you on Linux and macOS (mode 0600). On Windows it gets your folder's permissions. It's removed on a normal exit. One left behind means Clarity didn't exit normally, and the next start uses it to stop that server or embedder. If that file can't be read, the next start says so and stops nothing.

## Log records

Each line is one JSON record with `schema_version` (currently 1), `type` and `time` (UTC). Every record except `run` and `torn_line` also has `conversation_id`. Readers should ignore keys they don't know.

| `type` | When it's written |
|---|---|
| `conversation` | At the start of each conversation. [The `conversation` record](#the-conversation-record) |
| `server_start` | Once per server per log file, before its first call. [The `server_start` record](#the-server_start-record) |
| `turn` | For each message and reply. [The `turn` record](#the-turn-record) |
| `search` | For each `/search NAME …` or `/search none` that succeeds. [The `search` record](#the-search-record) |
| `settings` | For each `/set`. [The `settings` record](#the-settings-record) |
| `resume` | For each `/resume` or `--resume`. [The `resume` record](#the-resume-record) |
| `title` | For each `/title`. [The `title` record](#the-title-record) |
| `call` | For every call, including failed and cancelled ones. [The `call` record](#the-call-record) |
| `head` | When the current turn moves other than to a new reply: `/undo`, `/switch`, or a call that failed or was cancelled before any reply. [The `head` record](#the-head-record) |
| `mark`, `unmark`, `note` | For `/mark`, `/unmark`, `/note`, `clarity mark` and `clarity note`. [The `mark`, `unmark` and `note` records](#the-mark-unmark-and-note-records) |
| `replay` | For every replay. [The `replay` record](#the-replay-record) |
| `torn_line` | Before the first record written after a line that was cut off (a crash or a full disk mid-write). [The `torn_line` record](#the-torn_line-record) |
| `run` | First line of a batch run's `calls.jsonl`. [The `run` record](#the-run-record) |

### The `conversation` record

Written at the start of each conversation. It has these main fields:
- `profile`: name, path, full TOML text and every file it read
- `settings`
- `model`
- `client`: commit and dirty flag
- `machine`
- `warnings`: shown at the start and on resume. A warning says one of these things:
  - The GGUF's modified time changed and its bytes still match, so the new time was recorded.
  - A `template_kwargs` key the template never reads
  - A `template_date` on a chat template that writes no date
- `ctx_size`: value and origin, `profile` or `server.toml`
- `template_date`: the date the chat template is given, `"today"` as the chat took it. Absent when the profile has none.
- `earlier_reasoning`: on a thinking model in chat mode, what its chat template does with an earlier reply's reasoning in a plain chat. It's `"dropped"`, `"kept"`, or `{"unknown": reason}` when the template refuses the made-up messages Clarity tries it with. See [Earlier reasoning](design.md#earlier-reasoning).
- `label_set`: the profile's [label set](#label-sets) as read when the chat started, or null

### The `server_start` record

Written once per server per log file, before its first call. On both backends it has `server_id`, `warnings` and `machine`.

On llama.cpp, it has these other main fields:
- `argv` and `flags`
- `steering`: the vector the server was started with, as `file`, `sha256`, `scale` and `layers`, or null. A start before v0.4.7 has none, and wasn't steered.
- `api_key`: always "random per start; value not logged"
- `env_removed` and `env_llama_ggml_kept`
- `llama_cpp`: commit, dirty
- `build_info` and `placement`
- `model_file`: `eog_tokens`, the tokens that end a reply, read from llama-server's startup log, or null if the log has no such line. Also `suppress_tokens`, the token IDs the model file bans from every reply, `[]` for none, read from the same log. A log before v0.4.0 doesn't record it.
- `memory`, per GPU: `limit_mib`, and the model, context cache and compute buffers on it. `limit_mib` is Metal's recommended maximum working-set size on a Mac. On other GPUs, it's the memory llama.cpp reported free when the model loaded.
- `graph_splits`: how many pieces llama.cpp cut the compute graph into, for the prompt and the reply. Null if the log has no reservation while the model loads.
- `props` and `startup_output`
- `n_ctx_train`: the context size the model was trained on, from llama-server's `/v1/models`. When the answer doesn't give it as a whole number above 0, it's null and a warning says why. Older logs have none.

On Transformers, it has these other main fields, and similar ones:
- `device`, `dtype`, `attn_implementation`, `torch` and `transformers`
- `eos_token_id`
- `eos_token_id_from`: `generation_config.json`, or `tokenizer (generation_config.json has none)`
- `weights_not_loaded`: the checkpoint's tensors the model doesn't use and didn't load, sorted, with Gemma 4's audio and vision towers each named once by its prefix, such as `model.audio_tower`. `[]` for none. A start before v0.4.7 has none.

### The `turn` record

Written for each message and reply. It has these main fields:
- `turn_id`, `parent_id` and `role`
- `origin`: `user`, `model` or `edit`
- `text`: as you wrote it
- `call_id`
- `regen_of` or `edit_of`, for branches
- `continues`: on a reply `/continue` made, the ID of the reply it edited. Resume refuses one that isn't another reply to the same message.

On a model with a thinking format, a reply's `text` is its answer alone, and `reasoning` holds its reasoning. Several reasoning messages are joined by a blank line. On `think_tags`, the reasoning on either side of a stray tag is one block, joined with nothing between. A reply with no reasoning has no `reasoning` key, and no turn before v0.5.0 has one. Resume and both exports refuse a log that has `reasoning` anywhere else, or whose `reasoning` isn't text.

#### Attachment fields

A message with attachments also has these fields:
- `attachments`
- `framing`: the framing line, sent only when the block holds something. `""` for none.
- `framing_origin`: `default` (no `framing` key: none) or `profile`. A message logged with `default` before v0.5.4 holds the line Clarity then put before documents in `framing`.
- `placement`: `start` or `end`, the profile's

Each attachment has these fields:
- `name`: never a path
- `kind`: `text`, `html` or `pdf`
- `bytes`
- `sha256`: of the file's bytes
- `extractor`: its `name` and `version`. For a PDF, also pypdf's `mode` and whether it was `encrypted`. For HTML, `python`, the Python version whose `html.parser` read it. For text, `bom_removed`.
- `unit`: `page` or `line`
- `total`
- `how`: `whole` or `excerpt`
- `range`
- `marker`: the marker line as sent, or null
- `text`: exactly the text inserted
- `extracted_sha256`: of the whole extracted text, so it differs from `text`'s for an excerpt
- `empty_units`, `control_tokens` and `has_closing_tag`
- `tokens`: its cost as counted when it was attached. The first one's includes the framing line then in use, and each includes the blank line that joins it to the next text, which Details' rows don't cover. A later `/framing`, or an edit's `--drop`, doesn't recount them, so they needn't add up to what the message sent. Details shows what each span of the prompt holds.

A resume brings back an unanswered message's attachments as waiting ones, including any you removed before quitting.

#### Found parts

A message that was searched also has `attachments` (an empty list when it had none), `framing`, `framing_origin`, `placement` (`start` or `end`) and `found`. A message refused before its search, for a document that's missing or unreadable, has no `found`. With no attachments, it has none of the block fields either.

On a word search, `found` holds these fields:
- `method`: `words`
- `searched_for`: the message's text
- `words` and `ignored` ([Word search](#word-search))
- `documents`: each `name`, `build_id`, `original_sha256`
- `engine`: `name`, `sqlite` (the SQLite version), `tokenizer`, `weights`, `word_rule`, `common_words`, `query`
- `considered`: 8
- `budget` and `budget_origin`: `default`, `profile` or `chat`
- `parts`: what was added, in the block's order. Each has `id`, `document`, `ordinal`, `title`, `page`, `text`, `sha256`, `rank`, `score`, `title_words`, `words` and `tokens`, its cost as it went in.
- `left_out`: every other match up to 50, each with `id`, `rank`, `score` and `why`: `budget`, `already in the chat` or `not considered`
- `matched`: all matches
- `tokens`: everything search added, the framing line and wrappers included when search put them there, and the blank lines that join them to each other and to your message. Details' rows cover the framing line and each part, not those blank lines.

`words: []` is nothing to search for. Words with `matched: 0` is nothing matched.

A message searched by meaning has `method` `meaning`, no `words` or `ignored`, and no `title_words` or `words` in its parts. Each part's `score` is its similarity: higher is closer, where for a word search's bm25 lower is closer. It also has these fields:
- `documents`, with each one's `vectors_sha256`: the vectors file as searched
- `engine`: `name`, `model`, `gguf_sha256`, `tokenizer_repo`, `tokenizer_revision`, `tokenizers`, `llama_cpp`, `flags`, `input_rule`, `device`, `machine` (`os`, `build`, `chip`) and `setup`. A reader checks `setup`: it's the sha256 of the others as UTF-8 JSON with sorted keys and no spaces (Python's `json.dumps(…, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`).
- `query`: `tokens` and `sha256`, the hash of the message's vector as its 4,096 little-endian bytes
- `min_similarity` and `min_similarity_origin`: `default`, `profile` or `chat`

### The `search` record

Written for each `/search NAME …` or `/search none` that succeeds. Its `documents` field holds the whole list after the change.

A resume searches the last one's list, each name checked by the library's rule. A log without one searches the profile's list.

Development builds of v0.3.2 also wrote a `framing` record (`/framing`, cut before the release). Resume and export refuse a log that holds one, as a log Clarity can't read.

### The `settings` record

Written for each `/set` that takes effect. A refused one writes none. It has these fields:
- `name`
- `value`: null means back to the profile's, or to a search key's, `ctx_size`'s or `label_set`'s base.
- `chat_settings`: every value set in this chat so far, search keys, `ctx_size` and `label_set` included

A record whose `name` is `label_set` also has `label_set`: the [label set](#label-sets) now in force, or null. Other records don't.

### The `resume` record

Written for each `/resume` or `--resume`. It has these fields:
- `head`: where it continues
- `head_guessed`: a v0.1.0 log that no later Clarity has moved the head in since resuming
- `warnings`: as in [the `conversation` record](#the-conversation-record)
- `unanswered`: your last message, if its call failed or was cut off
- `ctx_size`
- `profile_file`: `same`, `changed` or `missing` today, or `outside the project folder`, which isn't read
- `model_entry`: how the model's `models.toml` entry differs from the logged one
- `settings_differ_today`: each with its `logged` and `today` value. `logged` is null for a setting the log doesn't have, which then comes from the logged profile resolved today.
- `chat_settings`: restored `/set` values
- `compared_with_call`, `differences` and `not_recorded`: as in [the `replay` record](#the-replay-record)
- `date_not_logged`: true for a chat on a template that writes the date, logged before Clarity pinned it. Such a chat reads, replays and exports, but takes no new message. Absent otherwise.
- `default_framing_logged`: true when a logged message holds the framing line Clarity put before documents by default before v0.5.4. Those messages keep it; a new message goes without, and resume says so. Absent otherwise.
- `render`: the current reply's call ID and whether its prompt renders to the same token IDs today (`n_ids` and `first_different_token` if not). Null if there's no reply yet or the date wasn't logged.
- `label_set_file`: the [label set](#label-sets) in force against the file's set of that name today. It's `same`, `changed` (its labels, definitions or their order), `missing` (no file, or no set of that name) or `unreadable`, or null with no set.

### The `title` record

Written for each `/title`. It holds `title`. The latest one is the conversation's title.

### The `call` record

Written for every call, including failed and cancelled ones. A call refused because the model's file changed under its server writes none: nothing was sent. Its fields fall into the groups below.

#### A call's place

- `call_id`
- `parent_id`: your message's turn
- `regen_of`: for a `/regen`
- `run`: in a batch run, the run ID and opening

#### A call's inputs

- `profile`
- `settings`: each with its origin
- `seed_drawn`
- `recommended`: with `use_recommended`, the model's values the settings came from. A resumed conversation keeps the logged ones, so it needs the lock's recommended values only for a setting its log lacks that a model can recommend (`temperature`, `top_k`, `top_p`, `min_p` and `repeat_penalty`), or when it made no call to log them.
- `model`: the entry in `models.toml` or `local/models.toml`, plus the GGUF's sha256 and path as `gguf_sha256` and `gguf_path`, which a `safetensors`-route model has none of. It also has `converted_with`: the lock entry's `llama_cpp` and its `converter` record without `packages`. That record holds `requirements_sha256` for a model converted by v0.4.6 or later.
- `template`: repo, commit, kwargs and sha256, and `date`, the date the template wrote, only when it wrote one
- `libraries`: the `transformers`, `tokenizers` and `jinja2` versions
- `client`, `n_ctx` and `stop`

#### A call's backend

`backend`, with its name and server ID. llama.cpp adds `build_info` and `llama_cpp_commit`. Transformers adds `device`, `dtype`, `attn_implementation`, `torch` and `transformers`.

#### A call's prompt

- `prompt_text` and `prompt_ids`
- `n_prompt_client`
- `bos`: whether BOS was prepended and why. Its `mode` is the profile's: `chat`, `text` or `continuation`.
- `special_tokens_in_content`: where any control-token or one-token think-tag text was found. An entry for a message with attachments also has `attachments`, each with its `index`, `name` and `tokens`, when the text is in one.

#### A call's message spans

`message_spans` is a list that covers every prompt token in order, or `{"unavailable": REASON}`. Calls logged before v0.2.1 have none. Each entry has `chars` (in `prompt_text`) and `tokens` (in `prompt_ids`), both half-open `[start, end)`, and one of these `kind`s:
- `message`: with `role`, and `turn_id` for a conversation turn or `source` (`system` or `priming N`) for the profile's own. Text and continuation mode's priming is one block with `source: "priming"` and no `role`, since it holds lines from both speakers. In continuation mode a model part's span has `as_written`, below.
- `template`: text the chat template wrote: role headers, end tokens, default system messages, dates, empty thinking blocks
- `profile`: text mode's header, names and line ends
- `bos`: a prepended BOS, with no characters
- `prefill`: the `prefill` setting's text, last. The span before it has `edge_token: "end"` when its last token runs into the prefill, so the prefill's tokens start after that token.

`trimmed: true` means the template dropped the message's edge whitespace, so the span holds the stripped text. `edge_token: "end"` means the span's last token runs into the next span. An empty message has a zero-length span.

In continuation mode the document is tokenized again for each call, so the model's earlier text can come back as other tokens than the ones it wrote. A model part's span has `as_written`, which compares its tokens in this prompt with the `output_ids` of the call that wrote it:
- `yes`: the same IDs, and no token shared with a neighbouring part.
- `end token`: the same but for the model's final end token. That call stopped on its end token, which isn't text, so it's never in the document.
- `stop string`: that call was cut at a stop string, and the part's tokens match the model's up to the cut.
- `incomplete`: that call's IDs were incomplete (`incomplete_output_ids`), so there's nothing to compare.
- `retokenized`: anything else. The model wrote another split of the same text, a token at the part's edge joined a neighbour's text, or the model wrote a control token that its text doesn't hold.

A message sent with attachments or found parts also has `added`. Each of its entries has its own `chars` and `tokens` (and `edge_token`), by the same rules. They come in prompt order:
1. `{"what": "framing"}`, when there is a framing line
2. `{"what": "attachment", "index": I}` for each document's block
3. `{"what": "part", "index": I}` for each found part's block

#### A call's request and response

`request` (what was sent, except the prompt IDs, which are in `prompt_ids`), `backend_settings`, `not_applied`, `generation_settings`, `response`, `timings`, `tokens_evaluated` and `tokens_predicted`.

#### A call's output

- `output_text` and `output_ids`
- `stop_type`: `eos`, `word`, `limit`, `cancelled` or `none`
- `cancelled_during`: `prompt` or `reply`, for a cancelled call
- `stopping_word`
- `turn_id`

`output_ids` are every token the reply generated. They end with the end token only when the reply ended on one (`stop_type` `eos`), and with a stop string's tokens when a stop string ended it (`word`). A reply that reached the token limit or was cancelled has no end token.

`output_text` leaves out the stop string. It's the backend's text, reasoning included:
- On llama.cpp it holds the markers the server writes as text: gpt-oss's `<|start|>`, `<|channel|>`, `<|message|>` and `<|end|>`, and Gemma 4's `<|channel>` and `<channel|>`, but no end token. By llama.cpp's code the server writes gpt-oss's `<|constrain|>` as text too, though no reply has shown one yet.
- On Transformers it holds none: it decodes without special tokens.

#### A call's prefill parts

A prefilled call has `prefill_parts`: the prefill's parts as the reply's split reads them, in order. Each has `kind` (`marker`, `reasoning`, `answer` or `other`), `chars`, a half-open range in the prefill's characters, and `text`. On a model with no thinking format, and in text mode, the prefill is one `answer` part. A call with no prefill has no field, and neither does a failed call. Resume refuses a prefilled reply's call without it.

The split reads the prefill's tokens alone and then the reply's, in one pass. In the prompt, the prefill's first token can join the text before it ([`message_spans`](#a-calls-inputs) marks that with `edge_token`). The split doesn't use the prompt's tokens.

#### A call's thinking fields

On a model with a thinking format, a call has `thinking_format` and `output_spans`. A call on another model, in text mode, or before v0.5.0 has neither field. A text-mode reply continues the document, so it stays whole, and `control_tokens_in_output` flags any marker in it.

`thinking_format` takes one of these values:
- `harmony`, gpt-oss's: when the tokenizer has `<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>` and `<|return|>` as special tokens
- `gemma4`, Gemma 4's: when it has `<|channel>` and `<channel|>`
- `think_tags`: when it has neither set, doesn't mark `<think>` or `</think>` special, and either each tag is one token, as on Qwen3, or the text after the prompt's last message leaves a `<think>` open, as on OLMo 3 Think

`output_spans` is a list that covers every output ID in order. Each entry has `kind` (`marker`, `reasoning`, `answer` or `other`), `tokens` (half-open, in `output_ids`) and `text`:
- A marker's text is its IDs decoded with special tokens shown.
- The other kinds' text is the backend's. On Transformers, which sends no text per ID, it's the IDs decoded without special tokens.
- `other` is what the format's rule can't place, such as a tool call. It goes in neither the turn nor a later prompt.

Gemma 4 is split with thinking off too, so a thought block the model opens on its own isn't taken for the answer.

On `think_tags`, the reply is cut in its text, at the tags:
- A reply starts in reasoning when its prompt left a `<think>` open.
- A `<think>` at its very start opens reasoning, and the first `</think>` ends it.
- A marker is a tag with the newlines after it. Its text is that alone.
- A token that holds part of a tag, such as OLMo 3's `>\n\n`, is in the marker's `tokens`, and its other characters are in the neighbouring span's `text`. That means a span's text can hold a character from a token on its edge.
- A tag token's text is the tag, whatever the backend sent for it.
- A `</think>` outside reasoning, or a `<think>` after the reply's start, is `other`.

A think-tags reply's end token is a marker when it's the tokenizer's EOS token, `<|im_end|>` or `<|endoftext|>`, as on Qwen3 and OLMo 3. On a model of your own that ends its turn with another token, such as `<end_of_turn>`, that token is `other`, and a reply that ends at it is flagged `unplaced_output`. A special token in the reply, such as the end token, is decoded with special tokens shown, in a marker or in `other`.

#### A call's probabilities

`logprobs` is there with the `logprobs` setting on. It holds these fields:
- `view`: `raw logits, before any sampler`
- `n`
- `tokens`, one per output token: `id`, `logprob` (natural log) and `top`, the `n` likeliest tokens as `[id, logprob]` pairs, likeliest first

On llama.cpp, the numbers are recorded as llama-server sent them, as float32 values. A `logprob` of about -3.4e38 is float32's lowest number: llama-server sends it when the probability is too small for float32 to hold. Transformers records a finite number for the same token. Each token's entry is read by its ID, so a token llama-server holds back while it checks for a stop string gets its own numbers. A token that ends partway through a character is never sent, its entry included, so a call flagged `incomplete_output_ids` has entries for the IDs that arrived only. If an entry is missing, belongs to another token, has the wrong number of alternatives, or holds an ID or a log-probability out of range (an ID below 0 or past 32 bits, a log-probability above 0 or not a finite number), `checks.logprobs` fails, and `logprobs` is `{"unavailable": REASON}`. The reply is kept.

On llama.cpp, a cancelled call keeps the probabilities of the tokens that arrived, and `checks.logprobs` covers them. One cancelled while its prompt was read has `tokens` empty. On Transformers, a cancelled call has `{"unavailable": "cancelled"}` instead: Clarity can't get the scores from a reply it stops part way. A replay of a call with probabilities records them too.

#### A call's steering

`request.steering` holds `file`, `sha256`, `scale` and `layers` for a steered call, or null. A call logged before v0.2.2, or on llama.cpp before v0.4.7, has no `steering` key, which means it wasn't steered.

The two backends differ:
- On llama.cpp, `request.steering` is logged with the request and never sent: the server takes the vector in its start-up flags. A steered llama.cpp call adds `checks.steering_start`: `ok`, and `server_id`, the server whose start was checked.
- On Transformers, a steered call that finished adds `checks.steering`: `ok`; `model_passes`, how many forward passes the model ran; and `forward_passes`, how many times each steered block ran (block number to count). It's ok when every block ran once in every pass and there was at least one pass per reply token. On MPS, a reply that ends before `max_tokens` has one pass more than its tokens: Transformers runs it and then undoes it.

A cancelled call has no steering check, since a cancel can land mid-pass.

#### What the vector was made on

`vector_made_on` is on a steered call only, outside `request`. When the record `clarity vector make` wrote beside the vector (its name with `.json`) has the vector's sha256 in `vector.sha256`, it holds these fields:
- `record`: that file's path
- `model` and `backend`: the maker's model entry and backend, from the record's `backend`

Otherwise it's `{"unknown": reason}`, for one of these reasons:
- No record, as for a vector another tool made
- A record for another vector
- A record Clarity doesn't read: a link out of the project folder, not a regular file, over 64 MB, not JSON, or without those fields

The call goes ahead either way. A call before v0.5.0 has none. Replay neither compares nor copies it.

#### A call's tracking

A call on a profile with [`[[track]]` tables](#the-track-tables) logs each table in `request.track`, in order: `file`, `sha256`, `layers`, and `held_out`, as `/settings` gives it. It logs what it read in `track`, a list in the same order. Each entry is `{"values": {B: [...]}}`: for each block B, one value per reply token. A value is the block's output at the last position, dotted with the vector at length 1. Value 0 is read at the prompt's last token, and chose the reply's first token. A prefilled call's prompt ends with the prefill, so value 0 is read at the prefill's last token. A model can read NaN or infinity, on a float16 overflow, say; JSON has no such number, so the value is logged by the name Python's `json` gives it, as text: `"NaN"`, `"Infinity"` or `"-Infinity"`. `checks.track` says each block was read once a pass ([What each check records](#what-each-check-records)).

A cancelled call has `{"unavailable": "cancelled"}` in `track` instead, and no check: a cancel can land mid-pass. A failed call has its tables in `request.track` and no `track`. A call that tracked nothing has neither field, and so has one stopped while its prompt was built, since it was never sent.

`/resume` and export refuse a log whose tracking isn't one Clarity writes: "call CALL_ID's track isn't one Clarity writes". Clarity never logs one file in two tables, and every value it writes there is a finite float, a whole number of at most 2^53 in size, which a float holds exactly, or one of those three names.

#### A call's checks

`checks`, `flags`, `warnings`, and `error` if the call failed. [Call flags](#call-flags) lists each check and flag.

### The `head` record

Written when the current turn moves other than to a new reply: `/undo`, `/switch`, or a call that failed or was cancelled before any reply. It holds `turn_id` (null: the start) and `reason`: `undo`, `switch` or `failed`.

A `failed` move after a message (not a `/regen` or `/edit`) names the failed call in `call_id`, so a resumed conversation's `/prompt` shows it, as the chat did. A `switch` in a resumed conversation adds `render`, as in [the `resume` record](#the-resume-record).

The latest `turn` or `head` record says where the conversation continues. If that is a message with no reply (Clarity stopped during its call), it continues before that message.

### The `mark`, `unmark` and `note` records

Written for `/mark`, `/unmark`, `/note`, `clarity mark` and `clarity note`. Each holds `call_id`, `turn_id`, `label` or `text`, and `origin`: `live` (in a chat) or `review` (afterwards). Each type adds its own fields:
- A `mark` has a `mark_id`.
- An `unmark` names the `mark_id` it removes. That's null for a mark from before v0.2.0, and the `unmark` then removes that reply's ID-less marks with its `label`.
- A `note` has a `note_id` and `replaces`: the `note_id` of the note it replaces, or null. Notes from before v0.2.0 have no ID, so they all still show.

### The `replay` record

Written for every replay. It has these fields:
- `replay_id` and `call_id`
- `model_used`: the entry in `models.toml` or `local/models.toml` it ran on. A replay before v0.4.0 has none, and ran on the call's own name.
- `earlier_gguf`: `path` and `sha256`, when it ran on an earlier file a fetch kept
- `n_ctx_from`, `identical`, `compared` and `differences`
- `not_recorded`: facts an older log didn't record, so not compared, such as `end_tokens` for v0.1.0 llama.cpp logs. It also holds machine values known on one side only, such as `machine.macos.chip` when a sandbox hides the chip's name, which are unknown rather than different.
- `unexplained_difference`
- `server_id`
- `flags_from`: `server.toml`, or the log with `--logged-flags`
- `logged_server_found`
- `logged_output_text`: when the output differs
- The new output with its `flags` and `checks`, and its `thinking_format` and `output_spans` on a model with a thinking format, as in the call record. Its `flags` hold only the output checks, not the call's `not_applied` or `special_tokens_in_content`.
- `track`: what a tracked call's replay read, as in [the call record](#a-calls-tracking). Its `request.track` has no `held_out`.
- `track_identical`: when the reply is identical, whether the readings are too, value for value. When they aren't, `track_largest_difference` is the largest difference between two values. When they differ where one isn't a finite number, there's no difference to give: `track_not_finite` gives the first such place instead, with `block`, `logged` and `now`. When a block has more values in one than the other, as after a failed check on MPS, `track_counts` gives the first such block and the two counts in its place, with `block`, `logged` and `now`. A reply that differs has neither: `identical` already says it.
- `track_missing`: the tracked files that are gone, so the replay ran untracked

### What a replay compares

A replay compares the output token IDs and stop type, or the text if the logged IDs were incomplete. Its `differences` list every recorded fact that changed since the call:
- llama.cpp: the build and checkout, server flags, `/props`, `GGML_*` and `LLAMA_*` variables, and the GGUF's sha256
  - The build is `build_info` without its build number (`b162-b1b770d` is compared as `b1b770d`), and `build`.
  - `build` holds the commit, compiler and target from the build line llama-server logs at start ("build N (COMMIT) with COMPILER for TARGET"). From its `system_info` line, it holds the list of backends and CPU features.
  - Because both lines are read from the call's `server_start.startup_output`, two builds of one commit made with another compiler, for another target or with other CPU features are told apart, in older logs too when their start holds these lines.
  - It doesn't compare each line's time, or the thread counts in `system_info`, which describe the start, not the build. Nor does it compare the build number N, here as in `build_info`: a shallow clone, such as `clarity setup`'s, counts 1 where a full one counts more, for the same commit.
  - A line known on one side only, or in a form Clarity doesn't read, is listed under `not_recorded` (`build`, `build.line` or `build.features`), not as a difference.
- Transformers: the torch and Transformers versions, device, dtype, attention implementation, `PYTORCH_*` and `TORCH_*` variables, deterministic-mode state, and the weights' commit
- Both: the machine, the client's commit, and the rendering libraries
- A tracked call: each vector's label from its try record, as `held_out`, in the label's words, or the numbers that differ when the words don't. A record edited, made again or taken away since the call is listed this way. A vector that's gone isn't read, so its label isn't compared.

A replay of a steered call applies the logged vector at the logged scale and blocks. It checks the logged steering like a profile's: the file must be inside the project folder, have the logged sha256 and fit the model, or Clarity refuses the replay. It never replays a steered call unsteered. On llama.cpp, each `clarity replay` starts llama-server with its call's vector, strength and blocks. Clarity before v0.2.2 ignores `request.steering`, so it replays a steered call unsteered.

A replay of a tracked call reads its vectors again, at the logged blocks. It checks the logged `request.track` through a profile's `[[track]]` rules, and each table's `held_out` as `/resume` does, and each vector like a steering vector: a vector that changed or doesn't fit the model is refused. A vector that's gone never changed the reply, so the call replays untracked, and the replay says "The readings weren't taken again: FILE isn't there, so the replay read none of the call's vectors." When nothing else differs, the next line says "Nothing else recorded differs". Each vector that's there is still checked first, so one that changed is refused even when another is gone.

When the reply is identical, the replay says "Its readings are the same too.", or "The reply is identical, but its readings differ: the largest difference is X." When they differ where one isn't a finite number, it says "The reply is identical, but its readings differ at block B, where one isn't a finite number: NaN logged, 0.25 now."

`unexplained_difference` is true when the output differs and nothing changed except, at most, the client's commit, the rendering libraries or a try record. None of them can change a replay, since it sends the logged IDs and request, and a try record only labels the readings. It counts only the facts compared: when the log has no record of the call's server, or doesn't record a fact, the replay says "nothing compared that could change it" changed, under the note that names what wasn't compared.

### The `torn_line` record

Written before the first record written after a line that was cut off (a crash or a full disk mid-write). It holds `line` (its line number) and `bytes` (how much of it was written). The cut line stays as it was.

Clarity reads such lines by these rules:
- A last line with no line end isn't read: it's still being written, or was cut off and the next record will say so.
- A line a `torn_line` names, with the same byte count, is never read as a record, even if it parses, and neither are malformed lines just before it.
- Any other malformed line is an error.

### The `run` record

The first line of a batch run's `calls.jsonl`. It holds `run_id`, `openings_file`, `openings_sha256`, `profiles`, `seeds`, `scales` when the run has strengths, the split and trim rules, and `documents` (each searched document's build ID) when a profile searches.

## Export

`clarity export` and `/export` write a conversation as JSON Lines, so a notebook reads it with a loop or `pandas.read_json(path, lines=True)`. The file is `logs/exports/ID.jsonl`, ID the log file's name, unless `clarity export --out` names another. A log whose file name has characters other than letters, digits, `.`, `_` and `-` needs `--out`. The file is readable only by you on Linux and macOS, like the log. Replay records aren't exported: they re-run calls already there. A batch run exports only for Inspect ([Export for Inspect](#export-for-inspect)).

### The header line

The first line is the header, `"type": "export"`. It holds these fields:
- `format_version` (1), `clarity` (`version`, `commit`, `dirty`) and `conversation_id`
- `calls`: how many follow
- `failed_calls_left_out`: calls that produced no reply
- `calls_without_a_turn_left_out`: calls whose reply's record is missing from the log, as after a crash while it was written. Resume carries on without them too.
- `conditions`: the conditions the calls were computed under, described below
- `note`: "Recomputing these calls under other conditions can give different numbers. Sometimes the difference is tiny, and sometimes it's enough to change the likeliest token. Run `clarity_chat.recompute.check` with your loaded model first. It lists what differs." When a Transformers call was steered, it adds: "Some Transformers calls were steered; apply the same vector with `clarity_chat.steering.applied` before recomputing them." A llama.cpp call ran on a GGUF file, so a notebook can't recompute it under the same conditions. Its vector is still listed in `steered`.

`conditions` has one entry per distinct set of conditions the calls were computed under, since a resumed conversation can span several server starts, machines or builds. Each entry has `conditions` and `call_ids`, the calls it covers. A null is a fact the log didn't record.

An entry's `conditions` holds `backend`, `weights` (the repo and revision, plus the GGUF's sha256 for llama.cpp), and every fact replay compares except Clarity's own commit and the tokenizer libraries:
- For llama.cpp: `build_info`, `build` (when the start's output holds the build lines), `llama_cpp`, `flags`, `graph_splits`, `props`, `env`, `end_tokens` and `machine`
- For Transformers: `torch`, `transformers`, `device`, `dtype`, `attn_implementation`, `env`, `deterministic_algorithms`, `end_tokens` and `machine`

It also holds `steering`: the `sha256`, `scale` and `layers` the calls were steered with, or `"none"`, so a `/set steering_scale` part way through a conversation starts a new group.

### A call's line

Then comes one line per call that produced a reply, `"type": "call"`, in log order:
- **Where it sits:** `call_id`, `turn_id` (the reply), `parent_id` (your message), `regen_of`, `edit_of` (your message replaced an earlier one), `continues` (on a reply `/continue` made, the reply it edited), and `path`, the turn IDs from the start of the conversation to this reply
- **What went in and came out:** `prompt_ids` as sent (with any BOS), `output_ids` as generated, `prompt_text`, `output_text`, `stop_type`, and `cancelled` (true for a reply cut short; its output is incomplete). A prefilled call has `prefill_parts`, as in the call record. On a model with a thinking format, also `thinking_format` and `output_spans`, as in the call record, and `reasoning`, the reply's reasoning as its turn holds it, when it has any. The answer is the text of the `answer` spans ([Take a conversation to a notebook](guides.md#take-a-conversation-to-a-notebook) has the lines).
- **Settings:** `settings` (each with its value and origin), `n_ctx` and `flags`, as logged
- **Message spans:** `message_spans`, as in [the call record](#a-calls-message-spans). A call logged before v0.2.1 has none, so the export works them out with the profile and tokenizers as logged. It checks that the result rebuilds the logged prompt exactly. If it can't, the field is `{"unavailable": REASON}`, never a guess. The field is unavailable too for a `tokenizer_revision` that isn't a commit hash, since tokenizers are read from the Hugging Face cache only by commit. A template that writes the date renders the call's logged `template.date`, so the check holds on any day. A call on such a template logged without one gets `unavailable`, with the reason "the chat template writes the date, and the call was logged before Clarity pinned it". The terminal and the page's export sheet say which calls have no `message_spans`, and why, one line for each reason.
- **Attachments:** `attachments`, each document attached on the call's path: `turn_id` (its message), `name`, `how`, `range`, `sha256`, `extracted_sha256`, and `tokens`, where its block sits in `prompt_ids` (null when the message spans are unavailable). The text itself is in `prompt_text`.
- **Found parts:** `found`, each searched message on the call's path: `turn_id`, `method`, `words` (the words searched for; not for a meaning search), `documents` (each `name` and `build_id` searched), and `parts`. `parts` holds each part search added: `id`, `sha256`, `score` and `tokens`, where its `<part>` block sits in `prompt_ids` (null when the message spans are unavailable). Empty when nothing on the path was searched.
- **Marks and notes:** `marks` (`label`, `origin`, `time`) and `notes` (`text`, `origin`, `time`), as they are now, after any `unmark` or replaced note
- **Model:** `model`, its pins: `name`, `repo`, `revision`, `route`, `gguf_sha256` and `gguf_path` (null for a `safetensors`-route model)
- **Probabilities:** `logprobs`, if the call logged them
- **Steering:** `steering`, the call's `request.steering` (`file`, `sha256`, `scale`, `layers`), or `"none"` for a call that wasn't steered, including every call logged before v0.2.2
- **Tracking:** `track`, each of the call's `request.track` tables with its `values` from the call's `track`; `{"unavailable": "cancelled"}` for a reply cut short; or `"none"` for a call that tracked nothing ([A call's tracking](#a-calls-tracking))
- **Facts:** `facts`, what replay compares, from the call's own server start: the end tokens, and the build, flags and machine or the library versions, device and precision

## Export for Inspect

`--format inspect` writes Clarity's calls as [Inspect](https://inspect.aisi.org.uk/) logs, for browsing and comparing replies in `inspect view`: a finished batch run as one log per profile, or a conversation as one log. It needs the `inspect` extra: `uv sync --extra inspect` (add `--extra hf` if you use the Transformers backend).

### A run's logs

`clarity export runs/RUN_ID --format inspect` writes a finished batch run as Inspect logs, one per profile. The files are `runs/RUN_ID/inspect/1-PROFILE.eval`, `2-PROFILE.eval` and so on, in the run's profile order. `key.json` says which profile made each call, so two profile files with one name each get their own log. A run with `--scales` gets one log per profile and strength, `1-PROFILE-x0.0.eval`, `2-PROFILE-x4.0.eval` and so on, each profile's strengths in the order given. Its model is `clarity/PROFILE-xSCALE`, and a `key.json` whose strengths disagree with the calls is refused.

A folder is a run only if it holds `calls.jsonl`. Clarity doesn't export these runs:
- A run that stopped before it finished (it has no `key.json`)
- One whose `key.json` and log disagree
- One with two calls of one profile, opening and seed, since Inspect keeps one sample of each

Clarity also refuses a profile name in the log that it wouldn't write, since the name names the file, and an `inspect` entry that is a link.

Every log is written before any is moved into place, so a failed write replaces no file. If a move fails, the refusal names the logs already moved, and exporting again puts them back in step.

The terminal names each file it wrote or replaced and how many calls it holds, then a note that Inspect didn't make the calls.

### A conversation's log

`clarity export ID --format inspect`, or `/export inspect` in a chat, writes a conversation as one log, `logs/exports/ID.eval`, ID the log file's name, as for the plain export.
- Each reply is its own sample, with `id` `TURN-N`: the turn ID of the message it answers, and its place among that message's replies, from 1. A message's regenerated replies sort together, and an edited message, a new turn, starts new samples.
- Every `epoch` is 1.
- A sample's messages run from the start of the conversation to its reply.

The rest is as for a run ([What goes where](#what-goes-where)), except for these points:
- The task is `clarity-chat`.
- `run_id` is the conversation ID, and `created` its start.
- `eval_id` and `task_id` hash `"CONVERSATION_ID 1 eval"` and `"CONVERSATION_ID 1 task"`, so a copied log keeps them.
- `stats` hold the first and last exported calls' times.
- The dataset's name is the conversation's title, as `clarity chats` lists it, or its ID.
- The metadata's `clarity` is the plain export's header as it is, plus `inspect_format_version`.

Failed calls, and calls whose reply the log doesn't hold, are left out and counted, as in the plain export. The terminal prints the plain export's line without its recompute sentence, since the recompute check reads only a plain export. Then it prints the same note as for a run: that Inspect didn't make the calls.

### The `inspect_ai` version

Clarity writes the logs with `inspect_ai`'s own writer, `write_eval_log`, at exactly 0.3.291, the version the extra installs. Clarity refuses another installed version: Inspect promises no format stability beyond its API. `inspect_ai` is imported only when an export runs.

### What goes where

#### The Inspect log

The model is `clarity/PROFILE`, which names no Inspect provider. The task is `clarity-run`, and the tags are `clarity` and `not-run-by-inspect`. `run_id` is Clarity's run ID, and `created` the run's start. `eval_id` and `task_id` are the first 22 hex digits of the SHA-256 of `"RUN_ID N eval"` and `"RUN_ID N task"`, N the profile's place, so two exports of one run read back equal. The generate config is empty. `stats` hold the run's start and its last call's time.

#### How Inspect's viewer shows it

The log's `eval.viewer.trust_content` is `false`, so Inspect's viewer shows its text as written, not as Markdown, and hidden characters as markers like ⟨U+200B⟩. `inspect view --trust-content` doesn't change that.

#### The Inspect log's metadata

The log's metadata holds `inspect_note`, below, at the top level, where the viewer's Info tab shows it. It also holds `clarity`: the plain export's header ([Export](#export)) with the `run` record in place of `conversation_id`, plus `inspect_format_version` (1).

#### Inspect samples

Each opening is a sample, `id` its number (1, 2, … as in `key.json`), and each seed an epoch of it (1 for the run's first seed, 2 for the next). `EvalSample.uuid` is the call ID. A sample's metadata is exactly the plain export's row for its call, plus `run` (`run_id` and `opening`), flat. That keeps the small fields in Inspect's summaries, which shorten a string past 1 KB and replace a list or object past 1 KB with "Key removed from summary".

#### Inspect messages

In chat mode, each message span becomes a message with its role, holding exactly that span's part of `prompt_text`. A `prefill` span becomes the last message, from the assistant. A message's ID is the call ID and its place, and its metadata is `{"clarity": SPAN}`, the span as logged.

A call with no system message of its own gets a system message first if its chat template wrote text of its own before the first message, such as OLMo 3's default system message or Llama 3.1's dated system header. These rules apply to it:
- The message holds that text exactly, markers included, and its metadata is `{"clarity": {"kind": "template", "chars": [START, END]}}`.
- The text is what comes before the first message, less that message's header and less the BOS text, if the template writes it there. The header is the longest ending the text shares with what the template writes between a turn's end and the next message, found by rendering the logged template again.
- A template that writes only the header and BOS gets no system message.
- If the template can't be rendered (its tokenizer isn't in the cache), there's no system message, and the sample's metadata adds `template_own_text`, `{"unavailable": REASON}`. The terminal and the page's export sheet say so too, with the reason.

Other text the chat template adds is in `prompt_text` only. A text-mode or continuation-mode prompt, or a call whose spans are unavailable, is one user message holding the whole `prompt_text`, with metadata `{"clarity": {"whole_prompt": REASON}}`.

The reply is an assistant message holding `output_text`. On a model with a thinking format, it holds the answer, after a reasoning part when the reply has reasoning. A prefilled reply holds the model's part only, read from its `output_spans`: the prefill's parts are in the input. A reply whose reasoning is all the prefill's has no reasoning part. `input` is the opening's message as the model got it, which includes any parts search added. In continuation mode, `input` is the whole document as the model got it, and the reply is what the model added.

#### Inspect scores

Every reply gets a `mark` score:
- Its `value` is the reply's labels, sorted and joined with ", ", or "unmarked". It's for the samples grid's MARK column and the log's sample list filter. The exact list is in its `metadata`, `{"marks", "notes"}` as in the row.
- Its `answer` is the reply's answer (`output_text` on a model with no thinking format), which the log's sample list shows as Answer. The samples grid, across logs, has no Answer column.
- Its `explanation` is the reply's notes, oldest first, joined by a blank line.

The log names no scorer and no metric. With 10 or more distinct values, the log's sample list stops offering MARK's values in its filter and stops sorting on it. A new export replaces the file, including scores added to it since.

### What can't be carried

The table says, for each Clarity fact Inspect can't carry, where this export puts it instead.

| Clarity fact | Inspect's field | This export |
|---|---|---|
| Prompt and output token IDs | none | sample metadata (`prompt_ids`, `output_ids`) |
| The exact prompt: template, BOS, special tokens | none; messages are split by role | sample metadata (`prompt_text`, `settings`, `facts`); messages are slices of `prompt_text` |
| temperature, top_k, top_p, max_tokens, seed, presence_penalty, frequency_penalty | `GenerateConfig` | left empty; sample metadata `settings`, each with its value and origin |
| min_p, repeat_penalty, repeat_last_n, sampler order, steering | none | sample metadata |
| Server flags, build, environment, machine | none | sample metadata `facts`; the log's `conditions` |
| Model file hashes, the weights' revision | none | sample metadata `model`; the log's `conditions` |
| The seed | `epoch`; `GenerateConfig.seed` | `epoch` is the seed's place; the seed is in `settings` |
| Stop type | `stop_reason` | `eos` and `word` are `stop`; `limit` is `max_tokens` with the call flag `length`, `model_length` with `context_full`, and otherwise `unknown`; `cancelled` and `none` are `unknown`. The stop type and flags are in the row. |
| Logprobs | `choices[].logprobs`: token strings (and bytes), not IDs; whether raw or after the sampler depends on the provider | sample metadata only: raw logits, by token ID |
| Token usage | `ModelOutput.usage` | left out: prompt caching makes "input tokens" ambiguous; `tokens_evaluated` is in the row |
| Who made the call | `ModelEvent`s, `revision`, `solver`, `task_file` | no events; `revision`, `solver` and `task_file` empty; the model, task, tags and `inspect_note` say Clarity made the calls |

The Info tab's `inspect_note` says Clarity made the calls, why the generate config is empty, and that running the log again in Inspect won't reproduce them. It also says where the template's text and the exact characters are, and that `mark` is a label, not a measurement.

## Steering vectors

A steering vector is a file made by `clarity vector make` ([Making a vector](#making-a-vector)) or by another tool, such as repeng.

### The vector file

The file is llama.cpp's control-vector GGUF. It holds these parts:
- One 1-D float32 tensor named `direction.N` for each block N it steers, all the same length (the model's hidden size)
- Optionally, a `controlvector.model_hint` key naming the model type it was made for

Steering adds the scale times `direction.N` to the output of block N, counting from 0, at every position: the prompt's and the reply's. Block 0 can't be steered: llama.cpp keeps no vector for it and its loader refuses `direction.0`, and Clarity keeps a vector usable on both.

Clarity reads the file with its own reader, which accepts only this format: GGUF version 3, little-endian, at most 16 MB, 1 to 1,024 tensors, every value finite. Clarity refuses anything else and says what was wrong.

### Model types steering runs on

Steering runs on four model types, the ones whose blocks Clarity has checked. Each keeps its blocks and its sizes (`hidden_size`, `num_hidden_layers`, `max_position_embeddings`) in its own place, and converts to a llama.cpp architecture of its own:

| Model type | Blocks | Sizes in `config.json` | llama.cpp architecture |
|---|---|---|---|
| `llama` | `model.model.layers` | the top level | `llama` |
| `olmo3` | `model.model.layers` | the top level | `olmo2` |
| `gemma4` | `model.model.language_model.layers` | `text_config` | `gemma4` |
| `qwen3` | `model.model.layers` | the top level | `qwen3` |

Clarity refuses other types, such as Apertus, until they are checked. `llama` admits every Llama-architecture model, though only SmolLM2 and Llama 3.1 8B Instruct have live tests.

### The `[steering]` table

A profile names its vector in a `[steering]` table and its scale in `settings`:

```toml
[steering]
file = "local/vectors/calm.gguf"   # relative to the project folder
sha256 = "…"
layers = [10, 11, 12]              # optional; default: every block in the file

[settings]
steering_scale = 4.0               # required with [steering]; negative steers the other way
```

The table's keys follow these rules:
- `file` is the vector's path relative to the project folder, with `/` between folders on every system. It must be inside the project folder.
- `sha256` is the vector's hash. Without it, Clarity refuses the profile and gives the hash to add.
- `layers`, optional, lists the blocks to steer. The default is every block in the file.

A profile with `[steering]` must set `steering_scale` in `settings`. The `4.0` is for a repeng vector from its default method, which has length 1 at every block. For a vector `make` writes, start at `1.0` ([why](#the-vectors-length-and-scale)). A vector `make` writes holds every block that can be steered, so keep the `layers` line in the lines `make` prints: without it, every block is steered.

### The checks when a chat starts

When a conversation starts, resumes or switches profile, and before a batch run, Clarity loads the file and checks these things:
- That it's there: a file that isn't is named with its table. A new chat says "PROFILE's [steering] table reads FILE, which doesn't exist. Put the file back, or take the [steering] table and its steering_scale out of PATH to chat unsteered.", and a resumed one to put the file back to resume the chat.
- Its sha256: a vector that changed since the profile pinned it is refused.
- The model type
- The width
- That each block exists and is in the file

On Transformers, the model's type, width and blocks come from its `config.json`, where [the table](#model-types-steering-runs-on) says. On llama.cpp they come from the model file's own header (`general.architecture`, then that architecture's `embedding_length` and `block_count`). The type is the one the table gives that architecture, or the vector's `model_hint` when it names a type with that architecture.

The check passes a vector made on another file of the same type and width, such as one made on Gemma 4 E4B's official weights in a profile of its Q4_0 file. It doesn't say the vector steers both alike: [Make a steering vector](guides.md#make-a-steering-vector) gives what was measured for that pair.

### The `[[track]]` tables

A Transformers profile names each vector to track in a `[[track]]` table of its own:

```toml
[[track]]
file = "local/vectors/calm.gguf"   # relative to the project folder
sha256 = "…"
layers = [18]                      # required: the blocks to read
```

Each table takes the `[steering]` table's keys, with the same rules, but `layers` is required. A profile can have several tables, but not the same `file` twice, or two files with the same `sha256`. Tracking doesn't steer: a tracked profile needs no `steering_scale`, and a steered one can track its own vector or another.

A chat checks each vector as it checks a steering vector, when it starts, resumes or switches profile ([The checks when a chat starts](#the-checks-when-a-chat-starts)). A vector that isn't there is named with its table: a new chat says to put the file back or take the table out of the profile, and a resumed one to put the file back. It also refuses a vector whose direction at a tracked block is all zeros, since there's no direction to read along; a replay refuses a logged one the same way. A llama.cpp profile with `[[track]]` is refused, since llama-server doesn't give a block's output. So is a text-mode profile: a vector's label comes from its try, which reads chat messages through the chat template.

`/settings` names each tracked vector by its file's name, with its sha256's first 12 characters, its blocks, and whether it was tried on new messages:

```
track: calm (sha256 5d2a6686ba1f…), block 18, not tried on new messages: no record of a try for this vector on this model
```

#### Tried on new messages

A vector reads its own pairs apart by how it was made, so that says little. The try on new messages tests it on 16 everyday messages it wasn't made from, in two sets of 8. Each message is read as a chat's first turn on the profile, under each side of the first system pair whose sides differ: the positive setup and the negative. Pairs that differ only in the message have no setup to try. Each reading is the block's output at the prompt's last token, dotted with the vector at length 1, as a call's value 0 is.

The rule: at a block, a set passes when the positive setup's mean reading minus the negative's is more than the pairs' spread, and more than the size of the same difference along each of 20 random directions. The spread is the larger of the two sides' range, highest minus lowest, over the vector's own prompts. The first set picks the passing block with the largest difference over spread, and the second set must pass at that block. The random directions come from numpy's `default_rng([7, block])`, so each block's are the same on every run with the same numpy version.

Before it reads new messages, the try reads the vector's own prompts again. If their difference at a block isn't within a thousandth of the gap the vector's record holds, it stops: "These pairs read differently than when the vector was made (block 12: 9.39 then, 9.61 now), so the model, its dtype, its device or a library has changed. Nothing is tracked."

[`/track`](#track-command) runs the try. The try's record, `STEM.held-out.json`, sits beside the vector. It holds `clarity` (the version), `rule` (its `version`, `text`, `random_directions`, `seed` and `generator`), `vector` (`file`, `sha256`), `pairs` (`sha256`), `model` (the model's name, repos and revisions), `dtype`, `device`, `system` (each side's), `messages` and `prompt_ids` (by set, and by side), `blocks` and `verdict`. Each block has each side's `mean`, `lowest` and `highest`, `gap`, `difference` and `spread`. Its `first` and `second` sets have each side, the `values` by side, `largest_random`, `difference` and `passes`. The `verdict` is `block`, `picked` (whether the first set passed anywhere) and `passed`. The record holds no time, so two tries on one machine write the same bytes.

When a chat starts, Clarity reads the record as a file it didn't write, works the verdict out again from the record's own numbers, and labels each table with `held_out`:
- **Passed**: `{"record", "passed": true, "block", "rule", "blocks"}`. `blocks` has the tracked block's numbers: `positive`, `negative` (each `mean`, `lowest`, `highest`) and `spread` from the re-read of the vector's own prompts, and `difference` and `largest_random` from the second set, which decided. A passed vector is labelled only when the table tracks just its block.
- **Didn't pass**: the same, with `"passed": false` and the numbers at each tracked block: the sides and `spread` from the vector's own prompts, and `difference` and `largest_random` from the second set when the first picked a block and from the first otherwise.
- **Not tried on new messages**: `{"unavailable": REASON}`. The reason is "no record of a try for this vector on this model" (no record, or one for another vector, model or rule), why the record can't be read safely, "its record doesn't add up" (its numbers don't give its verdict, it holds a number or key Clarity doesn't log, a block isn't written as a whole number, or it isn't a record), "its record is for block 21" (a passed record, and a table without its block), or "its record is for block 21 alone, and this table tracks more blocks".

A label never stops a chat: it can't change a reply.

#### A reply's reading

`/history` gives each tracked reply's reading after its marks, one line for each table and block:

```
  calm: 0.90 of the way from negative to positive before the reply (block 18); reply mean 1.49, not placed
  plain: 5.77 before the reply (block 21); reply mean 1.49; didn't pass on new messages
```

- **Before the reply** is value 0, read at the prompt's last token. When the vector passed, it's placed between the sides: (value 0 − the negative side's mean) ÷ (the positive side's mean − the negative side's mean), from the label's numbers. 0 is the negative side and 1 the positive. A reading past either side prints as it is, below 0 or above 1. Otherwise the line gives the value and the label.
- **The reply's mean** is the mean of the call's values, one for each reply token. On a model with a thinking format, it's over the values that chose the answer's tokens. It isn't placed between the sides, even when the vector passed: the try on new messages reads only where a reply starts. A reply with no answer has no mean.
- **A value that isn't a finite number**, NaN or infinity, reads "not a finite number (NaN)", and isn't placed or drawn on the bar. A reply's mean over such a value isn't finite either.
- **A steered call:** when the call is steered at the tracked block or below it, a line under the reading says so.
- **A stopped reply** has no reading, and nor does a failed call, which logs its tables and no `track`, or a call whose tracking was changed, in a script's memory, to something Clarity doesn't write.

Details gives the same reading in sentences, with a bar ([The Track section](#the-track-section)).

The turn's `track` in [`history`](#history-result) is a list with an entry for each table and block: `file`, `block`, `before` (value 0), `fraction` (null unless the vector passed and value 0 is finite), `reply_mean` (null with no values to average; like `before`, a name when it isn't finite), `reply_tokens` (how many values it averages), `answer` (whether it's over the answer's values), `label`, and `steered_at` (the steered blocks at or below the block). A stopped reply's is `{"unavailable": "cancelled"}`, and a changed call's `{"unavailable": "unreadable"}`.

Details' try line is `try passed` or `try didn't pass`, then `try read`, then `try beat` or `try rule`. `/track` says how the vector did with `try read` and `try beat`, or, when it didn't pass, with `not confirmed` or `none passed` first and `try rule` last.

What a reading says:

| Name | Sentence |
|---|---|
| `passed` | passed on new messages |
| `didn't pass` | didn't pass on new messages |
| `not tried` | not tried on new messages: {reason} |
| `reply mean` | The reply's mean: {mean}, over {tokens}. |
| `steered` | This call is steered at {blocks}, so part of this reading is the steering's own push. The vector was tried with steering off. |
| `stopped` | No reading: the reply was stopped. |
| `failed` | No reading: the call failed. |
| `unreadable` | No reading: this call's tracking isn't one Clarity writes. |
| `placed` | Before the reply: {before}, at the prompt's last token, {fraction} of the way from the negative side to the positive. |
| `before` | Before the reply: {before}, at the prompt's last token. |
| `prefilled` | This call's prompt ends with its prefill, so that's the prefill's last token. |
| `not finite` | not a finite number ({name}) |
| `no fraction` | It has a dot on the bar and no fraction: the try on new messages reads only where a reply starts, and in one of Clarity's tests the mean moved far less. |
| `side` | The {side} side: the pairs' {side} prompts read {mean} on average, from {lowest} to {highest}. |
| `try passed` | Passed on new messages. |
| `try didn't pass` | Didn't pass on new messages, so this reading isn't placed between the sides. |
| `try read` | Under the first system pair whose sides differ, {messages} read {difference} higher on average under the positive one at block {block}. |
| `try beat` | That's more than the pairs' own spread, {spread}, and more than the largest difference along any of {randoms} random directions, {largest_random}. |
| `try rule` | To pass, that must be more than the pairs' own spread there, {spread}, and more than the largest difference along any of {randoms} random directions, {largest_random}. |
| `not confirmed` | Block {block} passed on the first {first} messages and not on the second {second}. |
| `none passed` | On new messages no block passed; the closest was block {block}. |
| `bar` | Solid: before the reply. |
| `hollow` | Hollow: the reply's mean, which wasn't tried on new messages. |
| `so far` | Faint: the replies before this one, oldest first: {fractions} of the way. |

### Steering on llama.cpp

llama-server adds the vector to one unbroken range of blocks, and takes its path in a start-up flag. On llama.cpp three more rules hold:
- `layers` must take in every block the file has between its first and last. A list with gaps is fine when the file has no block in them.
- The file's absolute path can't hold a colon, a comma or a double quote.
- The scale times each direction must be finite in float32, the type llama.cpp adds it in. Every start checks it, after a `/set`, a resume or a replay too.

`/set steering_scale` changes the scale for one conversation. On llama.cpp it starts the model again, as `/set ctx_size` does: the chat keeps its turns, and the new strength is the chat's only once the start worked. On Transformers the model runs on.

Replay in a chat runs a llama.cpp call only at the steering the chat's model runs. At another strength it says which to set, and with another vector or other blocks it says to resume the call's own conversation. From the terminal, `clarity replay` starts the server any call needs.

### Steering in a notebook

In a notebook, `clarity_chat.steering` applies a vector exactly as Clarity does:
- `load(path, sha256)` reads the file, checks its sha256, and returns a `Vector` with `sha256`, `directions` (block number to a float32 array) and `model_hint`.
- `check(vector, config, layers=None)` checks the vector against a model's `config.json` (as a dict) and returns the blocks to steer: `layers`, or every block in the file.
- `with applied(model, vector, scale, layers=None) as runs:` steers a loaded Transformers model inside the block, and `runs` counts how many times each steered block ran. It computes `scale × direction.N` in float32 and casts it once to the model's dtype, as repeng does (llama.cpp keeps it in float32), then adds it in that dtype. It expects a model on one device. Scale 0 adds nothing and doesn't mark the model, so the recompute check reads it as unsteered. The hooks come off when the block ends, however it ends, and a model already inside `applied` at a non-zero scale is refused.

## Making a vector

`clarity vector make PAIRS --profile NAME` makes a steering vector from a file of contrasting prompt pairs. In a chat, `/vector make NAME PROFILE` makes the same vector from `local/pairs/NAME.toml`, and ends the open chat once the model starts ([Chat commands](#chat-commands)).

Each pair is two prompts that differ in their system message, message or opening: a positive side, written to show the behaviour you want more of, and a negative side, written to show its opposite. The vector is the average difference between the two sides, positive minus negative, at every block that can be steered.

### What make reads

The profile must meet these conditions, checked before the model loads:
- `backend = "transformers"`
- `mode = "chat"`
- A model of a type steering runs on ([Model types steering runs on](#model-types-steering-runs-on))

The warnings a chat on the profile shows when it starts print first.

Each prompt is what that profile would send for the pair's message, with the pair's system message in place of the profile's. It has the same chat template, template repo, `template_kwargs` and priming messages, then the pair's opening words after the point where the reply starts. The model runs on the profile's `device`. `make` never applies the profile's `[steering]`: a steered profile is read unsteered, and the readout says so.

Clarity reads each prompt at its last token, after the reply's opening words, where the model is about to write the reply. A read-only hook on each block takes that token's row of the block's output, the tensor steering adds to (not Transformers' last `hidden_states` entry, which comes after the final normalization). Each prompt runs alone, with no batch and no padding. Blocks 1 to n−1 of an n-block model are made; block 0 can't be steered ([The vector file](#the-vector-file)).

### The vector's length and scale

The vector is stored in float32 and isn't scaled to length 1. A vector Clarity makes is the average difference itself, so steering_scale 1 adds that difference at each block in layers. Its length at each block is the gap in the readout. A repeng vector from its default method has length 1 at every block, so the same scale is a different push: at each block, scale 1 on a Clarity vector equals scale gap, that block's gap, on a unit-length one. The file is a control vector in repeng's layout ([The vector file](#the-vector-file)), so it can't say which kind it is. The record says `"length": "not normalized"`.

### The pairs file

A pairs file is TOML, in one of two forms. The vector carries every way the two sides differ in the same direction across pairs, so a word on one side of every pair becomes part of it.

#### The crossed form

The crossed form writes system pairs, messages and openings once each, and pairs every one with every other:

```toml
description = "Short, plain replies against long, ornate ones."
author = "me"   # who or what wrote it, as you say it

# messages and openings come before the first [[systems]]: after it, TOML puts them in that table
messages = ["How do I boil an egg?", "What should I pack for a day hike?"]
openings = ["", "Well,"]   # optional; default [""]

[[systems]]
positive = "You are an assistant. You reply in as few plain words as you can."
negative = "You are an assistant. You reply at length, in rich and decorated language."

[[systems]]
positive = "You are a librarian. You keep every answer short and plain."
negative = "You are a librarian. You make every answer long and elaborate."
```

Every system pair, with every message and every opening, is one pair: this file makes 2 × 2 × 2 = 8. Pairs are numbered by system pair first, then message, then opening. Only the system message differs between the two sides. An opening is the start of the reply, after which the prompt is read.

#### The plain list

The plain list writes each pair whole, as a `[[pair]]` table, so the two sides can differ in the message or the opening too:

```toml
description = "Short, plain replies against long, ornate ones."
author = "me"

[[pair]]
system = { positive = "You reply in as few plain words as you can.", negative = "You reply at length, in rich and decorated language." }
message = "How do I boil an egg?"

[[pair]]
message = { positive = "In a few plain words: what should I pack for a day hike?", negative = "At length, and richly: what should I pack for a day hike?" }

[[pair]]
system = "You are a librarian."
message = "Where are the atlases?"
opening = { positive = "Aisle 4.", negative = "Ah, the atlases, those great bound worlds:" }
```

A `[[pair]]` table has `message`, and `system` and `opening` if you want them. Each is text, the same on both sides, or a table with `positive` and `negative`. A pair without `system` uses the profile's system message on both sides. A pair without `opening` has none. Pairs are numbered as written. The readout says "Pairs: 3, listed one by one."

A file has `[[systems]]` or `[[pair]]`, never both. With `[[pair]]`, the top level takes only `description`, `author` and `pair`.

#### A pairs file's limits

`description` and `author` are required and can't be empty. Clarity can't tell who wrote a pairs file: the author is what the file says. The record keeps it as `author_self_reported`.

The file's name, without its extension, names the vector, so it may hold only letters, digits, `-` and `_`.

The file is at most 4 MB and makes 2 to 1,024 pairs, in either form. The agreement needs two pairs: one pair has nothing to agree with. Published methods use from one pair to hundreds, and a careful hand-written file of eight pairs is an ordinary experiment, so Clarity sets no floor on quality. The cap bounds the run: every system pair multiplies the messages and openings, so a short file can ask for hours of reading and a record of hundreds of megabytes.

#### What make refuses

`make` refuses a file with any of these problems:
- An unknown key
- A missing or empty field
- A pair whose two sides are the same
- Text the tokenizer reads as a control token
- A prompt longer than the profile's context size

Each refusal names the entry as the file has it, such as "system pair 2", "message 3", "pair 3" or "pair 3's negative message". An unknown key names the table it landed in, so `messages` written after `[[systems]]` is refused as an unknown key in a system pair.

`make` also refuses when any of these happens:
- A pair's two prompts give the same output at a block.
- The differences at a block add up to zero, as a pair written twice with its sides swapped does.
- An output isn't finite.

In each of those cases a number in the readout would be undefined, and no pair is dropped silently.

### What make writes and prints

#### The files make writes

`make` writes `local/vectors/STEM-PROFILE.gguf` and its record, `local/vectors/STEM-PROFILE.json`, where STEM is the pairs file's name without its extension, so the same pairs can be made on two profiles.

`make` refuses these cases before the model loads:
- A file name over 218 bytes. `make` writes each file first under a temporary name up to 37 bytes longer, and a file system takes 255.
- A `.gguf` that exists. A profile may pin that file by its sha256, and Clarity never replaces a pinned file.
- A link at `local` or `local/vectors`, since `make` writes through no link.

It writes the record first, then the vector, each through a temporary file. An interrupted make can leave a record alone, but never a vector without its record, and the next make replaces such a record. Ctrl-C while the model reads writes nothing.

#### Make's readout

While the model reads, the terminal prints the number of prompts and pairs, the model and the device, then up to ten progress lines. The readout then gives these parts:

- The files it wrote and how long the make took, the model's load included
- The pairs' counts, and the file's `description` and `author`
- The first pair's two prompts exactly as the model read them, with any control or invisible character other than a newline or a tab written as Python writes it (`\x1b`)
- A table of three numbers for each block, then this legend:

  > Activation size: the average length of the block's output at the last token. Gap: the length of this vector, the average difference between the two sides. Agreement: the average cosine similarity between each pair's difference and this vector, from -1 to 1.

- The lines to add to a profile of the same model, on either backend, with `steering_scale = 1.0` in its `[settings]`. For a model fetched with `route = "safetensors"`, which has no GGUF, the line says a Transformers profile: `[steering]` with the vector's `file`, `sha256`, and `layers` set to the middle block, n // 2 (15 of SmolLM2-135M's 30). The middle block is a starting point. Widen `layers` in the profile with no remake.

Agreement is a hint, not a guarantee. In one study (Llama 2 7B Chat, 36 multiple-choice datasets, one block), datasets whose pairs' differences pointed more nearly the way of their average steered better (Braun et al., [arXiv 2505.22637](https://arxiv.org/abs/2505.22637)). The readout gives facts about the pairs, not a score: there's no threshold and no "works".

Making a vector again isn't promised to give the same file, but in v0.4.5's tests it did. A remake of the same pairs on the same profile and device gave the same vector bit for bit, for SmolLM2 on the CPU and on MPS and for OLMo 3 7B Instruct on MPS.

#### The vector's record

The record, `STEM-PROFILE.json`, holds:

| Field | Contents |
|---|---|
| `clarity` | Clarity's version, and its git `commit` and `dirty` flag. |
| `time` | When the record was written, in UTC. |
| `vector` | `file`, `sha256`, `blocks`, `model_hint` (the model's type), `method` (`"mean difference"`), `sign` (`"positive minus negative"`) and `length` (`"not normalized"`). |
| `read` | `tensor` (`"block output"`) and `position` (`"last token"`). |
| `pairs` | `file` (the path as given), `sha256`, `text` (the whole file), `form` (`"crossed"` or `"list"`), `counts` (`systems`, `messages` and `openings` for the crossed form; `pairs` for the list), `description` and `author_self_reported`. |
| `profile` | The profile as written, as a conversation's record logs it, `[steering]` included. |
| `template_date` | The date the chat template was given, as the `conversation` record logs it: a profile's `"today"` as the day the prompts took it. Absent when the profile has none. |
| `backend` | The Transformers backend's start record: the model's entry and weights path, device, dtype, attention, the torch and transformers versions, end tokens, environment, machine and warnings. |
| `libraries` | The versions of `transformers`, `tokenizers` and `jinja2`. |
| `readout` | `blocks`: each `block` with its `activation_size`, `gap` and `agreement`. |
| `prompts` | Each prompt: `pair`, `side`, `text` and `ids`. |

The record holds what a log holds, such as the model's path under your home folder and the machine's facts, so read it before you share it with the vector.

## Call flags

A call's `flags` list marks anything to look at. After the reply, and in a replay's result, the terminal says each flag the page explains, in the page's words, on a line of its own. For `unplaced_output` it adds the unplaced text, each part's first 60 characters. A replay's result on the page uses the same words, and says the no-answer box's sentence for a reply with reasoning and no answer. A flag with no words, such as one a later version adds, is named on one line, as `! flags: …`.

| Flag | Meaning |
|---|---|
| `length` | The reply stopped at `max_tokens`. |
| `context_full` | The reply stopped because the context was full. |
| `cancelled` | The call was cancelled, with Ctrl-C or from another program. `cancelled_during` says whether any reply had arrived: "stopped by you during the reply" or "before the reply started". |
| `empty_reply` | The reply is empty or only whitespace: on a thinking model, its answer. When it has reasoning, a warning says why there's no answer: "The reply stopped at the token limit before its answer began. Raise max_tokens to leave room for one." at the limit, "The reply ended without an answer." otherwise. |
| `not_applied` | The backend couldn't apply a setting as set, and it could change the reply. `/settings` gives the reason. |
| `special_tokens_in_content` | Some prompt text (a message, the system prompt, priming, header, the prefill, or an earlier reply's reasoning unless `earlier_reasoning` is `dropped`) contains text the tokenizer reads as a control token, such as `<\|im_end\|>`. On a tokenizer where `<think>` and `</think>` are each one token, the two tags are flagged too. |
| `incomplete_output_ids` | llama-server sent fewer output IDs than it generated (a token ended mid-character). Replay then compares text instead of IDs. |
| `text_differs_from_ids` | The returned text differs from the decoded output IDs; the decoded text is logged as `decoded_output_text`. [`text_differs_from_ids` in detail](#text_differs_from_ids-in-detail) |
| `unplaced_output` | Part of a thinking model's reply is neither reasoning nor answer, such as a tool call. It is in `output_spans`, as `other`, and not in the turn or a later prompt. |
| `reply_not_split` | On a tokenizer whose `<think>` and `</think>` are plain text, the prompt's messages couldn't be placed (the call's `message_spans` is `unavailable`; see [Log records](#log-records)). As a result, Clarity couldn't tell whether the text after the prompt's last message left a `<think>` open, which would put the reply's start in reasoning. The reply stays one text, with no `thinking_format`. |
| `split_differs` | On a replay only: the output IDs match the call's, but the replay splits them into reasoning and answer differently, so its `output_spans` differ from the call's. [`split_differs` in detail](#split_differs-in-detail) |
| `control_tokens_in_output` | The reply's IDs hold a control token before its end token: on a model with no thinking format, where its text doesn't show it, or in text mode, where it may be a thinking format's marker. |
| `message_spans_failed` | Working out where the prompt's messages sit failed with an error. `message_spans` is `{"unavailable": REASON}`, with the error, and the terminal's line adds it. A known limit, such as a tokenizer whose offsets leave gaps, sets no flag. |
| `check_failed:NAME` | A check after the call failed. See below. |

Checks after each call:

| Check | What it checks | A failure means |
|---|---|---|
| `prompt_echo` | The server’s decoding of the token IDs equals the prompt text. | The server’s text for the token IDs differs from Clarity’s. The model file and the tokenizer may disagree, or the server didn’t send its text. |
| `settings_echo` | Every value sent comes back unchanged in the server’s generation_settings, except the ten fields the server doesn’t report. | A value Clarity sent came back changed from the server, or didn’t come back. |
| `unaccounted_settings` | The server reports no setting Clarity didn’t send or expect. | The server reported a setting Clarity didn’t send or expect. |
| `tokens_evaluated` | The server read as many prompt tokens as were sent. | The server read a different number of prompt tokens than were sent. |
| `no_cache_reuse` | No prompt tokens came from a cache. | Some prompt tokens came from a cache. |
| `server_running` | The llama-server process Clarity started is still running. | The model’s server had stopped. The reply is complete, but the next message needs the server started again. |
| `model_file` | llama.cpp only: the model file the server started on wasn’t written while the call ran (its size and modified time are unchanged). | The model file was written while the call ran, so the reply may come from either version of it. Clarity stopped the model. The reply is complete, but the next message needs the model started again, which checks the file. |
| `n_ctx` | After the call, /props reports the context size the server was started with. | After the call, /props reported another context size or none, or couldn’t be read. The reply is complete. |
| `suppress_tokens` | llama.cpp only, on a model file that bans tokens (tokenizer.ggml.suppress_tokens): no banned token is in the reply. | A token on the recorded ban list is in the reply: llama-server didn’t apply that list. |
| `server_props` | Logs before v0.2.1 only: after the call, /props showed the server still running, with the model and context size it started with. | After the call, the server had stopped, /props named another model or context size, or /props couldn’t be read. |
| `generation_config` | Transformers only: the effective generation config equals what was sent. | Transformers’ generation settings differed from what was sent. |
| `steering` | Transformers only, on a steered call: every forward pass ran each steered block exactly once, and there was a pass for every generated token. | A forward pass didn’t run each steered block exactly once, or a generated token had no pass. |
| `steering_start` | llama.cpp only, on a steered call: the server that answered was started with this call’s vector, scale and block range. Its start log showed the vector’s blocks in the graph. | The server wasn’t started with this call’s vector, scale or block range. |
| `logprobs` | llama.cpp only, with logprobs on: each token came with one probability entry, for that token’s ID, holding a log-probability and as many alternatives as asked, each an ID and a log-probability. | A token came without its entry, with another token’s, with the wrong number of alternatives, or with an ID or log-probability out of range. The call’s probabilities are unavailable, with the reason. The reply is complete. |
| `reply_seam` | Transformers only, on a prefilled or continuation-mode call: the prompt’s last token decoded with the reply’s tokens gives that token’s text and then the reply’s, before any stop string is cut. | Decoding the reply alone changed its start, such as a dropped leading space, so the reply’s text may not join your prefill or document as the model wrote it. |
| `prefill_placed` | On a prefilled call: every part of the prefill reads as answer, reasoning or a marker under the model’s reply format. | Part of the prefill reads as neither answer nor reasoning under the model’s reply format, so it isn’t shown in either. |
| `track` | Transformers only, on a tracked call: each tracked block was read once per forward pass, the whole prompt first and then one token at a time. | The tracked blocks weren’t read once per token, so a reading may sit beside the wrong token. |

A batch run stops on any error, any `check_failed:*` flag but `check_failed:prefill_placed`, a cancelled call, or a server restart. A prefill the model's format can't place is the run's own setting, not a fault in a call, so that flag is logged like the others. Other flags are logged, and each flagged call is named on screen with its flags; other warnings print once.

### `text_differs_from_ids` in detail

On a thinking model, each reasoning and answer span's text is compared with its IDs, when none is missing, and `decoded_output_text` is the reply with those spans decoded.

Markers and `other` spans aren't compared, for two reasons:
- The backends write their special tokens differently. By their type in the model file, llama.cpp writes Gemma's tool-call tokens as text, though no reply has shown one yet. Transformers doesn't.
- An `other` span is flagged `unplaced_output` already.

On `think_tags`, whose spans are cut by character, the whole reply is compared instead: every span's text, joined, against all its IDs decoded.

### `split_differs` in detail

Whether the reply starts in reasoning comes from the text after the prompt's last message. Replay reads that text from the logged `prompt_text` and `message_spans`, and doesn't check it against the prompt IDs it sends, so an edited log can make the split differ. The flag's words say so: "The output IDs match, but the replay splits them into reasoning and answer differently from the call. Its prompt_text or message_spans may have been edited."

### What each check records

A check fails when the server leaves out the value it reads, or sends null for it. A cancelled call logs only `model_file` on llama.cpp, with `logprobs` when the call asked for probabilities, and only `generation_config` on Transformers. A call cancelled while its prompt is built logs no checks. Details in the web interface shows each check with the table's words. [The prompt](design.md#the-prompt), in Design, says why Clarity sends token IDs and checks them after each call.

These checks have more to them:
- `settings_echo`: llama-server doesn't report ten of the fields Clarity sends, so `settings_echo` leaves them out: `return_tokens`, `cache_prompt`, `return_progress`, `sse_ping_interval`, `n_cache_reuse`, `n_cmpl`, `n_indent`, `t_max_predict_ms`, `reasoning_budget_tokens` and `reasoning_control`. A failed `settings_echo` lists each field in `mismatched`: `{"sent": V, "got": W}` for a value that came back changed, and `{"sent": V}` for one that didn't come back. It also checks a few settings Clarity doesn't send but knows the value of, such as `stream`. For those the shapes are `{"expected": V, "got": W}` and `{"expected": V}`. `settings_echo` compares floats at float32 precision, as the server stores them, so `0.6` sent and `0.6000000238418579` echoed is a match.
- `no_cache_reuse`: `cache_prompt` is one of the ten fields `settings_echo` leaves out, so `no_cache_reuse` checks its effect instead.
- `server_running`: a failed check records the process's `exit_code`.
- `model_file`: a failed check records what `changed`, `size` or `modified time`. The check runs after the reply, so the call is logged with the reply. The check before each call refuses instead, with nothing sent or logged.
- `n_ctx`: the server's model is checked through `/props` once, after it starts. Its context size is checked then and again after each call. `n_ctx` records the size the server was started with (`asked`) and the one `/props` reports (`server`), with the `error` when `/props` can't be read or holds no size. A server that has stopped isn't asked, so `n_ctx` fails beside `server_running`.
- `steering`: records `model_passes` and `forward_passes`, by block.
- `steering_start`: records the `server_id` whose start was checked. Before a steered start, Clarity hashes the vector file again. After it, Clarity checks that the file's inode, size, modified time and change time are unchanged, and that the start log shows llama.cpp's second graph reservation with one more node per block in the range. Only the lines from the context's construction to the server's slots count: a model file's own text, such as a token's or the chat template's example, is printed before or after them. A start that fails one of these is refused, so this check is never logged as failed.
- `track`: records `model_passes`; `rows`, how many times each tracked block was read (block number to count); and `first_pass_tokens`, how many tokens the first pass gave each block. It's ok when each block's first pass read the whole prompt, each later pass read one token, and the block was read in every pass and once per reply token. On MPS, a reply can have one pass more, which Transformers runs and then undoes: that read is allowed, and its value is dropped.
