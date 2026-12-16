# Contributing

This file covers setting up, the checks, tests, pull requests, commit messages, how decisions are made, credit, reviews and releases.

## Set up

Follow [Getting started](docs/getting-started.md) to install Clarity and build llama.cpp. For the Transformers backend, also run `uv sync --extra hf`.

To run every offline test, install both extras, as CI does:

```
uv sync --extra hf --extra inspect
```

A plain `uv sync` removes an extra installed earlier, and the tests that need it then skip locally. CI's offline job installs both extras, so none of them skip there.

## Run the checks

Before every commit, run the checks CI runs: ruff's lint and format checks, ty, and the offline tests.

```
scripts/check.sh
```

The script runs `uv run ruff check`, `uv run ruff format --check` and `uv run ty check`, and stops at the first that fails. ty runs again as on Windows, both times in a fresh environment with the extras CI installs. Then the script runs the offline tests in parallel, `uv run pytest -n 8 --dist loadfile`, in about two minutes instead of six. It names each step as it starts; the first run downloads the hf extra's packages, PyTorch among them, for ty. Its last lines give HEAD, the tree it checked and the pass count, for a commit message's Checks block. When the run saw exactly the staged files and pytest counted no error, such as a module that fails to import, it records their tree in the git directory as `clarity-checked-tree`. A pre-commit hook of your own can refuse a commit whose `git write-tree` differs from it.

CI runs the same checks, with ty once and the tests serially. The live tiers run serially too, because they share one server, GPU or model.

ruff's lint flags a catch that could hide an error. A flagged catch that stays carries `# noqa: CODE` with the reason on its line:
- BLE001 flags a catch of `Exception` or `BaseException` that doesn't re-raise, and E722 a bare `except:` that doesn't. BLE001 doesn't run on `tests/`, where a test hands what it catches to an assertion.
- S110 and S112 flag a bare `except:`, or a catch of `Exception` or `BaseException`, that only passes or continues. They run on `tests/` too.

A `# noqa` that suppresses nothing fails (RUF100), so every reason left is live. The page's script has its own check: `tests/test_web.py` fails on an empty `catch` in `app.js`. A catch there that ignores its error says why in a comment inside the block.

## Write a test

Tests use made-up text. Never put anything from `logs/` or `runs/` in a test or an issue: they hold private conversations.

Offline tests run on a fake backend (`tests/fakes.py`). The live tiers keep it honest:
- `-m live` and `-m hf` each record the shape of the call records their backend writes for every way a reply ends, in `tests/fixtures/backend_shapes.json`. `-m hf` also records a tracked chat's, as `transformers tracked`. `-m gptoss` records the shape of a gpt-oss reply's record the same way.
- If a shape changes, or is new, the live test rewrites the file and fails. That's by design: read the diff, commit it, and run the tier again.

Offline, `tests/test_contract.py` holds the fake to llama.cpp's shapes, and a tracked call's to `transformers tracked` in what tracking adds. It allows only the differences written down in `tests/contract.py`.

A test waits on a condition, not for a fixed time. A fixed pause, such as `page.wait_for_timeout`, `time.sleep` or `asyncio.sleep`, can only show that nothing happens. A new one needs a comment on its line saying what it shows, or `tests/test_fixed_pauses.py` fails.

## Test

Each row gives a command that runs a tier. The first tier, the offline tests, is part of [Run the checks](#run-the-checks). The others need a model, the built llama-server, a browser or the network. Before a tier with a free-memory figure, check that no other model is loaded and that at least that much memory is free.

The Memory column's figures are in GB of 10^9 bytes. With `-s`, the tiers print the Transformers backend's memory in the same GB, and llama.cpp's in MiB, of 2^20 bytes. A free-memory reading in GiB, of 2^30 bytes, is a smaller number: 16 GB is 14.9 GiB.

| Command | Needs | Memory |
|---|---|---|
| `uv run pytest` | Nothing: no network, model or server. | — |
| `uv run pytest -m live` | The built llama-server and the fetched SmolLM2. It downloads a 145 MB GGUF once. | — |
| `uv run pytest -m olmo` | The three OLMo 3 models fetched, Instruct, base and Think (about 87 GB: each keeps its download and a bf16 GGUF). Think reasons before every answer. | About 19 GB free. OLMo 3 7B Think's profiles run at a 16,384-token context. |
| `uv run pytest -m llama` | Both Llama 3.1 8B models fetched (about 64 GB, gated), and the `hf` extra. | About 16 GB free. A run used 10.7 GiB; the bf16 weights the Transformers backend loads are 16 GB. |
| `uv run pytest -m qwen -v -s` | Both Qwen3 8B models fetched (`uv run clarity fetch qwen3-8b`, then `qwen3-8b-base`), the built llama-server and the `hf` extra. | About 20 GB free. Each test loads one model. |
| `uv run pytest -m gptoss -v -s` | The built llama-server and gpt-oss-20b fetched (`uv run clarity fetch gpt-oss-20b`: a 13.8 GB download, converted to a 13.8 GB file). | About 16 GB free. It loads more than its 13.8 GB file. |
| `uv run pytest -m gemma -v -s` | The built llama-server and `gemma-4-e4b` fetched. | About 6 GB loaded. |
| `uv run pytest -m hf` | The `hf` extra and the fetched SmolLM2. One test also uses OLMo 3 Instruct, if fetched. The Gemma tests (`-k gemma`) need `gemma-4-e4b-official` fetched, and `gemma-4-e4b` for one of them. | About 16 GB free for the Gemma tests, which load about 16 GB on MPS. |
| `uv run pytest -m measure -v -s` | The built llama-server and OLMo 3 Instruct fetched. | — |
| `uv run pytest -m browser` | `uv sync --group browser`, and Chrome on the Mac. | — |
| `uv run pytest -m pagefuzz` | As `-m browser`. Add `--hypothesis-profile=pagefuzz-long` for the long run. | — |
| `uv run pytest -m embed -v -s` | The built llama-server, bge-m3 fetched and the `hf` extra (`uv sync --extra hf`). The fetch (`uv run clarity fetch bge-m3`) is a 2.27 GB download, and keeps about 3.4 GB, since the download stays in the Hugging Face cache. | — |
| `uv run pytest -m setup -v -s` | Network to GitHub, `uv sync --group setup`, and about 5 minutes. | — |
| `CLARITY_GATE_ROOT=ROOT GATE_MODEL=NAME HF_HOME=HF uv run pytest -m gate -v -s` | A scratch project root, made as [Set up the gate tier's root](#set-up-the-gate-tiers-root) says. [What each tier covers](#what-each-tier-covers) says what the gate checks. | — |
| `uv run pytest -m gate -v -s` | The shipped `gemma-4-e4b` fetched. | — |

### What each tier covers

- **`uv run pytest`:** everything that can run offline. This is what CI runs on Linux and macOS.
- **`-m live`:** real calls, the context boundary, replay, determinism and batch runs. It also covers steering on llama.cpp: a steered chat, its start's memory, and a vector llama-server can't load. CI runs it on a Linux CPU build, without the `gpu` test.
- **`-m olmo`:** chat templates, end tokens and determinism on OLMo 3
  - On OLMo 3 Instruct: making a vector, and steering on both backends
  - On OLMo 3 Think: a reply that starts in reasoning, split at its tags on both backends. Also its stream chunks as the fake sends them, repeat and replay, and the next prompt holding the answer alone.
  - Tracking on OLMo 3 Instruct: a tracked call changes no reply, for each way a reply ends; the try's new messages are each a chat's first turn; and a second try writes the same record. It prints how close the try's gaps came to the make record's.
  - It prints Think's memory at its 16,384-token context.
- **`-m llama`:** one BOS, the template's dated system header, the same prompt token IDs on both backends, a chat at a context size of 16,384 on llama.cpp, and steering on Llama 3.1 Instruct on both backends
- **`-m qwen`:** Qwen3 8B and Qwen3 8B Base on both backends
  - The thinking-off prompt's last token IDs, the checks after each call, and a thinking-off reply with no reasoning block
  - A vector made on Transformers steering on both backends, and repeat and replay on Transformers
  - With thinking on, on both backends: the reply split at its tags, repeat and replay, and the next prompt holding the answer alone. Also the Transformers stream's speed through a long reasoning.
  - Tracking on Qwen3 8B on Transformers: a tracked call changes no reply, for each way a reply ends, and the try's new messages are each a chat's first turn.
  - It prints each model's memory and the stream's tokens per second.
- **`-m gptoss`:** gpt-oss's end tokens, and a reply split into reasoning and an answer. Also its stream chunks as the fake sends them, the pinned date and reasoning effort in the prompt, repeat and replay, the next prompt holding the answer alone, an emoji answer whole, and a lower reasoning effort changing one line. It prints the model's memory, and how many of the emoji reply's IDs came with no chunk.
- **`-m gemma`:** Gemma 4 E4B with thinking on, and with thinking off. With thinking on: each of three replies split by whether it opened a channel (it prints how many did), the stream chunks as the fake sends them, repeat and replay, and the next prompt holding the answer alone.
- **`-m hf`:** the Transformers backend on MPS and CPU, that both backends get the same prompt token IDs, making a vector, that block N is the same block on both backends, and the forward passes `generate` makes for each way a reply ends
  - Tracking on SmolLM2, on MPS and CPU, steered or not: a tracked call changes no reply, for each way a reply ends, and replays Identical, readings included. Also the try's new messages, each a chat's first turn; the record shape of a tracked call; and the lines of [Read a block's output from a logged call](docs/guides.md#read-a-blocks-output-from-a-logged-call), which read the values the call logged.
  - On Gemma 4 E4B's official weights: a chat that repeats and replays, making a vector and steering with it, and the same prompt token IDs as `gemma-4-e4b` on llama.cpp. With thinking on, the same prompt token IDs and a reply split as on llama.cpp. Tracking too: a tracked call changes no reply, and the try's new messages are each a chat's first turn.
  - For a quick run, skip the Gemma tests with `-k "not gemma"`.
- **`-m measure`:** prints timings and memory figures that design choices rest on (cancel, the memory check). It asserts almost nothing.
  - With `-k held_out`: whether a vector made on OLMo 3 Instruct from made-up pairs (`tests/fixtures/pairs/`, and the eight pairs the steering tiers use) tells its two setups apart on sixteen new messages, at each block. It writes each file's numbers and verdicts to `clarity-held-out/` in the system's temporary folder, and fails only if the re-read pairs disagree with the make record.
- **`-m browser`:** the web interface in a real browser: its secret, a page on another port, the live tab, a reply joined after a reload
  - CI uses Playwright's Chromium. It runs the tier again in WebKit on macOS and Firefox on Linux, allowed to fail, with the counts in the job summary.
  - To run those locally, run `uv run playwright install webkit firefox`, then add `--browser webkit` or `--browser firefox`.
- **`-m pagefuzz`:** on trial. Hypothesis picks sequences of page actions (send, Stop, Regenerate, reload, Settings, Details, a new chat and back) and checks after each step that the page logged no error and that the thread on screen is the server's: each turn's text and each reply's count. A failure prints the shortest sequence. Each sequence starts on a reloaded page in a new chat. By default it runs 30 sequences of up to 11 actions with a fixed seed, enough for that seed to run every rule; an offline test checks it against a model of the page. The long run, `--hypothesis-profile=pagefuzz-long`, runs 100 sequences of up to 29 actions from a fresh seed and keeps its failing sequences under that run's temporary folder. CI doesn't run it.
- **`-m embed`:** that bge-m3's vectors come back bit-identical on Metal, from a few tokens to 8,192, and match the source model's. Without the `hf` extra, the reference test skips.
- **`-m setup`:** `clarity setup`'s own steps for real, into a temporary folder. llama.cpp's source is fetched from GitHub at an earlier pin, moved to the pin, and `llama-server` built from it, reporting the pin.
  - It also moves a shallow clone of the public release before the newest to the newest, with `install.sh` and GitHub's real tags.
  - CI runs it on macOS (Apple silicon) when a file setup depends on changes (`.github/workflows/setup.yml`).
- **`-m gate`:** a first model's gate. It loads, thinking off, no date, its banned tokens recorded, a call replayed Identical, and both servers' memory printed. With no variables set, it runs the same checks on the shipped `gemma-4-e4b`, once fetched.

### Set up the gate tier's root

The gate tier runs on a scratch project root:
1. Copy the checkout's `defaults.toml` and `models.toml` into it.
2. Write a `models.lock` with bge-m3's entry alone, and copy bge-m3's GGUF in with its modified time.
3. Write a `server.toml` with `llama_cpp_dir` set to the checkout's build.
4. Add the model's `gguf`-route entry ([Add a model](docs/guides.md#add-a-model)) to the root's `local/models.toml`.
5. Write `profiles/NAME.toml` with thinking off and the model's recommended settings.
6. Fetch the model there, with an empty `HF_HOME`.

Then run the gate's command with `CLARITY_GATE_ROOT` set to the root, `GATE_MODEL` to the model's name, and `HF_HOME` to the folder the fetch used.

## Keep the docs current

Update the docs in the same commit as the change. Each kind of text goes in these docs:
- Choices, tradeoffs and scope: [`docs/design.md`](docs/design.md)
- Keys, commands and record fields: [`docs/reference.md`](docs/reference.md)
- Usage: [`docs/guides.md`](docs/guides.md), [`docs/getting-started.md`](docs/getting-started.md) and the README

`tests/test_docs.py` fails if a profile key, setting, CLI command or chat command is missing from the reference, or a relative link is broken. In the README, `CONTRIBUTING.md` and `docs/`, it also fails on a prose block over 150 words or a table cell over 60 words, outside its short list of kept exceptions. It fails, too, on two headings in one file that share an anchor.

Comments and docstrings explain the code as it is. They don't cite plans, reviews or private notes. `tests/test_comments.py` fails on a line that does, in any tracked text file but the few its `EXCLUDED` names, each with its reason.

Each setting's help text is checked against its sources before it ships. `tests/teaching_checked.toml` has a row for each text: the text as it was checked, its sources and the date of the check. `tests/test_teaching_checked.py` fails when a help text doesn't match its row. A source in this repo is a file's lines with a short quote from them, and the test also fails when the lines no longer hold the quote. A quote has at least 12 characters, not counting spaces, and appears only once in its file, so it can't match other lines. When it fails, check the sentence against its sources, then update the row's `text`, `sources` and `checked` date.

## Open a pull request

1. Before a large change, open an issue to discuss it, so your work fits the plan.
2. [Run the checks](#run-the-checks) before every commit.
3. Update the docs in the same commit, as [Keep the docs current](#keep-the-docs-current) says.
4. Write each commit's message as [Commit messages](#commit-messages) says.
5. Disclose AI help in each commit's trailer, and add yourself to `CONTRIBUTORS.md` if you like. [Credit](#credit) says how.

## Commit messages

A message says what changed and why, so that a reader with only the log can follow it. Most readers of this history start with no other context: a new contributor, or an AI agent in a new session.

```
Labels: a mark outside the set in force is made with a warning

A typo in a label used to pass silently, so a run's counts could miss
replies. The mark is still made; /mark and clarity mark now say so and
list the set's labels. The mark record doesn't change.

Checks: ruff, ruff format, ty: clean; pytest: 4093 passed.

Assisted-by: Claude Code:claude-opus-5-5
```

Each message follows six rules:
1. **The subject starts with an area** from [`scripts/commit_areas.txt`](scripts/commit_areas.txt), then says what changes in the product's own words, in 72 characters or fewer. A commit of tests that fail until the next commit's change puts the area second and ends with "red": `Tests, labels: a mark outside the set warns, red`.
2. **The body's first paragraph says why:** what was wrong or missing, for a user or a developer. Then it says what changed, and what the change leaves out. A reviewer asks one question of each message: could a stranger say what problem this solved?
3. **A commit that changes `src/` edits its line in `CHANGELOG.md`,** or carries a line `No changelog line: REASON`.
4. **Only public references:** a commit's ID with its subject, a CI run, a heading in the docs, or a GitHub issue. Never a label from a private plan, or a path into a private notes folder.
5. **Public words for roles:** the maintainer, a review, the release plan, the AI-assisted build.
6. **The `Assisted-by: TOOL:MODEL` trailer names the tool and the model,** as [Credit](#credit) says.

`scripts/commit_message.py` checks each rule a script can; whether the body says why is for a reviewer. Only commits made after the checker was added are held to the rules, so older messages stay as they are. A branch forked before then isn't checked at all; rebase it onto the default branch to have its commits checked. CI's `commit-messages` job runs it on each commit a push or a pull request adds. It holds Dependabot's commits to every rule but the subject's, since Dependabot writes their subjects. `.github/dependabot.yml` gives them the Dependencies prefix. Dependabot's docs say the prefix goes on every commit message, with a colon after a prefix that ends with a letter. They also say a grouped pull request's title is defined by the group's name, and not whether that title keeps the prefix; a squash merge makes that title the subject.

To fix a message it refuses, reword it with `git rebase -i` and push with `--force-with-lease`. A pull request's title follows the subject rule too, since a squash merge makes it the subject. To have git run it on each message before the commit is made, install the hook from the top of the work tree. The line works in a worktree too, and replaces any commit-msg hook already there:

```
cp scripts/hooks/commit-msg "$(git rev-parse --git-path hooks)/" && chmod +x "$(git rev-parse --git-path hooks)/commit-msg"
```

The hook only calls `python3 -I scripts/commit_message.py` on the message file. To check a message without committing, run that yourself with the file's path.

Messages carry no Conventional Commits type, such as `feat:` or `fix:`. Those types let a tool write the changelog, and this changelog is written by hand. They carry no `Refs:` or `Release:` trailer either: a tag already says which release a commit is in.

## Reading the history

Messages written before these rules may cite labels from the maintainer's release plans, which aren't in the repository. A label takes one of a few shapes: an item's code, a letter and a number; a review's finding, or a should or a must, with its number; a numbered decision, question, state, item, ruling, batch or cut; or a name for the maintainer or for one of the AI-assisted build's agents. A path into a notes folder, or a `Refs:` trailer, points into the same plans. Read such a label as "a part of that release's plan".

Each release's changes for its users are in [`CHANGELOG.md`](CHANGELOG.md), and [`ROADMAP.md`](ROADMAP.md)'s Released list says what each release was for. This lists the commits that wrote a release's changelog lines:

```
git log v0.5.1..v0.5.2 -- CHANGELOG.md
```

Not every commit that changed the code wrote one: a commit of failing tests often carried the line for the fix after it. `git log v0.5.1..v0.5.2 -- src` lists every commit that changed the code.

The repository on GitHub was created again from 2026-12-13 to 2026-12-15, with its history and tags. Its pull request numbers started again at 1. A pull request number in a commit made before then, such as a merge's subject, points into the earlier repository, now archived and private as `clarity-chat-archive`.

## Add a backend

A backend turns token IDs plus settings into a reply. Write a module in `src/clarity_chat/backends/` with a class that implements the `Backend` protocol in `backends/__init__.py`. Then add its name to `BACKENDS` in `profiles.py` and to `Session.backend_for`. Other code branches on the backend's name, such as `Session.weights_for`, which picks the files a backend loads. `grep -rn '"transformers"' src/` finds each place.

- Map every Clarity setting to the backend's own, and set every other output-affecting value to a fixed neutral one.
- List any setting it can't apply in `not_applied`, with the reason. Never drop one silently.
- Return a `Result`: output token IDs including stop-string and end tokens, text without the stop string.
- For replay, send a logged request exactly as logged, or raise `BackendError`.

`backends/llama_cpp.py` and `backends/transformers_hf.py` are the two examples.

## How decisions are made

The maintainer decides scope and direction. Each release follows a written plan. The plans are the maintainer's working notes and aren't in the repository. [`ROADMAP.md`](ROADMAP.md) lists what's next.

Clarity is built with AI assistance: the maintainer sets the plans' direction and reads the review findings. From v0.2.3 to 0.8.0, the releases are built back to back:
- Each gets its plan, reviews and QA pass, and its plan is approved under the maintainer's delegation.
- The maintainer uses the whole as a user would after 0.8.0, through extended use, rather than each release before its tag. Until then, the live tests and the QA pass carry the weight.
- The exceptions are the first runs on real Linux and Windows machines, which come with v0.6.0 and v0.7.0.

Every design choice, with its cost, is in [`docs/design.md`](docs/design.md). When a choice changes, the old one, the new one and the reason are added to its list of changed decisions, so you can see why things are the way they are.

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as [`SECURITY.md`](SECURITY.md) describes.

## Credit

Every merged contribution of any kind counts: code, docs, design, testing, research or substantial review.

- **[`CONTRIBUTORS.md`](CONTRIBUTORS.md)** lists everyone with a merged contribution, with their roles from the [CRediT taxonomy](https://credit.niso.org/), such as Software, Validation or Writing – review & editing. Your pull request can add you, or the maintainer will.
- **Authors in [`CITATION.cff`](CITATION.cff)**, and so in the citation and the Zenodo record, are people who made a substantial contribution: a feature, a meaningful part of a release, or sustained work. The bar is generous. You can ask to be added, decline, or add your ORCID.
- **Order:** the maintainer comes first, then others in the order of their first substantial contribution.
- **AI tools** are disclosed in an `Assisted-by: TOOL:MODEL` trailer on each commit they helped with, such as `Assisted-by: Claude Code:claude-opus-5-5`. They aren't credited as authors, because a tool can't take an author's responsibility for the work. The tracked `.claude/settings.json` turns off Claude Code's own credit, its co-author line, "Generated with" text and session link, so Claude Code run in this repository, or in a cloud session, writes none of them. Clarity is built with AI assistance, as [How decisions are made](#how-decisions-are-made) describes.

## Reviews

A release is a closed list the maintainer can judge in one sitting. Its review points are:
- After each group that later items build on
- After any item that changes record fields, resume or old-log behaviour
- A whole-branch review before the release is used

An extra review is due when the diff since the last one passes about 400 source lines. Review fixes don't count: the fix review reads them.

Each release has an estimate of its size in source lines. When an item lands over 1.5 times its estimate and at least 100 lines over, or the running total passes the estimate, the next review reads that diff for bloat first. Size alone doesn't cut a feature or stop a build.

Reviews check the diff against the plan and look for these kinds of bloat:
- Code no item asked for
- Abstractions with one user
- Unrequested options
- Tests for cases that can't happen

They skip style and prefer findings that delete code. A must is a wrong prompt or output, lost data, a broken exactness or replay promise, a security hole, or no way out.

Any other finding may delete or fix, but shouldn't grow what a user must learn. A command, control, state or sentence the product shows in normal use goes to the maintainer with its price. Three things aren't growth, and are judged on their merits:
- A fix that makes an approved decision work as planned
- Hardening of security, exactness or data safety that a user meets only when something is wrong
- A sentence in the docs, changelog or help

## Release checklist

A release is done when every item is checked.

1. Every item in the release's plan is built. The branch has had its reviews: a fresh-context review against the plan, and one review of the whole release for bugs, with each finding checked and the confirmed ones fixed or listed.
2. CI passes on Linux and macOS.
3. The maintainer runs the live tests on their own machine: `uv run pytest -m live -v`, plus `-m olmo`, `-m llama` and `-m hf` if a backend, a chat template or one of the exactness dependencies changed. The results go in the release notes. The GPU path, the other models and the Transformers backend are tested only by these runs. [Test](#test) says what CI runs.
4. A golden log for this release is added to `tests/fixtures/golden/`: a small log written by this release's code with the fake backend and made-up text. `tests/test_golden.py` checks that current code still reads and replays every one.
5. Lock entries are copied, each with `uv run python scripts/refresh_lock.py NAME …`:
   - A shipped model fetched at a new pin, or newly added, has its entry copied to `models.lock`, committed on its own.
   - A release that moves llama.cpp's pinned commit or the converter's requirements converts every shipped convert-route model again, and copies each entry the same way. `clarity setup` compares what you have against the shipped `models.lock`, so an entry left from the old conversion converts nothing again.
   - Another checkout that fetched the model before keeps the earlier files, and its live tests skip the model. The script ends by saying so: run `uv run clarity verify` there, and fetch each model it fails.

   To compile the converter's requirements again, see [The converter's requirements](#the-converters-requirements).
6. A new llama.cpp commit in `server.toml` is on ggml-org's `master`. GitHub serves a fork's commit through the parent repository's URL, so the hash fixes the code but not whose it is.
7. `CHANGELOG.md`: Unreleased becomes the new version, with **Migration** and **Output may change** where they apply. The entry says when the release moves llama.cpp's pinned commit or converts a model again.
8. The version is bumped together in `pyproject.toml`, `install.sh`'s `VERSION` and `CITATION.cff` (`version` and `date-released`).
   - The install command in `README.md` and Getting started names the new tag. `tests/test_install.py` checks both.
   - `ROADMAP.md` is updated.
   - If the release changed the web interface, the README's screenshots are taken again, as [Take the README's screenshots](#take-the-readmes-screenshots) says.
9. The maintainer uses the release as a user would, following its by-hand list. From v0.2.3 to 0.8.0, this is done once for all those releases, after 0.8.0, with the exceptions [How decisions are made](#how-decisions-are-made) lists.
10. A pull request merges the release branch into `main`, and the maintainer tags it `vX.Y.Z`.
11. After the tag, the maintainer pastes the README's install command on a fresh macOS account, so the script as shipped runs once from start to end.
12. Only for a version worth citing: a GitHub Release, which mints a Zenodo DOI. That DOI goes in `CITATION.cff`.

### Take the README's screenshots

1. Copy the steps in `scripts/screenshots/` under `local/qa/`. The driver reads steps only from under `local/qa/`.
2. Run them through `scripts/qa_browser.py`, with SmolLM2 and made-up chats.
3. Read each image before it's staged. None may show a home path, a user or host name, the chip, the macOS version or a memory figure.

## Update a pinned dependency

Three pins need more than a version bump: the exactness dependencies, `inspect-ai` and the converter's requirements.

### The exactness dependencies

The exactness dependencies are the llama.cpp commit, `tokenizers`, `transformers` and `jinja2`. A change to any of them can change output. Each bump gets its own commit, a changelog line under **Output may change**, and the live tests.

A new llama.cpp commit also needs its source read again against design's [The server](docs/design.md#the-server), whose memory choice ("On a Mac, Clarity refuses a context size whose memory doesn't fit") was checked at the current pin. Each start-log line that the memory, placement and steering checks rely on must still print exactly once. The model file's text must print only where that choice says.

`tests/test_dependencies.py` holds the locked versions of these three and `pypdf` in a table. A change to `uv.lock` that moves one fails until that table is edited, in the bump's own commit.

The settings' help texts were checked against llama.cpp's code and Transformers' docs at their pins. A new llama.cpp commit or Transformers version fails `tests/test_teaching_checked.py` until each row in `tests/teaching_checked.toml` that cites it is read again at the new pin, and its URL and `checked` date are updated, in the bump's own commit.

### inspect-ai

`inspect-ai` is pinned exactly, and an export for Inspect refuses any other version. A bump does three things:
- Gets its own commit and a changelog line
- Updates `INSPECT_AI` in `src/clarity_chat/export_inspect.py`
- Reruns the tests of what Inspect does with Clarity's logs: `tests/test_inspect_gate.py` offline, and `tests/test_browser_inspect.py` and `tests/test_browser_inspect_export.py` in the browser tier (`uv sync --group browser --extra inspect`)

### The converter's requirements

The converter's packages are pinned, with hashes, in `src/clarity_chat/converter-requirements.txt`. A new llama.cpp pin can need new requirements, and a live test fails when a pin falls outside the ranges llama.cpp's files give at its pinned commit. Then compile the file again:

1. Take those files' requirement lines, without their `--extra-index-url` line (the conversions ran with PyPI's torch).
2. Add `sentencepiece==0.2.2`.
3. Compile them with `uv pip compile --no-config --default-index https://pypi.org/simple --universal --python-version 3.13 --generate-hashes`.

The file's header has the whole command. [Models and files](docs/design.md#models-and-files) says why the file pins sentencepiece 0.2.2.

A package llama.cpp's files don't pin, such as filelock, can move on its own for a security advisory. Add its new version to PINS and compile the file again with the header's first command. If that moves any other package, add that package at its current version to PINS too, so the advisory's package is the only change, and name the pin in the header. A package llama.cpp's files pin moves only when those files do, at a new llama.cpp pin. Either way, the release converts every shipped convert-route model again: see step 5 of the [Release checklist](#release-checklist).
