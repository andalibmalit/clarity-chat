# Changelog

All notable changes to Clarity are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

Two headings are Clarity's own, used when they apply:
- **Migration:** files on disk or the log format changed, and what to do about it.
- **Output may change:** a pinned version or a default moved, so the same call can give a different reply. Replay lists such differences.

## [Unreleased]

### Added
- A quantized model file is flagged where you choose a profile. `models.toml` takes `quantization` on a `gguf` entry, and `as_released = true` beside it when that's the format the maker released. The picker and `/profiles` in a terminal chat head Gemma 4 E4B "quantized (Q4_0)", with "Its weights differ from the official release." under it; each call's record logs the keys in `model`, and `/profiles` rows carry them.
- A steered call logs the model its vector was made on, as `vector_made_on`, from the record `clarity vector make` wrote beside the vector; a vector without its record logs why that isn't known. When that model isn't the one that answered, as with one click's vector on Gemma's Q4_0 file, a line under the reply says so, in the terminal and on the page.
- `gpt-oss-20b` in `models.toml`: OpenAI's reasoning model, as ggml-org's GGUF of the released MXFP4 weights, on llama.cpp only. Two profiles: `gpt-oss-20b`, and `gemma-4-e4b-think`, Gemma 4 E4B with thinking on. `clarity fetch gpt-oss-20b` downloads 12.1 GB.
- A thinking model's reply is split into its reasoning and its answer. On gpt-oss and Gemma 4, the reply's turn holds the answer as its text and the reasoning apart, as `reasoning`; the next prompt holds the answer alone. The call record adds `thinking_format` and `output_spans`, every output ID labelled marker, reasoning, answer or other. Two flags: `unplaced_output`, for part of a reply that is neither reasoning nor answer, such as a tool call; and `control_tokens_in_output`, for a control token in another model's reply that its text doesn't show. A reply with reasoning and no answer says why. `empty_reply` looks at the answer, and the text check compares the reasoning and answer span by span.
- `clarity setup --steering` also installs torch and fetches `gemma-4-e4b-official`, what one click needs for Gemma, with both sizes in setup's one question. Plain `clarity setup` is unchanged.

### Changed
- Each llama.cpp call checks the server's context size again. After the reply, Clarity reads `/props` and logs the `n_ctx` check: the size the server was started with and the one it reports. A different size, none, or a `/props` that can't be read fails it, and the reply is kept.
- A chat template that writes today's date, such as gpt-oss-20b's, gets a fixed date: the profile's `template_date`, a date as `"YYYY-MM-DD"` or `"today"`, the date when the chat starts. The date is logged as the call's `template.date`, a resumed chat keeps it, and exports check a call under its own date. Without the key, a chat on such a template doesn't start. This replaces the warning that a template could write the date.

### Fixed
- The refusal of token probabilities on a llama.cpp profile, and the recompute check's reason for a llama.cpp call, no longer promise them in v0.4.0, a past release. They say token probabilities run on the Transformers backend only; the roadmap gives llama.cpp's their release.
- In the page's Settings, a redraw no longer drops a box's selection: if you selected a strength to type over and a reply's end redrew the panel first, typing 2 sent 24.0. A box clicked during a reply has its whole value selected when the reply ends. A box a redraw kept now sends what you typed even if you typed more and deleted it, and Escape on such a box during a reply no longer raises an error in the page.
- In the page's Settings, a value refused after the panel closed, as Escape on a box sends it, or after another view replaced it, as clicking a reply's Details from the box does, shows as a notice. It went under its row in a panel you couldn't see.
- When Steer a model's draft fails its check after you've closed the view, the notice adds where the draft is: "The draft is the last reply in your open chat."
- The checks after a llama.cpp call fail when the server leaves a value out. `settings_echo` failed only on a changed value, so a reply with no `generation_settings` passed it; now each sent field the server reports must come back, listed in `mismatched` as `{"sent": value}` when it doesn't. A reply with no `prompt` fails `prompt_echo`. A null `prompt`, `generation_settings` or `timings` fails its check too, where it was skipped or lost the reply. The reference lists the ten fields llama-server doesn't report.

### Output may change
- On Gemma 4 with thinking off, a reply that thinks anyway no longer carries its reasoning into the next prompt: Clarity splits it off, as with thinking on, and the next prompt holds the answer alone. Gemma 4's call records gain `thinking_format` and `output_spans`.

### Migration
- A profile of your own on a chat template that writes today's date needs `template_date`, or its chat doesn't start. A chat already logged on such a template can be read, replayed and exported, but takes no new message: start a new chat on a profile with the key.

## [0.4.9] - 2026-12-02

Live tests on an M2 Max (macOS), 2026-12-02, every tier at commit `1b84bea` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 44 passed, `-m embed` 12 passed (bge-m3 on Metal), `-m gate` 1 passed (a first model's gate), `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m browser` 267 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m hf` 36 passed, `-m olmo` 14 passed and `-m llama` 5 passed.

### Added
- `clarity vector make` reads a plain list of pairs: `[[pair]]` tables, each with a message, and a system message and an opening if you want them. Each is text, or a table with a positive and a negative side, so a pair's sides can differ in the message or the opening too. A pair without a system message uses the profile's. The record says `"form": "list"`.
- `/pairs` lists the pairs files in `local/pairs/` and the profiles a make can use. `/pairs NAME` checks one file as `make` would, and `/pairs NAME PROFILE` shows each prompt as that profile would send it. It reads by name, never through a link, and changes nothing. `/profiles` gives each profile's `mode`.
- `/pairs save NAME`, with the text on the lines after the first, saves it as `local/pairs/NAME.toml` exactly as sent, readable only by you, and says whether it replaced a file. It writes through no link, and an interrupted save leaves the old file whole. In the terminal, Alt+Enter starts each new line.
- `/vector make NAME PROFILE` makes a vector from `local/pairs/NAME.toml` in a chat, as `clarity vector make` does, with the same files, progress and readout. Once its model starts, it ends the open chat, which `/resume` opens again as it was; a refused make changes nothing. Its model is freed when it ends. With `--json`, `making` events give its progress.
- `/steer NAME DRAFTER TARGET`, with a description on the lines after the first, steers a model in one click: DRAFTER writes pairs in a new chat, and Clarity checks and saves them as `local/pairs/NAME.toml`, makes a vector with the profile that reads TARGET's prompt on the Transformers backend, writes `local/profiles/NAME-TARGET.toml` and opens a chat on it. It checks everything first, says all that's missing at once, and never replaces a file. `/steer NAME TARGET` goes on from the pairs file, or from the chat's reply after a draft that failed the check. `--json` sends a `steer` event at each step, and `/state` names the step.
- The page has **Steer a model** in the Clarity menu. It opens in the chat's place, and its **Write or edit pairs yourself** writes or edits a pairs file in `local/pairs/`: open one, change it and save it exactly as typed, with "Not saved" and **Discard changes** until you do. Unsaved text stays until a reload.
- Under **Save**, a pairs file shows its check: its counts and description, or what's wrong with it. **What the model reads** shows, for a Transformers chat profile you choose, each pair's two prompts exactly as that profile sends them, with their token counts.
- **Make** under What the model reads makes the vector on the page: it says what it writes and that it ends an open chat, counts the prompts read, has **Stop**, and shows the readout and the lines to add to a profile, with **Copy**. A reload during a make opens on it.
- **Steer a model** leads with one click: describe the behaviour and press **Steer**; the name fills from it, past names already used. The page says what it writes, or lists what's missing with the commands to set it up; shows each step, and the draft as it's written, with **Stop**; offers **Draft again** after a draft that failed its check, and **Make the vector and open the chat** after a stopped make; and returns to the steered chat with a notice whose **Read the pairs** opens the file. A reload while it runs opens on its steps.
- A shipped profile, `gemma-4-e4b-official`, runs Google's own Gemma 4 E4B weights on the Transformers backend with `gemma-4-e4b`'s prompt and settings, so `clarity vector make` can use it for Gemma.

### Changed
- The prompt in `docs/pairs-prompt.md` asks for the whole `author` value inside its quotes, and says the openings line holds 4 openings in all. In one test, a draft's author ran on past its closing quote, and most drafts wrote 3 openings.
- A mark's warning, in a chat and from `clarity mark`, shows a control character in the label as ⟨U+001B⟩, as the Marked line above it does, not as `\x1b`. The `mark` command's `warnings` (`--json`, `POST /command`) now hold the label exactly, as the mark record does.
- A mark's warning quotes a label holding a space, a comma or a quote, as the Marked line does, so `'sunny cloudy'` reads as one label there too.
- `/help`'s `/mark` line says that a label outside the label set in force, `interesting` included, is still marked, with a warning.
- `clarity vector make` refuses a link at `local` or `local/vectors`, as `/pairs` refuses one at `local/pairs`: it writes through no link.

### Fixed
- In the page, a strength or other setting you were typing could be rewritten by a panel redraw, such as the one at a reply's end. The redraw could send what you had typed so far, and the box went back to the value in use with what you typed next in front of it, so typing 2.0 could send 204.0. The box now keeps what you typed until it's sent: Enter or leaving the box sends it, and a redraw sends nothing. Once sent, the next redraw shows the value in use, so a refused value isn't sent again when you leave the box.
- In the page, a step that redraws and then says what it did, such as New chat's "Not kept", waits until the page is redrawn. A redraw started meanwhile, by a status event say, could let the message show over the old page, with a chip New chat had already cleared.
- In the page, a redraw that changes nothing in the thread no longer undoes what you opened in it. An edit, the marks popover or the Replies pop-out opened just as a reply ended could close at once, losing an edit's text, because the reply's last redraw came after the click. The Replies pop-out also stays open through a redraw that does change the thread, and a click on Replies while a redraw is on its way opens it. Sending a message, Regenerate, More replies and showing another reply still close it.
- In the page, the thread follows a reply you send: it keeps the reply's end in view until your message reaches the top, and stops following once you scroll it. A chat opened from Chats shows its end, not its start. The Replies pop-out opens in view, scrolling only the thread; the page itself no longer scrolls, so it can't hide the top bar. A replay's flags on Details read as the facts line's words, such as "stopped at the token limit (max_tokens 16)", not the raw "! length".
- A model that failed to start with a runtime, memory or file error Clarity didn't expect, such as MPS running out of memory while a Transformers profile's model loads, crashed the terminal and left the chat's model stopped while `/state` said `ready`. It's said as a failed start now, with the error's type, and the chat's model starts again; if that restart fails the same way, both are said and no chat runs. Such an error while `clarity vector make` reads is said the same way. Any other error is still a bug, and is shown as one.
- `clarity run` printed the reason a run stopped raw, and that reason can quote llama-server's error reply, so a control character in it could rewrite the screen. It shows one as ⟨U+001B⟩ now, as a refusal does.
- The two live tests that ask llama-server directly for first-token log-probabilities (a Gemma 4 test in `-m hf`, and the Transformers block-numbering test) sample that token greedily with a fixed seed. At the server's default sampling, the token was now and then half a character, and the server then leaves the log-probabilities out of its reply. They are taken before sampling, so their values don't change. Clarity's own requests weren't affected.

## [0.4.8] - 2026-11-29

Live tests on an M2 Max (macOS), 2026-11-29, every tier at commit `87dea02` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 44 passed, `-m embed` 12 passed (bge-m3 on Metal), `-m gate` 1 passed (a first model's gate), `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m browser` 216 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m hf` 30 passed (none skipped, the four Gemma 4 tests among them), `-m olmo` 14 passed and `-m llama` 5 passed. Two earlier `-m hf` runs failed one Gemma 4 test that asks llama-server directly for first-token log-probabilities: the server leaves them out when the token it samples is half a character, and that test's request leaves sampling random. Clarity's own requests don't ask llama.cpp for log-probabilities; the test is fixed in the next release.

### Added
- Label sets: named lists of labels for marking replies, each with a one-line definition, in `local/labels.toml`, which Clarity only reads. A profile names one with `label_set`, `/set label_set NAME` chooses one for a chat (one name: a second word is refused), and `/settings` shows it with its labels. A `local/` folder Clarity can't search is refused like a file it can't read: Settings shows why, and resume's record says `unreadable`. The chat logs the set's labels and definitions in its `conversation` record and in each `/set label_set` record, and a resumed chat uses the logged set, not today's file. A batch run reads the file for each profile, before any model loads, and every conversation of a profile logs that read. Labels keep the order the file lists them in: the TOML spec doesn't promise that order, but Python's `tomllib`, which Clarity uses, keeps it. The set changes nothing a call sends.
- Resume says when the label set in force has changed in `local/labels.toml`, or the file has no such set it can read, and records which in the `resume` record's `label_set_file`.
- A mark whose label isn't in the label set in force is made, and Clarity says so with the set's labels: `/mark` in a chat, and `clarity mark`, which takes the set from the log. The `mark` command's result has `warnings` then. The mark record doesn't change.
- A Clarity older than v0.4.8 refuses a profile that names `label_set`, so it can't resume a chat on one. Nor can it resume a chat whose `/set label_set` is still in force. Any other chat still resumes there.
- `CLARITY_REQUIRE_LLAMA_CPP_DIR`: when set, Clarity refuses a `server.toml` whose `llama_cpp_dir` isn't that folder, links followed. The QA drivers set it to the checkout's `vendor/llama.cpp`, so a `server.toml` rewritten after their check can't choose the `llama-server` Clarity runs.

### Changed
- The terminal quotes a mark's label when it holds a space, a comma or a quote, wherever it lists a reply's labels: `/history`, `/branches all`, `/compare`, the Marked and Unmarked lines, and `/unmark`'s refusal. So `'sunny cloudy'` reads as one label.
- The bookmark's popover offers the label set in force: a button per label, pressed when the reply has that mark, with its definition always in view, then "Another label…" for a label outside the set. "Mark as interesting" isn't offered then. Without a set, the popover gains "Another label…" too. Compare's cards have the same. The page draws the set's labels once per view, however many replies it has. After a mark, the focus stays on the control used, and Tab past the popover closes it.
- The page's message box doesn't send a message whose first word is `/` and a command's name, such as `/mark sunny`: the text stays in the box, and the line above it says where that control is on the page. `//` sends the message with one slash removed, as in the terminal. Other text, `/exit` and `/q` included, is sent as typed. `--json` is unchanged.
- Settings has a Labels group, last before More settings: a button per set in `local/labels.toml`, the one in force pressed, its labels with their definitions, and "Back to …" when the chat changed it. Pressing the set in force again takes an edit to the file. `/settings`' `label_set` gains `sets` and `problem`, read from the file each time; a file Clarity can't read gives `problem` and doesn't stop `/settings`. Reset all puts the set back too. A row of buttons in Settings now wraps at a narrow width.

### Fixed
- The terminal printed a mark's label raw in the Marked and Unmarked lines, `/compare`, `/branches all` and `/unmark`'s refusal, in a chat and from `clarity mark`, so a label holding ESC, typed or read from a resumed log, could rewrite the screen. `clarity chats` printed a log's title and its profile's description raw, and `clarity replay` the call's model name as the log has it. Now no line a chat, `clarity chats`, `clarity mark` or `clarity replay` prints, and no refusal, sends a control character raw. These lines show it as ⟨U+001B⟩, as `/prompt` and `/history` do; a name, a path or a definition quoted in a sentence still shows it as `\x1b`, as before.

## [0.4.7] - 2026-11-28

Live tests on an M2 Max (macOS), 2026-11-27, every tier at commit `e1ee1a1` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 44 passed, `-m embed` 12 passed (bge-m3 on Metal), `-m gate` 1 passed (a first model's gate), `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m browser` 200 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m hf` 30 passed (none skipped, the four Gemma 4 tests among them), `-m olmo` 14 passed and `-m llama` 5 passed.

### Added
- A llama.cpp profile may have a `[steering]` table. Before the model starts, Clarity checks the vector against the model file's own header (its architecture, width and block count), as it checks `config.json` on Transformers, and refuses a vector llama-server can't take as configured: `layers` that leave out a block of the file inside their range, a path with a colon, a comma or a double quote, or a scale whose product with a direction isn't finite in float32.
- A steered llama.cpp profile's model starts with its vector: llama-server gets `--control-vector-scaled` and `--control-vector-layer-range`. llama-server answers unsteered when a vector fails to load, so Clarity hashes the file again before each start, checks after it that the file hasn't changed, and reads the start log for the vector's blocks in the graph, in the lines llama.cpp prints while the model loads, where the model file's own text can't pass for them; a start that fails is stopped with llama.cpp's own lines. The call records `request.steering`, logged and never sent, and the check `steering_start`; `server_start` records `steering`. A call whose steering isn't its server's is refused.
- A llama.cpp chat keeps its steering in force. `/set steering_scale` starts the model again at the new strength, and the strength is the chat's only once that start worked; a refused start runs the old one again. A resume starts at the chat's last strength, a batch run starts a server per strength, and `clarity replay` starts the server each call needs. Replay in a chat refuses a call steered otherwise than the chat's model runs, with the strength to set or, for another vector or other blocks, the conversation to resume.
- Steering and `clarity vector make` run on Gemma 4 (model type `gemma4`) on the Transformers backend. The Transformers backend now checks Gemma 4's `max_position_embeddings`, under its `text_config`, against `ctx_size`, and logs it in the start record; before, it found none at the top level and checked nothing. It loads Gemma 4's text model only: Google's checkpoint also holds an audio and a vision tower, which Clarity's text prompts never reach. The towers stay on disk, the start says so, and `server_start.weights_not_loaded` lists them. Another tensor Gemma 4 doesn't use is refused.
- A third fetch route, `route = "safetensors"`: `clarity fetch` downloads a model's official weights at the pinned commit without converting them, for the Transformers backend and `clarity vector make`. It downloads no pickle and records the sha256 of each file it downloads from the model's repo; `clarity verify` re-hashes them, and a start compares their sizes. A llama.cpp profile on such a model is refused.
- A shipped model, `gemma-4-e4b-official`: Google's own Gemma 4 E4B weights (a 16.0 GB download), at the tokenizer revision `gemma-4-e4b` already uses. It's downloaded on the `safetensors` route, not converted: llama.cpp's converter pins transformers 4.57.6, which can't read Gemma 4's tokenizer config. So it runs on the Transformers backend only. `gemma-4-e4b`'s comment and its row in the reference now say its weights aren't the official ones quantised: they differ by more than Q4_0's rounding.

### Changed
- The Transformers backend loads safetensors only. A folder without `model.safetensors` or its index is an error; before, Transformers would have loaded a `pytorch_model.bin` there without saying so. No shipped model's output changes.
- `steering_scale` is 0, or a number from about 1.2e-38 to 3.4e38 in size, on both backends: float32's normal range. Outside that range, float32 holds the scale as 0 (a call would then run unsteered while its record said steered), as a subnormal llama-server can't read, or as infinity.
- Windows is off the roadmap for now: CI runs the offline tests on Linux and macOS only, and the docs say so.
- `clarity vector make` ends with lines to paste into a profile of the model on either backend, or, for a model fetched on the `safetensors` route, a Transformers profile. A notebook export's note says to apply the vector before recomputing only when a Transformers call was steered: a llama.cpp call ran on a GGUF file, so it can't be recomputed under the same conditions, though its vector is still listed. The export result's new `steered_on_transformers` says which, and the page's Export sheet follows it. The docs no longer say steering runs on Transformers only.
- On every model, the Transformers backend's `server_start` records the tensors it left unloaded in `weights_not_loaded`.

### Fixed
- A `/set steering_scale` on llama.cpp that the vector's checks refused (a changed or missing vector, or a scale too large for float32), or a `/set ctx_size` refused before any start (not a whole number, or a changed vector on a steered llama.cpp chat) or at the size already running on llama.cpp, said the model was starting, then ready, though no start ran and the old one ran on. Now it says only the refusal.
- Setup's last line said to double-click `Clarity.command` on your Desktop even when setup hadn't put it there: with no Desktop, a Desktop it can't write to, or a file of that name it didn't write or can't read. It now says to run the same command again.
- In a short window, the top of a long profile picker or Searching list was cut off by the top of the window. Each list now fits the room above the message box and scrolls.
- The Transformers backend loaded a checkpoint that lacked some of the model's tensors, with those tensors filled at random and only Transformers' warning to say so. It now refuses it, naming the model and the first few tensors.
- The memory and placement checks on llama.cpp read figures from the start log, which also prints text from the model file. A model file's keys or tokens could add memory that wasn't used, or make a start on the CPU pass as one on the GPU. Each figure is now read only from stretches of the log that hold none of the file's text, each starting at a line a real start prints once. A start whose log has two of one of those lines is refused (for the placement's lines, a start that asks for the GPU).
- A message that failed or was cancelled before its reply was offered back, but a failed `/regen` of an edited message's reply took the offer back. A resume of the same log still offered it. Now the chat keeps offering it, as a resume does.

## [0.4.6] - 2026-11-26

Live tests on an M2 Max (macOS), 2026-11-26, every tier at commit `ac19e0f` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 39 passed, `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m browser` 193 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m embed` 12 passed (bge-m3 on Metal), `-m hf` 25 passed, `-m olmo` 13 passed and `-m llama` 4 passed.

### Added
- A conversion's lock entry records the sha256 of the `converter-requirements.txt` its environment was installed from, as `converter.requirements_sha256`, and each call's `model.converted_with.converter` carries it.

### Changed
- The install and the launcher run uv with `--locked` and without the dev group: `uv sync --locked --inexact --no-dev --group setup`, then `uv run --locked --no-dev`. A `uv.lock` that doesn't match `pyproject.toml` stops them instead of being rewritten. Setup replaces a `Clarity.command` that an earlier release's setup wrote, and says it made it.
- The install passes `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `XDG_CACHE_HOME` to uv and setup when your shell sets them, even to an empty value, so the models go where Clarity, started from the launcher, looks for them. uv's installer and git still get only `HOME` and `PATH`.
- The converter's environment uses only a Python 3.13 that uv installed itself (`uv venv --managed-python`), never conda's, Homebrew's or the system's, so upgrading or removing one of those can't change the Python under it. Its `uv venv` runs without `UV_PYTHON_PREFERENCE`, which uv refuses beside `--managed-python`.

### Migration
- An install made by v0.4.2 to v0.4.5 keeps its dev tools. Its old launcher keeps working, without the lock check. For the new launcher, after the steps for moving to a new release, run `uv run --locked --no-dev --group setup clarity setup` in `~/Clarity`, or paste the new release's install command, which finds Clarity at the tag and runs setup; setup replaces its own launcher.
- The converter's environment is made again at the next conversion, with a Python 3.13 that uv installed; where Clarity's `.venv` uses another Python (Homebrew's, conda's), uv downloads one first.

## [0.4.5] - 2026-11-26

Live tests on an M2 Max (macOS), 2026-11-26, every tier at commit `c0a75b1`, the release's last change to its code, tests or install script, with the same counts as at `b958b6e` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 39 passed, `-m browser` 192 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m embed` 12 passed (bge-m3 on Metal), `-m hf` 25 passed, `-m olmo` 13 passed and `-m llama` 3 passed.

### Added
- `clarity vector make PAIRS --profile NAME`: makes a steering vector with a Transformers chat profile, as the average difference between the two sides of contrasting prompt pairs at every block that can be steered. The pairs file is TOML: `description` and `author`, then `messages`, optional `openings` and one `[[systems]]` table per system pair, each with a `positive` and a `negative` system message; every system pair × message × opening is one pair, from 2 to 1,024, in at most 4 MB. Each side is what the profile would send for the pair's message, with that side's system message in place of the profile's and the opening after the generation prompt. Each prompt runs alone, and a read-only hook takes each block's output at the last token, the tensor steering adds to. It writes `local/vectors/STEM-PROFILE.gguf`, a GGUF control vector in repeng's layout with one float32 direction per block, and a record beside it (mode 0600) with the pairs file, every prompt as the model read it and the numbers per block. It prints a readout: the first pair as read, each block's activation size, gap and agreement, and the lines that steer a profile with it at scale 1.0. It refuses, before the model loads, a llama.cpp or text-mode profile, a model of a type steering hasn't been checked on, control-token text in a pair, a prompt longer than the context size, an existing vector and a file name too long to write; and, after the read, a pair whose sides give the same output, differences that add up to zero and an output that isn't finite. The profile's chat warnings print first, a steered profile is read unsteered, and it holds the project lock. The docs no longer say Clarity never makes a vector, and label the `steering_scale = 4.0` examples as a repeng vector's.

### Fixed
- A profile, priming file or other settings file nested about 2,000 levels deep is refused with a sentence instead of a traceback. A log whose logged profile is nested that deep, or holds an integer of over 4,300 digits, is listed without its description, instead of stopping the list of conversations or being listed as unreadable; exporting it for Inspect refuses it as unreadable.
- A `/set` value or a model's `config.json` nested deeply enough to overflow the parser is refused with a sentence instead of a traceback.
- The terminal's status line says "not steered" for a reply on a profile with a steering vector that wasn't steered, as at `steering_scale 0`; the page's facts line already did. It said nothing.

## [0.4.4] - 2026-11-26

Live tests on an M2 Max (macOS), 2026-11-26, every tier at commit `7bdc7d3` (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 35 passed, `-m browser` 192 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m embed` 10 passed (bge-m3 on Metal), `-m hf` 21 passed, `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m olmo` 12 passed and `-m llama` 3 passed.

### Added
- `/set` takes the search keys `search_method`, `min_similarity` and `budget` in a chat, from the next message, so trying the other method or a lower minimum needs no new profile. A message's `found` logs each value with its origin (`chat` when set); a call's `settings` doesn't hold them. `/set search_method words` stops bge-m3. `/settings` lists them with their bases, and `/set NAME` with no value goes back to the base. A text-mode chat refuses them.
- `/set ctx_size N` changes a chat's context size: llama-server starts again at N tokens, and on a Mac Clarity says the GPU memory the model measured. A refused size leaves the old one running. `/settings` shows that memory (`memory` in `--json`), and `/set ctx_size` with no value goes back to the profile's size, or a resumed chat's logged one. Resume takes a chat's `/set` size first, and warns only for a log that holds no size.
- The page's Settings panel has a Documents group in a chat-mode chat: the search method as two buttons, and the minimum similarity and budget as boxes, each with its origin and a way back. Reset all and the picker's count include them.
- The page's Settings panel has a Context row: 4,096, 8,192, 16,384 or 32,768 tokens as buttons. Choosing one starts the model again while the chat stays, then says the GPU memory it measured on a Mac. A refused size shows its sentence under the row and leaves the old size running.
- The README shows the web interface in four screenshots: a reply, Details, Settings and Compare.
- A guide, "When the model doesn't fit", gives the way out of three refusals in a running chat: a message that doesn't fit the context, meaning search's model beside the chat model, and a size that doesn't fit. The guide's context-size section and its troubleshooting line name `/set ctx_size` and Settings' Context row, and say how to replay a call logged at another size in a chat.
- Getting started says how to move `~/Clarity` to a new release and keep your chats, documents and models, for a release that moves neither llama.cpp's pinned commit nor a model's conversion.

### Changed
- An Inspect export of a call with no system message of its own shows the text its chat template wrote of its own before the first message as a system message, markers included, so a template's default system message (OLMo 3's, SmolLM2's) is where people look for it. A template that writes only the first message's header writes none.
- The context-full advice adds "or raise ctx_size". A memory refusal's way out by words says `set search_method to "words"`, the same in a chat and in a run, and it names Metal's "recommended maximum" for the GPU, Apple's own term, not a limit. Replay's refusal at another context size names the size to set. Details shows a call's own context size, with no origin. The page writes amounts of 1,000 or more with separators ("Back to 2,048 (profile)"); boxes, seeds and token IDs keep the plain number.
- A model file whose modified time changed, with its size the same, no longer stops a new chat, a resume or a meaning search with a hint to run `clarity verify`. Clarity hashes it there: if its bytes match, it records the new time in `local/models.lock` and says so in one line (among the start warnings; for the embedder, in the terminal and a run's output, and as a `notice` event in `--json`). Other bytes, or another size, are refused with the fetch hint. Replay and a batch run refuse as before. The profile listing and setup count a file of the fetched size as fetched and never hash it.

### Fixed
- In a text-mode chat, the Searching button says "Searching: off (text mode)". It said "Searching: no documents", though such a chat can't search.
- The side panel starts at its top when it shows another view: Details after Settings, or Details of another reply. It kept the last view's scroll, so Details could open with "What the model got" under the panel's header.
- The page's sheet after an Inspect export no longer says the file is for a Python notebook, read with pandas or checked with the recompute check, none of which reads an `.eval`. Its heading is Export.
- `clarity export`'s line in `clarity --help` says a conversation, not only a run, can be exported for Inspect, and its argument's help says a run is named by its folder or its `calls.jsonl`. The README's Features list now mentions export for Inspect.

## [0.4.3] - 2026-11-26

Live tests on an M2 Max (macOS), 2026-11-26, every tier at commit `5e312c9`, the release's last change before the QA driver's (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 32 passed, `-m browser` 178 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m embed` 10 passed (bge-m3 on Metal), `-m hf` 21 passed, `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m olmo` 12 passed and `-m llama` 3 passed. `-m live` 32 passed again at `8e01d26`, which changed only the QA driver in `scripts/`.

### Added
- `clarity export runs/RUN_ID --format inspect` writes a finished batch run as Inspect logs, one per profile, in `runs/RUN_ID/inspect/`, for browsing and comparing replies in `inspect view`. Each opening is a sample and each seed an epoch; each sample's metadata is the plain export's row for its call, and each reply's marks and notes are its `mark` score. Each log asks the viewer to show its text as written, not as Markdown. It needs the `inspect` extra. `key.json` says which profile made each call, so two profile files with one name each get their own log. A run is named by its folder (one holding `calls.jsonl`) or its `calls.jsonl`; a run whose `key.json` and log disagree is refused. `clarity export ID --format inspect`, or `/export inspect` in a chat, writes a conversation as one Inspect log, `logs/exports/ID.eval`, each reply its own sample; `/export`'s result adds `format`, and the page's `GET /export` serves the newest export in either format. A new guide, "Browse a run in Inspect's viewer", shows how to compare profiles there, see the exact text and add a score later.

### Changed
- A new optional extra, `inspect`, installs `inspect-ai` 0.3.291, pinned exactly, and the 57 packages it needs, for exporting to Inspect. Locking it moves `fsspec` from 2026.9.0 to 2026.6.0 in every install, with the extra or without: `s3fs`, which `inspect-ai` needs, pins its matching `fsspec`. No other locked version moved, and a test now fails if `tokenizers`, `transformers`, `jinja2` or `pypdf` moves outside its own commit.

## [0.4.2] - 2026-11-24

Live tests on an M2 Max (macOS), 2026-11-24, every tier at commit `d90b365`, the release's last change to its code, tests or install script (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 31 passed, `-m setup` 1 passed (setup fetching llama.cpp at the pin and building `llama-server` in a new folder), `-m embed` 10 passed (bge-m3 on Metal), `-m browser` 163 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m hf` 21 passed, `-m olmo` 12 passed and `-m llama` 3 passed.

### Migration
- Fetches now write `local/models.lock`; an entry there wins over `models.lock`. Entries an earlier fetch wrote to `models.lock` are still read. To make the checkout clean again, run `git restore models.lock`, then `uv run clarity verify NAME` for each model you fetched: it re-hashes the file and records it in `local/models.lock`. A model it reports as different, or as not in `models.lock`, needs `uv run clarity fetch NAME` again.

### Added
- Gemma 4 E4B (`gemma-4-e4b`, Apache 2.0), quantized to Q4_0 by llama.cpp's ggml-org, with a profile of the same name that turns thinking off and uses the model's recommended settings. It's the chat model `clarity setup` fetches first. On a Mac it uses about 3.3 GB of GPU memory, plus about 2.3 GB of input embeddings in host memory.
- Replay compares how llama-server was built: the commit, compiler and target from the build line it logs at start, and its list of backends and CPU features, read from the logged start's output, so two builds of one commit made differently are told apart. Earlier logs whose start holds these lines are compared too; a line one side lacks is listed as not recorded.
- `clarity setup` sets up a Mac with Apple silicon and 16 GB of memory or more: it checks the platform and memory first, then the disk, asks once with the sizes before downloading anything, fetches llama.cpp's source at the pinned commit into `vendor/llama.cpp` (a folder it didn't make is left alone), builds `llama-server` (again if the one there is from another commit or doesn't run) with Getting started's lines and a cleared environment, into a build folder it made only and never through a link, then fetches Gemma 4 E4B and bge-m3, puts a `Clarity.command` launcher on the Desktop, and says how to start Clarity next time. Each step says when it's already done, so setup can be run again.
- The install command: on a Mac with Apple silicon and 16 GB of memory or more, `curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/andalibmalit/clarity-chat/VERSION/install.sh | sh` checks the Mac, installs uv if it's missing (its installer checked by sha256 first, and run where it finds `sha256sum` to check uv's own download, or not at all), puts Clarity in `~/Clarity` at the release's tag, and runs `clarity setup` and then the web interface. It writes nothing until its checks pass, and run again it does only what's missing: it finds the uv it installed even in the same Terminal window, and says when an existing `~/Clarity` is at another release, which it doesn't update. Getting started now leads with it; the steps it replaces are under Install by hand.

### Changed
- The repository's history was rewritten on 2026-11-24 to change how AI assistance is credited: each `Co-Authored-By: Claude` trailer became `Assisted-by: Claude Code:<model>`, and the session links were removed. Every commit id changed; no file did. A log made before then records the old id in `client.commit`; the maintainer keeps a map from old ids to new.
- Every fetch records its model in `local/models.lock`, which git ignores, so fetching no longer changes a tracked file and a call logs `client.dirty: true` only for a real edit. The shipped `models.lock` changes only when the maintainer copies entries into it with `scripts/refresh_lock.py`, which refuses an entry `models.toml` no longer pins or one with a path outside Clarity's folder and the home folder (a command's first word, the program that ran it, may be anywhere). A conversion whose GGUF differs from the shipped one, from the same revision at the same llama.cpp commit, is said in one sentence when it's fetched. A fetch refused for a file whose sha256 doesn't match says nothing was recorded in `local/models.lock`, where the entry would have gone.
- AI tools are disclosed in an `Assisted-by: TOOL:MODEL` commit trailer instead of `Co-Authored-By`, which GitHub counts as a contributor ([Contributing](CONTRIBUTING.md#credit)).
- A new dev dependency, `pytest-xdist` 3.8.0 (with `execnet`), so the offline tests can run in parallel: `uv run pytest -n 8 --dist loadfile`. `uv run pytest`, CI and the live tiers still run serially.
- A new dev dependency, `shellcheck-py` 0.11.0.1 (ShellCheck 0.11.0), so the tests check the install script with ShellCheck; `uv.lock` pins it with its hashes.
- `pyproject.toml` requires uv 0.11 or later, before 1.0 (`required-version`), the versions that build Clarity with their own build backend; an older uv would fetch the backend from the index without a hash, so it refuses instead.
- A new `setup` dependency group holds `cmake` 4.4.5 from PyPI, which `clarity setup` uses to build `llama-server` (`uv sync --group setup`); `uv.lock` pins it with its hashes.
- The converter's environment is made in `models/.converter` from `src/clarity_chat/converter-requirements.txt`, which pins every package bge-m3's conversion used with its sha256, and installed with `uv pip install --require-hashes --no-build`, so a package file that doesn't match is refused and nothing is built from source. It's made again if its Python is gone, and a failure says what uv's "Hash mismatch" means. A model name in `models.toml` is one folder name: it can't be empty, start with a dot or contain `/` or `\`, so no model's folder is the environment's or outside `models/`. It was made by `uv run --with-requirements`, which checks no hashes. A model's `converter.command` in the lock is now the three commands: make the environment, install, convert. They run the uv that runs Clarity, so the install command's conversion finds it; the lock records it as `~/.local/bin/uv` when it's under the home folder.
- Replay compares `build_info` without llama.cpp's build number, which counts the checkout's commits: `clarity setup`'s shallow clone says `b1` where a full clone says `b162` for the same commit, so the two no longer differ. A different commit still does. Export's `conditions` hold `build_info` the same way.
- A refusal that ends "fetch it" (a model that isn't fetched, say) names Clarity's folder: "In a new Terminal window, run: cd ~/Clarity && uv run clarity fetch NAME. Then try again."

### Fixed
- When the embedder alone needs more GPU memory than Metal's recommended limit, its refusal no longer tells you to use a smaller chat model or a lower `ctx_size` if a chat server is running; only searching by words helps.
- A llama.cpp folder that isn't a git checkout of its own, inside another repository (`~/Clarity` is a clone), is refused as having no commit git can read, at the server start and before a convert fetch. Before, git found the repository around it, and the refusal named that repository's commit as llama.cpp's.
- A run whose profile searches by meaning tells you to search by words and run the command again, not to start a new chat, when bge-m3 isn't fetched or a server would be over Metal's recommended memory limit.
- A `--root` typed in another letter case than its folder's (`~/clarity` for `~/Clarity`) no longer gets llama.cpp's folder refused as not a git checkout of its own at every start and convert fetch. Git names the folder in its own case, and the check compared the two spellings rather than the folders.
- On a computer that isn't a Mac with Apple silicon, the install command's refusal links Getting started at the release it installs, which has "Install by hand". Before, it linked the copy on the main branch, an older release's without that section.

## [0.4.1] - 2026-11-22

Live tests on an M2 Max (macOS), 2026-11-22, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer), at or after the last commit to change their paths: `-m live` 29 passed, `-m embed` 10 passed (bge-m3 on Metal), `-m browser` 163 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit), `-m hf` 21 passed, `-m olmo` 12 passed and `-m llama` 3 passed.

### Migration
- New chats that search documents search by meaning, which needs `clarity fetch bge-m3`. Chats you resume keep their method. To keep word search in new chats, add `search_method = "words"` under `[documents]` in your own profile (copy a shipped one into `local/profiles/` first).

### Added
- A converted model's entry in `models.toml` can say `weights = "pytorch_model.bin"`, for a model whose publisher ships its weights only in PyTorch's pickle format. `clarity fetch` then downloads that one file too; without the key it downloads no pickle, as before. The key accepts no other value, and needs `weights_sha256`, the file's sha256: `clarity fetch` checks it before the converter loads the file, and a mismatch stops the fetch. Only the shipped `models.toml` has these keys: an entry of yours in `local/models.toml` can't.
- A chat searches its documents by meaning: it finds the parts closest in meaning to your message, using bge-m3 (`clarity fetch bge-m3`) on a second llama-server. `search_method` under `[documents]` chooses `"meaning"` (the default) or `"words"`, and `min_similarity` sets the lowest similarity a part can have. Each document's vectors are kept beside its parts (`vectors-KEY.f32`) and built again when the document or the embedder's setup changes. `clarity document try` searches by words only, and refuses a profile that searches by meaning. A profile can't chat with bge-m3. The embedder is recorded in `local/clarity.json` as the chat's server is, so the next start stops one a crash left. The embedder won't start with a `GGML_*` or `LLAMA_*` variable inherited from your environment, or on a llama.cpp checkout with uncommitted changes, since its setup wouldn't record either. A searched message's `found` logs the method, the embedder's setup, the vectors file's hash and the minimum. A chat you resume keeps the method of its last searched message. `/search` and `/state` say the method (and `/search` warns when bge-m3 isn't fetched), the terminal says when it prepares a document for meaning search (`--json`: `building` events), the line after a message and `/try` give each part's similarity (and `/try`, when nothing reaches the minimum, the closest one), `clarity run` searches each profile by its own method, `/history` summarises a meaning search, and export rows gain `method` and each part's `score`. In the web interface, From documents and Details give each part's similarity, Details names the model and the minimum (and, when nothing reaches it, says so), the Searching chooser's heading names the chat's method, Search it says how parts are chosen (by meaning, with the minimum), Search it warns when bge-m3 isn't fetched, and a refused Send says why in its box.
- bge-m3 in `models.toml`, the embedding model for meaning search, in place of bge-small-en-v1.5. bge-small's file stays on your disk until you delete `models/bge-small-en-v1.5/`.

### Changed
- On a Mac, the memory check counts both of Clarity's servers: when a chat searches by meaning, a chat model's or the embedder's start that would put the two together over Metal's recommended limit is refused, naming both figures. A chat that doesn't search by meaning stops the embedder when it starts, so its memory is free for the chat model.
- The terminal's `/history` and the streamed reply show control characters as `/prompt` has since 0.4.0 (⟨U+001B⟩), so a model's reply can't recolour or rewrite the terminal either; all three also show the line and paragraph separators (U+2028, U+2029) that way. The text sent, logged and exported, `/prompt repr` and `--json` are unchanged.
- A model start is refused, with the existing sentence about banned tokens, when llama-server's startup log holds fewer or more of the model file's keys than llama.cpp says it dumps, so a log cut short can't read as "no banned tokens".
- The converter that `clarity fetch` runs works offline and reads nothing from your terminal, so a model's tokenizer can't download code from another repo or ask a question you can't see.

### Fixed
- Fetching a model with a SentencePiece vocabulary, such as bge-m3, no longer fails in conversion. The converter's sentencepiece is pinned to 0.2.2, because 0.2.3 needs a newer protobuf than llama.cpp's converter allows. `converter-versions.json` and the lock record the version used.

## [0.4.0] - 2026-11-17

Live tests on an M2 Max (macOS), 2026-11-17, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 29 passed and `-m browser` 160 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit) at the last source commit; `-m hf` 20 passed, `-m olmo` 12 passed and `-m llama` 3 passed at the last commit to change their paths, the stream fix.

### Added
- Your own model entries go in `local/models.toml`, with the same keys as `models.toml`; `clarity fetch` and `clarity verify` write their lock entries to `local/models.lock`, and chat, `/profiles` and replay use them as they use the shipped ones. A name in both files is refused. Sentences about one model's entry name its own files.
- Clarity warns, at a conversation's start and on resume, when the chat template can write today's date (it calls `strftime_now`), since the same messages can then make a different prompt on another day. The date isn't pinned; replay sends the logged token IDs.
- A model file that bans tokens from every reply (`tokenizer.ggml.suppress_tokens`, which llama.cpp's converters write for some models, such as Gemma 4 Unified (from `generation_config.json`) and MiniMax (token IDs with zero embeddings)) is recorded on llama.cpp: `server_start` gains `model_file.suppress_tokens` (`[]` for none), and on such a file each call's `backend_settings` lists the ban with origin `model file`, `/settings` shows it (and no longer lists the model's `suppress_tokens` as not applied), and a new `suppress_tokens` check confirms no banned token is in the reply. A list llama-server's startup log doesn't show whole refuses the start. Logs from before v0.4.0, made on a file that bans tokens, don't record the ban, which llama-server applied all the same.

### Changed
- `clarity replay` finds a call's model by its file (the GGUF's sha256; on Transformers, the source weights' repo and revision), so a call still replays on an entry with its file under another name (for one you renamed in `local/models.toml`, after fetching it under the new name), and says which entry it used. When no entry has the call's name or file, it lists the call's pins and how to add an entry. Every replay record gains `model_used`.
- The terminal's `/prompt` shows each control character but newline and tab, and each text-direction control, as ⟨U+001B⟩, so text shown by `/prompt` can't recolour or rewrite the terminal; `/history` and the streamed reply still print text as it is. The text sent and logged, `/prompt repr` and `--json` are unchanged.
- Docs: the llama.cpp build lines no longer download llama.cpp's web UI (`-DLLAMA_USE_PREBUILT_UI=OFF`), which the build otherwise downloads from Hugging Face (the download failed on 2026-11-17); Clarity runs llama-server without it.

### Fixed
- On llama.cpp, a reply or message holding U+2028, U+2029 or U+0085 (characters that some tools treat as line breaks) no longer fails the call with "llama-server sent a malformed stream chunk" and loses the reply. Clarity now splits llama-server's stream on newlines only.

### Output may change
- llama.cpp moves to v1.0.0 (`b1b770d`): check out that commit and rebuild llama-server, as [Getting started](docs/getting-started.md) shows. CPU replies can differ from ones logged with the old build, since CPU flash attention now sums V in float32 (`7f24aac`); replay lists the build as the difference.

## [0.3.2] - 2026-11-17

Live tests on an M2 Max (macOS), 2026-11-17, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 25 passed, `-m hf` 20 passed, `-m olmo` 12 passed, `-m llama` 3 passed, and `-m browser` 160 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit).

### Added
- A chat that searches documents searches each message you send with the words you typed, and adds the best parts that fit the budget to your message, at its start or end. The parts stay with their message: a regeneration reuses them, an edit is searched again, and a part already in the chat isn't added twice. Each searched message's turn records `found`: the words, the documents' builds, the engine, each part added and each match left out with why.
- A missing or unreadable document (one whose `parts.jsonl` isn't the one Clarity built, say), a Python without SQLite's FTS5, or a part holding the model's control token, refuses the call with the way out, every such document named in one refusal, and the message comes back. In the web interface the refusal says "Nothing was sent." with Stop searching it for each document, and a full context offers a new chat with the same documents.
- `/history` shows, under a searched message, the words and the parts added; its `found` gives each part's `page` and `tokens`, and `considered`. `/prompt` gives the call's `found` and `placement`. The terminal says why a part matched as the page does ("in its title: …; in its text: …").
- In the web interface, the attach sheet's **Search it** adds a file to your documents (its Name box filled in; a document of that name is replaced, said before and after) and searches it, and **Searching** beside Settings ticks and unticks what the chat searches (a change applies from your next message; Regenerate keeps a message's parts). A reply to a searched message opens with **From documents** (what was added, each part's rank and why, and what was left out), and Details has a Documents section.
- Adding a file under a name that's taken replaces that document, and Clarity says so before and after. The library holds nothing of yours: search reads `parts.jsonl`, checked against its build ID, so editing `text.md` changes nothing; to change a document, edit your file and add it again.
- A refusal whose way out is adding the file again names that way on each front end: in a chat and `--json`, the chat's command (`/documents add PATH NAME`), `clarity document add FILE --name NAME`, and in the web interface the paperclip's Search it, under the same name. The terminal says what search added after each reply, `/new` and `/profile` say when a chat's own search list isn't kept, and `clarity document try` takes several names before `--profile`.
- `/edit --drop N` leaves the message's Nth attachment out of the edit; in the web interface each attachment Edit keeps is a chip with an × that does the same.
- An export's rows list each searched message's words, documents' builds and the parts added, with their token ranges in the prompt, and the export says it holds those parts' text.
- `/try TEXT` and `clarity document try NAME … --profile P TEXT` show what a message would find, with no model call: the same object a searched message's turn holds, and the refusal a message that found it would meet. `clarity run` with a searching profile searches each opening once for every seed, checks the documents before any model loads, records their builds, stops if one is added again mid-run, and says when two profiles got different parts for an opening, and what differs between them.
- A chat-mode profile's `[documents]` table gains `search` (the documents a chat searches), `budget` (the tokens search may add to a message, default 1,500) and `placement` (`"start"` or `"end"`: where the block of documents goes in your message). In a chat, `/search` lists or changes the documents searched; it's logged as a `search` record and kept on resume; `/documents` lists and adds them; `/state` gains `searching`. A searching chat's suggested start for an attachment leaves the budget free too.
- `clarity document add|list`: the library of documents Clarity will search, in `local/documents/NAME/` (a copy of the file, its text as `text.md`, its parts and a manifest). Clarity says where it writes before and after, builds each document in a temporary folder and renames it into place, and refuses to search a document whose parts aren't the ones it built.

### Output may change
- An HTML file's text (version 2 of Clarity's HTML rules) puts a blank line between block elements and turns `h1` to `h6` into `#` headings, so a saved web page gets paragraphs, and in your documents titled parts. Its tokens differ from v0.3.1's for the same file, and its lines are numbered differently, so a range such as `lines 1-20` picks different text. Old logs and replay are unaffected: a call replays its logged IDs, and a resume reads the logged text.

### Changed
- The refusals for a file Clarity can't read say "use that copy" rather than "attach that", since the same file can now go into your documents too.

## [0.3.1] - 2026-11-15

Live tests on an M2 Max (macOS), 2026-11-15, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 23 passed, `-m hf` 19 passed, `-m olmo` 12 passed, `-m llama` 3 passed, and `-m browser` 150 passed (the web interface in Chrome; CI also runs it in Firefox and WebKit).

### Added
- A chat-mode profile's `[documents]` table sets the line that goes before attached documents in your message (`framing`) and the first line of an excerpt (`excerpt_marker`); `""` means none. Attaching arrives with this release's commands.
- `/attach PATH` attaches a file to your next message, whole if it fits; `/attach PATH pages A-B` or `lines A-B` attaches an excerpt, and `/attach PATH check` counts it without attaching. `/attach` lists what's waiting and `/detach [N]` removes it. A file that doesn't fit is refused with the numbers, the start that still leaves room for your message, and how far the start that fits goes; one that surely doesn't fit isn't counted whole ("needs more than N tokens"), so a huge text or an amplifying PDF is answered in seconds. `/state` gains `pending` and `reading`, and `/history` lists a message's attachments.
- `clarity chat --attach FILE` (repeatable, with `--profile` or `--resume`, and with `--json`) attaches files to your first message. They're read before the model starts, so a file that can't be attached stops Clarity before a long load. The terminal says "Reading NAME…" while a file is read, shows what's waiting before each prompt, and says when quitting drops attachments that were waiting; `--json` gets a `reading` event and `/quit`'s `dropped`.
- In the web interface, the paperclip beside the message box attaches a file: a sheet shows what it costs and what it leaves, and offers it whole, in part (preselected so a first question still fits) or in a new chat; the attachments waiting show as chips. The paperclip waits while a command runs and, with a text-mode profile, says why before the file picker opens. Your sent message lists its attachments with what each cost when attached, and Edit says what it keeps; Details highlights the framing line and documents Clarity put in your message apart from the template's text, and lists each attachment with where its block sits. The sheet says what its suggested range leaves room for, that a PDF's pages count from the file's first page, and opens a PDF's or web page's extracted text; Details lists the framing line and each attachment with its tokens. A send that doesn't fit says by how many tokens and what to do (shorten the message, remove an attachment it had, start a new chat, or lower max_tokens); its text and attachments come back. `POST /upload` takes the file's bytes into memory (the page attaches by upload ID, never by path).
- For log and `--json` readers: a message sent with attachments has `attachments`, `framing`, `framing_origin` and `placement` on its `turn` record, and a `special_tokens_in_content` entry names the attachment the text is in. `/new`, `/profile` and `/resume` results gain `dropped`, the attachments that were waiting. A turn without attachments is written as before. The message's `message_spans` entry gains `added`, where the framing line and each document's block sit in the prompt; an export's rows gain `attachments`, and its result says whether the file holds attached documents' text (`attachments`, true or false), as the export's message does.
- A new dependency, `pypdf` 7.1.0, pinned exactly, to read the PDFs you attach to a message. Its version can change the text extracted from a PDF, so a bump comes in a change of its own, as for `tokenizers`, `transformers` and `jinja2`.
- Compare's cards have the thread's bookmark: mark a reply, or note it, without leaving Compare.

### Output may change
- Conversions (`clarity fetch` on the convert route) now run in an isolated environment: llama.cpp's pinned converter requirements on a fresh base. Run from Clarity's folder, the converter's environment was built on Clarity's own `.venv`, so Clarity's packages and source were importable behind the pinned ones. The pinned versions were the ones imported either way, so existing GGUFs are expected to be unchanged; a refetch would show any difference as a different sha256.

### Fixed
- In the terminal, a message that's too long for the context, or whose call fails, comes back in the input to edit or send again, as a message stopped before its reply does. An edit comes back as `/edit TEXT`, so Enter edits again.
- `/say` with no text refuses with "Type a message to send." instead of its usage line. `/state` gains `mode`; `/prompt` gains `prompt_attachments`, so Details lists a failed or edited message's attachments.
- In the terminal, a message that starts with "/" (typed as `//…`, `/say /…` or `/edit /…`) and is stopped before its reply starts comes back in the input still escaped, so sending it again sends the message instead of running a command.
- In the web interface, Send with an empty box says "Type a message to send.", and the chat's title and the profile picker, while they wait for a reply or a command, say why when pressed instead of telling only a screen reader.
- `clarity fetch` records the converter's package versions as the converter imports them. A package installed both in llama.cpp's pinned overlay and in the environment under it was recorded at the lower one's version, so `models.lock` said transformers 5.22.2 and numpy 2.5.4 where the converter ran transformers 4.57.6 and numpy 2.2.6. The conversion itself was right. A model already in `models.lock` keeps its old record until it's fetched again.

## [0.3.0] - 2026-11-15

Live tests on an M2 Max (macOS), 2026-11-15, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 19 passed, `-m hf` 18 passed, `-m olmo` 12 passed, `-m llama` 3 passed, and `-m browser` 86 passed (the web interface in Chrome).

### Migration
- For `clarity chat --json` readers: a `/chats` row's `conversation_id` is now the ID inside the log; the log file's name, which `/resume` and `clarity export` take, is the new `log_id`. They're the same for a log Clarity wrote that wasn't copied or renamed, so a script that passed `conversation_id` to `/resume` keeps working for those, and should pass `log_id`. `/state` gains `log_id`, `start` and `reply_end`, and `text` events gain `at` and `end`; readers that ignore unknown keys need no change.
- Exports are named by their log file: an export of a copied or renamed log is now written under its own name, beside any export written before under the conversation ID, which stays as it was.

### Added
- Llama 3.1 8B, Instruct and base (`llama-3.1-8b-instruct`, `llama-3.1-8b-base` in `models.toml`), with the profiles `llama-3.1-8b-chat` and `llama-3.1-8b-base`, which take Meta's recommended temperature and top_p (`use_recommended`). Meta gates the repos: accept the licence on each model's page and run `uv run hf auth login` before `clarity fetch`; Clarity never handles the token. The chat template starts every chat with a system header dated 26 Jul 2024, its fixed default, which `/prompt` shows. Live tests: `pytest -m llama`.
- `clarity ui`, a web interface on `127.0.0.1:8765` over the same commands as `--json`. It prints a link with a secret made for this start and opens it through a private file; the page reads the secret from the link's fragment, keeps its event stream and joins a reply after a reload. When the connection drops, the page says Clarity isn't answering and keeps trying until it answers. It ships:
  - The top bar and the Clarity menu (New chat, Help and docs, About Clarity, Quit Clarity, which stops a reply first); the picker, with every profile under its model; the row under the message box (the model and profile, "Settings · N changed", the context figure); a model starting, a refused start with the backend's sentence whole, and a new chat with its start warnings; and pages for a tab with no link, a second tab ("Use it here") and a stopped Clarity (Quit, or Ctrl-C in its terminal), with an unexpected error shown whole.
  - The thread: messages as plain text; Send, the reply as it's written with "Writing…" (or "Writing reply 2 of 3") and Stop (or "Stop the rest"); Edit on your last message and a counter to step through its versions; Copy, Regenerate and marks and notes on each reply; the facts line with every call flag; and a failed or refused message with the backend's sentence whole, its text back in the box, "Try again" after a failed Regenerate, and "Start the model again" when the model's server has stopped (a refused restart shows llama-server's output).
  - Details, for any reply or failed call: the exact prompt as text, with its whitespace shown, or as token IDs; how the reply stopped, how long it took and what ran; the checks, a failed one first; Replay with Stop and its result, with what changed since the call, what the log couldn't compare and the replay's own flags; the settings as logged; Probabilities, which shade the reply token by token and show each token's chance and alternatives, or say why there are none; and the whole call record. A call logged before Clarity recorded which text the template wrote shows its prompt unhighlighted and says so.
  - Branches: every branch end, newest first, with where it came from, and the replies you marked, each one click from being shown; "Branches N" in the top bar once a chat has two.
  - Settings: every setting with its value, where it came from and a line on what it does; sliders and boxes that send `/set`; one way back on each changed row, and Reset all; a steered profile's vector, hash, blocks and strength; and the controls waiting, with the reason, while a reply is written.
  - Chats and the title menu: every chat under Today and Earlier, the open one marked; picking one reopens it and says how many things differ today, with "Show what changed"; a chat that won't open says why under its row, and the open chat stays; Rename in place; and Export for a Python notebook, whose sheet says where the file is, what it holds and what to send with it, with Download, or why it wasn't written, with Try again.
  - Replies and Compare: every reply to a message with only what differs and where its branch went, "Show this reply", More replies, "Again with the same N seeds" after a setting changed, and Compare, which lines up replies with the same seed and marks where they part, or shows cards and warns when both the seed and a setting differ.
  - Appearance: five themes (Notebook, Neutral, Sky, Space, High contrast), light, dark or the system's, and a Motion switch for Sky and Space's scenery, off by default when the system asks for reduced motion; kept in the browser, not in a file. Keyboard: Enter sends, Shift+Enter starts a new line, toolbars and the replies' rows move with the arrow keys, and focus returns where it came from. Narrow windows keep every control.
  - Its fonts, Rasa and IBM Plex Sans and Mono, as their publishers' unmodified files under the SIL Open Font License, each family with its licence (`web_static/fonts/`). Nothing loads from the network.
- `/chats` and `/profiles` answer at once, even during a reply, and `/settings` and `/prompt` do while a reply is written or replayed, as `/state` and `/cancel` do; with `--json` they run as soon as they're read. `/state` also gives `log_id`, the name `/resume` takes, which differs from the conversation ID for a copied or renamed log.
- `/resume`'s `differ`: the item for facts changed since the last call also gives `call` and `changes` (the resume record's differences), so a reader can list each change.
- `text` events carry `at` and `end`, the piece's place in the reply, and `/state` gives `reply_end`, so a reader that starts mid-reply joins the stream without dropping or repeating text.

### Changed
- Every sentence that says to fetch or verify a model gives the command as it runs: "In a new terminal window, in Clarity's folder, run: uv run clarity fetch NAME. Then try again." (a lock entry from other settings, a missing file, no recommended settings, a tokenizer not in the cache, a changed weights file).
- `/chats` rows give `log_id`, the log file's name that `/resume` and `clarity export` take, and `openable`; their `conversation_id` is now the ID inside the log (it was the file's name, which differs for a copied or renamed log). `clarity chats` lists the file's name. `/resume` takes a name with dots after its first character, such as `chat.v2`, as export does.
- The base profiles' descriptions (`5-raw-base`, `llama-3.1-8b-base`) say "the base model, not tuned for chat" for "the untuned base model". Resuming an older chat on `5-raw-base` reports that the profile file has changed; the chat still uses the profile as logged. After a resume with nothing different, the terminal says "Nothing Clarity checks differs from when this chat was written."
- Four sentences read the same in the terminal and the page: a model that isn't fetched says "In a new terminal window, in Clarity's folder, run: uv run clarity fetch NAME. Then try again."; a message that doesn't fit ends "Start a new chat, or lower max_tokens."; "Stopped before the reply started." and "Replay stopped: nothing was compared or logged." say stopped, as the Stop button does. `clarity ui` adds "Keep this window open while you use Clarity."
- Exports are named by their log file (`logs/exports/ID.jsonl`, ID as `clarity chats` lists it), not by the conversation ID, which a copied log keeps, so a copy's export no longer replaces the original's. A log file whose name Clarity wouldn't write needs `clarity export --out`.
- The reference's checks after each call are a table that also says what each failure means, and covers `generation_config`, `steering` and the older `server_props`. Details in the web interface uses the same words.
- New dependencies for the web interface: `starlette` and `uvicorn`. Tests of the web interface in a browser use `pytest-playwright`, in its own dependency group (`uv sync --group browser`); a normal install doesn't get it.

### Fixed
- `clarity ui` prints its link at once when its output goes to a pipe or a file (`clarity ui | tee`, a script), not only when Clarity exits.
- A model file that's gone when its llama-server starts now says which file and how to get it back ("The model file PATH is missing. In a new terminal window, in Clarity's folder, run: uv run clarity fetch NAME. Then try again."), instead of an unexpected FileNotFoundError.
- `clarity fetch` of a gated repo you have no access to stops with what to do (accept the licence on the model's page, then `uv run hf auth login`), not a traceback.
- After a stopped server, the terminal's "/resume ID starts it again" names the log file, which `/resume` takes, not the conversation ID; they differ for a copied or renamed log.
- A failed start of the open chat's own model ("Start the model again", a `/replay` or `/new` on the same profile after its server stopped) no longer tries the same start a second time and then drops the chat: the chat stays, with its model stopped (`status: stopped`, whether the backend or the configuration refused), and the error is that sentence alone, so you can try again. A llama.cpp start that's refused before launching (llama.cpp moved or rebuilt) now leaves the model stopped, not ready with no server.
- A read (`/history`, `/branches`, `/compare`, `/prompt`, `/probs`, `/settings`) that meets a record it can't use is refused, and no longer ends the session with an unexpected error. The sentence gives the exception and says what can cause it: "Can't read this chat's records (KeyError: 'output_ids'). A log another program wrote or edited can cause this; if not, it's a bug in Clarity." `/resume` and export say the same, where they said "a record lacks or mangles …".
- A hand-edited `recommended` entry in `models.lock` that isn't a table of values is refused when the model starts, naming `models.lock` and the model, where `/settings` blamed the chat's log for it.
- A replay (`/replay`, `clarity replay`) of a call whose record lacks a field it needs (any of the ten it reads, such as the request, the reply's text or IDs, or the stop type) is refused before anything starts, naming it, where it ended the session with an unexpected error.
- In the web interface: a reload after an unexpected error shows the error again, not the plain stopped page; Enter while a reply is written or a Replay runs says it waits, beside Send, and keeps the text; a message, start, rename, reopened chat or restart whose request drops says so, and a dropped message gives Send back; a page that another tab has taken over, or whose secret is gone, no longer also says Clarity didn't answer; and the panel shows the Details you clicked, and stays closed once you close it, whatever redraw or view lands after.
- The web interface says a read's refusal without the terminal command's name ("Can't read this chat's records …", not "/probs: Can't read …"), as it already did for `/set`'s; the terminal keeps the name.

### Security
- A page left open after Clarity stops neither draws nor loads what another program on its port sends: `/state` gives `start`, a random value made for each start, and the page stops at any other.

## [0.2.3] - 2026-11-14

Live tests on an M2 Max (macOS), 2026-11-14, at the release's code (built in the sprint to 1.0, so these were run by the build, not yet by the maintainer): `-m live` 19 passed (including the backend contract and a llama-server killed between two calls), `-m hf` 18 passed, `-m olmo` 12 passed.

### Added
- The shipped profiles have descriptions. Because the profile's whole file is logged and compared, resuming an older chat on one of them reports that the profile file has changed; the chat still uses the profile as logged.
- A profile can have a one-line `description`. `clarity chats` shows it after the profile's name.
- `/prompt`, `/mark`, `/unmark`, `/note` and `/replay` can name any call in the conversation by its ID, for example `/note call-3f9a1b2c4d5e was better`; without one they act on the current reply, as before. A failed call can be read by its ID with `/prompt`, live and after a resume. `/replay` with anything else after it is now refused (it ignored its argument).
- `/probs` can name a call by its ID, and its `--json` result gives every token's text and place in the reply, with its alternatives' texts. Without probabilities, it adds a `reason` code beside the sentence.
- `/regen same` makes your last message's replies again with the same seeds, under the current settings: after `/set`, it shows what the change does with the randomness held fixed. A `/regen` after it uses the highest seed used so far plus 1, which is the same seed as before for every older log.
- `/compare [CALL_ID]` shows the replies to a message side by side as data: grouped by their settings, what's the same in all, and where two replies with the same seed but different settings part.
- `/branches all` lists every branch end in the conversation, newest first, with where it left the rest and whether it went on from there, and every marked reply with its note.
- `/state` says where things are, at any moment: the conversation, its turns, the command running and the reply so far, your last message if its call failed, and what's loaded. Like `/cancel`, it runs during another command; with `--json`, both run as soon as they're read.
- `/profiles` lists every profile you can start, with its model, backend and description, whether it's steered and whether its model is fetched. A profile that doesn't load is listed with the reason. It runs before any conversation, so a script or the web interface can offer a choice.

### Changed
- When llama-server has stopped between calls, the next call says so and sends nothing; it said "connection failed". A `status` event marks the model stopped, and resuming the conversation (`/resume ID`, which the terminal suggests) starts it again. Resuming the chat that's open writes a `resume` record, as any resume does.
- A reply whose record has no timings, such as a llama.cpp reply cancelled mid-stream, shows "time unknown" in its status line, not "0.0 s".
- Sentences you can meet outside the terminal no longer name commands: the context refusal, the control-token, template_kwargs and not-applied warnings, a failed profile switch, the replay refusals and the busy refusal. `/probs` words each reason it has no probabilities on its own: llama.cpp, switched off, or a stopped reply. Usage errors still name their command.
- `/prompt`'s header says whether the prompt starts with the start token (BOS), read from its token IDs, and whether Clarity added it. A chat template can write its own, as Llama 3.1's does, which "no BOS prepended" didn't show.
- `/export` names each vector the calls were steered with, and those calls (`steered`).
- `/settings` lists what the Transformers backend can't apply at the current values, so it's right before the first reply and straight after a `/set`; it showed the last call's list. A setting changed with `/set` also gives the profile's own value, and the result names the model (`model_name`).
- `/prompt` returns the call's replays, read from the log, so a replay's result shows again after a resume. `/resume` returns `differ`: how many things differ today and the sentences that say what, the same ones the terminal prints.
- The `status` event for a model starting names the profile, not its file's path.
- Call records returned by commands are the records as logged, with their `time` and `schema_version`, so `/prompt` gives the same answer before and after a resume.

### Output may change
- The default seed is 42, not `"random"`, so on the same machine and build the same message, history and settings get the same reply. A profile that sets no seed now uses 42; `seed = "random"` still draws one per call. A batch run's seeds start at 42, not 333. Resuming a chat that drew random seeds by default shows the seed among the settings that differ today.

## [0.2.2] - 2026-11-11

Live tests on an M2 Max (macOS), 2026-11-11, at the release commit: `-m live` 17 passed, `-m hf` 17 passed (Transformers refuses MPS with `PYTORCH_ENABLE_MPS_FALLBACK` set, on the real device; steering SmolLM2 with a real repeng vector on the CPU and MPS: a zero vector changes nothing, the vector changes the reply, a cancel leaves the model unsteered, a replay after a reload is identical, and a steered export recomputes with a gap of 0 under `applied`), `-m olmo` 12 passed (the same steering checks on OLMo 3 7B Instruct on MPS, including a reply that ends on its end token).

### Added
- Steering on the Transformers backend: a profile's `[steering]` table names a vector file made by another tool, pinned by its sha256, and `steering_scale` in `[settings]` sets how strongly it's added. `/set steering_scale` changes it between replies without reloading. The vector is checked against the model before the first message. A llama.cpp profile with `[steering]` is refused for now.
- Each steered call records its vector's file, sha256, scale and blocks in `request.steering`, and checks that every forward pass ran each steered block once (`checks.steering`). Replay applies the same vector, and refuses if the file is gone or changed. Clarity before v0.2.2 ignores `request.steering`, so it replays a steered call unsteered.
- `/settings` shows a steered profile's vector (file, sha256 and blocks), and the status line after a steered reply ends with `steered ×S`. The `--json` `settings` result carries `steering`.
- The export records each call's steering, or `"none"`, and steering joins its conditions, so a change of scale starts a new group. The recompute check compares the export's steering with what `clarity_chat.steering.applied` has added to the model.
- `clarity_chat.steering` reads a steering vector made by another tool, such as repeng (llama.cpp's control-vector GGUF), checks it against its pinned sha256 and the model, and applies it to a loaded Transformers model in a notebook: `load`, `check` and `applied`. Clarity never makes vectors.

### Fixed
- `clarity chat --json` read its input one byte at a time, about half a second of CPU per megabyte of commands. It now reads whatever has arrived, up to 64 KB at a time.
- A setting in a log holding an integer too large for a float (a hand-edited log, say) made resume and replay stop with an `OverflowError`. It's now refused like any out-of-range value.

### Changed
- numpy is now a declared dependency (it was already installed with transformers): steering reads and applies vectors with it.

## [0.2.1] - 2026-11-11

Live tests on an M2 Max (macOS), 2026-11-11: `-m live` 17 passed (including a quantized copy that repeats and replays, and converting twice to the same file), `-m hf` 13 passed (greedy output identical on llama.cpp and Transformers; logged probabilities equal a step-by-step recompute on the CPU and MPS, and the recompute check gives a gap of 0 with the same model), `-m olmo` 11 passed (OLMo 3's logged probabilities equal the recompute check's own loop on MPS). All three again after the last replay fix, with the same results.

### Security
- A model folder whose config names its own Python code made Transformers ask on the terminal whether to run it, and a "y" typed in the chat would have. Clarity now refuses such a model with a clear error and never runs a model's own code. With `--json`, the question also broke the event stream.
- Resuming a log whose profile path or name leads outside the project folder no longer reads that file; the resume says so instead. A log is untrusted input.
- A profile's `{ file = "PATH" }` could name any file on your computer, which then went into the prompt and the log. A profile from someone else could use that to put, say, a private key into a log you might share. Prompt files must now be inside the project folder.
- Logs, llama-server's output logs and a batch run's files are now created readable only by you on Linux and macOS (mode 0600). They hold private conversations and were readable by other accounts on the machine. Files from earlier versions keep their mode; `chmod 600` changes them.
- `clarity replay --logged-flags` passed a log's flags to llama-server unchecked, and Clarity's own `--host 127.0.0.1`, `--no-slots` and `--no-webui` came before them, where a later flag wins. A shared or hand-edited log could make the replayed server listen on the network, re-enable `/slots` and the web UI, add a key, or turn on its shell tool. Logged flags now get every check `server.toml`'s get, and Clarity's own flags come last.

### Added
- `clarity_chat.recompute.check(export, model)`, for a notebook: lists each condition that differs between an export and the loaded model, and, for replies logged with `logprobs`, recomputes their probabilities step by step and reports the largest gap and how many top choices changed.
- `clarity export ID` and `/export` write a conversation to `logs/exports/ID.jsonl` for a notebook: a header with the conditions its calls were computed under, then one line per reply with exact token IDs, message spans (worked out and checked for older logs), marks, notes, settings and facts.
- Each call records `message_spans`: where each message, and the text the chat template or profile wrote around it, sits in the prompt, in characters and in tokens. A template that rewrites a message gets none for that call, with the reason.
- Token probabilities on the Transformers backend: the `logprobs` setting (0 to 20, off by default) records each reply token's log-probability and its N likeliest alternatives, from the model's raw scores before any sampler. `/probs` summarizes the current reply's least likely tokens. A llama.cpp profile refuses the setting until v0.4.0.
- `/regen N` makes N more replies to your last message, each a new branch with its own logged seed. With `--json`, a `reply_start` event (`k`, `n`, `seed`) comes before each.

### Fixed
- Replay and resume counted a machine value that one side couldn't read (the chip's name, which a sandbox hides) or didn't record (a newer key) as a difference, so an output that differed for no recorded reason wasn't flagged `unexplained_difference`. Such values are now listed under `not_recorded`.
- With `--json`, Clarity aborted when it quit while its input was still open, as a script's usually is: "Fatal Python error … daemon threads" and exit status -6 (SIGABRT) instead of 0 or 1. It now exits with its own status.
- Resuming a hand-edited log whose turns' parents formed a loop could hang. Resume and export now refuse a log whose turn names a parent that isn't an earlier turn, and name that turn.
- With `--json`, an unexpected error in a command (a bug, or a full disk) ended the session with a traceback and no `error` event. It now sends an `error` event naming the command and the error, quits, and exits with status 1. A line nested too deeply to parse stopped Clarity reading input; it's now an `InputError` like any other line that isn't a command.
- Replay and resume of a call whose log lacks its `server_start` record (a trimmed or hand-edited log) compared the wrong backend's facts and reported empty ones as differences, which could hide an unexplained difference. The call's own backend now decides, and what the log lacks is listed as not recorded.
- A Transformers replay judged its stop type, and recorded `eos_token_id`, from the end tokens in today's model files rather than the logged ones it was generated with. A model revision that changed only `generation_config.json` made an identical replay report `stop_type: none`.
- `/say` in the terminal sent its text with the spaces at its start and end removed, while a plain line and `--json` sent them; now all three send the text exactly. Through `--json`, spaces around another command's arguments made `/set` name an empty setting and `/mark` store a label `/unmark` couldn't find; they're now ignored, as in the terminal.
- If llama-server had to restart for `/replay` (it had stopped, or its model file was fetched again) and the restart failed, the next message crashed the chat. Now the conversation's model starts again, or the chat says to start a new conversation.
- In the terminal, Ctrl-C during a call cancels it wherever the call is. Before, it cancelled only while the reply streamed; at any other moment (building the prompt, the checks after the reply, computing token probabilities) it quit the chat, and the reply on screen could be missing from the log. During a command that can't be cancelled, such as a model start, Ctrl-C still stops Clarity.
- The Transformers backend refused models whose `generation_config.json` lists no end token (OLMo 3 base) or that ship none (Qwen3.5-9B). It now takes the tokenizer's end token, says so at start, and logs where the IDs came from (`server_start.eos_token_id_from`); `/settings` shows it.
- A model fetched again while its llama-server was running kept the old server, so calls ran the old file while the record named the new one. A server is now kept only if its file is unchanged (same inode, size and modification time); otherwise it restarts.
- `server.toml` now accepts only a fixed list of flags, the ones it ships with, and refuses any other. Before, it refused a list of known-bad flags, so flags such as `gpu-layers` (another name for `n-gpu-layers`), `grp-attn-n`, `override-tensor`, `special` and `docker-repo` were passed to llama-server.
- On Windows, `clarity chats` or `clarity replay` with output sent to a file or a pipe crashed on a title or reply the system's code page can't hold, such as Japanese or an emoji. Redirected output is now UTF-8 on every system.
- A v0.1.0 log that was resumed and continued still said its head was a guess at every later resume. It says so now only until a newer Clarity logs a message or a head move in it.
- If llama-server's startup log had no end-of-reply line (a llama.cpp update could change it), `model_file.eog_tokens` recorded an empty list, which reads as "no end tokens". It's now null, and `/settings` says the tokens weren't found.
- After a resume, each call recorded the model's `recommended` values from today's `models.lock`, while its settings came from the log. If a later fetch had changed them, a setting with origin `model` didn't match the `recommended` beside it. A resumed conversation's calls now record the logged values.
- A batch run (`clarity run`) logged a call's flags, such as `incomplete_output_ids`, but didn't show them, so a flagged sample went unnoticed unless someone read `calls.jsonl`. Each flagged call is now named on screen with its flags (never its reply).
- `server.toml` accepted `false` for `kv-unified`, `no-kv-unified` and `no-jinja`, which left the flag out so llama-server's default applied. It also accepted `threads` or `threads-batch` of 0 or less, which llama-server reads as every core. Both are now refused.
- `server.toml` now refuses every adapter and control-vector flag. Before, only `lora` and `control-vector` were refused, and `lora-scaled`, `lora-init-without-apply`, `control-vector-scaled` and `control-vector-layer-range` were passed to llama-server. A reply made with one of them has the flag in its `server_start` record.
- A replay flagged `text_differs_from_ids` now logs `decoded_output_text`, as the call does.

### Changed
- The `2-system` and `3-primed` profiles and their placeholder files, `prompts/system.txt` and `prompts/priming.toml`, are gone. They only held placeholder text. Put your own system prompt or priming in a profile in `local/profiles/`; `docs/guides.md` shows both.
- `clarity chat --json` with a `--profile` or `--resume` that fails now sends the error and quits with exit status 1, as the terminal does. It used to carry on with no conversation and exit 0.
- A llama-server built from a commit other than the one `server.toml` pins is now an error at start, not a warning. The binary is what runs, and a checkout at another commit was already an error.
- After each call, Clarity checks that the llama-server process it started is still running, in place of a second `/props` request. `/props` is still checked once after start; nothing can change a running server's model or context.
- Replay and resume compare one more fact, `end_tokens`: the IDs a reply stops on. The backends can differ here (llama.cpp also stops on tokens it recognizes by name), and the difference is now shown rather than hidden. Logs from v0.1.0 made with llama.cpp list it under `not_recorded`; v0.2.0 llama.cpp logs and every Transformers log already hold it.
- `/history`, `/mark`, `/unmark`, `/note`, `clarity mark` and `clarity note` read only the records they need, not every call record, which made them 3 to 5 times faster on long logs in a measurement on made-up logs of 45 to 225 MB. A damaged line of another type no longer stops them; resume and replay still refuse it.
- Docs: the README, the design doc and the citation abstract now state the limits of their claims: replay covers completed calls, the same-output tests ran on two model families on one Apple Silicon Mac, and "No silent fallbacks" names its two flagged cases. The README, the package description and the citation title now share one tagline.

### Migration
- In a chat and through `--json`, `/resume` takes a conversation ID and `/profile` a profile name; a path is refused. Commands will also come from the browser in v0.3.0, which mustn't make Clarity read any `.toml` file or append to any log. `clarity chat --resume PATH` and `--profile PATH`, which you type, still take paths.
- With `--json`, the `regen` command's result is now `{"replies": [{"call", "warnings"}, …]}`, also for a plain `/regen`, in place of one `call` and `warnings`. Read `replies[0]` where a script read the result itself.
- The check after each llama.cpp call is renamed: `checks.server_props` is now `checks.server_running` (with `exit_code` when the process has exited). `checks.not_echoed` is gone: it could never fail, and the same list follows from the logged request and `generation_settings`. A reader that looks for either key finds it missing in new logs.

## [0.2.0] - 2026-11-10

Live tests on an M2 Max (macOS), 2026-11-10: `-m live` 15 passed (including crash cleanup against a real llama-server), `-m olmo` 7 passed, `-m hf` 7 passed (greedy output identical on llama.cpp and Transformers), `-m embed` 5 passed: bge-small's embeddings were bit-identical back to back, after a restart, whatever else the request held, and on the CPU at a fixed thread count (and between 8 and 4 threads, 0 of 25 vectors differed).

### Security
- llama-server now needs a random key, new at each start, so a web page in your browser can't send it requests. Its `/slots` endpoint and built-in web UI are off. The key is never logged.

### Added
- The tokens that end a reply, as llama.cpp read them from the model file, are logged with each server start and shown in `/settings`.
- Each server start logs how many pieces llama.cpp split the compute graph into, and replay compares it. A change between a call and its replay can mean work moved between devices.
- The status line after each reply shows how much of the context the conversation now uses, such as "context 12,400 of 32,768".
- A `template_kwargs` key that the chat template never reads, such as a misspelt one, is now a warning when the conversation starts, and is logged. Before, it changed nothing silently.
- `/say TEXT` and `/cancel` chat commands, for scripts. All chat commands now come from one table, which `/help` lists.
- If Clarity is killed or crashes, the next start stops the llama-server it left running, after checking that the server's port answers with its key and model. On Linux and macOS, SIGTERM and a closed terminal now stop the server too.
- `clarity chat --json` runs every chat command from a script or another program: commands in as JSON lines, and events out, including every log record as it's written. `cancel` works while a reply is being written.
- `clarity chat --resume ID` and `/resume ID` continue a logged conversation with its profile, settings and context size as logged, and say what differs today, including whether the current prompt still renders to the same token IDs.
- `clarity chats` and `/chats` list your conversations, newest first, with a title: the first words of the first message, or one you set with `/title`. No model is asked for a title.
- `/set NAME VALUE` changes a setting for one chat, checked like a profile's value and logged with origin `chat`. `/settings` shows it.
- `/history` shows the conversation so far on the current branch, with each reply's marks and notes, so a script or the web interface can draw it without reading the log.
- `/branches` lists where a conversation branches, and `/switch TURN_ID` goes to another branch. Every move of the current turn other than a new reply (undo, switch, a failed call) is logged as a `head` record.
- `/unmark [LABEL]` and `clarity mark --remove` take a mark back. A new note on a reply replaces its note, and Clarity says so. `/mark` and `clarity mark` without a label mark the reply `interesting`. Marks and notes now have IDs; the log keeps every one and records removals and replacements.
- A log line cut off by a crash or a full disk no longer makes the log unreadable. The next write ends it and adds a `torn_line` record naming it, and Clarity says so; the cut line is kept as it was.
- Only one `chat`, `run` or `replay` runs in a project at a time; a second one stops and says which process is running.
- Your own profiles go in `local/profiles/`, which git ignores, next to the shipped ones in `profiles/`. A name in both folders is an error.
- On a Mac, a context size whose memory doesn't fit on the GPU is refused, with the figures. Every server start logs its memory use.
- `ctx_size` in a profile sets its context size; profiles without it keep `ctx-size` from `server.toml`. Replay runs a call at the size it was logged with, and a size above the model's training context is refused instead of quietly capped.
- A call can be cancelled from any thread, which the web interface and `clarity chat --json` will use. Each cancelled call logs `cancelled_during`: `prompt` or `reply`.
- `clarity mark LOG CALL_ID LABEL` and `clarity note LOG CALL_ID TEXT` label or annotate any logged reply after the chat, without starting a model. Marks and notes now record whether they were made live or in review.
- The Transformers backend sets `attn_implementation = "sdpa"` explicitly, checks it after loading, and logs it.
- `uv run pytest -m embed` tests whether llama-server's embeddings of bge-small, a new entry in `models.toml`, come back bit-identical.
- User docs: getting started, guides, reference and contributing.
- `CHANGELOG.md`, `SECURITY.md`, `CONTRIBUTORS.md`, `CODE_OF_CONDUCT.md` and `ROADMAP.md`; a release checklist and a Credit section in `CONTRIBUTING.md`.

### Changed
- A call cancelled before its first token no longer adds an empty reply. It's logged like a failed call, and your message comes back in the input.

### Migration
- `server.toml` can no longer set `api-key-file`, `slots`, `ui`, `webui` or their `no-` forms, or any `ui-` or `webui-` flag: Clarity sets the server key, `--no-slots` and `--no-webui` itself. A file that sets one stops with an error naming it.
- Logs keep `schema_version` 1. They gain record types (`head`, `unmark`, `settings`, `title`, `resume`, `torn_line`) and fields, which readers that ignore unknown records and keys skip. Clarity 0.1.0 reading a 0.2.0 log shows removed marks as still there and every note, including replaced ones.
- A profile name in both `profiles/` and `local/profiles/` is an error. Move your own profiles to `local/profiles/` so a `git pull` never touches them.
- No change in this release is known to change a reply: the new server flags don't affect sampling, and replay compares the server's flags, not its command line. Replay lists any difference it finds.

### Fixed
- On CUDA and Vulkan, a model whose weights went only to pinned system memory (`CUDA_Host`, `Vulkan_Host`) passed the GPU placement check. It's now an error, like any model that lands on the CPU.

## [0.1.0] - 2026-11-09

The first release.

### Added
- Chat mode, through the model's chat template, and text mode, where the model continues a plain document. Clarity renders the prompt and builds the token IDs itself.
- Every sampling value is sent on every call, and the server's echo is checked.
- Branches in a chat (`/regen`, `/edit`, `/undo`), and marks and notes on replies.
- An append-only JSONL log per conversation, and replay of any logged call with a list of what changed since.
- Blind batch runs for comparing profiles.
- Models at a pinned commit: converted from the official weights, or a ready-made GGUF checked by sha256.
- A llama-server that Clarity starts and checks itself, and a Transformers backend for the same weights.

[Unreleased]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.9...HEAD
[0.4.9]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.8...v0.4.9
[0.4.8]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.7...v0.4.8
[0.4.7]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.6...v0.4.7
[0.4.6]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.5...v0.4.6
[0.4.5]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/andalibmalit/clarity-chat/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/andalibmalit/clarity-chat/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/andalibmalit/clarity-chat/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/andalibmalit/clarity-chat/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/andalibmalit/clarity-chat/compare/v0.2.3...v0.3.0
[0.2.3]: https://github.com/andalibmalit/clarity-chat/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/andalibmalit/clarity-chat/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/andalibmalit/clarity-chat/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/andalibmalit/clarity-chat/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/andalibmalit/clarity-chat/releases/tag/v0.1.0
