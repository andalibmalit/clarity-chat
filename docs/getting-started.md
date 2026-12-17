# Getting started

By the end, you've installed Clarity, chatted in the terminal and in your browser, and run a first blind test. On a Mac with Apple silicon, one command does the setup. Elsewhere, or to make your own build, install by hand.

To see Clarity at work before you install it, watch the [18-minute demo video](https://youtu.be/QeBWZFHyT_E), in eleven chapters.

## Install with one command

On a Mac with Apple silicon, this command installs Clarity in `~/Clarity`, sets it up and opens it in your browser:

```
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/andalibmalit/clarity-chat/v0.5.3/install.sh | sh
```

1. Paste the command into Terminal and press Enter. It checks for Apple silicon and, unless `~/Clarity` already holds Clarity, for 16 GB free in your home folder. It writes nothing until these checks pass. It installs [uv](https://docs.astral.sh/uv/), which runs Clarity, if it's missing. Then it puts Clarity in `~/Clarity`, at this release's tag. On a first install, it prints a line that starts "Putting Clarity".

2. Answer setup's question. Setup asks once, before it downloads anything, and the question ends with the free space on the disk Clarity is on:

   ```
   … Free: N GB. Continue? [Y/n]
   ```

   Press Enter to go on. Setup will download about 7.6 GB and keep about 10.4 GB. Those figures hold estimates for the tools that convert a model to GGUF: 0.5 GB of the download and 1.2 GB of what's kept. With uv, Python, Clarity and its packages (about 0.2 GB), the whole install keeps about 11 GB.

   The question also gives this Mac's memory. It says what Gemma 4 E4B and bge-m3 used together on a 32 GB Mac: about 4.4 GB of GPU memory and 3.2 GB of other memory. Expect about that much in use while both run. 32 GB is the only size Clarity has been tested on. A Mac with less memory isn't refused.

3. Wait for the build and the downloads, which take most of the time. Setup fetches llama.cpp's source at the pinned commit and builds `llama-server`, which takes a few minutes. It fetches Gemma 4 E4B and bge-m3, the model that searches your documents by meaning. It puts `Clarity.command` on your Desktop and installs torch for the Transformers backend. Then it says:

   ```
   Setup is done. Next time, double-click Clarity.command on your Desktop to start Clarity, or run the same command again to check the setup.
   ```

   Clarity opens in your browser. Gemma 4 E4B comes as a 4-bit quantized file (Q4_0) whose weights differ from Google's release; the [model table](reference.md#modelstoml) says more.

4. From then on, double-click `Clarity.command` on your Desktop to start Clarity.

If Apple's command line tools are missing, the command opens Apple's installer and stops. The tools bring git and the compiler. Click **Install**, then paste the command again.

Paste the command again at any time. Each finished step says "already done", and the command does only what's missing, including after an interruption. If `~/Clarity` exists and isn't Clarity, the command stops and leaves it alone.

uv's installer and git get only your `HOME` and `PATH` from the command, so proxy settings don't reach them. Behind a proxy, install by hand.

uv and setup also get `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `XDG_CACHE_HOME`, if your shell sets them. That way, the models go where Clarity, started from your shell, looks for them. Set them in your shell profile, not only in this Terminal window. The launcher opens a new window, which reads only the profile, so it would look for the models somewhere else.

If those variables put the cache on another disk, neither check of free space looks at that disk. The install checks your home folder, and setup checks the disk Clarity is on. Either can stop for space the models won't use, and neither notices a cache disk that's too full.

[What the install writes, and where](design.md#setup) lists every folder and file it writes. [The install command](reference.md#the-install-command) gives each of its steps.

To read the script before it runs, download it, read it, then run it:

```
curl --proto '=https' --tlsv1.2 -fsSL -o install.sh https://raw.githubusercontent.com/andalibmalit/clarity-chat/v0.5.3/install.sh
sh install.sh
```

## Move to a new release

Your chats, documents and models stay when you move `~/Clarity` to a new release. They live in its `logs/`, `runs/`, `local/` and `models/` folders, which git ignores, so moving leaves them alone. Don't delete `~/Clarity` to install again: that deletes them too.

1. Quit Clarity.

2. Paste the new release's command from [Install with one command](#install-with-one-command) into Terminal. It moves `~/Clarity` to the release's tag and says where the release's entry in `CHANGELOG.md` is. Here vA is your release's tag and vB the new one's:

   ```
   Moving ~/Clarity from vA to vB …
   What changed, and any step to take by hand: https://github.com/andalibmalit/clarity-chat/blob/vB/CHANGELOG.md
   ```

   Then it runs setup, which sets up what the release adds and says "already done" for the rest. A branch you had checked out stays where it was.

The command leaves `~/Clarity` as it was, and says why, if:
- Clarity is running from it, or the install can't tell.
- You changed a file Clarity ships, such as `server.toml`.
- Its commit has no release tag, so it may be your own work.
- It holds a newer release than the command's.
- The release can't be fetched or checked out with git, as when a file git ignores is where the release puts one.

To keep a change to `server.toml` or another shipped file, the install names two commands:

1. Set your change aside:

   ```
   git -C ~/Clarity -c user.name=Clarity -c user.email=clarity@localhost stash
   ```

2. Paste the release's command.

3. Bring your change back:

   ```
   git -C ~/Clarity stash pop
   ```

   If the release changed the same lines, `stash pop` marks the conflict in the file and keeps your change in the stash.

To move by hand:

1. Quit Clarity.

2. In Terminal, check out the new release, with its tag in place of `vX.Y.Z`:

   ```
   cd ~/Clarity
   git fetch --depth 1 origin tag vX.Y.Z
   git checkout vX.Y.Z
   ```

3. Install the release's packages:

   ```
   uv sync --locked --inexact --no-dev --group setup
   ```

4. Run setup:

   ```
   uv run --group setup clarity setup
   ```

   It sets up what the release adds and says "already done" for the rest. Its last line starts "Setup is done." Setup installs torch, which the Transformers profiles need. If your install is from before 0.5.1, this step adds it.

The release's entry in `CHANGELOG.md` says if it moves llama.cpp's pinned commit or a model's conversion. Setup moves llama.cpp and converts a shipped model again when the release needs it, if setup made the checkout. If you built llama.cpp yourself, check out the new pinned commit and build it again.

## Install by hand

Install by hand on Linux or an Intel Mac, or to make your own build. These steps take you to a first chat and a first blind test with SmolLM2-135M-Instruct, a tiny model that downloads in a minute. The whole install takes about 20 minutes, most of it building llama.cpp.

### Before you begin

You need:
- [uv](https://docs.astral.sh/uv/), CMake and a C++ compiler
- About 2 GB of disk for llama.cpp, SmolLM2 and the converter's own Python environment. The OLMo 3 models used later take about 58 GB more, and the Llama 3.1 8B models about 64 GB. Making a steering vector on Gemma 4 E4B needs Google's official weights: a 16.0 GB download, with no converted file beside it ([Make a steering vector](guides.md#make-a-steering-vector)).
- A GPU that llama.cpp supports. `server.toml` puts every layer on the GPU, and Clarity stops if the model lands on the CPU instead. To run on the CPU, set `n-gpu-layers = 0` in `server.toml`.

Clarity's live tests have run on Apple silicon (Metal), and CI runs the SmolLM2 live tests on a Linux CPU build. Its offline tests run on macOS and Linux. Native Windows comes later: the [roadmap](../ROADMAP.md) plans it for v0.7.0. Until then, run Clarity under WSL2, as on Linux.

### Install Clarity and build llama.cpp

1. Clone Clarity and go into its folder:

   ```
   git clone https://github.com/andalibmalit/clarity-chat
   cd clarity-chat
   ```

2. Install the Python dependencies:

   ```
   uv sync
   ```

3. Clone llama.cpp into `vendor/`:

   ```
   git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
   ```

4. Check out the commit pinned in `server.toml`:

   ```
   git -C vendor/llama.cpp checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
   ```

   Clarity refuses to start the server if the checkout is at another commit, because a different build can give different output. If the checkout is right but the built `llama-server` comes from another commit, Clarity stops and asks you to rebuild it.

5. Build `llama-server`:

   ```
   cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
   cmake --build vendor/llama.cpp/build --config Release -j 8 --target llama-server
   ```

   The build ends with `[100%] Built target llama-server`. On macOS this builds with Metal. For other GPUs, see llama.cpp's own build guide, `vendor/llama.cpp/docs/build.md`.

### Fetch a model

1. Fetch SmolLM2:

   ```
   uv run clarity fetch smollm2-135m-instruct
   ```

   This downloads the model from Hugging Face at the commit pinned in `models.toml`, and converts it to a bf16 GGUF in `models/smollm2-135m-instruct/`. It records the file's sha256, and everything else it resolved, in `local/models.lock`. It ends with:

   ```
   Fetched smollm2-135m-instruct: models/smollm2-135m-instruct/smollm2-135m-instruct-bf16.gguf (sha256 0f049d7126689b64…)
   ```

2. To check the file later, re-hash it:

   ```
   uv run clarity verify smollm2-135m-instruct
   ```

   ```
   ok    smollm2-135m-instruct: sha256 matches (0f049d7126689b64…)
   ```

3. A chat that searches your documents finds the parts closest in meaning to your message, with a second model, bge-m3. Fetch it too: a 2.27 GB download, and about 3.4 GB kept (the download stays in the Hugging Face cache).

   ```
   uv run clarity fetch bge-m3
   ```

## Have a first chat

If you installed with one command, quit Clarity first: a chat won't start while Clarity runs in the same folder. Then fetch SmolLM2 in Terminal, and run the steps below in the same window:

```
cd ~/Clarity && uv run clarity fetch smollm2-135m-instruct
```

It ends with the `Fetched smollm2-135m-instruct:` line that [Fetch a model](#fetch-a-model) shows.

1. Start a chat with the `smol-chat` profile:

   ```
   uv run clarity chat --profile smol-chat
   ```

   Clarity starts its own llama-server, checks it, and prints the conversation ID:

   ```
   Starting profile smol-chat …
   Ready: smollm2-135m-instruct (chat mode), conversation 20261108-220704-a2dc64. /help for commands.
   ```

   The conversation's log is `logs/CONVERSATION_ID.jsonl`, here `logs/20261108-220704-a2dc64.jsonl`.

2. Type a message and press Enter. Alt+Enter, or Esc then Enter, starts a new line. The reply streams in, then a status line. It gives the stop reason, the reply length in tokens, the time, the seed, how much of the context the conversation uses, and the call ID:

   ```
   > hello world!
   Hello world!
   [stop eos · 4 tokens · 0.1 s · seed 42 · context 37 of 8,192 · call-e32b57a3e5e4]
   ```

   [Settings](reference.md#settings) says what the seed, the context size and each other setting do.

3. See exactly what the model got:

   ```
   > /prompt
   --- prompt: 33 tokens; starts with the start token (BOS); Clarity added none (chat mode: the template writes any BOS; Hugging Face adds none) ---
   <|im_start|>system
   You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
   <|im_start|>user
   hello world!<|im_end|>
   <|im_start|>assistant

   --- token IDs (33) ---
   [1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411, 407, 19712, 8182, 2, 198, 1, 4093, 198, 28120, 905, 17, 2, 198, 1, 520, 9531, 198]
   ```

   This is the prompt text after the chat template ran, the BOS decision, and the token IDs that were sent. The start token came from the chat template: in chat mode, Clarity never adds one. So did the system message: smol-chat sets none, so SmolLM2's template writes its own. `/prompt repr` shows the same text with every space and newline visible.

4. See every setting and where it came from:

   ```
   > /settings
   profile smol-chat (chat mode, model smollm2-135m-instruct)
     temperature        0.6                                          profile
     top_k              0                                            profile
     …
     repeat_last_n      64                                           default
     …
   backend llama.cpp: fixed values for its other sampling fields
     dynatemp_range = 0.0
     …
   ```

   Each value is marked `profile` (set in `profiles/smol-chat.toml`) or `default` (from `defaults.toml`). Below them are the fixed values Clarity sends for llama-server's other sampling fields, so none of the server's own defaults apply. [How the files fit together](#how-the-files-fit-together) says what each file holds.

5. Get a different reply to the same message:

   ```
   > /regen
   Hello world!
   [stop eos · 4 tokens · 0.0 s · seed 43 (regen) · context 37 of 8,192 · call-2a2abdb31d5f]
   ```

   The new reply uses the first reply's seed plus 1, so it's a new sample that can still be replayed. Here a tiny model happened to give the same text. Both replies stay in the log.

6. Check that the reply reproduces:

   ```
   > /replay
   Identical: same output token IDs and stop type. (replay-0eef9facb182)
   Nothing recorded differs: build, flags, /props, environment, machine, model file, client.
   ```

   Clarity re-sent the call exactly as logged and compared the output token by token. If anything recorded had differed, such as the llama.cpp build or a server flag, it would be listed here.

7. Label the reply for later, then quit:

   ```
   > /mark landed
   Marked call-2a2abdb31d5f landed.
   > /quit
   ```

`/help` lists every command. [Chat commands](reference.md#chat-commands) in the reference describes each one.

## Chat in the browser

The web interface runs the same chats in a page on your computer. Everything it does to a chat goes through the same commands as the terminal, and into the same log. The page is tested in Chrome on every change. Automated tests also run it in Firefox and in WebKit, the engine Safari uses; those runs don't block a change yet, so a problem there can slip through.

1. Start it:

   ```
   uv run clarity ui
   ```

   ```
   Clarity is at http://127.0.0.1:8765/#key=…
   (the link works until Clarity stops). Enter opens it again; Ctrl-C stops Clarity.
   Keep this window open while you use Clarity.
   ```

   Clarity opens the page in your browser. The link holds a secret made for this start, so only someone with the link can use Clarity. One tab at a time can use it.

2. In **Choose a model to start**, pick **SmolLM2 135M**, then `smol-chat`. The page says "Starting smol-chat…" while the model starts, then shows the profile, the model and its backend.

3. Type a message and press Enter. Shift+Enter starts a new line. The reply appears as it's written, and **Stop** keeps the part that arrived. Under the reply are **Copy**, **Regenerate**, **Replies** and **Details**.

4. Open **Details**. It shows exactly what the model got, as text and as token IDs, how the reply stopped, the settings as logged, and **Replay**.

5. Open **Settings**, under the message box. It lists every setting with its value and where it came from. A change applies from the next reply and is logged with it.

6. Open **Chats**, the tab on the left edge. It lists your chats under Today and Earlier. Pick one to reopen it as it was logged. The page says what differs today.

7. To quit, choose **Quit Clarity** from the **Clarity** menu, or press Ctrl-C in the terminal. Your chats stay in `logs/`.

[The web interface](reference.md#the-web-interface) in the reference describes each part of the page.

## Look at the log

Every call wrote a record to `logs/CONVERSATION_ID.jsonl`, with everything needed to reproduce it or explain a difference. [Log records](reference.md#log-records) lists what's in it. Because `logs/` holds your conversations, git ignores it.

To list the replies in a conversation with [jq](https://jqlang.org/), run:

```
jq -c 'select(.type == "call") | {call_id, stop_type, output_text}' logs/CONVERSATION_ID.jsonl
```

For the terminal chat above, it prints one line per reply:

```
{"call_id":"call-e32b57a3e5e4","stop_type":"eos","output_text":"Hello world!"}
{"call_id":"call-2a2abdb31d5f","stop_type":"eos","output_text":"Hello world!"}
```

## Run a first blind test

A blind test sends the same openings to several profiles and gives you the replies shuffled and unlabelled, so you can rate them without knowing which setup wrote which.

1. Write two openings to a file, separated by a line that is exactly `---`:

   ```
   Write one sentence about the sea.
   ---
   Name three uses for a paperclip.
   ```

   Save it as `openings.txt`.

2. Send them to two profiles. `smol-chat` uses the model's chat template, and `smol-text` has the same model continue a plain document instead:

   ```
   uv run clarity run --openings openings.txt --profiles smol-chat smol-text
   ```

   The terminal shows progress only, never the replies:

   ```
   Run 20261108-220743-a82d31: 4 calls.
   4/4
   Done. Share /path/to/clarity-chat/runs/20261108-220743-a82d31/blind.md.
   Keep /path/to/clarity-chat/runs/20261108-220743-a82d31/key.json closed until rating is done.
   ```

3. Open `runs/RUN_ID/blind.md`. Each opening is followed by its replies, labelled A, B and so on, each with empty `Rating:` and `Note:` lines to fill in.

4. When you've rated every reply, open `runs/RUN_ID/key.json` to see which label came from which profile. The calls themselves are in `runs/RUN_ID/calls.jsonl`.

## How the files fit together

Clarity reads the files you write and never edits the ones it ships. Your own models go in `local/models.toml`, and your own profiles in `local/profiles/`.

Files Clarity reads:
- `models.toml`: the models, each pinned to a commit, which `clarity fetch` and `clarity verify` read
- `server.toml`: every llama-server flag
- `defaults.toml`: the neutral value of every setting
- `profiles/*.toml`: one experimental setup each (model, mode, prompt pieces and settings)

`clarity chat` and `clarity run` read `server.toml`, `defaults.toml`, the profiles, and what `clarity fetch` wrote.

Files Clarity writes:
- `local/models.lock` and `models/` (the GGUF files), from `clarity fetch`, and checked by `clarity verify`
- `logs/*.jsonl`, one per conversation, from `clarity chat`
- `runs/RUN_ID/`, with `blind.md`, `key.json` and `calls.jsonl`, from `clarity run`

`clarity replay`, `clarity mark` and `clarity note` read a conversation's log or a run's `calls.jsonl`, and append to the file they read.

[Shipped files stay read-only](design.md#models-and-files) says why. [Files Clarity writes](reference.md#files-clarity-writes) lists every path.

## Next steps

- Choose a model for an experiment: see [Choose a model](guides.md#choose-a-model).
- Write your own profile: see [Write a profile](guides.md#write-a-profile).
- Try the OLMo 3 models. Fetch them with `uv run clarity fetch olmo-3-7b-instruct`, then `olmo-3-7b-base` ([Choose a model](guides.md#choose-a-model) says how an instruct model and a base model differ). Then try the four OLMo 3 profiles in `profiles/`:
  - `olmo-3-7b-chat`: no system message, so OLMo 3's template writes its own.
  - `olmo-3-7b-chat-blank`: a blank system message, so the template writes none of its own.
  - `olmo-3-7b-instruct-text`: the instruct model reads the chat as a plain transcript of `User:` and `Assistant:` lines, with nothing before them.
  - `olmo-3-7b-base`: the base model continues your text, with nothing added ([Continue a text with a base model](guides.md#continue-a-text-with-a-base-model)).
- Try Llama 3.1 8B. Meta gates its repos, so accept the licence and log in first: see [Fetch a gated model](guides.md#fetch-a-gated-model). Then fetch `llama-3.1-8b-instruct` and `llama-3.1-8b-base`, and try `llama-3.1-8b-chat` and `llama-3.1-8b-base`. Llama's chat template starts every chat with a system header that says today is 26 Jul 2024, even with no system message of yours. That date is the template's fixed default, not today's, so a chat renders the same tokens on any day. `/prompt` shows it.
- Try Qwen3 8B. Fetch it with `uv run clarity fetch qwen3-8b`, then `qwen3-8b-base`. Try `qwen3-8b` and `qwen3-8b-base` on the Transformers backend, or `qwen3-8b-llamacpp` and `qwen3-8b-base-llamacpp` on llama.cpp. These chat profiles turn the model's thinking off, so `/prompt` ends with an empty, closed `<think>` block. `qwen3-8b-think` and `qwen3-8b-think-llamacpp` turn it on.
- Chat with a thinking model. Try `gemma-4-e4b-think`, Gemma 4 E4B with thinking on. Or fetch gpt-oss-20b (`uv run clarity fetch gpt-oss-20b`: a 13.8 GB download, converted to a 13.8 GB file) and try `gpt-oss-20b`. Each reply's reasoning is kept apart from its answer: see [Chat with a thinking model](guides.md#chat-with-a-thinking-model).
- Read [Design](design.md) for why Clarity works the way it does.
