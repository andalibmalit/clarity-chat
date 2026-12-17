# Clarity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25254279.svg)](https://doi.org/10.5281/zenodo.25254279)

Clarity is a chat client for exact, replayable prompting experiments with local LLMs. What you see is exactly what the model got.

It's for researchers, and anyone else who compares replies from a local model and needs to know whether a difference came from the prompt. You can use it in your browser, on your own computer, or in the terminal or a script.

Clarity builds each prompt's token IDs itself and sends every sampling value. After each call, it checks that the backend used the values it sent. It logs every setting and environment fact known to affect the output, and it can replay any completed call to show whether the output matched. It runs models through llama.cpp or Hugging Face Transformers.

To start:

- On a Mac with Apple silicon, [install with one command](#install-on-a-mac).
- On Linux or an Intel Mac, [install by hand](docs/getting-started.md#install-by-hand).
- For a first chat and a first blind test, follow [Getting started](docs/getting-started.md).
- To see Clarity at work first, watch the [18-minute demo video](https://youtu.be/QeBWZFHyT_E), in eleven chapters.

## The problem

When you prompt a local model through a server or chat app, much of what shapes a reply is hidden:

- Which chat template ran, and how the text was tokenized
- Whether a beginning-of-sequence token was added
- Sampler defaults from the server or from the model file, and samplers that were skipped silently
- Prompt caching, and context shift dropping tokens
- Flags picked up from environment variables or config files

When two replies differ, you can't tell whether your prompt caused it, and you can't rerun the call to find out.

Clarity takes over that layer and shows it to you, without making experiments harder to run. Each experiment's setup is a profile: a TOML file that names a model, a mode, the prompt pieces and the settings. For example, to use a model's own recommended sampling settings, add `use_recommended = true` to a profile ([Use a model's recommended settings](docs/guides.md#use-a-models-recommended-settings)).

## The web interface

These screenshots are from `clarity ui` with SmolLM2-135M, the smallest model Clarity ships, which is why the replies are weak.

A reply, and under it why it stopped:

![A message asking for three colours in a sunset, the model's numbered reply, and under it the line "stopped at the token limit (max_tokens 128)" with a link to raise max_tokens in Settings.](docs/images/chat.png)

**Details** shows exactly what the model got, with the text the chat template wrote highlighted:

![The Details panel beside the chat: the prompt with its chat template markers highlighted, and 30 tokens starting with a start token. Then a summary of why the reply stopped, its length, the model, the profile and the call ID, and a Replay button.](docs/images/details.png)

**Settings** for one chat, each value with where it comes from:

![The Settings panel beside the reply: the Common group with temperature 0.6, top_p 0.95, max_tokens 128 and seed 42, each marked as from the profile, and the start of the Documents group with the search method, meaning or words.](docs/images/settings.png)

Compare lines up replies by seed, so a change of setting is the only difference in each row:

![Compare: four replies to one message in a grid, seeds 42 and 43 down the side and temperature 0.6 and 1.2 across the top, with a mark where each reply at 1.2 first differs from the one at 0.6.](docs/images/compare.png)

## Features

- Chat mode, through the model's chat template; text mode, where the model continues a `User:`/`Assistant:` transcript; or continuation mode, where a base model continues your text with nothing added ([Write a profile](docs/guides.md#write-a-profile))
- Branches in a chat (`/regen`, `/edit`, `/undo`), and marks and notes on replies, during a chat or afterwards ([Follow branches](docs/guides.md#follow-branches), [Label replies after the fact](docs/guides.md#label-replies-after-the-fact))
- Blind batch runs for comparing setups ([Run and rate a blind test](docs/guides.md#run-and-rate-a-blind-test))
- Export of a conversation to a notebook, and of a conversation or a run to Inspect's viewer ([Take a conversation to a notebook](docs/guides.md#take-a-conversation-to-a-notebook), [Browse a run in Inspect's viewer](docs/guides.md#browse-a-run-in-inspects-viewer))
- Attach a document to a message (text, HTML or PDF), whole or in part, and see what it costs before you send ([Attach a document](docs/guides.md#attach-a-document))
- Search your documents by meaning or by word with each message, within a token budget ([Search your documents](docs/guides.md#search-your-documents))
- Profiles for Gemma 4 E4B, OLMo 3 7B, Llama 3.1 8B, Qwen3 8B, gpt-oss-20b and SmolLM2-135M, each model pinned to a commit ([Choose a model](docs/guides.md#choose-a-model), [Add a model](docs/guides.md#add-a-model))
- Two backends: a llama-server that Clarity starts and checks, and Transformers in-process ([Use the Transformers backend](docs/guides.md#use-the-transformers-backend))
- Steering on either backend, with a vector pinned by its hash, logged with every reply and replayed ([Make a steering vector](docs/guides.md#make-a-steering-vector), [Steer a chat with a vector](docs/guides.md#steer-a-chat-with-a-vector))

## Install on a Mac

On a Mac with Apple silicon, paste this into Terminal:

```
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/andalibmalit/clarity-chat/v0.5.3/install.sh | sh
```

It checks the Mac, installs uv if it's missing, puts Clarity in `~/Clarity` and builds llama.cpp. It also fetches a first chat model and the model that searches your documents by meaning, and puts a `Clarity.command` launcher on your Desktop. It asks once, with the sizes, before it downloads anything.

The chat model is Gemma 4 E4B, as a 4-bit quantized file (Q4_0) whose weights differ from Google's release; the [model table](docs/reference.md#modelstoml) says more. [Getting started](docs/getting-started.md#install-with-one-command) shows each step, and how to read the script first.

## Quick start (by hand)

Install by hand on Linux or an Intel Mac, or to make your own build. You need [uv](https://docs.astral.sh/uv/), CMake, a C++ compiler and a GPU that llama.cpp supports. To run on the CPU instead, see [Getting started](docs/getting-started.md#before-you-begin). Live tests have run on Apple silicon with Metal, and CI runs the SmolLM2 live tests on a Linux CPU build. Other GPUs are untested. [Getting started](docs/getting-started.md#install-by-hand) also walks through these steps.

```
git clone https://github.com/andalibmalit/clarity-chat
cd clarity-chat
uv sync
git clone https://github.com/ggml-org/llama.cpp vendor/llama.cpp
git -C vendor/llama.cpp checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build vendor/llama.cpp/build --config Release -j 8 --target llama-server

uv run clarity fetch smollm2-135m-instruct   # download at the pinned commit, convert to GGUF
uv run clarity chat --profile smol-text      # chat; /help lists the commands
uv run clarity ui                            # the same, in your browser
uv run clarity run --openings FILE --profiles smol-chat smol-text  # blind test; FILE holds openings separated by --- lines
uv run clarity replay logs/CONVERSATION_ID.jsonl CALL_ID           # re-send a call, compare
uv run clarity chats                                                # list your conversations
uv run clarity chat --json --profile smol-chat                     # chat from a script: JSON lines in and out
uv run clarity mark logs/CONVERSATION_ID.jsonl CALL_ID LABEL       # label a past reply
uv run clarity note logs/CONVERSATION_ID.jsonl CALL_ID "TEXT"      # add a note to a past reply
```

The quick start's chat uses `smol-text`, which has SmolLM2 continue a plain document. `smol-chat`, the profile Getting started uses, sends the same model a chat through its chat template.

## From profile to token IDs

Clarity builds every prompt itself. It resolves each setting and records where it came from. It renders the chat template or a plain document, and tokenizes the text with the model's own tokenizer at its pinned commit. It sends the token IDs with every sampling value, and after the call checks that the server used exactly those IDs and values. `/prompt` shows the text and IDs behind any reply, and `/prompt repr` makes whitespace visible.

One call on the llama.cpp backend, end to end:

```mermaid
sequenceDiagram
    actor You
    participant C as Clarity
    participant T as Tokenizer<br/>(Hugging Face, pinned commit)
    participant S as llama-server<br/>(started by Clarity)
    participant L as Log<br/>(logs/*.jsonl)

    You->>C: message
    C->>C: resolve settings: profile, then model (opt-in), then defaults.toml, each with its origin
    C->>T: render the chat template (or the plain text document)
    T-->>C: prompt text
    C->>T: tokenize, adding no special tokens, and decide BOS
    T-->>C: token IDs
    C->>C: context guard: prompt + max_tokens must fit the context
    C->>S: POST /completion with the token IDs, every sampling value, the sampler order, cache_prompt false
    S-->>C: streamed reply text and token IDs
    S-->>C: final response: the settings it used, its own decoding of the prompt, timings
    C->>S: GET /props
    S-->>C: model path, context size (process still alive)
    C->>C: check: every value echoed unchanged, decoded prompt equals the text, no cache used
    C->>L: append the call record: inputs, request, response, output, checks
    C-->>You: reply, then any warnings, flags and a status line
```

The Transformers backend runs the model in-process instead of through llama-server, and checks its effective generation config after each call.

## Reproducibility

The same call on the same machine and llama.cpp build gives the same output. Live tests check this for SmolLM2 and OLMo 3 on one Mac with Apple silicon. The same holds for the Transformers backend on MPS and CPU. A different build, GPU, macOS version or batch setting can change the output, because GPU arithmetic depends on the order of operations. Clarity logs all of these, and `clarity replay` (or `/replay` in a chat) re-sends a call and lists any that differ. See [Replay a call](docs/guides.md#replay-a-call) and [Design](docs/design.md#determinism-and-replay).

## What is logged, and why

Each conversation is one append-only JSONL file in `logs/`, and every call writes a record there, even when it fails or you cancel it. A record holds everything needed to reproduce the call or explain a difference ([Log records](docs/reference.md#log-records) lists it). Because `logs/` and `runs/` hold your conversations, git ignores them.

## Configuration

You set up each experiment in `models.toml`, `server.toml`, `defaults.toml` and `profiles/*.toml`. Clarity doesn't edit the ones it ships; your own go in `local/`, which git ignores. [How the files fit together](docs/getting-started.md#how-the-files-fit-together) says what each file holds and which commands read and write it. [Reference](docs/reference.md) lists every key.

## Documentation

- [Getting started](docs/getting-started.md): from install to a first chat and a first blind test
- [Guides](docs/guides.md): write a profile, add a model, run a blind test, replay a call, read the logs, and fix common errors
- [Reference](docs/reference.md): every command, profile key, setting, log record and flag
- [Design](docs/design.md): the choices, their tradeoffs, and what is out of scope
- [Contributing](CONTRIBUTING.md): tests, checks, how to add a backend, credit, and the release checklist
- [Changelog](CHANGELOG.md) and [Roadmap](ROADMAP.md): what changed in each release, and what's next

## Licence and citation

Clarity is licensed under Apache 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The OLMo 3 tokenizer files in `tests/fixtures/` come from AllenAI under the same licence. The web interface's fonts, Rasa and IBM Plex, ship unmodified under the SIL Open Font License 1.1. Each family's licence is beside its files in `src/clarity_chat/web_static/fonts/`.

To cite Clarity, use **Cite this repository** on its GitHub page, which reads [`CITATION.cff`](CITATION.cff). Each release is archived on Zenodo with its own DOI; [10.5281/zenodo.25254279](https://doi.org/10.5281/zenodo.25254279) covers all versions from 0.5.3 on. For reproducible work, cite the DOI of the release you used.

This BibTeX entry gives the DOI that covers all versions from 0.5.3 on. For one release, put that release's DOI in `doi`:

```bibtex
@misc{samandari2026clarity,
  author    = {Samandari, Andalib},
  title     = {Clarity: a chat client for exact, replayable prompting experiments with local {LLMs}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25254279},
  url       = {https://github.com/andalibmalit/clarity-chat}
}
```
