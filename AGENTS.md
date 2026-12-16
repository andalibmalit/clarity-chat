# AGENTS.md

Clarity: a chat client for exact, replayable prompting experiments with local LLMs. A reply is shaped by much that servers and chat apps hide (the chat template, tokenization, BOS, sampler defaults, prompt caching, context shift, flags from the environment), so a difference between two replies may not come from the prompt. Clarity builds the token IDs itself, sends every value, checks the server used them, logs every setting and environment fact known to affect the output, and can replay any completed call.

Where things are: choices, tradeoffs and scope in `docs/design.md`; keys, commands and record fields in `docs/reference.md`; test tiers, reviews and the release checklist in `CONTRIBUTING.md`.

## Commands

```
uv sync                       # install (add --extra hf for the Transformers backend)
uv run clarity --help         # the CLI; every command is in docs/reference.md
uv run pytest -n 8 --dist loadfile  # offline tests in parallel: no network, model or server
uv run pytest -m live         # SmolLM2 via the managed llama-server; other tiers: CONTRIBUTING.md's Test table
scripts/check.sh              # before every commit: ruff check and format, ty (also as on Windows), offline tests in parallel
```

Build llama.cpp at the commit in `server.toml` with Getting started's build lines (`docs/getting-started.md`).

## Principle
What you see is exactly what the model got, and every completed call can be replayed.
The repo gives a human or an AI simple, clear and coherent context; when in doubt, write for the human.
No silent fallbacks: if something can't be done exactly as configured, stop with a clear error. Two cases are flagged instead, on the record and on screen: a check that fails after a call, and a setting the Transformers backend can't apply.
Clarity should get out of the way: being exact must not make common experiments awkward. Prefer a small, explicit, logged shortcut (like `use_recommended = true`) to extra ceremony.
The backend does what the UI leads people to expect. A difference between them is a silent fallback: show it.
The UI doesn't show terminal equivalents of its controls; command-line usage belongs in the docs and `help`.
Teaching text, anything that explains how models or settings work, is checked against authoritative sources before it ships. Each explanation lives in one place, the settings table, which the UI, `help` and the docs reuse.
Clarity writes files only visibly. Shipped files stay read-only; the user's own files live in `local/`.

## How to work
- Don't open files in `logs/`, `runs/` or `local/documents/` unless the user asks; they hold private conversations and documents. Tests use made-up text.
- State your assumptions in your summary, and ask before decisions that are hard to undo. Run `scripts/check.sh` after your last edit and before every commit, the failing-test commit included, and quote its output in your summary; any edit after it, even a line wrap, means running it again.
- For documented behaviour (record fields, refusals, command results and events, replay, resume, reading old logs), write the test first and see it fail on its own assertion; your summary quotes the failure. For tests written with their code, stash the source change, run the new tests, and quote the ones that fail. A bug fix starts with a failing test, committed before the fix; a fix commit that changes a test from that commit says what changed and why.
- An offline test never skips in CI. A test that needs a model or torch goes on a live tier.
- Before `-m olmo`, `-m llama`, `-m hf`, `-m gptoss` or `-m qwen` (each loads 13 to 20 GB), check that no model is loaded and that free memory covers the tier's figure in `CONTRIBUTING.md`'s Test table; otherwise ask. Run a tier with its command in that table. A tier needs the GPU, and the browser tier needs Chrome.
- A change to the llama.cpp commit, `tokenizers`, `transformers` or `jinja2` can change output: give it its own commit and a changelog line, and ask the maintainer to run the live tests.
- One commit does one change, with its tests, its docs and its `CHANGELOG.md` line under Unreleased.
- Everything a person reads (docs, commit messages, notes, reports, questions to the user) is in Google developer-docs style: lead with the point, use short sentences and plain words, and use lists only for parallel items. Say each thing once. Keep caveats and sources; cut padding.
- Use the same names everywhere: profile, turn, call, mark and note mean the same thing in code, profiles, logs and commands. Text people read says "chat"; `conversation` is its name in the record and the code.
- If you make a mistake an earlier session also made, propose the check that would have refused it: a test, a lint rule, a hook or a deny rule. Propose a line for this file only when no check can, and say which line it replaces.

## Python style
- PEP 8 and the Zen of Python are defaults, not hard rules: readability is the goal, so break one when following it would read worse. ruff and ty (configured in `pyproject.toml`) override PEP 8; match the surrounding code. Let `ruff format` wrap lines; don't shorten a good name to fit one. Keep names that mirror an external API (llama-server's `n_predict`, `tokens_evaluated`), and don't restyle code you aren't otherwise changing.
- Put more care into clear design than into passing the linter. Explain a choice by its actual tradeoff, not by quoting the Zen of Python.
