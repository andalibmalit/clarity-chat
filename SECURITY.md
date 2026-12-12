# Security

## Supported versions

Only the latest release gets security fixes.

## Report a vulnerability

Report it privately through **Report a vulnerability** on the repository's [Security tab](https://github.com/andalibmalit/clarity-chat/security), not in a public issue. Include the version or commit, your operating system, and the steps to reproduce. Use made-up text: never attach anything from your `logs/` or `runs/` folders.

Once a fix is released, the report is credited in `CHANGELOG.md` unless you'd rather not be named.

## What Clarity exposes

- **llama-server.** Clarity starts it on `127.0.0.1` only, with a new random key at each start, so web pages in your browser can't use it. Other programs running as you can read the key, from the server's environment or from `local/clarity.json` (mode 0600 on Linux and macOS).
- **Logs.** `logs/` and `runs/` hold your conversations in plain text. Clarity never sends them anywhere, git ignores both folders, and on Linux and macOS the files Clarity creates there are readable only by you (mode 0600).
- **Downloads.** `clarity fetch` downloads model files from Hugging Face at a pinned commit and records their sha256 in `models.lock`; `clarity verify` re-checks them.

A way to read another user's conversations, reach llama-server from another machine, or make Clarity load files other than the pinned ones is a vulnerability. Report it privately, as above.

## The converter's packages

`clarity fetch` converts a model with llama.cpp's converter, in an environment of its own with the packages llama.cpp pins (`src/clarity_chat/converter-requirements.txt`). The converter reads a model's config, tokenizer and weights files: the weights with safetensors, or with `torch.load` and `weights_only=True`. It builds no model object, runs offline, and is given only the files fetch downloaded, none of them Python. A model whose files ask the converter to run a repo's own code is refused.

Nine advisories stay open in packages the converter can't raise without leaving llama.cpp's pins. None is reached when Clarity converts a model:

| Advisory | Package | Why it isn't reached |
|---|---|---|
| [GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r) | transformers 4.57.6 | A LightGlue `config.json` can make the converter's config load ask for a nested config's code. Clarity stops that load before the code is imported. |
| [GHSA-29pf-2h5f-8g72](https://github.com/advisories/GHSA-29pf-2h5f-8g72) | transformers 4.57.6 | Needs a model object built from the config. The converter builds none, and the `kernels` package isn't installed. |
| [GHSA-x9r9-c232-4q39](https://github.com/advisories/GHSA-x9r9-c232-4q39) | transformers 4.57.6 | Needs `load_custom_generate()`. The converter generates nothing. |
| [GHSA-xrqw-3rrv-vx5w](https://github.com/advisories/GHSA-xrqw-3rrv-vx5w) | transformers 4.57.6 | Needs a tokenizer's `save_pretrained()`. The converter calls it only after loading a tokenizer that needs a repo's own code, which Clarity refuses first. |
| [GHSA-69w3-r845-3855](https://github.com/advisories/GHSA-69w3-r845-3855) | transformers 4.57.6 | Needs the Trainer's checkpoint resume and a PyTorch older than 2.6. The converter trains nothing, on torch 2.11.0. |
| [GHSA-7gcm-g887-7qv7](https://github.com/advisories/GHSA-7gcm-g887-7qv7) | protobuf 4.25.9 | Needs `json_format.ParseDict()`. The converter doesn't call it. |
| [GHSA-rrmf-rvhw-rf47](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) | torch 2.11.0 | Needs `torch.jit.script`. The converter doesn't call it. |
| [GHSA-h35f-9h28-mq5c](https://github.com/advisories/GHSA-h35f-9h28-mq5c) | setuptools 81.0.0 | Needs setuptools to package a project. The environment installs hashed wheels only and builds nothing. |
| [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) | setuptools 81.0.0 | Needs Windows, and a wheel installed as an egg by setuptools' `Wheel.install_as_egg`. uv installs the environment's wheels. |

Each reason was read at the converter's pinned packages, so a change to llama.cpp's pinned commit means reading them again.
