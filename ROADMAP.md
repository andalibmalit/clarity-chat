# Roadmap

What the next releases hold. Each release has a written plan, so later entries can change. From v0.2.3 to 0.8.0, the maintainer uses the releases as a user would after 0.8.0, as a whole, rather than each one before its tag. [How decisions are made](CONTRIBUTING.md#how-decisions-are-made) says what carries the weight until then, and the exceptions.

## Next releases

- **Next: v0.5.3, tracking a vector.** On a Transformers profile, how far the model's state points along a steering vector, read before each reply, logged with the call and shown in Details. `/track` first tries the vector on new messages, and each reading says how it did.
- **v0.5.4, fixes.** Fixes from a review of the releases so far, and two parts of tracking held for it: a random direction tracked beside each vector, as a floor, and `/track` from a description of the behaviour, which drafts the pairs and makes the vector in one command, as `/steer` does.
- **v0.5.5, research features.** Prefill, and token probabilities on llama.cpp, whose profiles refuse `logprobs` until then.
- **v0.6.0, Linux.** CUDA, Vulkan and CPU builds, with the GPU driver and CUDA version logged. Check, on a real CUDA and Vulkan run, how the GPU placement check reads llama.cpp's `CUDA_Host` and `Vulkan_Host` buffers.
- **v0.7.0, Windows.** Native Windows, with Windows CI back as its first item. Until then, run Clarity under WSL2, as on Linux.
- **0.8.0, the reviewed candidate.** On macOS, Linux and Windows, easy to install for people who don't use a terminal. Before 0.8.0, a full-project review by parallel agents, each finding independently checked, plus a QA pass. 0.9 releases fix what extended use finds.
- **1.0.** When extended use shows that the log format, profile keys, commands and the replay promise hold.
- **Later, not scheduled.**
  - Import of chats from other apps.
  - The samplers DRY, top-n-sigma and Adaptive-P, which no shipped model's maker recommends yet.
  - Your own theme: colours and font, beyond the five built-in themes.
  - Compare for a batch run: a `clarity run`'s replies, across profiles, side by side.
  - Screenshots in Getting started.
  - Data that [bitsy](https://leonchlon.com/weight-space-programming-in-bits.html) can use: it measures, in bits, how much a model learns from a prompt, a fine-tune or a weight edit.

## Released

Each release's changes are in [`CHANGELOG.md`](CHANGELOG.md).

- **v0.2.0** built in the terminal the core a graphical interface needs.
- **v0.2.1** added resampling, token probabilities and export.
- **v0.2.2** added steering on the Transformers backend.
- **v0.2.3:** the commands the web interface reads. Comparing replies, every branch, any reply by its call ID, and where things are mid-reply.
- **v0.3.0:** the web interface on macOS (`clarity ui`), with Llama 3.1 8B, Instruct and base, among the shipped models.
- **v0.3.1:** attaching a document (text, HTML or PDF) to a message, whole or in part, in the terminal and the web interface.
- **v0.3.2:** searching your documents by words, with what each message found logged with it and replayed exactly.
- **v0.4.0:** the exactness core. A model file's banned tokens recorded and checked, replay finding a call's model by its file, a warning for chat templates that write the date, control characters shown in `/prompt`, and your own model entries in `local/models.toml`.
- **v0.4.1:** searching your documents by meaning, by default, with a local embedding model (bge-m3).
- **v0.4.2:** a one-command install for Macs with Apple silicon. Its setup step builds llama.cpp, fetches Gemma 4 E4B and bge-m3, and puts a launcher on the Desktop.
- **v0.4.3:** export for Inspect. A batch run or a conversation written as Inspect AI eval logs, to browse and compare in `inspect view`.
- **v0.4.4:** settings on the page. A running chat's context size and search settings changed in Settings or with `/set`, the chat keeping its turns, and screenshots of the web interface in the README.
- **v0.4.5:** making steering vectors. `clarity vector make` turns a file of contrasting prompt pairs into a steering vector for a Transformers profile, with a readout of facts about the pairs and a prompt for having a model write them.
- **v0.4.6:** a tidier setup. The install and the launcher check `uv.lock` and leave out the dev tools, the install keeps your shell's Hugging Face cache settings, and the converter runs on a Python uv installed itself.
- **v0.4.7:** steering on llama.cpp. A llama.cpp profile steered by a control vector, checked against the model file before the start and against the server after each call, and Gemma 4 on the Transformers backend, to make its vectors.
- **v0.4.8:** label sets. Replies labelled with an experiment's own labels from `local/labels.toml`, each definition in view in the page's popover, the set logged with the chat, and a mark outside it made with a warning. Also, a command typed into the page's message box is kept there instead of sent to the model.
- **v0.4.9:** a page for writing pairs. A steering vector's pairs written, checked and made on the page, each prompt shown exactly as the model reads it. And one click (`/steer`, or **Steer a model** on the page) from a description of the behaviour you want to a steered chat.
- **v0.5.0:** thinking models. gpt-oss-20b and Gemma 4 with thinking on, each reply split into its reasoning and its answer, logged, compared and replayed, and a quantized model file flagged where you choose a profile.
- **v0.5.1:** more models. Qwen3 8B, with thinking off and on, and OLMo 3 7B Think. Transformers profiles with the official weights for every shipped model but gpt-oss-20b, a picker that lists models first, with each one's size against this Mac's memory, and torch installed by setup.
- **v0.5.2:** updates and the strength preview. The install command moving an install to a new release, and setup bringing llama.cpp and changed models along while replay keeps each call's earlier model file. And Try strengths, which answers your last message at several strengths side by side in Compare, to use one in the chat or save it to the profile.
