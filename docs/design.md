# Design

Why Clarity works the way it does: each choice, what it costs, and what is out of scope. For what each key and command does, see [Reference](reference.md); for how to use them, see [Guides](guides.md).

## Principles

- **What you see is exactly what the model got, and every completed call can be replayed.**
- **No silent fallbacks.** If something can't be done exactly as configured, Clarity stops with a clear error. Two cases are flagged instead, on the record and on screen: a check that fails after a call, and a setting the Transformers backend can't apply.
- **What Clarity trusts.** It acts on these as written: its own code and locked dependencies, your llama.cpp build, the files it ships, your `local/` folder, and what you type or pass on the command line.
  - Everything else is untrusted: logs and exports (yours may be hand-edited, or someone else's), profiles and prompt files from someone else, downloaded model files and their chat templates, everything llama-server sends back and, from v0.3.0, every request from the browser.
  - Untrusted input may be refused, but it must never reach a command line, a file outside the project folder or a network setting unchecked. Logged flags therefore go through the same checks as `server.toml`'s, and a profile's prompt files must be inside the project folder.
  - A chat template is code. Jinja's sandbox keeps it from files and from Clarity's state, but not from looping. Clarity renders it when a profile loads and before each call, so a template that never finishes stops there, and every other render waits behind it.
  - In the terminal, Ctrl-C ends Clarity while a profile loads. Before a call, Ctrl-C only sends a cancel the render never checks. There, and on the page, only stopping Clarity's process ends it.
- **Clarity gets out of the way.** Being exact must not make common experiments awkward. Where a strict rule gets in the way, the answer is a small, explicit shortcut that is itself logged, such as `use_recommended = true`, not more ceremony.

## The prompt

**The client owns the prompt, down to the token IDs.** It renders the prompt and tokenizes it with the model's Hugging Face tokenizer at a pinned commit, then sends token IDs. No server applies a template or tokenizes.
- Cost: the tokenizer and template files must be in the Hugging Face cache, and `transformers` is a dependency (without torch).
- Check: on llama.cpp, after each call, the server's own decoding of the IDs must equal the prompt text, which shows that the tokenizer and the GGUF agree. [Call flags](reference.md#call-flags) gives this check, `prompt_echo`, with the other checks.

**BOS is decided per mode and logged.** Text and continuation mode follow `add_bos_token` in `tokenizer_config.json`, cross-checked by probing the tokenizer. If they disagree, the profile won't load. Chat mode never adds BOS, because the chat template decides.

**A text-mode reply stops where the model starts your next line.** A text-mode prompt is a plain document of `User:` and `Assistant:` lines, and nothing in it ends the reply. With a header line before the conversation, SmolLM2 goes on after its reply to write the next `User:` line in Clarity's live tests; on the conversation alone it ended at its end token. So text mode's default stop string is a new line with `user_name` and a colon, and the stop string is left out of the reply.
- Each shipped text profile writes it as its `stop` key, so the setting is in the file, not hidden. `stop = []` sends none, to see the whole continuation.
- Why the default stays: without it, a reply that goes on into a `User:` line holds text written as yours, and every later prompt carries it as history.
- Cost: a reply cut there loses whatever the model would have written after it. The facts line says `cut at "\nUser:"` when that happens.

**Chat templates come from a pinned repo and are logged by hash.** Each call logs the template's repo, commit, arguments and sha256, plus the `transformers`, `tokenizers` and `jinja2` versions, because rendering depends on all of them.
- A template can write today's date. Transformers gives templates `strftime_now`, which formats the machine's current local time. gpt-oss-20b's template calls it, so the same messages would make a different prompt each day.
- Clarity gives such a template a fixed date instead: the profile's `template_date`, a date or `"today"`. It's taken once when a chat starts, logged, and kept on resume.
- Clarity learns whether a template asks by rendering a short chat when the profile is prepared, not by reading the template, so a template that could ask but doesn't isn't refused.
- Every render runs with a clock that refuses when there's no date, so the machine's date never reaches a prompt.
- Cost: a profile on such a template needs one more line. A chat logged on one before the date was pinned can be read, replayed and exported, but takes no new message.

**Text that looks like a control token is a control token.** If a message or prompt file contains, say, `<|im_end|>`, the tokenizer reads it as that token, as Hugging Face does everywhere. Clarity keeps this standard behaviour so its IDs match those other tools build from the same text, and flags and warns about such calls instead.
- Cost: there is no way to send such text as plain text.

**Each call records where each message sits in its prompt.** A message's tokens differ from call to call. OLMo 3 ends only the last reply with `<|endoftext|>`. Gemma 4 strips thinking from earlier replies, and its larger models end the prompt with an empty thinking block when thinking is off. Qwen3 keeps reasoning only in replies after the last user message.

The spans come from each call as it was rendered, never from rendering the conversation again later. To find them, Clarity renders the call a second time with each message replaced by a unique placeholder, which shows the template's own text around each message. Then it puts the messages back and checks that the result equals the real prompt exactly.
- A template that trims a message's edge whitespace is matched by trying that message stripped, and the span says `trimmed`.
- A template that rewrites, drops or repeats a message gets no spans for that call, with the reason, never a guess. A call never fails over its spans.
- Tokens come from the fast tokenizer's character offsets, checked to give the call's own IDs and to cover the text without gaps. A token that crosses an edge belongs to the span it starts in, which says `edge_token`. In text mode, `User: ` is the profile's text, so a tokenizer that joins the space to the first word gives that token to the profile, not the message.
- Checked over 26 saved chat templates, plain messages give spans on all 26. With edge whitespace, 25 do. With a `<think>` block in a reply, 21 do: the Qwen3.5 and 3.6 family and Nemotron rewrite it.
- Cost: a second template render and a second tokenization per call.

**A prefill is text after the generation prompt.** The `prefill` setting's text goes right after the text the chat template writes to open a reply, or after `AssistantName:` in text mode, and the whole prompt is tokenized as one text. The model gets what it would have had if it had written the text itself, and the reply is split as if it had. A steering pair's opening goes in the same place. Two routes were not taken, because each sends another prompt:
- Transformers' `continue_final_message` renders the prefill through the template as the last assistant message, then cuts at its end (`utils/chat_template_utils.py`, transformers 5.22.2). A template can write a past reply differently from the start of a new one: Qwen3's, with thinking on, puts an empty think block before the text, and OLMo 3 Think's leaves out the `<think>` its generation prompt opens. Where the template trims a message, as Gemma 4's does, a trailing space is lost.
- llama-server, sent a final assistant message to continue, renders the messages before it with the generation prompt. For a model whose reasoning markers it knows, it then cuts the generation prompt at the reasoning start and writes the think block around your text (`common/chat-auto-parser-generator.cpp` at the pinned commit). On Qwen3 with thinking on, `Sure` goes after an empty think block, so the model is told it has finished reasoning.
- Cost: what a plain prefill means depends on where the template stops. It starts the answer on most models, the reasoning on OLMo 3 Think, and nothing a reply can start with on gpt-oss, which the `prefill_placed` check flags. The guide's table gives each shipped model ([Prefill a reply](guides.md#prefill-a-reply)).
- Cost: the prefill's first characters can join the template's last token into one, so the model starts from a token it wouldn't see there otherwise. The span before the prefill says `edge_token`.

**Continuation mode sends the document and nothing else.** A base model isn't tuned for turns, so its natural prompt is a document it continues. In continuation mode the prompt is the profile's `priming`, then your parts and the model's, joined with nothing between, after BOS where the tokenizer adds one. Your part is sent exactly as typed, spaces and line breaks included, and a send with no text continues the document. Text mode keeps its name and its `User:`/`Assistant:` transcript, so every profile and log written before reads as it did.

The document is tokenized whole for every call, as every other mode's prompt is. The other way, keeping the model's own token IDs and appending to them, was not chosen:
- The same text would give different IDs depending on how many sends built it, so what you see would no longer decide what the model gets.
- `/edit` and resume would need a second rule for text that has no IDs of its own.
- On llama.cpp a token that ends inside a character has no ID in the stream, so some replies couldn't be appended at all.
- Chat and text mode already tokenize every earlier reply again from its text.
- Cost: the model's earlier text can come back as other tokens than the ones it wrote. It may have written an unusual split, or its last token may join your next character. Each model part's span records `as_written`, so the record says when.
- Cost: there's no stop string by default, so a reply runs to `max_tokens` unless the model writes an end token or the profile sets `stop`.

**What you see of a prompt can't change your screen.** A prompt holds whatever text was sent, which can include control characters. An escape sequence can recolour or rewrite the terminal, and a text-direction control such as U+202E can reorder text on screen. The terminal's `/prompt` shows each control character but newline and tab, and each text-direction control, as ⟨U+001B⟩, the notation the web page uses for text-direction controls. The text sent and logged is unchanged, and so are `/prompt repr`, which shows each line as a Python string, and `--json`, whose JSON escapes them.

**Line endings are part of the prompt.** Prompt files are read byte for byte, and `.gitattributes` stops git from converting line endings in `profiles/` and the test fixtures, so a Windows checkout sends the same bytes.

**A model's end token comes from its own files, not from assumptions.** OLMo 3's template closes the last assistant message with `<|endoftext|>`, not `<|im_end|>`, and the model does the same. Both are end tokens in OLMo 3 Instruct's `generation_config.json`, and llama.cpp stops on either.
- The two backends can stop on different tokens. Transformers stops on the IDs in `generation_config.json` (or the tokenizer's end token, if the file lists none). llama.cpp stops on the end token in the GGUF and also on tokens it recognizes by name, such as `<|im_end|>`, `<|endoftext|>` and some fill-in-the-middle tokens (`vendor/llama.cpp/src/llama-vocab.cpp`).
- For SmolLM2 that is {0, 2, 4} on llama.cpp (4 is `<reponame>`) against {2} on Transformers. For OLMo 3 base, it's {100257, 100265} against {100257}.
- Clarity keeps each backend's own set and doesn't merge them, because merging would change what one backend does. Instead each call's end tokens are a fact (`end_tokens`) that replay, resume and the export check compare, so a difference is shown.

## Settings

**Every sampling value is sent, every time.** Each setting comes from the profile, then from the model's recommended values if the profile opts in, then from `defaults.toml`, whose values turn every sampler off. Every other field llama-server reports gets a fixed neutral value.

After each call, Clarity checks that the server echoed what was sent and reported no field Clarity doesn't know.
- Why: llama-server's defaults aren't neutral. And since the converter copies `generation_config.json` into the GGUF, those defaults can differ per model.
- Cost: the table of neutral values is tied to the pinned llama.cpp commit. An upgrade that adds a sampler fails the check until the table is updated.
- A setting acts only if its sampler is in `samplers`. A non-neutral setting whose sampler is missing is an error when the profile loads, not a value that silently does nothing.

**The model's recommended settings are opt-in.** With the shared neutral defaults, two models are compared under the same settings unless you choose otherwise. `use_recommended = true` is the one-line way to choose otherwise, and its values are logged with origin `model`.

**Seeds are always concrete, and the default is 42.** With a fixed default, on the same machine and build, the same message with the same history and settings gets the same reply, so a difference between two replies comes from what you changed. `seed = "random"` makes Clarity draw a seed and log it, because llama-server doesn't report a seed it picks itself, and a call with such a seed couldn't be replayed.

## The server

**Clarity starts its own llama-server.** Every output-affecting flag of the chat server is set in `server.toml`, and nothing is left on `auto`. Meaning search's embedder has its own flags ([Meaning search](#meaning-search)). `server.toml` accepts only a fixed list of flags, and the environment variables and config files llama.cpp would read are removed or refused.
- After startup, Clarity checks `/props` to confirm that the server it started has the expected model and context size, and that its build is the pinned commit. A build from another commit is an error.
- After each call, it checks that the process is still running and asks `/props` for the context size again.
- Nothing can change a running server's model or context: `server.toml` allows no flag that would, and the per-start key keeps other programs out.
- Cost: one chat model at a time. Switching to a profile with another model restarts the server.
- Only one chat model is ever in memory (a chat that searches by meaning also runs the embedder beside it). If a new model fails to start, the previous one is started again, so a bad `/new` or `/profile` leaves you where you were.
- The exception is a failed start that was the open conversation's own: the same backend, model, weights and context size. **Start the model again**, a **Replay** or `/new` on the same profile make such a start after its server stopped. The same start would fail the same way, so it isn't tried again, and the conversation stays with its model stopped, to be tried again.
- The server never parses the model's chat template (`no-jinja`). Clarity doesn't use it, and OLMo 3's fails to parse in llama.cpp, which would stop the server from starting.
- With GPU layers requested, a model that lands on the CPU is an error. Clarity reads where the weights went from llama.cpp's startup output, which reports it only at `log-verbosity` 4.

**Each server start gets a new random key.** llama-server answers any program that can reach its port, including a web page open in your browser. By default, its CORS headers let any site read the replies. Clarity passes a new key in the server's environment at each start (`LLAMA_API_KEY`) and sends it with every request. It also turns off the `/slots` endpoint and the built-in web UI, which would show prompts or stay public. Only `/health` answers without the key.
- The key is never logged. At `log-verbosity` 4, llama-server prints its last four characters. Clarity replaces that line in the startup output and the server log.
- Cost: the key is in the server process's environment, which other programs running as you can read. The key keeps out web pages, not your own programs.

**The context size is per profile.** A long document needs a large context, and a large context takes memory a short chat doesn't need. A profile can therefore set `ctx_size`, and the rest use `server.toml`'s `ctx-size`. The size goes into the server's flags, so argv, the `/props` check and the log agree. Each conversation logs the size and its origin, and each call logs `n_ctx`.
- `/set ctx_size` changes it for one chat, so hitting the limit doesn't need a new profile. With no value, it goes back to the chat's base: the profile's size, or a resumed chat's logged one.
- Cost: switching between profiles of different sizes restarts llama-server, which reloads the model.
- Replay runs a call at its logged size, so the size is never a hidden difference between a call and its replay. In a chat at another size, Clarity refuses `/replay` and names the size to set. This is a rule about conditions, not a measured difference: on SmolLM2, 4,096 and 8,192 gave the same tokens in 6 of 6 seeded requests.
- The chat's size changes only after the new start works. A refused size starts the old one again, so a call never runs at a size the chat doesn't show. The same holds for steering: a new strength on llama.cpp is the chat's only once the start worked. If the chat's model file was deleted, the start refuses before the old server stops, and that server runs on.
- llama-server quietly caps a size above the model's training context. Clarity refuses it instead, naming the limit.

**On a Mac, Clarity refuses a context size whose memory doesn't fit.** After llama-server starts, Clarity adds up what it put on the GPU (model, context cache, compute buffers) from its startup log. It compares that with Metal's `recommendedMaxWorkingSetSize`, which Apple describes as an approximation of how much memory the GPU can allocate without affecting its performance. Other apps' memory isn't counted, so the check catches a size that can't fit, not one that a busy machine can't fit right now.
- Metal's figure counts only the process that asks, so it doesn't see Clarity's other server either. When a chat that searches by meaning runs the chat server and the embedder, whichever starts second adds the running one's logged total to its own. If the two don't fit, Clarity refuses that start and gives both figures.
- The ways out are a smaller chat model, a lower `ctx_size` or `search_method = "words"`, since the embedder's 8,192-token context is fixed.
- The Transformers backend checks its weights only ([The Transformers backend](#the-transformers-backend)). Other GPUs log the figures only, until the Linux release.
- Measured, not modelled: on OLMo 3 7B the context cache took 2,752 MiB at 8,192 tokens and 5,824 MiB at 32,768. The compute buffers took 237 and 645 MiB with flash attention (609 and 2,193 MiB without).
- The log also prints text from the model file as it is: its keys' names in the key dump, its tokens' text in the vocabulary's and print_info's lines and in the end tokens' logit-bias lines, and the chat template's example. That text can print lines that look like llama.cpp's own, so each figure, and each line the placement check reads, is taken only from a stretch of the log that holds none of that text. The stretch starts at a line llama.cpp prints once in a real start. Each of those lines must appear exactly once, or Clarity refuses the start. On every start, they are the context's line and the server's slots line. A start that asks for the GPU adds the lines giving the file's size and announcing the tensors' load.

**The model file's banned tokens are recorded.** A GGUF file can list token IDs to ban from every reply (`tokenizer.ggml.suppress_tokens`). llama.cpp's converters write it for some models, such as Gemma 4 Unified (from `generation_config.json`) and MiniMax (token IDs with zero embeddings). llama-server adds minus infinity to each banned token's logit, beside the request's own logit bias, so no request can lift the ban, and `generation_settings` doesn't show it. It drops IDs outside the vocabulary, which can't be in a reply anyway.
- Clarity reads the list from llama-server's startup log, where llama.cpp prints each of the file's keys at `log-verbosity` 4, and records it in `server_start` (`[]` for none). The log must hold as many keys as llama.cpp says it dumps, so Clarity refuses a log cut short rather than read it as no ban.
- On a file with a ban, each call's `backend_settings` lists it with origin `model file`, `/settings` shows it, and the `suppress_tokens` check confirms that no banned ID is in the reply.
- Clarity reads the log rather than the file: it already captures the log, so there's no file parser and no new input.
- llama.cpp prints a key's value cut to 40 characters, brackets and separators included. A list longer than that, or a log Clarity can't read the key from, refuses the start: this version can't run such a file. Clarity also refuses a dump with no key line at all, so `[]` always means the file has no ban.
- Clarity searches every line of the startup output and counts every line naming the key. Two such lines refuse the start. Text from the file can't hide the real key line, since llama.cpp prints each key on its own line and refuses a file with a duplicate key.
- The risk left: text from the file holding a newline, such as a key's name or the model's name, can print a fake key line. With the real key present that makes two lines, which Clarity refuses. Without it, Clarity would log a ban that isn't applied, and the check flags a reply that holds a "banned" token.
- Logs before v0.4.0 don't record the ban, which llama-server applied all the same.
- The Transformers backend doesn't apply the file's ban, since it loads the source weights, not the GGUF. It sends `suppress_tokens = None`, with origin `backend`. For such a model, the two backends sample from different distributions, and each one's settings show it.

**A cancel works from any thread, and never adds an empty reply.** Whatever starts a call, such as the web page or a script, makes a cancel signal for that call alone. A late cancel can't stop the next call, and one sent while the prompt is still being built stops the call before anything is sent.
- The llama.cpp backend checks the signal between stream lines. Clarity asks llama-server for a ping each second while it reads the prompt (`sse_ping_interval`, whose server default is 30 s), so the call returns within about a second even then.
- Closing the stream tells llama-server to stop, which it does once it finishes the piece of the prompt it's working on (`batch-size` tokens). Measured on OLMo 3 7B on an M2 Max: a cancel half a second into a 6,000-token prompt freed the server after 4.3 s, and the whole prompt takes 14 s. A cancel never needs a server restart.
- A cancel before the first token is logged like a failed call, with `cancelled_during: "prompt"`, and your message is offered back. A reply with no text would be a turn nobody wrote.
- Cost: the Transformers backend checks only as each token arrives, so a cancel during its prompt pass takes effect at the first token.

**No prompt cache, no context shift.** A cached prefix can change results, and context shift drops tokens without saying so.
- Cost: every call processes its whole prompt, which is slower in long conversations.

**The context guard allows a call only if prompt + `max_tokens` < context.** At exactly prompt + `max_tokens` = context, llama-server returns every token but marks the reply truncated, so the guard refuses that case (checked live).

## Models and files

**Models are pinned and converted locally.** `models.toml` names a repo and a full commit hash. `fetch` converts with the llama.cpp checkout's own converter, in its own environment, and records everything it resolved in `local/models.lock`.
- The converter's environment is `models/.converter`: a fresh venv on a Python 3.13 that uv installed itself (`uv venv --managed-python`), with nothing from Clarity's environment, folder or uv's config files.
  - It holds the packages `src/clarity_chat/converter-requirements.txt` pins, installed with `uv pip install --require-hashes --no-build`, so a file whose sha256 doesn't match is refused. `--no-build` installs wheels only: an sdist's build dependencies would come from the index unhashed, and its build backend would run.
  - Both commands run the uv that runs Clarity (uv sets `UV` to itself), since the install command's `PATH` doesn't hold `~/.local/bin`, where uv's installer puts uv.
  - uv's environment variables still apply, except `UV_PYTHON_PREFERENCE`, which can't be used with `--managed-python` (uv 0.11.19 refuses the two together). An index those variables name (`UV_DEFAULT_INDEX`, say) is used. The hashes, with `--no-build`, cover every file it serves.
  - Clarity makes the environment before the first conversion, and first prints that it's making it, with each package checked by its sha256. Clarity makes the environment again when the requirements file or the commands that make it change, or when its Python is gone: it links to the Python uv chose, which can be removed. A marker inside it holds the sha256 of both, written only after the install succeeds.
  - `uv run --with-requirements`, which made the environment before, checks no hashes.
  - The file ships beside the converter's shim rather than in the folder fetch writes to, so a scratch folder converts as Clarity's own does.
- The pins are the versions bge-m3's conversion recorded, from PyPI, with the hashes of every file PyPI has for them. llama.cpp's own requirements give ranges, not hashes. They admit sentencepiece 0.2.3, whose `model_pb2` needs protobuf 5.26 or later, while the same requirements cap protobuf below 5: bge-m3's SentencePiece vocabulary failed to load. The file pins 0.2.2, which imports with protobuf 4.
- A new llama.cpp pin can need new requirements, and a live test fails when a pin falls outside the ranges llama.cpp's files give at its pinned commit. Then the file is compiled again ([The converter's requirements](../CONTRIBUTING.md#the-converters-requirements)), and its header has the whole command.
- **The converter runs no model repo's code.** It loads tokenizers with `trust_remote_code=True`, and at its pinned transformers a LightGlue `config.json` asks for trust as well ([GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r)). A model's files can then name a class in a `.py` file: beside the config (a file another tool left in the shared cache), in another repo the cache holds, or in a folder path. Fetch downloads no `.py` file and the converter runs offline, but each of these is already on disk.
  - Every such load goes through two functions in transformers' `dynamic_module_utils`, which transformers calls by their module names. Clarity's shim replaces both before the converter starts. A replacement records the refusal, then raises an exception that `except Exception` doesn't catch, so the converter stops there rather than try another way to load the same files. The shim exits with code 3 whenever one was refused, whether the converter then raised, returned or exited 0, and fetch turns code 3 into its refusal ([`clarity fetch`](reference.md#clarity-fetch)). A transformers without either function stops the shim before the converter runs.
  - A pickle can run code too, and at the converter's pinned transformers Bloom's and Cohere's fast tokenizers unpickle bytes made from a model's `tokenizer.json`, with no variable to gate it. So the shim also replaces `pickle.load` and `pickle.loads` with an unpickler that builds only what those tokenizers pickle: a class from `tokenizers.pre_tokenizers` or `tokenizers.decoders`, by its plain name. It refuses any other global by name, with the same exit code. That includes a dotted name, which would reach anything the module imports, and a numpy object array, so REALM's records file can't run code even with `TRUST_REMOTE_CODE` set. `torch.load` with `weights_only` uses torch's own unpickler, which the shim leaves alone. No shipped model's conversion unpickles anything this way.
  - Two variables would let a model file's pickle run with no repo code, so the converter runs without them. With `TRUST_REMOTE_CODE` set, transformers' own loaders unpickle a model's files for three model types: Transformer-XL's vocabulary and corpus, REALM's block records, and RAG's passages and index metadata, which RAG's legacy index reads from any path its config's `index_path` names. With `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` set, a `torch.load` that doesn't say `weights_only` unpickles in full. Either may be set for another tool. At the converter's pinned packages a fetch of a shipped model reaches none of these loads. The Transformer-XL and RAG loaders need sacremoses and datasets, which the converter's environment doesn't install. REALM's block records are a `.npy` file, which fetch doesn't give the converter unless a model's `weights` names it. llama.cpp's converter passes `weights_only=True` to every `torch.load`. Leaving the variables out keeps a later pin from opening a load.
  - `NO_LOCAL_GGUF`, set at all, makes the converter write the file with the gguf package its environment installed instead of the one at the pinned commit. A fetch stops on it rather than change which code writes the GGUF.
  - Cost: a model that needs its own code can't be converted. A GGUF its publisher made still works, on the `gguf` route.
  - Narrower checks were weighed. Refusing by model type or by config key lists only the inputs known today. Refusing a snapshot that holds a `.py` file stops a user whose other tools left one there, with no fix they can apply. Scratch Hugging Face folders close only the other-repo case. The guard closes every path at the one place they meet.
- **The converter is given only the files fetch downloaded.** Fetch converts from `models/NAME/REVISION`, a folder of links to the snapshot's files that the download's own lists select: the source patterns and the entry's `weights`, without `original/`. One helper gives both the download and the links their lists, so the two can't drift. The snapshot folder in the Hugging Face cache is shared with other tools, and the converter reads more from its folder than fetch downloads. It copies a `README.md`'s front matter into the GGUF, so a model card another tool downloaded there changed a model's bytes.
  - The links' targets are absolute, so a moved Clarity folder keeps them. The folder is named for the revision, as the snapshot is, since the converter falls back to its folder's name for the model's name.
  - Before it links, fetch deletes an earlier fetch's links. It deletes only what it made: links, one at a time, and Finder's `.DS_Store`. It stops rather than delete any other file, even one put there while it deletes. A link the system refuses stops the fetch: no silent fallback to the snapshot.
  - One fetch of a model converts at a time. Two would share its links, the converter's output file, its versions file and `convert.log`, so one could record a sha256 the other's file doesn't have. A converting fetch holds a lock on `models/NAME/fetch.lock`, and a second fetch of the model stops at once rather than wait unseen. The system frees the lock however the fetch ends, a crash included.
  - Given, not limited to: a link follows a snapshot file that itself links outside the cache, and a repo's tokenizer config can name a vocabulary file by its absolute path, which the converter reads. The links also hide stray `.bin`, `.pt` and `.pth` files in the snapshot, which the converter would load when a folder has no safetensors files.
  - The lock's `converter.command` names the links folder. `source_dir` still names the snapshot, which the Transformers backend loads.
  - **The model card stays out of the GGUF.** Adding `README.md` to fetch's patterns instead would change six shipped files, bge-m3's among them. A new bge-m3 file changes meaning search's setup, so every document's vectors would be built again ([Meaning search](#meaning-search)).
- Every fetch writes `local/models.lock`, which git ignores. Fetching never changes a tracked file, so a call logs `client.dirty: true` only for a real edit. An entry there wins over the shipped `models.lock`'s entry of the same name.
  - Cost: a user's entry stays in force until a fetch replaces it. A pin changed in `models.toml` makes it refuse, with the fetch hint.
- The shipped `models.lock` is the reference. A shipped model's entry is copied there from a fetch ([Release checklist](../CONTRIBUTING.md#release-checklist)), and CI verifies its own fetch against that entry. Lock paths are relative to the repo or written as `~/...`, so an entry carries no user name when it's committed.
- The full sha256 is computed at fetch. A server start checks only size and modification time, which is fast, and `clarity verify` re-hashes on demand.
- A copy or `touch` changes a file's time and not its bytes, and a refusal that sends you to a terminal is no help on the page. That's why a new chat, a resume, a restart in a chat (a new context size or strength) and the embedder's start hash a GGUF whose size matches its lock entry and whose time doesn't.
  - If the bytes match, they record the new time in `local/models.lock` and go on. One line says the file's modified time changed, its bytes still match, and the new time is recorded. After a restart in a chat, the next reply shows that line, and its call logs it. A call that fails first logs it too and leaves it for the next reply, so each record says what was true at its call. If the bytes don't match, they refuse with the fetch hint, as they do at once for another size.
  - A restart in a chat also reads the lock entry again, so a moved pin is refused there too. A GGUF can change while a chat runs (`clarity fetch` in another terminal, or a copy over it), and the next call must not log the old file's sha256. A refused restart leaves the model running as it was, unless the file was written in place (below): then it stops the model.
  - A re-hash is the stronger check, so this isn't a fallback.
  - Replay and a batch run keep the refusal for a changed time, and send you to `clarity verify`, since neither should write the lock partway. For another size they give the fetch hint, as a start does: verify would only confirm it.
  - The profile listing and setup's "fetched" check the size only, and never hash or write. Listing every profile mustn't take a minute per model, or change a file.
- A running server is kept for the next profile only if its file is the same: the path still names the file the server started on, with its size and modification time unchanged. `fetch` replaces a file by rename, so the path names a new file, and a model fetched again while its server runs restarts the server.
- **A model file written in place stops its server.** llama-server maps the GGUF shared, so a write over the file (a `cp`, which keeps the inode) changes the weights the running server reads, and the lock's sha256 no longer names them. A fetch makes a new file by rename, and the server keeps reading its old one.
  - Clarity opens the file just before the server does and holds it until the server stops. Before each call, Clarity stats the file it holds, not the path. Another size or modification time stops the model and refuses the call before anything is sent or logged, even after a fetch has put a new file at the path. A fetch, or a deletion, leaves the held file as it was, so the call goes on. A restart in a chat hashes a changed file instead, as any start does, and stops the model only when it refuses.
  - After each call, cancelled ones included, Clarity stats the file once more. A write while the call ran fails the call's `model_file` check and stops the model: the reply may come from either version of the file, but it's complete, so it's logged with the failed check.
  - The check sits in the backend's `complete()`, which every call passes through, and in the session before a call begins its turn or record, so no caller leaves half a turn or a run row behind.
  - A stat can't tell a `touch` from a write, so a touch stops the model too. Start the model again hashes the file, as any start does: if its bytes match, it records the new time and goes on. A stat per call is cheap; a hash per call would read the whole file each time.
- A ready-made GGUF takes its tokenizer from the model it was made from, and the check after each call shows whether the two agree.
- **A chat model fetched again keeps its earlier file, so calls made on it still replay.** A new pin, llama.cpp commit or converter can give a model other bytes. A call logged on the old file would then replay on the new one, with the file as a difference.
  - When a fetch's GGUF differs from the one `local/models.lock` records, and the old file is still there and matches its record, the fetch keeps it. It lists the old file's records in the entry's `earlier`.
  - A converted model's old file is renamed with the first 12 characters of its sha256 (`models/NAME/NAME-bf16.834457390167.gguf`). A ready-made GGUF stays at its path in the Hugging Face cache. A kept file can be listed at the path the new file takes, as after a release that names its output otherwise. It moves aside the same way.
  - Each file is listed at its new name in `local/models.lock` just before it is renamed, with the size and time a rename keeps. The conversion runs before any rename, so a fetch that fails at any step leaves no kept file unlisted.
  - `clarity replay`, outside a chat, runs a call on the earlier file it was made with, after a start's check. A replay in a chat runs on the chat's model, as before.
  - The search model's file is replaced, since no call replays on it.
  - Cost: disk. Each kept file is a whole model, and Clarity never deletes one. The fetch gives its size and says that you can delete it.
- **The `safetensors` route fetches a model's official weights and converts nothing,** for a model whose weights llama.cpp's converter can't convert. Gemma 4 E4B is one: the converter pins transformers 4.57.6, which can't read Gemma 4's tokenizer config.
  - Fetch hashes each file in the model's Hugging Face snapshot folder that the source patterns match and records it in `source_files`. Unlike the convert route, it doesn't leave out `original/`, and the folder is shared, so a matching file another tool downloaded there is hashed too. It checks them against the shipped `models.lock`'s entry for the same route, repo and revision. A convert-route model has its GGUF's sha256 as that witness, and this route has no GGUF.
  - A start compares each listed file's size, and only `clarity verify` re-hashes.
  - Cost: with no file for llama.cpp, the two backends can't be compared on that model's weights.
  - A convert-route fetch hashes the weight files Transformers loads too, before the converter runs, and records them in `weight_files` beside the GGUF's sha256.
- A gated repo, such as Meta's Llama 3.1, is fetched with your own Hugging Face login (`hf auth login`), which the Hugging Face library reads. Clarity never asks for, stores or logs a token, so it holds no credentials. Without access, `fetch` stops and says how to get it.

**Shipped files stay read-only, and your files live in `local/`.** Clarity never edits `models.toml`, `profiles/`, `defaults.toml` or `server.toml`. Your own profiles go in `local/profiles/` and your own models in `local/models.toml`, which git ignores, so a `git pull` never touches them. A new kind of write must be visible to you when it happens.
- A profile or model name that exists in both places is an error, because the name must say which file it means.
- Your models' lock entries are read from `local/models.lock` only. Where an entry came from isn't logged, so a call's `model` is the same on either.
- Clarity writes into `local/`, `logs/`, `runs/`, `models/` and the Hugging Face cache. Setup also writes `vendor/llama.cpp` and the Desktop launcher ([Setup](#setup) lists everything the install writes).
- Clarity appends to a log you name (`clarity replay`, `clarity mark`, `clarity note`), and replay also puts the server's output next to it.

**The shortlist is for display, and it must be there.** `shortlist.toml` names the shipped models `/profiles` and the picker lead with, and why. No prompt, setting or log record reads it, so it can't change a reply. It names `models.toml`'s models only, so a model of your own is never grouped under a shipped one. Clarity refuses a missing or empty file, as it refuses a missing `models.toml`: without the shortlist, every shipped model would be listed as one of yours.
- Cost: a broken file stops every list of profiles until it's fixed, not only `/profiles`.

**Official weights come first.** In a checkpoint's rows, the shipped Transformers profiles come before the llama.cpp ones, so a model's first profile runs its official weights where it has one. A quantized GGUF holds other weights, and a vector made on one set may steer the other differently. A new model's Transformers profile takes the plain name (`qwen3-8b`, `olmo-3-7b-think`); the older llama.cpp profiles keep theirs. Nothing else is reordered: the starter stays `gemma-4-e4b` on llama.cpp, which holds about 3.3 GB on the GPU against about 15 GB for the official weights.
- Clarity never picks a profile by machine, so a profile means the same setup on every computer. Each row shows its weight size instead. A row is marked when its size is larger than Metal's recommended maximum for this Mac's GPU, above which a start on the GPU refuses. The one default that depends on the machine is the Steer page's target ([One click](#one-click)).

## Commands, processes and logs

**Every chat command is in one table,** which the terminal, `clarity chat --json` and the web interface all run. Each command returns its result as data and reports what happens while it runs as events: reply text as it streams, a model starting, and every record written to the log. That means a script or another program can do anything you can do in the terminal, and see what you'd see.

**One running Clarity per project.** `chat`, `ui`, `run`, `replay`, `vector make` and `setup` hold a lock on `local/clarity.lock` while they run. A second one stops and says which process holds it. Two would load two models, more memory than a laptop has, and could write to the same log. The operating system releases the lock however the process ends (on Windows, possibly after a short delay), so a crash never leaves it stuck.
- `clarity mark` and `clarity note` only append a line, so they don't take the lock.
- Who holds the lock is in a separate file, `local/clarity.json`, because on Windows a locked file can't be read by another process.

**A crash doesn't leave a model in memory.** llama-server runs in its own process group, so it outlives a Clarity that is killed or crashes, holding 14 GB or more. Two things prevent that:
- SIGTERM, and SIGHUP from a closed terminal, exit Clarity through its normal cleanup, which stops the server.
- While a server runs, its port, process ID and key are in `local/clarity.json`, and so are meaning search's embedder's, under `embedder`. If Clarity dies anyway (`kill -9`, a power cut), the next `chat`, `ui`, `run` or `replay` finds them there and asks that port's `/props`, with that key. Only an answer naming the same model stops the server, and Clarity says that it stopped a llama-server an earlier Clarity left running.
  - That answer proves something on that port holds the record's key and serves the record's model, not which process it is. The process Clarity signals is the one whose ID the record holds, which Clarity trusts as part of your `local/` folder.
  - Anything else is reported and left alone. No process list is read, so this works the same in a sandbox and on Windows.
  - A Clarity older than v0.4.1 doesn't read `embedder` and rewrites the file when it starts, so it leaves an embedder a crash left running, with no record of it: stop that `llama-server` from Activity Monitor.
- Cost: a per-start key sits on disk while the server runs, readable only by you.

**Logs are append-only JSONL,** one file per chat conversation and one `calls.jsonl` per batch run, with a schema version. Every call writes a record, including failed and cancelled ones. Readers ignore keys they don't know, so later additions need no format change. `logs/` and `runs/` are private and gitignored.
- A line cut off by a crash or a full disk stays as it was. The next write ends it and adds a `torn_line` record naming it, and Clarity says that the line was cut off and stays as it was. Until then, readers treat a last line with no line end as not yet written, so reading a log never writes to it.
- A line a `torn_line` names is never a record, even if it parses, and neither are malformed lines just before it, so a log reads the same before and after it's mended. Any other damage still stops the readers.
- `/prompt`, `/probs` and `/compare` answer for any reply in a log this version of Clarity wrote: the current one, or any by its call ID.
- Cost: a chat keeps every call record in memory, about 4 to 5 times its size in the log. Each prompt is capped at the context size, so this grows with the number of calls: 400 calls at an 8,192-token context hold about 200 MB. A 32k context with `logprobs` on comes nearer 1 GB, and on Transformers that's in the same process as the model.

**Failure policy.** Configuration problems are errors before anything is sent. A failed check after a call is a flag on the record and a warning in the terminal. In a batch run, it stops the run, except `prefill_placed`: a prefill the model's format can't place is the run's own setting, so that flag is logged and the run goes on.

## The Transformers backend

**It runs the same weights in-process.** It loads the official weights the GGUF was converted from, in bf16, and is given the same prompt token IDs as llama-server. The two backends can then be compared, and a call's activations can be read in PyTorch. A `safetensors`-route model has no GGUF beside its weights, and runs on this backend only. On a bf16 file, the two backends generated at about the same speed on a 32 GB Mac.
- It loads safetensors only (`use_safetensors=True`). Otherwise Transformers takes the first of `model.safetensors`, its index and `pytorch_model.bin` it finds in the folder, and doesn't say which. The folder is the Hugging Face cache's, which other tools write to, so a pickle nobody listed or hashed could load.
- Clarity refuses a checkpoint missing a tensor the model needs, and names the first few. Transformers would fill each at random, warn, and load on, so the replies wouldn't be the published model's and would differ with the seed.
- Gemma 4 loads its text model only. Google's checkpoint also holds an audio and a vision tower, about 0.96 GB of its 16 GB, which a text prompt never reaches. The audio tower has no `sdpa` attention, so it can't load as the rest does.
  - Clarity sets the config's `audio_config` and `vision_config` to None before the load, so the towers' tensors stay on disk. The start says in one line that Gemma 4's audio and vision parts aren't loaded, and `server_start` lists them in `weights_not_loaded`.
  - Clarity refuses another tensor Gemma 4 doesn't use, since it means the checkpoint doesn't match the model. For other models such a tensor is listed there and loads nothing.
  - Loading the towers anyway would cost about 1 GB of memory for weights no call uses, and a separate attention setting, `eager`, for the audio tower.
- Every output-affecting `GenerationConfig` field is set on every call, and the model's own generation config is replaced by an empty one at load. Otherwise Transformers fills unset fields from the model's file and then from its own defaults (`top_k` 50, for one).
  - Only `eos_token_id` comes from the model: from its `generation_config.json`, or, if that lists none, from its tokenizer's end token, which Clarity says at start. The IDs and their source are logged and shown in `/settings`.
  - Some models need the second: OLMo 3 base's file lists no end token, and Qwen3.5-9B ships no file. Transformers' own fallback, `config.json`, would give Qwen 248044 (`<|endoftext|>`), not its chat stop `<|im_end|>` (248046).
  - A model with an end token in neither is an error.
- A stop string counts only in the reply, as on llama-server, which searches the generated text alone. Transformers' own `stop_strings` match the end of the whole sequence, prompt included, so a prompt that ends with a stop string's start would stop the reply where the model writes the rest, and the reply would keep that text. So Clarity gives `generate` the stop strings as a criterion of its own: Transformers' matching, on the reply's tokens alone. The logged request's `generation_config` keeps them, and the config `generate` gets has none.
- The attention implementation is set to `sdpa` explicitly, because Transformers' default falls back to `eager` without saying so.
- Some settings can't run on Transformers as written (see [Settings](reference.md#settings)). They are recorded as not applied rather than refused, so a profile still runs on both backends and the record says how they differed.
- Clarity refuses `PYTORCH_ENABLE_MPS_FALLBACK` on MPS, because it would run unsupported operations on the CPU without notice.
- On MPS, Clarity refuses a start whose weight files are larger than Metal's recommended maximum, `torch.mps.recommended_max_memory()`. The weight files are those Transformers loads: `model.safetensors`, or the files its index names. The refusal comes before anything loads, with both figures, and before the weights are fetched, from the lock's sizes.
  - A start on any device that finds no such files is refused before anything loads, with the folder's name. Transformers' own load would fail with an error of its own.
  - The tokenizer loads next, before the model, and a tokenizer Transformers can't load is refused with the folder's name and Transformers' reason. Transformers, not a list of file names, judges which files make a tokenizer, so no layout it loads is refused.
  - One click makes the same check on its maker, and so does `clarity setup --steering` once torch is installed (before its question, when torch was there already), so nobody downloads weights Clarity would refuse to load. That check needs torch: without it, one click asks for torch and makes no memory claim.
  - Only the weight files are counted, Gemma 4's towers too (about 0.96 GB that doesn't load). The context and the activations aren't, and neither are other processes, the embedder's server included, so the check catches a model that can't fit, not one that a busy machine can't fit right now.
  - The CPU and CUDA get no memory check.
- PyTorch's deterministic mode is never turned on: in inference it makes nothing deterministic on MPS or CPU and can only raise errors. Its state is logged.

**Token probabilities come from the raw scores, on both backends.** With `logprobs` on, each backend records the model's raw scores for each token of the reply, taken before any sampler, as log-probabilities. That means the numbers say what the model itself gave each token, not what temperature or `top_k` did to it. One view is recorded on both backends, the record names it, and the call's `backend` says which computed it. A post-sampling view isn't offered: it drops the tokens the samplers removed, so it can't be compared across backends.
- On Transformers, `generate` also returns each step's logits, and Clarity turns them into log-probabilities after the reply is done.
- Its log-softmax runs on the CPU in float32. On MPS, the same row gave slightly different results (in about the 7th significant digit) depending on how many rows were processed together. On the CPU it didn't. The inference from that test: only the logits depend on the device, and a recompute that reduces the same way gets exactly the same numbers from the same logits.
- Measured on SmolLM2 on CPU and MPS: the logged probabilities equal a step-by-step recompute with the cache exactly, and turning `logprobs` on doesn't change the reply.
- Cost: the scores stay in memory until the reply is done, about 0.4 MB per token for a 100,000-token vocabulary. The log grows by about 0.8 MB per 4,000-token reply at `logprobs = 5` (estimated from the width of the stored numbers).
- On llama.cpp, Clarity sends `logprobs` as `n_probs` and reads each token's entry from the stream chunk that carries the token. llama-server takes the context's logits before its sampler chain, so before any logit bias too, and does a float32 softmax over the whole vocabulary. Clarity records the numbers as sent and doesn't recompute them.
- Asking llama.cpp for probabilities changes the last step of its sampler chain in two cases: `temperature` last at 0, and `top_k` last at 1. Without `n_probs` such a chain ends in the greedy picker; with it, in the seeded random picker. By llama.cpp's source the token is the same: with `top_k` last at 1 one token is left, and with `temperature` last at 0 the random picker takes the one weighted token unless its draw is exactly 0. Measured on SmolLM2 on llama.cpp, seed 42, 128 tokens: temperature 0, temperature 1, and `top_k` 1 last at temperature 0.7 each gave the same reply token for token with `logprobs` 0 and 5. The live tier keeps that test.
- Where the two backends' numbers part: llama.cpp's softmax is float32, so for the same logits the two agree within float32 down to about -87, float32's smallest normal probability. Below that llama.cpp's numbers lose precision, and below about -104 it sends -3.4e38, float32's lowest number, where Transformers records a finite number.
- A cancelled reply keeps its probabilities on llama.cpp, for the tokens that arrived. On Transformers it has none, because a cancelled `generate` returns no scores. Dropping llama.cpp's to match would throw away data.

**The recompute check gives facts and numbers, not a verdict.** A notebook that recomputes an export's probabilities under other conditions gets other numbers, so `clarity_chat.recompute.check` lists each condition that differs and measures the largest gap and the changed top choices. It sets no threshold: what matters depends on the experiment.
- It recomputes step by step with the cache, as generation ran. In bf16, one pass over the whole sequence differs even under the same conditions, because the sums run in another order and round differently.
- In one 60-token SmolLM2 run, on the CPU in bf16, one pass gave a gap of 0.139 and 2 changed choices, against 0 step by step. The 0.139 is about as large as the gap from loading the model in float32 (0.133). In another such run, one pass gave 0.177 in bf16, and 0.0000145 with no changed choices in float32.
- With the same weights, precision, device, attention implementation and library versions on the same CPU, the check's gap was exactly 0 in Clarity's tests.
- A notebook that reads a logged call's block outputs runs the call again, step by step with the cache ([Read a block's output from a logged call](guides.md#read-a-blocks-output-from-a-logged-call)). A llama.cpp call can't be read that way, because llama.cpp ran a GGUF (`model.gguf_sha256`) with its own kernels.

## Steering vectors

**Steering adds a pinned vector, on either backend.** A profile names a control-vector file (llama.cpp's format, as repeng and `clarity vector make` write it) by path and sha256. The vector, scale and blocks are in the call's request, so a replay applies the same ones.
- On llama.cpp, llama-server adds the file itself from its start, so a new strength starts it again. In two tests on an M2 Max, `gemma-4-e4b` started again in 0.7 s and 1.0 s after `/set steering_scale 0`.
- On Transformers, for each call, a forward hook adds the scale times `direction.N` to the output of block N at every position. The hook comes off when the call ends, however it ends. A check confirms every forward pass of the call ran each steered block once.
- On MPS, Transformers decides to stop one step late and runs one more pass, which it then undoes. A call can therefore have one more pass than reply tokens, and that pass is steered too.
- The hooks run before the ones Transformers uses to record `hidden_states`, so a notebook reading activations sees the steered values.
- Clarity reads the vector file, and a model file's header (below), with its own small reader rather than the `gguf` package. For the vector, it parses the bytes it hashed, in one read, and every malformed file gets a message saying what was wrong.
- The scaled vector is computed in float32 and cast once to bf16, as repeng computes it (casting first and scaling in bf16 rounds differently), then added in bf16. llama.cpp adds it in float32 to float32 hidden states: the same sums, not the same numbers.
- Measured once, on SmolLM2's first token at scale 64, with Transformers in float32 on the CPU and llama.cpp on Metal, steered at blocks 1, 15 and 29. The two backends' top-10 log-probabilities differed by at most 0.025 to 0.053, about the 0.049 they differ by unsteered, while the vector itself moved them by 0.85 to 5.6. The measurement shows that on SmolLM2, llama.cpp's block N is Transformers' block N.
- llama.cpp's code says the same for the four model types steering runs on. Its loader puts `direction.N` at layer N, and its `llama`, `olmo2`, `gemma4` and `qwen3` graphs add that to layer N's output, counting from 0, as Clarity's hook does.
- Clarity refuses block 0, only because llama.cpp has no vector slot for block 0 and its loader refuses `direction.0`. Clarity keeps a vector usable on both.
- The last block can be steered. But repeng, which steers it by default, reads that block's output after the model's final normalization (Transformers' last `hidden_states` entry). Such a vector is trained on a different quantity than the one it's added to, and the guide says to leave it out.
- Steering runs on model types `llama`, `olmo3`, `gemma4` and `qwen3`, whose blocks Clarity has checked return a plain tensor. Clarity refuses other types until they're checked.
- One table in `steering.py` says where each type keeps its blocks and its sizes. Gemma 4 keeps its blocks at `model.model.language_model.layers` and its sizes under `text_config`, with none at the top level. The checks, the hooks, `make` and the backend's positions check all read it, so none of them can look in a different place. The backend runs any model unsteered, so for a type not in the table its positions check reads the top level.
- On llama.cpp, the vector is checked against the model file itself, before the server starts. Clarity reads three keys from the GGUF's header (the architecture, the width and the block count) and finds the architecture's types in the same table. Then it runs the same check, at the same moment as on Transformers.
  - The header names an architecture, not a model type, so llama.cpp can't refuse an unchecked type that shares a checked one's architecture. A Mistral GGUF (architecture `llama`) or an OLMo 2 one (`olmo2`, as OLMo 3's is) runs steered, while Transformers refuses `mistral` and `olmo2`.
  - No other source will do. llama-server doesn't stop on a vector that doesn't fit but runs on unsteered. Its log prints these facts only after the model loads, and a ready-made GGUF has no `config.json`.
  - The reader stops at the third key and reads at most the first 1 MB. In every shipped model file, the three are among the first 20 keys.
- On llama.cpp, a steered start counts only once Clarity has checked it, because llama-server reports no failure: a vector that fails to load leaves it running unsteered.
  - Before every steered start, Clarity hashes the vector file again. If the hash doesn't match, nothing restarts and the old server runs on.
  - After the start, once the server has read the file, Clarity compares its identity, not its bytes: its inode, size, modified time and change time must equal those Clarity recorded when it hashed the file before the start.
  - The start log must also show llama.cpp's second graph reservation with one more node per block in the range.
  - Clarity stops and refuses a start that fails either of those two checks, and the old strength starts again.
  - A call records the result as `checks.steering_start`, apart from Transformers' `checks.steering`, so a log reader can't take one for the other.
- The cost: on llama.cpp, Clarity checks the start, not each reply. The server says nothing per reply about the vector, so "steered" there rests on the start: the right file, strength and blocks, and a graph that holds them.

**A sweep keeps the seeds.** `/sweep steering_scale` answers your last message again at each strength with the seeds its replies already have. Two replies with the same seed and prompt use the same random draws, so they stay the same until the vector first changes which token is picked, and can differ after it. Compare's marker shows where they first differ.
- One seed is one sample at each strength: it shows that the vector acts, not how often a reply turns out one way. Compare's **Add a seed** tries the same strengths at one more.
- The sweep ends where it began, with the strength and its origin back and the reply it started from current. Trying strengths therefore doesn't change the chat you go on with.

**Strength 0 in an ongoing chat isn't the unsteered model's chat.** The prompt holds the chat's earlier replies, made at the strength the chat had then. A reply at 0 is the unsteered model going on with a conversation a steered model wrote. That's why Compare heads that column "Strength 0.0", not "not steered". To see the model unsteered from the first reply, set the strength to 0 before a chat's first message.

**`/keep steering_scale` changes one number in a profile in `local/profiles/`, the one on its `steering_scale` line.** It shows that line first and keeps every other byte. A strength found by trying several has to reach the profile for new chats to start there, and copying it by hand loses it to typos.
- The file must be the profile the chat logged but for that line, and the edited text must load as the same profile with only the strength changed. A file made read-only is refused, not replaced.
- One number on one line, checked twice, is the smallest edit that does it. Before it, Clarity wrote a profile only as a new file ([Changed decisions](#changed-decisions)).

### Making a vector

**Making a vector reads the tensor steering adds to, and reports facts about the pairs.** `clarity vector make` turns a file of contrasting prompt pairs into a control vector on the Transformers backend ([Making a vector](reference.md#making-a-vector)).
- The vector is the average difference between the two sides. Across seven behaviours on one model, one comparison found this beat directions found by PCA or by a classifier on most tasks. A classifier did better on three of them in open-ended replies (Im and Li, [arXiv 2502.02716](https://arxiv.org/abs/2502.02716)). Its sign is fixed, positive minus negative: nothing here is PCA, so no sign fix is needed.
- It isn't scaled to length 1, so `steering_scale = 1` adds the average difference between the two sides, on any model, and each block's push stays in proportion to its own gap when `layers` widens.
  - Cost: repeng's default method and llama.cpp's `cvector-generator` both write vectors of length 1, so the same scale on one of theirs is a different push, and the file's format can't say which kind it is.
  - The record says `"length": "not normalized"`, and the docs label each `4.0` example as a repeng vector's.
- A forward hook reads each block's output, the tensor `applied` adds to. Transformers' `hidden_states` would do for every block but the last, whose entry comes after the final normalization: the quantity repeng reads there, which isn't what steering adds to.
- Each prompt is read at its last token, after the reply's opening words. With an empty opening this is persona vectors' "prompt last" ([arXiv 2507.21509](https://arxiv.org/abs/2507.21509)). That paper found the reply's average steered best, so it doesn't back this choice. With an opening, it is the opening's last token, which that paper didn't compare.
- Every block that can be steered is made, because one pass over a prompt reads them all. The readout shows every block, and you widen `layers` with no remake. The printed snippet applies one block, the middle one, as a starting point: one block is what several published methods ran.
- A pairs file has two forms. The crossed form writes each system pair, message and opening once and pairs every one with every other, so a short file makes many pairs whose sides differ only in the system message. The plain list writes each pair whole, so its sides can also differ in the message or the opening: what a hand-curated set or a text box holds. A file uses one form, so no pair is in doubt about which it belongs to.
- The page's **Make** is `/vector make` with its states drawn. The line before it says what it writes and that it ends an open chat, and the readout and the lines to add come back as the terminal prints them. The page doesn't write the lines into a profile for you. One click already writes a steered profile of its own, and Clarity's one edit of a file you own is `/keep steering_scale`'s one number. Cost: one copy and paste.
- The record is a file beside the vector, not a log record: logs hold conversations, and `local/models.lock` is the precedent for a file about something else. Its sha256 and the vector's tie the two together.
- The readout gives each block's activation size, gap and agreement, and no rating of replies. Rating replies needs a judge, which stays out of scope ([Not in scope](#not-in-scope)).
- AxBench ([arXiv 2501.17148](https://arxiv.org/abs/2501.17148)) tested steering on Gemma 2 (2B and 9B) with 500 concepts and an LLM judge. It found that "for steering, … prompting outperforms all existing methods, followed by finetuning".
- Even a vector that works moves some prompts the wrong way. Across 40 datasets on two models, some datasets did so for almost half their inputs (Tan et al., [arXiv 2407.12404](https://arxiv.org/abs/2407.12404)). In the same study, how well a vector steered depended more on the dataset than on the model.
- A vector that steers isn't proof that it is the idea you meant. In one study on two models, at one middle block each, adding a random direction at right angles to the vector changed little, so different vectors can steer the same way ([arXiv 2602.06801](https://arxiv.org/abs/2602.06801)).

**A make from inside a chat (`/vector make`) ends the open chat once the make's model starts,** on any profile, the chat's own included. Clarity keeps one chat model loaded, and the make holds its model for the whole read.
- Keeping the chat's model as well would double the memory on the large models people steer. Restarting it after the make would make every make pay for a start the user may not want.
- The chat is saved whole, so `/resume` opens it as it was.
- Everything that can refuse a make is checked before the model starts, and a start that fails brings the chat's model back. That means only a make that can run ends a chat.
- The make frees its model when it ends, and meaning search's embedder stops with the chat, so the next start has the memory.

### One click

**One click makes a target's vector with the profile that reads the same prompt, found, not named.** It's the one unsteered Transformers chat profile, untracked when there is one (tracked ones that differ only in description and tracking count as one, since a make reads the prompt untracked), with the target's tokenizer repo and revision, template repo and revision, `template_kwargs`, `template_date` as written, `system` and `priming`. With none, or with two, Clarity refuses and names them, so no new profile key is needed.
- For `gemma-4-e4b` it's the shipped `gemma-4-e4b-official`, so the steered chat runs the Q4_0 file on llama.cpp with a vector made on the official weights. The official weights on Transformers would hold about 15 GB on the GPU for the whole chat, against about 3.3 GB.
- Cost: the Q4_0 file isn't the official weights quantized, and the one test of how alike they follow a vector covers the first token only. That's why the page says where the vector was made and what that test found.
  - In that test, the Q4_0 file followed a vector made on the official weights closely on the first token. The vector was made from 8 made-up pairs on the official weights (Transformers, bf16) and added at block 21, at strength 1.0, to the Q4_0 file on llama.cpp (Metal).
  - For each of 12 made-up prompts, the test took the official weights' likeliest first tokens and found how steering changed each one's log-probability in each file. It compared the two files' changes by rank correlation (1 when they put the tokens in the same order). The correlation was +0.90 to +0.98 per prompt.
  - With a random direction of the same length in the Q4_0 file instead, compared with the vector's changes on the official weights, the correlation was +0.09 to +0.44. That is one average over the prompts for each of 19 directions, and all 19 are below the vector's average.
  - Reversed, at strength -1.0, the two files matched again (+0.96 on average). Neither file's reversed run matched the other's forward run (-0.13 and -0.32 on average).
  - Of the official weights' 10 likeliest steered first tokens, 4 to 8 were among the Q4_0 file's 10.
  - The two files also moved alike under each random direction (+0.89 to +0.98 on average), so they respond alike to a push at that block, not to this vector alone.
  - The test covers the first token only, for one vector at one block. The two runs differ in the backend, the weights and the quantization at once, so the test can't say which of them a difference comes from. Compare replies on the file you steer.
- Where torch is installed and the official weights pass the Transformers memory check, the Steer page offers `gemma-4-e4b-official` as the target instead. That way, the vector steers the weights it was made on wherever they fit. In the terminal, name it as the target.

**Each steered call logs `vector_made_on`, outside `request`:** the maker's model entry and backend, from the vector's record. Both backends compare a replay's `request.steering` with the logged one, so a key added there would refuse every replay of an older steered call.
- The record is read as a file Clarity didn't write: only inside the project folder after links, as the vector is, only a regular file, up to 64 MB, and checked for the fields it uses.
- When the record can't say, the call logs why and goes ahead, since the vector itself is pinned by its sha256.

**The steered profile is the target's file with three changes:** its description, `steering_scale` and a `[steering]` table. Before anything is made, Clarity loads the copy as a log would hold it and compares it with the target. A copy that would read differently is refused first, not after a make. Clarity refuses a target that is steered already, reads a `{ file = … }` text or writes `settings` inline, because its copy can't be made that way.

**One click's draft is sent with the drafter profile's own settings and no grammar or schema.** A grammar would be a new output-affecting setting through the settings table, the log, replay and `/settings`.
- A grammar also guarantees syntax, not a good file. In one run with an earlier version of the prompt, 11 of 12 of Gemma 4 E4B's drafts had good syntax, and the weak ones' trouble was contrast.
- A draft that fails the check is regenerated instead, at the next seed. The new draft is an ordinary logged call, a branch beside the first, and `/steer NAME TARGET` goes on from it.
- Any chat-mode profile that loads may draft, on either backend. Clarity refuses text-mode profiles, since the prompt is a chat message.
- Clarity can't tell from a profile whether its template thinks aloud or whether its `max_tokens` is long enough, so it doesn't check ahead. A thinking draft fails the check as TOML, and a cut one gets a sentence naming `max_tokens`.
- Cost: the choice offers models that can't do the job (`smol-chat` caps a reply at 128 tokens), and only Gemma 4 E4B has been tested as a drafter. With the shipped prompt, all 4 of Gemma 4 E4B's first drafts passed the check, one for each of four descriptions. Its drafts took 351 to 525 tokens.

### Tracking a vector

**A tracked call reads how far the model's state points along a vector, with a hook that only reads.** A profile's `[[track]]` tables name the vectors and the blocks to read ([The `[[track]]` tables](reference.md#the-track-tables)).
- At each forward pass, a hook on each tracked block takes the block's output at the last position, in float32, and dots it with each tracked vector at length 1. The values stay on the device and move to the CPU once, when the call ends.
- The hook goes on after steering's, which runs first, so it reads the tensor the next block gets, steering included: the tensor `clarity vector make` reads. What that means for a steered call's reading is in the guide ([What a reading shows](guides.md#what-a-reading-shows)).
- Value `i` is read from the pass that chose `output_ids[i]`, so value 0 is read at the prompt's last token: the reading before the reply. That first pass covers the whole prompt, so value 0 is read as the make and the try read a prompt, and a test pins it against the try's reader.
- `checks.track` passes only when each block was read once a pass: the whole prompt first, then one token at a time, one pass per reply token, with MPS's one undone pass last. Steering's check asks only for a pass for every token. This one is stricter, since a value read beside the wrong token would look right and be wrong.
- Speed: in one test, the hook cost nothing beyond the spread from run to run. The test tracks a vector made from `tests/fixtures/pairs/cheerful.toml` at one block of OLMo 3 7B Instruct, on Transformers on MPS. It runs the same two turns twice with the hook and twice without, alternating, after a warm-up turn. Replies ran at 17.9 to 19.5 tokens per second with the hook and 18.4 to 19.4 without, the prompts' speeds with the hook fell inside the range without it, and the replies were the same.
- Why length 1: Clarity's vectors aren't scaled to length 1 ([Making a vector](#making-a-vector)), so a plain dot product would grow with the gap between the pairs' sides. At length 1, a reading is the block's output measured along the vector's direction, whatever the vector's length.
- Not read: the prompt's other tokens. A later call reads the earlier turns in one pass, and in bf16 one pass doesn't give the numbers the earlier call read ([The Transformers backend](#the-transformers-backend)).
- Transformers only. llama-server gives no block's output: at the pinned commit, nothing in its `tools/server/` sets llama.cpp's evaluation callback, `cb_eval`. A `[[track]]` table on a llama.cpp profile is refused, and `/track` names the Transformers profile that reads the same prompt.

**The main number is the reading before the reply.** The try on new messages reads prompts only, at their last token, so its label covers value 0 and nothing after it. The persona vectors paper monitors at the same place, the last prompt token before the reply ([arXiv 2507.21509](https://arxiv.org/abs/2507.21509), Sec 3.3). In the same test, 8 new messages, each sent under both setups, read 19.66 higher on average under the positive one before the reply, and 2.86 higher as the replies' means.
- The reply's mean is shown beside it as a plain number, never placed between the sides ([What a reading shows](guides.md#what-a-reading-shows)).
- On a thinking model the mean covers the answer's tokens, and value 0 is still read before the reasoning.
- Tradeoff: the main number and the mean are on one line, and only one of them is placed. Placing a number the try doesn't cover would claim more than it shows.

**`/track` tries each vector on new messages once, and its record labels every reading.** A vector tells its own pairs apart by how it was made, so a reading that holds up has to be tried on messages it wasn't made from ([Tried on new messages](reference.md#tried-on-new-messages)).
- The bar is [the rule](reference.md#tried-on-new-messages): the setups' difference must beat the pairs' spread and the largest difference along any of 20 random directions. The directions come from numpy's generator, seeded with the rule's seed and the block, and the record names both, so they can be drawn again from the record with the same numpy version, whatever the device or torch's version. The record doesn't name numpy's version. It names Clarity's, and that release's `uv.lock` pins numpy, for an install made from the lock. NumPy doesn't promise its generator's numbers stay the same across versions.
- Pick, then confirm: 8 messages pick the passing block with the largest difference over spread, and 8 others must pass at that block alone. A block picked and judged by the same messages could pass on their noise alone. There's no second try at another block.
- A new message is read as a chat's first turn under the pairs' first system pair whose sides differ, with no opening. A test pins its token IDs to a chat's first turn on the target, for each chat template the offline tests hold, a thinking one included.
- The try reads the vector's own prompts again, for the sides. If they read differently than the make record says, the model, its dtype, its device or a library has changed, and the try stops rather than label a vector on other numbers.
- Cost: the make keeps no per-prompt data, so the try reads every prompt again, plus the 32 new ones, at every block: about as long as the make. In the same test, the try took 124.3 seconds, with the model's load and free, against 126.0 for the make. It generates nothing, adds no dependency, and changes neither `clarity vector make` nor its record.
- Why not at make time: every `/steer` would read its prompts twice, the make record and its golden files would change, and a vector made before tracking would have no way to be tried.
- Why not split the pairs' own messages: they were written for the behaviour. Everyday messages ask whether the vector tells its setups apart on text that has nothing to do with it.

**The try's limits are said where its label is.** What they mean for a reading is in the guide ([What a reading shows](guides.md#what-a-reading-shows)).
- Only the user's message is new. Both sets read under one system pair, one the vector was made from, and the system messages are what separates the sides.
- Both sets share the bar. The spread comes from the pairs, so a block whose spread happens to be narrow passes twice; the confirm guards the pick, not the bar.
- The picked block is one of the blocks that pass, and swapping the two sets can pick another.
- The bar is a range over the pairs' own prompts, so it can only widen as a pairs file grows, and a vector can tell every new message's two setups apart and still not clear it.

**A vector that doesn't pass is labelled, not hidden.** `/track` still writes the profile and opens the chat. The tracked block is the one the first set picked, or with none picked, the one it came closest at. Every reading says "didn't pass on new messages", with the try's numbers at that block, and isn't placed between the sides.
- A failure says what was done, not that a reading means nothing: the bar is strict, and what fails it may still separate the setups.
- A reading can't change a reply, so no label stops a chat. The try stops on its refusals before it reads, such as pairs with no setup to try or pairs that hold one of its messages, and on Stop. Once it reads, it also stops when the pairs read differently now, since its numbers would then mean nothing.
- When a chat starts, Clarity reads the try's record as a file it didn't write and works the verdict out again from the record's own numbers. A record whose numbers don't give its verdict is labelled "its record doesn't add up", so a hand-edited `passed` can't put a fraction on screen.
- The label is logged with each call, in `request.track`, so the record says what the screen said.

## Conversations and runs

**Branches never overwrite.** `/regen`, `/edit` and `/undo` start new branches, and every turn stays in the log with its parent. A `/regen` uses the highest seed used for the message plus 1. For replies made only by `/regen`, that is the first reply's seed plus k. With the same seed and settings it would only repeat a reply, and checking that is `/replay`'s job.
- `/regen same` reuses the seeds on purpose, under changed settings, so the change is the only difference between two replies with the same seed.

**`/compare` groups replies by their logged settings, not their requests.** Each backend logs its own request body, so two calls with the same settings can have requests with different keys. The settings table uses the same names on every backend, with the seed left out, since the seed is what differs between replies made to compare.

**Replay re-sends the logged request, not a rebuilt one.** It sends the logged token IDs and request body, so a later change to how Clarity builds requests can't change a replay. It then lists every recorded fact that differs from the original call, so a different output comes with its likely causes.
- Cost: replay can't show whether a later fix to how requests are built changes a reply. That takes a new call.
- `clarity replay`, with no conversation running, finds a call's model by its file, not only its name, so a call still replays on an entry with its file under another name. Lock entries are kept by name, so an entry you rename is fetched again under its new name first.
- `clarity replay` reports and doesn't repair. When no entry has the file or the name, it lists the call's pins and stops, and never fetches or adds an entry.
- In a conversation, `/replay` runs the call on the conversation's model. It refuses a call made on another model with the way out: resume the conversation it's from.

**Resume continues a conversation as it was logged.** `clarity chat --resume LOG` uses the profile's logged text and files, its resolved settings and its `/set` values, not today's files. It also uses the logged context size: a `/set ctx_size`, else the conversation's size, else, for an older log, its last call's. Then it lists what differs:
- A changed profile file
- Settings today's files would resolve differently
- The facts replay compares (server build, flags, machine, libraries)
- Whether the current reply's prompt still renders to the same token IDs with today's template and libraries, a check `/switch` runs again for the reply it goes to

Some things can only be today's: the model's `models.toml` entry, `server.toml`'s flags other than the context size, the llama.cpp build and the libraries. Each is compared with the log and listed when it differs. Clarity reads `server.toml` once, when it starts. So `clarity chat --resume` takes the file's flags as they are now, and `/resume` in a running chat takes the flags the running Clarity started with.
- The conversation continues where the latest `turn` or `head` record says. A message whose call never finished means the turn before it.
- v0.1.0 logged neither `/undo` nor a failed call's move back, so for its logs that place is a guess. Clarity says that the log is from v0.1.0 and that it continues after the last reply.
- Every turn's parent is an earlier turn in the same log, or none for a message of yours at the top of the chat (its first, an edit of that, or one sent after undoing back to the start), and a chat's current turn is always one its log holds.
- Cost: a resumed chat keeps old values even when you'd rather use today's. `/set` or a new conversation changes them, visibly.
- A new chat takes its settings from its profile, not from the chat before it.
- A batch run's `calls.jsonl` can't be resumed: each of its calls is a conversation of its own.

**A chat logs its label set, not only its name.** `local/labels.toml` is yours, and it changes, but a mark means what its label meant when you made it. That's why the `conversation` record and each `/set label_set` record hold the set's labels and definitions. Every reader takes the set in force from the log by one rule: the latest earlier record that has it.
- Resume uses the logged set, never the file, and a reset goes back to the logged start. An edit reaches a chat only when you choose the set again.
- Resume reads the file only to say when its set has changed. When the file has no set it can read, resume's sentence says that, and that the chat keeps the labels it logged. It doesn't refuse, since the chat doesn't need the file.
- Cost: each `/set label_set` repeats the whole set in the log. Other `/set` records don't carry it, so a reader needs the `conversation` record too.
- A mark outside the set in force is a warning, not a refusal. A label you think of mid-review is worth keeping, and the warning catches a typo.
- `clarity mark` takes the set in force at the end of that call's conversation, from the log, never the file, so it marks by what the chat's labels meant.
- The page draws the set's labels once per view, and a popover copies them in when it opens, pressed by that reply's marks. Drawn in every popover, a thread of 250 replies with a 40-label set came to 4.5 MB. Cost: the labels need the page's script, as opening the popover already does.
- On the page, each definition is always in view beside its label, at every width, and no definition shows on hover or focus.
  - Content that appears on hover or focus falls under WCAG 2.2's criterion 1.4.13, Content on Hover or Focus (Level AA). Such content must be dismissible without moving the pointer or focus, hoverable and persistent, which would need script here. A native `title` tooltip is exempt while the page doesn't style it.
  - Text that is always there adds nothing on hover or focus, so the criterion doesn't apply, and it's one layout instead of two.
  - Cost: a long set makes a tall popover, so its list scrolls.

**Batch runs are blind, checked first and kept apart.**
- Before any model loads, every opening is rendered against every profile. Unequal `max_tokens` stops the run, because reply length would give a setup away. Cost: all profiles in a run share one `max_tokens`.
- Seeds come from the run, starting at 42 like the default seed, so two runs with the same profiles are comparable, and `--seeds N` shows a setup's spread rather than one sample.
- Openings files have their line endings normalized, so an editor's line endings never change the token IDs.
- A server restart mid-run stops the run, so no run mixes server processes.
- Nothing goes to `logs/`, not even the server's output, so held-out openings never end up in a transcript export.
- A profile that searches documents searches each opening once and sends those parts with every seed, so seeds vary the reply, not what it was given. Two profiles can still get different parts for one opening: each counts the budget with its own tokenizer, or has its own budget. For each opening where that happened, the run says the profiles got different parts. A rater comparing the replies would otherwise read a difference in what the model was given as a difference in the setup under test.

## Export for Inspect

**A finished run or a chat exports as Inspect logs, through `inspect_ai`'s own writer at one pinned version.** The use is browsing and comparing replies in `inspect view`, with a log any Inspect-based tool can read. Inspect's own writer keeps the format right.
- Inspect promises no format stability beyond its API, so the `inspect` extra pins one exact version, and an export refuses any other. A bump is its own commit and reruns the tests of what the viewer does with Clarity's logs.
- `inspect_ai` is imported only when an export runs.

**One log per profile.** An Inspect log names one model, and the tools built on it assume that. The model is `clarity/PROFILE`, which names no Inspect provider, so nothing re-runs it by mistake. Each opening is a sample and each seed an epoch of it, so every profile's log uses the same sample IDs. The viewer's grid, sorted by Id, then puts every profile's replies to one opening on adjacent rows.

**A chat is one log, and each reply its own sample.** A chat's replies to one message, its `/regen`s, would be epochs of one sample. But each message has its own number of replies, and the viewer reads uneven epochs as missing replies ("4 / 6 Samples"). Instead, each reply is a sample of epoch 1, named by the message it answers and its place among that message's replies (`TURN-N`), and a message's replies sort together by Id. A run keeps its epochs, since every opening gets every seed.

**Inspect's fields hold only what is exactly true of a call; everything else is in metadata.** The generate config is left empty. No log-wide config could be true, since the seed differs per epoch.
- Inspect's config has no field for some of Clarity's settings: min_p, the repeat penalty and its window, the sampler order.
- The fields it has would mislead. llama.cpp runs the profile's sampler order, and its penalties count only the last `repeat_last_n` tokens, the prompt included. Transformers runs a fixed order, flags `not_applied` when the profile's differs, and may not apply some settings. A `temperature` in Inspect's config would say less than it seems to.
- Each sample's metadata is exactly the plain export's row for its call, plus the call's `run`, and `template_own_text` with the reason when the template can't be rendered. It's flat, not nested, because Inspect's summaries shorten a string past 1 KB and replace a list or object past 1 KB with "Key removed from summary". In a flat object, the small fields stay in the summaries.
- The log's metadata is the plain export's header and, beside it, a note that Clarity, not Inspect, made the calls. The viewer folds a header with many keys, but shows a single string. The log's tags say it too, in its header and Task tab: `clarity` and `not-run-by-inspect`.

**Messages are slices of the prompt.** In chat mode, each message is exactly its part of `prompt_text`, with its role, so no message holds text the model didn't get. A text-mode prompt has no roles, so it's one user message holding the whole prompt. A sample's input is the opening's message as the model got it, in both modes, so profiles' rows for one opening show the same input unless search added parts to it.
- One exception: a call with no system message of its own gets one holding the text the template wrote of its own before the first message, markers included. Some templates write a whole system message there (OLMo 3's does), and the model got it.
- Telling that text from the first message's header needs no knowledge of each template. The header is the ending the text shares with what the template writes between a turn's end and the next message. The BOS text comes off only if a render shows the template writes it: SmolLM2's BOS text is also its role marker, which its template writes as a marker.
- Other text the template adds is kept in `prompt_text` only, and the note says that its role markers and BOS are only there.
- The log asks the viewer to show its text as written (Inspect's `trust_content = False`), as Clarity's page does. Rendered as Markdown, a reply's leading spaces would be dropped and a line starting with `* ` would become a bullet. The same setting shows hidden characters as markers and withholds media, which suits a page for reading what the model wrote.

**A stop reason is Inspect's only where it means the same.** End of sequence and a stop word are `stop`. llama-server's limit also ends a call whose context filled, so a call stopped at the limit is `max_tokens` or `model_length` by the flag Clarity logged with it. Anything else is `unknown`, and the stop type itself is in the metadata.

**Marks become a score with no metric.** Every reply gets a `mark` score. Its value is the reply's labels as one string, or "unmarked", so the log's sample list can filter by it. Its answer is the reply, and its explanation the reply's notes. A mark is a label, not a measurement, so the log names no scorer and no metric. `inspect score` can add a real score beside it.

**Two exports of one run read back the same.** The IDs come from the run's and calls' logged IDs, and the times are logged ones: each call's own, and for a run's start, the one in its run record. Cost: an export replaces the file, with any scores added to it since, so score again after you export again.

**The file is private from birth.** Inspect's writer creates its temporary file with the default permissions, readable by others under the usual umask. That's why Clarity has it write inside a private temporary folder, makes the file readable only by you, and moves it into place.

## Attached documents

**An attachment is part of its message.** Attaching a file puts its text in a block at the start of your message (or its end, if the profile's `placement` is `"end"`), after the profile's framing line if it sets one. Clarity adds no instruction of its own: a default line would be text the model reads that you didn't choose. The line is the profile's: changing it is changing the profile, so a chat's prompts never depend on a value set mid-chat. One function builds every message's content. The prompt, its message spans, the render check, resume and the export all use it, and it is built so that later sources of text can use it.
- Each turn records the line it was sent with and where it came from.
- The turn record keeps your message as you wrote it, with the attachments beside it. A regeneration reuses them without reading the file again, `/edit` keeps them (or leaves out those you drop), and a branch brings only its own.
- A failed send puts the message and its attachments back, waiting for you to send again.
- Nothing is trimmed. A chat that outgrows its context stops at the check every call goes through. The stop's sentence says how many of the prompt's tokens the attached documents and their framing lines take, counted from the call's own message spans. When a template keeps those from being found, it gives each attachment's cost when it was attached, and calls it that. There's no way to send anyway.
- Privacy: a log and an export hold the text of the documents attached in them. The record keeps a file's name, never its path. Attachments still waiting aren't logged, so a resume drops them, except a failed message's, which come back with it.

**Extraction runs in a child process with limits.** `pypdf` has had advisories for unbounded memory use and infinite loops on crafted PDFs. The web page's commands run on one worker thread, so a parser stuck in Clarity's own process would freeze it, **Stop** included.
- The child runs with `python -I` and an environment with nothing of Clarity's (no tokens, no paths).
- The child gets 120 seconds, at most 1 GB of memory and 256 MB of output. Its own watchdog polls every 20 ms, and on Linux `RLIMIT_AS` stops it at twice that memory.
- Clarity refuses files over 64 MB (67,108,864 bytes) before they're read.
- The child runs in its own process group, so a terminal's Ctrl-C reaches Clarity, which turns it into a cancel.
- Reading, extracting and counting a file (below) each end, at any limit or error, in a refusal with a sentence, never a stopped session.
- A reader that raises can't tell a damaged file from its own bug, so its refusal names both and keeps the error's message, escaped and cut to 200 characters, for a report.

**Counting is bounded before anything renders the whole.** A small file can still hold a lot of text: a 7 KB PDF whose pages share one compressed stream holds 10 million characters (`tests/pdfs.py`'s `shared_stream_pdf(40, 256 * 1024)`, which `test_an_amplifying_pdf_is_checked_within_a_bound` reads). Counting a document exactly means rendering the prompt with it and tokenizing that, in Clarity's own process. For 64 MB of text that takes minutes and gigabytes, so Clarity bounds it first.

For a byte-level tokenizer with no normalizer, no token covers more text than the longest token, L bytes (computed once per tokenizer), so a prompt of B bytes takes at least B / L tokens. There are two outcomes:
- When that least cost is more than is free, the document doesn't fit. The sheet and the refusal say "more than N tokens" without counting it.
- Otherwise it's at most about free × L bytes, and it's counted exactly. Each count checks `/cancel` first.

The bound's limits and costs:
- The bound holds for tokenizers whose tokens decode back to the text: byte-level BPE with no normalizer, which is what the chat models Clarity ships use (SmolLM2, OLMo 3, Llama 3.1). Clarity takes it only for such a tokenizer. For any other, it counts exactly, which is correct but slower: a normalizer can shrink text, and a SentencePiece decoder drops a lone token's leading space.
- A chat with no room left at all (its messages and `max_tokens` already fill the context) is refused before any count, in a plain sentence.
- Cost: a document that doesn't fit shows a lower bound, not its exact cost. Finding the start that fits still counts exactly, and none of its renders is longer than twice the answer.
- Cost: a document that fits is counted exactly, at up to the free context's tokens. At a 128K context one render can take many seconds and gigabytes: one encode of 16.7 MB of text with Llama 3.1's tokenizer took 11.9 s and peaked at 3.9 GB, measured on a busy machine. That's why a check keeps its whole and new-chat counts for the last document and chat state, and the sheet's range changes count only the range.
- Cost: memory can overshoot by what's allocated between two polls, and Windows has no memory guard (the time limit still holds there).
- The same extractor version gives the same text from the same bytes, with one exception. HTML is read with Python's own HTML parser, which has changed between Python releases, so another Python can change its text. Each attachment logs the extractor's name and version (for HTML, the Python version too), the file's sha256 and the whole extracted text's sha256, so a change shows.

## Document search

**The library keeps what search reads, and holds nothing of yours.** `clarity document add` copies a file into `local/documents/NAME/` with the text Clarity read and the parts it cut, so you can inspect what search reads. Search reads `parts.jsonl` and checks it against the build ID in the manifest. A document whose parts aren't the ones Clarity built can't be searched, and the way out is to add the file again.
- Adding under a name that's taken replaces that document. The terminal says it's replacing NAME before anything is written, and that Clarity replaced it after. On the page, **Search it** says up front that a document of that name is replaced, and the notice afterwards says Clarity replaced it.
- Your file is the thing to fix: there's no rebuild from an edited `text.md`, no check command, no `--replace` flag and no "already added" rule.
- Why: each of those was a recovery path with its own sentences and buttons on every front end, for a library whose job is to let you test replies with documents in context. Exactness only needs the build ID check. The rest was workflow.
- Cost: to give a PDF's parts titles, or take text out of a document, you edit your own file and add it again. Editing `text.md` changes nothing.
- The web interface adds a document only through the paperclip's **Search it**, and lists the library only in the Searching chooser. There's no page for managing documents: the library is a means to an experiment, not something to curate.
- Cost: no view of the library with no chat open, and no way to try a search on the page. `/documents` and `/try` do both in a terminal chat.
- Parts are cut by Markdown headings and paragraphs, up to 250 words, so a glossary's headwords title their entries. A PDF has none.

**Search is the insertion path's second producer, and its parts stay with their message.** When a chat searches documents, each message you send (or edit) is searched with the words you typed. The best parts that fit the budget go into the same block as attachments. The budget is 1,500 tokens by default, the framing line and wrappers counted. The parts go at the start of your message or, with `placement = "end"`, after it.
- The parts are stored on the message's turn, so every later call sends them where they were added. Earlier turns never change, so a server's prompt cache keeps working. A regeneration reuses them from the log without searching again, even after `/search` changed.
- A part already in the chat on this branch isn't added again and costs nothing.
- An edit is a new message, so it's searched with its new text, and keeps its attachments.
- Cost: parts accumulate. A chat that asks about many subjects carries every part it found, so it fills its context sooner than one that asks about one. The stop says how many of the prompt's tokens found parts take.
- Clarity refuses the call before anything is sent when a searched document is missing or unreadable, when Python lacks SQLite's FTS5, or when a found part holds a control token for this model. The call is logged as failed, and the message comes back. The sentence gives the way out that exists where you are: a command in the terminal and a button on the page.
- A control token you didn't choose would end your turn early. Clarity refuses it only when a message finds the part, and doesn't count control tokens in advance when you choose a document. The count cost a tokenizer pass over every part, and the refusal names the part anyway.
- "From documents" gives each part one number, its rank, and the parts left out as counts. Each part's tokens are in **Details**, next to where it sits in the prompt, where they add up to the spans.

**What a chat searches is part of the chat.** The profile's `search` list sets the start, and `/search` changes it for one chat. Clarity logs that as a `search` record, as `/set` logs a setting, so a resumed chat searches what you chose. A profile naming a document that isn't in the library doesn't start, and says which key to change, rather than starting with a gap you'd only notice in the replies. A document that goes missing later is listed as missing, and `/search` without it works.

**Word search, and its limits.** Search uses SQLite's FTS5, from the standard library: no new dependency, and 20,000 parts are searched in about half a second. A part matches if it shares any one uncommon word with your message, so a message with such a word matches every part that shares it, and only the best 8 are considered. A message of common words only ("ok, thanks") matches nothing.
- The words come from the message you typed, never from earlier ones or from an attachment, so a follow-up like "tell me more" finds nothing.
- A paraphrase that shares no word is missed. Meaning search, the default, usually finds it.
- The stemmer and the common words are English only.
- The order is the same for the same text, build and SQLite version. Clarity claims no more than that across systems.

## Meaning search

**A chat's search keys are set like its settings, but stay out of the call.** `/set` takes `search_method`, `min_similarity` and `budget` as well as the sampling settings, checked as the profile's `[documents]` table checks them. They change what a message's search adds, which the message's `found` logs: `method`, `budget` with its origin, and on a meaning search `min_similarity` with its origin. They don't change the call, so a call's `settings` holds sampling settings only, and replay, which never searches, has nothing new to read.
- Cost: two places to look for what a chat used, the call for sampling and the message for search.

**A chat searches by meaning unless its profile says words.** Word search misses a paraphrase that shares no word with your message. Meaning search, which finds the parts closest in meaning to the message, usually finds it. Neither finds anything for a follow-up like "tell me more".
- `search_method = "words"` in a profile keeps word search, and `/set search_method` switches a running chat from its next message.
- A batch run uses its profiles' values, so comparing the two methods over many prompts is a `clarity run` with two profiles.
- A resumed chat searches by its own `/set` method if it has one, else its logged profile's. If neither names one and the chat never set a method, it keeps the method of its last searched message. As a result, a chat begun before meaning search keeps searching by words and needs no embedder.

**The model is bge-m3, on a second llama-server.** It was chosen because it reads up to 8,192 tokens and needs no query or document prefix. `clarity fetch` converts bge-m3 to a bf16 GGUF of about 1.16 GB.
- Cost: newer models score higher on retrieval of short passages. The vendor-reported English MTEB retrieval scores (MTEB-R) in Snowflake's model card for snowflake-arctic-embed-l-v2.0 give 0.556 for it against 0.488 for bge-m3.
- The embedder is a second llama-server, started through the same code as the chat server. It starts the first time a session needs a meaning search (a message, `/try`, a run's first search).
- It stops when a chat that doesn't search by meaning starts its model (a new chat or a resume), so its memory is free for the chat model, and when the session closes. The next need starts it again, and the vectors are cached. `/search`, opening, resuming, replaying and exporting never start it, and neither does a chat that searches by words.
- Its flags are constants in `documents/embedder.py`, not in `server.toml`, so a change to the chat server's flags never changes a vector. Each searched message logs them.
- Its context, batch and ubatch are all 8,192 tokens. bge-m3's attention isn't causal, so llama.cpp needs the whole input in one ubatch, and flash attention keeps it from building the full attention matrix.
- Two servers share the GPU, and the memory check counts both ([The server](#the-server)).
- The Transformers backend has no embedder of its own: meaning search on an `hf` profile still needs the llama-server binary.
- `local/clarity.json` records the embedder as it records the chat server, so the next start stops one a crash left. An older Clarity doesn't read that key, and leaves such an embedder running.

**The vectors are a cache, keyed by what's known to change them.** The setup is the sha256 of the embedder's facts: the model's name, the GGUF's sha256, the tokenizer's repo and revision, the `tokenizers` version, the llama.cpp commit, the flag table, the input rule, the device and the machine (OS version and build, chip). A document's vectors file is keyed by its build ID and the setup. It's built before the first search that needs it, and Clarity first says that it's preparing the document for meaning search, naming where it saves. Clarity reads it as untrusted: its size, every value and every vector's length are checked, and its sha256 is logged with the message.
- The embedder won't start with a `GGML_*` or `LLAMA_*` variable inherited from your environment, or on a llama.cpp checkout with uncommitted changes, since the setup records neither.
- Its model file is checked before and after each vector, as the chat model's is before each call ([Models and files](#models-and-files)). A write in place stops the embedder and fails that search, since the vector would come from bytes the setup's sha256 doesn't name. The next search's start checks the file.
- Cost: an OS update changes the setup, so every document's vectors are built again. And a vector can still change with no recorded fact changing (another compiler, say).

**Scoring is exact, and the minimum decides what matches.** The similarity of two vectors of length 1 is their dot product, from -1 to 1. Clarity computes it in plain Python: each product of two float32 values is exact in float64, and `math.fsum` rounds the sum once.
- The Python docs make that depend on IEEE 754 double arithmetic with round-half-even and no extended-precision addition. That holds on x86-64 (SSE2) and arm64, the platforms CI checks the golden order on. There, the same vectors give the same bits.
- Parts at or above `min_similarity` match, highest first, then by document name and part number. The best 8 are considered and added until the budget is full, as for word search.
- The default minimum, 0.5, was measured on made-up glossary, prose and reference-list text as the lowest value that leaves out "ok, thanks" and "hi". Because a true match can score just under it (in the measurement, one paraphrase of nine scored 0.494), `/try` says how close the best part came when nothing matched.
- A message or a part past 8,192 tokens is refused, never cut.

**What meaning search claims, and no more.** Replay, regeneration and resume are exact because they never search: the parts are stored with the message. On one machine, OS and build, with the same setup, the same message and documents give the same parts, byte for byte. Across machines, OS versions or builds, vectors can differ: the setup changes, and the vectors are built again.
- It's tested on Apple silicon (Metal) only. Its flags put every layer on the GPU, and the placement check refuses a start whose weights land on the CPU. As a result, where llama.cpp finds no GPU, Clarity refuses meaning search, and `search_method = "words"` is the way out.

## Determinism and replay

**The same call on the same machine and build gives the same output,** at any temperature, because Clarity sends every call's seed, even a random one, and logs it. Live tests check this back to back, after a longer call in between, and after a server restart, on SmolLM2 and OLMo 3. The Transformers backend passes the same checks (back to back and after a reload) on MPS for SmolLM2 and OLMo 3 Instruct, and on the CPU for SmolLM2. It holds because Clarity removes what usually varies: one request at a time, no prompt cache, and fixed batch sizes, so every GPU kernel sees the same shapes every time.

**Some changes can change the output, and that's expected.** Floating-point sums depend on their order, and when the top tokens are nearly tied, one flipped token changes the rest of the reply. The order changes with:
- The llama.cpp build, batch or micro-batch size, flash attention, KV cache type, or `swa-full` once a chat's context, the prompt and the reply so far, is longer than the model's sliding window
- The GPU family, or the macOS version, since Metal compiles llama.cpp's GPU kernels when the server starts
- Some `GGML_*` environment variables, and the GGUF itself

Clarity logs all of these, and replay lists the ones that differ.

**Warnings are for things you can act on.**
- Per call: a failed check, a nearly full context, or control-token text in your message.
- Per server start: uncommitted changes in the llama.cpp checkout, or inherited `GGML_*` or `LLAMA_*` variables (or `PYTORCH_*` and `TORCH_*` on the Transformers backend). The variables' values are logged unless the name looks like a secret. A `llama-server` binary built from another commit than the pinned one, or a checkout at another commit, is refused instead.

There is no general "results may vary" notice. Replay flags the one case that needs attention: output that differs although nothing that could explain it changed.

**Not attempted:**
- Identical output across machines, builds or backends
- Batch-invariant kernels (llama.cpp has none at the pinned commit), which fix a variation Clarity's single-slot setup doesn't have
- A determinism guarantee for the Transformers backend on Apple GPUs, which PyTorch doesn't provide. The live tests check that case instead.

## Thinking models

**A thinking model's reply is split into reasoning and an answer, by its token IDs.** gpt-oss and Gemma 4 write their reasoning first, between marker tokens, and their templates expect only the answer back in the next prompt. Clarity labels each output ID as a marker, reasoning, answer or other, by the format the tokenizer's special tokens name (harmony or gemma4), not by a list of models, so another size or a fine-tune is split too.
- The turn keeps the answer as its text and the reasoning apart. The call record keeps the spans, so nothing is lost.
- Only a chat is split. A text-mode reply continues the document, so it stays whole, and any marker in it is flagged as a control token.

**The IDs give the labels and the backend gives the words.** The markers are special tokens, so the IDs say exactly where each part starts, where the text can't: a reply's words can spell a marker. Each part's words are the text the backend sent with its IDs. That means what you read is what the backend wrote, a character split across tokens included.
- The text check then compares each reasoning and answer span with its IDs decoded. It doesn't compare markers or what the rule can't place. llama.cpp writes some special tokens as text and Transformers doesn't, so no one decoding fits both, and such a span is flagged `unplaced_output` already.
- The rule never fails: what it can't place is kept as `other` and flagged, and goes in neither the turn nor a later prompt.

**An emoji can arrive without some of its IDs.** gpt-oss's tokenizer writes some characters, such as many emoji, as several tokens. llama-server sends no ID for a token that ends mid-character. That token's text comes with the next token's. The reply's text is whole, but the call is flagged `incomplete_output_ids`, and its replay compares text instead of IDs.
- On a test reply asked for emoji, from ggml-org's gpt-oss-20b GGUF on llama.cpp `b1b770d`, 6 of its 53 IDs were missing.

**A reply streams by part.** Each piece the backend streams is labelled by its IDs, as the record's spans are. The reasoning and the answer show apart as they arrive, and the terminal heads them "— reasoning —" and "— answer —".
- Marker text never shows, nor text the rule can't place. The record keeps both. A span the rule can't place also sets the call's `unplaced_output` flag, which says that part of the reply is neither reasoning nor answer.
- Gemma 4's `thought` label waits until its newline arrives, so it never shows either.
- Transformers gives no text for each ID, so there each part's text is its IDs decoded as they grow.

**Replies that reason in `<think>` tags are cut in their text.** Qwen3 and OLMo 3 Think write their reasoning between `<think>` and `</think>`, which their tokenizers don't mark special. A third format, `think_tags`, covers them. The cut is by character, at the tag, so nothing the model wrote is lost or added.
- The format applies in chat mode when the tokenizer has neither marker set and marks neither tag special. It also needs one of two things: each tag is one token (Qwen3), or the text after the last message in the call's prompt leaves a `<think>` open (OLMo 3 Think, whose template opens the block). In the second case the reply starts in reasoning.
- A `<think>` at the reply's very start opens reasoning, the first `</think>` ends it, and a tag with the newlines after it is a marker. A tag anywhere else is `other`, and flagged. Words that spell a tag are taken for one, since only the text can tell.
- Cost: a token can hold part of a tag (OLMo 3 writes `>\n\n` as one). A span's text can then hold a character from a token on its edge, and the text check compares the whole reply instead of span by span.
- **A tokenizer that marks either tag special gets no format.** Its tags never reach the text, so a cut by text would call the whole reply reasoning. Instead, `control_tokens_in_output` flags it.
- **The open-block test reads only the call record:** its `prompt_text` and `message_spans`. The call, its stream and replay make the same cut, with no probe and no list of models. Without spans, single-token tags start the reply in the answer. Plain-text tags give no split, and the call is flagged `reply_not_split`.
- **A tag token's text is the tag,** whatever the server sent for it, so the split is the same whether llama.cpp sends Qwen3's tags as text or not.
- **Where each tag is one token, a tag in your text is flagged** as a control token's text is. A found search part and a pairs file are still refused for the tokenizer's special tokens only. Where the tags are plain text, nothing is flagged, since the tokenizer reads them as ordinary text.

**A control token hidden in any other model's reply is flagged.** The backends leave control tokens out of a reply's text, so a model with no known format could write one mid-reply and its text wouldn't show it. `control_tokens_in_output` marks that case on every model, the general net for the problem the split fixes for two formats. The call's `output_ids` show the token.

### Earlier reasoning

**The next prompt gets what the template is built to get, and the template decides.** Each earlier reply goes to the chat template with its answer as `content` and its reasoning as `reasoning_content`, the field chat templates read. Transformers copies it to `thinking`, the name gpt-oss's template reads. A turn with no reasoning gets no such field, so another model's prompt is as before. Both shipped templates leave earlier reasoning out of a plain chat, as their providers say to:
- gpt-oss's renders an earlier reply as its final message alone, ended with `<|end|>`. Its comment says "CoT is dropped during all previous turns". OpenAI's harmony guide ([`docs/format.md` at `e0ce87d`](https://github.com/openai/harmony/blob/e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3/docs/format.md), "Handling reasoning output in subsequent sampling") says "you should drop any previous CoT content on subsequent sampling if the responses by the assistant ended in a message to the `final` channel". A reply that ends in a tool call doesn't.
- Gemma 4's renders a turn's reasoning only after the last user message or, with `preserve_thinking`, on a turn with tool calls. Its model card says "Thoughts from previous model turns must *not be added* before the next user turn begins".

gpt-oss's template stops when an earlier answer or reasoning holds `<|channel|>analysis<|message|>` or `<|channel|>final<|message|>`. Clarity then refuses the call with the template's own error: edit or regenerate that reply.

**Clarity says what the template does, and offers no switch.** Neither shipped template can keep earlier reasoning in a plain chat, so a control would have no model to act on. A template's own switch, where one exists, is a template argument in the profile.
- When a chat starts on a thinking model, Clarity renders three made-up messages whose earlier reply carries a random placeholder as its reasoning. Then it looks for the placeholder in the result.
- The `conversation` record logs `earlier_reasoning`: `dropped`, `kept`, or `unknown` with the reason, when the template refuses those messages. The chat starts in each case, and `/settings` says it in one line.
- The words "in a plain chat" are there because a template can decide otherwise around tool calls.
- For a template that keeps earlier reasoning, a call's message spans are unavailable, with the reason, since the prompt holds text that is neither a message nor the template's own.

## The web layer

**The page is a view of the same command table.** Every action and every read goes through the commands the terminal and `--json` use, so the web interface can't do or show something a script can't. One worker thread owns the session. Commands queue and run in order, as with `--json`. The ones the table lets run during another don't wait: `state`, `cancel`, `chats`, `profiles`, and `settings`, `prompt` and `pairs` during a reply.
- One view reads past the commands: the Steer page's opening checks read the profiles and the steering files themselves, to offer a target that fits this computer. A script names its target, so it needs no such read.
- Whether a read waits is decided when it's asked. That means a redraw during a command makes only the reads that run at once, and one asked just before a command starts waits until that command ends.

**The message box refuses a command's name rather than run it.** `/mark sunny` typed on the page went to the model as a message, with no warning. Running it would make the box a second command line, which the page doesn't show (the UI shows no terminal equivalents). Sending it as typed hides the mistake. Instead, Clarity doesn't send a message whose first word is `/` and a name in the command table, and its sentence says where that control is.
- `//` escapes, as in the terminal.
- The rule covers the message box only. The Edit box, like the terminal's `/edit`, sends its text as typed, a leading `/` included.
- The terminal's aliases `/exit` and `/q` aren't in the table, so the page sends them.
- The rule is in the web layer, not the command table: `--json` names its commands, so nothing there can be misread.

**The server trusts nothing but its own page.** It listens on `127.0.0.1` only and checks the exact Host on every request, which stops DNS rebinding. It's built against three threats: a page in the same browser from another site or another `127.0.0.1` port; a rebinding page; and another user on the same computer.
- **A secret per start, in the link's fragment, sent as a header.** The fragment never reaches a server, a log or a `Referer`. A page from another origin can't read it, and can't send an `Authorization` header to `127.0.0.1` without a CORS preflight, which the server refuses, so a cross-site request fails before anything else is read. A cookie would be simpler for the page but worse: browsers send it to every port on `127.0.0.1`, so any local web page could use it.
- **Fetch metadata and Origin** are checked as well, as a second layer, and every response carries a strict content security policy (scripts, styles and fonts from the page's own origin only, and no framing).
- **Untrusted text is escaped.** Replies, notes, labels, titles, descriptions and error sentences go into the page through autoescaped templates or as plain text. The page's script has one way to put server HTML into the page and none to build HTML from text. The content security policy's Trusted Types make the browser refuse any other way, where it supports them.
- **The port is Clarity's before the link exists.** `clarity ui` binds and listens on it before printing or opening the link, so no other program can take the port in between and receive the secret.
- **Its limits.** While Clarity runs, anyone who can read the secret can use it. It's in the terminal's output (and in any file that output is sent to), and in `local/clarity-open.html` until the page it opens connects. A tab already open can't use up the one Enter writes. The secret is also in the tab's session storage, and in the browser's stored session and possibly its history.
  - Another user on the same computer can reach the port and tie it up, but can't read the secret. For now Clarity assumes one user per computer.
  - After Clarity stops, any program can listen on its port. A tab left open stops when `/state` comes from another start, so it neither draws nor loads what that program sends.
  - A tab you reload, or the address typed again, does load that program's page. That page shares the address's browser storage and can register a service worker there, which could read the secret in the link of Clarity's next start. Close Clarity's tab when you stop Clarity.

**The page's fonts ship with Clarity, unmodified.** Rasa (Rosetta) for what was said, IBM Plex Sans for what you can do and IBM Plex Mono for what is exact, so the page looks the same on every computer and loads nothing from the network. They're the publishers' own files, under the SIL Open Font License 1.1, each family with its licence beside it in `web_static/fonts/`. Only the weights the page uses are included.
- IBM reserves the name "Plex", which a modified font couldn't keep, so neither family is subset or converted.
- Rasa reserves no name, but it ships unmodified too, for one rule (as TTF, as Rosetta publishes it).

## Setup

**Clarity lives in a git clone.** The install command clones Clarity at the release's tag into `~/Clarity`. Clarity finds its folder by looking upwards for `defaults.toml` and `server.toml`, and logs its own commit, and whether it has changes, with every call. A clone keeps both working as they do in a developer's checkout; a wheel would have neither.
- A clone also updates in place. A newer release's install command moves `~/Clarity` to that release's tag, or says why it can't and leaves it as it is ([Move to a new release](getting-started.md#move-to-a-new-release)).
- The install command then runs setup, which moves llama.cpp to a new pinned commit and converts a shipped model again when the release needs either, in a checkout setup made (below).

**llama-server is built from source on your Mac.** Setup fetches llama.cpp's source at the commit in `server.toml` and builds `llama-server` with Getting started's two lines. The source is needed anyway, since bge-m3's conversion runs llama.cpp's converter from it, and Apple's command line tools bring git and the compiler together. With the source and the compiler there anyway, a prebuilt binary would save only cmake and a few minutes, at the cost of trusting a binary built on another machine. A prebuilt is the right path where a compiler is hard to get, as on Windows.
- The build's environment is cleared: cmake gets only `PATH`, `HOME`, `TMPDIR` and `LANG`, so variables such as `CC`, `CFLAGS`, `CMAKE_*`, `GGML_*`, `LLAMA_*` and `SDKROOT` can't change the build unseen. Setup names the ones it leaves out.
- `PATH` stays because cmake finds `cc`, `make`, `git` and `xcrun` through it. Cost: `PATH` still chooses the compiler, and llama.cpp's build uses a `ccache` it finds there.
- Setup builds only into a `build/` folder it made: none yet, an empty one, or one holding `clarity-build.log`. It fetches and builds only in a folder it reaches without a link: not through `vendor/llama.cpp` or `build/` as a link, nor through a link on the way, such as `vendor/` itself, which would put the work outside Clarity's folder.
- A `vendor/llama.cpp`, or a `build/` in it, that setup didn't make may be your own work, so setup stops and leaves it alone. That means the options cmake caches in `build/CMakeCache.txt` are ones setup's own cleared build set, unless you configure that folder yourself.

**Setup moves llama.cpp to a release's new commit only in a checkout it made.** It knows one by its shape, the one its fetch and use leave:
- Its own `.git` folder
- HEAD detached at one shallow commit, with no branch, tag, stash or remote
- No tracked file changed or marked to hide a change
- Nothing untracked or ignored but these folders and files:
  - `build/`, without a GGUF in it
  - `__pycache__/` folders of `.pyc` files, which a build and the converter leave
  - Finder's `.DS_Store` files, which llama.cpp's `.gitignore` ignores

The move deletes `build/` whole, so a GGUF put there is refused. Every checkout setup has made has that shape, so no marker file is needed, and a marker written from now on would cover none of the installs already made. Anything else, such as a GGUF put there, a local commit or a branch, may be your own work, so it gets the refusal it always got.
- The move fetches the new source into `vendor/llama.cpp.partial` and checks it, as a first fetch does. Only then does setup read the old checkout's shape again, delete it with its build, and rename the new one. A run stopped in between starts the fetch over.
- Fetching again costs a download and a build, which the question gives with the size deleted. A fetch into the old checkout would leave two shallow commits, so it would no longer have setup's shape.
- Setup deletes only that folder and a `.partial` beside it, each checked at the delete to be no link and inside Clarity's folder. It never deletes the Hugging Face cache, uv's cache or anything outside Clarity's folder, though `server.toml` can name a folder there.

**Replay compares how llama-server was built,** not only its commit. llama-server logs a build line at start (its commit, compiler and target) and a `system_info` line (its backends and CPU features). Replay reads both from the call's logged start, so two builds of one commit made with another compiler, for another target or with other CPU features are told apart, in older logs too, whose start holds these lines.
- What these lines can't show: the build type (beyond a `(debug)` tag on a debug build), `CMAKE_C_FLAGS` and the other options cmake cached. Two builds that differ only in those look the same to replay.
- Setup's cleared environment and its own build folder keep those options the same from one setup to the next.

**Setup recommends memory; it doesn't refuse a Mac for it.** On a 32 GB Mac, llama-server's start logs (2026-11-22) put Gemma 4 E4B beside bge-m3 at about 4.4 GB on the GPU and about 3.2 GB of host memory. The host memory is mostly Gemma's embeddings mapped from its file, pages macOS can drop. Setup's question gives these figures and this Mac's memory on every Mac, and says they were measured on a 32 GB Mac, the only size Clarity has been tested on.
- A floor would rest on these figures, not on a run at a smaller size, and the checks at a model's start are what decides. llama.cpp's start counts its GPU buffers against Metal's limit ([The server](#the-server)), and a Transformers start counts its weight files ([The Transformers backend](#the-transformers-backend)).
- Cost: a Mac too small for a model finds out when the model starts, after setup has fetched it.

**Setup's fetches are ordinary fetches.** They record each model in `local/models.lock`, whose entry wins over the shipped lock's ([Models and files](#models-and-files)), so a fetch never changes a tracked file in `~/Clarity`.
- A release can change a shipped model you already have. Setup fetches it again when its pins moved. It converts it again when the shipped `models.lock` has another sha256 for it from another llama.cpp commit or other converter requirements. The same bytes, or the same commit and requirements, need nothing. Either way the earlier file is kept.
- When the disk has no room for a conversion's new file beside its earlier one, setup leaves that model as it is and says how to convert it later, rather than refusing the whole setup. The model still starts, and llama.cpp and the rest still move. A model whose pins moved wouldn't start, so it is never left.
- A model whose file you deleted, and your own models, are left alone: setup brings up to date what you have, and adds nothing you didn't ask for.

**Every download is pinned.**

| What | From | Pinned by |
|---|---|---|
| `install.sh` and Clarity | GitHub, at the release's tag | the tag |
| uv's installer | `astral.sh`, at the version in `install.sh` | a sha256 in `install.sh`, checked before it runs; an installer that doesn't match is deleted unrun |
| uv | GitHub, by uv's installer | the sha256 of each platform's archive, written into the installer (which `install.sh` pins by its own sha256), checked with `sha256sum` before the archive is unpacked. The installer skips the check if it finds no `sha256sum`, so `install.sh` adds `/usr/sbin:/sbin` (where macOS keeps it) to the end of the installer's `PATH`, and refuses before downloading the installer if there's still none |
| Python 3.13 | GitHub (python-build-standalone), by uv | uv's own checks, at uv's version. Clarity's `.venv` may use another Python 3.13 that uv finds (Homebrew's, conda's); the converter's environment uses only one uv installed, and uv downloads it if it has none |
| Clarity's packages and `cmake` | PyPI | the hashes in `uv.lock`: the install and the launcher run `uv sync --locked` and `uv run --locked`, which stop when `uv.lock` doesn't match `pyproject.toml`, and leave out the dev group, which only the tests use. Two limits follow the table. |
| llama.cpp's source | GitHub, `ggml-org/llama.cpp` | the full commit hash in `server.toml`: git names every object by a hash of its content, and a commit's hash covers its whole tree, so the pinned hash fixes every file; the built `llama-server --version` must report it |
| The converter's environment | PyPI | every package's hashes in `converter-requirements.txt`, wheels only |
| Gemma 4 E4B | Hugging Face, `ggml-org` | the revision and sha256 in `models.toml`, checked before the file is recorded or used |
| Gemma 4's tokenizer and chat template | Hugging Face, `google` | the revision in `models.toml` |
| bge-m3 | Hugging Face, `BAAI` | the revision, and the weights' sha256, checked before the converter loads them |

The PyPI row has two limits:
- A `uv run` typed from a hint or the docs installs the dev group and doesn't check the lock. On a tree whose two files disagree, it rewrites `uv.lock`, the launcher's check then passes, and later conversations log `client.dirty` as true.
- `pyproject.toml` requires a uv (0.11 or later, before 1.0) that builds Clarity with its own build backend. Out of that range, uv would fetch a compatible `uv_build` from the index, which `uv.lock` doesn't pin: it doesn't lock build dependencies.

**What the install writes, and where.**
- In `~/Clarity`: Clarity, its `.venv`, `vendor/llama.cpp` and its build (the build's output in `vendor/llama.cpp/build/clarity-build.log`), `models/` (with the converter's environment in `models/.converter`) and `local/models.lock`.
- By uv's installer: `uv`, `uvx`, `env` and `env.fish` in `~/.local/bin`, and `~/.config/uv/uv-receipt.json`. By default, it also adds a line that adds that folder to `PATH` in these files:
  - `~/.profile`
  - `~/.bashrc`, `~/.bash_profile` and `~/.bash_login`, if they exist
  - One zsh file (`~/.zshrc` by default)
  - A file in fish's `conf.d`
- By uv: its cache, `~/.cache/uv` (`uv` under `XDG_CACHE_HOME`, if that's set), and the Python it installs, in `~/.local/share/uv/python`.
- By setup: the Hugging Face cache, `~/.cache/huggingface` unless `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` or `XDG_CACHE_HOME` moves it, and the launcher, `~/Desktop/Clarity.command`.
- Temporary files: uv's installer, which sits in `$TMPDIR` while it's checked and is removed however the install ends, and what the commands it runs put in `/tmp`, since they don't get `TMPDIR`.

**What the install command passes on.** uv's installer and git get only `HOME` and `PATH` (`env -i`), so nothing else in your environment changes what they do. git also runs with its global and system config off, and never asks for a password. The checks before them, and the download of uv's installer, run in your environment.
- uv and Clarity also get `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `XDG_CACHE_HOME`, each only if it's set, even to an empty value. The launcher runs Clarity from your login shell, so the install must put the models where that shell's variables say.
- `XDG_CACHE_HOME` also moves uv's cache, as your own `uv` runs do.
- Cost: proxy settings such as `HTTPS_PROXY` don't reach uv's installer, git, uv or Clarity, so behind a proxy, install by hand.

## Not in scope

Left out from the start:
- Tools or agents
- Metrics or LLM judges
- Multi-user features
- An Ollama backend
- llama-server's router mode
- MLflow export

Also left out:
- Running two chat models side by side. Two 7B models in bf16 need about 29 GB, more than a 32 GB laptop can spare.
- Speculative decoding and LoRA, which `server.toml` refuses. It refuses the control-vector flags too: only a profile's `[steering]` table adds them, as only Clarity adds `--model`.
- Native Windows until v0.7.0. CI stopped testing it on 2026-11-26 and tests it again from v0.7.0.
- Live tests on Linux beyond one CI job. Offline CI covers macOS and Linux, and CI runs the SmolLM2 live tier on a Linux CPU build. Every other live test has run on macOS (Metal) only.

## Changed decisions

When a choice above changes, the old one, the new one and the reason go here, newest first.

| Date | Was | Now | Why |
|---|---|---|---|
| 2026-12-16 | The OLMo 3 and Qwen3 base profiles sent a `User:`/`Assistant:` transcript, with `max_tokens` 1024. | They're in continuation mode: your text and the model's, with nothing added, and `max_tokens` 256 ([The prompt](#the-prompt)). | A base model isn't tuned for turns, so its natural prompt is a document it continues, and a transcript added names and line ends you didn't type. With no turn to end, a reply runs to `max_tokens`, so the limit is lower. |
| 2026-12-16 | A reply always started where the model began it. | The `prefill` setting and `/continue` start a reply from your text, put after the generation prompt and tokenized with it ([The prompt](#the-prompt)). | Starting a reply from chosen words is a common prompting experiment. The text goes where the model's own reply would start, so the prompt is the one the model would have had, on both backends and every format; the two backends' own options send another prompt on a reasoning model. |
| 2026-12-16 | Token probabilities were Transformers only: llama.cpp profiles refused `logprobs`, since asking llama-server for them changes how it samples. | llama.cpp profiles record them too, as the same view of the raw scores ([The Transformers backend](#the-transformers-backend), its token probabilities). | The change was read in llama.cpp's source and measured: in the two cases it touches, the reply stays the same token for token. One view on both backends lets a reply's numbers be compared across them. |
| 2026-12-11 | The converter read the snapshot folder in the Hugging Face cache. | It reads `models/NAME/REVISION`, links to the files fetch downloaded ([Models and files](#models-and-files)). | Other tools share the snapshot folder. A model card one of them downloaded put its front matter into four shipped models' GGUFs, which a fresh fetch of the same pin converts to other bytes. |
| 2026-12-11 | The converter ran offline with no stdin, so a tokenizer couldn't download code, but code already on disk could run. | Clarity's shim refuses every code load the converter asks transformers for, and fetch stops with a sentence ([Models and files](#models-and-files)). | Being offline doesn't stop code that's already on disk: beside the config, in the shared cache, or at a path. One guard where every load passes closes them all, the LightGlue advisory at the converter's pinned transformers included. |
| 2026-12-08 | Clarity wrote a profile only as a new file: one click's steered copy is never replaced. | `/keep steering_scale` shows a profile's `steering_scale` line in `local/profiles/`, then changes its one number and keeps every other byte. The file must be the profile the chat logged but for that line, and the edited text must load as the same profile with only the strength changed. A file made read-only is refused, not replaced ([Steering vectors](#steering-vectors)). | A strength found by trying several has to reach the profile for new chats to start there, and copying it by hand loses it to typos. One number on one line, checked twice, is the smallest edit that does it. |
| 2026-12-08 | Updating an install was left for 0.8.0: the install command said when `~/Clarity` was at another release and left it as it was, and Getting started gave five lines to move it by hand. | The install command moves `~/Clarity` to its release's tag, or refuses with the way out and changes nothing. Setup then moves llama.cpp and converts a shipped model again when the release needs it, in a checkout it made. | The five lines covered neither a new llama.cpp commit nor a new conversion, which a release can bring at any time. Moving an install had to be one pasted command before the releases that change both. |
| 2026-12-05 | Live probe readings were left for later, not scheduled, until an experiment needed them. | On a Transformers profile, `/track` tries a steering vector on new messages, then opens a chat that reads the vector before each reply, logs the reading with the call, and labels it by the try ([Tracking a vector](#tracking-a-vector)). | The maintainer asked for it: a steering experiment needs to see where the model's state sits along its vector during a chat, and whether that reading holds up on messages the vector wasn't made from. |
| 2026-12-05 | The install command and `clarity setup` refused a Mac with less than 16 GB of memory. | Neither refuses a Mac for memory. Setup's question says this Mac's memory and what the first model and bge-m3 used on the 32 GB Mac they were measured on. | The floor rested on figures from one 32 GB Mac, not on a run at 16 GB, and a model's start already refuses what can't fit, from Metal's limit. A recommendation from measured figures tells a smaller Mac what to expect without guessing a line for it. |
| 2026-12-03 | Clarity warned when a chat template could write today's date, and left the date to the machine's clock. | A template that writes the date gets the profile's `template_date`, logged on each call; without the key, the chat doesn't start. | gpt-oss-20b's template writes the date into every prompt, so the same messages made a different prompt each day, and a chat resumed the next day failed its render check. |
| 2026-12-03 | After a call, Clarity checked only that llama-server was still running. `/props` was read once, at the start. | After each call it also reads `/props` and logs the context size as the `n_ctx` check. | Nothing in `server.toml` can change a running server's context, but the call record should show the size the reply ran with, not infer it. `generation_settings` doesn't report `n_ctx` at the pinned commit, so this costs one more local request per call. |
| 2026-12-02 | llama.cpp was the main backend: each shipped model's profiles ran a GGUF, and a Transformers profile, where one shipped, was a twin for comparison and steering. | In a checkpoint's rows, the shipped Transformers profiles, on the official weights, come before the llama.cpp ones. Clarity never picks a profile by machine: each row shows its size, and a start refuses what can't fit. The starter stays `gemma-4-e4b` on llama.cpp. | The maintainer's ruling: interpretability work runs a model's official weights as released, and those are what a vector is made on. A quantized file holds other weights. llama.cpp stays for quantized files, for comparison and for a Mac the official weights don't fit. |
| 2026-12-01 | Clarity wrote no profile: a steered profile was yours to write from a make's lines. | One click (`/steer`) writes a steered copy of the target as `local/profiles/NAME-TARGET.toml`, and never replaces a file. | The maintainer's call on one click: a description should be one command from a steered chat. The copy is the target's file with three changes, and Clarity loads it back and compares it with the target before anything is made. |
| 2026-11-30 | Windows was off the roadmap, and CI ran on Linux and macOS only. | Native Windows comes back in v0.7.0, between v0.6.0 (Linux) and 0.8.0. Windows CI returns as that release's first item. | The maintainer decided to support Windows after all. CI waits for v0.7.0 because commits since 2026-11-26 are untested on Windows, and one break is known: llama.cpp steering's path rule refuses every Windows path, because of the drive letter's colon. A Windows job added now would fail every push until that release fixes it. |
| 2026-11-28 | The page's message box sent any text as a message. | It refuses a message whose first word is `/` and a command's name, and says where that control is; `//` sends one slash. | `/mark LABEL` typed there went to the model with no warning. |
| 2026-11-27 | Steering ran on the Transformers backend only; llama.cpp's control-vector route stayed refused. | A profile's `[steering]` vector also steers llama.cpp: Clarity starts llama-server with it and checks the start. | A setup install runs llama.cpp, and the maintainer agreed to steer it. llama-server takes the same file, and its block N is Transformers' block N: measured on SmolLM2, and read from llama.cpp's code for the four model types steering runs on ([Steering vectors](#steering-vectors)). The cost: Clarity checks the start, not each reply. |
| 2026-11-26 | Every model the Transformers backend runs was a converted one, with its GGUF beside it. | `route = "safetensors"` fetches a model's official weights alone, for the Transformers backend. | llama.cpp pins its converter to transformers 4.57.6, which can't read Gemma 4's tokenizer config. A Gemma vector is made on the official weights. And the maintainer chose the route over moving the pin. |
| 2026-11-26 | v0.7.0 would bring native Windows, and CI ran the offline tests on Windows. | Windows is off the roadmap for now, and CI runs on Linux and macOS. | The maintainer's call. Windows meant a prebuilt llama-server to trust, a Windows GPU to test on and a release of its own. The Windows job was CI's slowest, and llama.cpp steering's path rule refuses every Windows path (its drive letter's colon). |
| 2026-11-26 | The converter's environment used the first Python 3.13 uv found: conda's, Homebrew's, the system's or its own. | It uses only a Python 3.13 that uv installed itself (`uv venv --managed-python`), which uv downloads if it has none. | The environment links to its Python, so upgrading or removing conda's or Homebrew's changed or removed the Python under it, and an active conda environment could be chosen. |
| 2026-11-26 | uv and Clarity got only `HOME` and `PATH` from the install. A shell that set a Hugging Face cache variable had to remove it or install by hand. | The install passes `HF_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `XDG_CACHE_HOME` to uv and Clarity when they're set. | The launcher runs from your login shell, so an install without those variables put the models in a cache the launcher never looked in. |
| 2026-11-26 | The launcher's last line ran `uv run clarity ui`, and the install ran uv without `--no-dev`. | The install and the launcher run uv with `--locked` and `--no-dev`, and setup replaces a launcher an earlier release wrote. | A plain `uv run` installs the dev tools, which only the tests use, and rewrites a `uv.lock` that doesn't match `pyproject.toml` instead of stopping. |
| 2026-11-26 | A pinned vector made by another tool is added by a hook; Clarity never makes one. | Clarity also makes one, from a file of pairs, on the Transformers backend (`clarity vector make`). | The maintainer's experiments need a vector made from pairs they can read, on the tensor the hook adds to, without a separate environment pinned to old numpy. |
| 2026-11-26 | A chat's context size came from its profile or `server.toml`. A larger one meant editing the profile and starting a new chat. | `/set ctx_size` and Settings' Context group change a running chat's size: llama-server starts again at it, the chat keeps its turns, and a resume takes the chat's size first. | A full context, or a size that doesn't fit in memory, was a dead end in a running chat. Each call logs its context size, so replay still runs a call at the size it was made with. |
| 2026-11-26 | One search method per profile, with no chat command to switch. The budget and minimum came from the profile only. | `/set` changes `search_method`, `min_similarity` and `budget` in a running chat, from its next message. Each change is a `settings` record, and each message's `found` logs `method` and `budget`, and on a meaning search `min_similarity`, with an origin for `budget` and `min_similarity`. | Trying a lower minimum or the other method meant a new profile and a new chat. The values are logged per message, so nothing about replay changes. |
| 2026-11-22 | Export for Inspect was left out of v0.4.2. | v0.4.3 exports a finished run as Inspect logs, one per profile, and a conversation as one log. | The maintainer asked for it: browsing and comparing replies in Inspect's viewer, and a widely used log format, for little code. |
| 2026-11-22 | Clarity was installed by hand: a clone, `uv sync`, and llama.cpp built from Getting started's lines. The roadmap left open whether a one-command install came before v0.5.0 or with 0.8.0's install work. | v0.4.2 adds it before v0.5.0, for Macs with Apple silicon and 16 GB of memory or more: `install.sh` and `clarity setup`. Installing by hand stays, for other systems and your own builds. | The maintainer's scope for setup: someone who doesn't use a terminal goes from nothing to a first chat with one pasted command, and loses nothing Clarity records. |
| 2026-11-22 | A chat searched its documents by words, and one model was ever in memory. | A chat searches by meaning by default, with bge-m3 on a second llama-server beside the chat model. `search_method = "words"` keeps word search. | Word search misses a paraphrase that shares no word with the message; meaning search usually finds it. The embedder is small (a 1.16 GB file), its flags are fixed in code, and the memory check counts both servers. |
| 2026-11-14 | The default seed was `"random"`, and a batch run's seeds started at 333. | The default seed is 42, and a run's seeds start at 42. | With a random default, sending the same message twice gave two replies, which looked like a difference worth studying. A fixed seed makes a chat repeat until you change something; `"random"` is still a value you can choose. |
| 2026-11-11 | Steering vectors were left out: `server.toml` refuses llama.cpp's control-vector flags. | A pinned vector made by another tool is added by a hook on the Transformers backend. llama.cpp's control-vector route stays refused. | The maintainer's experiments need a chat with a steered model that can be replayed. A hook on the in-process backend can be applied, logged, checked and replayed exactly. |
| 2026-11-11 | A llama-server built from another commit was a warning, as the brief asked. | It's an error at start. | The binary is what runs. A checkout at another commit was already an error, so a binary built from one shouldn't pass with a warning. |
| 2026-11-11 | `server.toml` refused a list of known-bad flags. | It accepts only the flags it ships with; any other is refused. | A list of bad flags misses new flags and other names for the same flag: `gpu-layers`, `override-tensor` and others got through. A new flag now joins on purpose, with a test. |
| 2026-11-10 | Clarity never edits any file you write. | Shipped files stay read-only. Your own files live in `local/`, and Clarity writes there only visibly. | The web interface needs to save profiles and settings you make in it. Keeping them in `local/` keeps a `git pull` from touching them, and keeps the shipped files a fixed reference. |
| 2026-11-10 | A web interface and retrieval from documents were out of scope. | Both are planned: the web interface in v0.3.0, documents in v0.3.1 to v0.3.3 ([Roadmap](../ROADMAP.md)). | Making local models easy to use for people who don't use a terminal, without giving up exactness. Every feature still works from the terminal. |
