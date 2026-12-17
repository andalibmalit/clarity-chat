# Guides

Short recipes for common tasks. [Getting started](getting-started.md) covers installation and a first chat. [Reference](reference.md) lists every key and command.

## Choose a model

Pick the model first, then the profile that runs it the way your experiment needs. You need Clarity installed ([Getting started](getting-started.md)).

1. Open the picker under the message box on the page. In a terminal chat, `/profiles` lists the same profiles in the same order.
2. Choose a model to open its screen.
3. Choose a profile to start a new conversation with it.

The picker opens on its model list, in this order:
- The shortlisted models, each with a line on why it's listed
- Your own models
- The test model, SmolLM2 135M

Each model says how many profiles it has and their size. A model with one profile says which one it starts instead, with its values: its backend, weights, mode and thinking setting. A model with none of its files on this computer says so. Its screen, or a press on its row, gives the `clarity fetch` lines.

A model's screen lists its profiles under their checkpoints:
- **Instruct** is tuned to follow instructions in a chat.
- **Base** has no chat tuning: it continues text. Its OLMo 3 and Qwen3 profiles run in continuation mode, and its Llama 3.1 profiles in text mode.
- **Think** reasons before every answer.
- **Post-trained** (Qwen3 8B) is tuned for chat, with a thinking switch that's on by default.

On a model's screen:
- A checkpoint that [NDIF](https://ndif.us), the National Deep Inference Fabric, serves says so, with the date NDIF last listed it. On that date, the head of the model's repository was the commit Clarity pins.
- Within a checkpoint, the Transformers profiles come first, then the llama.cpp ones. Your own profiles of the model follow all of them, under **Yours**.
- The line at the top says what every profile of the model shares. Each row gives what sets it apart, such as its backend, its weights, text mode, thinking, or a steering vector.

For interpretability work, choose a Transformers profile: it runs the official weights, which a steering vector is made on. A llama.cpp profile on a quantized file, such as Gemma's Q4_0, is smaller and faster. But its weights differ from the official ones unless its row says "as released". The two backends can differ on the same prompt ([Use the Transformers backend](#use-the-transformers-backend)).

Each row's size is what its weights take. It's marked when it's larger than Metal's recommended maximum for this Mac's GPU, because Clarity won't start it on the GPU. Where Clarity can't read that figure, the mark compares with this computer's memory. A row without the mark can still be refused, since a start also needs memory for the context. The line at the bottom gives this computer's memory and the figure the marks compare with.

The picker never picks a profile for you: what fits is yours to decide.

## Add a model

Add a model that isn't in `models.toml` to your own list, `local/models.toml`.

1. Find the repo's current commit:

   ```
   uv run python -c "from huggingface_hub import HfApi; print(HfApi().model_info('ORG/REPO').sha)"
   ```

2. Add an entry to `local/models.toml` for one of the three routes below. Create the file if it isn't there.
3. For the `gguf` route, find the file's sha256. Hugging Face shows it on the file's page. Or look it up:

   ```
   uv run python -c "from huggingface_hub import HfApi; print(HfApi().get_paths_info('ORG/REPO-GGUF', ['model-Q8_0.gguf'], revision='COMMIT')[0].lfs.sha256)"
   ```

4. Run `uv run clarity fetch NAME`.

The fetch writes its lock entry to `local/models.lock`. Its last line starts `Fetched NAME:`. For a GGUF it gives the file's path and the start of its sha256, and for the `safetensors` route the folder of the official weights.

Clarity can get a model in three ways.

**Convert the official weights** (`route = "convert"`). Clarity downloads the repo and converts it to a bf16 GGUF with the llama.cpp checkout's own converter. Use this when no official GGUF exists. The Transformers backend can then run the same weights.

```toml
[my-model]
route = "convert"
repo = "ORG/REPO"
revision = "<40-character commit>"
tokenizer_repo = "ORG/REPO"
tokenizer_revision = "<the same commit>"
```

**Download the official weights alone** (`route = "safetensors"`). Clarity downloads the repo's safetensors, config and tokenizer, no pickle, and makes no GGUF. It records each file's sha256, which `clarity verify` checks. Use this for a model the converter can't convert, or one you only run on the Transformers backend or make vectors on. A llama.cpp profile on it is refused.

```toml
[my-model-official]
route = "safetensors"
repo = "ORG/REPO"
revision = "<40-character commit>"
tokenizer_repo = "ORG/REPO"
tokenizer_revision = "<the same commit>"
```

**Download a ready-made GGUF** (`route = "gguf"`). Clarity downloads one file and checks it against the sha256 you give. The tokenizer, chat template and recommended settings come from `tokenizer_repo`, usually the model the GGUF was made from.

```toml
[my-model-q8]
route = "gguf"
repo = "ORG/REPO-GGUF"
revision = "<40-character commit>"
file = "model-Q8_0.gguf"
sha256 = "<64 lowercase hex characters>"
tokenizer_repo = "ORG/REPO"
tokenizer_revision = "<40-character commit>"
```

After every call, Clarity checks that the server's own decoding of the token IDs matches the prompt text. If a GGUF and its `tokenizer_repo` don't agree, that check fails.

Names and revisions follow three rules:
- `models.toml` is the shipped list, and a name can't be in both it and `local/models.toml`.
- Lock entries are kept by name. An entry you move to `local/models.toml` or rename is fetched again under its new name, and a `convert` entry is converted again.
- Every revision is a full 40-character commit hash, so a name always means the same files.

## Fetch a gated model

Some repos are gated: Hugging Face gives their files only to accounts the publisher has let in. Meta's Llama 3.1 repos, which `llama-3.1-8b-instruct` and `llama-3.1-8b-base` come from, are gated.

1. Sign in at [huggingface.co](https://huggingface.co), open the model's page ([Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [base](https://huggingface.co/meta-llama/Llama-3.1-8B)) and accept its licence. Access isn't always immediate. The page says when you have it.
2. Run `uv run hf auth login` (again, if your login has expired) and follow its prompts. It saves a token where the Hugging Face library finds it. Setting `HF_TOKEN` in your shell works too.
3. Run `uv run clarity fetch NAME`.

Clarity never asks for or stores the token; the Hugging Face library reads it. Without access, `clarity fetch` stops and says what to do.

Llama 3.1 comes under Meta's [Llama 3.1 Community License](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/LICENSE). Its "Built with Llama" attribution applies if you distribute or make available the model, a file converted from it, or a product or service that contains it. `clarity fetch` only downloads it to your computer. If you share the files it downloads or converts, the licence's terms for distributing apply to you. Meta's [Acceptable Use Policy](https://llama.meta.com/llama3_1/use-policy) applies to how you use the model.

## Write a profile

A profile is one experimental setup: a model, a mode, the prompt pieces and the settings. The profiles in `profiles/` ship with Clarity.

1. Create `local/profiles/` the first time.
2. Copy a shipped profile into `local/profiles/` under a new name, then change it. Or write `local/profiles/NAME.toml` yourself, as in the two examples below.
3. Start it: `uv run clarity chat --profile NAME`.
4. Type `/settings` to see each setting's value and where it came from.

A chat-mode profile uses the model's chat template:

```toml
backend = "llama.cpp"
model = "smollm2-135m-instruct"   # a name from models.toml or local/models.toml
mode = "chat"
system = "You answer in one sentence."    # or { file = "PATH" }; leave out for none
priming = [                                # earlier messages placed before the conversation
  { role = "user", content = "What's a token?" },
  { role = "assistant", content = "A piece of text the model reads as one unit." },
]

[settings]
temperature = 0.6
top_p = 0.95
max_tokens = 256
seed = 42
samplers = ["top_k", "top_p", "min_p", "temperature"]
```

A text-mode profile has the model continue a plain document instead, with no template:

```toml
backend = "llama.cpp"
model = "smollm2-135m-instruct"
mode = "text"
user_name = "User"
assistant_name = "Assistant"
```

The model sees one line per turn and a final `Assistant:`, after any `header` and `priming` text you add. Generation stops at a new line starting with `User:`, unless the profile's `stop` key says otherwise: `stop = []` lets the model go on and write your side too. Each shipped text profile writes `stop = ["\nUser:"]` out, so in a copy that changes `user_name`, change `stop` too, or delete it to follow `user_name`. [Profile keys](reference.md#profile-keys) gives the exact format.

Tips:
- Unknown keys and setting names are errors, so most typos stop the profile from loading. Keys inside `template_kwargs` can't be checked against a fixed list, because the chat template defines them. Instead, Clarity warns when a conversation starts if the template never reads one of them.
- File paths are relative to the profile, and files are read byte for byte. A trailing newline your editor added is part of the prompt. `/prompt repr` shows it.
- A priming file holds only `[[messages]]` tables, each with `role` (`"user"` or `"assistant"`) and `content`:

  ```toml
  [[messages]]
  role = "user"
  content = "What's a token?"
  ```
- Template options such as `enable_thinking` go in a `[template_kwargs]` table.
- Settings you leave out come from the model if `use_recommended = true`, and otherwise from `defaults.toml`, whose values turn every sampler off.

## Use a model's recommended settings

1. Add `use_recommended = true` to a profile. Every setting the profile leaves out then comes from the model's own `generation_config.json`, at the commit pinned in the model's entry (`models.toml` or `local/models.toml`), before falling back to `defaults.toml`.
2. Start a chat with the profile.
3. Type `/settings`. It marks these values with origin `model`, and lists what the model recommends whether or not you use it.

Only sampling values carry over: `repetition_penalty` becomes `repeat_penalty`, and `do_sample = false` becomes temperature 0. A file that doesn't set `do_sample` has its values applied as sampling, though Transformers would decode greedily, and `/settings` notes it. Everything else, including `max_new_tokens`, is listed as not applied.

## Use another repo's chat template

1. In a chat-mode profile, set `template_repo` and `template_revision` (a full commit hash) together. The template comes from that repo. The model's own tokenizer still does the tokenizing.
2. Put that repo's tokenizer files in the Hugging Face cache yourself. `fetch` doesn't download that repo.

   ```
   uv run python -c "from huggingface_hub import snapshot_download; from clarity_chat.render import TOKENIZER_FILES; snapshot_download('ORG/REPO', revision='COMMIT', allow_patterns=TOKENIZER_FILES)"
   ```

3. Start a chat with the profile.

## Use the Transformers backend

The Transformers backend runs the official weights in-process with PyTorch. It is given the same prompt token IDs as llama-server, but its output can still differ, because the arithmetic and the sampler code differ.

1. Install the extra: `uv sync --extra hf`.
2. Fetch the model with the `convert` or `safetensors` route. A ready-made GGUF has no official weights.
3. Set `backend = "transformers"` in a profile under `local/profiles/`. It runs on MPS by default. Add `device = "cpu"` or `device = "cuda"` to change it.
4. On the page, open the picker under the message box and choose the profile. It's in the picker once you save it.

Some settings can't run on Transformers exactly as written; [Settings](reference.md#settings) lists which. When that can change the reply, the call is flagged `not_applied`, and `/settings` gives the reason. The most common case is sampler order ([Settings on the Transformers backend](reference.md#settings-on-the-transformers-backend)).

The context size comes from the profile's `ctx_size` or `server.toml` here too, so the context guard is the same on both backends. A model with fewer positions than that won't start.

To see how likely each token of a reply was, see [See a reply's token probabilities](#see-a-replys-token-probabilities).

## Change the context size or a server flag

**For one chat,** choose a size under Context in **Settings**, or type `/set ctx_size 16384`. llama-server starts again at that size, and the chat keeps its turns. `/set ctx_size` with no value goes back to the profile's size.

**For one profile,** set `ctx_size = 32768` at the top of the profile. Other profiles keep `ctx-size` from `server.toml`. Starting a conversation with a profile of another size restarts llama-server at that size, and `/settings` shows the size and where it came from.

**For every profile,** edit `[flags]` in `server.toml`. The next `clarity` command uses the new values, and every call logs them. A chat that is already running keeps the flags it started with, even if `/profile` restarts its server or `/resume` opens another conversation, so quit and start it again. `clarity chat --resume` in a new terminal takes the new flags.

`clarity replay` runs a call at the context size it was logged with. `/replay` in a chat refuses a call logged at another size, because it would restart the chat's server at that size. To replay it there, set the chat to the call's size first, as the refusal says (`/set ctx_size 4096`, or that size in **Settings**), then replay.

Some flags are required, some values are fixed, and some flags are refused; see [server.toml](reference.md#servertoml) in the reference.

## Fix a chat that doesn't fit

In a running chat, three refusals have a way out in the chat itself: in **Settings**, or with `/set` in the terminal. The chat keeps its turns. A change that works is logged as a [`settings` record](reference.md#the-settings-record), and `/settings` shows a value you set with origin `chat`. The next call's `n_ctx` gives a new context size, and the next message's `found` gives a new search method.

**Your message doesn't fit the context.** Nothing was sent, and your message is back in the box. The refusal names its ways out, among them raising `ctx_size`. Choose a larger size under Context in **Settings**, or type `/set ctx_size 16384`, then send again. A size larger than the model was trained on is refused.

**Meaning search's model doesn't fit beside the chat model.** bge-m3 runs on a second llama-server, and on a Mac the two together can need more than Metal's recommended maximum for the GPU. The refusal ends with its way out, `set search_method to "words"`. Choose words under Documents in **Settings**, or type `/set search_method words`, then send again. This chat searches by words from then on. When the refusal also names a lower `ctx_size`, a smaller context can make room instead.

**A size you just chose doesn't fit.** The refusal says why: the model would need more than Metal's recommended maximum, or the size is more than the model was trained on. The old size keeps running. Choose a smaller size, or type `/set ctx_size` to go back to the profile's size (in a resumed chat, the logged one).

A new chat whose model can't start at its profile's size has no chat to change yet. Lower `ctx_size` in its profile, or choose a profile with a smaller one; see [Change the context size or a server flag](#change-the-context-size-or-a-server-flag).

## Chat with a thinking model

A thinking model writes its reasoning, then its answer. Two profiles chat with one: `gpt-oss-20b`, and `gemma-4-e4b-think`, Gemma 4 E4B with thinking on, which needs no download beyond setup's.

1. For gpt-oss, fetch it first with `uv run clarity fetch gpt-oss-20b`. It downloads OpenAI's weights, 13.8 GB, and converts them to a 13.8 GB file. It runs on llama.cpp only.
2. Start a chat on the profile. `/settings` shows what it uses on your Mac, out of Metal's recommended maximum. If it can't fit, the chat doesn't start and says why. See [Fix a chat that doesn't fit](#fix-a-chat-that-doesnt-fit).
3. Read the reasoning. In the terminal, the reasoning streams under "— reasoning —" and the answer under "— answer —". On the web page, the reasoning streams into an open disclosure above the answer, which closes when the answer starts. Click **Reasoning** to read it again.

`/history` shows each earlier reply the same way. The call record keeps the reply as the server wrote it, markers included, in `output_text`, and labels every output ID in `output_spans` (see [Log records](reference.md#log-records)). How Clarity splits a reply, and why the next prompt holds earlier answers alone, is in [Thinking models](design.md#thinking-models).

**OLMo 3 Think and Qwen3 reason in `<think>` tags.** These profiles are split too, but in their text, at the tags:
- `olmo-3-7b-think` and `olmo-3-7b-think-llamacpp`: their template opens a `<think>` block at the end of the prompt, and the reply's first `</think>` ends the reasoning.
- `qwen3-8b-think` and `qwen3-8b-think-llamacpp`, Qwen3 with thinking on: their prompt ends at the generation prompt, and the reply opens its own `<think>` block.

Qwen3's other chat profiles have thinking off. `output_spans` says where each reply is cut ([Log records](reference.md#log-records)).

**A reply can come with no reasoning.** Gemma 4 E4B doesn't always think when thinking is on: some replies on `gemma-4-e4b-think` are an answer alone. The terminal then shows no headings, and the reply isn't flagged.

**A reply can come with no answer.** A reply that reaches `max_tokens` before its answer begins has reasoning and no answer. It's flagged `empty_reply`, and a warning says to raise `max_tokens`. `gpt-oss-20b` and `gemma-4-e4b-think` leave room for 4,096 tokens.

**To change gpt-oss's identity line or effort.** gpt-oss's template writes a system message of its own on every chat: an identity line, the model's knowledge cutoff, the date and the reasoning effort. A system message of yours goes into a second message, under `developer`. The identity line comes from the template argument `model_identity`, by default "You are ChatGPT, a large language model trained by OpenAI." The date is the profile's `template_date`, so the same messages make the same prompt on any day.
1. Copy the profile into `local/profiles/`.
2. Set `template_kwargs` in the copy, for example `{ reasoning_effort = "low", model_identity = "You are a careful assistant." }`.
3. To send a system message of your own, add `system` to the copy, for example `system = "Answer in one sentence."` ([Profile keys](reference.md#profile-keys)).

**An emoji can arrive without some of its IDs.** The reply's text is whole, but the call is flagged `incomplete_output_ids`, and its replay compares text instead of IDs. [Thinking models](design.md#thinking-models) says why.

## Follow branches

1. Make a branch. `/regen` and `/edit` add a branch next to the reply or message they replace, and `/undo` steps back so your next message starts one. Nothing is overwritten.
2. Type `/branches`. It lists every place on the current path where the conversation branches, with each option's turn ID.
3. Type `/switch TURN_ID` to go to that branch's newest reply. Switching sends nothing. Your next message continues from there.

## Sample several replies

1. Type `/regen 4` to ask for four more replies to your last message, one after another. Each is a new branch with its own logged seed: the first reply's seed plus 1, 2, 3 and 4, so each can be replayed.
2. Type `/branches` to list them all.

The terminal shows a header before each reply and its seed. Ctrl-C stops the reply being written and skips the rest. With `--json`, a `reply_start` event comes before each reply, so a script can tell their text apart.

## Compare replies

To see what one setting does, hold the randomness fixed:
1. Ask for a few replies: `/regen 2`.
2. Change the setting: `/set temperature 0.9`.
3. Type `/regen same`. It makes the message's replies again with the same seeds under the new value.
4. Type `/compare`. It lists every reply to the message, grouped by its settings. For each pair with the same seed and different settings, it shows the token and character where the two replies part.

Where they part is where the new setting first changed a pick; it doesn't show how much the setting matters in general. The seed holds the rest fixed on the same machine and build ([why](design.md#conversations-and-runs)).

`/compare CALL_ID` does the same for an earlier message, from the ID of any of its replies, without moving you there. `/branches all` lists every branch end in the conversation, and every marked reply, so you can find one again.

## Prefill a reply

A prefill is text every reply starts with. The model reads it as the start of its own reply and writes on from it, so you can steer how it begins: `Sure,`, a format such as `1.`, or the first words of an answer.

In the terminal:
1. Type `/set prefill Sure,`. The text is taken as typed. To keep a space at either end or a line break, write a TOML string: `/set prefill " Well,"`.
2. Send a message. The reply starts with `Sure,`, and the model's part follows.
3. Type `/set prefill ""` to turn it off, or `/set prefill` alone to go back to the profile's.

On the page, open **Settings** and type the text in the `prefill` box under More settings. While the chat has a prefill, a line above the message box says "Replies start with:" and the text. **Clear** removes it.

The part you wrote is shaded in the reply. The call logs the prefill in `settings`, and the reply's `prompt_text` and `prompt_ids` include it ([The `prefill` setting](reference.md#the-prefill-setting)).

### Edit a reply and let the model go on

To change one reply's start rather than every reply's:
1. Type `/continue` with no text. The input fills with the reply's answer.
2. Edit it, for example cut it after a sentence you like, and press Enter. The model goes on from the end of your text, as a new reply beside the old one.

On the page, click **Edit** on the last reply, change the text and click **Continue**. A reply with reasoning keeps it: only the answer is yours to edit. The chat's own prefill doesn't change ([`/continue`](reference.md#continue-command)).

### Where a plain prefill lands

The prefill goes right after the text the chat template writes to open a reply. On a thinking model, that place can be inside the reasoning or before it, so the same text means different things on different models. The call's `prefill_parts` says what your text became.

| Profile | A plain prefill such as `Sure,` | To prefill the reasoning instead |
|---|---|---|
| SmolLM2, OLMo 3 Instruct, Llama 3.1, every text-mode profile | Starts the reply. | No reasoning format. |
| Gemma 4 (the four `gemma-4-e4b` profiles) | Starts the answer. With thinking on, the model then writes no reasoning. | Start with `<|channel>thought` and a line break. |
| Qwen3, thinking off (`qwen3-8b`, `qwen3-8b-llamacpp`) | Starts the answer, after the empty think block the template writes. | Thinking is off. |
| Qwen3, thinking on (`qwen3-8b-think`, `qwen3-8b-think-llamacpp`) | Starts the answer, and the model skips its reasoning. | Start with `<think>` and a line break. |
| OLMo 3 Think (`olmo-3-7b-think`, `olmo-3-7b-think-llamacpp`) | Starts the reasoning: the template has opened the think block. | It already does. End the reasoning with `</think>` to prefill the answer. |
| gpt-oss-20b | Isn't placed: a reply starts with a channel header, so the call fails its `prefill_placed` check and the text shows in neither part. | Start with `<|channel|>analysis<|message|>`. For the answer, start with `<|channel|>final<|message|>`. |

A marker you type, such as `<|channel|>`, or `<think>` on Qwen3, is one token that the model reads as a marker, so the call is flagged `special_tokens_in_content`. That's expected here. On OLMo 3 Think, `<think>` and `</think>` are plain text, so they aren't flagged. On OLMo 3 Think and Qwen3, the line breaks right after `</think>` belong to that marker, so an answer you write that starts with a line break, in a prefill or with `/continue`, shows it in the marker, not the answer.

**llama-server's own prefill sends another prompt on a reasoning model.** A request whose last message is the assistant's makes llama-server continue it. For a model whose reasoning markers it knows, llama-server writes the think block itself, so on Qwen3 with thinking on, `Sure` goes after an empty think block, and the model is told it has finished reasoning. Transformers' option renders the prefill through the template as a past reply, which on Qwen3 also adds the empty block, and on OLMo 3 Think leaves out the `<think>` the template opens. Clarity puts your text where the template stopped, so the model gets what it would have had if it had written the text itself ([why](design.md#the-prompt)).

### When the first character joins the prompt

The prompt is tokenized as one text, so a prefill's first characters can join the template's last token into a single token. The model then starts from a token it would never have seen there, and the reply can differ from one where the model wrote the same text. The call's `message_spans` marks it: the span before the prefill has `edge_token: "end"`.

Which characters join depends on the tokenizer, and often on the word. On the shipped profiles:
- Gemma 4, Llama 3.1, OLMo 3 Instruct and Qwen3, whose templates end with a line break: a prefill that starts with a line break.
- SmolLM2 in chat mode: a prefill that starts with two whitespace characters, such as a blank line or two spaces, or that is one line break or one space and nothing else. One line break before a word doesn't join.
- OLMo 3 Think, whose prompt ends with `<think>`: a line break, most punctuation, and some words. `Sure` joins and `sure` doesn't.
- gpt-oss-20b, whose prompt ends with `assistant`: some words, such as `sure`.
- Text mode, after `Assistant:`: some punctuation everywhere, and on Llama 3.1 and OLMo 3 also a line break and some words.

A prefill that starts with one space and then a word or punctuation joins on none of them. To keep the prompt's last token as the model would see it, start with a character that doesn't join, and check `edge_token` in the record.

## Continue a text with a base model

A base model has no chat tuning, so it does best continuing a document, though OLMo 3's and Qwen3's pretraining includes some instruction-style text. A profile in continuation mode sends it the document and nothing else: your text and the model's, with nothing between them ([A continuation-mode prompt](reference.md#a-continuation-mode-prompt)).

1. Start a chat with a base profile, such as `olmo-3-7b-base` or `qwen3-8b-base`.
2. Type the start of a text, such as `Once upon a time`, and send it. The model writes on from it.
3. Send nothing to have the model go on from where it stopped, or type more to add to the document first. In the terminal, a bare Enter sends nothing; on the page, **Send** with an empty box does.

A few things change what the model gets:
- **A space at the end.** The shipped base models' tokenizers put the space before a word in that word's token. A text that ends with a space ends in a token that is only the space: `Once upon a time ` ends in the tokens for ` time` and ` `. The model's next word then starts without one. End your text without the space unless you mean it.
- **An empty first send.** Of the shipped base models, only Llama 3.1's tokenizer adds a BOS token. On the others, a first send with no text has nothing to send, so Clarity refuses it.
- **Where a reply ends.** A base model has no turn to end, so a reply runs until `max_tokens` (256 in the OLMo 3 and Qwen3 base profiles), one of the model's end tokens, or a stop string you set with `stop`. The two backends' end tokens can differ: llama.cpp also ends on chat tokens it finds by name, such as `<|im_end|>`, and Transformers only on the ones the model's files give. So on OLMo 3 and Qwen3 base, the same document can stop sooner on llama.cpp. [The `server_start` record](reference.md#the-server_start-record) lists each backend's end tokens.

To send a base model a `User:`/`Assistant:` transcript instead, copy its profile to `local/profiles/` under a new name, set `mode = "text"`, and add `user_name = "User"` and `assistant_name = "Assistant"` ([A text-mode prompt](reference.md#a-text-mode-prompt)).

## See a reply's token probabilities

Record how likely the model found each token of a reply. It works on llama.cpp and Transformers profiles.

In the terminal:
1. Type `/set logprobs 5`. For each token of the next replies, Clarity records the probability the model gave it and its five likeliest alternatives.
2. Send a message.
3. Type `/probs`. It summarizes the current reply: the ten tokens the model thought least likely, in reply order, each with the model's likeliest other tokens.
4. Type `/set logprobs 0` to turn it off.

On the page:
1. Open **Settings** and set `logprobs` to 5 under Probabilities.
2. Send a message.
3. Open **Details** under the reply, then open **Probabilities**. The reply is shaded token by token, and picking a token shows its chance and the likeliest others.

The probabilities are the model's own, from its raw scores before any sampler: a token picked at temperature 1.2 shows the probability the model gave it, not the reshaped one. Every number is in the call's `logprobs` field in the log, and `/probs` with `--json` returns all of them.

## Resume a conversation

1. List your conversations with `clarity chats`.
2. Pass one's ID, the log file's name, to continue it:

   ```
   uv run clarity chat --resume ID
   ```

   A path to its log file works too. In a chat, `/resume ID` does the same, by ID only.

The conversation continues where it left off, with its profile, settings, `/set` values and context size as they were logged, and new records go to the same log. Clarity lists what differs today, such as an edited profile file or a new llama.cpp build. It also checks that the current reply's prompt still renders to the same token IDs. `/history` shows the conversation so far.

To pick up today's profile instead, start a new conversation with `/new`.

## Label replies with your own labels

A label set is a named list of labels, each with a one-line definition, so a mark means what you decided it means before you started.

1. Write your sets in `local/labels.toml`, one table per set:

   ```toml
   [weather]
   sunny = "No cloud in the sky."
   cloudy = "Some cloud, and no rain."
   ```

   Clarity only reads this file; [Label sets](reference.md#label-sets) has its rules.
2. Add `label_set = "weather"` to a profile, or type `/set label_set weather` in a chat. `/settings` shows the set in force and its labels.
3. Mark a reply. In the terminal, `/mark sunny` marks the current reply. On the page, open the bookmark beside a reply: each label is a button with its definition beside it. Press one to mark the reply, and press it again to take the mark back.

**Another label…** marks a reply with a label outside the set, as `/mark LABEL` does; it doesn't add the label to the set. In the terminal, such a mark is made with a line saying it isn't in the set. On the page, it shows as a mark with no button pressed.

To mark a reply later, use [`clarity mark`](#label-replies-after-the-fact). It checks the label against the set in force at the end of that call's conversation, as the log has it, not today's file.

The chat logs the set's labels and definitions when it starts and at each `/set label_set`. A notebook export's `marks` lists each reply's labels. To see which set each mark was made under, read the log. The set in force is the latest `conversation` or `settings` record of that conversation with a `label_set`:

```python
import json

in_force = {}  # each conversation's label set, as of the line read
for line in open("logs/CONVERSATION_ID.jsonl", encoding="utf-8"):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:  # a line cut off mid-write (see the torn_line record)
        continue
    if record["type"] in ("conversation", "settings") and "label_set" in record:
        in_force[record["conversation_id"]] = record["label_set"]
    elif record["type"] == "mark":
        print(record["call_id"], record["label"], in_force.get(record["conversation_id"]))
```

## Attach a document

In a chat-mode profile, `/attach notes.md` puts the file's text at the start of your next message, after the profile's framing line if it sets one. It stays in the chat like a long paste: later replies see it, and the log keeps its text. Clarity reads PDFs, HTML, and UTF-8 text such as Markdown or code ([what it reads](reference.md#what-clarity-reads-from-a-file)).

`/attach notes.md check` counts the file without attaching it: what the whole takes, what it leaves for your message, and where it would fit.
- If the whole doesn't fit, the refusal names the largest start it found that still leaves at least `max_tokens` for your message. It gives it as a command to copy, such as `/attach notes.md lines 1-19`.
- Attach part of a file with `pages A-B` for a PDF or `lines A-B` for anything else. Only the pages or lines you choose are sent, after a line that says they're an excerpt unless the profile sets no marker.
- Pages are counted from the file's first page, not the numbers printed on them.
- A range with no text in it is refused.
- A new chat (`/new`) has more room, and a lower `max_tokens` leaves more for the document. Clarity never trims a document to make it fit.

To attach a file in the terminal:
1. Check that it fits: `/attach notes.md check`.
2. Attach it whole with `/attach notes.md`, or attach part of it with a range, such as `/attach notes.md lines 1-19`.
3. Send your message.

A line before each prompt lists what's waiting. `/detach` removes one. `clarity chat --attach FILE` attaches a file once the model is ready.

In the web interface, the paperclip beside the message box opens your computer's file picker. Choose a file, and a sheet opens:
1. Read the numbers. The sheet shows the same numbers as `check`.
2. Check the text. **Show extracted text** shows the start and end of what will go in. For a PDF or a web page it's open from the start, since it's the first check that the text came out as you expect.
3. Choose **Attach whole**, **Attach part of it**, or **New chat with this document** when only an empty chat has room. A file that doesn't fit opens **Attach part of it** on the part that still leaves room for your message, and the range boxes take any other.
4. Press the button beside **Cancel**: **Add to message**, or **Start new chat** for a new chat.

A PDF can hold text a viewer doesn't show, so the whole is in **Details** after you send, and in `/attach FILE check`'s result with `--json`. The attachments waiting for your message show as chips above the box; × removes one. Your sent message lists each one with what it cost when attached.

**Edit** keeps a message's attachments, each as a chip whose × leaves it out of the edited message (`/edit --drop N` in the terminal). In **Details**, the framing line and documents Clarity put in your message have a highlight of their own. **Attachments** lists each one with where its block sits in the prompt's tokens.

The framing line comes from the profile, and by default there is none. To add one, set `framing` in the profile's `[documents]` table, for example `framing = "Reference material: use it to understand the conversation."`. `excerpt_marker` sets the excerpt's line the same way ([profile keys](reference.md#profile-keys)).

## Search your documents

Give Clarity a document once, and a chat can search it with every message you send. Search by meaning, the default, needs bge-m3, a second local model. Fetch it once: `uv run clarity fetch bge-m3`.

1. Add the document to your library:

   ```
   uv run clarity document add glossary.md
   ```

2. In a chat, `/search glossary` searches it from your next message. Or set `search = ["glossary"]` under `[documents]` in a chat-mode profile to search it from the start.
3. Send a message. Clarity finds the parts of the document closest in meaning to what you typed, with bge-m3. The first search of a document prepares it, and says so. Later ones reuse that.
4. Optionally, type `/try TEXT` to see what a message would find, with no model call. When nothing reaches the minimum, it shows how close the best part came.

`clarity document add` reads the file the way `/attach` reads one, then writes `local/documents/glossary/`: a copy of the file, its text as `text.md`, its parts and a manifest. Each part is a paragraph or a few, up to 250 words, titled by the Markdown heading above it. `clarity document list` lists your documents. Adding a file under a name that's taken replaces that document, and Clarity says so before and after.

Search adds parts to your message by four rules:
- The best 8 parts go in. A meaning search takes only parts at or above the minimum similarity: 0.5 by default, or `min_similarity` in the profile.
- They go best first. Parts that tie go by document name and number.
- They go until the next one would pass the budget: 1,500 tokens by default, or `budget` in the profile.
- A part already in the chat isn't added again.

After each reply, a line under the status line says what search added, and `/history` shows what each message found. The parts are logged with the message, so a regeneration sends them again without searching, and replay sends them exactly.

To search by words instead, set `search_method = "words"` under `[documents]` in your own profile and start a new chat. Each message is then searched with the words you typed, ranked by SQLite FTS5's `bm25` ([Word search](reference.md#word-search)). A chat you resume keeps the method it searched with.

On the page:
1. Press the paperclip beside the message box and choose the file.
2. Choose **Search it**, beside **Attach whole**.
3. Check its **Name** box. It holds the name the copy gets, filled in from the file's. A document that already has the name in the box is replaced, as the sheet says, so change the name to keep both documents.
4. Press the **Search it** button beside **Cancel**. It adds the file to your documents and searches it in this chat from your next message.
5. To change what the chat searches, open **Searching** beside **Settings**. It lists what the chat searches, ticked, with the rest of your library. Tick or untick a document to change the list.

The sheet says how parts are chosen: by meaning, with the minimum similarity, or by words. **Search it** warns when the chat searches by meaning and bge-m3 isn't fetched. To see the whole library and where it's kept, or to try a search without sending, use `/documents` and `/try` in a terminal chat.

A reply to a searched message opens with **From documents**: how many parts search added and their tokens. Press it for each part's rank and its similarity. For a search by words, it shows the words each part matched, what was left out and why, and the words searched and ignored.

**Show in Details** opens the reply's Documents section, with each part's tokens and where it sits in the prompt. For a meaning search, **Details** names the model and the minimum, and what was left out. When no part reaches the minimum, **From documents** and **Details** say so. Regenerating reuses the parts found when you sent the message.

If **Send** is refused, the box says why. For a document, it offers **Stop searching it**. For the chat, the refusal names one of these causes:
- Meaning search's model, bge-m3, isn't fetched.
- The embedder failed.
- A message is too long for meaning search.

Once each is fixed, send again.

### Change a document

1. Edit your own file. For example, add `## ` headings to give the document's parts titles, or take out text that shouldn't be searched.
2. Add it again under the same name: `clarity document add FILE --name glossary` (in a chat, `/documents add PATH glossary`). It replaces the document.

Editing the copy in `local/documents/` changes nothing. If its `parts.jsonl` isn't the one Clarity built, a chat that searches it refuses to send until you add the file again.

### Compare meaning and words

To see which finds better parts for your documents:
1. Make two profiles that differ only in `search_method`, both searching the same documents.
2. Run a blind test with both ([Run and rate a blind test](#run-and-rate-a-blind-test)).

Each searches by its own method; the run says when they got different parts.

### Compare placements

`placement = "start"` (the default) puts the parts before your message, and `placement = "end"` after it. To see which a model answers better from:
1. Make two profiles that differ only in `placement`, both searching the same documents.
2. Run a blind test ([Run and rate a blind test](#run-and-rate-a-blind-test)):

   ```
   uv run clarity run --openings questions.txt --profiles parts-first parts-last
   ```

Each opening is searched once for each profile, and every seed gets those parts. The run says when two profiles got different parts for an opening, and what differs between them.

## Compare two setups

1. Make two profiles that differ in one key, and keep everything else the same. Settings you don't set come from `defaults.toml` for both, so the only difference is the one you made.
2. Compare them over several openings or seeds with a [blind test](#run-and-rate-a-blind-test). A fixed seed makes a reply replayable, not representative: at temperature 0.6, another seed gives another reply.

To try a value without writing a profile, use `/set` in a chat, for example `/set temperature 0.9`. The change lasts for that conversation, and each call logs it with origin `chat`. `/set temperature` with no value goes back to the profile's. For a comparison you'll report, put the value in a profile so it's written down.

To see what a chat template contributes, compare a text profile with a chat profile on the same instruct model. `olmo-3-7b-instruct-text` sends OLMo 3 Instruct a plain document; `olmo-3-7b-chat` sends it the same conversation through its chat template.

## Run and rate a blind test

1. Write the openings to a text file, separated by lines that are exactly `---`. Each opening is stripped of surrounding whitespace, except for a continuation-mode profile, which gets it as written, less the line break that ends the file.
2. Run every profile on every opening:

   ```
   uv run clarity run --openings openings.txt --profiles A B C
   ```

   Add `--seeds 3` for three replies per opening and profile, with seeds 42, 43 and 44. The run's seeds replace the profiles' seeds, so two runs with the same profiles are comparable.

3. Give raters `runs/RUN_ID/blind.md`. Each reply has empty `Rating:` and `Note:` lines.
4. After rating, open `key.json`. It says which profile and seed each label came from. Each label's call ID, under `openings[].labels.<label>.call_id`, is what you pass to [`clarity mark`](#label-replies-after-the-fact) or [`clarity replay`](#replay-a-call).

Before any model loads, Clarity checks every profile and renders every opening. It stops in any of these cases:
- The profiles' `max_tokens` differ, since reply length would give a setup away.
- A profile is listed twice.
- An opening doesn't fit the context.

During the run, any error or failed check stops it, and no `blind.md` is written.

Each call is its own conversation. Profiles are read once, at the start, so editing one during a run changes nothing. `blind.md` strips the whitespace around each reply; `calls.jsonl` keeps replies exactly as generated.

## Label replies after the fact

`/mark` and `/note` label the current reply during a chat. To label any logged reply later, for example while reading a blind run's results, use:

```
uv run clarity mark runs/RUN_ID/calls.jsonl CALL_ID landed
uv run clarity note runs/RUN_ID/calls.jsonl CALL_ID "Drifts off topic after the first line."
```

These append to the log, with `origin` `review` (in-chat ones say `live`), and start no server. A failed call has no reply, so it can't be marked.

Marks and notes work like this:
- A mark without a label is `interesting`.
- To take a mark back, use `/unmark` in a chat or `clarity mark --remove LOG CALL_ID [LABEL]`. Name the label if the reply has marks with different labels.
- A reply has one note: a new note replaces the old one, and Clarity says so. Notes from before v0.2.0 have no ID, so they all stay.
- Nothing is deleted. The log keeps every mark and note, and records each removal and replacement.

## Browse a run in Inspect's viewer

[Inspect](https://inspect.aisi.org.uk/)'s viewer lists a run's replies and puts every profile's reply to one opening side by side. It can also add a score later ([Score a run in Inspect](#score-a-run-in-inspect)). Clarity writes the logs; Inspect only reads them.

1. Install the extra: `uv sync --extra inspect`. Add `--extra hf` if you use the Transformers backend, since `uv sync` removes extras you don't name.
2. Run the profiles and mark replies, as in [Run and rate a blind test](#run-and-rate-a-blind-test) and [Label replies after the fact](#label-replies-after-the-fact).
3. Export the run:

   ```
   uv run clarity export runs/RUN_ID --format inspect
   ```

   It writes one log per profile, `runs/RUN_ID/inspect/1-A.eval`, `2-B.eval` and so on (one per profile and strength for a run with `--scales`), readable only by you on Linux and macOS. A run that stopped early isn't exported. Exporting again replaces the files, so mark first and export last. What goes where is in [Export for Inspect](reference.md#export-for-inspect).

4. Open the viewer:

   ```
   uv run inspect view --log-dir runs/RUN_ID/inspect
   ```

   It doesn't open a browser: open the address it prints. A second `inspect view` on the same port stops the first, so view a run and a chat one at a time, or give one of them `--port`.

5. Choose **Samples**, at the top right beside **Tasks** and **Folders**, for one grid of every log's replies.
6. Sort by **Id**, so each opening's replies from every profile sit together.
7. Open a row to read its reply. The grid has no column for the reply itself.

In the grid, each opening is a sample, numbered as in `key.json`, and each seed an epoch of it. **Model** is at the row's left and **MARK** is the last column. **Input** is the opening as the model got it, so a profile that searches documents shows the parts search added there too. MARK is the reply's labels, or "unmarked".

A log's own Samples list shows the reply as **Answer**, one profile at a time, and can filter on MARK. With 10 or more distinct values, the list stops offering MARK's values and stops sorting on it.

What a sample shows:
- The text as written, not as Markdown, as on Clarity's page. The logs ask the viewer for that. On a sample's Messages tab, leading spaces, a line starting with `* ` and tags like `<think>` show as they are. A hidden character, like a zero-width space, shows as a marker such as ⟨U+200B⟩.
- The reply on one line, as the **Answer** above the tabs
- For a call with no system message of its own, the text its chat template wrote of its own before the first message, as a system message. Examples are the system message OLMo 3's template adds when a profile has none, and Llama 3.1's system header with its dates.
- The messages without the role markers and BOS the template adds. `prompt_text` has them.
- The record, as the sample's metadata: `prompt_text`, `prompt_ids` and `output_text`, with every setting and the facts replay compares
- Each message's own metadata, its span of the prompt as logged. It shows folded on the user's message but not on the system message. `read_eval_log` reads it on both.

Each log also says who made its calls:
- Its model is `clarity/PROFILE`.
- Its tags, `clarity` and `not-run-by-inspect`, show in the log's header and on its Task tab, not in the grid.
- Its Info tab shows `inspect_note`, which says Clarity made the calls. Below it, Clarity's export header is folded under `clarity`: click ▸ to open it.

To make a call again, use [`clarity replay`](#replay-a-call).

To read the replies side by side in a terminal instead, run this with `uv run python`:

```python
from pathlib import Path

from inspect_ai.log import read_eval_log

replies = {}
for path in sorted(Path("runs/RUN_ID/inspect").glob("*.eval")):
    log = read_eval_log(str(path))
    for sample in log.samples or []:
        mark = sample.scores["mark"].value if sample.scores else ""
        replies.setdefault((sample.id, sample.epoch), []).append(
            (path.name, mark, sample.metadata["output_text"])
        )
for (opening, epoch), rows in sorted(replies.items()):
    print(f"Opening {opening}, epoch {epoch}")
    for name, mark, text in rows:
        print(f"  {name} [{mark}]: {text!r}")
```

To browse a chat instead, export it with `/export inspect` in the chat, or with `uv run clarity export ID --format inspect` afterwards, ID as `clarity chats` lists it. Either writes the conversation as `logs/exports/ID.eval`. Open it with `uv run inspect view --log-dir logs/exports`. Each reply is its own sample, named by the message it answers and its place among that message's replies. Sort by **Id** to keep a message's regenerated replies together.

**What Inspect keeps.** On macOS, `inspect view` leaves an empty trace file in `~/Library/Application Support/inspect_ai/traces/` and a pid file in `view/ports/`. `inspect score` leaves a trace file in `traces/` that names the log files it read and wrote. With `inspect-ai` 0.3.291, none holds reply text.

## Score a run in Inspect

`inspect score` adds a score beside `mark` and keeps it. You need a run exported for Inspect ([Browse a run in Inspect's viewer](#browse-a-run-in-inspects-viewer)).

1. Write a scorer. A scorer is a Python file. Its inner function needs a return annotation (`-> Score`), or `inspect score` refuses it:

   ```python
   from inspect_ai.scorer import Score, Target, accuracy, scorer
   from inspect_ai.solver import TaskState


   @scorer(metrics=[accuracy()])
   def mentions_blue():
       async def score(state: TaskState, target: Target) -> Score:
           return Score(value=1 if "blue" in state.output.completion.lower() else 0)

       return score
   ```


2. Save it as `blue.py`.
3. Score a copy outside `inspect/`, so the viewer and the terminal loop in the guide above don't show A's replies twice:

   ```
   uv run inspect score runs/RUN_ID/inspect/1-A.eval --scorer blue.py@mentions_blue --model none --action append --output-file runs/RUN_ID/1-A-scored.eval
   ```

4. Make the copy readable only by you:

   ```
   chmod 600 runs/RUN_ID/1-A-scored.eval
   ```

These points apply to `inspect score`:
- `--model none` is for a scorer that calls no model. A model-graded scorer needs a real model, passed with `--model` or in the scorer's own `model=`.
- `--action append` keeps `mark`.
- Inspect writes the scored copy, which holds the whole conversation, with your default file permissions: readable by others under the usual umask. That's why step 4 runs `chmod 600` on it.
- A new export of the run replaces `1-A.eval` but leaves the scored copy as it was, so score again after exporting again.
- If the scored copy exists, `inspect score` asks whether to overwrite it. Add `--overwrite` to say yes.
- It makes a `logs/` folder where you run it, if there isn't one, and leaves `blue.py`'s `__pycache__/` there. In Clarity's folder, `logs/` is your chats folder, and Inspect writes nothing in it.

## Make a steering vector

A vector is one way to change how a model replies, and often not the best one. Treat a vector as something to test: [Making a vector](design.md#making-a-vector) gives the studies.

`clarity vector make` makes a vector from a file of pairs of prompts. In each pair, the two sides differ only in the behaviour, in the system message, the message or the reply's opening. The positive side asks for the behaviour you want more of, and the negative side for its opposite. Clarity makes the vector as the average difference between the two sides.

You need the `hf` extra and a Transformers chat profile of the model you'll steer. For Gemma 4 E4B, see the end of this guide.

1. Write the pairs file. Describe the behaviour you want to a coding agent or a chat app, and give it `docs/pairs-prompt.md`, a prompt that writes a file in the form `make` reads. Or write one yourself: [The pairs file](reference.md#the-pairs-file) has both forms, with an example of each. In the crossed form, only the system message differs between the two sides. In the plain list, each pair is written whole, and its sides can differ in the system message, the message or the reply's opening.
2. Read the file before you make. The vector carries every way the two sides differ in the same direction across pairs, so a word on one side of every pair becomes part of it. Check that each system pair differs only in the behaviour, and not also in length, topic or tone you didn't mean.
3. Make the vector with a Transformers chat profile of the model you'll steer:

   ```
   uv run clarity vector make local/pairs/brief.toml --profile NAME
   ```

   It writes `local/vectors/brief-NAME.gguf` and its record, then prints a readout.
4. Read the readout. It shows the first pair exactly as the model read it, so you can check the chat template and the system message. Then, for each block, it gives three numbers: the activation size, the gap and the agreement ([what each means](reference.md#what-make-writes-and-prints)). Agreement is a hint, not a guarantee.
5. Paste the lines the readout ends with into a profile of your own of the same model in `local/profiles/`, on either backend. To use a shipped profile, copy it there first ([Write a profile](#write-a-profile)). Add `steering_scale = 1.0` to its `[settings]`. The vector's length at each block is the gap in the readout, so its scale isn't a repeng vector's ([why](reference.md#making-a-vector)). The lines steer one block, the middle one. Steering more blocks adds a push at each one, and later blocks read the sum. How much that changes a reply hasn't been measured: widen layers a block at a time and compare.
6. Compare steered and unsteered replies, as in [Steer a chat with a vector](#steer-a-chat-with-a-vector), step 7: `/set steering_scale 0`, then `/regen same` and `/compare`. Try a few values and compare.

To make one for Gemma 4 E4B:
1. Install the `hf` extra (`uv sync --extra hf`) and fetch `gemma-4-e4b-official`, Google's own weights: a 16.0 GB download. On a Mac, `uv run --group setup clarity setup --steering` does both. Clarity loads its text model only, which in one test took 14.93 GB of GPU memory on a Mac.
2. Make with the shipped profile `gemma-4-e4b-official`: `gemma-4-e4b`'s prompt and settings, on MPS. These weights have no GGUF, so only the Transformers backend runs them. The readout's lines then say a Transformers profile.
3. To steer Gemma on llama.cpp, paste the lines into a profile of `gemma-4-e4b`, the Q4_0 file a setup install runs. The vector's check passes on it. How alike the two files follow a vector is in [One click](design.md#one-click).

## Steer a model in one click

`/steer` drafts pairs with a local model, makes a vector from them and opens a steered chat, in one command. Read [Make a steering vector](#make-a-steering-vector) first: a vector is often not the best way to change replies, and the pairs decide what it carries.

You need the `hf` extra and the maker's weights. The maker is an unsteered Transformers chat profile that reads the same prompt as the profile you steer; one click finds it by the prompt. To steer `gemma-4-e4b`, Clarity makes the vector with `gemma-4-e4b-official`, Google's own weights, a 16.0 GB download. `uv run --group setup clarity setup --steering` does both, after asking once with the sizes. If something is missing, `/steer` says so before it starts, with the commands to run.

This table lists the shipped makers. Each needs its model's weights fetched.

| Profile you steer | Maker |
|---|---|
| `gemma-4-e4b` | `gemma-4-e4b-official` |
| `gemma-4-e4b-think` | `gemma-4-e4b-official-think` |
| the OLMo 3 profiles | `olmo-3-7b-chat-transformers` and `olmo-3-7b-chat-blank-transformers` |
| `llama-3.1-8b-chat` | `llama-3.1-8b-chat-transformers` |
| `qwen3-8b-llamacpp` | `qwen3-8b` |
| `qwen3-8b-think-llamacpp` | `qwen3-8b-think` |
| `olmo-3-7b-think-llamacpp` | `olmo-3-7b-think` |

If an untracked profile of your own reads the same prompt as a shipped maker, one click names both and asks you to move yours. To steer a profile with its own system prompt, copy `gemma-4-e4b-official`'s profile into `local/profiles/` under a new name, set its `system`, and steer the copy: an unsteered Transformers profile is its own maker.

In the terminal:
1. In a chat, name the pairs, the drafter and the profile to steer, and describe the behaviour on the lines after the first (Alt+Enter starts a new line):

   ```
   /steer brief gemma-4-e4b gemma-4-e4b
   Short, plain replies: a sentence or two, no lists.
   ```

   The drafter, here `gemma-4-e4b`, can be any chat-mode profile whose `max_tokens` leaves room for the whole pairs file. A drafter whose replies are capped short, such as `smol-chat` at 128 tokens, can't write a whole file. Which drafters have been tested is in [One click](design.md#one-click).
2. Clarity drafts in a new chat and checks the reply as a pairs file. It saves it as `local/pairs/brief.toml`, makes `local/vectors/brief-gemma-4-e4b-official.gguf`, writes `local/profiles/brief-gemma-4-e4b.toml` and opens a chat on it. Each step prints a line. It never replaces a file: a name already in use is refused before the draft.
3. If the draft fails the check, nothing is saved and the draft chat stays open, so you can read why. Regenerate the reply, then send `/steer brief gemma-4-e4b` to go on from it. The same command goes on from `local/pairs/brief.toml` when that file exists, such as after a make you stopped, or with a pairs file you wrote.
4. Read the pairs file and the readout. `/steer` doesn't print the readout: its numbers are under `readout` in the vector's record, here `local/vectors/brief-gemma-4-e4b-official.json`. [Make a steering vector](#make-a-steering-vector) says what they mean. The steered profile steers the middle block at `steering_scale = 1.0`. Compare with unsteered replies as in [Steer a chat with a vector](#steer-a-chat-with-a-vector), step 7.

On the page:
1. Open the **Clarity** menu and choose **Steer a model**.
2. Describe the behaviour in the box at the top.
3. Optionally, use **Draft with** to pick another drafter, and **Change** to pick another name or profile to steer.
4. Press **Steer**. While it runs, the page lists the steps and shows the draft as it's written. **Stop** stops the draft with nothing saved, or the make with the pairs saved.
5. If the draft fails the check, press **Draft again** to write the reply again and go on from it. To fix the draft yourself, press **Back to the chat** to see it, and copy it into **Write or edit pairs yourself**. Then save it and use **Make** under it. In the terminal, `/steer NAME TARGET` goes on from the saved file to the steered chat.
6. After a stopped make, **Make the vector and open the chat** goes on from the saved pairs.

When it's done, the page returns to the steered chat with a notice; **Read the pairs** opens the file.

The page's defaults:
- Clarity drafts with `gemma-4-e4b` when it's listed.
- It steers `gemma-4-e4b-official` where torch is installed and those weights are no larger than Metal's recommended maximum for this Mac's GPU, fetched or not. Elsewhere it steers `gemma-4-e4b` ([why](design.md#one-click)).
- It names the pairs from the description's first words, adding `-2` when that name is used.

The line under **Steer** says the files it writes and, with a chat open, that it ends that chat, which stays in Chats. If something is missing, a list says what and gives the commands to run, and **Steer** waits.

The steered profile's strength is 1.0. Useful strengths are a narrow band: in one test on Gemma, strength 2 already broke some replies into fragments.

When the target is `gemma-4-e4b`, the vector is made on the official weights and added to the Q4_0 file that profile runs. A line under each steered reply says the vector was made on `gemma-4-e4b-official`, not on this model's weights. One test looked at the first token only, and there the two followed a vector alike ([the test](design.md#one-click)). Compare replies to see how it does. To steer the official weights instead, name `gemma-4-e4b-official` as the target: it holds about 15 GB on the GPU for the whole chat.

## Write pairs on the page

In the web interface, you can write a pairs file, or edit one in `local/pairs/`, without leaving the page. What a file holds is in [The pairs file](reference.md#the-pairs-file).

1. Open the **Clarity** menu and choose **Steer a model**. It opens in the chat's place, and **Back** or Escape returns to the chat.
2. Open **Write or edit pairs yourself**. To edit a file, choose it under **Open**: its name and text fill the boxes exactly as saved.
3. Type a name (letters, digits, `-` and `_`) and the pairs. If a file of that name exists, the page says that **Save** replaces it.
4. Choose **Save**. Clarity writes `local/pairs/NAME.toml` exactly as typed and says whether it replaced a file.

   It saves a text that isn't a pairs file too. The line under **Save** then says what's wrong, as `/pairs NAME` does in the terminal.
5. Under **What the model reads**, choose a profile. Each row is one pair: open it to read its two prompts exactly as that profile sends them to the model, with the token count of each. Check that the two sides differ only in the behaviour you want.
6. Choose **Make**. The line above it says the vector it writes and the model it reads with. With a chat open, the make ends that chat, since Clarity keeps one model loaded. The chat stays in Chats. The page counts the prompts as the model reads them, and **Stop** writes nothing.
7. When it's made, read the readout ([Making a vector](reference.md#making-a-vector) says what it means). Then **Copy** the lines to add and paste them into a profile in `local/profiles/`. Choose that profile in the picker to start a steered chat.

**What the model reads** shows the saved file, so save to see a change there. Making a vector reads the model on the Transformers backend, so only chat profiles on it are listed; [Use the Transformers backend](#use-the-transformers-backend) says how to add one.

Until you save, the page shows **Not saved**. **Discard changes** goes back to the saved file, and **Open** waits until you save or discard. Unsaved text stays while the page is open, even if you go back to the chat, but a reload loses it.

**Make** shows once the saved file passes its check. It waits, and says why, until the text is saved and a profile is chosen, and while that profile has a problem. It also waits if the vector exists: a profile may pin it by its sha256, so Clarity never replaces it. Rename the pairs file to make another. In the terminal, `/vector make NAME PROFILE` does the same ([Make a steering vector](#make-a-steering-vector)).

## Steer a chat with a vector

A steering vector nudges a model's replies in a direction, such as calm rather than hurried, by adding a fixed vector to the output of some of its blocks. Clarity applies a vector it made ([Make a steering vector](#make-a-steering-vector)) or one made by another tool. Steering runs on both backends, on Gemma 4, OLMo 3, Qwen3 and Llama-architecture models such as SmolLM2 and Llama 3.1.

1. Make a vector with `clarity vector make` ([Make a steering vector](#make-a-steering-vector)), which writes it to `local/vectors/` and prints the lines for steps 4 and 5. Then go on at step 6. Or make one elsewhere: [repeng](https://github.com/vgel/repeng) trains one from pairs of contrasting prompts and writes a file in llama.cpp's control-vector layout, which Clarity reads. repeng's own docs call its export work in progress. Install repeng from git in a separate environment: its PyPI release needs numpy below 2, which Clarity's dependencies don't allow. `tests/fixtures/steering/README.md` has a script that makes a small one for SmolLM2.
2. With repeng, leave the model's last block out (pass `hidden_layers` that stop before it). repeng includes it by default. But it reads that block's output after the model's final normalization (Transformers' last `hidden_states` entry), and that isn't what the vector gets added to.
3. Copy the file into your project, for example to `local/vectors/calm.gguf`.
4. Add a `[steering]` table to a profile of your own in `local/profiles/`, on either backend (to steer a shipped profile, copy it there first: [Write a profile](#write-a-profile)). Set `steering_scale` (`4.0` here is for a repeng vector):

   ```toml
   [steering]
   file = "local/vectors/calm.gguf"

   [settings]
   steering_scale = 4.0
   ```

5. Start a chat with it. Clarity refuses the first time, because the vector isn't pinned yet, and gives the line to add to `[steering]`: `sha256 = "…"`. Add it. From then on, a changed file is refused by a new chat, a resumed one and a replay.
6. Chat. The status line after each reply ends with the scale, such as `steered ×4.0`, and `/settings` shows the vector's file, hash and blocks.
7. Compare with an unsteered reply. Type `/set steering_scale 0`, then `/regen same`: it makes the message's replies again with their seeds, unsteered, each a branch next to its steered one. `/compare` then groups the replies by scale and shows where each pair with the same seed parts ([Compare replies](#compare-replies)). `/set steering_scale` with no value steers again at the profile's scale.
8. Try other scales. A negative scale steers the other way. No scale is recommended: it depends on the model and the vector, so try small values and compare.

A vector Clarity makes isn't scaled like a repeng vector, so the same scale is a different push ([how they compare](reference.md#making-a-vector)).

On llama.cpp, each new strength starts the model again, since llama-server reads the vector when it starts. The chat keeps its turns, and the new strength is the chat's once the start works.

To steer only some of the vector's blocks, add `layers = [10, 11]` to the table. Block 0 can't be steered ([why](reference.md#steering-vectors)).

Each steered reply logs its steering and replays steered ([Log records](reference.md#log-records)). `/replay` in a chat on llama.cpp runs a call only at the steering its model runs, and says which strength to set if that's the difference.

To apply the same steering in a notebook, use `clarity_chat.steering` on a Transformers model before recomputing or reading activations:

```python
from pathlib import Path

from clarity_chat.recompute import check
from clarity_chat.steering import applied, load

vector = load(Path("local/vectors/calm.gguf"), "SHA256")
with applied(model, vector, 4.0):
    print(check("logs/exports/ID.jsonl", model, repo="ORG/NAME", revision="COMMIT"))
```

### Find a strength

`/sweep steering_scale` answers your last message again at 0, half the strength, the strength and 1.5 times it, with the same seeds. Then it goes back to the strength and the reply you started from.

1. Type `/sweep steering_scale`, or give the values to try, such as `/sweep steering_scale 0 2 4`.
2. Type `/compare`. It groups the replies by strength and shows where each pair with the same seed parts.

On llama.cpp the model starts again for each new strength and once to come back, and the sweep says how many starts before the first.

On the page, **Try strengths**, under **Strength** in **Settings**, does the same and opens Compare. There, **Use V in this chat** sets a strength, and **Add a seed** tries the same strengths at a new seed.

Each reply it made replays like any other. On llama.cpp, `/replay` in a chat works as in [Steer a chat with a vector](#steer-a-chat-with-a-vector).

### Keep a strength

1. Set the strength in the chat, such as `/set steering_scale 2`.
2. Type `/keep steering_scale`. It shows the one line of the chat's profile that changes and asks before it writes.

On the page, Compare's column for the chat's strength has **Save V to the profile…**, which asks the same way.

The profile must be your own, in `local/profiles/`. New chats on it start at the new strength; this chat and the chats already logged keep the profile they started with.

## Track a vector while you chat

Tracking reads how far the model's state points along a steering vector, before each reply and at each of its tokens, and logs the reading with the call. It runs on the Transformers backend only, since llama-server doesn't give a block's output ([why](design.md#tracking-a-vector)). Tracking doesn't steer, so a reading never changes a reply.

1. Make a vector on the model you want to track, with `/steer` or `clarity vector make` ([Steer a model in one click](#steer-a-model-in-one-click)). A vector `/steer` makes for `gemma-4-e4b` is made on `gemma-4-e4b-official`, so that's the profile to track it on.
2. In a chat, type `/track brief gemma-4-e4b-official`: the pairs' name, then a Transformers chat profile. It ends the open chat. Name a llama.cpp profile instead, and the refusal names the Transformers profile that reads the same prompt.
3. Clarity tries the vector on new messages, which takes about as long as the make; its line says what it reads ([the try](reference.md#tried-on-new-messages)). It writes the try's record beside the vector. Then it writes `local/profiles/brief-gemma-4-e4b-official-tracked.toml`, a copy of the profile with a `[[track]]` table at the block the try picked, and opens a chat on it. Each step prints a line.
4. Chat. `/history` gives each reply's reading after its marks. On the page, Details has a Track section with the same reading in sentences, and Settings has a Track group that says how the vector did on new messages.

To track a second vector as well, name the tracked profile: `/track calm brief-gemma-4-e4b-official-tracked` writes `calm-brief-gemma-4-e4b-official-tracked`, which tracks both, and opens a chat on it. To track a vector by hand, add a `[[track]]` table to a Transformers profile ([The `[[track]]` tables](reference.md#the-track-tables)).

### What a reading shows

A reading is the block's output at the last token, dotted with the vector scaled to length 1: how far that output points along the vector's direction. The main reading is the one at the prompt's last token, before the reply. That's where the persona vectors paper monitors its vectors ([arXiv 2507.21509](https://arxiv.org/abs/2507.21509), Sec 3.3). Each reading carries one of three labels from the try:
- **Passed on new messages:** at the tracked block, the new messages read higher under the pairs' positive system message than under the negative one, by more than the pairs' own spread and more than the size of the difference along each of 20 random directions ([the rule](reference.md#tried-on-new-messages)). The reading is then placed between the sides, where 0 is the negative side's mean and 1 the positive side's. The try passes a vector at one block, so a table that tracks that block and another places neither: it's labelled not tried, and the reason says why.
- **Didn't pass on new messages:** the try ran and the vector didn't clear that bar. The chat still tracks it, and each reading gives its value without placing it between the sides.
- **Not tried on new messages:** there's no try's record for this vector on this model, or Clarity can't use the one there. The label gives the reason.

A reading that didn't pass or wasn't tried ends with its label. A passed reading gives its place between the sides instead; its label is at the top of `/history`, on the `track:` line that names the vector, and in `/settings` and the page's Settings and Details.

What a reading doesn't show:
- A pass shows that the vector tells the pairs' two system messages apart on messages it wasn't made from. It doesn't show that the reading follows the behaviour within one setup. The persona vectors paper says its own correlations "arise primarily from distinguishing between different prompt types" (Sec 3.3).
- A reading doesn't say how well the vector steers: a direction can track a behaviour and not drive it. In AxBench, difference-in-means directions, the method Clarity uses, were among the best at detecting concepts, and prompting steered better than every method tried ([arXiv 2501.17148](https://arxiv.org/abs/2501.17148), abstract).
- The reply's mean is shown, but not placed between the sides: the try reads only where a reply starts. Inside a reply, readings can follow the words on the page ([arXiv 2312.06681](https://arxiv.org/abs/2312.06681), Sec 8.1). In one test, the setups' difference was far smaller in the replies' means than before the reply ([the figures](design.md#tracking-a-vector)).
- The sides are read from the vector's own prompts, and most prompts in a pairs file from `/steer` end in a reply's first words, such as "Well,". A chat's prompt ends before the reply starts. So a reading can land below 0 or above 1, and it prints as it is.
- Beating the random directions is a low bar. Along a random direction at length 1, a difference typically reads about its length over the square root of the model's width: 1/64 of it at a width of 4,096. The pairs' spread is the strict part of the bar.
- On a steered call, part of the reading is the steering's own push, and the vector was tried with steering off. The reading says so when the call is steered at the tracked block or below it.
- A reading on Transformers is a reading of the weights that profile loads. It isn't a reading of the file a llama.cpp chat runs: `gemma-4-e4b`'s Q4_0 file isn't the official weights quantized ([One click](design.md#one-click)).

## Replay a call

Replay a call in one of three ways:
- In a chat, `/replay` re-sends the current reply's call.
- In the web interface, open **Details** under a reply and press **Replay**. **Stop** stops it, and the result shows under the button, with what changed since the call.
- For any logged call, use `clarity replay`:

  ```
  uv run clarity replay logs/CONVERSATION_ID.jsonl CALL_ID
  ```

The call ID is on each reply's status line, and in the `call_id` field of the log. For a batch run, pass `runs/RUN_ID/calls.jsonl`.

Replay sends the logged token IDs and request body exactly, then reports one of two results:
- `Identical`: the same output token IDs and stop type
- `Different`: where the output first differs, with both versions

It then lists every recorded fact that differs from the original call, such as the llama.cpp build, a server flag, the GGUF hash, an environment variable or the machine. If the output differs and nothing recorded does, it says so: keep that log, as it shows nondeterminism Clarity didn't remove.

Replay uses the current `server.toml`. Add `--logged-flags` to start llama-server with the flags the call was made with. `clarity replay` exits with status 1 when the output differs. Failed and cancelled calls can't be replayed.

## Read your logs

Each chat conversation is one JSONL file in `logs/`, one record per line. `clarity chats`, or `/chats` in a chat, lists them newest first with their titles; `/title TEXT` names the current one. These [jq](https://jqlang.org/) queries are a starting point:

```
# each reply: call ID, stop reason, text
jq -c 'select(.type == "call") | {call_id, stop_type, output_text}' logs/CONVERSATION_ID.jsonl

# the settings of one call, with their origins
jq 'select(.call_id == "CALL_ID" and .type == "call") | .settings' logs/CONVERSATION_ID.jsonl

# calls with flags
jq -c 'select(.type == "call" and (.flags | length) > 0) | {call_id, flags}' logs/CONVERSATION_ID.jsonl

# marks, removed marks and notes
jq -c 'select(.type == "mark" or .type == "unmark" or .type == "note")' logs/CONVERSATION_ID.jsonl
```

[Log records](reference.md#log-records) in the reference lists the record types and their fields.

## Script a chat

`clarity chat --json` takes commands as JSON lines and answers with JSON lines, so a script, a test or another program can drive a chat:

```
printf '%s\n' '{"command": "say", "args": "Hello", "id": 1}' '{"command": "quit"}' \
  | uv run clarity chat --json --profile smol-chat
```

Each command's `result` carries its `id`. Every record written to the log also arrives as a `record` event, so a script sees exactly what was logged. [Scripting with --json](reference.md#scripting-with---json) lists the events.

## Take a conversation to a notebook

Work with a conversation's exact token IDs and settings in Python. The recompute check needs the `hf` extra.

1. Export the conversation. `/export`, or `uv run clarity export ID` afterwards, writes it to `logs/exports/ID.jsonl`: exact token IDs, where each message sits in the prompt, marks, notes and settings for every reply. In the web interface, choose **Export for a Python notebook** from the chat's title menu. The sheet says where the file is, and **Download** saves a copy where your browser keeps downloads. The file's fields are in [Export](reference.md#export).
2. Read each reply's reasoning and answer. On a thinking model, such as gpt-oss or Gemma 4, `output_text` holds the whole reply, with the markers' text on llama.cpp. A row's `reasoning` is the reasoning alone, and its `output_spans` give the answer. These lines print each reply's reasoning and answer, on any model:

```python
import json

with open("logs/exports/ID.jsonl", encoding="utf-8") as f:
    calls = [json.loads(line) for line in f][1:]  # the first line is the header
for call in calls:
    spans = call.get("output_spans")  # on a model with a thinking format
    if spans:
        answer = "".join(s["text"] for s in spans if s["kind"] == "answer")
    else:
        answer = call["output_text"]
    print(call["call_id"], repr(call.get("reasoning")), repr(answer))
```

3. Load the model as Clarity did. Load Gemma 4 from the model's folder with its audio and vision configs set to None, as these lines do. With the two configs left in, the load fails, because the audio tower has no `sdpa` attention.

```python
config = AutoConfig.from_pretrained(folder)
config.audio_config = config.vision_config = None
model = AutoModelForCausalLM.from_pretrained(
    folder, config=config, dtype=torch.bfloat16, attn_implementation="sdpa", use_safetensors=True
)
```

4. Run Clarity's recompute check with the model you loaded, before you compare numbers. Numbers you recompute in a notebook are only comparable with the logged ones under the same conditions. Those are the same weights, precision, device, attention implementation, library versions, PyTorch environment variables, deterministic-algorithms setting, steering and machine. Transformers doesn't keep the commit a model was loaded from, so pass `revision`, the commit in the export's header, or the weights read "unknown". Pass `repo` too when you loaded the model from a local folder.

```python
from clarity_chat.recompute import check

report = check("logs/exports/ID.jsonl", model, repo="ORG/NAME", revision="COMMIT")
print(report)
```

5. For a steered conversation, run the check inside `clarity_chat.steering.applied` with the same vector, scale and blocks. The check compares them with the export's and lists steering if they differ.

The check lists each condition that differs from the export's. For Transformers replies logged with `logprobs` on, it also recomputes each reply token's log-probability. It reports the largest gap from the logged value, and how many steps' top choice changed.

A llama.cpp conversation ran on a GGUF file, so its weights never read as the same as a Transformers model's.

The check gives facts and numbers, not a verdict: whether a difference matters depends on your experiment. [The Transformers backend](design.md#the-transformers-backend) has the gaps measured on SmolLM2.

## Read a block's output from a logged call

Clarity reads a block's output only along a tracked vector, but a call logged on the Transformers backend holds everything you need to read any block in PyTorch. Read it step by step with the cache, as generation ran: in bf16, one pass over the whole sequence gives other numbers ([why](design.md#the-transformers-backend)). A llama.cpp call ran a GGUF file with llama.cpp's own kernels, so a Transformers model can't read what it read.

1. Export the conversation, load the model as Clarity did and run the recompute check ([Take a conversation to a notebook](#take-a-conversation-to-a-notebook), steps 1, 3 and 4, and step 5 for a steered call). The numbers match only under the same conditions.
2. From the project folder, run these lines. They read a tracked call's first table at its first block as Clarity did, under the call's own steering, and print whether they match the logged values. For another block or direction, or a call that tracked nothing, set `block` and `direction` yourself in place of the lines that read them from `table`, and drop the last line: the values are then in `read`.

```python
import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from clarity_chat.steering import applied, load, model_blocks

with open("logs/exports/ID.jsonl", encoding="utf-8") as f:
    call = [json.loads(line) for line in f][1]  # the first call; line 0 is the header
table = call["track"][0]
block = table["layers"][0]
direction = load(Path(table["file"]), table["sha256"]).directions[block].astype(np.float64)
unit = torch.tensor(direction / np.linalg.norm(direction), dtype=torch.float32, device=model.device)
steering = contextlib.nullcontext()
if (s := call["steering"]) != "none":  # a steered call runs under its own steering
    steering = applied(model, load(Path(s["file"]), s["sha256"]), s["scale"], s["layers"])
read = []
hook = model_blocks(model)[block].register_forward_hook(
    lambda module, args, output: read.append((unit @ output[0, -1].float()).item())
)
try:  # a hook left on after an error would read again on the next run
    with torch.inference_mode(), steering:
        ids = torch.tensor([call["prompt_ids"]], device=model.device)
        out = model(ids, attention_mask=torch.ones_like(ids), use_cache=True)
        for i, token in enumerate(call["output_ids"][:-1]):  # the pass that chose token i
            step = torch.tensor([[token]], device=model.device)
            mask = torch.ones(1, ids.shape[1] + i + 1, dtype=torch.long, device=model.device)
            out = model(
                step, attention_mask=mask, past_key_values=out.past_key_values, use_cache=True
            )
finally:
    hook.remove()
print(read == table["values"][str(block)])
```

The hook reads the block's output after any steering, since `applied` puts its hooks first. Value 0 is read at the prompt's last token, before the reply. The last reply token is never fed back, so there's one value for each reply token.

## Troubleshooting

Clarity's errors say what to do. These entries add context where a message can't.

**`n-gpu-layers = "all", but llama-server put the model on the CPU. …`** llama.cpp found no usable GPU. On a machine without one, set `n-gpu-layers = 0` in `server.toml`.

**`A llama.cpp config file … would apply settings before any flag.`** llama.cpp reads `/etc/llama.cpp/config.ini` and `~/.config/llama.cpp/config.ini` before its flags. Remove or rename them.

**`llama-server inherits … from your environment.`** A `GGML_*` or `LLAMA_*` variable is set in your shell. The server starts with it, and its `server_start` record logs each one with its value, in `env_llama_ggml_kept`. Some change how llama.cpp computes, so unset them unless you mean to keep them. Clarity removes `LLAMA_ARG_*` variables itself, since they act as flags.

**`PyTorch inherits … from your environment.`** The same, for `PYTORCH_*` or `TORCH_*` variables on the Transformers backend.

**`Tokenizer … isn't in the Hugging Face cache.`** `clarity fetch` downloads a model's own tokenizer, but not a `template_repo`'s; see [Use another repo's chat template](#use-another-repos-chat-template).

**`The prompt is N tokens…; with max_tokens M it doesn't fit in the context …`** Nothing was sent, and your text and any attachments for it are back. Besides removing one of those attachments, a new conversation or a lower `max_tokens`, you can raise the chat's context size. Choose a larger size under Context in **Settings**, or type `/set ctx_size 16384`. See [Fix a chat that doesn't fit](#fix-a-chat-that-doesnt-fit).

**`! 1 check failed: …`** After the call, the server reported something other than what was sent. The reply is logged with the failed check; see [Call flags](reference.md#call-flags).
