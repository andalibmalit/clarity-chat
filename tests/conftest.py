"""A small self-contained project for each test: config, profiles, tokenizers, no network."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings
from hypothesis.database import DirectoryBasedExampleDatabase

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # unit tests must never reach the network
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from clarity_chat.render import Tokenizer

REPO = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"

# The page-fuzz tier's two runs, chosen with pytest's `--hypothesis-profile`. Registered here, as
# Hypothesis loads a profile before it imports a test file. Neither is loaded by default, so
# every other Hypothesis test keeps its defaults; the page-fuzz test runs "pagefuzz" unless
# "pagefuzz-long" is loaded.
# `pytest -m pagefuzz`: the same short sequences each time, with nothing kept. Hypothesis turns
# some rules off in each sequence, so a run needs enough of them to run every rule; with this
# fixed seed, 30 do (test_page_fuzz_coverage checks it).
settings.register_profile(
    "pagefuzz",
    max_examples=30,
    stateful_step_count=12,
    derandomize=True,
    database=None,
    deadline=None,  # a step waits on the page
    suppress_health_check=list(HealthCheck),
)
# `pytest -m pagefuzz --hypothesis-profile=pagefuzz-long`: longer sequences from a fresh seed.
# The failing sequences are kept under that run's temporary folder (which differs between
# environments), and the next long run with the same folder tries them first.
settings.register_profile(
    "pagefuzz-long",
    max_examples=100,
    stateful_step_count=30,
    derandomize=False,
    database=DirectoryBasedExampleDatabase(Path(tempfile.gettempdir()) / "clarity-pagefuzz"),
    deadline=None,
    suppress_health_check=list(HealthCheck),
)

TEXT_PROFILE = """\
backend = "llama.cpp"
model = "tiny"
mode = "text"
header = "A conversation.\\n\\n"
user_name = "User"
assistant_name = "Assistant"

[settings]
temperature = 0.6
top_p = 0.95
top_k = 0
max_tokens = 16
seed = 42
samplers = ["top_k", "top_p", "min_p", "temperature"]
"""

CHAT_PROFILE = """\
backend = "llama.cpp"
model = "tiny"
mode = "chat"
system = "Be brief."

[settings]
max_tokens = 16
seed = 42
"""

# The `chat` profile's search method, stated: tests written for word search keep
# it when a chat on a profile with no key searches by meaning.
WORD_SEARCH = '\n[documents]\nsearch_method = "words"\n'

# A made-up framing line, for tests that put one before documents. Clarity adds none
# unless the profile sets one.
FRAMING = "Made-up framing: background for the chat; don't quote it."
# The line that sets it, for the end of the chat profile, which ends in [documents].
FRAMED = f"\nframing = {json.dumps(FRAMING)}\n"

# A toy chat template: <role>content</s> per message, then <assistant> to generate.
TOY_TEMPLATE = (
    "{% if greeting is defined %}[{{ greeting }}]{% endif %}"
    "{% for m in messages %}<{{ m.role }}>{{ m.content }}</s>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)

MODELS = """\
[tiny]
route = "convert"
repo = "test/tiny"
revision = "0123456789abcdef0123456789abcdef01234567"
tokenizer_repo = "test/tiny"
tokenizer_revision = "0123456789abcdef0123456789abcdef01234567"
"""

# The made-up model as the test model, as the shipped shortlist.toml lists SmolLM2.
SHORTLIST = """\
[[models]]
family = "tiny"
name = "tiny"
test = true

[[models.entries]]
model = "tiny"
"""


def build_tokenizer(
    folder: Path,
    config_add_bos: bool | None,
    adds_bos: bool,
    chat_template: str | None = None,
    special: tuple[str, ...] = (),
    eos: str = "</s>",
    words: tuple[str, ...] = (),
) -> Tokenizer:
    """A byte-level tokenizer (one token per byte) with <s> and </s>, saved and reloaded.

    `adds_bos`: whether the tokenizer itself prepends <s> with add_special_tokens=True.
    `config_add_bos`: what tokenizer_config.json says (None = no add_bos_token key).
    `chat_template`: saved with the tokenizer, if given.
    `special`: more special tokens, such as a thinking format's markers; `eos`: the end token.
    `words`: ordinary tokens of more than one byte.
    """
    from tokenizers import Tokenizer as RawTokenizer
    from tokenizers import decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = RawTokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    raw.decoder = decoders.ByteLevel()
    raw.add_tokens(list(words))
    raw.add_special_tokens(["<s>", "</s>", *special])
    if adds_bos:
        raw.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", raw.token_to_id("<s>"))]
        )
    fast = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<s>", eos_token=eos)
    if chat_template is not None:
        fast.chat_template = chat_template
    fast.save_pretrained(folder)
    config_path = folder / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("add_bos_token", None)
    if config_add_bos is not None:
        config["add_bos_token"] = config_add_bos
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return Tokenizer.from_dir(folder)


@pytest.fixture(scope="session")
def tiny_tokenizer(tmp_path_factory) -> Tokenizer:
    """No BOS anywhere: config has no add_bos_token and the tokenizer adds none."""
    return build_tokenizer(tmp_path_factory.mktemp("tok-plain"), None, False)


@pytest.fixture(scope="session")
def bos_tokenizer(tmp_path_factory) -> Tokenizer:
    """Config says add_bos_token = true and the tokenizer does prepend <s>."""
    return build_tokenizer(tmp_path_factory.mktemp("tok-bos"), True, True)


def build_chat(folder: Path) -> Tokenizer:
    """The tests' chat tokenizer, in `folder`: config says add_bos_token = true (text mode
    would prepend <s>), with TOY_TEMPLATE. The golden-log scripts build theirs here too."""
    return build_tokenizer(folder, True, True, TOY_TEMPLATE)


@pytest.fixture(scope="session")
def chat_tokenizer(tmp_path_factory) -> Tokenizer:
    """build_chat's tokenizer, made once for the session."""
    return build_chat(tmp_path_factory.mktemp("tok-chat"))


# Each thinking format's markers and end tokens, as special tokens of a made-up tokenizer.
HARMONY_MARKERS = (
    "<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|constrain|>",
    "<|call|>", "<|endoftext|>",
)  # fmt: skip
GEMMA_MARKERS = (
    "<|channel>", "<channel|>", "<turn|>", "<eos>", "<|tool_response>", "<|tool_call>",
    "<tool_call|>",
)  # fmt: skip


@pytest.fixture(scope="session")
def harmony_tokenizer(tmp_path_factory) -> Tokenizer:
    """chat_tokenizer with gpt-oss's markers: its replies end with <|return|>."""
    folder = tmp_path_factory.mktemp("tok-harmony")
    return build_tokenizer(folder, True, True, TOY_TEMPLATE, HARMONY_MARKERS, "<|return|>")


# A chat template that writes the date: v0.5.0's golden log was written on it.
HARMONY_DATED = '{{ strftime_now("%d %b %Y") }}\n' + TOY_TEMPLATE


def build_harmony_dated(folder: Path) -> Tokenizer:
    """harmony_tokenizer with HARMONY_DATED, as v0.5.0's golden log was written."""
    return build_tokenizer(folder, True, True, HARMONY_DATED, HARMONY_MARKERS, "<|return|>")


@pytest.fixture(scope="session")
def harmony_dated_tokenizer(tmp_path_factory) -> Tokenizer:
    return build_harmony_dated(tmp_path_factory.mktemp("tok-harmony-dated"))


@pytest.fixture(scope="session")
def gemma_tokenizer(tmp_path_factory) -> Tokenizer:
    """chat_tokenizer with Gemma 4's markers: its replies end with <turn|>. "\nBlorp" is one
    token, as Gemma 4's tokenizer joins a newline to the word after it."""
    folder = tmp_path_factory.mktemp("tok-gemma")
    words = ("\nBlorp",)
    return build_tokenizer(folder, True, True, TOY_TEMPLATE, GEMMA_MARKERS, "<turn|>", words)


def build_think(folder: Path) -> Tokenizer:
    """chat_tokenizer with `<think>` and `</think>` each one ordinary token, not special, as
    Qwen3's tokenizer has them, and "\n\n" one token, as Qwen3 writes after `</think>`."""
    return build_tokenizer(folder, True, True, TOY_TEMPLATE, words=("<think>", "</think>", "\n\n"))


@pytest.fixture(scope="session")
def think_tokenizer(tmp_path_factory) -> Tokenizer:
    return build_think(tmp_path_factory.mktemp("tok-think"))


# The toy template with the prompt ending inside an open `<think>`, as OLMo 3 Think's does,
# and a tokenizer whose tags are plain text over several tokens: the closing tag shares a
# token with the newlines after it, or with the text on either side. Splitting a reply must
# find a tag that doesn't start or end on a token's edge.
THINK_OPENS = TOY_TEMPLATE.replace("<assistant>{% endif %}", "<assistant><think>{% endif %}")
OPEN_WORDS = ("</", "think", ">\n\n", ".\n", "{\n", ".</", ">{")


def build_open_think(folder: Path) -> Tokenizer:
    """chat_tokenizer on THINK_OPENS, with OPEN_WORDS as ordinary tokens."""
    return build_tokenizer(folder, True, True, THINK_OPENS, words=OPEN_WORDS)


@pytest.fixture(scope="session")
def open_think_tokenizer(tmp_path_factory) -> Tokenizer:
    return build_open_think(tmp_path_factory.mktemp("tok-open-think"))


# The Transformers config of the golden logs' steered model: SmolLM2's width and blocks, the
# shape the steering fixture's vector was made at.
STEERABLE = {"model_type": "llama", "hidden_size": 576, "num_hidden_layers": 30}


@pytest.fixture(scope="session")
def olmo_tokenizer() -> Tokenizer:
    """OLMo 3 Instruct's real tokenizer and chat template (see fixtures/olmo3-instruct)."""
    return Tokenizer.from_dir(FIXTURES / "olmo3-instruct")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project folder: the real defaults.toml and server.toml, a test model and profile."""
    for name in ("defaults.toml", "server.toml"):
        shutil.copy(REPO / name, tmp_path / name)
    (tmp_path / "models.toml").write_text(MODELS, encoding="utf-8")
    (tmp_path / "shortlist.toml").write_text(SHORTLIST, encoding="utf-8")
    (tmp_path / "profiles").mkdir()
    # newline="\n": the same bytes on every OS (Windows would write CRLF), so a profile
    # file matches the text a log recorded from it.
    (tmp_path / "profiles" / "text.toml").write_text(TEXT_PROFILE, encoding="utf-8", newline="\n")
    (tmp_path / "profiles" / "chat.toml").write_text(
        CHAT_PROFILE + WORD_SEARCH, encoding="utf-8", newline="\n"
    )
    return tmp_path


def fake_fetch(root: Path, name: str = "tiny") -> Path:
    """Pretend `name` was fetched: a dummy weights file and its lock entry (in
    local/models.lock, as every fetch writes)."""
    from clarity_chat.models import write_lock_entry
    from clarity_chat.profiles import load_models

    model = load_models(root)[name]
    weights = root / "models" / name / f"{name}-bf16.gguf"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"GGUF fake weights")
    stat = weights.stat()
    write_lock_entry(
        root,
        name,
        {
            **model.to_json(),
            "gguf": {
                "path": weights.relative_to(root).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": "0" * 64,
            },
            "recommended": {
                "source": {
                    "file": "generation_config.json",
                    "repo": model.repo,
                    "revision": model.revision,
                },
                "values": {"temperature": 0.7, "top_p": 0.8},
                "not_applied": {"max_new_tokens": 2048},
                "notes": [],
            },
            "llama_cpp": {"commit": "f" * 40},
            "converter": {
                "requirements_sha256": "0" * 64,  # so the golden log pins the key
                "torch": "0",
                "transformers": "0",
                "packages": {},
            },
        },
    )
    return weights


def by_backend(session, llama_cpp):
    """`session` with `llama_cpp` (a fake) for its llama.cpp profiles, and the real backend
    for its Transformers ones: one click drafts and chats on the fake, and makes on the real
    model. `fixed_backend` would give every profile the fake."""
    session.backend.close()
    session.backends[("llama.cpp", None)] = llama_cpp
    session.backends[(llama_cpp.name, None)] = llama_cpp  # a replay asks for the logged name
    session.backend = llama_cpp
    return session


@pytest.fixture
def repo_around(root: Path) -> str:
    """root as a git repository with one commit, as ~/Clarity is a clone: a folder in it
    with a .git git can't read sits inside a repository. Real git; returns the commit."""
    import subprocess

    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    for args in (
        ["init", "-q"],
        ["add", "defaults.toml"],
        ["-c", "user.name=made-up", "-c", "user.email=m@example.com", "commit", "-q", "-m", "x"],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, env=env
    )
    return head.stdout.decode().strip()


@pytest.fixture
def fetched_root(root: Path) -> Path:
    fake_fetch(root)
    return root


# The only skips CI allows: behaviour Windows doesn't have, tested on the other two.
CI_SKIPS = (
    "no SIGTERM handler semantics on Windows",
    "Windows only emulates O_APPEND",
    "no memory guard on Windows",
    "no process groups on Windows",
    "a backslash can't be in a Windows file name",
    "symlinks need privileges on Windows",
    "no POSIX sh on Windows",  # install.sh is for macOS
    # Linux's: there the other letter case is another folder, so the case can't arise
    "this filesystem tells letter case apart",
)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """In CI, an offline test that skips fails instead, unless its reason is in CI_SKIPS: an
    offline test never skips there (AGENTS.md). Without this, a torch that fails to import on
    one system, or any new skip, would pass CI with tests unrun."""
    outcome = yield
    report = outcome.get_result()
    if not (os.environ.get("CI") and report.skipped) or hasattr(report, "wasxfail"):
        return
    if not any(reason in str(report.longrepr) for reason in CI_SKIPS):
        report.outcome = "failed"
        report.longrepr = f"Skipped in CI, where offline tests must run: {report.longrepr}"


@pytest.fixture(autouse=True)
def no_running_servers(monkeypatch):
    """Each test starts with no llama-server counted as running (the memory check
    adds the other server's figure): a fake one a test left running can't reach the next."""
    from clarity_chat.backends import llama_cpp

    monkeypatch.setattr(llama_cpp, "RUNNING", [])


# The tiers that run on this computer's models: these keep its real Metal limit. They're
# the tiers pyproject.toml's addopts leaves out, all but the two browser tiers (browser and
# pagefuzz); test_conftest checks that the two lists agree.
MODEL_TIERS = {"live", "olmo", "llama", "hf", "measure", "embed", "gate", "setup"}
MODEL_TIERS |= {"gptoss", "gemma", "qwen"}


@pytest.fixture(autouse=True)
def no_gpu_limit(request, monkeypatch):
    """Offline and browser tests read no Metal limit, as in CI, which has no torch. With torch
    installed, reading the limit imports torch, which takes over a second here and is an ImportError
    in CI. It also gives this Mac's own limit, so an assertion on the mark or the memory line could
    pass here and fail in CI. metal_limit is the one place Clarity reads the limit. A test that
    needs one sets it."""
    if MODEL_TIERS.isdisjoint(marker.name for marker in request.node.iter_markers()):
        from clarity_chat.backends import transformers_hf

        monkeypatch.setattr(transformers_hf, "metal_limit", lambda: None)


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args, browser_name):
    """The browser tests' launch: the installed Chrome on the Mac for Chromium, so a run of
    any one browser file, or any `-k` pick, starts the same Chrome. `--browser webkit` or
    `firefox` runs Playwright's own build, on the Mac too."""
    mac_chrome = sys.platform == "darwin" and browser_name == "chromium"
    channel = {"channel": "chrome"} if mac_chrome else {}
    return {**browser_type_launch_args, **channel}


@pytest.fixture(scope="session")
def base_url():
    """In place of pytest-playwright's, a session-scoped fixture written as an instance
    method, which pytest 9 warns that pytest 10 removes. The browser tests open whole URLs,
    so there's no base URL."""
    return None
