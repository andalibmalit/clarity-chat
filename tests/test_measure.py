"""Measurements behind design choices (opt-in: `uv run pytest -m measure -v -s`).

Cancel: does closing the stream stop llama-server's prompt processing, or does the next request
wait for it? Cancel rests on the answer. Memory: how much memory OLMo 3 takes at two context
sizes, with flash attention on and off. The memory check needs it. Backend speed: how fast
each backend chats with OLMo 3, to decide which one a steered model should run on. Quantized
speed: how much faster llama.cpp gets on a quantized copy of the same model. Embedder beside
the chat model: the embedder's memory, speed and vectors beside OLMo 3 (needs bge-m3 fetched
too; `-k embedder`). Track: what the read-only hook costs in speed, the try's seconds, and how
far a made-up vector's readings move between its two setups (`-k track`).

Needs the built llama-server and OLMo 3 Instruct fetched (Backend speed's Transformers half and
Track also need `uv sync --extra hf`). Measures and prints; asserts only that the servers
started, and Track that each tracked reply has a reading. Each test prints the power source and
Low Power Mode first: on battery or in Low Power Mode, speeds drop.
"""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import time
from pathlib import Path

import httpx
import pytest

from clarity_chat.backends.llama_cpp import LlamaServer
from clarity_chat.models import check_weights_quick, lock_entry, source_weights
from clarity_chat.profiles import ConfigError, load_models, load_server_config
from clarity_chat.session import Session

REPO = Path(__file__).resolve().parents[1]
MODEL = "olmo-3-7b-instruct"
LONG_PROMPT = [1000 + i % 5000 for i in range(6000)]  # ordinary tokens, no special ones
SHORT_PROMPT = LONG_PROMPT[:16]

pytestmark = pytest.mark.measure


def _weights() -> Path | None:
    try:
        return check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError:
        return None


if (WEIGHTS := _weights()) is None:
    pytestmark = [pytest.mark.measure, pytest.mark.skip(reason=f"{MODEL} isn't fetched")]


def power_state() -> str:
    """The power source and Low Power Mode, from `pmset`; "unknown" off macOS or if hidden."""
    try:
        battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True)
        settings = subprocess.run(["pmset", "-g"], capture_output=True, text=True)
    except OSError:
        return "power source unknown, Low Power Mode unknown"
    source = re.search(r"drawing from '([^']+)'", battery.stdout)
    low = re.search(r"^\s*lowpowermode\s+([01])\b", settings.stdout, re.MULTILINE)
    low_power = {"0": "off", "1": "on"}[low.group(1)] if low else "unknown"
    return f"power source {source.group(1) if source else 'unknown'}, Low Power Mode {low_power}"


@pytest.fixture(autouse=True)
def print_power_state():
    print(f"\n{power_state()}")


def server(tmp_path: Path, **flags) -> LlamaServer:
    config = load_server_config(REPO)
    config = dataclasses.replace(config, flags={**config.flags, **flags})
    assert WEIGHTS is not None
    started = LlamaServer(config, WEIGHTS, tmp_path)
    started.start()
    return started


def request(prompt: list[int], stream: bool) -> dict:
    # The ping interval Clarity's own requests use (llama_cpp.PROTOCOL_REQUEST).
    return {
        "prompt": prompt,
        "n_predict": 1,
        "stream": stream,
        "cache_prompt": False,
        "sse_ping_interval": 1,
    }


def short_call_s(s: LlamaServer) -> float:
    start = time.monotonic()
    r = httpx.post(
        f"{s.url}/completion",
        headers=s.headers,
        json=request(SHORT_PROMPT, False),
        timeout=600,
        trust_env=False,
    )
    r.raise_for_status()
    return round(time.monotonic() - start, 3)


def test_cancel_during_prompt_processing(tmp_path):
    s = server(tmp_path)
    try:
        idle = short_call_s(s)

        # A full long call: when each stream line arrives (pings while the prompt is read?).
        lines: list[tuple[float, str]] = []
        start = time.monotonic()
        with httpx.stream(
            "POST",
            f"{s.url}/completion",
            headers=s.headers,
            json=request(LONG_PROMPT, True),
            timeout=600,
            trust_env=False,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.strip():
                    lines.append((round(time.monotonic() - start, 3), line[:60]))
        full = round(time.monotonic() - start, 3)

        # The same call, closed 0.5 s in, then a short call at once.
        start = time.monotonic()
        with httpx.stream(
            "POST",
            f"{s.url}/completion",
            headers=s.headers,
            json=request(LONG_PROMPT, True),
            timeout=600,
            trust_env=False,
        ) as r:
            r.raise_for_status()
            time.sleep(0.5)
        closed_after = round(time.monotonic() - start, 3)
        after_cancel = short_call_s(s)
    finally:
        s.stop()
    print(
        "\nM1 "
        + json.dumps(
            {
                "prompt_tokens": len(LONG_PROMPT),
                "short_call_idle_s": idle,
                "long_call_full_s": full,
                "stream_lines_seconds_and_start": lines[:12],
                "n_stream_lines": len(lines),
                "closed_after_s": closed_after,
                "short_call_after_cancel_s": after_cancel,
            },
            indent=1,
        )
    )


MEMORY_LINE = re.compile(
    r"(model buffer size|KV buffer size|compute buffer size|splits = "
    r"|recommendedMaxWorkingSetSize|MiB free|n_ctx|flash_attn|n_swa)",
)


@pytest.mark.parametrize("flash_attn", ["on", "off"])
@pytest.mark.parametrize("ctx_size", [8192, 32768])
def test_server_memory_by_context_size_and_flash_attention(tmp_path, ctx_size, flash_attn):
    s = server(tmp_path, **{"ctx-size": ctx_size, "flash-attn": flash_attn})
    try:
        startup = s.output_text()
    finally:
        s.stop()
    lines = [line.rstrip() for line in startup.splitlines() if MEMORY_LINE.search(line)]
    print(f"\nM2 ctx-size={ctx_size} flash-attn={flash_attn}")
    print("\n".join(lines))


# About 1,500 tokens of made-up text: the prompt of a chat a few turns in.
LONG_MESSAGE = "Describe this harbour in one paragraph. " + (
    "The harbour was quiet, and the boats sat still on grey water. " * 110
)


def speed_profile(folder: Path, backend: str) -> str:
    """profiles/olmo-3-7b-chat.toml on `backend`, with a reply short enough to time."""
    text = (REPO / "profiles" / "olmo-3-7b-chat.toml").read_text(encoding="utf-8")
    text = text.replace('backend = "llama.cpp"', f'backend = "{backend}"')
    text = text.replace("max_tokens = 1024", "max_tokens = 128")
    path = folder / f"speed-{backend}.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def per_second(n: int, ms: float) -> str:
    return f"{n / (ms / 1000):,.1f}" if ms else "?"


@pytest.mark.parametrize("backend", ["llama.cpp", "transformers"])
def test_backend_speed(tmp_path, backend):
    """Each turn re-reads the whole prompt on both backends (Clarity keeps no prompt cache),
    so prompt speed counts on every turn. Turn 1 includes any warm-up; turn 2 is the steadier
    figure. On Transformers, the prompt time runs to the first generated token."""
    memory = ""
    if backend == "transformers":
        torch = pytest.importorskip("torch")
        try:
            source_weights(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
        except ConfigError as e:
            pytest.skip(str(e))
    session = Session(REPO, logs_dir=tmp_path / "logs")
    try:
        start = time.monotonic()
        session.new_conversation(speed_profile(tmp_path, backend))
        ready = time.monotonic() - start
        records = [
            session.say(LONG_MESSAGE).record,
            session.say("Now say that in one sentence.").record,
        ]
        if backend == "transformers" and torch.backends.mps.is_available():
            mib = torch.mps.driver_allocated_memory() / 2**20
            memory = f"; PyTorch holds {mib:,.0f} MiB on the GPU"
    finally:
        session.close()
    print(f"\nM3 {backend}: model ready after {ready:.1f} s{memory}")
    for turn, record in enumerate(records, 1):
        t = record["timings"]
        print(
            f"  turn {turn}: prompt {t['prompt_n']} tokens at "
            f"{per_second(t['prompt_n'], t['prompt_ms'])} tokens/s; reply {t['predicted_n']} "
            f"tokens at {per_second(t['predicted_n'], t['predicted_ms'])} tokens/s"
        )


@pytest.mark.parametrize("quant", ["bf16", "Q8_0", "Q4_K_M"])
def test_quantized_speed(tmp_path, quant):
    """The backend speed test compared the backends on the same unquantized weights. This is
    llama.cpp alone, on the fetched bf16 file and on copies llama-quantize makes of it. Every
    reply is 128 tokens (the end token is ignored), and the copies are deleted afterwards."""
    config = load_server_config(REPO)
    assert WEIGHTS is not None
    weights = WEIGHTS
    if quant != "bf16":
        tool = config.llama_cpp_dir / "build" / "bin" / "llama-quantize"
        if not tool.exists():
            pytest.skip(
                "llama-quantize isn't built: cmake --build vendor/llama.cpp/build "
                "--config Release -j 8 --target llama-quantize"
            )
        weights = tmp_path / f"{MODEL}-{quant}.gguf"
        subprocess.run(
            [str(tool), str(WEIGHTS), str(weights), quant], check=True, capture_output=True
        )
    s = LlamaServer(config, weights, tmp_path)
    try:
        size = weights.stat().st_size / 2**30
        start = time.monotonic()
        s.start()
        ready = time.monotonic() - start
        timings = []
        for _ in range(2):
            body = {**request(LONG_PROMPT[:1600], False), "n_predict": 128, "ignore_eos": True}
            r = httpx.post(
                f"{s.url}/completion", headers=s.headers, json=body, timeout=600, trust_env=False
            )
            r.raise_for_status()
            timings.append(r.json()["timings"])
    finally:
        s.stop()
        if quant != "bf16":
            weights.unlink(missing_ok=True)
    print(f"\nM4 {quant}: file {size:.1f} GiB, model ready after {ready:.1f} s")
    for turn, t in enumerate(timings, 1):
        print(
            f"  call {turn}: prompt {t['prompt_n']} tokens at {t['prompt_per_second']:,.1f} "
            f"tokens/s; reply {t['predicted_n']} tokens at "
            f"{t['predicted_per_second']:,.1f} tokens/s"
        )


# --- the embedder beside OLMo 3 7B ------------------------------------------


def embedder_fetched() -> bool:
    try:
        check_weights_quick(REPO, lock_entry(REPO, load_models(REPO)["bge-m3"]))
        return True
    except (ConfigError, KeyError):
        return False


def gate_ids(embedder) -> list[list[int]]:
    """The -m embed gate's texts (short, long to ~7,800 tokens, queries), as IDs."""
    from tests.test_embed import LONG, QUERIES, SHORT, counter, grown, hub_tokenizer

    model = load_models(REPO)["bge-m3"]
    tokenizer = hub_tokenizer(model.tokenizer_repo, model.tokenizer_revision)
    texts = SHORT + [grown(u(), t, counter(tokenizer), s) for u, t, s in LONG] + QUERIES
    return [embedder.ids(text) for text in texts]


def hashes(embedder, ids: list[list[int]]) -> list[str]:
    import hashlib

    return [hashlib.sha256(embedder.vector(x)).hexdigest() for x in ids]


@pytest.mark.skipif(not embedder_fetched(), reason="bge-m3 isn't fetched")
def test_embedder_beside_the_chat_model(tmp_path):
    """With OLMo 3 7B's chat server at 8,192, the embedder's "MiB free" (does Metal's figure
    count the chat server?), its model and compute buffers and graph splits (over 2.5 GB, or
    more than one split, is a stop: ask before going on), a 600-part build's time (under about
    15 s means the page needs no progress line), the embedder's log size after it, and the
    gate's vectors beside the chat model against the same with none loaded (any difference is
    a Metal determinism failure). Prints; asserts only that the vectors match."""
    from clarity_chat.documents import Embedder, library_add, load_document, vectors_for
    from tests.test_embed import hub_tokenizer

    def made() -> Embedder:
        return Embedder(REPO, load_server_config(REPO), tmp_path, hub_tokenizer)

    alone = made()
    try:
        ids = gate_ids(alone)
        alone.start()
        before = hashes(alone, ids)
    finally:
        alone.close()

    chat = server(tmp_path, **{"ctx-size": 8192})
    embedder = made()
    try:
        embedder.start()
        assert embedder.server is not None
        mine, theirs = embedder.server.record, chat.record
        for name, record in (("chat (OLMo 3 7B, 8,192)", theirs), ("embedder (bge-m3)", mine)):
            print(f"\n{name}: devices {record['placement']['devices']}")
            print(f"  memory {record['memory']}")
            print(f"  graph splits {record['graph_splits']}")
        chat_free = theirs["placement"]["devices"][0]["free_mib"]
        embedder_free = mine["placement"]["devices"][0]["free_mib"]
        chat_total = theirs["memory"][0]["total_mib"]
        counts = embedder_free < chat_free - chat_total / 2
        print(
            f"\nThe chat server saw {chat_free:,} MiB free and uses "
            f"{chat_total:,.0f}; the embedder then saw {embedder_free:,} MiB free: the figure "
            + (
                "counts the running chat server."
                if counts
                else "is per process: it leaves out the running chat server."
            )  # fmt: skip
        )
        own = mine["memory"][0]
        splits = (mine["graph_splits"] or {}).get("prompt")
        stop = own["model_mib"] + own["compute_mib"] > 2.5 * 1024 or splits != 1
        print(
            f"The embedder's weights {own['model_mib']:,.0f} MiB + compute "
            f"{own['compute_mib']:,.0f} MiB, total {own['total_mib']:,.0f} MiB, graph splits "
            f"{splits}: "
            + (
                "too much (over 2.5 GB, or flash attention off the GPU)."
                if stop
                else "within the plan."
            )  # fmt: skip
        )

        beside = hashes(embedder, ids)
        changed = [i for i, (a, b) in enumerate(zip(before, beside, strict=True)) if a != b]

        root = tmp_path / "root"
        text = "".join(
            f"## Headword {i}\nA made-up entry, number {i}, about tides, bread and bicycles.\n\n"
            for i in range(600)
        )
        library_add(root, text.encode(), "big.md")
        doc = load_document(root, "big")
        started = time.monotonic()
        vectors_for(root, doc, embedder, embedder.engine["setup"])
        took = time.monotonic() - started
        size = embedder.server.log_path.stat().st_size
        print(
            f"\nA 600-part build ({len(doc.parts)} parts) took {took:.1f} s, "
            f"{len(doc.parts) / took:.0f} parts a second: "
            + ("under 15 s." if took < 15 else "15 s or more.")
        )
        print(f"The embedder's log after it: {size:,} bytes ({embedder.server.log_path.name})")
    finally:
        embedder.close()
        chat.stop()
    assert not changed, (
        f"DS5: {len(changed)} of {len(ids)} gate texts gave other vectors beside the chat "
        f"model than with none loaded (texts {changed}): a Metal determinism failure."
    )


# New everyday messages for the tracked chats, about nothing the pairs ask for. They aren't the
# try's own, so the chats' readings aren't the numbers the try already holds.
TRACKED_MESSAGES = (
    "How do I keep a wooden chopping board from cracking?",
    "Why do some trains tilt on bends?",
    "What's a good way to sort a drawer full of cables?",
    "How do bees find their way back to the hive?",
    "What should I look for when buying a second-hand bicycle?",
    "Why does popcorn pop?",
    "How can I tell if a melon is ripe?",
    "What's the difference between a lake and a pond?",
)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def test_track_speed_and_readings(tmp_path):
    """What tracking costs and what a reading moves with, on OLMo 3 7B Instruct with
    Transformers and the made-up pairs tests/fixtures/pairs/cheerful.toml. It makes the
    vector, runs /track on a copy of olmo-3-7b-chat-transformers that replies in at most 128 tokens,
    and prints: each step's seconds, held_out's with the model's load and free and open's with
    the model's load; tokens per second with and without the hook, on the same two turns, after
    one warm-up turn and alternating without, with, without, with; and, over eight new messages
    sent once under each side of the pairs' first system pair whose sides differ, the setups'
    difference before the reply and as reply means, beside the try's spread at its block.
    Prints; asserts only that its profile edits applied and that each tracked reply has a
    reading."""
    pytest.importorskip("torch")
    from clarity_chat import maker
    from clarity_chat import track as tracking
    from clarity_chat.commands import Commands
    from tests.test_hf import project

    try:
        source_weights(REPO, lock_entry(REPO, load_models(REPO)[MODEL]))
    except ConfigError as e:
        pytest.skip(str(e))
    root = project(tmp_path)
    profiles = root / "local" / "profiles"
    profiles.mkdir()
    shipped = (REPO / "profiles" / "olmo-3-7b-chat-transformers.toml").read_text(encoding="utf-8")
    assert shipped.count("max_tokens = 1024") == 1  # else replies run long and the times mislead
    (profiles / "speed.toml").write_text(
        shipped.replace("max_tokens = 1024", "max_tokens = 128"), encoding="utf-8"
    )
    pairs = root / "cheerful.toml"
    pairs.write_bytes((REPO / "tests" / "fixtures" / "pairs" / "cheerful.toml").read_bytes())

    session = Session(root, logs_dir=root / "logs")
    try:
        started = time.monotonic()
        made = maker.make_vector(session, pairs, "speed")
        seconds = {"make": time.monotonic() - started}

        steps: list[tuple[str, float]] = []

        def emit(event: dict) -> None:
            if event.get("event") == "track":
                steps.append((event["step"], time.monotonic()))
            elif event.get("event") == "notice":
                print(f"  /track: {event['text']}")

        started = time.monotonic()
        found = Commands(session).run("track", "cheerful speed", emit)
        ended = time.monotonic()
        marks = [*steps, ("end", ended)]
        for (step, at), (_, after) in zip(marks, marks[1:], strict=False):
            if step == "held_out":  # the try loads the model and frees it after
                step = "held_out, with the model's load and free"
            elif step == "open":  # the chat loads the model again
                step = "open, with the model's load"
            seconds[f"/track {step}"] = after - at
        seconds["/track"] = ended - started
        tried = json.loads((root / found["record"]).read_text(encoding="utf-8"))
        block = found["block"]

        def turns(profile: str) -> list[dict]:
            session.new_conversation(profile)
            return [
                session.say(LONG_MESSAGE).record,
                session.say("Now say that in one sentence.").record,
            ]

        # /track's open step loaded the model again, so its seconds hold the load. The first
        # turn still pays the first cached generate's warm-up: one turn takes that, then the
        # setups alternate, so a difference that comes from order alone shows between runs.
        session.new_conversation("speed")
        session.say("Say hello.")
        runs = [("without", "speed"), ("with", found["profile"])] * 2
        speed = [(hook, turns(profile)) for hook, profile in runs]

        tracked = (profiles / f"{found['profile']}.toml").read_text(encoding="utf-8")
        assert tracked.count('mode = "chat"\n') == 1  # else neither side gets its system message
        made_record = json.loads((root / made.record).read_text(encoding="utf-8"))
        system = dict(zip(tracking.SIDES, tracking.setup(made_record), strict=True))
        readings: dict[str, list[dict]] = {}
        for side, message in system.items():
            line = f"system = {maker.toml_string(message)}\n"
            (profiles / f"{side}.toml").write_text(
                tracked.replace('mode = "chat"\n', f'mode = "chat"\n{line}', 1), encoding="utf-8"
            )
            readings[side] = []
            for text in TRACKED_MESSAGES:
                session.new_conversation(side)
                record = session.say(text).record
                reading = tracking.summary(record)
                assert isinstance(reading, list) and len(reading) == 1, record.get("track")
                readings[side].append(reading[0])
    finally:
        session.close()

    print(f"\nTrack, OLMo 3 7B Instruct on Transformers, {power_state()}")
    print("  " + ", ".join(f"{k} {v:.1f} s" for k, v in seconds.items()))
    verdict = "passed" if found["passed"] else "didn't pass"
    print(f"  the try: block {block}, {verdict}; {tracking.outcome(tried)}")
    for run, (hook, records) in enumerate(speed, 1):
        for turn, record in enumerate(records, 1):
            t = record["timings"]
            print(
                f"  run {run}, {hook} the hook, turn {turn}: prompt {t['prompt_n']} tokens at "
                f"{per_second(t['prompt_n'], t['prompt_ms'])} tokens/s; reply "
                f"{t['predicted_n']} tokens at {per_second(t['predicted_n'], t['predicted_ms'])}"
                " tokens/s"
            )
    same = all(
        [r["output_ids"] for r in records] == [r["output_ids"] for r in speed[0][1]]
        for _, records in speed
    )
    print(f"  replies with and without the hook: {'the same' if same else 'different'}")

    at = tried["blocks"][str(block)]
    print(
        f"  the try's sides at block {block}: positive {at['positive']['mean']:.2f}, negative "
        f"{at['negative']['mean']:.2f}, spread {at['spread']:.2f}"
    )
    print("  message  positive before, mean   negative before, mean")
    for k, (p, n) in enumerate(zip(readings["positive"], readings["negative"], strict=True), 1):
        print(
            f"  {k:7}  {tracking.plain(p['before']):>8} {tracking.plain(p['reply_mean']):>8}"
            f"   {tracking.plain(n['before']):>8} {tracking.plain(n['reply_mean']):>8}"
        )
    for which, key in (("before the reply", "before"), ("as reply means", "reply_mean")):
        values = {s: [r[key] for r in readings[s]] for s in readings}
        if all(isinstance(v, int | float) for s in values for v in values[s]):
            difference = mean(values["positive"]) - mean(values["negative"])
            print(f"  the setups' difference {which}: {difference:.2f}")
        else:
            print(f"  the setups' difference {which}: not a finite number")
