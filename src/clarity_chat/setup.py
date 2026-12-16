"""`clarity setup`: a Mac with Apple silicon, from a clone of Clarity to a first chat.

Each step checks its state first and says "already done" when it is, so setup can be run
again after an interruption. In order: the platform, the source setup never made
(refused untouched), the disk, one question with this Mac's memory and the sizes before
anything is downloaded, then llama.cpp's source. The build, the models and the launcher follow.
The Mac's facts, the home folder, the commands run (`run`), the
question's answer (`ask`), what's said (`say`) and git_state are parameters, so the tests
need no Mac, network or git.
"""

from __future__ import annotations

import importlib
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from clarity_chat import steer
from clarity_chat.backends.llama_cpp import server_binary
from clarity_chat.logs import NOT_OWN_CHECKOUT, git_state
from clarity_chat.models import (
    LOCK_FILE,
    _in_root,
    fetched_size,
    folder_weight_size,
    gb,
    is_search_model,
    lock_entry,
    moved_pin,
    read_lock_file,
    refuse_broken_earlier,
    source_weights,
    weight_files,
)
from clarity_chat.models import fetch as fetch_model
from clarity_chat.profiles import (
    LOCAL_LOCK,
    LOCAL_MODELS,
    SAFETENSORS_ROUTE,
    ConfigError,
    ModelEntry,
    ServerConfig,
    check_required_llama_cpp_dir,
    joined,
    load_models,
    load_server_config,
    read_toml,
    shell_folder,
)

GIB = 1024**3
SPARE = 5 * 10**9  # free disk left after everything setup keeps
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
# What each missing piece downloads and keeps, in bytes, for the disk space setup counts
# before it asks to go on. The source: a shallow fetch at the
# pin (its .git) and the checkout; the build: llama-server's build folder. Measured on a
# checkout at the pin (2026-11-22: .git 41 MB, the tree 193 MB, a build 148 MB), rounded up.
# A model keeps what it downloads (the Hugging Face cache) and, for the convert route, its
# GGUF: bge-m3's pickle is 2,271,145,830 bytes (its file on Hugging Face) and its GGUF
# 1,157,671,136 (models.lock), plus its tokenizer. The converter's environment (torch,
# transformers and the rest, in uv's cache and in models/.converter) is an estimate, not
# measured.
SIZES: dict[str, tuple[int, int]] = {
    "source": (50 * 10**6, 250 * 10**6),
    "build": (0, 150 * 10**6),
    "converter": (500 * 10**6, 1_200 * 10**6),
    "bge-m3": (2_300 * 10**6, 3_460 * 10**6),
    # The Q4_0 file is 4,590,807,392 bytes and its tokenizer.json 32,156,428 (Hugging Face);
    # the gguf route keeps both in the Hugging Face cache, nothing more.
    "gemma-4-e4b": (4_630 * 10**6, 4_630 * 10**6),
    # The convert route's two models whose lock entries list no weight files: each
    # downloads the files a fetch takes (its JSON, .safetensors, .txt, .jinja and .model
    # files), which stay in the Hugging Face cache, and keeps its GGUF too. The files at the
    # pinned revision, from Hugging Face's listing (2026-12-08), and the GGUF (models.lock):
    # gpt-oss-20b's come to 13,789,244,452 bytes and its GGUF is 13,792,638,880;
    # SmolLM2-135M-Instruct's 272,496,399 and 270,885,920.
    "gpt-oss-20b": (13_790 * 10**6, 27_590 * 10**6),
    "smollm2-135m-instruct": (273 * 10**6, 545 * 10**6),
    # The hf extra: torch and its packages, as installed (2026-12-03: torch 596 MB,
    # sympy, networkx and the rest about 60 MB), rounded up.
    "torch": (round(steer.TORCH_GB * 1e9), 700 * 10**6),
}
# The models setup fetches, in order: the first chat model, then
# bge-m3, meaning search's embedder.
SETUP_MODELS: tuple[str, ...] = ("gemma-4-e4b", "bge-m3")
# What can change a build from the environment; the build runs without all of it.
BUILD_CHANGERS = re.compile(
    r"(CC|CXX|CFLAGS|CXXFLAGS|CPPFLAGS|LDFLAGS|OBJC|OBJCXX|SDKROOT|MACOSX_DEPLOYMENT_TARGET"
    r"|CMAKE_\w*|GGML_\w*|LLAMA_\w*)"
)
# Getting started's two build lines, N the CPU count; a test checks the doc says
# the same. Setup runs them (cmake_argvs), and says them when it won't build.
BUILD_LINES = (
    "cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release "
    "-DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF",
    "cmake --build vendor/llama.cpp/build --config Release -j N --target llama-server",
)

Runner = Callable[[list[str], dict[str, str]], tuple[int, str]]


@dataclass(frozen=True)
class Mac:
    """What setup checks before it does anything: platform, memory and free disk (bytes)."""

    system: str
    machine: str
    memory: int
    free: int


def this_mac(root: Path) -> Mac:
    if sys.platform == "win32":  # refused at the platform check; Windows has no os.sysconf
        memory = 0
    else:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return Mac(platform.system(), platform.machine(), memory, shutil.disk_usage(root).free)


def run_logged(argv: list[str], env: dict[str, str]) -> tuple[int, str]:
    """A step's command, with its output (stdout and stderr together) kept: the build
    step writes cmake's into clarity-build.log."""
    import subprocess

    done = subprocess.run(
        argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, check=False,
    )  # fmt: skip
    return done.returncode, done.stdout


def check_mac(mac: Mac) -> None:
    """The platform check, before anything runs or is written: `clarity setup` runs it
    before it looks for uv or cmake, so the platform's sentence comes first."""
    if (mac.system, mac.machine) != ("Darwin", "arm64"):
        raise ConfigError(
            f"Setup needs a Mac with Apple silicon; this computer is {mac.system} on "
            f'{mac.machine}. To install by hand, follow "Install by hand" in '
            "docs/getting-started.md."
        )


class Setup:
    def __init__(
        self,
        root: Path,
        mac: Mac,
        run: Runner,
        ask: Callable[[str], str],
        say: Callable[[str], None],
        state: Callable[[Path, dict[str, str]], dict[str, Any]] = git_state,
        *,
        home: Path,  # required, as desktop and uv are: nothing defaults to the real ones
        desktop: Path,
        uv: str,
        cmake: str,
        models: tuple[str, ...] = SETUP_MODELS,
        fetch: Callable[[Path, ModelEntry, ServerConfig], dict[str, Any]] = fetch_model,
        steering: str | None = None,  # `--steering`: one click's maker, fetched last
    ) -> None:
        self.root, self.mac, self.run, self.ask, self.say = root, mac, run, ask, say
        self.state = state
        self.home, self.desktop, self.uv, self.cmake = home, desktop, uv, cmake
        self.models, self.fetch, self.steering = models, fetch, steering
        config = self.config = load_server_config(root)
        self.pin = config.llama_cpp_commit
        # server.toml's folder as written, not resolved: load_server_config follows a link,
        # and setup must see one to leave it alone.
        written = tomllib.loads((root / "server.toml").read_text(encoding="utf-8"))
        self.source = Path(os.path.normpath(root / written["llama_cpp_dir"]))
        # The variable again: the file may have changed since load_server_config checked it.
        check_required_llama_cpp_dir(self.source.resolve(), str(root / "server.toml"))
        self.partial = self.source.parent / f"{self.source.name}.partial"
        self.named = Path(os.path.relpath(self.source, root)).as_posix()  # as a sentence says it
        self.moving: str | None = None  # the commit of a checkout setup made, to move to the pin

    def go(self) -> bool:
        """Every step, in order; a ConfigError says why setup stopped. False when the
        question is declined: nothing was set up."""
        self.check_mac()
        source_done = self.check_source()
        missing = [] if source_done else ["source"]
        built = not self.moving and self.built()  # a move deletes the build with the source
        if not built:
            self.check_build_folder()
            missing.append("build")
        entries = load_models(self.root)
        models = [entries[name] for name in self.models]
        maker = [entries[self.steering]] if self.steering else []
        torch = not steer.torch_installed()
        if not torch:  # the check needs torch; with it, no question counts refused weights
            for model in maker:
                self.refuse_if_too_large(model)
        sizes = {**SIZES, **{m.name: self.weights_size(m.name) for m in maker}}
        own = [*models, *maker]
        fetched, own_names = {m.name for m in own if self.fetched(m)}, {m.name for m in own}
        base = missing

        def count(again: dict[str, Again]) -> tuple[list[ModelEntry], list[str], int, int]:
            """What setup fetches, the pieces missing, and what they download and keep."""
            to_fetch = [m for m in own if m.name in again or m.name not in fetched]
            pieces = [*base, *(m.name for m in to_fetch if m.name not in again)]
            if "convert" in {m.route for m in to_fetch} | {entries[n].route for n in again}:
                pieces.append("converter")  # the converter runs for these
            pieces += ["torch"] if torch else []
            download = sum(sizes[p][0] for p in pieces) + sum(a.download for a in again.values())
            keep = sum(sizes[p][1] for p in pieces) + sum(a.keep for a in again.values())
            return to_fetch, pieces, download, keep

        found = again = self.again(entries)
        to_fetch, missing, download, keep = count(again)
        # Without room for the earlier files, conversions are left, the largest first. A
        # model whose pins moved wouldn't start, so it is never left.
        leavable = sorted((n for n in found if found[n].leavable), key=lambda n: -found[n].keep)
        while (missing or again) and keep + SPARE > self.mac.free and leavable:
            again = {n: a for n, a in again.items() if n != leavable[0]}
            del leavable[0]
            to_fetch, missing, download, keep = count(again)
        if (missing or again) and keep + SPARE > self.mac.free:  # nothing missing keeps nothing
            need = count(found)[3] + SPARE
            raise ConfigError(
                f"Setup needs {gb(need)} GB free for what it still has to keep, with "
                f"5 GB to spare; this disk has {gb(self.mac.free)} GB free."
            )
        if left := [name for name in found if name not in again]:
            self.say(no_room(left, found))
        others = [entries[name] for name in again if name not in own_names]
        move = self.moving and (
            f"llama.cpp moves from {self.moving[:12]} to {self.pin[:12]}: setup fetches its "
            "source again, builds llama-server again, and deletes the old source and build "
            f"({gb(folder_size(self.source))} GB)."
        )
        lines = [*([move] if move else []), *(a.line for a in again.values())]
        estimate = "converter" in missing
        if (missing or again) and not self.agreed(download, keep, lines, estimate):
            self.say("Setup stopped. Nothing was downloaded.")
            return False
        if source_done:
            self.say("llama.cpp's source: already done.")
        else:
            self.fetch_source()
        if built:
            self.say("llama-server: already done.")
        else:
            self.build()
        # In order, torch after setup's own models and the launcher, so a failed install
        # leaves the chat working; a failure stops here, and a run again goes on.
        for model in models:
            self.fetch_or_done(model, to_fetch)
        launcher = self.launcher()
        for model in others:  # a model you have that this release changed
            self.fetch(self.root, model, self.config)
        self.install_torch(torch)
        for model in maker:
            if torch:  # checked before the question when torch was there already
                self.refuse_if_too_large(model)
            self.fetch_or_done(model, to_fetch)
        if launcher:
            self.say(
                "Setup is done. Next time, double-click Clarity.command on your Desktop to "
                "start Clarity, or run the same command again to check the setup."
            )
        else:  # no launcher of setup's own to name
            self.say("Setup is done. Run the same command again to check the setup.")
        return True

    def launcher(self) -> bool:
        """~/Desktop/Clarity.command: three lines, #!/bin/sh (so it
        runs under sh whatever the login shell), `cd` to this folder and
        `exec` uv's absolute path, so it needs no shell profile; `--locked --no-dev`, as the
        install runs it. The lines v0.4.2 to v0.4.5 wrote, for this folder and
        uv, are setup's own and replaced. A file of that name setup
        didn't write, or can't read, is left alone; a Desktop macOS won't let setup write to
        is said. Either way the lines are printed, and setup still ends without an error.
        True when the Desktop's Clarity.command is setup's own, made or already there."""
        run = f"#!/bin/sh\ncd {shlex.quote(str(self.root))}\nexec {shlex.quote(self.uv)} run"
        lines = f"{run} --locked --no-dev clarity ui\n"
        shown = lines.rstrip("\n")
        path = self.desktop / "Clarity.command"
        try:  # Desktop access revoked after the first run makes a launcher unreadable
            # newline="": compared byte for byte, so CRLF line ends aren't setup's own
            text = (
                path.read_text(encoding="utf-8", errors="replace", newline="")
                if path.is_file()
                else ""
            )
            ours = text == lines
            earlier = text == f"{run} clarity ui\n" and not path.is_symlink()
            other = (path.exists() or path.is_symlink()) and not earlier
        except OSError as e:
            self.say(
                "Setup couldn't read the Clarity.command on your Desktop "
                f"({e.strerror or e}), so setup leaves it alone. To start Clarity from a file "
                f"of your own, put these three lines in it:\n{shown}"
            )
            return False
        if ours:
            self.say("Clarity.command on your Desktop: already done.")
            return True
        if other:
            self.say(
                "Your Desktop already has a Clarity.command that setup didn't write, so setup "
                "leaves it alone. To start Clarity from a file of your own, put these three "
                f"lines in it:\n{shown}"
            )
            return False
        try:
            path.write_text(lines, encoding="utf-8", newline="")
            path.chmod(0o755)
        except OSError as e:  # "Don't Allow" at the Desktop prompt, or a managed Mac
            self.say(
                "Setup couldn't write Clarity.command to your Desktop "
                f"({e.strerror or e}). To make the launcher yourself, put these three lines in "
                f"a file named Clarity.command there:\n{shown}"
            )
            return False
        self.say("Made Clarity.command on your Desktop: double-click it to start Clarity.")
        return True

    def fetched(self, model: ModelEntry) -> bool:
        """Its lock entry, and its weights' size against it: never hashed here; a
        changed time is checked again at the start. Official weights as one click checks them.
        A broken earlier list is refused, as a fetch would refuse it after the question."""
        refuse_broken_earlier(self.root, model.name)
        try:
            entry = lock_entry(self.root, model)
            if model.route == SAFETENSORS_ROUTE:
                return source_weights(self.root, entry).is_dir()
            return fetched_size(self.root, entry)
        except ConfigError:
            return False

    def again(self, entries: dict[str, ModelEntry]) -> dict[str, Again]:
        """Each shipped model you have whose pins or conversion this release changed:
        its line for the question, and what fetching or converting it again downloads and
        keeps. A model whose file you deleted, and your own (local/models.toml), are left
        alone, as is a conversion that gives the same bytes or comes from the same llama.cpp
        commit and converter requirements. A broken earlier list is refused, as in
        `fetched`."""
        yours = (
            set(read_toml(self.root / LOCAL_MODELS))
            if (self.root / LOCAL_MODELS).is_file()
            else set()
        )
        local = read_lock_file(self.root / LOCAL_LOCK)["models"]
        shipped = read_lock_file(self.root / LOCK_FILE)["models"]
        found: dict[str, Again] = {}
        for name, model in entries.items():
            entry, new = local.get(name), shipped.get(name)
            if name in yours or not isinstance(entry, dict) or not self.on_disk(entry):
                continue
            gguf = entry.get("gguf") or {}
            key = moved_pin(entry, model)
            if key is None and model.route == "gguf" and gguf.get("sha256") != model.sha256:
                key = "sha256"
            earlier = (
                " and replaces its earlier file: no call replays on it"
                if is_search_model(name)
                else f" and keeps the earlier file ({gb(gguf.get('size', 0))} GB)"
            )
            if key is not None:
                old = gguf.get("sha256") if key == "sha256" else entry.get(key)
                words = key.replace("_", " ")
                was = (
                    f"{name} was fetched at {words} {short(old)}; this release pins "
                    f"{short(getattr(model, key))}."
                    if old is not None
                    else f"{name} was fetched at an earlier release's pins; this release pins "
                    f"{words} {short(getattr(model, key))}."
                )
                download, keep = self.again_size(name, new)
                found[name] = Again(
                    f"{was} Setup fetches it again ({gb(download)} GB)"
                    f"{'' if model.route == SAFETENSORS_ROUTE else earlier}.",
                    download,
                    keep,
                    leavable=False,
                )
                continue
            if model.route != "convert" or not isinstance(new, dict):
                continue
            if (new.get("gguf") or {}).get("sha256") == gguf.get("sha256"):
                continue
            changed = [
                (what, label, (old or {}).get(field), (now or {}).get(field))
                for what, label, old, now, field in (
                    (
                        "llama.cpp",
                        "llama.cpp",
                        entry.get("llama_cpp"),
                        new.get("llama_cpp"),
                        "commit",
                    ),
                    (
                        "the converter's requirements",
                        "converter",
                        entry.get("converter"),
                        new.get("converter"),
                        "requirements_sha256",
                    ),
                )
            ]
            moved = [(what, label, old, now) for what, label, old, now in changed if old != now]
            if not moved:
                continue
            what, label, old, now = moved[0]
            if not is_search_model(name):
                earlier += ", so calls made on it still replay"
            was = (
                f"{name} was converted with {what} {short(old)}; this release converts it with "
                f"{short(now)}."
                if old is not None
                else f"{name} was converted with an earlier release's {label}; this release "
                f"converts it with {what} {short(now)}."
            )
            size = (new.get("gguf") or {}).get("size", 0)
            if self.cached(entry, model, new):
                download, keep, fetching = 0, size, ""
            else:  # the Hugging Face cache no longer holds its weights: a fetch downloads them
                download, keep = self.again_size(name, new)
                fetching = f"downloads its weights ({gb(download)} GB), "
            found[name] = Again(
                f"{was} Setup {fetching}converts it again{earlier}.",
                download,
                keep,
                leavable=not is_search_model(name),  # the search model keeps no earlier file
            )
        for name in found:
            refuse_broken_earlier(self.root, name)
        return found

    def on_disk(self, entry: dict[str, Any]) -> bool:
        """A fetched model's file is still there: its GGUF at its fetched size, or its
        official weights' folder, which a fetch checks file by file."""
        try:
            if entry.get("route") == SAFETENSORS_ROUTE:
                return _in_root(self.root, entry["source_dir"]).is_dir()
            return fetched_size(self.root, entry)
        except (ConfigError, KeyError, TypeError):
            return False

    def cached(self, entry: dict[str, Any], model: ModelEntry, new: dict[str, Any]) -> bool:
        """A conversion's weights are still where its fetch left them: each weight file the
        shipped lock lists, else the files a Transformers start would load, else the one
        file its models.toml names."""
        try:
            folder = _in_root(self.root, entry["source_dir"])
            files = weight_files(new, LOCK_FILE, model.name)
        except (ConfigError, KeyError, TypeError):
            return False
        if files:
            return all((folder / item["file"]).is_file() for item in files)
        if folder_weight_size(folder) is not None:
            return True
        return model.weights is not None and (folder / model.weights).is_file()

    def again_size(self, name: str, new: Any) -> tuple[int, int]:
        """What fetching a model again at this release's pins downloads and keeps: its
        weight files and GGUF in the shipped lock, else SIZES."""
        files = weight_files(new, LOCK_FILE, name) if isinstance(new, dict) else None
        gguf = (new.get("gguf") or {}).get("size") if isinstance(new, dict) else None
        if files is not None:
            download = sum(item["size"] for item in files)
            return download, download + (gguf or 0)
        if gguf is not None and new.get("route") == "gguf":  # the download is the GGUF
            return gguf, gguf
        if name in SIZES:
            return SIZES[name]
        raise ConfigError(
            f"models.lock doesn't list {name}'s files, so setup can't size it. Run clarity "
            f"fetch {name}, then run setup again."
        )

    def weights_size(self, name: str) -> tuple[int, int]:
        """Official weights' download, which the Hugging Face cache keeps: the shipped lock's."""
        size = steer.download_gb(self.root, name)
        if size is None:
            raise ConfigError(f"models.lock doesn't list {name}'s files, so setup can't size it.")
        return round(size * 1e9), round(size * 1e9)

    def refuse_if_too_large(self, model: ModelEntry) -> None:
        """Refuse weights larger than Metal's recommended maximum before they're fetched,
        as one click would refuse to load them, and say the chat can be set up alone. The
        check needs torch: it runs before the question when torch is installed, else after
        the torch step."""
        from clarity_chat.backends.transformers_hf import memory_refusal
        from clarity_chat.models import weight_size

        # The check imports torch, which this process may have just installed: Python
        # caches the listings of the folders it imports from, so they're read again.
        importlib.invalidate_caches()
        size = weight_size(self.root, model.name)
        try:
            refusal = memory_refusal(model.name, size)
        except (ImportError, OSError) as e:  # found but broken
            then = "run this in Clarity's folder, then run clarity setup --steering again"
            raise ConfigError(steer.torch_wont_import(e, then)) from None
        if refusal:
            raise ConfigError(f"{refusal} Run clarity setup without --steering to set up the chat.")

    def fetch_or_done(self, model: ModelEntry, to_fetch: list[ModelEntry]) -> None:
        if model in to_fetch:
            self.fetch(self.root, model, self.config)
        else:
            self.say(f"{model.name}: already done.")

    def install_torch(self, missing: bool) -> None:
        """The hf extra, with the line one click shows, in this folder."""
        if not missing:
            self.say("torch for the Transformers backend: already done.")
            return
        self.say(f"Installing torch for the Transformers backend: {steer.SYNC} …")
        argv = [self.uv, *shlex.split(steer.SYNC)[1:], "--directory", str(self.root)]
        code, output = self.run(argv, dict(os.environ))
        if code != 0:
            last = output.strip().splitlines()[-1] if output.strip() else f"exit {code}"
            raise ConfigError(
                f"Installing torch failed: {last}. Run the same command again: it goes on from "
                "there."
            )
        self.say("torch is installed.")

    def built(self) -> bool:
        """Whether llama-server is there and reports the pin; one from another
        commit is built again, in a build folder setup made (check_build_folder)."""
        try:
            binary = server_binary(self.source)
        except ConfigError:
            return False
        return self.pin.startswith(self.reported(binary) or "?")

    def reported(self, binary: Path) -> str | None:
        """The commit `llama-server --version` says it was built from; None if it can't
        run (a build cut off mid-link leaves a truncated file),
        so it's built again."""
        try:
            _, output = self.run([str(binary), "--version"], self.build_env())
        except OSError:
            return None
        found = re.search(r"commit (\w+)\)", output)
        return found[1] if found else None

    def build_env(self) -> dict[str, str]:
        """cmake's environment: PATH, HOME, TMPDIR and LANG only, so nothing else from the
        user's (CC, CFLAGS, SDKROOT, CMAKE_*, GGML_*, LLAMA_* …) changes the build unseen."""
        env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG") if k in os.environ}
        return {**env, "HOME": str(self.home)}

    def build(self) -> None:
        """llama-server at the pin, with Getting started's two lines and the venv's cmake.
        Its output goes to the build folder's clarity-build.log, which starts with cmake's
        version; a failure, or a binary that doesn't report the pin, is refused naming it."""
        env, build = self.build_env(), self.source / "build"
        log, named = build / "clarity-build.log", f"{self.named}/build/clarity-build.log"
        build.mkdir(parents=True, exist_ok=True)
        _, version = self.run([self.cmake, "--version"], env)
        log.write_text(version, encoding="utf-8")
        dropped = sorted(k for k in os.environ if BUILD_CHANGERS.fullmatch(k))
        if dropped:
            self.say(
                f"The build runs without {joined(dropped)} from your environment, so they "
                "can't change it."
            )
        cmake = version.split()[2] if version.startswith("cmake version ") else "?"
        self.say(
            f"Building llama-server at {self.pin[:12]} with cmake {cmake} (a few minutes; its "
            f"output goes to {named}) …"
        )
        for argv in self.cmake_argvs():
            code, output = self.run(argv, env)
            with log.open("a", encoding="utf-8") as f:
                f.write(f"$ {shlex.join(argv)}\n{output}")
            if code != 0:
                last = output.strip().splitlines()[-1] if output.strip() else f"exit {code}"
                raise ConfigError(
                    f"Building llama-server failed: {last}. Its whole output is in {named}."
                )
        commit = self.reported(server_binary(self.source))
        if not self.pin.startswith(commit or "?"):
            raise ConfigError(
                f"The llama-server setup built reports commit {commit}, not the pinned "
                f"{self.pin[:12]}. The build's output is in {named}."
            )
        self.say("llama-server is built.")

    def cmake_argvs(self) -> list[list[str]]:
        """BUILD_LINES as argvs: the venv's cmake by path, in server.toml's folder."""
        source = "vendor/llama.cpp"
        return [
            [
                self.cmake,
                *(
                    str(self.source / w.removeprefix(source).lstrip("/"))
                    if w.startswith(source)
                    else w
                    for w in words[1:]
                ),
            ]
            for words in build_words()
        ]

    def check_build_folder(self) -> None:
        """A llama-server to build goes only into a build folder setup made, which holds
        clarity-build.log (written before cmake, so an interrupted build resumes) or nothing
        yet, and never through a link, in the folder's path or as build/. Anything else is
        refused untouched, before the question, with Getting started's two lines: it may be the
        user's own build, whose CMakeCache.txt would also outlive the cleared environment."""
        build = self.source / "build"
        if link := self.link_on_the_way():
            thing = link
        elif build.is_symlink():
            thing = f"{self.named}/build is a link to {os.readlink(build)}"
        elif build.exists() and not (build / "clarity-build.log").is_file() and not empty(build):
            thing = f"{self.named}/build holds a build setup didn't make"
        else:
            return
        lines = "\n".join(  # in server.toml's folder, as the argvs are
            shlex.join(w.replace("vendor/llama.cpp", self.named, 1) for w in words)
            for words in build_words()
        )
        raise ConfigError(
            f"llama-server needs building at {self.pin[:12]}, but {thing}, so setup leaves it "
            "alone: it may be your own work. Setup builds only into a build folder it made, "
            "never through a link. To build llama-server yourself, run Getting started's two "
            f"lines in {shell_folder(self.root, self.home)}, then run setup again:\n{lines}"
        )

    def check_mac(self) -> None:
        """The platform check, before anything runs or is written."""
        check_mac(self.mac)

    def link_on_the_way(self) -> str | None:
        """The link on the way to the source folder, as a sentence says it, if there is
        one: setup fetches and builds only in a folder it reaches without a link (the root is
        already resolved)."""
        resolved = self.source.resolve()
        if resolved == self.source:
            return None
        for folder in (self.source, *self.source.parents):
            if folder.is_symlink():
                said = Path(os.path.relpath(folder, self.root)).as_posix()
                return f"{said} is a link to {os.readlink(folder)}"
        return f"{self.named} is in fact {resolved}"  # not met: resolve() follows only links

    def check_source(self) -> bool:
        """Whether server.toml's folder is there at the pin; one setup didn't make is
        refused, untouched (it may be the user's own work)."""
        named, parent = self.named, Path(self.named).parent.as_posix()
        if self.source.is_symlink():  # the rename would replace a link: never touch it
            if not self.source.exists():
                target = os.readlink(self.source)
                raise ConfigError(
                    f"{named} is a link to {target}, which doesn't exist, so setup leaves it "
                    f"alone: it may be your own work. Move it out of {parent}/, then run setup "
                    "again."
                )
            named = f"{self.named} (a link to {self.source.resolve()})"
        if not self.source.exists():
            if link := self.link_on_the_way():  # the fetch would write outside
                raise ConfigError(
                    f"llama.cpp's source needs fetching into {named}, but {link}, so setup "
                    "leaves it alone: it fetches and builds only in a folder it reaches "
                    "without a link. Replace the link with a folder, then run setup again."
                )
            self.check_partial()
            return False
        # Only its own .git: git_state in a plain folder finds the clone around it.
        state = self.state(self.source, self.git_env()) if (self.source / ".git").exists() else {}
        if state.get("commit") is None:
            why = "isn't a git checkout"
        elif state["commit"] != self.pin:
            if state.get("dirty") is False and self.movable(state["commit"]):
                self.moving = state["commit"]
                self.check_partial()
                return False
            why = f"is at commit {state['commit'][:12]}, not the pinned {self.pin[:12]}"
        elif state.get("dirty") is not False:
            why = "has uncommitted changes"
        else:
            return True
        raise ConfigError(
            f"{named} {why}, so setup leaves it alone: it may be your own work. Move it out of "
            f"{parent}/, then run setup again."
        )

    def movable(self, commit: str) -> bool:
        """Whether setup may delete the checkout at `commit` for one at the pin: reached
        without a link, inside Clarity's folder, and as setup's fetch and use leave it."""
        return (
            self.link_on_the_way() is None
            and self.inside(self.source)
            and setup_shape(self.source, commit, self.git_env())
        )

    def inside(self, folder: Path) -> bool:
        """Whether setup may delete `folder`: not a link, and inside Clarity's folder once
        resolved. server.toml can name any folder, so each delete checks."""
        resolved = folder.resolve()
        return (
            not folder.is_symlink() and resolved != self.root and resolved.is_relative_to(self.root)
        )

    def delete(self, folder: Path) -> None:
        """shutil.rmtree on a folder setup made, only where `inside` allows it."""
        if folder.is_symlink():
            why = f"is a link to {os.readlink(folder)}"
        elif not self.inside(folder):
            why = "is outside Clarity's folder"
        else:
            shutil.rmtree(folder)
            return
        named = Path(os.path.relpath(folder, self.root))
        raise ConfigError(
            f"{named.as_posix()} {why}, so setup leaves it alone: it may be your own work. "
            f"Move it out of {named.parent.as_posix()}/, then run setup again."
        )

    def check_partial(self) -> None:
        """The .partial fetch_source deletes is one it started: a folder, not a link,
        either empty (made, then stopped) or with a .git, as `git init` leaves it, and either
        nothing fetched yet (`git rev-parse
        HEAD` fails) or the pin checked out."""
        partial = f"{self.named}.partial"
        if self.partial.is_symlink():
            why = f"is a link to {os.readlink(self.partial)}"
        elif not self.partial.exists():
            return
        elif not self.inside(self.partial):
            why = "is outside Clarity's folder"
        elif empty(self.partial):  # made, then stopped before `git init`
            return
        elif not (self.partial / ".git").exists():
            why = "isn't a fetch setup started (it has no .git)"
        elif str((state := self.state(self.partial, self.git_env())).get("error", "")).startswith(
            NOT_OWN_CHECKOUT
        ):  # a .git git can't read: git init's is a repository, even before a fetch
            why = "isn't a fetch setup started (its .git isn't a git repository of its own)"
        elif (head := state.get("commit")) not in (None, self.pin):
            why = (
                f"isn't a fetch setup started (it's a checkout at commit {head[:12]}, not the "
                f"pinned {self.pin[:12]})"
            )
        else:
            return
        raise ConfigError(
            f"{partial} {why}, so setup leaves it alone: it may be your own work. Move it out "
            f"of {Path(self.named).parent.as_posix()}/, then run setup again."
        )

    def agreed(
        self, download: int, keep: int, lines: Sequence[str] = (), estimate: bool = False
    ) -> bool:
        """The one question, before anything is downloaded, with what the first model and
        the search model used (docs/design.md, "Setup recommends memory"), on every Mac, and
        a line for llama.cpp's move and for each model fetched or converted again. With
        `estimate`, the sizes hold the converter's, which it says is an estimate."""
        converter = (
            " Those figures hold estimates for the tools that convert a model to GGUF: "
            f"{gb(SIZES['converter'][0])} GB of the download and {gb(SIZES['converter'][1])} GB "
            "of what's kept."
            if estimate
            else ""
        )
        # The memory, from llama-server's start logs on a 32 GB Mac (2026-11-22): Gemma 4
        # E4B's buffers took 3,182 MiB on the GPU and 2,242 MiB in host memory (mostly its
        # token and per-layer embeddings, 680 and 1,512 MiB in the GGUF, mapped from the
        # file), and bge-m3's 993 and 808 MiB: 4,175 MiB (4.4 GB) and 3,050 MiB (3.2 GB).
        answer = self.ask(
            f"This Mac has {self.mac.memory // GIB} GB of memory. The first model and the "
            "search model together used about 4.4 GB of GPU memory and about 3.2 GB of other "
            "memory. That was measured on a 32 GB Mac, the only size Clarity has been tested "
            "on.\n"
            f"{''.join(line + chr(10) for line in lines)}"
            f"Setup will download about {gb(download)} GB and keep about {gb(keep)} GB in "
            f"{shell_folder(self.root, self.home)} and your Hugging Face and uv caches."
            f"{converter} Free: {gb(self.mac.free)} GB. Continue? [Y/n] "
        )
        return answer.strip().lower() in ("", "y", "yes")

    def git_env(self) -> dict[str, str]:
        """git with nothing of the user's: no GIT_* variables, and neither the global nor
        the system config, so a url.insteadOf rule can't fetch from elsewhere."""
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self.home),
            "LANG": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
        }

    def fetch_source(self) -> None:
        """llama.cpp at the pin, fetched into .partial and renamed only once git_state says
        it's at the pin and clean. A .partial left by a setup that
        didn't finish is deleted first. A checkout setup made at another commit is deleted
        just before the rename, once its shape is read again."""
        if self.partial.exists():
            self.say(f"Deleting {self.named}.partial, left by a setup that didn't finish.")
            self.delete(self.partial)
        self.say(f"Fetching llama.cpp's source at {self.pin[:12]} …")
        self.partial.mkdir(parents=True)
        where = ["git", "-C", str(self.partial)]
        for step in (
            ["init", "-q"],
            ["fetch", "--depth", "1", "-q", LLAMA_URL, self.pin],
            ["checkout", "--detach", "-q", self.pin],
        ):
            code, output = self.run([*where, *step], self.git_env())
            if code != 0:
                message = output.strip().splitlines()[-1] if output.strip() else f"exit {code}"
                raise ConfigError(
                    f"Fetching llama.cpp's source failed: {message}. Run setup again: it "
                    "starts the fetch over."
                )
        state = self.state(self.partial, self.git_env())  # as the fetch ran
        if state.get("commit") != self.pin or state.get("dirty") is not False:
            raise ConfigError(
                f"llama.cpp's source didn't check out at {self.pin[:12]} cleanly. Run setup "
                "again: it starts the fetch over."
            )
        if self.moving:
            state = self.state(self.source, self.git_env())
            if not (
                state.get("commit") == self.moving
                and state.get("dirty") is False
                and self.movable(self.moving)
            ):
                raise ConfigError(
                    f"{self.named} changed while setup fetched llama.cpp's new source, so setup "
                    "leaves it alone: it may be your own work. Move it out of "
                    f"{Path(self.named).parent.as_posix()}/, then run setup again."
                )
            self.say(f"Deleting {self.named} at {self.moving[:12]}, which setup made.")
            self.delete(self.source)
        self.partial.rename(self.source)
        self.say(f"llama.cpp's source is in {self.named}.")


class Again(NamedTuple):
    """A model setup fetches or converts again: its line in the question, what that
    downloads and keeps, and whether a disk without room may leave it as it is (a
    conversion whose earlier file is kept)."""

    line: str
    download: int
    keep: int
    leavable: bool


def no_room(left: list[str], found: dict[str, Again]) -> str:
    """What setup says of the conversions it leaves for want of room."""
    sized = [f"{name} ({gb(found[name].keep)} GB)" for name in left]
    if len(left) == 1:
        how = (
            f"{sized[0].replace(' (', ' again (', 1)} and keep its earlier file, so setup "
            "leaves it as it is. To convert it later"
        )
    else:
        how = (
            f"{joined(sized)} again and keep their earlier files, so setup leaves them as "
            "they are. To convert them later"
        )
    lines = ", then ".join(f"clarity fetch {name}" for name in left)
    return (
        f"There isn't room to convert {how}, run: {lines}. Or delete a model you don't use, "
        "then run setup again."
    )


def short(value: Any) -> str:
    """A commit or sha256 as a sentence gives it, 12 characters; anything else as it is."""
    text = str(value)
    return text[:12] if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", text) else text


def setup_shape(folder: Path, commit: str, env: dict[str, str]) -> bool:
    """Whether a llama.cpp checkout is as setup's fetch and its use leave it: its own .git
    folder, HEAD detached at `commit`, that one commit in .git/shallow, no ref (a branch, tag
    or stash) and no remote, no tracked file changed or marked to hide a change, and nothing
    untracked or ignored but build/ without a GGUF, __pycache__/ folders of .pyc files, which
    a build and the converter leave, and Finder's .DS_Store files. Every install since setup
    was added has this shape, so it needs no marker file."""
    dot = folder / ".git"
    if dot.is_symlink() or not dot.is_dir():
        return False
    try:
        if not stat.S_ISREG(os.lstat(dot / "shallow").st_mode):  # a pipe would hold the read
            return False
        shallow = (dot / "shallow").read_text(encoding="utf-8").split()
    except OSError:
        return False

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        argv = ["git", "-C", str(folder), "-c", "core.fsmonitor=false", *args]
        return subprocess.run(argv, env=env, capture_output=True, text=True, check=False)

    head = git("rev-parse", "HEAD")
    refs, remotes, files = git("for-each-ref"), git("remote"), git("ls-files", "-v", "-z")
    # The folder's own config can't hide what's untracked: both modes are given.
    status = git("status", "--porcelain", "-z", "--ignored=traditional", "--untracked-files=normal")
    if shallow != [commit] or head.stdout.strip() != commit:  # a branch shows as a ref
        return False
    if any(r.returncode for r in (head, refs, remotes, files, status)):
        return False
    if refs.stdout or remotes.stdout:
        return False
    if any(not f.startswith("H ") for f in files.stdout.split("\0") if f):  # h, S: hidden
        return False
    return all(kept(folder, entry) for entry in status.stdout.split("\0") if entry)


def kept(folder: Path, entry: str) -> bool:
    """An entry of `git status --ignored` that setup's shape allows: build/ at the top
    without a GGUF in it (the move deletes it whole), a __pycache__/ folder at any depth
    that holds only .pyc files, or a Finder .DS_Store file at any depth."""
    if not entry.startswith("!! "):
        return False
    path = entry.removeprefix("!! ")
    if finder_file(folder / path):
        return True
    if path == "build/":
        return not any(
            name.endswith(".gguf")
            for _, _, names in os.walk(folder / path)  # links aren't followed
            for name in names
        )
    if path != "__pycache__/" and not path.endswith("/__pycache__/"):
        return False
    cache = folder / path
    return not cache.is_symlink() and all(
        (file.suffix == ".pyc" and file.is_file() and not file.is_symlink()) or finder_file(file)
        for file in cache.iterdir()
    )


def finder_file(path: Path) -> bool:
    """A .DS_Store file, which Finder writes in a folder it shows: a regular file, not a
    link or a folder."""
    try:
        return path.name == ".DS_Store" and stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def folder_size(folder: Path) -> int:
    """The bytes of the files in a folder, without following links."""
    return sum(
        os.lstat(os.path.join(top, name)).st_size
        for top, _, names in os.walk(folder)
        for name in names
    )


def empty(folder: Path) -> bool:
    """A folder with nothing in it: what setup leaves when it stops between making build/
    or .partial and writing into it, so it's setup's."""
    return folder.is_dir() and not any(folder.iterdir())


def build_words() -> list[list[str]]:
    """BUILD_LINES split into words, with -j the CPU count."""
    n = str(os.cpu_count() or 1)
    return [shlex.split(line.replace("-j N", f"-j {n}")) for line in BUILD_LINES]


def answer(prompt: str) -> str:
    """The question's answer from the terminal; the end of stdin (no terminal under
    `curl | sh`) is "no"."""
    try:
        return input(prompt)
    except EOFError:
        print()
        return "n"


def venv_cmake() -> Path:
    """The cmake of the environment running setup (`uv run --group setup`), by path."""
    return Path(sys.executable).parent / "cmake"


def cmd_setup(root: Path, steering: bool = False) -> int:
    """`clarity setup`, in the terminal: the real Mac, commands and question, the real home
    folder and Desktop. uv's path, for the launcher: `uv run` gives it in UV, else the one
    on PATH; absolute, not resolved, so a link that an update repoints still works."""
    mac = this_mac(root)
    check_mac(mac)
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise ConfigError(
            "Setup can't find uv, which runs Clarity. Install it from its page, "
            "https://docs.astral.sh/uv/, then run setup again."
        )
    cmake = venv_cmake()
    if not cmake.is_file():
        raise ConfigError(
            "Setup needs the cmake in its own environment. Run it as: uv run --group setup "
            "clarity setup"
        )
    home = Path.home()
    done = Setup(
        root, mac, run_logged, answer, print,
        home=home, desktop=home / "Desktop", uv=str(Path(uv).absolute()), cmake=str(cmake),
        models=SETUP_MODELS, steering=steer.SHIPPED_PAIR[0] if steering else None,
    ).go()  # fmt: skip
    return 0 if done else 1  # 1 stops install.sh before it opens a page with no model
