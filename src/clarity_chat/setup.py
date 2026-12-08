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
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clarity_chat import steer
from clarity_chat.backends.llama_cpp import server_binary
from clarity_chat.logs import NOT_OWN_CHECKOUT, git_state
from clarity_chat.models import fetch as fetch_model
from clarity_chat.models import fetched_size, gb, lock_entry, source_weights
from clarity_chat.profiles import (
    SAFETENSORS_ROUTE,
    ConfigError,
    ModelEntry,
    ServerConfig,
    check_required_llama_cpp_dir,
    load_models,
    load_server_config,
    shell_folder,
)

GIB = 1024**3
SPARE = 5 * 10**9  # free disk left after everything setup keeps
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
# What each missing piece downloads and keeps, in bytes. The source: a shallow
# fetch at the pin (its .git) and the checkout; the build: llama-server's build folder.
# Measured on a checkout at the pin (2026-11-22: .git 41 MB, the tree 193 MB, a
# build 148 MB), rounded up. A model keeps what it
# downloads (the Hugging Face cache) and, for the convert route, its GGUF: bge-m3's pickle
# is 2,271,145,830 bytes (its file on Hugging Face) and its GGUF 1,157,671,136 (models.lock),
# plus its tokenizer. The converter's environment (torch, transformers and the rest, in
# uv's cache and in models/.converter) is an estimate until a fresh-account run
# measures it.
SIZES: dict[str, tuple[int, int]] = {
    "source": (50 * 10**6, 250 * 10**6),
    "build": (0, 150 * 10**6),
    "converter": (500 * 10**6, 1_200 * 10**6),
    "bge-m3": (2_300 * 10**6, 3_460 * 10**6),
    # The Q4_0 file is 4,590,807,392 bytes and its tokenizer.json 32,156,428 (Hugging Face);
    # the gguf route keeps both in the Hugging Face cache, nothing more.
    "gemma-4-e4b": (4_630 * 10**6, 4_630 * 10**6),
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

    def go(self) -> None:
        """Every step, in order; a ConfigError says why setup stopped."""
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
        to_fetch = [m for m in [*models, *maker] if not self.fetched(m)]
        missing += [m.name for m in to_fetch]
        if any(m.route == "convert" for m in to_fetch):  # the converter runs only for these
            missing.append("converter")
        torch = not steer.torch_installed()
        missing += ["torch"] if torch else []
        if not torch:  # the check needs torch; with it, no question counts refused weights
            for model in maker:
                self.refuse_if_too_large(model)
        sizes = {**SIZES, **{m.name: self.weights_size(m.name) for m in maker}}
        download = sum(sizes[piece][0] for piece in missing)
        keep = sum(sizes[piece][1] for piece in missing)
        if missing and keep + SPARE > self.mac.free:  # nothing missing keeps nothing
            raise ConfigError(
                f"Setup needs {gb(keep + SPARE)} GB free for what it still has to keep, with "
                f"5 GB to spare; this disk has {gb(self.mac.free)} GB free."
            )
        move = self.moving and (
            f"llama.cpp moves from {self.moving[:12]} to {self.pin[:12]}: setup fetches its "
            "source again, builds llama-server again, and deletes the old source and build "
            f"({gb(folder_size(self.source))} GB)."
        )
        if missing and not self.agreed(download, keep, move or None):
            self.say("Setup stopped. Nothing was downloaded.")
            return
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
                f"({e.strerror or e}), so it's left alone. To start Clarity from a file of your "
                f"own, put these three lines in it:\n{shown}"
            )
            return False
        if ours:
            self.say("Clarity.command on your Desktop: already done.")
            return True
        if other:
            self.say(
                "Your Desktop already has a Clarity.command that setup didn't write, so it's "
                f"left alone. To start Clarity from a file of your own, put these three lines in "
                f"it:\n{shown}"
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
        changed time is checked again at the start. Official weights as one click checks them."""
        try:
            entry = lock_entry(self.root, model)
            if model.route == SAFETENSORS_ROUTE:
                return source_weights(self.root, entry).is_dir()
            return fetched_size(self.root, entry)
        except ConfigError:
            return False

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
        """llama-server at the pin, with Getting started's two lines and the venv's cmake
        Its output goes to the build folder's clarity-build.log,
        which starts with cmake's version; a failure, or a binary that doesn't report the
        pin, is refused naming it."""
        env, build = self.build_env(), self.source / "build"
        log, named = build / "clarity-build.log", f"{self.named}/build/clarity-build.log"
        build.mkdir(parents=True, exist_ok=True)
        _, version = self.run([self.cmake, "--version"], env)
        log.write_text(version, encoding="utf-8")
        dropped = sorted(k for k in os.environ if BUILD_CHANGERS.fullmatch(k))
        if dropped:
            names = ", ".join(dropped[:-1]) + " and " + dropped[-1] if dropped[1:] else dropped[0]
            self.say(
                f"The build runs without {names} from your environment, so they can't change it."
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

    def agreed(self, download: int, keep: int, move: str | None = None) -> bool:
        """The one question, before anything is downloaded, with what the first model and
        the search model used (docs/design.md, "Setup recommends memory"), on every Mac, and
        llama.cpp's move when there is one."""
        answer = self.ask(
            f"This Mac has {self.mac.memory // GIB} GB of memory. The first model and the "
            "search model together used about 4.4 GB of GPU memory and about 3.2 GB of other "
            "memory. That was measured on a 32 GB Mac, the only size Clarity has been tested "
            "on.\n"
            f"{move + chr(10) if move else ''}"
            f"Setup will download about {gb(download)} GB and keep about {gb(keep)} GB in "
            f"{shell_folder(self.root, self.home)} and your Hugging Face and uv caches. Free: "
            f"{gb(self.mac.free)} GB. Continue? [Y/n] "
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


def setup_shape(folder: Path, commit: str, env: dict[str, str]) -> bool:
    """Whether a llama.cpp checkout is as setup's fetch and its use leave it: its own .git
    folder, HEAD detached at `commit`, that one commit in .git/shallow, no ref (a branch, tag
    or stash) and no remote, no tracked file changed or marked to hide a change, and nothing
    untracked or ignored but build/ and __pycache__/ folders of .pyc files, which a build and
    the converter leave. Every install since setup was added has this shape, so it needs no
    marker file."""
    dot = folder / ".git"
    if dot.is_symlink() or not dot.is_dir():
        return False
    try:
        shallow = (dot / "shallow").read_text(encoding="utf-8").split()
    except OSError:
        return False

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        argv = ["git", "-C", str(folder), "-c", "core.fsmonitor=false", *args]
        return subprocess.run(argv, env=env, capture_output=True, text=True, check=False)

    head, detached = git("rev-parse", "HEAD"), git("symbolic-ref", "-q", "HEAD")
    refs, remotes, files = git("for-each-ref"), git("remote"), git("ls-files", "-v", "-z")
    # The folder's own config can't hide what's untracked: both modes are given.
    status = git("status", "--porcelain", "-z", "--ignored=traditional", "--untracked-files=normal")
    if shallow != [commit] or head.stdout.strip() != commit or detached.returncode != 1:
        return False
    if any(r.returncode for r in (head, refs, remotes, files, status)):
        return False
    if refs.stdout or remotes.stdout:
        return False
    if any(not f.startswith("H ") for f in files.stdout.split("\0") if f):  # h, S: hidden
        return False
    return all(kept(folder, entry) for entry in status.stdout.split("\0") if entry)


def kept(folder: Path, entry: str) -> bool:
    """An entry of `git status --ignored` that setup's shape allows: build/ at the top, or a
    __pycache__/ folder at any depth that holds only .pyc files."""
    if not entry.startswith("!! "):
        return False
    path = entry.removeprefix("!! ")
    if path == "build/":
        return True
    if path != "__pycache__/" and not path.endswith("/__pycache__/"):
        return False
    cache = folder / path
    return not cache.is_symlink() and all(
        file.suffix == ".pyc" and file.is_file() and not file.is_symlink()
        for file in cache.iterdir()
    )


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
            "Setup can't find uv, which starts Clarity. Install it as Getting started says, "
            "then run setup again."
        )
    cmake = venv_cmake()
    if not cmake.is_file():
        raise ConfigError(
            "Setup needs the cmake in its own environment. Run it as: uv run --group setup "
            "clarity setup"
        )
    home = Path.home()
    Setup(
        root, mac, run_logged, answer, print,
        home=home, desktop=home / "Desktop", uv=str(Path(uv).absolute()), cmake=str(cmake),
        models=SETUP_MODELS, steering=steer.SHIPPED_PAIR[0] if steering else None,
    ).go()  # fmt: skip
    return 0
