"""The install command, install.sh, run as `curl … | sh` runs it: piped into sh,
with stub commands on PATH that record their arguments, their environment and where their
standard input comes from. /dev/tty is swapped, in the copy each test pipes, for a file that
stands for the terminal (or a path that can't be opened, for no terminal), since a test may
run where no terminal can be opened, as in CI or an AI agent's sandbox. HOME is a temporary
folder; nothing is downloaded and nothing touches the real home folder. The real run on a
fresh Mac is done by hand, not here.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO

if sys.platform == "win32":  # pragma: no cover
    pytestmark = pytest.mark.skip(reason="no POSIX sh on Windows")
TERMINAL = "made-up terminal"  # what the file standing for /dev/tty holds

SCRIPT = REPO / "install.sh"
GIB = 1024**3
# The made-up uv installer the curl stub serves: it logs its environment's names and PATH,
# and puts a uv stub in ~/.local/bin. The paths are written in, since the install runs the
# installer with HOME and PATH only.
INSTALLER = """#!/bin/sh
echo "installer-env $(env | cut -d= -f1 | sort | tr '\\n' ' ')" >> "{log}"
echo "installer-path $PATH" >> "{log}"
mkdir -p "$HOME/.local/bin"
cp "{stub_uv}" "$HOME/.local/bin/uv"
"""
SH_SETS = {"PWD", "SHLVL", "_", "OLDPWD"}  # what sh itself puts in a child's environment
# git's whole environment: none of the user's git config, never a prompt, no repository
# above ~/Clarity, and no transport but the release URL's
GIT_ENV = {"HOME", "PATH", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT",
           "GIT_CEILING_DIRECTORIES", "GIT_ALLOW_PROTOCOL"}  # fmt: skip
# The variables that move the Hugging Face cache and uv's own, passed to uv
CACHES = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME")
NEED_KB = 15_625_000  # 16 GB (10^9 bytes, as setup counts) in df -Pk's 1024-byte blocks


class Bench:
    """A made-up Mac for install.sh: its facts, its home folder, its commands' log."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.home = tmp_path / "home"
        self.bin = tmp_path / "bin"
        self.log = tmp_path / "log"
        self.home.mkdir()
        self.bin.mkdir()
        self.log.write_text("", encoding="utf-8")
        self.facts = {"SYSTEM": "Darwin", "MACHINE": "arm64", "MEMORY": str(32 * GIB),
                      "FREE_KB": str(500 * 10**6), "TOOLS": "1"}  # fmt: skip
        # What the git stub answers in ~/Clarity, read from files so that no test's name in
        # a path can match the stub's patterns: the tags at HEAD, a line each; `status
        # --porcelain`'s lines; the branch HEAD is on; whether the clone is shallow; and the
        # error a fetch or a checkout fails with (none: it works).
        self.git = {"TAG": version(), "CHANGED": "", "BRANCH": "", "SHALLOW": "true",
                    "FETCH": "", "CHECKOUT": ""}  # fmt: skip
        self.real_git = False  # the system's git, for the tests with a made-up GitHub
        self.sync_fails = False  # uv sync exits 2, as on a network error
        self.setup_declined = False  # clarity setup exits 1, as when its question is declined
        self.uv_on_path = True
        self.stub_uv = tmp_path / "uv-stub"
        self.installer = INSTALLER.format(stub_uv=self.stub_uv, log=self.log).encode()
        self.served: bytes | None = None  # what the curl stub serves, if not the installer
        self.curl_fails = False
        self.tmp = tmp_path / "tmp"  # mktemp's folder, as Terminal's TMPDIR gives it
        # A sha256sum stub, so uv's installer can check its download whatever this computer
        # has; the test of a Mac without sha256sum takes it away, with the system's.
        self.sha256sum = True
        self.system_path = "/usr/bin:/bin"
        self.env: dict[str, str] = {}  # the user's own variables, beyond HOME, PATH, TMPDIR

    def stub(self, name: str, body: str) -> Path:
        path = self.bin / name
        path.write_text(f"#!/bin/sh\nLOG={self.log}\n{body}", encoding="utf-8")
        path.chmod(0o755)
        return path

    def write_stubs(self) -> None:
        f = self.facts
        self.stub(
            "uname", f'case "$1" in -s) echo {f["SYSTEM"]};; -m) echo {f["MACHINE"]};; esac\n'
        )
        self.stub("sysctl", f"echo {f['MEMORY']}\n")
        self.stub(
            "df",
            "printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'\n"
            f"printf '/dev/disk3s1 900000000 1 {f['FREE_KB']} 1%% /\\n'\n",
        )
        self.stub(
            "xcode-select",
            f'echo "xcode-select $*" >> "$LOG"\n'
            f'[ "$1" = "-p" ] && {{ [ "{f["TOOLS"]}" = 1 ] && exit 0 || exit 2; }}\nexit 0\n',
        )
        installer = self.root / "installer.sh"
        installer.write_bytes(self.installer if self.served is None else self.served)
        self.stub(
            "curl",
            'echo "curl $*" >> "$LOG"\n'
            'out=""; while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\n'
            'echo "curl-mode $(ls -l "$out" | cut -c1-10)" >> "$LOG"\n'
            f'[ "{int(self.curl_fails)}" = 1 ] && {{ echo "curl: (22) made up" >&2; exit 22; }}\n'
            f'cp "{installer}" "$out"\n',
        )
        answers = self.root / "git-answers"
        answers.mkdir(exist_ok=True)
        for name, value in self.git.items():
            (answers / name).write_text(value and f"{value}\n", encoding="utf-8")
        if not self.real_git:
            self.stub(
                "git",
                f"A={answers}\n"
                'echo "git $*" >> "$LOG"\n'
                "echo \"git-env $(env | cut -d= -f1 | sort | tr '\\n' ' ')\" >> \"$LOG\"\n"
                'echo "git-config $GIT_CONFIG_NOSYSTEM $GIT_CONFIG_GLOBAL $GIT_TERMINAL_PROMPT'
                ' $GIT_CEILING_DIRECTORIES $GIT_ALLOW_PROTOCOL" >> "$LOG"\n'
                "for last; do :; done\n"  # the clone's folder is its last argument
                'case " $* " in *" clone "*) mkdir -p "$last"; : > "$last/defaults.toml";'
                ' : > "$last/server.toml";'
                ' printf \'name = "clarity-chat"\\n\' > "$last/pyproject.toml";;'
                ' *" tag --points-at "*) cat "$A/TAG";;'
                ' *" status "*) cat "$A/CHANGED";;'
                ' *" symbolic-ref "*) [ -s "$A/BRANCH" ] || exit 1; cat "$A/BRANCH";;'
                ' *" rev-parse --is-shallow-repository "*) cat "$A/SHALLOW";;'
                ' *" fetch "*) [ -s "$A/FETCH" ] || exit 0; cat "$A/FETCH" >&2; exit 128;;'
                ' *" checkout "*) [ -s "$A/CHECKOUT" ] || exit 0; cat "$A/CHECKOUT" >&2;'
                " exit 1;; esac\n",
            )
        uv = self.stub(
            "uv",
            'echo "uv $*" >> "$LOG"\n'
            'case "$*" in *clarity*) echo "stdin $* $(head -n 1)" >> "$LOG";; esac\n'
            + ('[ "$1" = sync ] && { echo "error: made up" >&2; exit 2; }\n' * self.sync_fails)
            + ('case "$*" in *" clarity setup"*) exit 1;; esac\n' * self.setup_declined)
            + "echo \"env $(env | cut -d= -f1 | sort | tr '\\n' ' ')\" >> \"$LOG\"\n"
            + 'echo "caches'
            + "".join(f" {name}=[${{{name}-unset}}]" for name in CACHES)
            + '" >> "$LOG"\n',
        )
        if not self.uv_on_path:
            uv.rename(self.stub_uv)
        if self.sha256sum:
            self.stub("sha256sum", "exit 0\n")

    def script(self, text: str | None = None, tty: bool = True) -> str:
        """install.sh, with its uv installer's sha256 swapped for the made-up installer's,
        so the check runs against bytes the curl stub serves, and /dev/tty for the file
        that stands for the terminal (or, without `tty`, a path that can't be opened)."""
        if text is None:
            assert SCRIPT.is_file(), "no install.sh"  # in the test: a red fails, not errors
            text = SCRIPT.read_text(encoding="utf-8")
        digest = hashlib.sha256(self.installer).hexdigest()
        text = re.sub(r"UV_INSTALLER_SHA256=\w+", f"UV_INSTALLER_SHA256={digest}", text)
        terminal = self.root / "terminal"
        terminal.write_text(f"{TERMINAL}\n", encoding="utf-8")
        return text.replace("/dev/tty", str(terminal if tty else self.root / "no" / "tty"))

    def run(
        self, text: str | None = None, tty: bool = True, shell: str = "sh", timeout: int = 60
    ) -> subprocess.CompletedProcess:
        """`… | sh`: the script on sh's stdin, as curl's pipe gives it. `shell` is another
        POSIX sh to pipe it into instead (dash, Ubuntu's sh)."""
        self.write_stubs()
        self.tmp.mkdir(exist_ok=True)
        path = f"{self.bin}:{self.system_path}"
        env = {"HOME": str(self.home), "PATH": path, "TMPDIR": str(self.tmp), **self.env}
        # Its working folder is the test's own, so a relative path lands there, not in the
        # checkout (nothing_outside checks).
        return subprocess.run(
            [shell], input=self.script(text, tty), env=env, capture_output=True, text=True,
            timeout=timeout, check=False, cwd=self.root,
        )  # fmt: skip

    def lines(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()

    def ran(self, prefix: str) -> list[str]:
        return [line for line in self.lines() if line.startswith(prefix)]


@pytest.fixture
def bench(tmp_path) -> Bench:
    return Bench(tmp_path)


@pytest.fixture(autouse=True)
def nothing_outside():
    """No test here writes in the checkout: a made-up installer once wrote a file named
    `{log}` there, run unformatted from the checkout's folder."""
    before = set(REPO.iterdir())
    yield
    assert set(REPO.iterdir()) == before, set(REPO.iterdir()) ^ before


def text() -> str:
    assert SCRIPT.is_file(), "no install.sh"
    return SCRIPT.read_text(encoding="utf-8")


def version() -> str:
    """install.sh's VERSION, the release tag it clones."""
    found = re.search(r"\nVERSION=(\S+)\n", text())
    assert found
    return found[1]


# This script, and the checks before a commit (bash, not sh).
@pytest.mark.parametrize(("path", "shell"), [("install.sh", "sh"), ("scripts/check.sh", "bash")])
def test_shellcheck_finds_nothing(path: str, shell: str):
    shellcheck = Path(sys.executable).parent / "shellcheck"
    script = REPO / path
    assert script.read_text(encoding="utf-8")  # read before running, so a missing file fails here
    done = subprocess.run(
        [str(shellcheck), f"--shell={shell}", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_its_version_is_pyproject_s_and_every_curl_is_https_only():
    import tomllib

    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    script = text()
    assert f"\nVERSION=v{version['version']}\n" in script
    assert re.search(r"\nUV_VERSION=\d+\.\d+\.\d+\n", script)
    sha = re.search(r"\nUV_INSTALLER_SHA256=([0-9a-f]{64})\n", script)
    assert sha and len(set(sha[1])) > 1, "UV_INSTALLER_SHA256 isn't a real sha256"
    curls = [line for line in script.splitlines() if re.search(r"\bcurl\b", line.split("#")[0])]
    assert curls and all("--proto '=https' --tlsv1.2" in line for line in curls), curls


@pytest.mark.parametrize("doc", ["README.md", "docs/getting-started.md"])
def test_the_docs_command_fetches_this_script_at_its_own_tag(doc):
    """The release checklist's "install.sh's VERSION and the README's command name the new
    tag", checked: a command naming another tag would fetch another release's script."""
    version = re.search(r"\nVERSION=(\S+)\n", text())
    assert version
    url = "https://raw.githubusercontent.com/andalibmalit/clarity-chat/{}/install.sh"
    commands = re.findall(r"curl .*install\.sh.*", (REPO / doc).read_text(encoding="utf-8"))
    assert commands
    for command in commands:
        assert command.startswith("curl --proto '=https' --tlsv1.2 -fsSL "), command
        assert url.format(version[1]) in command, command


def test_its_body_is_one_function_called_on_the_last_line():
    lines = [line for line in text().splitlines() if line.strip()]
    assert lines[-1] == 'main "$@"'


def test_a_mac_installs_clarity_and_runs_setup_and_the_page_on_the_terminal(bench):
    done = bench.run()
    assert done.returncode == 0, done.stderr
    clarity = bench.home / "Clarity"
    clones = bench.ran("git ")
    assert len(clones) == 1 and "clone --depth 1 --branch v" in clones[0]
    assert clones[0].endswith(str(clarity))
    (git_env,) = bench.ran("git-env ")  # nothing of the user's git, and never a prompt
    assert set(git_env.split()[1:]) - SH_SETS == GIT_ENV, git_env
    # No system or global git config (a url.insteadOf there could send the clone elsewhere),
    # no prompt, no repository found above ~/Clarity (one in the home folder), and only the
    # release URL's transport.
    assert bench.ran("git-config ") == [f"git-config 1 /dev/null 0 {bench.home} https"]
    uv = bench.ran("uv ")
    assert uv == [  # --inexact, so a hand install keeps its extras; no dev
        "uv sync --locked --inexact --no-dev --group setup",  # group, and the lock checked
        "uv run --locked --no-dev --group setup clarity setup",
        "uv run --locked --no-dev clarity ui",
    ]
    stdins = [line for line in bench.ran("stdin ") if " clarity " in line]
    assert len(stdins) == 2
    for line in stdins:  # setup's question and the page read the terminal, not the pipe
        assert line.endswith(TERMINAL), line
    envs = bench.ran("env ")
    assert envs
    for line in envs:  # env -i: only HOME and PATH, and what sh itself sets
        assert set(line.split()[1:]) <= {"HOME", "PATH"} | SH_SETS, line


@pytest.mark.parametrize("given", ["paths", "empty", "unset", "one"])
def test_the_cache_variables_reach_uv_and_nothing_else(bench, given):
    """Each of the four that's set, even to an empty value, reaches
    the three uv commands as it is, so the install puts the models where the launcher, run
    from the login shell, looks for them; one that isn't set isn't passed. git and uv's
    installer get none of them. "one": only HF_HUB_CACHE,
    with a space, quotes, `$` and `*` in it, reaches uv unsplit and unexpanded."""
    if given == "empty":
        bench.env = {name: "" for name in CACHES}
    elif given == "paths":
        bench.env = {name: f"/Users/made up/{name.lower()}" for name in CACHES}
    elif given == "one":
        bench.env = {"HF_HUB_CACHE": """/Users/made up/it's "$HOME" *"""}
    bench.uv_on_path = False  # so uv's installer runs too
    done = bench.run()
    assert done.returncode == 0, done.stderr
    expected = "caches" + "".join(f" {name}=[{bench.env.get(name, 'unset')}]" for name in CACHES)
    assert bench.ran("caches ") == [expected] * 3
    for line in bench.ran("env "):
        assert set(line.split()[1:]) - SH_SETS == {"HOME", "PATH", *bench.env}, line
    (installer,) = bench.ran("installer-env ")
    (git,) = bench.ran("git-env ")
    for line in installer, git:
        assert not set(line.split()) & set(CACHES), line


def test_a_script_cut_off_at_any_line_runs_nothing(bench):
    lines = text().splitlines(keepends=True)
    for cut in range(len(lines)):
        bench.log.write_text("", encoding="utf-8")
        bench.run("".join(lines[:cut]))
        assert bench.lines() == [], (cut, bench.lines())
        assert list(bench.home.iterdir()) == [], cut


@pytest.mark.parametrize("shell", ["sh", "/bin/dash"])
def test_without_a_terminal_it_stops_before_anything(bench, shell):
    """In dash too (Ubuntu's sh is dash, and macOS ships /bin/dash): a
    redirection that fails on `:`, a special builtin, ends a POSIX sh before it says why."""
    done = bench.run(tty=False, shell=shell)
    assert done.returncode != 0
    assert "The install needs a terminal to ask you one question." in done.stderr
    assert bench.lines() == [] and list(bench.home.iterdir()) == []


@pytest.mark.parametrize(
    "fact, value, said",
    [
        ("SYSTEM", "Linux", "is for a Mac with Apple silicon; this computer is Linux on arm64"),
        ("MACHINE", "x86_64", "is for a Mac with Apple silicon; this computer is Darwin on x86_64"),
        ("FREE_KB", "1000", "free in your home folder"),
    ],
    ids=["linux", "intel", "disk"],
)
def test_another_mac_is_refused_with_nothing_written(bench, fact, value, said):
    bench.facts[fact] = value
    done = bench.run()
    assert done.returncode != 0 and said in done.stderr, done.stderr
    assert bench.lines() == [] and list(bench.home.iterdir()) == []


def test_the_refusal_links_getting_started_at_this_release_s_tag(bench):
    """A computer that isn't a Mac with Apple silicon is sent to
    Getting started's "Install by hand", at the tag the script clones; main's copy can be
    another release's, without that section."""
    bench.facts["SYSTEM"] = "Linux"
    done = bench.run()
    url = f"https://github.com/andalibmalit/clarity-chat/blob/{version()}/docs/getting-started.md"
    assert done.returncode != 0 and url in done.stderr, done.stderr
    assert (REPO / "docs" / "getting-started.md").read_text(encoding="utf-8").count(
        "## Install by hand"
    ) == 1


def test_without_the_command_line_tools_it_starts_apple_s_installer_and_stops(bench):
    bench.facts["TOOLS"] = "0"
    done = bench.run()
    assert done.returncode != 0
    assert "click Install, then paste the command again" in done.stderr
    assert bench.ran("xcode-select --install") and not bench.ran("git ") and not bench.ran("uv ")


def test_without_uv_its_installer_is_checked_then_run(bench):
    bench.uv_on_path = False
    done = bench.run()
    assert done.returncode == 0, done.stderr
    (fetch,) = bench.ran("curl ")
    assert "--proto =https --tlsv1.2" in fetch and re.search(
        r"https://astral\.sh/uv/[\d.]+/", fetch
    )
    assert (bench.home / ".local" / "bin" / "uv").is_file()
    (env,) = bench.ran("installer-env ")  # run once, with HOME and PATH only
    assert set(env.split()[1:]) <= {"HOME", "PATH"} | SH_SETS, env
    assert bench.ran("uv sync --locked --inexact --no-dev --group setup")


def test_an_installer_with_another_sha256_is_refused_and_not_run(bench):
    bench.uv_on_path = False
    bench.served = bench.installer.replace(b"mkdir", b"echo made up; mkdir")  # not the pinned
    done = bench.run()
    assert done.returncode != 0
    assert "uv's installer doesn't match the sha256 this install expects" in done.stderr
    assert not (bench.home / ".local").exists() and not bench.ran("uv ") and not bench.ran("git ")
    assert list(bench.tmp.iterdir()) == []  # removed on the way out


def test_uv_s_installer_is_private_while_checked_and_removed_after(bench):
    bench.uv_on_path = False
    assert bench.run().returncode == 0
    assert bench.ran("curl-mode ") == ["curl-mode -rw-------"]  # 0600 from birth (mktemp)
    assert list(bench.tmp.iterdir()) == []


def test_a_download_of_uv_s_installer_that_fails_stops_and_leaves_nothing(bench):
    bench.uv_on_path = False
    bench.curl_fails = True
    done = bench.run()
    assert done.returncode != 0 and "curl: (22) made up" in done.stderr
    assert list(bench.tmp.iterdir()) == []
    assert not (bench.home / ".local").exists() and not bench.ran("uv ") and not bench.ran("git ")


def test_a_clarity_folder_that_isn_t_clarity_is_refused(bench):
    (bench.home / "Clarity").mkdir()
    (bench.home / "Clarity" / "mine.txt").write_text("made up", encoding="utf-8")
    done = bench.run()
    assert done.returncode != 0
    assert "~/Clarity exists and isn't Clarity" in done.stderr
    assert not bench.ran("git ") and not bench.ran("uv ")
    assert sorted(p.name for p in (bench.home / "Clarity").iterdir()) == ["mine.txt"]


def clarity_there(bench: Bench) -> None:
    clarity = bench.home / "Clarity"
    clarity.mkdir()
    for name in ("defaults.toml", "server.toml"):
        (clarity / name).write_text("", encoding="utf-8")
    (clarity / "pyproject.toml").write_text('name = "clarity-chat"\n', encoding="utf-8")


def test_clarity_already_there_goes_straight_to_its_setup(bench):
    clarity_there(bench)
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("Clarity is already in ~/Clarity; checking its setup.\n")
    assert not bench.ran("git clone") and bench.ran(
        "uv run --locked --no-dev --group setup clarity setup"
    )


# --- ~/Clarity at another release: the move, its refusals, and the version compare

GITHUB = "https://github.com/andalibmalit/clarity-chat"
SET_ASIDE = "git -C ~/Clarity -c user.name=Clarity -c user.email=clarity@localhost stash"
BRING_BACK = "git -C ~/Clarity stash pop"


def with_version(release: str) -> str:
    """install.sh as a command for another release."""
    return text().replace(f"\nVERSION={version()}\n", f"\nVERSION={release}\n")


def moving(old: str, new: str, branch: str = "", url: str = GITHUB) -> str:
    """What a move prints before uv runs; `url` is the script's REPO_URL."""
    stays = f" Your branch {branch} stays at {old}." if branch else ""
    return (
        f"Moving ~/Clarity from {old} to {new} …{stays}\n"
        f"What changed, and any step to take by hand: {url}/blob/{new}/CHANGELOG.md\n"
    )


def refused(done: subprocess.CompletedProcess, sentence: str) -> None:
    assert done.returncode != 0
    assert done.stderr.endswith(f"clarity install: {sentence}\n"), done.stderr


def untouched(bench: Bench) -> None:
    """Nothing fetched, checked out or installed: every refusal comes first."""
    assert not [line for line in bench.ran("git ") if " fetch " in line or " checkout " in line]
    assert not bench.ran("uv ") and not bench.ran("curl ")


def test_clarity_at_this_release_goes_to_its_setup(bench):
    """The tags at HEAD include this release's, beside others: nothing to move."""
    clarity_there(bench)
    bench.git["TAG"] = f"v0.0.1\n{version()}\nv9.9.9"
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("Clarity is already in ~/Clarity; checking its setup.\n")
    (tags,) = bench.ran("git ")
    assert tags.startswith(f"git -C {bench.home / 'Clarity'} ") and tags.endswith(
        " tag --points-at HEAD"
    ), tags
    for line in bench.ran("git-env "):
        assert set(line.split()[1:]) - SH_SETS == GIT_ENV, line
    assert bench.ran("uv run --locked --no-dev --group setup clarity setup")


def test_clarity_at_an_older_release_moves_to_this_one(bench):
    """Fetched from the release's own URL, never the clone's remote, which could have
    been edited; checked out detached at the tag; then sync, setup and the page."""
    clarity_there(bench)
    bench.git["TAG"] = "v0.0.1"
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(moving("v0.0.1", version())), done.stdout
    calls = [line.split(" -C ", 1)[1] for line in bench.ran("git ")]
    clarity = str(bench.home / "Clarity")
    (fetch,) = [call for call in calls if " fetch " in call]
    assert fetch.startswith(clarity) and fetch.endswith(
        f" fetch --quiet --depth 1 {GITHUB} tag {version()}"
    ), fetch
    (checkout,) = [call for call in calls if " checkout " in call]
    # --no-overwrite-ignore: a file git ignores where the release tracks one stops it
    assert checkout.endswith(
        f" checkout --quiet --detach --no-overwrite-ignore refs/tags/{version()}"
    ), checkout
    for call in fetch, checkout:  # no hook, file monitor, credential helper or password
        assert (  # program from the folder's own config
            "-c core.hooksPath=/dev/null -c core.fsmonitor=false -c credential.helper= "
            "-c core.askPass= " in call
        ), call
    assert calls.index(fetch) + 1 == calls.index(checkout) == len(calls) - 1
    for line in bench.ran("git-env "):
        assert set(line.split()[1:]) - SH_SETS == GIT_ENV, line
    for line in bench.ran("git-config "):  # only the release URL's transport
        assert line.endswith(" https"), line
    assert bench.ran("uv ") == [
        "uv sync --locked --inexact --no-dev --group setup",
        "uv run --locked --no-dev --group setup clarity setup",
        "uv run --locked --no-dev clarity ui",
    ]


@pytest.mark.parametrize("shell", ["sh", "/bin/dash"])
def test_a_branch_at_the_older_release_is_said_to_stay(bench, shell):
    """A hand clone on a branch: HEAD is detached at the new tag, and the branch is left
    where it was. In dash too, Ubuntu's sh, where CI runs this file."""
    clarity_there(bench)
    bench.git["TAG"], bench.git["BRANCH"] = "v0.0.1", "main"
    done = bench.run(shell=shell)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(moving("v0.0.1", version(), branch="main")), done.stdout


@pytest.mark.parametrize("free_kb", ["1000", str(NEED_KB - 1)], ids=["1-mb", "one-short"])
@pytest.mark.parametrize("tag", ["v0.0.1", "VERSION"], ids=["a-move", "this-release"])
def test_the_disk_floor_isn_t_asked_when_clarity_is_there(bench, free_kb, tag):
    """Setup's own check counts what is still to keep; the floor counts all of it."""
    clarity_there(bench)
    bench.git["TAG"] = tag.replace("VERSION", version())
    bench.facts["FREE_KB"] = free_kb
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert bench.ran("uv run --locked --no-dev --group setup clarity setup")


@pytest.mark.parametrize(
    "tags", ["", "made-up", "v0.4", "v0.4.8-rc1", "release-v0.4.8", "v01.2.3"],
    ids=["none", "a-word", "two-numbers", "a-suffix", "a-prefix", "a-leading-zero"],
)  # fmt: skip
def test_a_commit_with_no_release_tag_is_refused(bench, tags):
    """A tag that isn't vN.N.N counts as none."""
    clarity_there(bench)
    bench.git["TAG"] = tags.replace("VERSION", version())
    done = bench.run()
    refused(
        done,
        "~/Clarity holds Clarity at a commit with no release tag, so the install leaves it "
        'alone. It may be your own work. To move it yourself, follow "Move to a new release" '
        f"in Getting started: {GITHUB}/blob/{version()}/docs/getting-started.md"
        "#move-to-a-new-release",
    )
    untouched(bench)
    assert (REPO / "docs" / "getting-started.md").read_text(encoding="utf-8").count(
        "\n## Move to a new release\n"
    ) == 1


def test_an_install_newer_than_the_command_is_refused(bench):
    clarity_there(bench)
    bench.git["TAG"] = "v9.9.9"
    done = bench.run()
    refused(
        done,
        f"~/Clarity holds Clarity v9.9.9, which is newer than this command's {version()}. "
        "The install doesn't move it back. Paste the newest release's command.",
    )
    untouched(bench)


@pytest.mark.parametrize(
    ("release", "tags", "said"),
    [
        ("v0.4.10", "v0.4.9", "from v0.4.9"),
        ("v0.4.9", "v0.4.10", "newer v0.4.10"),
        ("v1.0.0", "v0.99.99", "from v0.99.99"),
        ("v0.10.0", "v0.9.12", "from v0.9.12"),
        ("v0.4.9", "v0.4.2\nv0.4.10", "newer v0.4.10"),  # the highest counts, not the first
        ("v0.4.9", "v0.4.10\nv0.4.2", "newer v0.4.10"),
        ("v0.4.9", "v0.4.8\nmade-up\nv0.4.7", "from v0.4.8"),
        ("v0.4.1", "v0.4.10", "newer v0.4.10"),  # this release's tag and more isn't it
    ],
    ids=["10-after-9", "back-to-9", "major", "minor", "two-tags", "two-tags-other-order",
         "with-a-word", "version-with-more"],
)  # fmt: skip
def test_versions_compare_as_three_numbers(bench, release, tags, said):
    clarity_there(bench)
    bench.git["TAG"] = tags
    done = bench.run(with_version(release))
    kind, at = said.split()
    if kind == "from":
        assert done.returncode == 0, done.stderr
        assert done.stdout.startswith(moving(at, release)), done.stdout
    else:
        assert f"~/Clarity holds Clarity {at}, which is newer than this command's {release}" in (
            done.stderr
        ), done.stderr
        untouched(bench)


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        (" M server.toml", "server.toml"),
        (" M server.toml\nM  defaults.toml", "server.toml and defaults.toml"),
        (" M a.toml\n M b.toml\n D c.toml", "a.toml, b.toml and c.toml"),
        (" M a\n M b\n M c\n M d\n M e", "a, b, c and 2 more"),
    ],
    ids=["one", "two", "three", "five"],
)  # fmt: skip
def test_changed_files_are_refused_with_the_two_commands(bench, changed, named):
    """Up to three files named, then a count; the command that sets the changes
    aside and the one that brings them back. The real-git test below runs both."""
    clarity_there(bench)
    bench.git["TAG"], bench.git["CHANGED"] = "v0.0.1", changed
    done = bench.run()
    refused(
        done,
        f"~/Clarity has changes to Clarity's own files ({named}), so the install leaves it at "
        "v0.0.1. Your chats, documents and models are in folders it never touches. To set "
        f"your changes aside, run: {SET_ASIDE}. Then paste this command again, and bring them "
        f"back with: {BRING_BACK}.",
    )
    untouched(bench)
    statuses = [line for line in bench.ran("git ") if " status " in line]
    assert [line.split(" --no-optional-locks ")[1] for line in statuses] == [
        "status --porcelain --untracked-files=no",  # whether anything changed
        "status --porcelain -z --untracked-files=no",  # the names, as they are
    ], statuses


def venv_python(clarity: Path) -> None:
    """A .venv/bin/python in ~/Clarity: this Python, as uv's venv links to its own."""
    folder = clarity / ".venv" / "bin"
    folder.mkdir(parents=True)
    (folder / "python").symlink_to(os.path.realpath(sys.executable))


def test_a_running_clarity_is_refused_by_its_own_lock(bench):
    """The lock held here is instance.hold's, so this also holds the script's lock
    path equal to instance.py's: a path that differed would find no lock held."""
    from clarity_chat import instance

    clarity_there(bench)
    venv_python(bench.home / "Clarity")
    bench.git["TAG"] = "v0.0.1"
    with instance.hold(bench.home / "Clarity", "chat"):
        done = bench.run()
    refused(done, "Clarity is running from ~/Clarity. Quit it, then paste the command again.")
    untouched(bench)


@pytest.mark.parametrize("left", ["a-crash-s-files", "no-lock-file", "no-venv"])
def test_a_clarity_that_isn_t_running_is_moved(bench, left):
    """A crash leaves clarity.json and an unheld lock file: not running. Neither a .venv nor
    a lock file means it never ran."""
    from clarity_chat import instance

    clarity = bench.home / "Clarity"
    clarity_there(bench)
    if left != "no-venv":
        venv_python(clarity)
    if left == "a-crash-s-files":
        with instance.hold(clarity, "chat") as held:
            held.info["server"] = {"pid": 1}  # made up: kept, as a run that didn't stop
        assert (clarity / "local" / "clarity.json").is_file()
    bench.git["TAG"] = "v0.0.1"
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(moving("v0.0.1", version())), done.stdout


def test_a_lock_check_that_can_t_tell_is_refused(bench):
    """Clarity's Python stops with neither 0 (not running) nor 3 (running): the install
    can't tell, so it moves nothing."""
    clarity = bench.home / "Clarity"
    clarity_there(bench)
    (clarity / ".venv" / "bin").mkdir(parents=True)
    broken = clarity / ".venv" / "bin" / "python"
    broken.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    broken.chmod(0o755)
    (clarity / "local").mkdir()
    (clarity / "local" / "clarity.lock").write_text("", encoding="utf-8")
    bench.git["TAG"] = "v0.0.1"
    done = bench.run()
    refused(
        done,
        "The install couldn't tell if Clarity is running from ~/Clarity: its Python in "
        "~/Clarity/.venv stopped with status 1. ~/Clarity is still at v0.0.1. Quit Clarity "
        "if it's running. If it isn't, delete ~/Clarity/.venv, then paste the command again. "
        "The install makes .venv again with setup's packages, torch included. If you had added the "
        "inspect extra, add it back after with: uv sync --directory ~/Clarity --locked "
        "--inexact --no-dev --extra inspect.",
    )
    untouched(bench)


def test_a_pyproject_toml_that_isn_t_a_file_isn_t_read(bench):
    """A pipe named pyproject.toml would hold grep, and the install, until something wrote
    to it: only a regular file is read."""
    assert sys.platform != "win32"  # for ty's win32 run: this file is skipped on Windows
    clarity_there(bench)
    pyproject = bench.home / "Clarity" / "pyproject.toml"
    pyproject.unlink()
    os.mkfifo(pyproject)
    try:
        done = bench.run(timeout=15)
    except subprocess.TimeoutExpired:
        done = None
    finally:  # let a grep still waiting on the pipe go: a writer opens it, then closes
        try:
            os.close(os.open(pyproject, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass  # nothing waiting on it
    assert done is not None, "the install waited on the pipe"
    assert done.returncode != 0 and "~/Clarity exists and isn't Clarity" in done.stderr


def test_a_fetch_that_fails_is_refused_with_git_s_last_line(bench):
    """Nothing checked out, nothing installed: the folder stays at its tag."""
    clarity_there(bench)
    bench.git["TAG"] = "v0.0.1"
    bench.git["FETCH"] = "fatal: unable to access the made-up remote\nfatal: made up"
    done = bench.run()
    refused(
        done,
        f"The install couldn't fetch {version()} (fatal: made up). ~/Clarity is still at "
        "v0.0.1. Paste the command again when the network is back.",
    )
    assert not [line for line in bench.ran("git ") if " checkout " in line]
    assert not bench.ran("uv ")


def test_a_checkout_that_fails_is_refused_after_git_s_message(bench):
    """A file in the way: git's message is several lines, its last "Aborting", so it
    is shown whole above the sentence."""
    clarity_there(bench)
    bench.git["TAG"] = "v0.0.1"
    bench.git["CHECKOUT"] = "error: made-up.txt would be overwritten\nAborting"
    done = bench.run()
    assert done.stderr.startswith("error: made-up.txt would be overwritten\nAborting\n")
    refused(
        done,
        f"The install couldn't check out {version()} in ~/Clarity (git's message is above). "
        "~/Clarity is still at v0.0.1. Fix what git names, then paste the command again.",
    )
    assert not bench.ran("uv ")


def test_a_sync_that_fails_after_a_move_says_where_the_folder_is(bench):
    """The checkout moved, so the next paste starts from this release."""
    clarity_there(bench)
    bench.git["TAG"], bench.sync_fails = "v0.0.1", True
    done = bench.run()
    refused(
        done,
        f"~/Clarity is at {version()} now, but its packages didn't install (uv's message is "
        "above). Fix that, then paste the command again: it goes on from there.",
    )
    assert "error: made up\n" in done.stderr
    assert bench.ran("uv ") == ["uv sync --locked --inexact --no-dev --group setup"]


def test_a_sync_that_fails_without_a_move_exits_as_uv_did(bench):
    clarity_there(bench)
    bench.sync_fails = True
    done = bench.run()
    assert done.returncode == 2 and done.stderr == "error: made up\n", done.stderr


def test_a_declined_setup_doesn_t_open_the_page(bench):
    """With no model and no llama-server, the page could only refuse: stop at setup."""
    bench.setup_declined = True
    done = bench.run()
    assert done.returncode == 1, done.stderr
    assert bench.ran("uv run")[-1] == "uv run --locked --no-dev --group setup clarity setup"


# --- the move with real git, offline: a temporary repository stands in for GitHub

GIT = {"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
IDENT = ["-c", "user.name=made-up", "-c", "user.email=m@example.com"]
PIN = re.compile(r'llama_cpp_commit = "[0-9a-f]+"')


def git(folder: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(folder), *args], capture_output=True, text=True, env=GIT, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def github(tmp_path) -> Path:
    """Two made-up releases, v0.0.1 and v0.0.2: the second moves server.toml's pin line, as a
    release does. server.toml is this checkout's, so an edit in [flags] sits as near the pin
    as it does in a real install."""
    origin = tmp_path / "github"
    origin.mkdir()
    server = (REPO / "server.toml").read_text(encoding="utf-8")
    assert PIN.search(server)
    (origin / "server.toml").write_text(server, encoding="utf-8")
    (origin / "defaults.toml").write_text("", encoding="utf-8")
    (origin / "pyproject.toml").write_text('name = "clarity-chat"\n', encoding="utf-8")
    git(origin, "init", "-q")
    git(origin, "add", ".")
    git(origin, *IDENT, "commit", "-q", "-m", "made up")
    git(origin, "tag", "v0.0.1")
    moved = PIN.sub(f'llama_cpp_commit = "{"0123456789ab" * 3}0123"', server)
    (origin / "server.toml").write_text(moved, encoding="utf-8")
    git(origin, *IDENT, "commit", "-q", "-a", "-m", "made up too")
    git(origin, "tag", "v0.0.2")
    return origin


def from_github(bench: Bench, github: Path, release: str = "v0.0.2") -> str:
    """The command for `release`, fetching from the made-up GitHub, with the system's git.
    The user's own git config is in ~/.gitconfig: no identity, and a url.insteadOf that would
    send every fetch from the made-up GitHub elsewhere."""
    bench.real_git = True
    (bench.home / ".gitconfig").write_text(
        "[user]\n\tuseConfigOnly = true\n"
        f'[url "file://{bench.root / "nowhere"}"]\n\tinsteadOf = file://{github}\n',
        encoding="utf-8",
    )
    return with_version(release).replace(f"\nREPO_URL={GITHUB}\n", f"\nREPO_URL=file://{github}\n")


def clone(bench: Bench, github: Path, release: str) -> Path:
    """As a fresh install clones: shallow, detached at the tag."""
    clarity = bench.home / "Clarity"
    git(
        bench.root,
        "clone",
        "-q",
        "--depth",
        "1",
        "--branch",
        release,
        f"file://{github}",
        str(clarity),
    )
    return clarity


def user_runs(bench: Bench, command: str) -> None:
    """A command from a sentence, as the user's shell runs it: their HOME, their git config."""
    subprocess.run(
        ["sh", "-c", command], env={"HOME": str(bench.home), "PATH": "/usr/bin:/bin",
        "GIT_CONFIG_NOSYSTEM": "1"}, capture_output=True, check=True,
    )  # fmt: skip


def test_a_shallow_clone_at_the_older_release_moves_with_real_git(bench, github):
    clarity = clone(bench, github, "v0.0.1")
    done = bench.run(from_github(bench, github))
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(moving("v0.0.1", "v0.0.2", url=f"file://{github}"))
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.2"
    assert git(clarity, "status", "--porcelain") == ""
    assert (
        subprocess.run(  # detached
            ["git", "-C", str(clarity), "symbolic-ref", "-q", "HEAD"], env=GIT, check=False
        ).returncode
        == 1
    )
    assert bench.ran("uv run --locked --no-dev --group setup clarity setup")


def test_a_branch_at_the_older_release_stays_there_with_real_git(bench, github):
    clarity = clone(bench, github, "v0.0.1")
    git(clarity, "switch", "-q", "-c", "mine")
    old = git(clarity, "rev-parse", "HEAD")
    done = bench.run(from_github(bench, github))
    assert done.returncode == 0, done.stderr
    said = moving("v0.0.1", "v0.0.2", branch="mine", url=f"file://{github}")
    assert done.stdout.startswith(said), done.stdout
    assert git(clarity, "rev-parse", "mine") == old
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.2"


def test_the_two_commands_carry_an_edited_server_toml_across_the_move(bench, github):
    """The sentence's commands, run as written in the user's shell, with no git identity:
    an edit in [flags] comes back after the move beside the release's new pin."""
    clarity = clone(bench, github, "v0.0.1")
    server = clarity / "server.toml"
    edited = server.read_text(encoding="utf-8").replace(
        "\nctx-size = 8192\n", "\nctx-size = 4096\n"
    )
    assert edited != server.read_text(encoding="utf-8")
    server.write_text(edited, encoding="utf-8")
    script = from_github(bench, github)
    done = bench.run(script)
    assert done.returncode != 0 and f"run: {SET_ASIDE}." in done.stderr, done.stderr
    user_runs(bench, SET_ASIDE)
    done = bench.run(script)
    assert done.returncode == 0, done.stderr
    user_runs(bench, BRING_BACK)
    after = server.read_text(encoding="utf-8")
    assert "\nctx-size = 4096\n" in after
    assert PIN.findall(after) == PIN.findall((github / "server.toml").read_text(encoding="utf-8"))
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.2"


def test_a_renamed_file_and_a_spaced_name_are_named_as_they_are_with_real_git(bench, github):
    """git's own status for a rename to a name with a space: the file is named once, by its
    new name, without quotes or an arrow. (An untracked defaults.toml takes the old name's
    place, so ~/Clarity still reads as Clarity.)"""
    clarity = clone(bench, github, "v0.0.1")
    git(clarity, "mv", "defaults.toml", "my defaults.toml")
    (clarity / "defaults.toml").write_text("", encoding="utf-8")
    with (clarity / "server.toml").open("a", encoding="utf-8") as f:
        f.write("# mine\n")
    done = bench.run(from_github(bench, github))
    refused(
        done,
        "~/Clarity has changes to Clarity's own files (my defaults.toml and server.toml), "
        "so the install leaves it at v0.0.1. Your chats, documents and models are in folders "
        f"it never touches. To set your changes aside, run: {SET_ASIDE}. Then paste this "
        f"command again, and bring them back with: {BRING_BACK}.",
    )


@pytest.mark.parametrize("case", ["no-tag", "backwards"])
def test_what_it_can_t_move_is_left_as_it_was_with_real_git(bench, github, case):
    clarity = clone(bench, github, "v0.0.2" if case == "backwards" else "v0.0.1")
    if case == "no-tag":
        (clarity / "mine.txt").write_text("made up", encoding="utf-8")
        git(clarity, "add", "mine.txt")
        git(clarity, *IDENT, "commit", "-q", "-m", "made up")
    head = git(clarity, "rev-parse", "HEAD")
    done = bench.run(from_github(bench, github, "v0.0.1" if case == "backwards" else "v0.0.2"))
    said = "no release tag" if case == "no-tag" else "which is newer than this command's v0.0.1"
    assert done.returncode != 0 and said in done.stderr, done.stderr
    assert git(clarity, "rev-parse", "HEAD") == head
    assert git(clarity, "status", "--porcelain") == ""
    assert git(clarity, "tag") == ("v0.0.1" if case == "no-tag" else "v0.0.2")  # nothing fetched


def test_a_repository_in_the_home_folder_isn_t_read_as_clarity_s(bench, github):
    """A Clarity folder without .git (copied, or a download) inside a home folder that is
    itself a repository, as some keep their dotfiles: git must not read the home folder's
    tags as Clarity's, nor fetch into it."""
    home = bench.home
    git(home, "init", "-q")
    (home / "made-up.txt").write_text("made up", encoding="utf-8")
    git(home, "add", "made-up.txt")
    git(home, *IDENT, "commit", "-q", "-m", "made up")
    git(home, "tag", "v0.0.1")
    clarity_there(bench)
    done = bench.run(from_github(bench, github))
    assert done.returncode != 0 and "no release tag" in done.stderr, done.stderr
    assert git(home, "tag") == "v0.0.1" and not (home / "Clarity" / ".git").exists()


def test_a_transport_the_folder_s_config_names_isn_t_used(bench, github):
    """The folder's own config can send the fetch elsewhere with url.insteadOf, even to
    `ext::`, which runs a command. Only the release URL's transport is allowed, so the
    fetch fails there and the command never runs."""
    clarity = clone(bench, github, "v0.0.1")
    ran = bench.root / "ext-ran"
    command = bench.root / "made-up-remote"
    command.write_text(f'#!/bin/sh\n: > "{ran}"\nexit 1\n', encoding="utf-8")
    command.chmod(0o755)
    git(clarity, "config", "protocol.ext.allow", "always")
    git(clarity, "config", f"url.ext::{command}.insteadOf", f"file://{github}")
    done = bench.run(from_github(bench, github))
    assert not ran.exists()
    assert done.returncode != 0 and "couldn't fetch v0.0.2" in done.stderr, done.stderr
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.1"


def test_an_ignored_file_where_the_release_tracks_one_is_kept(bench, github):
    """git's checkout would overwrite a file it ignores without a word; the install stops
    instead, and the file stays as it was."""
    git(github, "switch", "-q", "--detach", "v0.0.2")
    (github / "made-up.txt").write_text("the release's\n", encoding="utf-8")
    git(github, "add", "made-up.txt")
    git(github, *IDENT, "commit", "-q", "-m", "made up")
    git(github, "tag", "v0.0.3")
    clarity = clone(bench, github, "v0.0.1")
    (clarity / ".git" / "info" / "exclude").write_text("made-up.txt\n", encoding="utf-8")
    (clarity / "made-up.txt").write_text("mine\n", encoding="utf-8")
    done = bench.run(from_github(bench, github, "v0.0.3"))
    assert done.returncode != 0 and "couldn't check out v0.0.3" in done.stderr, done.stderr
    assert (clarity / "made-up.txt").read_text(encoding="utf-8") == "mine\n"
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.1"


def test_a_clone_with_its_history_keeps_it_with_real_git(bench, github):
    clarity = bench.home / "Clarity"
    git(bench.root, "clone", "-q", "--branch", "v0.0.1", f"file://{github}", str(clarity))
    assert git(clarity, "rev-parse", "--is-shallow-repository") == "false"
    done = bench.run(from_github(bench, github))
    assert done.returncode == 0, done.stderr
    assert git(clarity, "tag", "--points-at", "HEAD") == "v0.0.2"
    assert git(clarity, "rev-parse", "--is-shallow-repository") == "false"


@pytest.mark.setup
def test_a_clone_of_the_last_public_release_moves_to_the_newest(bench):
    """Against GitHub's real tags: this branch's script, as the command for the newest public
    release, moves a shallow clone of the release before it. uv is stubbed. Seconds."""
    listed = subprocess.run(
        ["git", "ls-remote", "--tags", "--refs", GITHUB], capture_output=True, text=True,
        env=GIT, check=True, timeout=60,
    ).stdout  # fmt: skip
    releases = [
        line.rsplit("/", 1)[1] for line in listed.splitlines()
        if re.fullmatch(r"v\d+\.\d+\.\d+", line.rsplit("/", 1)[1])
    ]  # fmt: skip
    releases.sort(key=lambda tag: tuple(int(part) for part in tag[1:].split(".")))
    before, newest = releases[-2:]
    bench.real_git = True
    clarity = bench.home / "Clarity"
    git(bench.root, "clone", "-q", "--depth", "1", "--branch", before, GITHUB, str(clarity))
    done = bench.run(with_version(newest))
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(moving(before, newest)), done.stdout
    assert git(clarity, "tag", "--points-at", "HEAD") == newest
    assert git(clarity, "status", "--porcelain") == ""


def test_uv_from_an_earlier_run_is_found_without_the_shell_profile(bench):
    """A second run in the same Terminal window, before the shell profile is read
    again, uses ~/.local/bin/uv rather than downloading its installer again."""
    bench.uv_on_path = False
    bench.write_stubs()
    (bench.home / ".local" / "bin").mkdir(parents=True)
    bench.stub_uv.rename(bench.home / ".local" / "bin" / "uv")
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert not bench.ran("curl ") and not bench.ran("installer-env ")
    assert bench.ran("uv sync --locked --inexact --no-dev --group setup")


def test_a_free_disk_figure_that_isn_t_a_number_is_refused(bench):
    """`[` errors on a word, which counts as false, so the check passed."""
    bench.facts["FREE_KB"] = "made-up"
    done = bench.run()
    assert done.returncode != 0
    assert (
        "The install couldn't tell how much disk your home folder has free (df said "
        '"made-up"), so it stopped.' in done.stderr
    ), done.stderr
    assert bench.lines() == [] and list(bench.home.iterdir()) == []


def test_uv_s_required_version_is_the_build_backend_s_range():
    """A uv outside uv_build's range would fetch and run the build backend unhashed
    (uv.lock doesn't lock it); required-version makes such a uv refuse before it runs."""
    import tomllib

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    (backend,) = pyproject["build-system"]["requires"]
    assert backend.startswith("uv_build")
    assert pyproject.get("tool", {}).get("uv", {}).get("required-version") == backend.removeprefix(
        "uv_build"
    )


def test_uv_s_range_reaches_to_1_0():
    """A bound at the next minor would refuse every newer uv
    with uv's bare "Required uv version … does not match"; a newer uv also builds with its
    own backend, so nothing is fetched unhashed. <1 strands nobody before uv 1.0, and uv
    0.11.19 warns about no upper bound, not about this one."""
    import tomllib

    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["build-system"]["requires"] == ["uv_build>=0.11,<1"]
    assert pyproject["tool"]["uv"]["required-version"] == ">=0.11,<1"


# --- the disk floor, memory, and the system folders on uv's installer's PATH


@pytest.mark.parametrize(
    "free_kb, has", [(NEED_KB - 1, 15), (9_765_625, 10)], ids=["one-short", "10-gb"]
)
def test_the_disk_floor_is_16_gb_in_df_s_kib(bench, free_kb, has):
    """df -Pk counts 1024-byte blocks; the sentence's GB are 10^9 bytes, as setup's.
    9,765,625 blocks are exactly 10 GB. One block short of 16 GB is refused: setup itself
    needs about 15.4 GB free for what it keeps, with 5 GB to spare."""
    bench.facts["FREE_KB"] = str(free_kb)
    done = bench.run()
    assert done.returncode != 0
    assert (
        "The install needs 16 GB free in your home folder (with 5 GB to spare); it has "
        f"{has} GB free. Free some space, then paste the command again." in done.stderr
    ), done.stderr
    assert bench.lines() == [] and list(bench.home.iterdir()) == []


def test_exactly_16_gb_free_passes(bench):
    """The floor's edge."""
    bench.facts["FREE_KB"] = str(NEED_KB)
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert bench.ran("uv run --locked --no-dev --group setup clarity setup")


def test_an_8_gb_mac_passes_on_to_setup(bench):
    """No memory floor: setup's question says this Mac's memory instead."""
    bench.facts["MEMORY"] = str(8 * GIB)
    done = bench.run()
    assert done.returncode == 0, done.stderr
    assert bench.ran("uv run --locked --no-dev --group setup clarity setup")


def test_uv_s_installer_runs_with_the_system_folders_on_its_path(bench):
    """uv's installer checks its archive's sha256 with sha256sum, and skips the check
    if it finds none; macOS keeps it in /sbin, which a user's PATH may leave out."""
    bench.uv_on_path = False
    done = bench.run()
    assert done.returncode == 0, done.stderr
    (path,) = bench.ran("installer-path ")
    assert path.endswith(":/usr/sbin:/sbin"), path


def test_without_sha256sum_uv_s_installer_isn_t_fetched_or_run(bench):
    """With no sha256sum on the installer's PATH, it would unpack its download
    unchecked; the install refuses first, having fetched and run nothing. The system's
    folders are copied without sha256sum (on Linux it's in /usr/bin), and the script's
    appended /usr/sbin:/sbin is swapped for an empty folder (macOS keeps it in /sbin)."""
    system, empty = bench.root / "system", bench.root / "empty"
    system.mkdir()
    empty.mkdir()
    for folder in (Path("/usr/bin"), Path("/bin")):
        for tool in folder.iterdir():
            # lexists: a dangling link there (Ubuntu's /usr/bin has some, and /bin is a
            # link to /usr/bin) isn't made twice
            if tool.name != "sha256sum" and not os.path.lexists(system / tool.name):
                (system / tool.name).symlink_to(tool)
    bench.system_path, bench.sha256sum, bench.uv_on_path = str(system), False, False
    done = bench.run(text().replace(":/usr/sbin:/sbin", f":{empty}"))
    assert done.returncode != 0
    assert done.stderr == (
        "clarity install: uv's installer can't check its download on this Mac: it needs "
        "sha256sum, which this Mac doesn't have. So the install stopped before fetching "
        "it. Install uv with Homebrew (brew install uv), which checks its "
        "download, then paste the command again.\n"
    ), done.stderr
    assert not bench.ran("curl ") and not bench.ran("installer-")
    assert not bench.ran("git ") and not bench.ran("uv ")
    assert not (bench.home / ".local").exists() and list(bench.tmp.iterdir()) == []
