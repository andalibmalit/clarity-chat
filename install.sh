#!/bin/sh
# shellcheck disable=SC2088  # its sentences name ~/Clarity as the user knows it
# Clarity's install command, for a Mac with Apple silicon, 16 GB of free disk and Apple's
# command line tools:
#
#   curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/andalibmalit/clarity-chat/v0.5.3/install.sh | sh
#
# It checks this Mac first and writes nothing until those checks pass. Then it installs uv
# if it's missing (its installer checked by sha256 first), puts Clarity in ~/Clarity at
# this release's tag, or moves an older release there to it, and runs `clarity setup`,
# which asks once before it downloads anything, then the web interface. Run again, it does
# only what's missing.
#
# The whole script is one function, called on its last line, so a download cut short runs
# nothing. Under `curl … | sh` the script itself is sh's input, so setup's question and the
# web interface read the terminal (/dev/tty) instead. uv's installer and git get only HOME
# and PATH; uv and Clarity also get HF_HOME, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE and
# XDG_CACHE_HOME, each only if it's set.
set -eu

VERSION=v0.5.3
REPO_URL=https://github.com/andalibmalit/clarity-chat
UV_VERSION=0.11.19
# The sha256 of https://astral.sh/uv/0.11.19/install.sh, as downloaded on 2026-11-22.
UV_INSTALLER_SHA256=ef8cf0575d37cf3c72e05f153dd72a845a87a7bb9be86184d5fe931b8c426250
# What a whole install keeps (llama.cpp and its build, the converter's environment, Gemma
# 4 E4B, bge-m3, torch, Clarity, uv and Python), about 11 GB: setup's 10.4 GB, and about
# 0.2 GB for uv's binary (47 MB), a uv Python 3.13 (56 MB), Clarity's packages (116 MB
# installed, without the dev group or torch) and its files (16 MB), measured 2026-12-08.
# Plus 5 GB to spare: 16 GB (10^9 bytes, as setup counts) in df -Pk's 1024-byte blocks.
NEED_KB=15625000
GETTING_STARTED=$REPO_URL/blob/$VERSION/docs/getting-started.md
# A release tag: vN.N.N, each number without a leading zero (nine digits at most)
RELEASE_TAG='v(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})'

say() {
    printf '%s\n' "$*"
}

refuse() {
    printf 'clarity install: %s\n' "$*" >&2
    exit 1
}

# uv, with HOME, PATH and each of the four cache variables that's set, even to an empty
# value: the launcher runs from your login shell, so the install must put the models where
# that shell's variables will look for them.
uv_run() {
    env -i HOME="$HOME" PATH="$PATH" \
        ${HF_HOME+"HF_HOME=$HF_HOME"} \
        ${HF_HUB_CACHE+"HF_HUB_CACHE=$HF_HUB_CACHE"} \
        ${HUGGINGFACE_HUB_CACHE+"HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE"} \
        ${XDG_CACHE_HOME+"XDG_CACHE_HOME=$XDG_CACHE_HOME"} \
        "$uv" "$@"
}

# Only a regular file is read: grep would wait on a pipe named pyproject.toml.
is_clarity() {
    [ -f "$1/defaults.toml" ] && [ -f "$1/server.toml" ] && [ -f "$1/pyproject.toml" ] &&
        grep -q '^name = "clarity-chat"' "$1/pyproject.toml" 2>/dev/null
}

# git with none of the user's config (a url.insteadOf there could send a fetch elsewhere),
# never a prompt (a moved repository would ask for a password), no repository found above
# ~/Clarity (a home folder can be one), and no transport but the release URL's.
git_safe() {
    env -i HOME="$HOME" PATH="$PATH" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
        GIT_TERMINAL_PROMPT=0 GIT_CEILING_DIRECTORIES="$HOME" \
        GIT_ALLOW_PROTOCOL="${REPO_URL%%://*}" \
        git "$@"
}

# In ~/Clarity, the folder's own config still applies, so a url.insteadOf there can send
# the fetch elsewhere, though only over the release URL's transport. No hook, file
# monitor, credential helper or password program it names runs.
git_in_clarity() {
    git_safe -C "$HOME/Clarity" -c core.hooksPath=/dev/null -c core.fsmonitor=false \
        -c credential.helper= -c core.askPass= "$@"
}

# The highest release tag among the lines on its input, compared as three numbers; nothing
# if none is a release tag.
highest_release() {
    grep -xE "$RELEASE_TAG" | sed 's/^v//' | sort -t . -k 1,1n -k 2,2n -k 3,3n |
        sed -n '$s/^/v/p'
}

# Whether a Clarity runs from ~/Clarity, in lock_status: its own Python tries the lock,
# without waiting, as instance.hold does, and lets go at once. 0 is not running, 3 is
# running, and anything else means it couldn't tell. A crash leaves the file but no lock on
# it; with no .venv or no lock file, Clarity never ran there.
check_lock() {
    lock_status=0
    venv_python="$HOME/Clarity/.venv/bin/python"
    lock_file="$HOME/Clarity/local/clarity.lock"
    if [ ! -x "$venv_python" ] || [ ! -f "$lock_file" ]; then
        return 0
    fi
    env -i HOME="$HOME" PATH="$PATH" "$venv_python" -I -S -c '
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(3)
' "$lock_file" 2>/dev/null || lock_status=$?
}

# "a", "a and b", "a, b and c", or "a, b, c and N more", from one name a line
some_names() {
    awk 'NR <= 3 { name[NR] = $0 }
        END {
            if (NR > 3) print name[1] ", " name[2] ", " name[3] " and " (NR - 3) " more"
            else if (NR == 3) print name[1] ", " name[2] " and " name[3]
            else if (NR == 2) print name[1] " and " name[2]
            else print name[1]
        }'
}

main() {
    # Setup asks one question, so there must be a terminal to ask on. `true`, not `:`: a
    # redirection that fails on a special builtin like `:` ends a POSIX sh (dash).
    if ! true 2>/dev/null </dev/tty; then
        refuse "The install needs a terminal to ask you one question. Paste the command into Terminal."
    fi
    # Apple silicon only: the one platform `clarity setup` supports, and where every live
    # tier runs.
    system=$(uname -s)
    machine=$(uname -m)
    if [ "$system" != Darwin ] || [ "$machine" != arm64 ]; then
        refuse "Clarity's install command is for a Mac with Apple silicon; this computer is $system on $machine. To install by hand, follow \"Install by hand\" in Getting started: $GETTING_STARTED"
    fi
    # Room for the whole install, before anything is written. Not when ~/Clarity holds
    # Clarity: setup's own check counts what is still to keep.
    clarity="$HOME/Clarity"
    if ! is_clarity "$clarity"; then
        free_kb=$(df -Pk "$HOME" | awk 'NR == 2 { print $4 }')
        case "$free_kb" in  # `[` errors on a word, which counts as false: refuse it first
            '' | *[!0-9]*) refuse "The install couldn't tell how much disk your home folder has free (df said \"$free_kb\"), so it stopped." ;;
        esac
        if [ "$free_kb" -lt "$NEED_KB" ]; then
            refuse "The install needs $((NEED_KB * 1024 / 1000000000)) GB free in your home folder (with 5 GB to spare); it has $((free_kb * 1024 / 1000000000)) GB free. Free some space, then paste the command again."
        fi
    fi
    # Apple's command line tools bring git and the compiler llama.cpp's build needs.
    if ! xcode-select -p >/dev/null 2>&1; then
        xcode-select --install >/dev/null 2>&1 || true
        refuse "Apple's command line tools aren't installed. Their installer has opened: click Install, then paste the command again."
    fi
    # ~/Clarity, read before anything is written. A folder that isn't Clarity is left. One
    # at an older release tag is moved to this one, unless the move could lose something:
    # each refusal leaves the folder as it was and says the way out.
    moving_from=""
    if [ -e "$clarity" ]; then
        if ! is_clarity "$clarity"; then
            refuse "~/Clarity exists and isn't Clarity, so the install leaves it alone. Move or rename it, then paste the command again."
        fi
        # Every tag at its commit, a line each: describe would name only one of several.
        # This release's among them is enough; otherwise the highest release tag counts.
        tags=$(git_in_clarity tag --points-at HEAD 2>/dev/null || true)
        if ! printf '%s\n' "$tags" | grep -qxF "$VERSION"; then
            moving_from=$(printf '%s\n' "$tags" | highest_release)
            if [ -z "$moving_from" ]; then
                refuse "~/Clarity holds Clarity at a commit with no release tag, so the install leaves it alone. It may be your own work. To move it yourself, follow \"Move to a new release\" in Getting started: $GETTING_STARTED#move-to-a-new-release"
            fi
            if [ "$(printf '%s\n%s\n' "$moving_from" "$VERSION" | highest_release)" = "$moving_from" ]; then
                refuse "~/Clarity holds Clarity $moving_from, which is newer than this command's $VERSION. The install doesn't move it back. Paste the newest release's command."
            fi
            # A checkout would carry a change along or stop on it; untracked files are
            # Clarity's own folders (local/, logs/, models/), which no release tracks.
            changed=$(git_in_clarity --no-optional-locks status --porcelain --untracked-files=no)
            if [ -n "$changed" ]; then
                # -z gives each name as it is, unquoted; a rename's old name follows its new
                # one as a field of its own, which is skipped.
                named=$(git_in_clarity --no-optional-locks status --porcelain -z --untracked-files=no |
                    tr '\0' '\n' |
                    awk 'old { old = 0; next } { old = substr($0, 1, 2) ~ /[RC]/; print substr($0, 4) }' |
                    some_names)
                refuse "~/Clarity has changes to Clarity's own files ($named), so the install leaves it at $moving_from. Your chats, documents and models are in folders it never touches. To set your changes aside, run: git -C ~/Clarity -c user.name=Clarity -c user.email=clarity@localhost stash. Then paste this command again, and bring them back with: git -C ~/Clarity stash pop."
            fi
            check_lock
            case "$lock_status" in
                0) ;;
                3) refuse "Clarity is running from ~/Clarity. Quit it, then paste the command again." ;;
                *) refuse "The install couldn't tell if Clarity is running from ~/Clarity: its Python in ~/Clarity/.venv stopped with status $lock_status. ~/Clarity is still at $moving_from. Quit Clarity if it's running. If it isn't, delete ~/Clarity/.venv, then paste the command again. The install makes .venv again with setup's packages, torch included. If you had added the inspect extra, add it back after with: uv sync --directory ~/Clarity --locked --inexact --no-dev --extra inspect." ;;
            esac
            branch=$(git_in_clarity symbolic-ref --quiet --short HEAD || true)
        fi
    fi
    # uv, from its own installer at a pinned version, checked first. A run again in the same
    # window finds the uv it installed before the shell profile is read.
    uv=$(command -v uv || true)
    if [ -z "$uv" ] && [ -x "$HOME/.local/bin/uv" ]; then
        uv="$HOME/.local/bin/uv"
    fi
    if [ -z "$uv" ]; then
        # uv's installer checks its archive's sha256 with sha256sum, and skips the check if
        # it finds none; macOS keeps it in /sbin, which a PATH may leave out.
        installer_path="$PATH:/usr/sbin:/sbin"
        if ! env PATH="$installer_path" sh -c 'command -v sha256sum' >/dev/null 2>&1; then
            refuse "uv's installer can't check its download on this Mac: it needs sha256sum, which this Mac doesn't have. So the install stopped before fetching it. Install uv with Homebrew (brew install uv), which checks its download, then paste the command again."
        fi
        say "Installing uv $UV_VERSION, which runs Clarity (its installer checked by sha256) …"
        # mktemp makes it readable only by you (0600); it's removed on every way out.
        installer=$(mktemp "${TMPDIR:-/tmp}/clarity-uv-installer.XXXXXX")
        trap 'rm -f "$installer"' EXIT
        trap 'exit 130' HUP INT TERM
        curl --proto '=https' --tlsv1.2 -fsSL "https://astral.sh/uv/$UV_VERSION/install.sh" -o "$installer"
        if [ "$(shasum -a 256 "$installer" | cut -d ' ' -f 1)" != "$UV_INSTALLER_SHA256" ]; then
            refuse "uv's installer doesn't match the sha256 this install expects, so the install stopped and ran nothing."
        fi
        env -i HOME="$HOME" PATH="$installer_path" sh "$installer"
        rm -f "$installer"
        trap - EXIT HUP INT TERM
        uv="$HOME/.local/bin/uv"
    fi
    # ~/Clarity at this release's tag: a move fetches the tag from this release's own URL,
    # never from the clone's remote, which could have been edited; the folder's own git
    # config still applies (git_in_clarity says what it can't do). A branch stays where it
    # was; HEAD is detached at the tag, as a fresh install's is.
    if [ -n "$moving_from" ]; then
        say "Moving ~/Clarity from $moving_from to $VERSION …${branch:+ Your branch $branch stays at $moving_from.}"
        say "What changed, and any step to take by hand: $REPO_URL/blob/$VERSION/CHANGELOG.md"
        # Only a shallow clone is fetched shallow: --depth would cut a full one's history off.
        shallow=""
        if [ "$(git_in_clarity rev-parse --is-shallow-repository 2>/dev/null || true)" = true ]; then
            shallow=1
        fi
        if ! fetched=$(git_in_clarity fetch --quiet ${shallow:+--depth} ${shallow:+1} "$REPO_URL" tag "$VERSION" 2>&1); then
            refuse "The install couldn't fetch $VERSION ($(printf '%s\n' "$fetched" | tail -n 1)). ~/Clarity is still at $moving_from. Paste the command again when the network is back."
        fi
        # git's message for a file in the way is several lines, so it's shown whole. A file
        # git ignores where the release tracks one stops it too, rather than being lost.
        if ! git_in_clarity checkout --quiet --detach --no-overwrite-ignore "refs/tags/$VERSION"; then
            refuse "The install couldn't check out $VERSION in ~/Clarity (git's message is above). ~/Clarity is still at $moving_from. Fix what git names, then paste the command again."
        fi
    elif [ -e "$clarity" ]; then
        say "Clarity is already in ~/Clarity; checking its setup."
    else
        say "Putting Clarity $VERSION in ~/Clarity …"
        git_safe clone --depth 1 --branch "$VERSION" "$REPO_URL" "$clarity"
    fi
    cd "$clarity"
    # --inexact: a hand install's extras (--extra hf, the browser group) stay installed.
    # --locked stops at a uv.lock that doesn't match pyproject.toml; --no-dev leaves out the
    # dev group, which only the tests use. After a move, the next paste starts from here.
    synced=0
    uv_run sync --locked --inexact --no-dev --group setup || synced=$?
    if [ "$synced" != 0 ]; then
        if [ -n "$moving_from" ]; then
            refuse "~/Clarity is at $VERSION now, but its packages didn't install (uv's message is above). Fix that, then paste the command again: it goes on from there."
        fi
        exit "$synced"
    fi
    uv_run run --locked --no-dev --group setup clarity setup </dev/tty
    uv_run run --locked --no-dev clarity ui </dev/tty
}

main "$@"
