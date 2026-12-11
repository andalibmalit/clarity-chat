#!/usr/bin/env bash
# The checks to run before every commit, from Clarity's root:
#   scripts/check.sh
# It runs the checks CI's tests job runs, each on its own: ruff check, ruff format --check and
# ty check, then ty check again as on Windows, stopping at the first that fails. Then it runs
# the offline tests in parallel. Its last lines give HEAD, the trees and the pass count, for a
# commit message's Checks block.
#
# When ruff and ty are clean and pytest has finished, passed or failed (so a commit of failing
# tests can be checked too), it records the index's tree in the git directory, as
# clarity-checked-tree. A pre-commit hook of your own can then refuse a commit whose
# `git write-tree` differs from it, a tree these checks didn't see. It records nothing when
# pytest counted an error, or when the run didn't see exactly the index: a tracked file changed
# and not staged, an untracked file, or the index changed during the run.

# What follows is bash. Under another shell, such as dash as sh, say so rather than fail on it.
[ -n "${BASH_VERSION:-}" ] || { echo "scripts/check.sh: run it with bash, or as scripts/check.sh" >&2; exit 1; }
cd "$(git rev-parse --show-toplevel)" || exit 1
# Run from another git repository, ruff and pytest would check that repository instead.
if [[ ! -f pyproject.toml || ! -d src/clarity_chat ]]; then
  echo "scripts/check.sh: $PWD isn't Clarity's root. Run it in a Clarity checkout."
  exit 1
fi
record=$(git rev-parse --git-path clarity-checked-tree) || exit 1
rm -f "$record"  # a run that stops early leaves no record, not an older one
start_tree=$(git write-tree) || exit 1
# A file of its own, so two runs at once (in two worktrees, say) don't mix their output.
out=$(mktemp "${TMPDIR:-/tmp}/clarity-check.XXXXXX") || exit 1
trap 'rm -f "$out"' EXIT

step() {  # NAME COMMAND...: name it, run it, keep its output, and stop if it fails
  local name=$1
  shift
  echo "$name..."
  if ! "$@" > "$out" 2>&1; then
    cat "$out"
    printf '\nFAILED: %s\n' "$name"
    exit 1
  fi
}

step "ruff check" uv run ruff check
step "ruff format --check" uv run ruff format --check
# ty runs in a fresh environment with the extras CI's tests job installs (hf and inspect) and
# without the browser group, so it sees the same packages CI does, whatever is synced here.
step "ty check" uv run --isolated --extra hf --extra inspect ty check
step "ty check (win32)" uv run --isolated --extra hf --extra inspect ty check --python-platform win32

# pytest exits 0 when every test passed and 1 when some failed. Anything else (interrupted, a
# usage or internal error, no tests) means it didn't finish, and nothing is recorded.
echo "pytest..."
uv run pytest -q -n 8 --dist loadfile > "$out" 2>&1
tests=$?
if (( tests > 1 )); then
  cat "$out"
  printf "\nFAILED: pytest didn't finish (exit %s); nothing recorded\n" "$tests"
  exit 1
fi
(( tests )) && cat "$out"
counts=$(grep -E '[0-9]+ (passed|failed|errors?)' "$out" | tail -1)
# Run in parallel, pytest counts a module that fails to import as an error and finishes, where
# CI's serial run stops. A test whose setup fails is an error too. Neither is a failing test.
errored=0
grep -qE '[0-9]+ errors?( |,|$)' <<< "$counts" && errored=1

# HEAD's tree, and the index's, which is the next commit's tree when every change is staged.
# Unstaged changes and untracked files are counted, since the run saw them too.
unstaged=$(git diff --name-only | wc -l | tr -d ' ')
untracked=$(git ls-files --others --exclude-standard | wc -l | tr -d ' ')
end_tree=$(git write-tree)
echo "HEAD $(git log -1 --format='%h %s')"
echo "HEAD tree $(git rev-parse 'HEAD^{tree}')"
echo "index tree $end_tree ($unstaged tracked files changed and not staged, $untracked untracked)"
if (( unstaged || untracked )); then
  echo "NOT the next commit's tree, and not recorded: stage the change (or move the untracked files out), then run this again"
  git ls-files --others --exclude-standard | head -5 | sed 's/^/  untracked: /'
elif (( errored )); then
  echo "NOT recorded: pytest counted an error, such as a module that fails to import, not only failing tests; fix it, then run this again"
elif [[ $end_tree != "$start_tree" ]]; then
  echo "NOT recorded: the index changed during the run (from $start_tree); run this again"
else
  echo "$end_tree" > "$record"
  echo "recorded for the commit hook: a commit of tree $end_tree"
fi
echo "ruff, ruff format, ty, ty win32: clean"
if (( tests )); then
  echo "pytest FAILED: $counts"
  exit 1
fi
echo "pytest: $counts"
