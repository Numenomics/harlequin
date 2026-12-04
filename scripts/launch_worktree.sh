#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/launch_worktree.sh <project_or_branch_name> [worktree_dir]
# Creates an isolated git worktree branched from current HEAD.
# All worktrees automatically share shared/cache/ via git rev-parse --git-common-dir.

if [ $# -lt 1 ]; then
    echo "Usage: $0 <branch_name> [worktree_dir]" >&2
    exit 1
fi

BRANCH="$1"
REPO_ROOT="$(git rev-parse --show-toplevel)"
WORKTREE_DIR="${2:-${REPO_ROOT}/../worktrees/${BRANCH}}"

mkdir -p "$(dirname "${WORKTREE_DIR}")"

if git show-ref --verify --quiet "refs/heads/${BRANCH}"; then
    git worktree add "${WORKTREE_DIR}" "${BRANCH}"
else
    git worktree add -b "${BRANCH}" "${WORKTREE_DIR}"
fi

echo "Worktree ready at: ${WORKTREE_DIR}"
echo "Shared cache resolves to: $(cd "${WORKTREE_DIR}" && uv run python -c 'from shared import get_cache_dir; print(get_cache_dir())')"
