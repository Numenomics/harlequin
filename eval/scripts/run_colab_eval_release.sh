#!/usr/bin/env bash
# Run a release on a prepared SSH worker. Both repository revisions must be pushed.
set -euo pipefail

REV="${1:?Usage: $0 ENGINE_COMMIT HARLEQUIN_COMMIT [OUT_DIR]}"
HARLEQUIN_REV="${2:?Supply the Harlequin commit as the second argument}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${3:-$SCRIPT_DIR/../.bench_runs/$REV}"
COLAB_HOST="${COLAB_HOST:-colab-cpu}"
for commit in "$REV" "$HARLEQUIN_REV"; do
  [[ "$commit" =~ ^[0-9a-f]{7,64}$ ]] || { echo "Expected a lowercase commit hash" >&2; exit 2; }
done
[[ ! -e "$OUT_DIR" ]] || { echo "Use a fresh output directory" >&2; exit 2; }

cleanup() {
  local rc=$?
  if [[ -n "${COLAB_STOP_CMD:-}" ]]; then
    bash -c "$COLAB_STOP_CMD" || true
  fi
  exit "$rc"
}
trap cleanup EXIT
if [[ -n "${COLAB_START_CMD:-}" ]]; then
  bash -c "$COLAB_START_CMD"
fi

# A separate directory prevents a failed retry from reusing earlier results.
REMOTE_WORK="$(ssh "$COLAB_HOST" 'bash -c "mktemp -d /content/eval.XXXXXXXXXX"')"
[[ "$REMOTE_WORK" =~ ^/content/eval\.[a-zA-Z0-9]+$ ]] || exit 1
echo "Remote work directory $REMOTE_WORK"
ssh "$COLAB_HOST" "bash -s -- $REMOTE_WORK $REV $HARLEQUIN_REV" <<'REMOTE'
set -euo pipefail
cd "$1"
git clone https://github.com/Numenomics/numenomics.git
git clone https://github.com/Numenomics/harlequin.git
cd numenomics
git checkout --detach "$2"
cd ../harlequin
git checkout --detach "$3"
export CARGO_TARGET_DIR="$1/build"
python3 eval/scripts/run_benchmarks.py release "$1/results"
REMOTE
mkdir -p "$OUT_DIR"
scp "$COLAB_HOST:$REMOTE_WORK/results/manifest.json" "$COLAB_HOST:$REMOTE_WORK/results/records.jsonl" "$OUT_DIR/"
mkdir "$OUT_DIR/friends" "$OUT_DIR/vnext_bakeoff"
scp "$COLAB_HOST:$REMOTE_WORK/results/friends/friends_stdout.txt" "$OUT_DIR/friends/"
scp "$COLAB_HOST:$REMOTE_WORK/results/vnext_bakeoff/vnext_vs_v02.json" "$OUT_DIR/vnext_bakeoff/"
python3 "$SCRIPT_DIR/build_release_json.py" --bench-dir "$OUT_DIR" --rev "$REV" --date "$(date -u +%Y-%m-%d)"
