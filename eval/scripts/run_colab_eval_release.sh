#!/usr/bin/env bash
# Reproducible single-command runner for Numenomics Eval Dashboard releases.
# Spins up a standardized Colab CPU worker (8 vCPU x86_64, 50 GiB RAM), runs all
# benchmark suites at a given numenomics git rev, downloads outputs, rebuilds
# web/data/releases/<rev>.json, and stops the Colab session cleanly on exit.
#
# Usage:
#   ./harlequin/eval/scripts/run_colab_eval_release.sh <numenomics-git-rev> [out-dir]
#
# Environment overrides:
#   COLAB_HOST        SSH host alias for the Colab CPU worker (default: colab-cpu)
#   COLAB_START_CMD   Optional command to start/attach the Colab runtime
#   COLAB_STOP_CMD    Optional command to stop the Colab runtime
#   NUMEN_REPO_URL    Git remote URL for numenomics
#   LEAN_THEOREMS     Audited Lean 4 theorem count (default: 295)

set -euo pipefail

REV="${1:?Usage: $0 <numenomics-git-rev> [out-dir]}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${2:-${EVAL_DIR}/.bench_runs/${REV}}"
COLAB_HOST="${COLAB_HOST:-colab-cpu}"
NUMEN_REPO_URL="${NUMEN_REPO_URL:-https://github.com/Numenomics/numenomics.git}"
LEAN_THEOREMS="${LEAN_THEOREMS:-295}"
REMOTE_WORK="/content/work/eval_${REV}"

cleanup() {
  local rc=$?
  if [[ -n "${COLAB_STOP_CMD:-}" ]]; then
    echo "[colab] Stopping Colab session..."
    eval "${COLAB_STOP_CMD}" || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

if [[ -n "${COLAB_START_CMD:-}" ]]; then
  echo "[colab] Starting standardized Colab CPU worker (8 vCPU x86_64, 50 GiB RAM)..."
  eval "${COLAB_START_CMD}"
fi

mkdir -p "${OUT_DIR}"/{atlas,vnext_bakeoff,friends,paper_evals}

echo "[colab] Verifying worker hardware & checking out numenomics@${REV}..."
ssh "${COLAB_HOST}" "bash -lc '
  set -euo pipefail
  echo \"CPU: \$(nproc) cores (\$(uname -m))\"
  free -h | awk \"/Mem:/ {print \\\"RAM: \\\" \\\$2}\"
  mkdir -p ${REMOTE_WORK}
  if [[ ! -d ${REMOTE_WORK}/numenomics/.git ]]; then
    git clone ${NUMEN_REPO_URL} ${REMOTE_WORK}/numenomics
  fi
  cd ${REMOTE_WORK}/numenomics
  git fetch --all --tags
  git checkout -f ${REV}
'"

echo "[colab] Running Suite 1: Harlequin Inference Atlas (17x18, eps=0.10 & eps=0.04)..."
ssh "${COLAB_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_WORK}/numenomics
  cargo run --release --manifest-path benchmarks/atlas_sota/Cargo.toml -- \
    --out ${REMOTE_WORK}/atlas_raw.tsv
  cargo run --release --manifest-path benchmarks/atlas_sota/Cargo.toml -- \
    --methods vnext --eps 0.04 --out ${REMOTE_WORK}/atlas_vnext_eps004_raw.tsv
'"

echo "[colab] Running Suite 2: High-D vnext_bakeoff (7 targets, 3 seeds)..."
ssh "${COLAB_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_WORK}/numenomics
  python3 benchmarks/vnext_bakeoff/score_vnext_bakeoff.py \
    --out-json ${REMOTE_WORK}/vnext_vs_v02.json
'"

echo "[colab] Running Suite 3: Friends Benchmark (5 classical + 2 real NN/BNN)..."
ssh "${COLAB_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_WORK}/numenomics
  cargo run --release --manifest-path benchmarks/friends_benchmark/Cargo.toml \
    > ${REMOTE_WORK}/friends_stdout.txt 2> ${REMOTE_WORK}/friends_stderr.txt
'"

echo "[colab] Running Suite 4: Paper & Locked OOD Suites (24 targets, 3 seeds)..."
ssh "${COLAB_HOST}" "bash -lc '
  set -euo pipefail
  cd ${REMOTE_WORK}/numenomics
  cargo run --release --manifest-path benchmarks/paper_evals/Cargo.toml -- \
    --suite all --seeds 3 --timeout-secs 30 --json-out ${REMOTE_WORK}/paper_evals.json \
    > ${REMOTE_WORK}/paper_evals_stdout.txt 2> ${REMOTE_WORK}/paper_evals_stderr.txt
'"

echo "[colab] Downloading benchmark artifacts to ${OUT_DIR}..."
scp "${COLAB_HOST}:${REMOTE_WORK}/atlas_raw.tsv" "${OUT_DIR}/atlas/atlas_raw.tsv"
scp "${COLAB_HOST}:${REMOTE_WORK}/atlas_vnext_eps004_raw.tsv" "${OUT_DIR}/atlas/atlas_vnext_eps004_raw.tsv"
scp "${COLAB_HOST}:${REMOTE_WORK}/vnext_vs_v02.json" "${OUT_DIR}/vnext_bakeoff/vnext_vs_v02.json"
scp "${COLAB_HOST}:${REMOTE_WORK}/friends_stdout.txt" "${OUT_DIR}/friends/friends_stdout.txt"
scp "${COLAB_HOST}:${REMOTE_WORK}/friends_stderr.txt" "${OUT_DIR}/friends/friends_stderr.txt"
scp "${COLAB_HOST}:${REMOTE_WORK}/paper_evals.json" "${OUT_DIR}/paper_evals/paper_evals.json"
scp "${COLAB_HOST}:${REMOTE_WORK}/paper_evals_stdout.txt" "${OUT_DIR}/paper_evals/paper_evals_stdout.txt"
scp "${COLAB_HOST}:${REMOTE_WORK}/paper_evals_stderr.txt" "${OUT_DIR}/paper_evals/paper_evals_stderr.txt"

echo "[local] Building release JSON for ${REV}..."
python3 "${SCRIPT_DIR}/build_release_json.py" \
  --bench-dir "${OUT_DIR}" \
  --rev "${REV}" \
  --date "$(date -u +%Y-%m-%d)" \
  --lean-theorems "${LEAN_THEOREMS}"

echo "[done] Release ${REV} ready in ${EVAL_DIR}/web/data/releases/${REV}.json"
