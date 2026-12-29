#!/usr/bin/env bash
# Test the atlas core and build it for wasm32-unknown-unknown against a LOCAL
# numenomics checkout.
#
# Usage:
#   NUMENOMICS_PATH=/path/to/numenomics ./check-wasm-against-local-numenomics.sh [--bindgen]
# Add --bindgen to refresh the ignored web/pkg bindings for a local preview.
#
# Every `numenomics-*` dependency is bound to the matching crate under
# $NUMENOMICS_PATH, and the Cargo `--config patch.crates-io...` overrides
# for those crates are passed to both cargo invocations.
#
# Why the scratch copy? Cargo ignores `[patch]` tables coming from config files
# and still tries to load the pinned git source — which fails while the pinned
# rev is ahead of what is pushed. So this script copies `rust/` to a scratch
# directory, rewrites the git dependencies to `path` dependencies on the local
# checkout there (the repository itself is never modified), and runs the tests
# and the wasm build in the copy.
set -euo pipefail

NUMENOMICS_PATH="${NUMENOMICS_PATH:-/content/numenomics}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ ! -d "$NUMENOMICS_PATH/crates" ]]; then
  echo "error: $NUMENOMICS_PATH does not look like a numenomics checkout (no crates/ directory)" >&2
  exit 1
fi

# Cargo --config patches for every numenomics-* crate present locally.
PATCHES=()
for crate in \
  numenomics-core \
  numenomics-diag \
  numenomics-algo \
  numenomics-gpu \
  numenomics-cascade \
  numenomics-ir \
  numenomics-kernels \
  numenomics-model \
  numenomics-passes \
  numenomics-sbi
do
  dir="$NUMENOMICS_PATH/crates/$crate"
  if [[ -f "$dir/Cargo.toml" ]]; then
    PATCHES+=(--config "patch.crates-io.${crate}.path = \"${dir}\"")
  else
    echo "warning: $dir/Cargo.toml not found; skipping patch for $crate" >&2
  fi
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/rust"
cp -r "$ROOT/rust/." "$WORK/rust/"
rm -rf "$WORK/rust/target" "$WORK/rust/Cargo.lock"

# Rewrite the numenomics crates.io or git dependencies to path dependencies on the local checkout.
python3 - "$WORK/rust/Cargo.toml" "$NUMENOMICS_PATH" <<'PY'
import pathlib, re, sys

toml_path, num_path = pathlib.Path(sys.argv[1]), sys.argv[2]
text = toml_path.read_text()

def repl_table(m):
    crate, extra = m.group(2), m.group(3) or ""
    return f'{crate} = {{ path = "{num_path}/crates/{crate}"{extra} }}'

def repl_str(m):
    crate = m.group(2)
    return f'{crate} = {{ path = "{num_path}/crates/{crate}" }}'

text2 = re.sub(
    r'^(\s*)(numenomics-[\w-]+)\s*=\s*\{[^}]*?(,\s*default-features\s*=\s*false)?\s*\}',
    repl_table,
    text,
    flags=re.M,
)
text2 = re.sub(
    r'^(\s*)(numenomics-[\w-]+)\s*=\s*"[^"]+"',
    repl_str,
    text2,
    flags=re.M,
)
if text2 == text:
    sys.exit("error: no numenomics dependencies found to rewrite in Cargo.toml")
toml_path.write_text(text2)
PY

cd "$WORK/rust"

echo "== cargo test --release (against $NUMENOMICS_PATH) =="
cargo test --release "${PATCHES[@]}"

echo "== cargo build --release --target wasm32-unknown-unknown (against $NUMENOMICS_PATH) =="
cargo build --release --target wasm32-unknown-unknown "${PATCHES[@]}"

if [[ "${1:-}" == "--bindgen" ]]; then
  wasm-bindgen --target web --no-typescript --out-dir "$ROOT/web/pkg" \
    "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/atlas_core.wasm"
fi

echo "OK: contract tests passed and the wasm32-unknown-unknown build succeeded against $NUMENOMICS_PATH"
