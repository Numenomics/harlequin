#!/usr/bin/env bash
# Test the Rust core, compile it to WebAssembly, and write the bindings into web/pkg/.
# Needs: Python 3, rustup target wasm32-unknown-unknown, wasm-bindgen-cli matching Cargo.lock (0.2.130).
set -euo pipefail
cd "$(dirname "$0")/rust"
if [[ "${1:-}" != "--skip-tests" ]]; then
  # Keep opt-level=3 and debug_assertions=false (critical for faer/MCMC speed)
  # while skipping fat LTO and single-CGU codegen for the throwaway host test binary.
  # The shipped wasm32 artifact below still uses full [profile.release] LTO.
  CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo test --release
fi
cargo build --release --target wasm32-unknown-unknown
# Cargo may use a shared target directory configured outside this repository.
target_dir="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')"
wasm-bindgen --target web --no-typescript --out-dir ../web/pkg "$target_dir/wasm32-unknown-unknown/release/atlas_core.wasm"
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int -o ../web/pkg/atlas_core_bg.wasm ../web/pkg/atlas_core_bg.wasm
fi
echo "Built web/pkg/ ($(du -h ../web/pkg/atlas_core_bg.wasm | cut -f1) wasm)"
