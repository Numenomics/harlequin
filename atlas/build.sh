#!/usr/bin/env bash
# Test the Rust core, compile it to WebAssembly, and write the bindings into web/pkg/.
# Needs: rustup target wasm32-unknown-unknown, wasm-bindgen-cli matching Cargo.lock (0.2.130).
set -euo pipefail
cd "$(dirname "$0")/rust"
if [[ "${1:-}" != "--skip-tests" ]]; then
  cargo test --release
fi
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --out-dir ../web/pkg target/wasm32-unknown-unknown/release/atlas_core.wasm
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -O3 --enable-bulk-memory --enable-nontrapping-float-to-int -o ../web/pkg/atlas_core_bg.wasm ../web/pkg/atlas_core_bg.wasm
fi
echo "Built web/pkg/ ($(du -h ../web/pkg/atlas_core_bg.wasm | cut -f1) wasm)"
