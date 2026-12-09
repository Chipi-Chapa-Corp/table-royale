#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Building stripped replay-only viewer for wasm32-unknown-unknown (wasm-release)..."
cargo build -p viewer --lib --target wasm32-unknown-unknown --profile wasm-release

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "Installing wasm-bindgen-cli 0.2.130..."
  cargo install wasm-bindgen-cli --version 0.2.130 --locked
fi

rm -rf dist
mkdir -p dist/sfx
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir dist \
  --out-name viewer \
  target/wasm32-unknown-unknown/wasm-release/viewer.wasm

cp web/index.html dist/index.html
cp web/app.css dist/app.css
cp web/app.js dist/app.js
cp web/lab.js dist/lab.js
cp web/icons.js dist/icons.js
cp web/sfx/*.mp3 dist/sfx/

echo "WASM bundle ready in $ROOT/dist (ZERO preloaded models, ZERO policy, ZERO portraits in public dist!):"
ls -lh dist/
