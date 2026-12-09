#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${REMOTE:-kitkat@server.local}"
REMOTE_DIR="${REMOTE_DIR:-/home/kitkat/apps/table-royale}"

cd "$ROOT"

if [[ ! -f dist/viewer_bg.wasm ]]; then
  echo "dist/viewer_bg.wasm missing — run tools/build_wasm.sh first."
  exit 1
fi
if [[ ! -f target/x86_64-unknown-linux-musl/release/arena_runner ]]; then
  echo "arena_runner musl binary missing — build it first."
  exit 1
fi

# Stage server-private assets (binary runner + fighter GLBs + portraits + banners + DNA policy)
rm -rf server/assets server/arena_runner
mkdir -p server/assets/fighters server/assets/portraits server/assets/banners server/assets/policies
cp target/x86_64-unknown-linux-musl/release/arena_runner server/arena_runner
chmod +x server/arena_runner
for d in assets/fighters/*/; do
  fid="$(basename "$d")"
  mkdir -p "server/assets/fighters/$fid"
  cp "$d/model.glb" "server/assets/fighters/$fid/model.glb"
done
cp web/portraits/*.webp server/assets/portraits/
cp assets/arena/banners/*.jpg server/assets/banners/
cp assets/policies/dna_4fighters.json server/assets/policies/dna_4fighters.json

ssh "$REMOTE" "mkdir -p '$REMOTE_DIR/tailscale/config' '$REMOTE_DIR/dist'"
rsync -az --delete \
  --exclude '.env' \
  compose.yml \
  Containerfile \
  Caddyfile \
  server \
  tailscale \
  dist \
  "$REMOTE:$REMOTE_DIR/"

ssh "$REMOTE" "
  if ! pm3 view table-royale >/dev/null 2>&1; then
    pm3 create '$REMOTE_DIR' --name table-royale --local -y
    pm3 enable table-royale -y
    pm3 start table-royale -d -b -y
  else
    pm3 stop table-royale -y || true
    pm3 start table-royale -d -b -y
  fi
"
