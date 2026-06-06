#!/usr/bin/env bash
#
# Hardened verification: run the harness over a batch inside a throwaway,
# network-isolated container (Section 3.2 "throwaway container per batch").
#
# This is the strongest isolation tier. The default path (php scripts/harness/
# verify.php) already sandboxes each candidate with timeout + memory cap +
# open_basedir + disabled exec/network functions + a rootless network
# namespace; use this wrapper when you want full kernel-level container
# isolation for a batch of untrusted generations.
#
# Containment flags:
#   --network none        no network egress at all
#   --read-only           immutable root filesystem
#   --tmpfs /tmp          small writable scratch only
#   --memory / --cpus / --pids-limit   resource caps
#   --cap-drop ALL / --security-opt no-new-privileges
#   --user                non-root
#
# The image must already exist locally (we deliberately do NOT pull, so an
# untrusted batch runs fully offline). Build one with the right extensions:
#   docker build -t rvc-harness:php8.5 -f scripts/harness/Dockerfile .
#
# Usage:
#   scripts/harness/verify_docker.sh <in.jsonl> <out.jsonl> <rejected.jsonl> [image]

set -euo pipefail

IN="${1:?usage: verify_docker.sh <in> <out> <rejected> [image]}"
OUT="${2:?missing out}"
REJ="${3:?missing rejected}"
IMAGE="${4:-rvc-harness:php8.5}"

PROJECT="$(cd "$(dirname "$0")/../.." && pwd)"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "ERROR: image '$IMAGE' not found locally. Build it first:" >&2
  echo "  docker build -t $IMAGE -f scripts/harness/Dockerfile ." >&2
  exit 1
fi

# Stage inputs/outputs in a scratch dir mounted rw; everything else read-only.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp "$IN" "$WORK/in.jsonl"
: > "$WORK/out.jsonl"
: > "$WORK/rejected.jsonl"

docker run --rm \
  --network none \
  --read-only \
  --tmpfs /tmp:size=64m \
  --memory 512m --cpus 1 --pids-limit 128 \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" \
  -v "$PROJECT:/app:ro" \
  -v "$WORK:/work:rw" \
  "$IMAGE" \
  php /app/scripts/harness/verify.php \
      --in /work/in.jsonl \
      --out /work/out.jsonl \
      --rejected /work/rejected.jsonl \
      --net   # network already removed by the container; skip in-process unshare

cp "$WORK/out.jsonl" "$OUT"
cp "$WORK/rejected.jsonl" "$REJ"
echo "Verified -> $OUT ; rejected -> $REJ"
