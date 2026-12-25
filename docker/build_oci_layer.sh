#!/usr/bin/env bash
# Build reproducible RSIBench-Infra OCI edge image-layer bundle & manifest digest
# Usage: bash docker/build_oci_layer.sh [--backend cpu|cuda|metax] [--out-dir /tmp/oci_edge] [--patch /path/to/cumulative.patch] [--build-docker]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

BACKEND="cpu"
OUT_DIR="/tmp/infinievo_oci_edge"
BUILD_DOCKER=0
TAG="infinievo-edge:v5.3.0"
PATCH_FILE="$ROOT/artifacts/final_cumulative.patch"

need_val() { [ $# -ge 2 ] || { echo "Missing value for $1" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) need_val "$@"; BACKEND="$2"; shift 2 ;;
    --out-dir) need_val "$@"; OUT_DIR="$2"; shift 2 ;;
    --patch) need_val "$@"; PATCH_FILE="$2"; shift 2 ;;
    --tag) need_val "$@"; TAG="$2"; shift 2 ;;
    --build-docker) BUILD_DOCKER=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
[ -f "$PATCH_FILE" ] || { echo "[oci] ERROR: missing $PATCH_FILE" >&2; exit 2; }
PATCH_SHA="$(sha256sum "$PATCH_FILE" | awk '{print $1}')"

# Deterministic OCI layer tar containing evolved patch + edge deploy harness + zero-torch ops manifest
STAGE_TMP="$(mktemp -d)"
trap 'rm -rf "$STAGE_TMP"' EXIT
mkdir -p "$STAGE_TMP/artifacts" "$STAGE_TMP/edge" "$STAGE_TMP/docker"
cp "$PATCH_FILE" "$STAGE_TMP/artifacts/final_cumulative.patch"
cp "$ROOT/edge/detect_edge_hw.sh" "$ROOT/edge/build_edge.sh" "$ROOT/edge/deploy_and_verify.sh" "$ROOT/edge/ops_nvidia_w4.json" "$STAGE_TMP/edge/"
cp -r "$ROOT/edge/profiles" "$STAGE_TMP/edge/profiles"
cp "$ROOT/docker/Dockerfile.edge" "$STAGE_TMP/docker/Dockerfile.edge"

LAYER_TAR="$OUT_DIR/infinievo_edge_layer_${BACKEND}.tar"
tar --sort=name --mtime='UTC 2026-12-25' --owner=0 --group=0 --numeric-owner \
  -cf "$LAYER_TAR" -C "$STAGE_TMP" \
  artifacts/final_cumulative.patch \
  edge/detect_edge_hw.sh \
  edge/build_edge.sh \
  edge/deploy_and_verify.sh \
  edge/ops_nvidia_w4.json \
  edge/profiles \
  docker/Dockerfile.edge

LAYER_SHA="$(sha256sum "$LAYER_TAR" | awk '{print $1}')"
LAYER_BYTES="$(wc -c < "$LAYER_TAR")"

cat > "$OUT_DIR/oci_layer_manifest.json" <<EOF
{
  "schemaVersion": 2,
  "mediaType": "application/vnd.oci.image.manifest.v1+json",
  "annotations": {
    "io.infinievo.version": "5.3.0",
    "io.infinievo.protocol": "RSIBench-Infra-OCI-Layer",
    "io.infinievo.backend": "${BACKEND}",
    "io.infinievo.patch_sha256": "${PATCH_SHA}"
  },
  "layers": [
    {
      "mediaType": "application/vnd.oci.image.layer.v1.tar",
      "digest": "sha256:${LAYER_SHA}",
      "size": ${LAYER_BYTES},
      "file": "$(basename "$LAYER_TAR")"
    }
  ]
}
EOF

echo "[oci] Emitted deterministic OCI layer: $LAYER_TAR (sha256:${LAYER_SHA}, ${LAYER_BYTES} B)"

if [ "$BUILD_DOCKER" -eq 1 ]; then
  command -v docker >/dev/null 2>&1 || { echo "[oci] ERROR: docker not installed" >&2; exit 2; }
  docker build -f "$ROOT/docker/Dockerfile.edge" --build-arg "BACKEND=${BACKEND}" -t "$TAG" "$ROOT"
fi
