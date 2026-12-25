#!/usr/bin/env bash
# KDA-style modular skill installer & schema verifier for InfiniEvoAgent v5.3
# Usage: bash scripts/install_skills.sh [--target-dir <agent_skills_dir>]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${EVO_PYTHON:-python3}"
TARGET_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --target-dir) [ $# -ge 2 ] || exit 2; TARGET_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "=== [install_skills] Validating InfiniWiki schema & zero dead links ==="
PYTHONPATH="$ROOT" "$PY" -B -m skills.infini_wiki.wiki_cli validate

echo "=== [install_skills] Verifying SKILL.md manifests ==="
for sk in infini_wiki profiler_report edge_autotuner; do
  [ -f "$ROOT/skills/$sk/SKILL.md" ] || { echo "Missing skills/$sk/SKILL.md" >&2; exit 2; }
  echo "  [OK] skills/$sk/SKILL.md"
done

if [ -n "$TARGET_DIR" ]; then
  mkdir -p "$TARGET_DIR"
  for sk in infini_wiki profiler_report edge_autotuner; do
    ln -sfn "$ROOT/skills/$sk" "$TARGET_DIR/$sk"
    echo "  [LINKED] $TARGET_DIR/$sk -> $ROOT/skills/$sk"
  done
fi

echo "=== [install_skills] COMPLETE ==="
