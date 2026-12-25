#!/usr/bin/env bash
# InfiniEvoAgent v5.4 install.sh — pure-Python verification, KDA skill validation & target InfiniLM check
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

echo "=== [install.sh] Verifying Python AST across infinievo/ and skills/ ==="
"$PY" -B -c 'import ast, pathlib, sys; [ast.parse(p.read_text(encoding="utf-8"), str(p)) for d in sys.argv[1:] for p in sorted(pathlib.Path(d).rglob("*.py"))]' \
  "$ROOT/infinievo" "$ROOT/skills" "$ROOT/tests"

echo "=== [install.sh] Validating KDA modular skills ==="
bash "$HERE/install_skills.sh"

echo "=== [install.sh] Running InfiniEvoAgent v5.4 test suite (-W error::ResourceWarning) ==="
PYTHONPATH="$ROOT" "$PY" -B -W error::ResourceWarning -m unittest discover -s "$ROOT/tests" -v

echo "=== [install.sh] COMPLETE ==="
