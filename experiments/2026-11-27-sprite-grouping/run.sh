#!/usr/bin/env bash
# X3: grouping Psikyo hardware sprites into game objects.
# Usage: run.sh [--smoke | --sample | --label [--roles] [--export]]
#   (no flag: the full analysis; needs X3_SHARD_DIR and the committed labels)
# The venv and everything ROM-derived go under runs/<id>/ (git-ignored).
set -euo pipefail

EXP_ID=2026-11-27-sprite-grouping
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
mkdir -p "$RUNS"

STAMP="$RUNS/.venv/.reqs-$(shasum "$HERE/requirements.txt" | cut -c1-12)"
if [ ! -x "$RUNS/.venv/bin/python" ] || [ ! -f "$STAMP" ]; then
  rm -rf "$RUNS/.venv"
  /usr/bin/python3 -m venv "$RUNS/.venv"
  "$RUNS/.venv/bin/pip" install --quiet --disable-pip-version-check -r "$HERE/requirements.txt"
  touch "$STAMP"
fi
PY="$RUNS/.venv/bin/python"

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export HYPOTHESIS_STORAGE_DIRECTORY="$RUNS/.hypothesis"
export X3_RUNS="$RUNS"
export X3_PIP_FREEZE="$RUNS/pip-freeze.txt"
"$RUNS/.venv/bin/pip" freeze --disable-pip-version-check > "$X3_PIP_FREEZE"
exec "$PY" "$HERE/src/main.py" "$@"
