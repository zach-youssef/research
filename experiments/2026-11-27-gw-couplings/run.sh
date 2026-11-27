#!/usr/bin/env bash
# X6: GW couplings between gunbird and s1945 sprite point clouds. Usage: run.sh [--smoke]
#   (none)   checks, then the full run on the random-play shards in $GTH_SHARDS
#            (default ~/code/.supervisor/scratch/attract-capture/shards); writes results.json/.md
#   --smoke  checks, then the pipeline on synthetic sprite lists; writes only under runs/<id>/smoke
set -euo pipefail

EXP_ID=2026-11-27-gw-couplings
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RUNS="$REPO/runs/$EXP_ID"
MODE=()
for a in "$@"; do case "$a" in --smoke) MODE+=(--smoke);; *) echo "unknown arg $a" >&2; exit 2;; esac; done
mkdir -p "$RUNS/logs"

# Environment: the system Python 3.9 (tested with 3.9.6) and the pinned requirements.
TAG="$RUNS/.venv/.reqs-$(shasum "$HERE/requirements.txt" | cut -c1-12)"
if [ ! -x "$RUNS/.venv/bin/python" ] || [ ! -f "$TAG" ]; then
  rm -rf "$RUNS/.venv"
  /usr/bin/python3 -m venv "$RUNS/.venv"
  "$RUNS/.venv/bin/pip" install --quiet --disable-pip-version-check -r "$HERE/requirements.txt"
  touch "$TAG"
fi
PY="$RUNS/.venv/bin/python"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1

cd "$RUNS"
LOG="$RUNS/logs/$(date +%Y%m%dT%H%M%S)${MODE[0]:+-smoke}.log"
{
  "$PY" "$HERE/src/checks/run_checks.py"
  "$PY" "$HERE/src/x6.py" --exp-dir "$HERE" --runs-dir "$RUNS" ${MODE[@]+"${MODE[@]}"}
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
