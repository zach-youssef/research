#!/usr/bin/env bash
# Memory-writer bench (X20). Usage: run.sh --smoke | --r0-accept
#   --smoke    checks, then 2 tiny tier S games through O, C, E and the writer pipeline
#              (prompt, local client, ledger and payload log) against recorded responses
#              instead of llama-server, the scorer and the rule; CPU, no network, under a
#              minute; writes only under runs/<id>/smoke/.
#   --r0-accept  the plan's R0 acceptance check on the extracted games under
#              runs/<id>/tiers/r0/ (extract/accept.py); exits 1 when a game fails (both
#              did: per the plan's Decision D6-R0, S is the main tier, R0 descriptive).
#   (no flag)  the full run; not implemented until extraction and the runners land (plan
#              tasks W6-W9), so it refuses.
set -euo pipefail

EXP_ID=2026-11-29-memory-writer-bench
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"

MODE=full
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) MODE=smoke ;;
    --r0-accept) MODE=r0-accept ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
if [ "$MODE" = full ]; then
  echo "the full run isn't implemented yet (plan tasks W6-W9); use --smoke" >&2
  exit 2
fi
mkdir -p "$RUNS"

# 1. Environment: the system python3 (3.9) and the pinned requirements.
venv_python() { if [ -x "$1/Scripts/python.exe" ]; then echo "$1/Scripts/python.exe"; else echo "$1/bin/python"; fi; }
VENV="$RUNS/.venv"
STAMP="$VENV/.reqs-$(shasum "$HERE/requirements.txt" | cut -c1-12)"
if [ ! -x "$(venv_python "$VENV")" ] || [ ! -f "$STAMP" ]; then
  BASE=python3; [ -x /usr/bin/python3 ] && BASE=/usr/bin/python3
  "$BASE" -m venv --clear "$VENV"
  "$(venv_python "$VENV")" -m pip install --quiet --no-deps -r "$HERE/requirements.txt"
  touch "$STAMP"
fi
PY="$(venv_python "$VENV")"
run_py() { "$PY" -I -B -X utf8 "$@"; }

if [ "$MODE" = r0-accept ]; then
  exec "$PY" -I -B -X utf8 -c 'import sys; sys.path.insert(0, sys.argv[1]); from extract import accept; sys.exit(accept.main(sys.argv[2:]))' "$HERE/src" --runs "$RUNS"
fi

OUT="$RUNS/$MODE"
mkdir -p "$OUT"
START=$(date +%s)

# 2. Correctness checks first; a failure stops the run.
run_py "$HERE/src/checks/run_all.py" 2>&1 | tee "$OUT/checks.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "checks failed" >&2; exit 1; }

# 3. The smoke pipeline.
run_py "$HERE/src/smoke.py" --out "$OUT" 2>&1 | tee "$OUT/smoke.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "smoke failed" >&2; exit 1; }
echo "done in $(( $(date +%s) - START ))s"
