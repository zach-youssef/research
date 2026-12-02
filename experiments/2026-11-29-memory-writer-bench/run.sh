#!/usr/bin/env bash
# Memory-writer bench (X20). Usage:
#   run.sh --smoke          checks, then the smoke: 2 tiny tier S games through every stage of
#                           the runner (pilot set, gates, A/B, full pools, Lx, Lv, aggregation)
#                           against recorded or stub responses instead of llama-server; CPU, no
#                           network, a few minutes; writes only under runs/<id>/smoke/.
#   run.sh --r0-accept      the plan's R0 acceptance check (extract/accept.py).
#   run.sh --pilot          the pilot (plan "Pilot, gates and the full run"): exits 4 when a
#                           gate stops the run (3 RSS, 5 disk cap, 6 load check, 7 Lv
#                           orientation); its outcome is runs/<id>/pilot/pilot.json.
#   run.sh --full --profile <np4|np3|9b>   the full run with the pilot's chosen profile,
#                           then the aggregation into results.json and results.md.
#   run.sh --aggregate      results.json and results.md again from the full run's stores.
#   run.sh --live-check     one call on each server config (lv, np4), for the code review.
#   run.sh --stop-server    stops every wb llama-server job on the PC.
# The PC modes need WB_HOST (ssh host of TheaterPC); --pilot and --full also WB_HARNESS (the
# game-transformer-harness checkout), WB_ROM_DIR (the ROM directory, read in place) and
# WB_UV_BIN (the directory holding uv). The operator claims the GPU slot first. A rerun of
# --pilot or --full resumes from the stored calls; src/README.md "Runner" has the details.
set -euo pipefail

EXP_ID=2026-11-29-memory-writer-bench
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"

MODE=
PROFILE=
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) MODE=smoke ;;
    --r0-accept) MODE=r0-accept ;;
    --pilot) MODE=pilot ;;
    --full) MODE=full ;;
    --profile) shift; PROFILE="${1:?--profile needs a value}" ;;
    --aggregate) MODE=aggregate ;;
    --live-check) MODE=live-check ;;
    --stop-server) MODE=stop-server ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$MODE" ] || { echo "give a mode (see the header of $0)" >&2; exit 2; }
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

if [ "$MODE" != smoke ]; then
  ARGS=(--host "${WB_HOST:?set WB_HOST}")
  case "$MODE" in
    pilot|full) ARGS+=(--harness "${WB_HARNESS:?set WB_HARNESS}" --rom-dir "${WB_ROM_DIR:?set WB_ROM_DIR}" --uv-bin "${WB_UV_BIN:?set WB_UV_BIN}") ;;
    aggregate|live-check) ARGS+=(--harness "${WB_HARNESS:?set WB_HARNESS}") ;;
  esac
  [ "$MODE" = full ] && ARGS+=(--profile "${PROFILE:?--full needs --profile}")
  if [ "$MODE" = pilot ] || [ "$MODE" = full ]; then
    mkdir -p "$RUNS/$MODE"
    run_py "$HERE/src/checks/run_all.py" 2>&1 | tee -a "$RUNS/$MODE/checks.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "checks failed" >&2; exit 1; }
  fi
  exec "$PY" -I -B -X utf8 -u -c 'import sys; sys.path.insert(0, sys.argv[1]); from bench import main; sys.exit(main.main(sys.argv[2:]))' "$HERE/src" "$MODE" "${ARGS[@]}"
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
