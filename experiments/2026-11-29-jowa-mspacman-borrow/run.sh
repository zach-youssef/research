#!/usr/bin/env bash
# JOWA-150M zero-shot on MsPacman with Berzerk's borrowed task embedding (plan.md).
# Usage: run.sh [--smoke]
#   full run: needs GTH_ROM_DIR (the pinned ale-py 0.12.1 venv's ale_py/roms), GTH_ALE_CORE
#   (the ALE libretro core, harness fork ef6d7ff, SHA-256 pinned below), GTH_HARNESS_URL (a
#   clone holding harness commit b2d8aa3), the weights in ~/.cache/jowa or $JOWA_WEIGHTS_DIR,
#   and the uv and cargo caches (setup runs offline). GTHB_JOWA_URL may name a local clone of
#   upstream JOWA holding 8cb02c5; otherwise check.sh fetches it from GitHub (~131 MB).
#   --smoke: under a minute once lib/gthbaselines/check.sh --setup has run; JOWA-40M on the CPU,
#   50 steps, 1 episode per arm, into runs/<id>/smoke/; without the setup, weights or ROMs (CI)
#   it runs the checks and aggregates synthetic episodes, saying what it skipped.
# Everything it writes is under runs/<id>/ (git-ignored), except the full run's results.json
# and eval/ in this directory.
set -euo pipefail

EXP_ID=2026-11-29-jowa-mspacman-borrow
LIB_TREE=bf4ea730eaed192a003e0810d78d6b98df9af13b  # git rev-parse HEAD:lib/gthbaselines
CORE_SHA256=d77c9e9c0ee24d58c8e9b358febec42c247c87dc175a9b80207485a772a649b4
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
MODE=full
case "${1:-}" in
  "") ;;
  --smoke) MODE=smoke ;;
  *) echo "usage: run.sh [--smoke]" >&2; exit 2 ;;
esac
EXP_T0="$(date +%s)"
export EXP_T0
cd "$REPO"
mkdir -p "$RUNS/logs"

die() { echo "run.sh: $*" >&2; exit 1; }

# 1. The lib code the results rest on: the pinned tree, unmodified.
got="$(git rev-parse HEAD:lib/gthbaselines)"
[ "$got" = "$LIB_TREE" ] || die "HEAD:lib/gthbaselines is $got, not the pinned $LIB_TREE"
git diff --quiet HEAD -- lib/gthbaselines || die "lib/gthbaselines has uncommitted changes"

# Weights stay outside the checkout; the kwargs name them through a relative symlink.
WEIGHTS="${JOWA_WEIGHTS_DIR:-$HOME/.cache/jowa}"
ln -sfn "$WEIGHTS" "$RUNS/weights"

GPY="$REPO/runs/gthbaselines/.venv/bin/python"
if [ "$MODE" = full ]; then
  : "${GTH_ROM_DIR:?the full run needs GTH_ROM_DIR (ale_py/roms of the pinned ale-py venv)}"
  : "${GTH_ALE_CORE:?the full run needs GTH_ALE_CORE (the ALE libretro core)}"
  : "${GTH_HARNESS_URL:?the full run needs GTH_HARNESS_URL (a harness clone with b2d8aa3)}"
  [ -d "$GTH_ROM_DIR/../../ale_py-0.12.1.dist-info" ] \
    || die "$GTH_ROM_DIR isn't ale-py 0.12.1's ale_py/roms"
  for rom in ms_pacman.bin seaquest.bin; do
    [ -f "$GTH_ROM_DIR/$rom" ] || die "$GTH_ROM_DIR has no $rom"
  done
  got="$(shasum -a 256 "$GTH_ALE_CORE" | cut -d' ' -f1)"
  [ "$got" = "$CORE_SHA256" ] || die "$GTH_ALE_CORE has SHA-256 $got, not the pinned $CORE_SHA256"
  # 2. gthbaselines' venv, upstream JOWA, the harness: offline, from the caches.
  echo "run.sh: lib/gthbaselines/check.sh --setup (log $RUNS/logs/setup.log)"
  UV_OFFLINE=1 CARGO_NET_OFFLINE=true lib/gthbaselines/check.sh --setup \
    > "$RUNS/logs/setup.log" 2>&1 || die "setup failed; see $RUNS/logs/setup.log"
  for f in tokenizer.pt JOWA_150M.pt; do
    "$GPY" -I -B -c "import sys; sys.path.insert(0, 'lib'); from pathlib import Path
from gthbaselines.jowa_weights import verified; print('weights:', *verified(Path(sys.argv[1]), sys.argv[2]))" \
      "$RUNS/weights" "$f" || die "$WEIGHTS/$f is missing or doesn't match jowa_weights.FILES"
  done
  "$GPY" -I -B -c "import torch, sys; sys.exit(0 if torch.backends.mps.is_available() else 1)" \
    || die "torch reports MPS unavailable"
fi
[ -x "$GPY" ] || GPY=""

# 3. The experiment's own venv (checks, memory guard, aggregation), from requirements.txt.
UV="$REPO/runs/gthbaselines/.boot/bin/uv"
VENV="$RUNS/.venv"
STAMP="$VENV/.reqs-$(shasum "$HERE/requirements.txt" | cut -c1-12)"
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$STAMP" ]; then
  rm -rf "$VENV"
  if [ -x "$UV" ]; then
    "$UV" venv --quiet --python 3.12 "$VENV"
    "$UV" pip install --quiet --python "$VENV/bin/python" -r "$HERE/requirements.txt"
  else
    python3.12 -m venv "$VENV"
    "$VENV/bin/pip" install --quiet --disable-pip-version-check -r "$HERE/requirements.txt"
  fi
  touch "$STAMP"
fi
EPY="$VENV/bin/python"

freeze() {
  if [ -x "$UV" ]; then "$UV" pip freeze --python "$1" 2>/dev/null
  else "$1" -m pip freeze --disable-pip-version-check; fi
}
# The env record results.json takes (both venvs' packages; the GPU on a gpu: yes run).
{
  echo "python=$("$EPY" -c 'import platform; print(platform.python_version())')"
  echo "os=macOS $(sw_vers -productVersion 2>/dev/null || uname -r) $(uname -m)"
  echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -p)"
  freeze "$EPY" | sed 's/^/pkg=/'
  if [ -n "$GPY" ]; then
    freeze "$GPY" | sed 's/^/pkg=/'
    echo "torch=$("$GPY" -I -c 'import torch; print(torch.__version__)')"
  fi
} > "$RUNS/env.txt"
EXP_ENV_JSON="$("$EPY" -I "$HERE/src/env_record.py" "$RUNS/env.txt")"
export EXP_ENV_JSON EXP_GPY="$GPY" EXP_DEVICE=mps
export GTH_ROM_DIR="${GTH_ROM_DIR:-}" GTH_ALE_CORE="${GTH_ALE_CORE:-}"
exec "$EPY" -I -B -X utf8 "$HERE/src/launch.py" main --mode "$MODE"
