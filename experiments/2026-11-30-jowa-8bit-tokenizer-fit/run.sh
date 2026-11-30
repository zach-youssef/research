#!/usr/bin/env bash
# JOWA's frozen VQ-VAE on 8-bit shooter frames, and the Atari port check (plan.md).
# Usage: run.sh [--smoke | --sheets]
#   full run (CPU, about 40 min): needs
#     GTH_ROM_DIR       the pinned ale-py 0.12.1 venv's ale_py/roms (Atari ROMs)
#     GTH_ALE_PY        that venv's python (the upstream path: numpy and ale-py only)
#     GTH_ALE_CORE      the ALE libretro core (harness fork ef6d7ff, SHA-256 pinned in main.py)
#     GTH_CORE_DIR      fceumm, mednafen_pce_fast and genesis_plus_gx libretro cores (pinned)
#     GTH_SHOOTER_ROMS  the shooter ROMs (~/roms; SHA-1 from the games' entries)
#     GTH_HARNESS_URL   a harness clone holding b2d8aa3; GTHB_JOWA_URL a clone of upstream JOWA
#                       holding 8cb02c5 (otherwise check.sh fetches it, ~131 MB)
#     GTH_UV            a uv binary for the offline setup (seeded into runs/gthbaselines/.boot)
#     the tokenizer weights in ~/.cache/jowa or $JOWA_WEIGHTS_DIR, the uv and cargo caches.
#   --smoke: under a minute; Seaquest and Zanac at 16 frames with the real tokenizer, then the
#     failure paths; without the setup (CI) synthetic frames and a stand-in tokenizer.
#   --sheets: 16 harness frames of every game and their contact sheets, to choose src/crops.py.
# Everything it writes is under runs/<id>/ (git-ignored), except the full run's results.json
# and figures/ in this directory.
set -euo pipefail

EXP_ID=2026-11-30-jowa-8bit-tokenizer-fit
LIB_TREE=1f82b9883a74428d6655b753dc79aeea5ef4b017  # git rev-parse HEAD:lib/gthbaselines
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
MODE=full
case "${1:-}" in
  "") ;;
  --smoke) MODE=smoke ;;
  --sheets) MODE=sheets ;;
  *) echo "usage: run.sh [--smoke | --sheets]" >&2; exit 2 ;;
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

WEIGHTS="${JOWA_WEIGHTS_DIR:-$HOME/.cache/jowa}"
ln -sfn "$WEIGHTS" "$RUNS/weights"

GPY="$REPO/runs/gthbaselines/.venv/bin/python"
BOOT="$REPO/runs/gthbaselines/.boot"
SETUP=no
if [ -n "${GTH_ALE_PY:-}" ] && [ -n "${GTH_HARNESS_URL:-}" ]; then
  SETUP=yes
  : "${GTH_ROM_DIR:?needs GTH_ROM_DIR (ale_py/roms of the pinned ale-py venv)}"
  : "${GTH_ALE_CORE:?needs GTH_ALE_CORE}"
  : "${GTH_CORE_DIR:?needs GTH_CORE_DIR}"
  : "${GTH_SHOOTER_ROMS:?needs GTH_SHOOTER_ROMS}"
  [ -d "$GTH_ROM_DIR/../../ale_py-0.12.1.dist-info" ] \
    || die "$GTH_ROM_DIR isn't ale-py 0.12.1's ale_py/roms"
  # 2. gthbaselines' venv, upstream JOWA, the harness: offline, from the caches. check.sh's
  # bootstrap venv pip-installs uv from the index, which fails offline: seed it with GTH_UV.
  if [ ! -x "$BOOT/bin/uv" ]; then
    : "${GTH_UV:?the offline setup needs GTH_UV (a uv binary) to seed runs/gthbaselines/.boot}"
    /usr/bin/python3 -m venv --clear "$BOOT"
    cp "$GTH_UV" "$BOOT/bin/uv"
  fi
  echo "run.sh: lib/gthbaselines/check.sh --setup (log $RUNS/logs/setup.log)"
  PATH="$HOME/.cargo/bin:$PATH" UV_OFFLINE=1 CARGO_NET_OFFLINE=true PIP_NO_INDEX=1 \
    lib/gthbaselines/check.sh --setup > "$RUNS/logs/setup.log" 2>&1 \
    || die "setup failed; see $RUNS/logs/setup.log"
  "$GPY" -I -B -c "import sys; sys.path.insert(0, 'lib'); from pathlib import Path
from gthbaselines.jowa_weights import verified; print('weights:', *verified(Path(sys.argv[1]), 'tokenizer.pt'))" \
    "$RUNS/weights" || die "$WEIGHTS/tokenizer.pt is missing or doesn't match jowa_weights.FILES"
  "$GTH_ALE_PY" -I -c "import ale_py, sys; sys.exit(ale_py.__version__ != '0.12.1')" \
    || die "GTH_ALE_PY doesn't have ale-py 0.12.1"
elif [ "$MODE" != smoke ]; then
  die "the $MODE run needs GTH_ALE_PY, GTH_HARNESS_URL and the rest (see the header)"
fi
[ "$SETUP" = yes ] || GPY=""

# 3. The experiment's own venv (checks, memory guard, variants, aggregation).
UV="$BOOT/bin/uv"
VENV="$RUNS/.venv"
STAMP="$VENV/.reqs-$(shasum "$HERE/requirements.txt" | cut -c1-12)"
if [ ! -x "$VENV/bin/python" ] || [ ! -f "$STAMP" ]; then
  rm -rf "$VENV"
  if [ -x "$UV" ]; then
    UV_OFFLINE=1 "$UV" venv --quiet --python 3.12 "$VENV"
    UV_OFFLINE=1 "$UV" pip install --quiet --python "$VENV/bin/python" -r "$HERE/requirements.txt"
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
{
  echo "python=$("$EPY" -c 'import platform; print(platform.python_version())')"
  echo "os=macOS $(sw_vers -productVersion 2>/dev/null || uname -r) $(uname -m)"
  echo "cpu=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -p)"
  freeze "$EPY" | sed 's/^/pkg=/'
  if [ -n "$GPY" ]; then
    freeze "$GPY" | sed 's/^/pkg=/'
    echo "torch=$("$GPY" -I -c 'import torch; print(torch.__version__)')"
    freeze "$GTH_ALE_PY" | sed 's/^/pkg=/'
  fi
} > "$RUNS/env.txt"
EXP_ENV_JSON="$("$EPY" -I "$HERE/src/env_record.py" "$RUNS/env.txt")"
export EXP_ENV_JSON EXP_GPY="$GPY" EXP_ALE_PY="${GTH_ALE_PY:-}"
export GTH_ROM_DIR="${GTH_ROM_DIR:-}" GTH_ALE_CORE="${GTH_ALE_CORE:-}" \
  GTH_CORE_DIR="${GTH_CORE_DIR:-}" GTH_SHOOTER_ROMS="${GTH_SHOOTER_ROMS:-}"
if [ -n "$GPY" ]; then
  export GTH_HARNESS_GAMES="$REPO/runs/gthbaselines/harness/games"
else
  export GTH_HARNESS_GAMES=""
fi
exec "$EPY" -I -B -X utf8 "$HERE/src/launch.py" main --mode "$MODE"
