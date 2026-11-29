#!/usr/bin/env bash
# The checks of lib/gthbaselines (README.md, "Testing"). The research repo has no CI, so this
# is what every commit that touches lib/gthbaselines runs, from a clean tree:
#
#   lib/gthbaselines/check.sh            set up (first run: ~10 min, ~1.5 GB) and run the tests
#   lib/gthbaselines/check.sh --mps      also the testcore smokes on MPS (needs the Mac GPU slot)
#   lib/gthbaselines/check.sh --cuda     also the JOWA smokes on CUDA (Windows, TheaterPC's GPU slot)
#   lib/gthbaselines/check.sh --setup    set up only
#
# On Windows it runs in Git Bash, with GTHB_PYTHON naming a CPython 3.12 python.exe (on
# TheaterPC, the path in D:\research\tools\python312.txt): uv's own Python install leaves a
# junction a non-admin can't use (os error 448), so the venvs are built with that interpreter.
# The venv there is requirements-windows-cuda.txt's (CUDA torch, about 2 GB).
#
# Everything it builds lives in runs/gthbaselines/ (git-ignored): a pinned uv, the Python 3.12
# venv from requirements.txt (requirements-windows-cuda.txt on Windows), upstream JOWA and the
# harness at their pinned commits, the harness's extension module (release) and test core. The JOWA weights live outside the
# checkout, in $JOWA_WEIGHTS_DIR (default ~/.cache/jowa); the tokenizer and JOWA-40M (151 MB)
# are fetched there when missing.
set -euo pipefail

JOWA_COMMIT=8cb02c5e6768a948c566a9012ac8a4fc420c6970     # _jowa_upstream.JOWA_COMMIT
HARNESS_COMMIT=b2d8aa31e845b242c2f3493fe62c87abffe65eb0  # main: v2 presets (minimal, chained), v5 sprite-mask shards, *.pdb ignored
UV_VERSION=0.13.10
HARNESS_URL="${GTH_HARNESS_URL:-https://github.com/zach-youssef/game-transformer-harness.git}"
JOWA_URL="${GTHB_JOWA_URL:-https://github.com/CJReinforce/JOWA.git}"  # or a local clone
WEIGHTS="${JOWA_WEIGHTS_DIR:-$HOME/.cache/jowa}"

HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/gthbaselines"
mkdir -p "$RUNS"

MODE=test
case "${1:-}" in
  "") ;;
  --setup) MODE=setup ;;
  --mps) MODE=mps ;;
  --cuda) MODE=cuda ;;
  *) echo "usage: $0 [--setup | --mps | --cuda]" >&2; exit 2 ;;
esac

# Platform: macOS (the default venv, requirements.txt) or Windows under Git Bash (the CUDA one).
case "$(uname -s)" in
  MINGW* | MSYS*)
    WINDOWS=1 BIN=Scripts EXE=.exe REQS="$HERE/requirements-windows-cuda.txt"
    : "${GTHB_PYTHON:?set GTHB_PYTHON to a CPython 3.12 python.exe (see the top of check.sh)}"
    # No newline: Windows Python ends its lines with \r\n, and $(...) strips only the \n.
    if [ "$("$GTHB_PYTHON" -c 'import sys; sys.stdout.write("%d.%d" % sys.version_info[:2])')" != 3.12 ]; then
      echo "GTHB_PYTHON ($GTHB_PYTHON) isn't Python 3.12, which the pins are for" >&2
      exit 2
    fi
    sha() { sha1sum "$1"; } ;;
  *)
    WINDOWS=0 BIN=bin EXE= REQS="$HERE/requirements.txt"
    sha() { shasum "$1"; } ;;
esac
if [ "$MODE" = cuda ] && [ "$WINDOWS" = 0 ]; then
  echo "--cuda needs the Windows CUDA venv (requirements-windows-cuda.txt): run it on TheaterPC" >&2
  exit 2
fi
if [ "$MODE" = mps ] && [ "$WINDOWS" = 1 ]; then
  echo "--mps needs macOS (Apple's GPU): on Windows, --cuda runs the GPU smokes" >&2
  exit 2
fi
# Paths handed to Python and cargo through the environment: C:/... on Windows, which MSYS
# doesn't rewrite in variables the way it does in arguments.
native() { if [ "$WINDOWS" = 1 ]; then cygpath -m "$1"; else printf '%s\n' "$1"; fi; }

# 1. uv, pinned, bootstrapped with the system Python (Windows: GTHB_PYTHON).
UV="$RUNS/.boot/$BIN/uv$EXE"
if [ ! -x "$UV" ] || [ "$("$UV" --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  if [ "$WINDOWS" = 1 ]; then "$GTHB_PYTHON" -m venv --clear "$RUNS/.boot"
  else /usr/bin/python3 -m venv --clear "$RUNS/.boot"; fi
  "$RUNS/.boot/$BIN/python$EXE" -m pip install --quiet --disable-pip-version-check "uv==$UV_VERSION"
fi

# 2. The venv, rebuilt when its requirements file changes.
VENV="$RUNS/.venv"
PY="$VENV/$BIN/python$EXE"
STAMP="$VENV/.reqs-$(sha "$REQS" | cut -c1-12)"
if [ ! -x "$PY" ] || [ ! -f "$STAMP" ]; then
  if [ "$WINDOWS" = 1 ]; then
    "$GTHB_PYTHON" -m venv --clear --without-pip "$VENV"
    "$UV" pip sync --quiet --require-hashes --torch-backend cu130 --python "$PY" "$REQS"
  else
    "$UV" venv --quiet --clear --python 3.12 "$VENV"
    "$UV" pip sync --quiet --require-hashes --python "$PY" "$REQS"
  fi
  touch "$STAMP"
fi

# 3. Upstream code at pinned commits: a shallow fetch of that commit only, never edited. The
#    remote is set on every run, so a changed GTH_HARNESS_URL or GTHB_JOWA_URL takes effect
#    on the next fetch (the commit, not the remote, decides what is checked out).
checkout() {  # dir url commit
  # A relative local path is taken from the caller's cwd, and git -C would resolve it against
  # the clone instead, so make it absolute.
  if [ -d "$2" ]; then set -- "$1" "$(cd "$2" && pwd -P)" "$3"; fi
  if [ ! -d "$1/.git" ]; then
    git init --quiet "$1"
    git -C "$1" remote add origin "$2"
  fi
  git -C "$1" remote set-url origin "$2"
  if [ "$(git -C "$1" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$3" ]; then
    # No LFS objects (upstream JOWA's checkpoints): git-lfs (Git for Windows has it) smudges
    # them on checkout, a clone's included, so the checkout skips it (and the fetch, to be sure).
    GIT_LFS_SKIP_SMUDGE=1 git -C "$1" fetch --quiet --depth 1 origin "$3"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$1" checkout --quiet --force "$3"
  fi
  test "$(git -C "$1" rev-parse HEAD)" = "$3"
  test -z "$(git -C "$1" status --porcelain)"
}
checkout "$RUNS/JOWA" "$JOWA_URL" "$JOWA_COMMIT"
checkout "$RUNS/harness" "$HARNESS_URL" "$HARNESS_COMMIT"

# 4. The harness: its extension module into the venv (editable, so gtharness finds the
#    clone's games/ and protocols/) and its test core, in a target dir of their own.
CARGO_TARGET_DIR="$(native "$RUNS/harness-target")"
export CARGO_TARGET_DIR
BUILT="$VENV/.harness-$HARNESS_COMMIT"
if [ ! -f "$BUILT" ]; then
  (cd "$RUNS/harness" && VIRTUAL_ENV="$(native "$VENV")" PATH="$VENV/$BIN:$RUNS/.boot/$BIN:$PATH" \
    "$VENV/$BIN/maturin$EXE" develop --quiet --release --uv)
  touch "$BUILT"
fi
# The core library only (libgth_testcore.so/.dylib, gth_testcore.dll; Windows also lists its
# .dll.lib and .pdb), with / separators.
TESTCORE="$(cd "$RUNS/harness" && PATH="$VENV/$BIN:$PATH" cargo build --quiet --release \
  --locked -p gth-testcore --message-format=json \
  | "$PY" -c 'import json, sys
for line in sys.stdin:
    m = json.loads(line) if line.startswith("{") else {}
    for f in m.get("filenames", []) if m.get("reason") == "compiler-artifact" else []:
        name = f.replace("\\", "/").rsplit("/", 1)[-1]
        if name.removeprefix("lib").startswith("gth_testcore.") and name.endswith((".so", ".dylib", ".dll")):
            print(f.replace("\\", "/"))')"
test -f "$TESTCORE"

# 5. The weights the tests use (the tokenizer and JOWA-40M), checked by SHA-256.
PYTHONPATH="$(native "$REPO/lib")"
export PYTHONPATH
"$PY" -m gthbaselines.jowa_weights "$WEIGHTS" JOWA_40M

[ "$MODE" = setup ] && exit 0

# 6. The tests (CPU). Each runner process loads its own copy of the model.
GTHB_JOWA_DIR="$(native "$RUNS/JOWA")" GTHB_JOWA_WEIGHTS="$(native "$WEIGHTS")"
export GTHB_JOWA_DIR GTHB_JOWA_WEIGHTS GTHB_TESTCORE="$TESTCORE"
export PYTHONDONTWRITEBYTECODE=1
"$PY" -m pytest -q -p no:cacheprovider "$HERE/tests"

# 7. The MPS smokes, under the GPU slot the caller holds: JOWA in both precisions, and BC-CNN's
#    training rate (both torsos) and play.
if [ "$MODE" = mps ]; then
  "$PY" -m gthbaselines.bc_smoke --out "$RUNS/bc-smoke-mps-$(date +%Y%m%dT%H%M%S)" \
    --core-path "$TESTCORE" --device mps --torsos nature impala --record-steps 2000 \
    --train-steps 300 --batch-size 64 --threads 1 --eval-steps 200
  for precision in float32 bfloat16_autocast; do
    "$PY" -m gthbaselines.jowa_smoke --out "$RUNS/smoke-mps-$precision-$(date +%Y%m%dT%H%M%S)" \
      --jowa-dir "$RUNS/JOWA" --weights-dir "$WEIGHTS" --core-path "$TESTCORE" \
      --size JOWA_40M --device mps --precision "$precision" --planning greedy --steps 200 \
      --threads 1
  done
fi

# 8. The CUDA smokes, under TheaterPC's GPU slot the caller holds: JOWA greedy in both
#    precisions, then beam search in upstream's precision (bfloat16 autocast), the PC's runs.
if [ "$MODE" = cuda ]; then
  for precision in float32 bfloat16_autocast; do
    "$PY" -m gthbaselines.jowa_smoke --out "$(native "$RUNS")/smoke-cuda-$precision-$(date +%Y%m%dT%H%M%S)" \
      --jowa-dir "$GTHB_JOWA_DIR" --weights-dir "$GTHB_JOWA_WEIGHTS" --core-path "$TESTCORE" \
      --size JOWA_40M --device cuda --precision "$precision" --planning greedy --steps 200 \
      --threads 1
  done
  "$PY" -m gthbaselines.jowa_smoke --out "$(native "$RUNS")/smoke-cuda-beam-$(date +%Y%m%dT%H%M%S)" \
    --jowa-dir "$GTHB_JOWA_DIR" --weights-dir "$GTHB_JOWA_WEIGHTS" --core-path "$TESTCORE" \
    --size JOWA_40M --device cuda --precision bfloat16_autocast --planning beam_search \
    --beam-width 2 --horizon 2 --steps 50 --threads 1
fi
