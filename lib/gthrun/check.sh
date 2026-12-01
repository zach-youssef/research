#!/usr/bin/env bash
# The checks of lib/gthrun (README.md, "Testing"): CI (.github/workflows/lib-gthrun.yml) runs
# them on every push that touches lib/gthrun, and so can you, from a clean tree:
#
#   lib/gthrun/check.sh            set up (first run: ~10 min, ~1 GB) and run the tests; those
#                                  marked cuda skip
#   lib/gthrun/check.sh --cuda     the same with the cuda tests required (Windows, TheaterPC's
#                                  GPU slot, which the caller holds): a missing CUDA fails them
#   lib/gthrun/check.sh --setup    set up only
#
# On Windows it runs in Git Bash, with GTHRUN_PYTHON naming a CPython 3.12 python.exe (on
# TheaterPC, the path in D:\research\tools\python312.txt): uv's own Python install leaves a
# junction a non-admin can't use, so the venvs are built with that interpreter. The venv there
# is requirements-windows-cuda.txt's (torch 2.10.0+cu128, about 3 GB).
#
# Everything it builds lives in runs/gthrun/ (git-ignored): a pinned uv, the Python 3.12 venv
# from requirements.txt (requirements-windows-cuda.txt on Windows), the harness at its pinned
# commit and its extension module (release), which `gthrun.shards` reads shards through. The
# tests find lib/ through tests/conftest.py, not PYTHONPATH (README.md, "Use").
set -euo pipefail

HARNESS_COMMIT=b2d8aa31e845b242c2f3493fe62c87abffe65eb0  # as lib/gthbaselines: v5 sprite-mask shards
UV_VERSION=0.13.10
HARNESS_URL="${GTH_HARNESS_URL:-https://github.com/zach-youssef/game-transformer-harness.git}"

HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/gthrun"
mkdir -p "$RUNS"

MODE=test
case "${1:-}" in
  "") ;;
  --setup) MODE=setup ;;
  --cuda) MODE=cuda ;;
  *) echo "usage: $0 [--setup | --cuda]" >&2; exit 2 ;;
esac

# Platform: macOS arm64 (requirements.txt: the Mac and CI) or Windows under Git Bash
# (requirements-windows-cuda.txt: TheaterPC).
case "$(uname -s)" in
  Darwin)
    WINDOWS=0 BIN=bin EXE= REQS="$HERE/requirements.txt"
    sha() { shasum "$1"; } ;;
  MINGW* | MSYS*)
    WINDOWS=1 BIN=Scripts EXE=.exe REQS="$HERE/requirements-windows-cuda.txt"
    : "${GTHRUN_PYTHON:?set GTHRUN_PYTHON to a CPython 3.12 python.exe (see the top of check.sh)}"
    # No newline: Windows Python ends its lines with \r\n, and $(...) strips only the \n.
    if [ "$("$GTHRUN_PYTHON" -c 'import sys; sys.stdout.write("%d.%d" % sys.version_info[:2])')" != 3.12 ]; then
      echo "GTHRUN_PYTHON ($GTHRUN_PYTHON) isn't Python 3.12, which the pins are for" >&2
      exit 2
    fi
    sha() { sha1sum "$1"; } ;;
  *)
    echo "the pins are resolved for macOS arm64 and Windows x86_64 only (README.md, \"Testing\")" >&2
    exit 2 ;;
esac
if [ "$MODE" = cuda ] && [ "$WINDOWS" = 0 ]; then
  echo "--cuda needs the Windows CUDA venv (requirements-windows-cuda.txt): run it on TheaterPC" >&2
  exit 2
fi
# Paths handed to Python and cargo through the environment: C:/... on Windows, which MSYS
# doesn't rewrite in variables the way it does in arguments.
native() { if [ "$WINDOWS" = 1 ]; then cygpath -m "$1"; else printf '%s\n' "$1"; fi; }

# 1. uv, pinned, bootstrapped with the system Python (Windows: GTHRUN_PYTHON).
UV="$RUNS/.boot/$BIN/uv$EXE"
if [ ! -x "$UV" ] || [ "$("$UV" --version | cut -d' ' -f2)" != "$UV_VERSION" ]; then
  if [ "$WINDOWS" = 1 ]; then "$GTHRUN_PYTHON" -m venv --clear "$RUNS/.boot"
  else /usr/bin/python3 -m venv --clear "$RUNS/.boot"; fi
  "$RUNS/.boot/$BIN/python$EXE" -m pip install --quiet --disable-pip-version-check "uv==$UV_VERSION"
fi

# 2. The venv, rebuilt when its requirements file changes.
VENV="$RUNS/.venv"
PY="$VENV/$BIN/python$EXE"
STAMP="$VENV/.reqs-$(sha "$REQS" | cut -c1-12)"
if [ ! -x "$PY" ] || [ ! -f "$STAMP" ]; then
  if [ "$WINDOWS" = 1 ]; then
    "$GTHRUN_PYTHON" -m venv --clear --without-pip "$VENV"
    "$UV" pip sync --quiet --require-hashes --torch-backend cu128 --python "$PY" "$REQS"
  else
    "$UV" venv --quiet --clear --python 3.12 "$VENV"
    "$UV" pip sync --quiet --require-hashes --python "$PY" "$REQS"
  fi
  touch "$STAMP"
fi

# 3. The harness at its pinned commit: a shallow fetch of that commit only, never edited.
H="$RUNS/harness"
if [ ! -d "$H/.git" ]; then
  git init --quiet "$H"
  git -C "$H" remote add origin "$HARNESS_URL"
fi
git -C "$H" remote set-url origin "$HARNESS_URL"
if [ "$(git -C "$H" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$HARNESS_COMMIT" ]; then
  git -C "$H" fetch --quiet --depth 1 origin "$HARNESS_COMMIT"
  git -C "$H" checkout --quiet --force "$HARNESS_COMMIT"
fi
test "$(git -C "$H" rev-parse HEAD)" = "$HARNESS_COMMIT"
test -z "$(git -C "$H" status --porcelain)"

# 4. Its extension module into the venv (editable), in a target dir of its own.
CARGO_TARGET_DIR="$(native "$RUNS/harness-target")"
export CARGO_TARGET_DIR
BUILT="$VENV/.harness-$HARNESS_COMMIT"
if [ ! -f "$BUILT" ]; then
  (cd "$H" && VIRTUAL_ENV="$(native "$VENV")" PATH="$VENV/$BIN:$RUNS/.boot/$BIN:$PATH" \
    "$VENV/$BIN/maturin$EXE" develop --quiet --release --uv)
  touch "$BUILT"
fi
"$PY" -c "import gtharness.shards"

[ "$MODE" = setup ] && exit 0

# 5. The tests. tests/conftest.py puts lib/ on sys.path, as an experiment's bootstrap does;
#    PYTHONPATH is cleared so nothing else is found through it. With --cuda the cuda tests
#    fail rather than skip when CUDA isn't there.
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
if [ "$MODE" = cuda ]; then export GTHRUN_REQUIRE_CUDA=1; else unset GTHRUN_REQUIRE_CUDA; fi
"$PY" -m pytest -q -p no:cacheprovider "$HERE/tests"
