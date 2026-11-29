#!/usr/bin/env bash
# X4a, Stages 0-1 (the user approved only these): M0, the DINOv2 probe, the feature cache, the
# B-full pilot and gate G1.
# Usage: run.sh [--smoke] [--keep-cache] [--ram-cap-gb G] [--vram-frac F]
#   --smoke: synthetic frames, CPU, no downloads besides the venv, about a minute; writes only
#            runs/<id>/smoke/. The only mode for the Mac (plan.md, amendment 2026-11-29).
#   full run: needs CUDA (TheaterPC's RTX 3080; main.py refuses to start without it), and, unless
#            the four masked shards are already in runs/<id>/shards/, GTH_HARNESS (a
#            game-transformer-harness checkout at c9b779a, set up with `uv sync && uv run maturin
#            develop --uv --release && uv run gth cores fetch data`) and GTH_ROM_DIR (the user's ROMs).
#   --ram-cap-gb / --vram-frac override the memory caps main.py computes from the machine (50% of
#            RAM; 85% of VRAM and no more than is free at start); see src/memguard.py.
# Works under macOS bash and Git Bash on Windows. Optional environment:
#   UV           path to a uv executable (otherwise uv on PATH, otherwise bootstrapped into runs/)
#   PYTHON_BASE  a CPython 3.12 interpreter to build the venv from (otherwise uv picks 3.12)
#   UV_CACHE_DIR uv's package cache (outside the checkout)
# Everything ROM-derived, the venv and downloads go under runs/<id>/ (git-ignored).
set -euo pipefail

EXP_ID=2026-11-28-object-encoder
UV_VERSION=0.13.10
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
mkdir -p "$RUNS/logs"

HARNESS_SHA=c9b779a
DINOV2_COMMIT=9c7e3245797cf7be5b5729445a4af1272bd610df
DINOV2_ZIP_SHA256=c02a05521f49f6d69b8c194657d723065fda154fd7e979d447427e375ecd4d66
DINOV2_WEIGHTS=dinov2_vits14_reg4_pretrain.pth
DINOV2_WEIGHTS_SHA256=f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb

native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
venv_python() { if [ -x "$1/Scripts/python.exe" ]; then echo "$1/Scripts/python.exe"; else echo "$1/bin/python"; fi; }
reqs_hash() { git hash-object "$1" | cut -c1-12; }
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
sha_ok() { [ -f "$1" ] && [ "$(sha256 "$1")" = "$2" ]; }

# 1. uv.
if [ -n "${UV:-}" ]; then
  uv="$UV"
elif command -v uv >/dev/null 2>&1; then
  uv="$(command -v uv)"
else
  if [ ! -x "$(venv_python "$RUNS/.boot")" ]; then python3 -m venv "$RUNS/.boot"; fi
  if [ -x "$RUNS/.boot/Scripts/uv.exe" ]; then uv="$RUNS/.boot/Scripts/uv.exe"; else uv="$RUNS/.boot/bin/uv"; fi
  if [ ! -x "$uv" ]; then "$(venv_python "$RUNS/.boot")" -m pip install --quiet "uv==$UV_VERSION"; fi
fi
"$uv" --version

# 2. The environment: CUDA 12.8 torch wheels where an NVIDIA driver is present, PyPI's default
#    build elsewhere.
if command -v nvidia-smi >/dev/null 2>&1; then TORCH_BACKEND=(--torch-backend cu128); else TORCH_BACKEND=(); fi
VENV="$RUNS/.venv"
STAMP="$VENV/.reqs-$(reqs_hash "$HERE/requirements.txt")"
if [ ! -x "$(venv_python "$VENV")" ] || [ ! -f "$STAMP" ]; then
  rm -rf "$VENV"
  if [ -n "${PYTHON_BASE:-}" ]; then
    "$PYTHON_BASE" -m venv --without-pip "$(native "$VENV")"
  else
    "$uv" venv --quiet --python 3.12 "$(native "$VENV")"
  fi
  "$uv" pip install --quiet --python "$(native "$(venv_python "$VENV")")" ${TORCH_BACKEND[@]+"${TORCH_BACKEND[@]}"} -r "$(native "$HERE/requirements.txt")"
  touch "$STAMP"
fi
PY="$(venv_python "$VENV")"
"$uv" pip freeze --python "$(native "$PY")" > "$RUNS/pip-freeze.txt"

export HYPOTHESIS_STORAGE_DIRECTORY="$(native "$RUNS/.hypothesis")"
export X4_RUNS="$(native "$RUNS")"
export X4_PIP_FREEZE="$(native "$RUNS/pip-freeze.txt")"

if [ "${1:-}" != "--smoke" ]; then
  # DINOv2 hub code at the pinned commit (main needs Python >= 3.10 on the first environment)
  # and the weights, each checked against its sha256.
  DZ="$RUNS/dinov2/zip/dinov2.zip"
  if ! sha_ok "$DZ" "$DINOV2_ZIP_SHA256"; then
    mkdir -p "$RUNS/dinov2/zip"
    curl -sSL -o "$DZ" "https://github.com/facebookresearch/dinov2/archive/$DINOV2_COMMIT.zip"
    sha_ok "$DZ" "$DINOV2_ZIP_SHA256" || { echo "dinov2 code zip: sha256 mismatch" >&2; exit 1; }
    rm -rf "$RUNS/dinov2/code"
  fi
  if [ ! -d "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT" ]; then
    "$PY" -I -B -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$(native "$DZ")" "$(native "$RUNS/dinov2/code")"
  fi
  export DINOV2_CODE="$(native "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT")"
  export TORCH_HOME="$(native "$RUNS/dinov2/torch")"
  W="$RUNS/dinov2/torch/hub/checkpoints/$DINOV2_WEIGHTS"
  if ! sha_ok "$W" "$DINOV2_WEIGHTS_SHA256"; then
    mkdir -p "$(dirname "$W")"
    curl -sSL -o "$W" "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/$DINOV2_WEIGHTS"
    sha_ok "$W" "$DINOV2_WEIGHTS_SHA256" || { echo "dinov2 weights: sha256 mismatch" >&2; exit 1; }
  fi

  # The four masked Psikyo shards: capture with the pinned harness, then export with masks.
  SHARDS="$RUNS/shards"
  export X4_SHARD_DIR="$(native "$SHARDS")"
  if [ "$(ls "$SHARDS"/*.npz 2>/dev/null | wc -l | tr -d ' ')" != 4 ]; then
    : "${GTH_HARNESS:?set GTH_HARNESS to a game-transformer-harness checkout at $HARNESS_SHA}"
    : "${GTH_ROM_DIR:?set GTH_ROM_DIR to the directory with the gunbird and s1945 ROMs}"
    [ "$(git -C "$GTH_HARNESS" rev-parse --short=7 HEAD)" = "$HARNESS_SHA" ] || { echo "GTH_HARNESS is not at $HARNESS_SHA" >&2; exit 1; }
    rm -rf "$RUNS/captures" "$SHARDS"
    mkdir -p "$RUNS/captures" "$SHARDS"
    for g in gunbird s1945; do
      (cd "$GTH_HARNESS" && uv run gth capture data "$g" --out "$(native "$RUNS/captures")" --script attract \
        --frames 36000 --frameskip 1 --license CC-BY-NC-4.0 --checks-every 60)
      (cd "$GTH_HARNESS" && uv run gth capture data "$g" --out "$(native "$RUNS/captures")" --script random-play \
        --seed 0 --frames 36000 --frameskip 1 --license CC-BY-NC-4.0 --checks-every 60)
    done >> "$RUNS/logs/capture.log" 2>&1
    (cd "$GTH_HARNESS" && uv run gth export-shards data "$RUNS"/captures/*.gthrec --out "$(native "$SHARDS")" \
      --obs-size 224 320 --crop none --orientation 0 --frameskip 2 --filter all --chunk-samples 256 \
      --sprites yes --sprite-masks yes --maxpool no --grayscale no --jobs 4) >> "$RUNS/logs/export.log" 2>&1
  fi
  export X4_HARNESS_SHA="$(git -C "${GTH_HARNESS:-$RUNS/harness}" rev-parse HEAD 2>/dev/null || true)"
fi

# 3. Run. Checks first (inside main.py). -I keeps the cwd, user site and PYTHON* variables out;
#    -B writes no bytecode into src/; -X utf8 makes text IO UTF-8 on Windows too.
"$PY" -I -B -X utf8 "$(native "$HERE/src/main.py")" "$@" 2>&1 | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)${1:+-${1#--}}.log"
exit "${PIPESTATUS[0]}"
