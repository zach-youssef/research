#!/usr/bin/env bash
# X4a, Stages 0-1 (the user approved only these): M0, the DINOv2 probe, the feature cache, the
# B-full pilot and gate G1.
# Usage: run.sh [--smoke] [--keep-cache]
#   --smoke: synthetic frames, CPU, no downloads, under a minute; writes only runs/<id>/smoke/.
#   full run: needs the Mac GPU (MPS), GTH_HARNESS (a game-transformer-harness checkout at
#   c9b779a, set up with `uv sync && uv run maturin develop --uv --release && uv run gth cores
#   fetch data`) and GTH_ROM_DIR (the user's ROMs) unless the masked shards already exist.
# Everything ROM-derived, the venv and downloads go under runs/<id>/ (git-ignored).
set -euo pipefail

EXP_ID=2026-11-28-object-encoder
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
mkdir -p "$RUNS/logs"

HARNESS_SHA=c9b779a
DINOV2_COMMIT=9c7e3245797cf7be5b5729445a4af1272bd610df
DINOV2_ZIP_SHA256=c02a05521f49f6d69b8c194657d723065fda154fd7e979d447427e375ecd4d66
DINOV2_WEIGHTS=dinov2_vits14_reg4_pretrain.pth
DINOV2_WEIGHTS_SHA256=f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb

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
export X4_RUNS="$RUNS"
export X4_PIP_FREEZE="$RUNS/pip-freeze.txt"
"$RUNS/.venv/bin/pip" freeze --disable-pip-version-check > "$X4_PIP_FREEZE"

sha_ok() { [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ]; }

if [ "${1:-}" != "--smoke" ]; then
  # DINOv2 hub code at the pinned commit (main needs Python >= 3.10) and the weights.
  DZ="$RUNS/dinov2/zip/dinov2.zip"
  if ! sha_ok "$DZ" "$DINOV2_ZIP_SHA256"; then
    mkdir -p "$RUNS/dinov2/zip"
    curl -sSL -o "$DZ" "https://github.com/facebookresearch/dinov2/archive/$DINOV2_COMMIT.zip"
    sha_ok "$DZ" "$DINOV2_ZIP_SHA256" || { echo "dinov2 code zip: sha256 mismatch" >&2; exit 1; }
    rm -rf "$RUNS/dinov2/code"
  fi
  [ -d "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT" ] || unzip -q -o "$DZ" -d "$RUNS/dinov2/code"
  export DINOV2_CODE="$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT"
  export TORCH_HOME="$RUNS/dinov2/torch"
  W="$TORCH_HOME/hub/checkpoints/$DINOV2_WEIGHTS"
  if ! sha_ok "$W" "$DINOV2_WEIGHTS_SHA256"; then
    mkdir -p "$(dirname "$W")"
    curl -sSL -o "$W" "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/$DINOV2_WEIGHTS"
    sha_ok "$W" "$DINOV2_WEIGHTS_SHA256" || { echo "dinov2 weights: sha256 mismatch" >&2; exit 1; }
  fi

  # The four masked Psikyo shards: capture with the pinned harness, then export with masks.
  export X4_SHARD_DIR="$RUNS/shards"
  if [ "$(ls "$X4_SHARD_DIR"/*.npz 2>/dev/null | wc -l | tr -d ' ')" != 4 ]; then
    : "${GTH_HARNESS:?set GTH_HARNESS to a game-transformer-harness checkout at $HARNESS_SHA}"
    : "${GTH_ROM_DIR:?set GTH_ROM_DIR to the directory with the gunbird and s1945 ROMs}"
    [ "$(git -C "$GTH_HARNESS" rev-parse --short=7 HEAD)" = "$HARNESS_SHA" ] || { echo "GTH_HARNESS is not at $HARNESS_SHA" >&2; exit 1; }
    rm -rf "$RUNS/captures" "$X4_SHARD_DIR"
    mkdir -p "$RUNS/captures" "$X4_SHARD_DIR"
    for g in gunbird s1945; do
      (cd "$GTH_HARNESS" && uv run gth capture data "$g" --out "$RUNS/captures" --script attract \
        --frames 36000 --frameskip 1 --license CC-BY-NC-4.0 --checks-every 60)
      (cd "$GTH_HARNESS" && uv run gth capture data "$g" --out "$RUNS/captures" --script random-play \
        --seed 0 --frames 36000 --frameskip 1 --license CC-BY-NC-4.0 --checks-every 60)
    done >> "$RUNS/logs/capture.log" 2>&1
    (cd "$GTH_HARNESS" && uv run gth export-shards data "$RUNS"/captures/*.gthrec --out "$X4_SHARD_DIR" \
      --obs-size 224 320 --crop none --orientation 0 --frameskip 2 --filter all --chunk-samples 256 \
      --sprites yes --sprite-masks yes --maxpool no --grayscale no --jobs 4) >> "$RUNS/logs/export.log" 2>&1
  fi
  export X4_HARNESS_SHA="$(git -C "${GTH_HARNESS:-$RUNS/harness}" rev-parse HEAD 2>/dev/null || true)"
fi

exec "$PY" "$HERE/src/main.py" "$@"
