#!/usr/bin/env bash
# X4b: Stage B (Mac CPU), then on TheaterPC the feature-cache rebuild, B3, the checks and the
# oracle on real frames, Stage P, and the gated ladder (Stage L).
# Usage:
#   run.sh --smoke        synthetic frames, CPU, no downloads besides the venv; writes only
#                         runs/<id>/smoke/. plan.md has ci_smoke: true, but the repo's CI doesn't run
#                         experiment smokes yet (docs/experiments.md promises it), so run it by hand.
#   run.sh --stage-b      Stage B's B1 and B2 on the CPU (about 40 min); writes runs/<id>/stage_b.json,
#                         bound to this commit's inputs. Must pass before any GPU step.
#   run.sh [--stop-after stage_p] [--keep-cache]
#                         the full run on CUDA. --stop-after stage_p ends after Stage P (phase 1, the
#                         user's approval: the 12 h ladder starts only on the supervisor's go).
#                         Without it, Stage L runs, resuming from its latest checkpoint.
# Environment (full run):
#   X4B_SHARDS    directory of X4a's four masked shards (read-only, outside the clone), checked
#                 against src/data/shards.sha256; otherwise re-exported as X4a did (X4a's run.sh).
#   X4B_STAGE_B   the stage_b.json of a passing Stage B at this commit's inputs (default
#                 runs/<id>/stage_b.json).
#   X4B_DINOV2    a directory with zip/dinov2.zip and torch/hub/checkpoints/<weights> (X4a's
#                 runs/<X4a id>/dinov2), each sha256-checked; otherwise downloaded into runs/<id>/.
#   UV, PYTHON_BASE, UV_CACHE_DIR as X4a's run.sh.
#   --ram-cap-gb / --vram-frac override the memory caps (src/memguard.py).
#   CI=true with --smoke and no --ram-cap-gb: run.sh passes --ram-cap-gb 5. The macos-15 runner's cap
#   (available at start - 2 GB) is 1.34 GB, but the preflight's fixed BASE_MAIN (1.5 GB, the
#   interpreter and libraries) alone is over it, and the smoke measures 2.3-2.8 GB, so no smoke
#   size can fit. The smoke is synthetic; the cap protects the full runs, which are unchanged, as
#   are local smokes.
# Works under macOS bash 3.2 and Git Bash on Windows.
set -euo pipefail

EXP_ID=2026-11-29-object-encoder-x4b
UV_VERSION=0.13.10
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(cd "$HERE/../.." && pwd -P)"
RUNS="$REPO/runs/$EXP_ID"
mkdir -p "$RUNS/logs"

DINOV2_COMMIT=9c7e3245797cf7be5b5729445a4af1272bd610df
DINOV2_ZIP_SHA256=c02a05521f49f6d69b8c194657d723065fda154fd7e979d447427e375ecd4d66
DINOV2_WEIGHTS=dinov2_vits14_reg4_pretrain.pth
DINOV2_WEIGHTS_SHA256=f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb

native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
venv_python() { if [ -x "$1/Scripts/python.exe" ]; then echo "$1/Scripts/python.exe"; else echo "$1/bin/python"; fi; }
reqs_hash() { git hash-object "$1" | cut -c1-12; }
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
sha_ok() { [ -f "$1" ] && [ "$(sha256 "$1")" = "$2" ]; }

MODE=full
case "${1:-}" in
  --smoke) MODE=smoke ;;
  --stage-b) MODE=stage_b ;;
esac

# CI smoke: the runner's default RAM cap is under the preflight's fixed costs (see the header).
SMOKE_CAP=()
if [ "$MODE" = smoke ] && [ "${CI:-}" = true ]; then
  case " $* " in
    *" --ram-cap-gb"*) ;;
    *) SMOKE_CAP=(--ram-cap-gb 5); echo "CI smoke: passing --ram-cap-gb 5 (the runner's default cap is under the preflight's fixed costs)" ;;
  esac
fi

# 1. uv.
if [ -n "${UV:-}" ]; then
  uv="$UV"
elif command -v uv >/dev/null 2>&1; then
  uv="$(command -v uv)"
else
  if [ ! -x "$(venv_python "$RUNS/.boot")" ]; then python3 -m venv "$RUNS/.boot"; fi
  if [ -x "$RUNS/.boot/Scripts/uv.exe" ]; then uv="$RUNS/.boot/Scripts/uv.exe"; else uv="$RUNS/.boot/bin/uv"; fi
  if [ ! -x "$uv" ]; then "$(venv_python "$RUNS/.boot")" -m pip install "uv==$UV_VERSION"; fi
fi
"$uv" --version

# 2. The environment: CUDA 12.8 torch wheels where an NVIDIA driver is present. No --quiet, so the
#    log shows what was downloaded.
if command -v nvidia-smi >/dev/null 2>&1; then TORCH_BACKEND=(--torch-backend cu128); else TORCH_BACKEND=(); fi
VENV="$RUNS/.venv"
STAMP="$VENV/.reqs-$(reqs_hash "$HERE/requirements.txt")"
if [ ! -x "$(venv_python "$VENV")" ] || [ ! -f "$STAMP" ]; then
  rm -rf "$VENV"
  if [ -n "${PYTHON_BASE:-}" ]; then
    "$PYTHON_BASE" -m venv --without-pip "$(native "$VENV")"
  else
    "$uv" venv --python 3.12 "$(native "$VENV")"
  fi
  "$uv" pip install --python "$(native "$(venv_python "$VENV")")" ${TORCH_BACKEND[@]+"${TORCH_BACKEND[@]}"} -r "$(native "$HERE/requirements.txt")"
  touch "$STAMP"
fi
PY="$(venv_python "$VENV")"
"$uv" pip freeze --python "$(native "$PY")" > "$RUNS/pip-freeze.txt"

export HYPOTHESIS_STORAGE_DIRECTORY="$(native "$RUNS/.hypothesis")"
export X4_RUNS="$(native "$RUNS")"
export X4_PIP_FREEZE="$(native "$RUNS/pip-freeze.txt")"

if [ "$MODE" = full ]; then
  # DINOv2 hub code at the pinned commit and the weights, each checked against its sha256: from
  # X4B_DINOV2 (read only) when it holds them, else downloaded. The code is unpacked into runs/.
  SRCD="${X4B_DINOV2:-$RUNS/dinov2}"
  DZ="$SRCD/zip/dinov2.zip"
  if ! sha_ok "$DZ" "$DINOV2_ZIP_SHA256"; then
    DZ="$RUNS/dinov2/zip/dinov2.zip"
    if ! sha_ok "$DZ" "$DINOV2_ZIP_SHA256"; then
      mkdir -p "$RUNS/dinov2/zip"
      curl -sSL -o "$DZ" "https://github.com/facebookresearch/dinov2/archive/$DINOV2_COMMIT.zip"
      sha_ok "$DZ" "$DINOV2_ZIP_SHA256" || { echo "dinov2 code zip: sha256 mismatch" >&2; exit 1; }
    fi
  fi
  if [ ! -d "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT" ]; then
    "$PY" -I -B -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$(native "$DZ")" "$(native "$RUNS/dinov2/code")"
  fi
  export DINOV2_CODE="$(native "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT")"
  TH="$SRCD/torch"
  if ! sha_ok "$TH/hub/checkpoints/$DINOV2_WEIGHTS" "$DINOV2_WEIGHTS_SHA256"; then
    TH="$RUNS/dinov2/torch"
    W="$TH/hub/checkpoints/$DINOV2_WEIGHTS"
    if ! sha_ok "$W" "$DINOV2_WEIGHTS_SHA256"; then
      mkdir -p "$(dirname "$W")"
      curl -sSL -o "$W" "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/$DINOV2_WEIGHTS"
      sha_ok "$W" "$DINOV2_WEIGHTS_SHA256" || { echo "dinov2 weights: sha256 mismatch" >&2; exit 1; }
    fi
  fi
  export TORCH_HOME="$(native "$TH")"

  # X4a's four masked shards, checked file by file against the committed manifest (hashes only).
  : "${X4B_SHARDS:?set X4B_SHARDS to X4a's masked shards directory (or re-export them with X4a's run.sh)}"
  MAN="$HERE/src/data/shards.sha256"
  n=0
  while read -r h f; do
    [ -n "$h" ] || continue
    sha_ok "$X4B_SHARDS/$f" "$h" || { echo "shard manifest: $f missing or sha256 mismatch in $X4B_SHARDS" >&2; exit 1; }
    n=$((n + 1))
  done < "$MAN"
  [ "$(ls "$X4B_SHARDS"/*.npz | wc -l | tr -d ' ')" = "$n" ] || { echo "shard manifest: $X4B_SHARDS holds files the manifest doesn't list" >&2; exit 1; }
  echo "shard manifest: $n files match"
  export X4_SHARD_DIR="$(native "$X4B_SHARDS")"
  export X4_SHARDS_MANIFEST_SHA256="$(sha256 "$MAN")"
  export X4_STAGE_B="$(native "${X4B_STAGE_B:-$RUNS/stage_b.json}")"
fi

# 3. Run. -I keeps the cwd, user site and PYTHON* variables out; -B writes no bytecode into src/;
#    -X utf8 makes text IO UTF-8 on Windows too.
"$PY" -I -B -X utf8 "$(native "$HERE/src/main.py")" ${SMOKE_CAP[@]+"${SMOKE_CAP[@]}"} "$@" 2>&1 | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)-$MODE.log"
exit "${PIPESTATUS[0]}"
