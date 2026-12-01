#!/usr/bin/env bash
# X4c stage 1 (plan.md): on TheaterPC, three phases, each its own (detached) invocation:
#   run.sh --phase prep    the checks, the device checks on the GPU, the PCA fit and the feature and
#                          displacement caches (kept), the oracle and B3; writes runs/<id>/prep.json.
#   run.sh --phase train   X4b's rung R3 under its 90 min cap, never resumed mid-rung: an interrupted
#                          attempt is set aside and the rung restarts from step 0 (at most twice).
#   run.sh --phase score   R3, per-frame K-Means and X4b's checkpoints on the 500 confirmation
#                          frames; writes results.json and results.md next to plan.md.
#   (--phase all, the default, runs the three in one process.)
#   run.sh --device-checks the device checks alone on the GPU before the full run: synthetic frames,
#                          the full run's model and loader settings, X4b's ckpt_R3 from
#                          X4C_X4B_LADDER; writes runs/<id>/device_checks/device_checks.json.
#   run.sh --smoke         the same three phases on synthetic frames, CPU, no downloads besides the
#                          venv: once in one process with a simulated interruption (runs/<id>/smoke/),
#                          then as three separate processes with a real process exit between two
#                          training attempts, as on the PC (src/smoke_phases.py, runs/<id>/smoke_phases/).
#                          plan.md has ci_smoke: true, so CI runs it on macos-15 for every push
#                          that changes this experiment's code (.github/workflows/experiments-smoke.yml;
#                          a smoke over 60 s gets an informational warning there).
# Environment (full run; nothing is downloaded, the plan budgets 0 MB):
#   X4C_SHARDS     directory of X4a's four masked shards (read only), checked against
#                  src/data/shards.sha256.
#   X4C_DINOV2     X4a's runs/<X4a id>/dinov2: zip/dinov2.zip and torch/hub/checkpoints/<weights>,
#                  each sha256-checked; the code is unpacked into runs/<id>/.
#   X4C_X4B_LADDER (optional) X4b's ladder dir with ckpt_R3.pt and ckpt_R2.pt (sha256-pinned in
#                  src/main.py; scored for information, skipped when missing).
#   X4C_X4B_RUN    (optional) X4b's runs/<id> dir, for comparing its cache/pca.npz with the refit.
#   UV, PYTHON_BASE, UV_CACHE_DIR as X4a's run.sh.
#   --ram-cap-gb / --vram-frac override the memory caps (src/memguard.py).
# Works under macOS bash 3.2 and Git Bash on Windows.
set -euo pipefail

EXP_ID=2026-11-30-object-encoder-x4c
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

MODE=all
PHASE=
DEVCHECK=
RAMCAP=
prev=
for a in "$@"; do
  case "$a" in
    --smoke) MODE=smoke ;;
    --ram-cap-gb|--ram-cap-gb=*) RAMCAP=1 ;;
    --device-checks) DEVCHECK=1 ;;
    --stage-b|--stop-after) echo "run.sh: $a is X4b's; X4c has --phase prep|train|score|all" >&2; exit 2 ;;
  esac
  if [ "$prev" = --phase ]; then PHASE="$a"; fi
  prev="$a"
done
if [ -n "$DEVCHECK" ]; then
  if [ -n "$PHASE" ] || [ "$MODE" = smoke ]; then echo "run.sh: --device-checks takes neither --phase nor --smoke" >&2; exit 2; fi
  MODE=device_checks
elif [ "$MODE" != smoke ] && [ -n "$PHASE" ]; then
  MODE="$PHASE"
fi
# CI's macos-15 runner leaves about 3.3 GB available, so the guard's default cap (available - 2 GB)
# is 1.34 GB there, under the smoke's fixed costs alone (memguard.BASE_MAIN 1.5 GB). The smoke on CI
# runs with a 4 GB cap unless one is given (main.DEVIATIONS); both halves get it through "$@".
if [ "$MODE" = smoke ] && [ "${CI:-}" = true ] && [ -z "$RAMCAP" ]; then
  set -- "$@" --ram-cap-gb 4
  echo "run.sh: CI=true and no --ram-cap-gb: the smoke runs with --ram-cap-gb 4"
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

if [ "$MODE" = device_checks ] && [ -n "${X4C_X4B_LADDER:-}" ]; then export X4C_X4B_LADDER="$(native "$X4C_X4B_LADDER")"; fi
if [ "$MODE" != smoke ] && [ "$MODE" != device_checks ]; then
  # DINOv2 hub code at the pinned commit and the weights from X4C_DINOV2, each checked against its
  # sha256. No download fallback: the approved budget is 0 MB.
  : "${X4C_DINOV2:?set X4C_DINOV2 to the X4a runs/<X4a id>/dinov2 directory}"
  DZ="$X4C_DINOV2/zip/dinov2.zip"
  sha_ok "$DZ" "$DINOV2_ZIP_SHA256" || { echo "dinov2 code zip: $DZ missing or sha256 mismatch" >&2; exit 1; }
  if [ ! -d "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT" ]; then
    "$PY" -I -B -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$(native "$DZ")" "$(native "$RUNS/dinov2/code")"
  fi
  export DINOV2_CODE="$(native "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT")"
  TH="$X4C_DINOV2/torch"
  sha_ok "$TH/hub/checkpoints/$DINOV2_WEIGHTS" "$DINOV2_WEIGHTS_SHA256" || { echo "dinov2 weights: missing or sha256 mismatch under $TH" >&2; exit 1; }
  export TORCH_HOME="$(native "$TH")"

  # X4a's four masked shards, checked file by file against the committed manifest (hashes only).
  : "${X4C_SHARDS:?set X4C_SHARDS to the X4a masked shards directory}"
  MAN="$HERE/src/data/shards.sha256"
  n=0
  while read -r h f; do
    [ -n "$h" ] || continue
    sha_ok "$X4C_SHARDS/$f" "$h" || { echo "shard manifest: $f missing or sha256 mismatch in $X4C_SHARDS" >&2; exit 1; }
    n=$((n + 1))
  done < "$MAN"
  [ "$(ls "$X4C_SHARDS"/*.npz | wc -l | tr -d ' ')" = "$n" ] || { echo "shard manifest: $X4C_SHARDS holds files the manifest doesn't list" >&2; exit 1; }
  echo "shard manifest: $n files match"
  export X4_SHARD_DIR="$(native "$X4C_SHARDS")"
  export X4_SHARDS_MANIFEST_SHA256="$(sha256 "$MAN")"
  if [ -n "${X4C_X4B_LADDER:-}" ]; then export X4C_X4B_LADDER="$(native "$X4C_X4B_LADDER")"; fi
  if [ -n "${X4C_X4B_RUN:-}" ]; then export X4C_X4B_RUN="$(native "$X4C_X4B_RUN")"; fi
fi

# 3. Run. -I keeps the cwd, user site and PYTHON* variables out; -B writes no bytecode into src/;
#    -X utf8 makes text IO UTF-8 on Windows too.
"$PY" -I -B -X utf8 "$(native "$HERE/src/main.py")" "$@" 2>&1 | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)-$MODE.log"
rc="${PIPESTATUS[0]}"
# The smoke then runs prep, train and score again as separate processes, as on the PC, with a real
# process exit between two training attempts (src/smoke_phases.py; runs/<id>/smoke_phases/).
if [ "$rc" = 0 ] && [ "$MODE" = smoke ] && [ -z "$PHASE" ]; then
  "$PY" -I -B -X utf8 "$(native "$HERE/src/smoke_phases.py")" "$@" 2>&1 | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)-smoke_phases.log"
  rc="${PIPESTATUS[0]}"
fi
exit "$rc"
