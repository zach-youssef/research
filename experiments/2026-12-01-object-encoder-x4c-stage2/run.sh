#!/usr/bin/env bash
# X4c stage 2, remedy round (a) (plan.md): on TheaterPC, one resumable job:
#   run.sh [--ram-cap-gb N]            prep (the checks, the device checks on the GPU, the caches:
#                                      stage 1's kept ones when they match, B3), arms a1 and a2
#                                      (each under its own 90 min cap), then scoring against stage
#                                      1's pinned R3; writes results.json and results.md next to
#                                      plan.md.
#   run.sh --resume [--ram-cap-gb N]   the launcher's resume command: continues runs/<id> (an
#                                      interrupted arm from its last checkpoint, bit-exactly).
#   run.sh --device-checks             the device checks alone on the GPU before the full run:
#                                      synthetic frames, the full run's model and loader settings,
#                                      the pinned R3 from X4C_R3_CKPT; with X4C_SHARDS (and
#                                      X4C_CACHE) set, also the real data: the four shards read
#                                      through the run's reader, stage 1's kept caches matched
#                                      (never built) and R3 rescored on the 500 confirmation
#                                      frames; writes runs/<id>/device_checks/device_checks.json.
#   run.sh --smoke                     the whole run on synthetic frames on the CPU, under
#                                      runs/<id>/smoke/, as two processes: the first dies in arm a1
#                                      between two checkpoints (os._exit), the second resumes it,
#                                      checks it against an uninterrupted a1, and finishes. plan.md
#                                      has ci_smoke: true (CI on macos-15).
# Environment (full run; nothing is downloaded, the plan budgets 0 MB):
#   X4C_SHARDS     X4a's four masked shards (read only), checked against src/data/shards.sha256.
#   X4C_CACHE      (optional) stage 1's kept cache dir (runs/2026-11-30-object-encoder-x4c/cache),
#                  read only: reused when its done-markers match, else the cache is rebuilt here.
#   X4C_DINOV2     X4a's runs/<X4a id>/dinov2 (zip and weights, sha256-checked); needed only when
#                  the feature cache is rebuilt.
#   X4C_R3_CKPT    stage 1's ladder/ckpt_R3.pt (sha256-pinned in src/main.py).
#   X4C_R3_REPRO   (optional) stage 1's reproduction ckpt_R3.pt: state-dict comparison, informational.
#   UV, PYTHON_BASE, UV_CACHE_DIR as X4a's run.sh.
#   --ram-cap-gb / --vram-frac override the memory caps (src/memguard.py).
# Works under macOS bash 3.2 and Git Bash on Windows.

set -euo pipefail

EXP_ID=2026-12-01-object-encoder-x4c-stage2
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
DEVCHECK=
RAMCAP=
for a in "$@"; do
  case "$a" in
    --smoke) MODE=smoke ;;
    --ram-cap-gb|--ram-cap-gb=*) RAMCAP=1 ;;
    --device-checks) DEVCHECK=1 ;;
    --phase|--smoke-exit-at) echo "run.sh: $a is not an option here (stage 2 runs as one resumable job; see the header)" >&2; exit 2 ;;
  esac
done
if [ -n "$DEVCHECK" ]; then
  if [ "$MODE" = smoke ]; then echo "run.sh: --device-checks doesn't take --smoke" >&2; exit 2; fi
  MODE=device_checks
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

for v in X4C_R3_CKPT X4C_R3_REPRO; do
  eval "val=\${$v:-}"
  if [ -n "$val" ]; then export "$v=$(native "$val")"; fi
done
if [ "$MODE" = all ]; then
  : "${X4C_R3_CKPT:?set X4C_R3_CKPT to the stage-1 ladder/ckpt_R3.pt}"
  : "${X4C_SHARDS:?set X4C_SHARDS to the X4a masked shards directory}"
fi
if [ "$MODE" = all ]; then
  # DINOv2 (only for a rebuild of the feature cache): the hub code at the pinned commit and the
  # weights from X4C_DINOV2, each checked against its sha256. No download fallback.
  if [ -n "${X4C_DINOV2:-}" ]; then
    DZ="$X4C_DINOV2/zip/dinov2.zip"
    sha_ok "$DZ" "$DINOV2_ZIP_SHA256" || { echo "dinov2 code zip: $DZ missing or sha256 mismatch" >&2; exit 1; }
    if [ ! -d "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT" ]; then
      "$PY" -I -B -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$(native "$DZ")" "$(native "$RUNS/dinov2/code")"
    fi
    export DINOV2_CODE="$(native "$RUNS/dinov2/code/dinov2-$DINOV2_COMMIT")"
    TH="$X4C_DINOV2/torch"
    sha_ok "$TH/hub/checkpoints/$DINOV2_WEIGHTS" "$DINOV2_WEIGHTS_SHA256" || { echo "dinov2 weights: missing or sha256 mismatch under $TH" >&2; exit 1; }
    export TORCH_HOME="$(native "$TH")"
  fi
fi
if [ "$MODE" = all ] || { [ "$MODE" = device_checks ] && [ -n "${X4C_SHARDS:-}" ]; }; then
  # X4a's four masked shards, checked file by file against the committed manifest (hashes only).
  MAN="$HERE/src/data/shards.sha256"
  n=0
  while read -r h f; do
    [ -n "$h" ] || continue
    sha_ok "$X4C_SHARDS/$f" "$h" || { echo "shard manifest: $f missing or sha256 mismatch in $X4C_SHARDS" >&2; exit 1; }
    n=$((n + 1))
  done < "$MAN"
  m=0
  for f in "$X4C_SHARDS"/*.npz; do [ -e "$f" ] && m=$((m + 1)); done
  [ "$m" = "$n" ] || { echo "shard manifest: $X4C_SHARDS holds $m .npz files, the manifest lists $n" >&2; exit 1; }
  echo "shard manifest: $n files match"
  export X4_SHARD_DIR="$(native "$X4C_SHARDS")"
  export X4_SHARDS_MANIFEST_SHA256="$(sha256 "$MAN")"
  if [ -n "${X4C_CACHE:-}" ]; then export X4C_CACHE="$(native "$X4C_CACHE")"; fi
fi

# 3. Run. -I keeps the cwd, user site and PYTHON* variables out; -B writes no bytecode into src/;
#    -X utf8 makes text IO UTF-8 on Windows too; -u for the launcher's log.
run_main() {
  "$PY" -I -B -u -X utf8 "$(native "$HERE/src/main.py")" "$@" 2>&1 | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)-$MODE.log"
  return "${PIPESTATUS[0]}"
}
if [ "$MODE" = smoke ]; then
  # The first process must die in a1 with the smoke's exit code (75); the second resumes it.
  rc=0
  run_main "$@" --smoke-exit-at 13 || rc=$?
  if [ "$rc" != 75 ]; then echo "run.sh: the smoke's first process exited $rc, not 75 (its simulated death in a1)" >&2; exit 1; fi
  echo "run.sh: the smoke's first process died in a1 as planned; resuming"
  rc=0
  run_main "$@" --resume || rc=$?
  exit "$rc"
fi
rc=0
run_main "$@" || rc=$?
exit "$rc"
