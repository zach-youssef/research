#!/usr/bin/env bash
# AdaWorld shmup latent actions. Usage:
#   run.sh --generate      tier 1: play the ALE episodes, writing runs/<id>/frames/*.npz (Mac, CPU)
#   run.sh                 full tier-1 run on those frames (CUDA host; writes results.json, results.md, figures/)
#   run.sh --smoke         CPU smoke test (< 1 min, generates its own frames; writes only under runs/<id>/smoke/)
#   run.sh --tier2-import <folder>    tier 2: import the user's ROM dumps into the tier-2 venv
#   run.sh --tier2-generate           tier 2: generate console frames (Mac or Linux, CPU)
#   run.sh --tier2                    tier 2: encode and probe the generated frames (CUDA host)
# Works under macOS/Linux bash and Git Bash on Windows. Optional environment:
#   UV           path to a uv 0.13.9 executable (otherwise bootstrapped with pip into runs/)
#   PYTHON_BASE  a CPython 3.12 interpreter to build the venv from (otherwise uv picks 3.12)
#   HF_HOME      Hugging Face cache (weights are downloaded there, outside the checkout)
#   ALE_PY_SITE  --generate and --smoke: site-packages of the shared ale-py 0.12.1 install. ale-py is
#                never installed into this experiment's venvs: its wheel ships the Atari ROMs.
set -euo pipefail

EXP_ID=2026-11-25-adaworld-shmup-latents
UV_VERSION=0.13.9
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RUNS="$REPO/runs/$EXP_ID"
mkdir -p "$RUNS/logs"

native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
venv_python() { if [ -x "$1/Scripts/python.exe" ]; then echo "$1/Scripts/python.exe"; else echo "$1/bin/python"; fi; }
reqs_hash() { git hash-object "$1" | cut -c1-12; }

# 1. uv, pinned.
if [ -n "${UV:-}" ]; then
  uv="$UV"
else
  if [ ! -x "$(venv_python "$RUNS/.boot")" ]; then python3 -m venv "$RUNS/.boot"; fi
  if [ -x "$RUNS/.boot/Scripts/uv.exe" ]; then uv="$RUNS/.boot/Scripts/uv.exe"; else uv="$RUNS/.boot/bin/uv"; fi
  if [ ! -x "$uv" ]; then "$(venv_python "$RUNS/.boot")" -m pip install --quiet "uv==$UV_VERSION"; fi
fi
"$uv" --version | grep -q "^uv $UV_VERSION" || { echo "uv $UV_VERSION required" >&2; exit 1; }

# torch build: CUDA 12.8 wheels where an NVIDIA driver is present, PyPI's default build elsewhere.
if command -v nvidia-smi >/dev/null 2>&1; then TORCH_BACKEND=(--torch-backend cu128); else TORCH_BACKEND=(); fi

make_venv() {  # make_venv <dir> <requirements file> [extra uv args]
  local dir="$1" req="$2"; shift 2
  local stamp="$dir/.reqs-$(reqs_hash "$req")"
  if [ -x "$(venv_python "$dir")" ] && [ -f "$stamp" ]; then return; fi
  rm -rf "$dir"
  if [ -n "${PYTHON_BASE:-}" ]; then
    "$PYTHON_BASE" -m venv --without-pip "$(native "$dir")"
  else
    "$uv" venv --quiet --python 3.12 "$(native "$dir")"
  fi
  "$uv" pip install --quiet --python "$(native "$(venv_python "$dir")")" "$@" -r "$(native "$req")"
  touch "$stamp"
}

# 2. Tier-2 frame generation and ROM import use their own small venv (stable-retro has no
#    Windows wheel, and its gym-retro data must not mix with the tier-1 environment).
case "${1:-}" in
  --tier2-import|--tier2-generate)
    make_venv "$RUNS/.venv-tier2gen" "$HERE/src/tier2/requirements-generate.txt"
    PY2="$(venv_python "$RUNS/.venv-tier2gen")"
    "$PY2" -I -B -X utf8 "$(native "$HERE/src/tier2/generate.py")" --runs-dir "$(native "$RUNS")" "$@" 2>&1 \
      | tee "$RUNS/logs/tier2gen-$(date +%Y%m%dT%H%M%S).log"
    exit "${PIPESTATUS[0]}"
    ;;
esac

# 3. Tier-1 frame generation: its own small venv; ale_py comes from ALE_PY_SITE.
gen_frames() {  # gen_frames [--smoke]
  make_venv "$RUNS/.venv-gen" "$HERE/src/requirements-generate.txt"
  "$(venv_python "$RUNS/.venv-gen")" -I -B -X utf8 "$(native "$HERE/src/generate_frames.py")" \
    --runs-dir "$(native "$RUNS")" --exp-dir "$(native "$HERE")" "$@" 2>&1 \
    | tee "$RUNS/logs/generate-$(date +%Y%m%dT%H%M%S)${1:+-${1#--}}.log"
  return "${PIPESTATUS[0]}"
}
case "${1:-}" in
  --generate) shift; gen_frames "$@"; exit $? ;;
  --smoke) gen_frames --smoke ;;
esac

# 4. Tier-1 environment.
make_venv "$RUNS/.venv" "$HERE/requirements.txt" ${TORCH_BACKEND[@]+"${TORCH_BACKEND[@]}"}
PY="$(venv_python "$RUNS/.venv")"

# 5. Run. Checks first (inside main.py); -I keeps the cwd, user site and PYTHON* variables out; -X utf8 makes text IO and stdout UTF-8 on Windows too (default cp1252); -B writes no bytecode into src/
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_TELEMETRY=1
"$PY" -I -B -X utf8 "$(native "$HERE/src/main.py")" --runs-dir "$(native "$RUNS")" --exp-dir "$(native "$HERE")" "$@" 2>&1 \
  | tee "$RUNS/logs/$(date +%Y%m%dT%H%M%S)${1:+-${1#--}}.log"
exit "${PIPESTATUS[0]}"
