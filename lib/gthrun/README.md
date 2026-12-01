# gthrun

The run machinery that experiments on harness shards share, extracted from X4b
(`experiments/2026-11-29-object-encoder-x4b/src`) so the next experiment imports it instead of
copying it. It covers reading shards, keeping a run under its RAM and VRAM caps, data loaders
that resume bit-exactly, measuring and choosing settings, profiling, and writing
`results.json` and `results.md` the way docs/experiments.md asks.

X4b's and X4c's own `src/` stay as merged; they don't import this package.

Like `lib/gthbaselines`, this package pins its third-party dependencies (`requirements.txt`,
Python 3.12), so the repo's stdlib-only, Python 3.9 rule for `tools/` doesn't apply to it.

## Use

An experiment's entry script (`src/main.py`) starts with this bootstrap, before importing torch,
`gthrun.<module>` or its own modules. It puts its own `src/` and the repo's `lib/` on
`sys.path`, so a run works the same under `python -I` (which ignores `PYTHONPATH` and, since
Python 3.11, leaves the script's own directory off the path too); spawned loader workers
inherit that `sys.path`. It also sets `CUBLAS_WORKSPACE_CONFIG` when unset: cuBLAS reads it when
CUDA starts, and `resume.set_kernels(deterministic=True)` refuses to run once CUDA is up
without it, since the run would not replay.

```python
# lib/gthrun bootstrap: before importing torch, gthrun or anything from src/
import os
import sys

if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):  # unset or empty
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # gthrun.resume.CUBLAS_WORKSPACE
_SRC = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_SRC, os.path.normpath(os.path.join(_SRC, "..", "..", "..", "lib"))]
```

Its plan declares `uses_lib: [gthrun]` (docs/experiments.md, "plan.md"): `results.json` then
records the tree id of `lib/gthrun` in `inputs.lib`, `kb.py check` compares it with HEAD as it
does `inputs.src`, and the CI smoke reruns the experiment when `lib/gthrun` changes. Other
experiments change this package after yours is done: `kb.py check` then only warns, naming the
package, and a rerun uses the recorded tree (`git archive <tree>`).
`kb.py check` refuses a plan whose `src/` imports from `lib/` without declaring it, and
`write_results` refuses a run that imported an undeclared one. The experiment's
`requirements.txt` pins the same versions as `lib/gthrun/requirements.txt` (plus its own). The
harness reader (`gtharness.shards`) comes from the harness at the commit in `check.sh`.

| Module | What it gives |
|---|---|
| `shards` | `Shard`: a harness shard's frames, labels, sprites and sprite masks through LRU caches of decoded chunks (sizes required), with one reopen-and-retry on a flaky zip read, logged to `$GTHRUN_READ_RETRY_LOG` |
| `memguard` | RAM and VRAM caps, private-memory measurement of the process tree, the preflight report, the measured per-worker charge, `MemoryGuard` (trips, kills loader workers, hard-exits past the grace) |
| `loader` | `make_loader` (spawn workers, a watchdog timeout, a private seeded generator), `IndexedStream`/`replay_loader` (batch `k` depends only on the seed and `k`), worker cleanup |
| `resume` | atomic JSON and checkpoint writes, RNG state round trips, `set_kernels(deterministic=...)`, `Clock` |
| `device` | sync, peaks, `free_device`, and `freeing(device)`, which frees on the way out even when the body raises |
| `measure` | `measure` one setting (each failure becomes a status: `ram`, `oom`, `timeout`, `error`), step-time summaries, `numeric_check`, the one VRAM rule `fits`, `choose`, `want_more_workers`, `ram_skip` |
| `rowstore` | `RowStore`: measured rows keyed by kind, name, parameters and code inputs; reuses only successes |
| `profiler` | `profile` one setting with `torch.profiler`; the GPU idle share from the trace |
| `stats` | the stratified bootstrap, pooled ratios, the fixed-effect slope and their intervals (resample count and seed required; X4b's are `BOOT_N`, `BOOT_SEED`) |
| `results` | provenance (commits, dirtiness, input tree hashes, `inputs.lib`), `Invocations` (provenance and wall clock per invocation, `fresh` required), the Reproduce block with the plan's tolerances, `write_results` |

## What changed from X4b

- **Worker charge.** The preflight's RAM charge for loader workers was a fixed estimate. Now
  `memguard.measure_worker_charge` starts the loader, reads a few batches and returns the
  largest worker's lifetime peak private memory (`peak_pagefile` on Windows, the lifetime-max
  physical footprint on macOS, `VmHWM` on Linux), so a spike between two batches counts;
  `loader_items` charges it for every worker.
  `WORKER_PRIOR` (2.0 GB on Windows, 0.4 GB elsewhere) remains only for when no measurement is
  possible, and the caller names it as the source. Only the loader's own worker pids are
  counted, not the multiprocessing resource tracker.
- **Replay resume.** `IndexedStream` makes batch `k` a function of `(seed, k)` alone, and
  `Replay` checks that batches arrive in order. A run that resumes at step `k` with
  `set_kernels(deterministic=True)` gets bit-identical losses, whatever the worker count before
  and after. Creating a DataLoader iterator draws a seed from torch's global RNG, which moved
  the model's dropout after a resume; `make_loader` takes a required `seed` and draws from its
  own generator instead.
- **Profiler.** X4b summed the device time in `key_averages()`, which counts the
  `ProfilerStep#` annotation's device row on top of its kernels and gave idle shares below 0.
  The idle share is now 1 − |the union of kernel, memcpy and memset intervals within the active
  steps| / their span. The top-ops table leaves out the step rows.
- **One VRAM rule.** X4b picked settings with `peak_reserved + 1.5 GiB ≤ card total` and
  checked rungs with `peak_alloc + 1 GiB ≤ cap`, so a picked setting could fail every rung.
  `measure.fits(row, vram_cap, headroom)` is the one rule for both, and the headroom is a
  required argument.
- **Loader timeout.** A timer that fires once a batch has arrived does nothing (X4b could kill
  the workers anyway and report the next batch as a timeout).
- **Results writer.** `results.write_results` writes both files with docs/experiments.md's
  sections in order. `Invocations` records each invocation's provenance and wall clock: a
  fresh start removes the old ledger, a resume refuses a tree whose inputs differ from the
  run's first invocation, and `write_results` refuses results when any invocation ran other
  code or a dirty tree (outside an exploratory run), then writes `wall_clock_s` and the
  `invocations` list. Checks must be listed, or be `- none (<why>)`. `reproduce_lines` fills
  the Reproduce template with the plan's `tolerance` lines. On MPS, `env.gpu` names the chip.

## Testing

`lib/gthrun/check.sh` builds `runs/gthrun/` the first time (a pinned uv, the venv, and the
harness at its pinned commit with its extension built by maturin), then runs `tests/` with
`PYTHONPATH` unset. On macOS arm64 the venv comes from `requirements.txt`; on Windows (Git Bash
on TheaterPC) from `requirements-windows-cuda.txt` (torch 2.10.0+cu128, Python 3.12 named by
`GTHRUN_PYTHON`); other hosts are refused. Each set's header has the command that regenerates
it. CI (`.github/workflows/lib-gthrun.yml`, macOS arm64) runs it on every push or pull request
that touches `lib/gthrun`.

The tests port X4b's generic checks: `check_shard_io` → `test_shards`, `check_memguard` →
`test_memguard`, `check_stagep` → `test_measure` and `test_profiler`, `check_bootstrap` →
`test_stats`, and the resume parts of `check_ladder` → `test_resume`. Tests marked `cuda` (the
bit-exact replay on CUDA, the profiler's idle share, the CUDA RNG round trip, `freeing`
returning cached blocks) skip without CUDA; `check.sh --cuda` (Windows only) makes them fail
instead of skipping. Run it on TheaterPC only under the GPU slot (docs/experiments.md, "Budgets
and the GPU"). `test_bootstrap` runs an experiment-shaped script under `python -I`.

To run one file while developing (from the repo root; `conftest.py` puts `lib/` on the path):

```sh
runs/gthrun/.venv/bin/python -m pytest -q -p no:cacheprovider lib/gthrun/tests/test_resume.py
```
