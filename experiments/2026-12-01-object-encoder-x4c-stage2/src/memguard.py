"""lib/gthrun's memory safeguards (caps, guard, worker charge, report), plus X4c's preflight
items for this model and pipeline.

`preflight` is X4c stage 1's (memguard.py there) with one change: the loader workers' items come
from gthrun.memguard.loader_items with a per-worker charge (measured on this machine, or the
prior named explicitly) instead of stage 1's BASE_WORKER, and the queue is counted there.
"""

import sys

from gthrun.memguard import *  # noqa: F401,F403
from gthrun.memguard import GB, loader_items

# Rough fixed costs (interpreter, torch, numpy/scipy/sklearn, CUDA context host side), in the
# measure the guard caps (PRIVATE_MEASURE), deliberately generous. Windows commit charge counts
# every committed page of the loaded DLLs, so it is much larger there than macOS's footprint.
BASE_MAIN = 1.5 * GB
# The PC's main process: 5.22 GB of commit with 1.32 GB of shard caches (phase-1 rerun profile),
# so about 3.9 GB beside the caches; 1.5 + 2.5 GB.
BASE_CUDA_HOST = (2.5 if sys.platform == "win32" else 1.0) * GB


CALIB = 7.16 / 5.44


def preflight(cfg, *, worker_charge, n_sources, frame_hw, chunk, cache_limits, recognizer, recog_tokens, recog_dim, n_params, device, n_eval, n_probe_total, feat_row_bytes, disp_row_bytes):
    """Expected peak bytes of the large allocations, from the configured sizes.

    worker_charge: (per-worker bytes, source) for gthrun.memguard.loader_items: the charge
    measured on this machine (measure_worker_charge; it holds the worker's caches) or
    (WORKER_PRIOR, "prior") before that, when the caches are added from cache_limits.

    Returns (host_fixed, stages_host, stages_dev): lists of (name, bytes). Stages run one after another,
    so per side the peak is the fixed costs plus the largest stage; `fits` compares those with
    the caps.
    """
    h, w = frame_hw
    frame_b = h * w * 3
    mask_b = h * w * 2
    fc, mc = cache_limits  # frame and mask chunks a Shard keeps decoded
    shard_cache = n_sources * chunk * (fc * frame_b + mc * mask_b)
    workers = cfg["workers"]
    B, T, K = cfg["batch"], 4, cfg["K"]
    gh, gw = 56, 80
    P = gh * gw
    C = 3 + cfg["pca_dim"]
    on_cpu = device == "cpu"

    host_fixed = [
        ("interpreter + libraries (main)", BASE_MAIN + (BASE_CUDA_HOST if device == "cuda" else 0)),
        ("shard chunk caches (main)", shard_cache),
    ]
    per_worker, source = worker_charge
    # Workers decode frames only (ClipBatches reads no owner plane), so their mask caches stay empty.
    worker_cache = 0 if source != "prior" else n_sources * chunk * fc * frame_b
    host_fixed += loader_items(workers, per_worker, worker_cache, B * (T * frame_b + T * feat_row_bytes + (T - 1) * disp_row_bytes), source)
    feat_b = cfg["feat_batch"] * recog_tokens * recog_dim
    stages_host = {
        "pca_fit": [
            ("PCA-fit patches (float32, + float64 copy)", n_probe_total * cfg["probe_patches"] * recog_dim * (4 + 8)),
            ("recognizer batch output (float32 + float64 PCA copies)", feat_b * (4 + 8 + 8)),
        ],
        "feature_cache": [("recognizer batch output (float32 + float64 PCA copies)", feat_b * (4 + 8 + 8)), ("cache rows of one batch", cfg["feat_batch"] * feat_row_bytes)],
        "train": [
            ("one batch in the main process: clips, all T frames' feature rows, displacements", B * (T * frame_b + T * feat_row_bytes + (T - 1) * disp_row_bytes) * (1 if workers else 2)),
            ("one batch's feature rows, fp16 and float32 on the host", B * T * feat_row_bytes * 3),
        ],
        "eval": [("evaluation outputs (2 label grids per clip)", n_eval * P * 2 * 2), ("one native label map per frame in scoring", 4 * h * w * 4 * 4)],
    }

    # Device side (also host when the device is the CPU).
    params = n_params * 4
    train = [
        ("model params + grads + AdamW moments (float32)", params * 4),
        ("batch on device (rgb, diff, block-match temporaries)", B * T * 3 * h * w * 4 * 4),
        ("encoder activations", T * B * (64 * (h // 2) * (w // 2) + 4 * 128 * P) * 4 * 2),
        ("slot attention (3 iterations x logits, attn, weights)", T * 3 * 3 * B * K * P * 4),
        ("decoder: alpha logits, softmax and per-chunk outputs", T * (2 * B * K * P + (K // cfg["dec_chunk"]) * B * P * C) * 4),
        ("decoder: one chunk recomputed in backward (hidden x 4)", 4 * B * cfg["dec_chunk"] * P * cfg["dec_hidden"] * 4),
        ("feature targets (and, with feat_in, the T input frames)", B * T * P * cfg["pca_dim"] * 4 * 2),
    ]
    # X4a measured 7.16 GB against an estimate of 5.44 GB: autograd keeps more activations than the
    # terms above count. Recalibrated by that ratio on the activation terms (plan.md, "Preflight vs
    # actual VRAM").
    act = sum(b for n, b in train[2:])
    train.append(("autograd-saved activations not counted above (X4a calibration x%.2f)" % (CALIB - 1), int(act * (CALIB - 1))))
    heads = 6
    patch = 14
    tiny = [  # the smoke's recognizer (recog.TinyRecognizer): one 14 px stride-14 conv, no attention
        ("tiny recognizer weights (float32)", recog_dim * 3 * patch * patch * 4),
        ("tiny recognizer input (resized, normalised, float32)", cfg["feat_batch"] * recog_tokens * 3 * patch * patch * 4 * 2),
        ("tiny recognizer conv output (float32)", cfg["feat_batch"] * recog_tokens * recog_dim * 4 * 2),
    ]
    recog = tiny if recognizer == "tiny" else [
        ("recognizer weights (fp16)", 22_100_000 * 2),
        ("recognizer attention matrices (fp16, scores + softmax)", cfg["feat_batch"] * heads * (recog_tokens + 5) ** 2 * 2 * 2),
        ("recognizer token activations", cfg["feat_batch"] * (recog_tokens + 5) * recog_dim * 2 * 12),
        ("recognizer input (896x616, float32)", cfg["feat_batch"] * 3 * 616 * 896 * 4 * 2),
    ]
    stages_dev = {"pca_fit": recog, "feature_cache": recog, "train": train, "eval": train[:2] + [("eval forward, no grad", B * T * K * P * 4 * 3)]}
    if on_cpu:
        for k, v in stages_dev.items():
            stages_host[k] = stages_host[k] + v
        stages_dev = {}
    return host_fixed, stages_host, stages_dev


