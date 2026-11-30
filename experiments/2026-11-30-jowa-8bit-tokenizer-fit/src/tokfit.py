"""The reconstruction ratio and the stand-in tokenizer for CI (numpy only).

The ratio is `2026-11-29-jowa-mspacman-borrow/src/gate.py`'s `recon_ratio`: pixels in [0, 1]
(float32), each frame's reconstruction MSE divided by its pixel variance (population), the
mean over frames; a frame of zero variance is left out and counted.
"""

import numpy as np

SIZE = 84


def frame_ratios(x, rec):
    """Per-frame MSE / variance for float arrays (n, 84, 84) in [0, 1]; NaN where the variance
    is 0 (left out by `summarise`)."""
    x = np.asarray(x, np.float64)
    rec = np.asarray(rec, np.float64)
    var = x.reshape(len(x), -1).var(axis=1)
    mse = ((rec - x) ** 2).reshape(len(x), -1).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, mse / np.where(var > 0, var, 1), np.nan), var


def summarise(ratios):
    r = np.asarray(ratios, np.float64)
    ok = r[~np.isnan(r)]
    if not len(ok):
        raise ValueError("every frame has zero variance")
    return {"ratio": float(ok.mean()), "frames": int(len(ok)), "flat_frames": int(len(r) - len(ok)),
            "ratio_min": float(ok.min()), "ratio_max": float(ok.max())}


def to_unit(frames_u8):
    return np.asarray(frames_u8, np.float32) / np.float32(255)


class StandIn:
    """A stand-in with the tokenizer's interface, for CI and the smoke's failure paths (no
    weights there): "encodes" each frame as its 2x2-pooled 42x42 grid quantized to 32 levels and
    "decodes" by nearest upsampling. Deterministic, so the load check's thresholds mean the same
    on it: about 0.75 on uniform noise (> 0.5), well under 0.1 on blocky frames. `broken=True`
    decodes every frame to its mean (ratio 1 on any frame), to exercise a failed load check."""

    def __init__(self, broken=False):
        self.broken = broken

    def reconstruct(self, x):
        x = np.asarray(x, np.float32)
        if self.broken:
            return np.broadcast_to(x.mean(axis=(1, 2), keepdims=True), x.shape).copy()
        n = len(x)
        z = x.reshape(n, SIZE // 2, 2, SIZE // 2, 2).mean(axis=(2, 4))
        z = np.round(z * 31) / 31
        return np.repeat(np.repeat(z, 2, axis=1), 2, axis=2)
