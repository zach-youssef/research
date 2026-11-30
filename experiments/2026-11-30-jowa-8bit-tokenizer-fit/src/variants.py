"""The frame variants and upstream's preprocessing (numpy and cv2; plan.md, "Variants").
Every function takes and returns uint8 gray frames."""

import cv2
import numpy as np

from crops import letterbox_size

SIZE = 84


def crop(frame, box):
    """`box` is (x, y, w, h) in the frame's pixels; raises if it isn't inside the frame."""
    x, y, w, h = box
    fh, fw = frame.shape[-2:]
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > fw or y + h > fh:
        raise ValueError("crop box %s is outside the %dx%d frame" % (box, fw, fh))
    return frame[..., y:y + h, x:x + w]


def area(frame, size=(SIZE, SIZE)):
    """cv2 INTER_AREA to (height, width)."""
    return cv2.resize(np.ascontiguousarray(frame), (size[1], size[0]), interpolation=cv2.INTER_AREA)


def squash(frame, box):
    return area(crop(frame, box))


def pad(scaled):
    """Centre an already scaled crop (letterbox_size) on an 84x84 black frame."""
    sh, sw = scaled.shape[-2:]
    out = np.zeros(scaled.shape[:-2] + (SIZE, SIZE), np.uint8)
    y, x = (SIZE - sh) // 2, (SIZE - sw) // 2
    out[..., y:y + sh, x:x + sw] = scaled
    return out


def letterbox(frame, box):
    """cv2 letterbox (synthetic data and checks only; the run's B comes from the harness's own
    resize at letterbox_size, then pad)."""
    c = crop(frame, box)
    return pad(area(c, letterbox_size(*c.shape)))


def histogram(frames):
    """The pooled 256-bin gray histogram of `frames` (any shape), as float64 counts."""
    return np.bincount(np.asarray(frames, np.uint8).ravel(), minlength=256).astype(np.float64)


def match_lut(source_hist, ref_hist):
    """The CDF histogram-matching lookup table: each source level goes to the smallest
    reference level whose CDF reaches the source level's CDF. Monotone by construction."""
    s = np.cumsum(source_hist) / source_hist.sum()
    r = np.cumsum(ref_hist) / ref_hist.sum()
    lut = np.searchsorted(r, s - 1e-12, side="left")
    return np.clip(lut, 0, 255).astype(np.uint8)


def hist_match(frame, ref_hist):
    """Variant C: the frame's own histogram matched to `ref_hist`."""
    return match_lut(histogram(frame), ref_hist)[frame]


def pool_resize(pair):
    """Upstream's AtariPreprocessing._pool_and_resize: np.maximum of the step's last 2 gray
    frames, then cv2.resize to 84x84 with INTER_AREA."""
    return area(np.maximum(pair[0], pair[1]))


def bt601(rgb):
    """BT.601 gray of an RGB frame (cv2's RGB2GRAY)."""
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)


def cv2_maxdiff(native, a84):
    """Diagnostic: cv2 INTER_AREA of the native export against the harness's 84x84 export (the
    harness's "area" is a Box convolution, so this isn't 0)."""
    got = np.stack([area(f) for f in native]).astype(int)
    return int(np.abs(got - a84.astype(int)).max())
