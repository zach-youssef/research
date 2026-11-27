"""Display rotation for the labeller. Coordinates are continuous (pixel corners): native pixel
(x, y) covers [x, x + 1) x [y, y + 1). The upright (tate) view of these boards is the native
frame turned 90 degrees counter-clockwise (np.rot90 with k = 1)."""

import numpy as np

MODES = ("up", "native", "cw")


def affine(mode, screen):
    """(a, b, c, d, e, f): u = a x + b y + c, v = d x + e y + f; and the display (width, height)."""
    w, h = screen
    if mode == "native":
        return (1, 0, 0, 0, 1, 0), (w, h)
    if mode == "up":
        return (0, 1, 0, -1, 0, w), (h, w)
    if mode == "cw":
        return (0, -1, h, 1, 0, 0), (h, w)
    raise ValueError(mode)


def rotate_image(img, mode):
    if mode == "native":
        return img
    if mode == "up":
        return np.rot90(img, 1)
    if mode == "cw":
        return np.rot90(img, -1)
    raise ValueError(mode)


def to_display(pt, mode, screen):
    (a, b, c, d, e, f), _ = affine(mode, screen)
    x, y = pt
    return (a * x + b * y + c, d * x + e * y + f)


def to_native(pt, mode, screen):
    (a, b, c, d, e, f), _ = affine(mode, screen)
    u, v = pt
    det = a * e - b * d
    # inverse of [[a, b], [d, e]] (det is +-1 for these rotations, so this is exact)
    x = (e * (u - c) - b * (v - f)) / det
    y = (-d * (u - c) + a * (v - f)) / det
    return (int(round(x)), int(round(y)))


def box_to_display(box, mode, screen):
    """box (x0, y0, x1, y1), exclusive corners."""
    p = to_display((box[0], box[1]), mode, screen)
    q = to_display((box[2], box[3]), mode, screen)
    return (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))


def box_to_native(box, mode, screen):
    p = to_native((box[0], box[1]), mode, screen)
    q = to_native((box[2], box[3]), mode, screen)
    return (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
