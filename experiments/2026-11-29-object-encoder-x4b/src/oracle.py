"""The stride-4 majority-owner oracle and the one-label prediction (plan.md, "Engineering fixes":
the oracle in src/checks/).

The oracle labels every 4x4 cell with the owner code that holds most of its pixels and scores
that grid, upsampled by `train.native`, through `evaluate.score`: the best a stride-4 slot grid
can do, so a model's recall is read against it. The one-label prediction gives every pixel the
same label: recall 0 and merge_rate 1 by construction. Both use the owner planes, which are
evaluation targets only (never model input).
"""

import numpy as np

import evaluate as E
from motion import CELL
from train import native


def majority_grid(owner, cell=CELL):
    """owner int[H, W] -> int[H/cell, W/cell], each cell's most frequent code (ties: the
    smallest code)."""
    h, w = owner.shape
    blocks = owner.reshape(h // cell, cell, w // cell, cell).transpose(0, 2, 1, 3).reshape(h // cell, w // cell, cell * cell).astype(np.int64)
    counts = (blocks[..., :, None] == blocks[..., None, :]).sum(-1)  # occurrences of each pixel's code
    key = counts * (1 << 20) - blocks  # most frequent, then the smallest code
    pick = np.argmax(key, axis=-1)
    return np.take_along_axis(blocks, pick[..., None], -1)[..., 0]


def oracle_scores(gt, prefix="oracle_"):
    def seg(fi):
        si, s = gt.items[fi]
        owner, _ = gt.frame(si, s)
        lab = native(majority_grid(np.asarray(owner)))
        return {"labels": lab}

    rows, frames = E.score(gt, seg)
    m, _ = E.summarise(rows, frames, prefix)
    return m


def one_label_scores(gt, prefix="onelabel_"):
    def seg(fi):
        si, s = gt.items[fi]
        owner, _ = gt.frame(si, s)
        return {"labels": np.zeros(np.asarray(owner).shape, np.int32)}

    rows, frames = E.score(gt, seg)
    m, _ = E.summarise(rows, frames, prefix)
    return m
