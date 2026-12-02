"""Collapse metrics and per-module gradient norms (plan.md, "Engineering fixes": the
definitions of `src/diagnose/collapse.py`, moved here), always computed in fp32.

On the last frame's alpha [B, K, P] and slots [B, K, D]:
- top_share: per clip, the largest share of positions one slot wins by argmax; mean over clips.
- distinct / distinct4: slots winning at least 1 / 4 positions, mean over clips.
- spread_slot: std across slots of the log alpha (centred over slots), mean over positions; 0
  when the slots are identical.
- spread_pos: std across positions of the centred log alpha, mean over slots.
- slot_cos: mean cosine over the K (K - 1) ordered pairs of distinct slots (off-diagonal, as in
  the known-answer test whose traces set the thresholds; diagnose/collapse.py's version included
  the diagonal), 1 when the slots are identical.
"""

import torch
import torch.nn.functional as F

KEYS = ("top_share", "distinct", "distinct4", "spread_pos", "spread_slot", "slot_cos")


def collapse_sums(alpha, slots):
    """Per-batch sums of the per-clip metrics (divide by the clip count), fp32."""
    a = alpha.float()
    b, k, _ = a.shape
    lab = a.argmax(1)
    counts = torch.stack([torch.bincount(l, minlength=k) for l in lab]).float()
    lg = torch.log(a.clamp_min(1e-30))
    lg = lg - lg.mean(1, keepdim=True)
    s = F.normalize(slots.float(), dim=-1)
    c = s @ s.transpose(1, 2)
    off = (c.sum((1, 2)) - c.diagonal(dim1=1, dim2=2).sum(1)) / max(1, k * (k - 1))
    return {
        "top_share": float((counts.max(1).values / lab.shape[1]).sum()),
        "distinct": float((counts > 0).sum(1).float().sum()),
        "distinct4": float((counts >= 4).sum(1).float().sum()),
        "spread_pos": float(lg.std(2).mean(1).sum()),
        "spread_slot": float(lg.std(1).mean(1).sum()),
        "slot_cos": float(off.sum()),
    }


def collapse_stats(alpha, slots):
    n = alpha.shape[0]
    return {k: v / n for k, v in collapse_sums(alpha, slots).items()}


def module_group(name):
    if name.startswith("encoder") or name.startswith("in_proj"):
        return "encoder"
    if name.startswith("sa."):
        return "sa"
    if name in ("init", "mu", "logsig"):
        return "init"
    if name.startswith("predictor"):
        return "predictor"
    if name.startswith("decoder.pos"):  # the table, or the Fourier code's linear map
        return "dec_pos"
    return "dec_rest"


def module_grad_norms(model):
    sq = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = module_group(n)
        sq[g] = sq.get(g, 0.0) + float(p.grad.detach().float().pow(2).sum())
    return {k: v ** 0.5 for k, v in sq.items()}
