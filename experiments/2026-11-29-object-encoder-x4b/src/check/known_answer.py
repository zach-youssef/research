"""Stage B's B2 (plan.md, "Stage B: implementation checks"): the bug check's known-answer test,
now on X4b's code.

Trains the encoder + Slot Attention + MLP broadcast decoder (no predictor, single frames,
pixel reconstruction only) on synthetic sprites: 2-4 flat-coloured squares and discs on black,
64x64, a setting Slot Attention is known to separate. The decoder works on the stride-4 grid
(16x16 positions) as in X4a. `--impl x4a` is X4a's path (X4b's SlotAttention, the position table
and the learned per-slot init); `--impl r1` is the R1 recipe (the Fourier position code and, per
the approved D2 a, the same learned per-slot init); `--impl ref` uses the reference (refsa.py)
with the shared Gaussian init (mu, sigma), as in the bug check.

Every --eval-every steps, on 256 fixed held-out images: FG-ARI of the alpha argmax against
the true masks at the cell centres (foreground cells only), object recall (share of objects
with >= 2 cells matched by a slot at IoU >= 0.5), off-diagonal slot cosine, spread_slot (std
across slots of the centred log alpha, as in diagnose/collapse.py) and the argmax slots used.
"""

import argparse
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import model as M  # noqa: E402  (X4b)
import refsa as R  # noqa: E402

SIZE = 64
GRID = 16


def sprites(n, rng):
    """images float [n, 3, 64, 64] in [0, 1]; masks int [n, 64, 64] (0 background, 1..m)."""
    img = np.zeros((n, SIZE, SIZE, 3), np.float32)
    mask = np.zeros((n, SIZE, SIZE), np.int64)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for i in range(n):
        for o in range(int(rng.integers(2, 5))):
            r = int(rng.integers(5, 9))
            cy, cx = rng.integers(r, SIZE - r, size=2)
            if rng.random() < 0.5:
                m = (np.abs(yy - cy) <= r) & (np.abs(xx - cx) <= r)
            else:
                m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            h = rng.random()
            col = np.clip(np.abs(((h * 6 + np.array([0, 4, 2])) % 6) - 3) - 1, 0, 1) * 0.8 + 0.2
            img[i][m] = col
            mask[i][m] = o + 1
    return torch.from_numpy(img).permute(0, 3, 1, 2).contiguous(), mask


def ari(a, b):
    """Adjusted Rand index of two labelings (1-d int arrays)."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(c, (ai, bi), 1)
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    s = comb(c).sum()
    sa = comb(c.sum(1)).sum()
    sb = comb(c.sum(0)).sum()
    exp = sa * sb / comb(len(a))
    mx = (sa + sb) / 2
    return 1.0 if mx == exp else float((s - exp) / (mx - exp))


class Net(nn.Module):
    def __init__(self, k, impl, dim=128):
        super().__init__()
        self.impl = impl
        self.encoder = M.Encoder(6, dim)
        self.sa = M.SlotAttention(dim)
        pos = "fourier" if impl == "r1" else "table"
        self.decoder = M.Decoder(dim, GRID * GRID, 0, 64, chunk=16, pos=pos, grid=(GRID, GRID))
        self.k = k
        if impl in ("x4a", "r1"):
            self.init = nn.Parameter(torch.randn(k, dim) / math.sqrt(dim))
        else:
            mu, ls = R.locatello_init(dim, torch.Generator().manual_seed(7))
            self.mu = nn.Parameter(mu)
            self.logsig = nn.Parameter(ls)

    def forward(self, img):
        b = img.shape[0]
        feats, _ = self.encoder(torch.cat([img, torch.zeros_like(img)], 1))
        if self.impl in ("x4a", "r1"):
            slots, _ = self.sa(feats, self.init[None].expand(b, -1, -1))
            alpha, recon, _ = self.decoder(slots, with_feat=False, use_checkpoint=False)
        else:
            s0 = self.mu + torch.exp(self.logsig) * torch.randn(b, self.k, self.mu.shape[0])
            P = R.params_from_x4a(self.sa, self.decoder)
            slots, _ = R.slot_attention(feats, s0, P)
            alpha, recon, _ = R.decode(slots, P, 3)
        return slots, alpha, recon


def target(img):
    return F.avg_pool2d(img, 4).flatten(2).transpose(1, 2)  # [B, P, 3], y-major


@torch.no_grad()
def evaluate(net, img, mask):
    net.eval()
    slots, alpha, _ = net(img)
    net.train()
    lab = alpha.argmax(1).numpy()  # [N, P]
    gt = mask[:, 2::4, 2::4].reshape(len(mask), -1)
    aris, hit, n_obj = [], 0, 0
    for i in range(len(lab)):
        fg = gt[i] > 0
        if fg.sum() > 1:
            aris.append(ari(gt[i][fg], lab[i][fg]))
        for o in np.unique(gt[i][fg]):
            om = gt[i] == o
            if om.sum() < 2:
                continue
            n_obj += 1
            best = max(((om & (lab[i] == s)).sum() / (om | (lab[i] == s)).sum()) for s in np.unique(lab[i][om]))
            hit += best >= 0.5
    s = F.normalize(slots, dim=-1)
    c = s @ s.transpose(1, 2)
    k = c.shape[1]
    lg = torch.log(alpha.clamp_min(1e-30))
    lg = lg - lg.mean(1, keepdim=True)
    used = np.mean([len(np.unique(x)) for x in lab])
    return {
        "fg_ari": float(np.mean(aris)),
        "recall50": hit / max(1, n_obj),
        "slot_cos": float(((c.sum((1, 2)) - k) / (k * (k - 1))).mean()),
        "spread_slot": float(lg.std(1).mean()),
        "slots_used": float(used),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["x4a", "r1", "ref"], required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ev_img, ev_mask = sprites(256, np.random.default_rng(12345))
    net = Net(a.k, a.impl)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)  # as X4a: AdamW, wd 0.01, clip 1.0
    log = open(a.out, "w", encoding="utf-8", newline="\n")
    t0 = time.time()
    step = 0
    hist = []

    def emit(**kw):
        kw.update(step=step, wall_s=round(time.time() - t0, 1), rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6))
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print(json.dumps(kw), flush=True)

    emit(phase="eval", loss=None, **evaluate(net, ev_img, ev_mask))
    while step < a.max_steps and time.time() - t0 < a.minutes * 60:
        img, _ = sprites(a.batch, rng)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
        _, _, recon = net(img)
        loss = F.mse_loss(recon, target(img))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        hist.append(float(loss))
        step += 1
        if step % a.eval_every == 0:
            emit(phase="eval", loss=float(np.mean(hist[-a.eval_every:])), **evaluate(net, ev_img, ev_mask))
    emit(phase="final", loss=float(np.mean(hist[-a.eval_every:])), **evaluate(net, ev_img, ev_mask))


if __name__ == "__main__":
    main()
