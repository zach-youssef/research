"""X4b phase-1 diagnostic (exploratory, Mac CPU): does X4a's B-full leave the collapsed initial
state when trained on a few real clips, and which change makes it leave sooner?

Not part of X4b's run: plan.md "Background" records what it showed. It imports X4a's model and
motion code unchanged from experiments/2026-11-28-object-encoder/src, and swaps one factor per
variant (decoder position encoding, slot init, K, learning-rate schedule, the proxy features
as slot-attention input instead of the conv encoder).

Inputs: frames from the four 2026-11-27 attract/random-play shards on the Mac (v2, frames only;
the masks and X4a's DINOv2 feature cache are not on the Mac any more). The feature target is a
PROXY: a fixed, seeded random linear projection of each stride-4 cell's 8x8 RGB neighbourhood to
64 dimensions, scaled to per-dimension variance 4 (about X4a's PCA-64 DINOv2 targets' initial
feature loss), so the loss balance matches X4a's but the target is not DINOv2.

Logged every --log-every steps: top-slot share (share of last-frame cells the most-used slot owns
by argmax, mean over clips), distinct argmax slots per frame, the alpha-logit spread across
positions and across slots, per-module gradient norms, the loss parts and the lr.

Usage: python -I -B -X utf8 collapse.py --shards DIR --variant base --steps 300 --out FILE.jsonl
Stops with exit 3 if the process's peak RSS (getrusage high-water mark) passes --rss-cap-gb
(default 6). Run one process at a time on the 16 GB Mac: the cap is per process.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import psutil
import resource
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.realpath(__file__))
X4A_SRC = os.path.realpath(os.path.join(HERE, "..", "..", "..", "2026-11-28-object-encoder", "src"))
sys.path.insert(0, X4A_SRC)

import model as x4a_model  # noqa: E402
from model import Decoder, SlotVideoModel, losses  # noqa: E402
from motion import CELL, motion_targets, shifts_for  # noqa: E402
from shard_io import Shard  # noqa: E402

T = 4


def rss_gb():
    """High-water mark of the resident set (getrusage; bytes on macOS, KiB on Linux), so a
    transient peak between samples is not missed (psutil's current RSS under-read by ~2.6x)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak if sys.platform == "darwin" else peak * 1024
    return max(peak, psutil.Process().memory_info().rss) / 1e9


# --- data ------------------------------------------------------------------------------------


def load_clips(shard_dir, per_shard, seed):
    """per_shard clips of T consecutive samples from minutes 0-8 of every shard, evenly spaced."""
    clips = []
    for p in sorted(glob.glob(os.path.join(shard_dir, "*.npz"))):
        sh = Shard(p)
        fps = float(sh.meta["fps"])
        fs = int(sh.meta["frameskip"])
        ef = sh.episode_frame
        t = ef / fps / 60.0
        ok = [s for s in range(T - 1, sh.n_samples) if t[s] < 8.0 and ef[s] - ef[s - T + 1] == (T - 1) * fs]
        pick = np.asarray(ok)[np.round(np.linspace(len(ok) * 0.1, len(ok) - 1, per_shard)).astype(int)]
        for s in pick:
            fr = np.stack([sh.frame_of_sample(int(i)) for i in range(s - T + 1, s + 1)])
            clips.append(fr)
        sh._frame_cache.clear()
    frames = np.stack(clips)  # [N, T, H, W, 3] uint8
    shifts = np.stack([shifts_for(list(c)) for c in frames])  # [N, T-1, 2]
    return torch.from_numpy(frames), torch.from_numpy(shifts.astype(np.int64))


def proxy_features(rgb_last, feat_dim, seed):
    """Fixed random linear projection of 8x8 RGB patches at stride 4: [N, P, feat_dim]."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(feat_dim, 3, 8, 8, generator=g)
    f = F.conv2d(rgb_last, w, stride=CELL, padding=2)  # [N, F, 56, 80]
    f = f.flatten(2).transpose(1, 2)
    f = (f - f.mean((0, 1))) / (f.std((0, 1)) + 1e-6) * 2.0
    return f


# --- variants ----------------------------------------------------------------------------------


class FourierDecoder(Decoder):
    """Decoder whose position term is a shared linear map of Fourier features of (y, x), not a
    per-position table: every position's embedding gets gradient from every cell."""

    def __init__(self, dim, grid, feat_dim, hidden, chunk, n_freq=8):
        super().__init__(dim, grid[0] * grid[1], feat_dim, hidden, chunk)
        del self.pos
        ys = torch.linspace(-1, 1, grid[0])
        xs = torch.linspace(-1, 1, grid[1])
        y, x = torch.meshgrid(ys, xs, indexing="ij")
        c = torch.stack([y, x], -1).reshape(-1, 2)
        freqs = 2.0 ** torch.arange(n_freq) * math.pi
        a = c[:, :, None] * freqs  # [P, 2, n_freq]
        self.register_buffer("ff", torch.cat([a.sin(), a.cos()], -1).reshape(c.shape[0], -1))
        self.pos_proj = nn.Linear(self.ff.shape[1], hidden)

    @property
    def pos(self):
        return self.pos_proj(self.ff)


class Variant(SlotVideoModel):
    def __init__(self, n_slots, grid, feat_dim, pos="table", pos_std=0.02, init="learned", init_std=None, feat_in=False, **kw):
        super().__init__(n_slots, grid, feat_dim, **kw)
        dim = self.init.shape[1]
        self.feat_in = feat_in
        if feat_in:
            # DINOSAUR-style: the (frozen) target features are Slot Attention's input, through
            # a one-hidden-layer MLP after LayerNorm; no scratch conv encoder, no position term.
            self.in_mlp = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        if init_std is not None:
            with torch.no_grad():
                self.init.normal_(0, init_std)
        if pos == "fourier":
            self.decoder = FourierDecoder(dim, grid, feat_dim, kw.get("dec_hidden", 64), kw.get("dec_chunk", 16))
        elif pos_std != 0.02:
            with torch.no_grad():
                self.decoder.pos.normal_(0, pos_std)
        self.init_kind = init
        if init == "sampled":
            del self.init
            self.mu = nn.Parameter(torch.randn(1, 1, dim) * (1.0 / math.sqrt(dim)))
            self.logsig = nn.Parameter(torch.zeros(1, 1, dim))

    def _init_slots(self, b):
        if self.init_kind == "sampled":
            k = self.n_slots
            return self.mu + self.logsig.exp() * torch.randn(b, k, self.mu.shape[2])
        return self.init[None].expand(b, -1, -1)

    def forward(self, rgb, diff, use_checkpoint=True, feats_in=None):
        b, t = rgb.shape[:2]
        out = []
        slots = self._init_slots(b)
        for j in range(t):
            if self.feat_in:
                feats = self.in_mlp(feats_in[:, j])
            else:
                feats, _ = self.encoder(torch.cat([rgb[:, j], diff[:, j]], 1))
            if j > 0:
                slots = self.predictor(slots)
            slots, _ = self.sa(feats, slots)
            alpha, recon, vel = self.decoder(slots, with_feat=(j == t - 1), use_checkpoint=use_checkpoint)
            out.append({"slots": slots, "alpha": alpha, "recon": recon, "vel": vel})
        return out


VARIANTS = {
    # name: (model kwargs, schedule)
    "x4a": (dict(), "x4a"),  # X4a exactly, with the pilot's realised schedule (115 steps)
    "base": (dict(), "const"),  # X4a's model, warm-up then constant lr
    "pos_std1": (dict(pos_std=1.0), "const"),
    "fourier": (dict(pos="fourier"), "const"),
    "sampled": (dict(init="sampled"), "const"),
    "k32": (dict(K=32), "const"),
    "init_std1": (dict(init_std=1.0), "const"),
    "sampled_k32": (dict(init="sampled", K=32), "const"),
    "fourier_sampled": (dict(pos="fourier", init="sampled"), "const"),
    "fourier_sampled_k32": (dict(pos="fourier", init="sampled", K=32), "const"),
    "hid256": (dict(dec_hidden=256), "const"),
    "lr1e3": (dict(), "const_hi"),
    "featin": (dict(feat_in=True), "const"),
    "featin_fourier_sampled": (dict(feat_in=True, pos="fourier", init="sampled"), "const"),
}


def lr_x4a(step):
    """The pilot's realised schedule: steps 0-9 warm-up against max_steps=20000 (warm 1000),
    then warm-up 11 and cosine to 0 at S=115 (train.py lr_at with total/warm reset at step 10)."""
    from train import lr_at

    if step < 10:
        return lr_at(step, 20000, 1000, 4e-4)
    return lr_at(step, 115, 11, 4e-4)


def lr_for(kind, step, warm=25):
    if kind == "x4a":
        return lr_x4a(step)
    base = 1e-3 if kind == "const_hi" else 4e-4
    return base * min(1.0, (step + 1) / warm)


# --- diagnostics -----------------------------------------------------------------------------


@torch.no_grad()
def collapse_stats(model, rgb, diff, fin):
    out = model(rgb, diff, use_checkpoint=False, feats_in=fin)
    a = out[-1]["alpha"]  # [B, K, P]
    k = a.shape[1]
    lab = a.argmax(1)  # [B, P]
    counts = torch.stack([torch.bincount(l, minlength=k) for l in lab]).float()  # [B, K]
    top = (counts.max(1).values / lab.shape[1]).mean().item()
    distinct = (counts > 0).sum(1).float().mean().item()
    distinct4 = (counts >= 4).sum(1).float().mean().item()
    logit = torch.log(a.clamp_min(1e-30))  # log-softmax, equals logit up to a per-position constant
    logit = logit - logit.mean(1, keepdim=True)
    spread_pos = logit.std(2).mean().item()  # per slot, across positions
    spread_slot = logit.std(1).mean().item()  # per position, across slots
    # slot similarity after SA: mean pairwise cosine of last-frame slots
    s = F.normalize(out[-1]["slots"], dim=-1)
    cos = (s @ s.transpose(1, 2)).mean().item()
    return dict(top_share=top, distinct=distinct, distinct4=distinct4, spread_pos=spread_pos, spread_slot=spread_slot, slot_cos=cos)


def module_grad_norms(model):
    groups = {"encoder": [], "sa": [], "init": [], "predictor": [], "dec_pos": [], "dec_rest": []}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        if n.startswith("encoder"):
            g = "encoder"
        elif n.startswith("sa."):
            g = "sa"
        elif n in ("init", "mu", "logsig"):
            g = "init"
        elif n.startswith("predictor"):
            g = "predictor"
        elif n.startswith("decoder.pos"):
            g = "dec_pos"
        else:
            g = "dec_rest"
        groups[g].append(p.grad.detach().pow(2).sum())
    return {k: float(torch.stack(v).sum().sqrt()) if v else 0.0 for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--per-shard", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rss-cap-gb", type=float, default=6.0)
    ap.add_argument("--data-cache", default=None, help="npz to save/load the prepared clips")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)

    if a.data_cache and os.path.exists(a.data_cache):
        d = np.load(a.data_cache, mmap_mode="r")
        frames, shifts = torch.from_numpy(np.array(d["frames"])), torch.from_numpy(np.array(d["shifts"]))
    else:
        frames, shifts = load_clips(a.shards, a.per_shard, a.seed)
        if a.data_cache:
            np.savez(a.data_cache, frames=frames.numpy(), shifts=shifts.numpy())
    rgb, diff, disp = motion_targets(frames, shifts)
    n, t, c, h, w = rgb.shape
    rgb_t = F.avg_pool2d(rgb.reshape(n * t, c, h, w), CELL).reshape(n, t, c, -1).transpose(2, 3)
    disp_t = disp.reshape(n, t - 1, 2, -1).transpose(2, 3)
    grid = (h // CELL, w // CELL)
    feat_all = proxy_features(rgb.reshape(n * t, c, h, w), 64, 1234).reshape(n, t, -1, 64)
    feat_t = feat_all[:, -1]
    moving = float((disp_t.abs().sum(-1) > 0).float().mean())

    kw, sched = VARIANTS[a.variant]
    kw = dict(kw)
    K = kw.pop("K", 128)
    m = Variant(K, grid, 64, **kw)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
    steps = 115 if (sched == "x4a" and a.steps > 0) else a.steps
    rng = np.random.default_rng(a.seed)
    fixed = torch.arange(min(8, n))  # fixed clips for the collapse stats
    peak = rss_gb()
    t0 = time.time()
    rows = []
    with open(a.out, "w", encoding="utf-8", newline="\n") as fo:

        def log_row(step, extra):
            st = collapse_stats(m, rgb[fixed], diff[fixed], feat_all[fixed])
            r = dict(variant=a.variant, step=step, wall_s=round(time.time() - t0, 1), rss_peak_gb=round(peak, 2), moving_cell_share=moving, **st, **extra)
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            rows.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("grad",)}), flush=True)

        log_row(0, {})
        if steps == 0:
            return
        for step in range(steps):
            idx = torch.from_numpy(rng.choice(n, a.batch, replace=False))
            lr = lr_for(sched, step)
            for g in opt.param_groups:
                g["lr"] = lr
            out = m(rgb[idx], diff[idx], feats_in=feat_all[idx])
            loss, parts = losses(out, rgb_t[idx], feat_t[idx], disp_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = module_grad_norms(m)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            peak = max(peak, rss_gb())
            if peak > a.rss_cap_gb:
                print("RSS %.2f GB over the cap %.1f GB: stop" % (peak, a.rss_cap_gb), flush=True)
                sys.exit(3)
            if (step + 1) % a.log_every == 0 or step + 1 == steps:
                log_row(step + 1, dict(lr=lr, loss=float(loss), **parts, grad=gn, grad_total=math.sqrt(sum(v * v for v in gn.values()))))


if __name__ == "__main__":
    main()
