"""B-full (plan.md, Method, "Model"): a scratch conv encoder at stride 4, Slot Attention per clip
frame with a SAVi-style transformer predictor between frames, and a per-slot MLP
spatial-broadcast decoder whose alpha masks (softmax over slots) mix per-slot outputs: recognizer
features (last frame), RGB (every frame) and one velocity per slot (motion target).

The decoder runs over slot chunks with an online softmax, each chunk under activation
checkpointing, so memory doesn't grow with K x positions x hidden; `decode_naive` is the
reference the correctness check compares it with.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def grid4(h, w, device):
    ys = torch.linspace(0, 1, h, device=device)
    xs = torch.linspace(0, 1, w, device=device)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([y, x, 1 - y, 1 - x], -1).reshape(h * w, 4)


class Encoder(nn.Module):
    def __init__(self, in_ch=6, dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(64, dim, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
        )
        self.pos = nn.Linear(4, dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, x):
        f = self.conv(x)  # [B, D, h, w]
        b, d, h, w = f.shape
        f = f.flatten(2).transpose(1, 2) + self.pos(grid4(h, w, x.device))[None]
        return self.mlp(self.norm(f)), (h, w)


class SlotAttention(nn.Module):
    def __init__(self, dim=128, iters=3, hidden=256, eps=1e-8):
        super().__init__()
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5
        self.norm_in = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, inputs, slots):
        x = self.norm_in(inputs)
        k = self.k(x)
        v = self.v(x)
        b, n_slots, d = slots.shape
        attn = None
        for _ in range(self.iters):
            prev = slots
            q = self.q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q, k) * self.scale
            attn = logits.softmax(1) + self.eps  # softmax over slots
            w = attn / attn.sum(2, keepdim=True)
            upd = torch.einsum("bkn,bnd->bkd", w, v)
            slots = self.gru(upd.reshape(-1, d), prev.reshape(-1, d)).reshape(b, n_slots, d)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attn


class Decoder(nn.Module):
    """Per-slot MLP over (slot, position): hidden = relu(Ws s + Wp p + b), relu(W2 .), W3 . ->
    [alpha logit, outputs]. Outputs: rgb (3) then features (feat_dim)."""

    def __init__(self, dim, n_pos, feat_dim, hidden=64, chunk=16):
        super().__init__()
        self.ws = nn.Linear(dim, hidden)
        self.pos = nn.Parameter(torch.randn(n_pos, hidden) * 0.02)
        self.w2 = nn.Linear(hidden, hidden)
        self.w3 = nn.Linear(hidden, 1 + 3 + feat_dim)
        self.vel = nn.Linear(dim, 2)
        self.chunk = chunk
        self.feat_dim = feat_dim

    def _out_w(self, with_feat):
        n = 1 + 3 + (self.feat_dim if with_feat else 0)
        return self.w3.weight[:n], self.w3.bias[:n]

    def _chunk(self, slots_c, w3, b3):
        a = self.ws(slots_c)  # [B, Kc, H]
        h = F.relu(a[:, :, None, :] + self.pos[None, None])
        h = F.relu(self.w2(h))
        o = F.linear(h, w3, b3)  # [B, Kc, P, 1 + C]
        logit = o[..., 0]
        val = o[..., 1:]
        m = logit.max(1).values  # [B, P]
        e = torch.exp(logit - m[:, None])
        s = e.sum(1)
        acc = (e[..., None] * val).sum(1)  # [B, P, C]
        return logit, m, s, acc

    def forward(self, slots, with_feat, use_checkpoint=True):
        """Returns alpha [B, K, P], recon [B, P, C] (rgb then features), velocity [B, K, 2]."""
        w3, b3 = self._out_w(with_feat)
        logits, ms, ss, accs = [], [], [], []
        for c0 in range(0, slots.shape[1], self.chunk):
            sc = slots[:, c0 : c0 + self.chunk]
            if use_checkpoint and torch.is_grad_enabled():
                r = checkpoint(self._chunk, sc, w3, b3, use_reentrant=False)
            else:
                r = self._chunk(sc, w3, b3)
            logits.append(r[0])
            ms.append(r[1])
            ss.append(r[2])
            accs.append(r[3])
        mm = torch.stack(ms).max(0).values  # [B, P]
        z = sum(s * torch.exp(m - mm) for s, m in zip(ss, ms))
        recon = sum(a * torch.exp(m - mm)[..., None] for a, m in zip(accs, ms)) / z[..., None]
        alpha = torch.cat(logits, 1).softmax(1)
        return alpha, recon, self.vel(slots)

    def decode_naive(self, slots, with_feat):
        w3, b3 = self._out_w(with_feat)
        a = self.ws(slots)
        h = F.relu(a[:, :, None, :] + self.pos[None, None])
        h = F.relu(self.w2(h))
        o = F.linear(h, w3, b3)
        alpha = o[..., 0].softmax(1)
        recon = (alpha[..., None] * o[..., 1:]).sum(1)
        return alpha, recon, self.vel(slots)


class SlotVideoModel(nn.Module):
    def __init__(self, n_slots, grid, feat_dim, dim=128, iters=3, dec_hidden=64, dec_chunk=16, temporal=True):
        super().__init__()
        self.n_slots = n_slots
        self.grid = grid  # (h, w) at stride 4
        self.encoder = Encoder(6, dim)
        self.sa = SlotAttention(dim, iters)
        self.init = nn.Parameter(torch.randn(n_slots, dim) * (1.0 / math.sqrt(dim)))
        self.temporal = temporal
        self.predictor = nn.TransformerEncoderLayer(dim, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = Decoder(dim, grid[0] * grid[1], feat_dim, dec_hidden, dec_chunk)

    def forward(self, rgb, diff, use_checkpoint=True):
        """rgb, diff [B, T, 3, H, W]. Per frame: slots [B, K, D], alpha [B, K, P], recon, vel."""
        b, t = rgb.shape[:2]
        out = []
        slots = self.init[None].expand(b, -1, -1)
        for j in range(t):
            feats, _ = self.encoder(torch.cat([rgb[:, j], diff[:, j]], 1))
            if j > 0:
                slots = self.predictor(slots) if self.temporal else self.init[None].expand(b, -1, -1)
            slots, _ = self.sa(feats, slots)
            alpha, recon, vel = self.decoder(slots, with_feat=(j == t - 1), use_checkpoint=use_checkpoint)
            out.append({"slots": slots, "alpha": alpha, "recon": recon, "vel": vel})
        return out


def losses(out, rgb_t, feat_t, disp_t, w_feat=1.0, w_motion=1.0, w_pix=0.1):
    """rgb_t [B, T, P, 3] in [0, 1]; feat_t [B, P, F] for the last frame; disp_t [B, T-1, P, 2]
    in px (scaled by 1/6 here). Returns total and the parts."""
    t = len(out)
    l_pix = sum(F.mse_loss(o["recon"][..., :3], rgb_t[:, j]) for j, o in enumerate(out)) / t
    l_feat = F.mse_loss(out[-1]["recon"][..., 3:], feat_t)
    l_mot = 0.0
    for j in range(1, t):
        pred = torch.einsum("bkp,bkc->bpc", out[j]["alpha"], out[j]["vel"])
        l_mot = l_mot + (pred - disp_t[:, j - 1] / 6.0).abs().mean()
    l_mot = l_mot / (t - 1)
    total = w_feat * l_feat + w_motion * l_mot + w_pix * l_pix
    return total, {"feat": float(l_feat), "motion": float(l_mot), "pix": float(l_pix)}
