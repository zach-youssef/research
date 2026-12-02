"""X4b's model (plan.md, "Model: the parts every rung shares" and Stage L's rungs): X4a's B-full
(its src/model.py, copied here unchanged in behaviour and parameter names), with each rung's
changes behind options:

- `pos="fourier"` (R1): the decoder's position term is a linear map of a Fourier code of (y, x)
  (8 frequencies) instead of X4a's per-position table.
- `init="sampled"` (D2 b only; the approved D2 a keeps X4a's per-slot learned init): slots drawn
  from a shared Gaussian with learned mean and log sigma (sigma initialised to 1).
- `feat_in=True` (R2): slot attention reads the frozen recognizer features (PCA-64 on the stride-4
  grid) with the scroll-compensated diff map pooled to stride 4 concatenated, through LayerNorm +
  a 2-layer MLP, instead of the scratch conv encoder (which is then not built).
- `n_slots` (R3: 32).

Stage P's switches live here too: `use_checkpoint` (recompute), the decoder chunk, and
`sa_detach` (slots detached before the last slot-attention iteration, so the gradient flows
through the last iteration only, as in BO-QSA / implicit slot attention; measured in Stage P for
speed and stability only, never used by a rung). Under bf16 autocast the slot-attention softmax,
the decoder's online-softmax accumulators and the losses stay in fp32.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_FREQ = 8


def hi(x):
    """x in at least fp32: half and bfloat16 go up to fp32, fp32 and float64 stay (the float64
    checks need the latter kept)."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


def grid4(h, w, device, dtype=None):
    dtype = dtype or torch.get_default_dtype()
    ys = torch.linspace(0, 1, h, device=device, dtype=dtype)
    xs = torch.linspace(0, 1, w, device=device, dtype=dtype)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([y, x, 1 - y, 1 - x], -1).reshape(h * w, 4)


def fourier_code(h, w, n_freq=N_FREQ):
    """[h*w, 4 n_freq]: sin and cos of 2^i pi y and 2^i pi x, (y, x) in [-1, 1], y-major."""
    ys = torch.linspace(-1, 1, h)
    xs = torch.linspace(-1, 1, w)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    c = torch.stack([y, x], -1).reshape(-1, 2)
    freqs = 2.0 ** torch.arange(n_freq) * math.pi
    a = c[:, :, None] * freqs  # [P, 2, n_freq]
    return torch.cat([a.sin(), a.cos()], -1).reshape(c.shape[0], -1)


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
        f = f.flatten(2).transpose(1, 2) + self.pos(grid4(h, w, x.device, self.pos.weight.dtype))[None]
        return self.mlp(self.norm(f)), (h, w)


class FeatureInput(nn.Module):
    """R2: recognizer features [B, P, F] and the pooled diff [B, P, 3] -> slot-attention inputs."""

    def __init__(self, feat_dim, dim=128):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim + 3)
        self.mlp = nn.Sequential(nn.Linear(feat_dim + 3, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, feats, diff_pooled):
        return self.mlp(self.norm(torch.cat([feats, diff_pooled], -1)))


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
        self.detach = False  # Stage P's sa_detach

    def forward(self, inputs, slots):
        x = self.norm_in(inputs)
        k = self.k(x)
        v = self.v(x)
        b, n_slots, d = slots.shape
        attn = None
        s_in = slots
        for it in range(self.iters):
            if self.detach and it == self.iters - 1:
                # First-order (implicit) slot attention with the straight-through term of
                # BO-QSA: the last iteration's input carries the identity gradient to the
                # incoming slots, so the init and the temporal predictor still train.
                slots = slots.detach() + (s_in - s_in.detach())
            prev = slots
            q = self.q(self.norm_slots(slots))
            logits = torch.einsum("bkd,bnd->bkn", q, k) * self.scale
            attn = hi(logits).softmax(1) + self.eps  # softmax over slots, fp32 under autocast
            w = attn / attn.sum(2, keepdim=True)
            upd = torch.einsum("bkn,bnd->bkd", w.to(v.dtype), v)
            slots = self.gru(upd.reshape(-1, d), prev.reshape(-1, d).to(upd.dtype)).reshape(b, n_slots, d)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attn


class Decoder(nn.Module):
    """Per-slot MLP over (slot, position): hidden = relu(Ws s + pos[p] + b), relu(W2 .), W3 . ->
    [alpha logit, outputs]. Outputs: rgb (3) then features (feat_dim). pos is X4a's table
    ("table") or a linear map of a Fourier code ("fourier", R1)."""

    def __init__(self, dim, n_pos, feat_dim, hidden=64, chunk=16, pos="table", grid=None):
        super().__init__()
        self.ws = nn.Linear(dim, hidden)
        self.pos_kind = pos
        self.grid_hw = grid
        if pos == "table":
            self.pos = nn.Parameter(torch.randn(n_pos, hidden) * 0.02)
        else:
            assert grid is not None and grid[0] * grid[1] == n_pos
            self.register_buffer("ff", fourier_code(*grid))
            self.pos_proj = nn.Linear(self.ff.shape[1], hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.w3 = nn.Linear(hidden, 1 + 3 + feat_dim)
        self.vel = nn.Linear(dim, 2)
        self.chunk = chunk
        self.feat_dim = feat_dim

    def pos_emb(self):
        return self.pos if self.pos_kind == "table" else self.pos_proj(self.ff)

    def _out_w(self, with_feat):
        n = 1 + 3 + (self.feat_dim if with_feat else 0)
        return self.w3.weight[:n], self.w3.bias[:n]

    def _chunk(self, slots_c, pos, w3, b3):
        a = self.ws(slots_c)  # [B, Kc, H]
        h = F.relu(a[:, :, None, :] + pos[None, None])
        h = F.relu(self.w2(h))
        o = F.linear(h, w3, b3)  # [B, Kc, P, 1 + C]
        logit = hi(o[..., 0])  # the online softmax runs in fp32 under autocast
        val = hi(o[..., 1:])
        m = logit.max(1).values  # [B, P]
        e = torch.exp(logit - m[:, None])
        s = e.sum(1)
        acc = (e[..., None] * val).sum(1)  # [B, P, C]
        return logit, m, s, acc

    def forward(self, slots, with_feat, use_checkpoint=True):
        """Returns alpha [B, K, P], recon [B, P, C] (rgb then features), velocity [B, K, 2]."""
        w3, b3 = self._out_w(with_feat)
        pos = self.pos_emb()
        logits, ms, ss, accs = [], [], [], []
        for c0 in range(0, slots.shape[1], self.chunk):
            sc = slots[:, c0 : c0 + self.chunk]
            if use_checkpoint and torch.is_grad_enabled():
                r = checkpoint(self._chunk, sc, pos, w3, b3, use_reentrant=False)
            else:
                r = self._chunk(sc, pos, w3, b3)
            logits.append(r[0])
            ms.append(r[1])
            ss.append(r[2])
            accs.append(r[3])
        mm = torch.stack(ms).max(0).values  # [B, P]
        z = sum(s * torch.exp(m - mm) for s, m in zip(ss, ms))
        recon = sum(a * torch.exp(m - mm)[..., None] for a, m in zip(accs, ms)) / z[..., None]
        alpha = torch.cat(logits, 1).softmax(1)
        return alpha, recon, hi(self.vel(slots))

    def decode_naive(self, slots, with_feat):
        w3, b3 = self._out_w(with_feat)
        a = self.ws(slots)
        h = F.relu(a[:, :, None, :] + self.pos_emb()[None, None])
        h = F.relu(self.w2(h))
        o = F.linear(h, w3, b3)
        alpha = o[..., 0].softmax(1)
        recon = (alpha[..., None] * o[..., 1:]).sum(1)
        return alpha, recon, self.vel(slots)


INIT_KINDS = ("learned", "sampled", "learned_noise")
EVAL_NOISE_SEED = 20261201

# a2's anneal (plan.md, "Arms"): the noise std is scaled by a cosine from 1 at step 0 to 0 at
# NOISE_ANNEAL_STEPS (jia2023improving's 30,000 scaled to X4b's runs of about 20,000 steps), and
# is 0 from there on.
NOISE_ANNEAL_STEPS = 10_000


def noise_scale_at(step, anneal_steps=NOISE_ANNEAL_STEPS):
    if step >= anneal_steps:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * step / anneal_steps))


class SlotVideoModel(nn.Module):
    def __init__(self, n_slots, grid, feat_dim, dim=128, iters=3, dec_hidden=64, dec_chunk=16, temporal=True, pos="table", init="learned", feat_in=False):
        super().__init__()
        self.n_slots = n_slots
        self.grid = grid  # (h, w) at stride 4
        self.feat_in = feat_in
        if feat_in:
            self.in_proj = FeatureInput(feat_dim, dim)
        else:
            self.encoder = Encoder(6, dim)
        self.sa = SlotAttention(dim, iters)
        self.init_kind = init
        if init not in INIT_KINDS:
            raise ValueError("init must be one of %s, not %r" % (INIT_KINDS, init))
        if init in ("learned", "learned_noise"):
            self.init = nn.Parameter(torch.randn(n_slots, dim) * (1.0 / math.sqrt(dim)))
            # a2: the noise's unit is the table's per-dimension std at init (plan.md, "Arms"), a
            # buffer so a checkpoint carries it and the trained table's drift doesn't change it.
            self.register_buffer("init_std", self.init.detach().std(0) if init == "learned_noise" else torch.zeros(0), persistent=init == "learned_noise")
        else:
            self.mu = nn.Parameter(torch.randn(dim) * (1.0 / math.sqrt(dim)))
            self.logsig = nn.Parameter(torch.zeros(dim))
        self.temporal = temporal
        self.predictor = nn.TransformerEncoderLayer(dim, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = Decoder(dim, grid[0] * grid[1], feat_dim, dec_hidden, dec_chunk, pos=pos, grid=grid)

    def init_noise(self, b):
        """Standard normal [B, K, D] for the init. In training from torch's RNG (so a resume that
        restores the RNG state replays it); in eval mode from a CPU generator seeded with
        EVAL_NOISE_SEED on every call, so a sampled init scores the same clips the same way on
        any device and in any order of scoring (stage 2's choice: X4c stage 1 never scored one)."""
        shape = (b, self.n_slots, self.init_dim())
        if self.training:
            return torch.randn(shape, device=self._dev(), dtype=torch.float32)
        g = torch.Generator().manual_seed(EVAL_NOISE_SEED)
        return torch.randn(shape, generator=g, dtype=torch.float32).to(self._dev())

    def init_dim(self):
        return (self.init if self.init_kind != "sampled" else self.mu).shape[-1]

    def _dev(self):
        return (self.init if self.init_kind != "sampled" else self.mu).device

    def init_slots(self, b, noise=None, noise_scale=0.0):
        """[B, K, D].
        - learned: the per-slot table (X4a, R3).
        - sampled (a1): mu + sigma * noise, noise drawn here unless given.
        - learned_noise (a2): the table plus noise_scale * init_std * noise in training (noise
          drawn here unless given; noise_scale the anneal, `noise_scale_at`); the bare table in
          eval mode or at scale 0, with no draw from the RNG then."""
        if self.init_kind == "learned":
            return self.init[None].expand(b, -1, -1)
        if self.init_kind == "learned_noise":
            if not self.training or noise_scale <= 0.0:
                return self.init[None].expand(b, -1, -1)
            if noise is None:
                noise = self.init_noise(b)
            return self.init + (float(noise_scale) * self.init_std) * noise
        if noise is None:
            noise = self.init_noise(b)
        return self.mu + self.logsig.exp() * noise

    def forward(self, rgb, diff, use_checkpoint=True, feats_in=None, init_noise=None, noise_scale=0.0):
        """rgb, diff [B, T, 3, H, W]; feats_in [B, T, P, F] (R2). Per frame: slots [B, K, D],
        alpha [B, K, P], recon, vel."""
        b, t = rgb.shape[:2]
        out = []
        s0 = self.init_slots(b, init_noise, noise_scale)
        slots = s0
        if self.feat_in:
            dp = F.avg_pool2d(diff.flatten(0, 1), 4).flatten(2).transpose(1, 2).reshape(b, t, -1, 3)
        for j in range(t):
            if self.feat_in:
                feats = self.in_proj(feats_in[:, j], dp[:, j])
            else:
                feats, _ = self.encoder(torch.cat([rgb[:, j], diff[:, j]], 1))
            if j > 0:
                slots = self.predictor(slots) if self.temporal else s0
            slots, _ = self.sa(feats, slots)
            alpha, recon, vel = self.decoder(slots, with_feat=(j == t - 1), use_checkpoint=use_checkpoint)
            out.append({"slots": slots, "alpha": alpha, "recon": recon, "vel": vel})
        return out


def loss_terms(out, rgb_t, feat_t, disp_t):
    """The three unweighted terms in fp32: pixel MSE (every frame), feature MSE (last frame),
    motion L1 of the alpha-weighted velocities against disp / 6 (frames 1..T-1)."""
    t = len(out)
    l_pix = sum(F.mse_loss(hi(o["recon"][..., :3]), hi(rgb_t[:, j])) for j, o in enumerate(out)) / t
    l_feat = F.mse_loss(hi(out[-1]["recon"][..., 3:]), hi(feat_t))
    l_mot = 0.0
    for j in range(1, t):
        pred = torch.einsum("bkp,bkc->bpc", hi(out[j]["alpha"]), hi(out[j]["vel"]))
        l_mot = l_mot + (pred - hi(disp_t[:, j - 1]) / 6.0).abs().mean()
    l_mot = l_mot / (t - 1)
    return l_feat, l_mot, l_pix


def losses(out, rgb_t, feat_t, disp_t, w_feat=1.0, w_motion=1.0, w_pix=0.1):
    """rgb_t [B, T, P, 3] in [0, 1]; feat_t [B, P, F] for the last frame; disp_t [B, T-1, P, 2]
    in px (scaled by 1/6 here). Returns total and the parts (fp32)."""
    l_feat, l_mot, l_pix = loss_terms(out, rgb_t, feat_t, disp_t)
    total = w_feat * l_feat + w_motion * l_mot + w_pix * l_pix
    return total, {"feat": float(l_feat.detach()), "motion": float(l_mot.detach()), "pix": float(l_pix.detach())}
