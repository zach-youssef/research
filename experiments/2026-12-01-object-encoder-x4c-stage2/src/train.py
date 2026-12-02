"""Training X4b's model: one optimisation step with Stage P's switches, the validation
evaluation, the G1 run on fixed clips, the motion-weight balance, and checkpoints (plan.md,
"Stage P" and "Stage L").

Switches (`cfg` keys, from main.py's flags):
- precision: "fp32" (TF32 off for matmuls and cuDNN), "tf32" (both on), "bf16" (autocast to
  bfloat16 with TF32 on; the slot-attention softmax, the decoder's online softmax and every loss
  stay in fp32, see model.py);
- recompute: the decoder's activation checkpointing; dec_chunk: slots per decoder chunk;
- compile: torch.compile of the model's forward (only where Triton imports);
- sa_detach: slots detached before the last slot-attention iteration (Stage P, informational);
- kernels: stage 2 trains with gthrun.resume.set_kernels(deterministic=True), set once by
  main.py (X4c stage 1 had cudnn.benchmark on), so an interrupted arm replays bit-exactly;
- noise_anneal (a2, init "learned_noise"): the init noise's scale at each step,
  model.noise_scale_at(step, noise_anneal).
Validation, collapse metrics and the G1 runs are always fp32 without autocast.
"""

import contextlib
import time

import numpy as np
import torch
import torch.nn.functional as F

import ladder
from gthrun.resume import rng_state, set_rng_state
from model import SlotVideoModel, loss_terms, losses, noise_scale_at
from motion import CELL, motion_inputs, motion_targets
from slotstats import KEYS as COLLAPSE_KEYS
from slotstats import collapse_sums, module_grad_norms

STEP_PROBE = (20, 50)  # median step time over steps 20..49 (after start-up)


def set_precision(precision, device):
    tf = precision in ("tf32", "bf16")
    torch.backends.cuda.matmul.allow_tf32 = tf
    torch.backends.cudnn.allow_tf32 = tf


def autocast(precision, device):
    if precision == "bf16":
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build_model(cfg):
    m = SlotVideoModel(cfg["K"], cfg["grid"], cfg["feat_dim"], dec_hidden=cfg["dec_hidden"], dec_chunk=cfg["dec_chunk"], pos=cfg.get("pos", "table"), init=cfg.get("init", "learned"), feat_in=cfg.get("feat_in", False))
    m.sa.detach = bool(cfg.get("sa_detach", False))
    return m


def feats_to_grid(f16, grid, device, non_blocking=False):
    """Cached PCA features (fp16 [B, T', gh, gw, F], host) resampled to the decoder grid:
    [B, T', P, F] fp32 on the device."""
    b, t = f16.shape[:2]
    f = f16.reshape((b * t,) + tuple(f16.shape[2:])).to(device, non_blocking=non_blocking).float()
    f = F.interpolate(f.permute(0, 3, 1, 2), size=grid, mode="bilinear", align_corners=False)
    return f.flatten(2).transpose(1, 2).reshape(b, t, grid[0] * grid[1], -1)


def cache_feats(cache, rows, grid, device):
    """Cached PCA features of the given rows ([B, T'] int), read here: [B, T', P, F] fp32."""
    rows = np.asarray(rows)
    f = cache.rows(rows.reshape(-1))
    return feats_to_grid(torch.from_numpy(f.reshape(rows.shape + f.shape[1:])), grid, device)


def prepare(frames, shifts, device, non_blocking=False, disp=None):
    """Model inputs and stride-4 targets for a batch of uint8 clips. disp: the cached
    displacement targets (int8 [B, T-1, 2, H/4, W/4], from the loader), else block-matched
    here."""
    clip = frames.to(device, non_blocking=non_blocking)
    if disp is None:
        rgb, diff, disp = motion_targets(clip, shifts)  # shifts stay on the host: read as ints
    else:
        x, diff, _ = motion_inputs(clip, shifts)
        rgb = x / 255.0
        disp = disp.to(device, non_blocking=non_blocking).float()
    b, t, c, h, w = rgb.shape
    rgb_t = F.avg_pool2d(rgb.reshape(b * t, c, h, w), CELL).reshape(b, t, c, -1).transpose(2, 3)
    disp_t = disp.reshape(b, t - 1, 2, -1).transpose(2, 3)
    return rgb, diff, rgb_t, disp_t


def inputs(batch, cache, cfg, device, non_blocking=False):
    """Model inputs of a batch: (frames, shifts, rows), with the features read from `cache` and
    the displacements block-matched here, or (frames, shifts, rows, feats, disp) from a
    ClipBatches that read both caches in its worker (features of all T frames with feat_in, else
    of the last frame)."""
    frames, shifts, rows = batch[:3]
    if len(batch) not in (3, 5):
        raise ValueError("a batch is (frames, shifts, rows) or (frames, shifts, rows, feats, disp), not %d items" % len(batch))
    rgb, diff, rgb_t, disp_t = prepare(frames, shifts, device, non_blocking, disp=batch[4] if len(batch) == 5 else None)
    rows = rows.numpy()
    want = rows if cfg.get("feat_in") else rows[:, -1:]
    if len(batch) == 5:
        if tuple(batch[3].shape[:2]) != want.shape:
            raise ValueError("loader features for %s rows, the model needs %s (feat_in %s)" % (tuple(batch[3].shape[:2]), want.shape, bool(cfg.get("feat_in"))))
        f = feats_to_grid(batch[3], cfg["grid"], device, non_blocking)
    else:
        f = cache_feats(cache, want, cfg["grid"], device)
    if cfg.get("feat_in"):
        feats_in, feat_t = f, f[:, -1]
    else:
        feats_in, feat_t = None, f[:, 0]
    return {"rgb": rgb, "diff": diff, "rgb_t": rgb_t, "disp_t": disp_t, "feat_t": feat_t, "feats_in": feats_in}


def triton_available():
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def balance_parts(b, want=4):
    """The number of equal micro-batches the motion balance splits a batch of b into: the
    largest divisor of b that is at most `want`."""
    return max(d for d in range(1, min(b, want) + 1) if b % d == 0)


def balance_motion(model, x, w_pix=0.1, use_checkpoint=True, parts=4):
    """D5 a: the motion weight that makes its gradient norm on slot attention equal the feature
    term's, at init, on one fixed batch (fp32). Returns (weight, |g_feat|, |g_motion|).
    The batch is split into equal micro-batches (balance_parts) and each term's gradient is
    averaged over them: every loss term is a mean over equal-size parts of the batch, so this is
    the full batch's gradient up to rounding. Per part, two forward passes with the decoder
    recomputed (use_checkpoint), each freed by its own backward. The single no-recompute pass
    with retain_graph that this replaced needed more VRAM than the 3080 has (X4b phase 2 at
    1e82b99 crashed at R1's start), and a full-batch fp32 pass at dec_chunk 32 still reserved
    8.74 GiB, over the 8.50 GiB cap (86aff81 probe). A sampled init draws its noise once for the
    whole batch, so every pass sees the same slots (and the RNG advances as one pass would)."""
    params = [p for p in model.sa.parameters()]
    b = x["rgb"].shape[0]
    n = balance_parts(b, parts)
    m = b // n
    noise = None
    scale = 0.0
    if model.init_kind != "learned":
        # a1's sampled init and a2's noise (at its step-0 scale, as the balance is at init).
        noise = model.init_noise(b)
        scale = noise_scale_at(0) if model.init_kind == "learned_noise" else 0.0
    sums = {"feat": [torch.zeros_like(p) for p in params], "motion": [torch.zeros_like(p) for p in params]}
    part = lambda v, i: None if v is None else v[i * m : (i + 1) * m]
    for i in range(n):
        xi = {k: part(v, i) for k, v in x.items()}
        for which in ("feat", "motion"):
            out = model(xi["rgb"], xi["diff"], use_checkpoint=use_checkpoint, feats_in=xi["feats_in"], init_noise=part(noise, i), noise_scale=scale)
            l_feat, l_mot, _ = loss_terms(out, xi["rgb_t"], xi["feat_t"], xi["disp_t"])
            g = torch.autograd.grad(l_feat if which == "feat" else l_mot, params)
            del out, l_feat, l_mot
            for acc, t in zip(sums[which], g):
                acc.add_(t, alpha=1.0 / n)
            del g
    nf = float(torch.sqrt(sum(t.pow(2).sum() for t in sums["feat"])))
    nm = float(torch.sqrt(sum(t.pow(2).sum() for t in sums["motion"])))
    return nf / nm, nf, nm


class Trainer:
    """One model, its optimizer and its schedule state. cfg: seed, K, grid, feat_dim,
    dec_hidden, dec_chunk, pos, init, feat_in, sa_detach, precision, recompute, compile, lr,
    warmup, w_motion, w_pix."""

    def __init__(self, cfg, device, cache):
        self.cfg = cfg
        self.device = device
        self.cache = cache
        set_precision(cfg["precision"], device)
        torch.manual_seed(cfg["seed"])
        self.model = build_model(cfg).to(device)
        self.fwd = self.model
        if cfg.get("compile"):
            self.fwd = torch.compile(self.model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg["lr"])
        self.step = 0
        self.batches = 0
        self.lr_scale = 1.0
        self.w_motion = float(cfg.get("w_motion", 1.0))
        self.nonfinite = 0
        self.lr_log = []  # (step, lr) at every change

    def noise_scale(self):
        """a2's anneal at this step (0 for the other inits)."""
        if self.cfg.get("init") != "learned_noise":
            return 0.0
        return noise_scale_at(self.step, self.cfg["noise_anneal"])

    def lr(self):
        return ladder.lr_at(self.step, self.cfg["lr"], self.cfg["warmup"], self.lr_scale)

    def train_step(self, batch, want_norms=False):
        c = self.cfg
        x = inputs(batch, self.cache, c, self.device, non_blocking=c.get("pin_memory", False))
        lr = self.lr()
        if not self.lr_log or self.lr_log[-1][1] != lr:
            self.lr_log.append((self.step, lr))
        for g in self.opt.param_groups:
            g["lr"] = lr
        scale = self.noise_scale()
        with autocast(c["precision"], self.device):
            out = self.fwd(x["rgb"], x["diff"], use_checkpoint=c["recompute"], feats_in=x["feats_in"], noise_scale=scale)
        total, parts = losses(out, x["rgb_t"], x["feat_t"], x["disp_t"], 1.0, self.w_motion, c.get("w_pix", 0.1))
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        lv = float(total.detach())  # synchronises the device, so the step time is honest
        gnv = float(gn)
        finite = bool(np.isfinite(lv) and np.isfinite(gnv))
        if finite:
            self.opt.step()
        else:
            self.nonfinite += 1
        norms = module_grad_norms(self.model) if want_norms else None
        self.step += 1
        self.batches += 1
        return {"loss": lv, **parts, "grad_norm": gnv, "finite": finite, "lr": lr, "noise_scale": scale, "norms": norms}

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "step": self.step,
            "batches": self.batches,
            "lr_scale": self.lr_scale,
            "w_motion": self.w_motion,
            "nonfinite": self.nonfinite,
            "lr_log": self.lr_log,
            "rng": rng_state(),
        }

    def load_state_dict(self, d):
        self.model.load_state_dict(d["model"])
        self.opt.load_state_dict(d["opt"])
        for k in ("step", "batches", "lr_scale", "w_motion", "nonfinite", "lr_log"):
            setattr(self, k, d[k])
        set_rng_state(d["rng"])


@torch.no_grad()
def val_eval(trainer, batches):
    """Validation loss (the rung's weighted training loss, no gradient) and the collapse
    metrics on fixed clips, fp32 without autocast."""
    m = trainer.model
    c = trainer.cfg
    was = m.training
    m.eval()
    n = 0
    loss = 0.0
    sums = {k: 0.0 for k in COLLAPSE_KEYS}
    for batch in batches:
        x = inputs(batch, trainer.cache, c, trainer.device)
        out = m(x["rgb"], x["diff"], use_checkpoint=False, feats_in=x["feats_in"])
        total, _ = losses(out, x["rgb_t"], x["feat_t"], x["disp_t"], 1.0, trainer.w_motion, c.get("w_pix", 0.1))
        b = x["rgb"].shape[0]
        loss += float(total) * b
        for k, v in collapse_sums(out[-1]["alpha"], out[-1]["slots"]).items():
            sums[k] += v
        n += b
    m.train(was)
    return {"val_loss": loss / n, **{k: v / n for k, v in sums.items()}}


@torch.no_grad()
def run_model(model, batches, cache, cfg, device, guard=None, K_active_cells=4):
    """Per clip: argmax labels on the stride-4 grid for the last two frames (int16; `native`
    upsamples them), and the active slots (alpha mass >= K_active_cells cells). fp32."""
    was = model.training
    model.eval()
    gh, gw = model.grid
    outs = []
    t_model = 0.0
    n_frames = 0
    for batch in batches:
        if guard is not None:
            guard.check()
        x = inputs(batch, cache, cfg, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = model(x["rgb"], x["diff"], use_checkpoint=False, feats_in=x["feats_in"])
        lab = out[-1]["alpha"].argmax(1).reshape(-1, gh, gw).cpu().numpy()
        lab_p = out[-2]["alpha"].argmax(1).reshape(-1, gh, gw).cpu().numpy()
        mass = out[-1]["alpha"].sum(2).cpu().numpy()
        t_model += time.time() - t
        n_frames += x["rgb"].shape[0] * x["rgb"].shape[1]
        for i in range(len(lab)):
            outs.append({"grid": lab[i].astype(np.int16), "grid_prev": lab_p[i].astype(np.int16), "active": np.nonzero(mass[i] >= K_active_cells)[0]})
    model.train(was)
    return outs, 1000.0 * t_model / max(1, n_frames)


def native(grid_labels):
    return np.repeat(np.repeat(grid_labels.astype(np.int32), CELL, 0), CELL, 1)


def device_peaks(device):
    if device == "cuda":
        return int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())
    return 0, 0
