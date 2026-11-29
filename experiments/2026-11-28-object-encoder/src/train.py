"""Stage 1: training B-full for a wall-clock budget, and running a trained model on evaluation
clips (plan.md, Method, "Model" and "Stages and gates").

Schedule: the step time is measured on the first STEP_PROBE steps; the run's step count is then
S = floor(budget / step time), the cosine decay runs to S with a warm-up of min(1000, 0.1 S)
steps (the plan's 1k warm-up would exceed a short pilot), and training stops at S steps or at
the budget, whichever is first.
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import SlotVideoModel, losses
from motion import CELL, motion_targets

STEP_PROBE = 10


def device_memory(device):
    if device == "mps":
        return int(torch.mps.driver_allocated_memory())
    if device == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return 0


def feature_targets(feat_cache, tids, grid, device):
    """Cached PCA features of the target frames [B, gh_r, gw_r, F] (fp16, read from disk by
    featcache.FeatureCache) resampled to the decoder grid: [B, P, F]."""
    f = torch.from_numpy(feat_cache.rows(tids.numpy())).to(device).float()
    f = f.permute(0, 3, 1, 2)
    f = F.interpolate(f, size=grid, mode="bilinear", align_corners=False)
    return f.flatten(2).transpose(1, 2)


def prepare(frames, shifts, device):
    """Model inputs and stride-4 targets for a batch of uint8 clips."""
    clip = frames.to(device)
    rgb, diff, disp = motion_targets(clip, shifts)
    b, t, c, h, w = rgb.shape
    rgb_t = F.avg_pool2d(rgb.reshape(b * t, c, h, w), CELL).reshape(b, t, c, -1).transpose(2, 3)
    disp_t = disp.reshape(b, t - 1, 2, -1).transpose(2, 3)
    return rgb, diff, rgb_t, disp_t


def lr_at(step, total, warm, base):
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def build_model(cfg):
    return SlotVideoModel(cfg["K"], cfg["grid"], cfg["feat_dim"], dec_hidden=cfg["dec_hidden"], dec_chunk=cfg["dec_chunk"])


def train(cfg, loader, feat_cache, device, log, guard, ckpt_path):
    """Train for cfg['budget_s'] seconds (capped at cfg['max_steps']). Returns the model and
    the training record (steps, step time, losses, peak memory). The memory guard is checked
    every step; on a stop it writes a checkpoint to ckpt_path (model, optimizer, step)."""
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    state = {"step": 0}

    def checkpoint():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": state["step"], "cfg": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, tuple))}}, ckpt_path)
        return ckpt_path

    guard.checkpoint_fn = checkpoint
    total = cfg["max_steps"]
    warm = min(1000, max(1, int(0.1 * total)))
    hist = []
    peak = 0
    t0 = time.time()
    it = iter(loader)
    step = 0
    t_probe = None
    data_s = 0.0
    while step < total:
        guard.check()
        td = time.time()
        frames, shifts, tids = next(it)
        data_s += time.time() - td
        rgb, diff, rgb_t, disp_t = prepare(frames, shifts, device)
        feat_t = feature_targets(feat_cache, tids, cfg["grid"], device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, warm, cfg["lr"])
        out = model(rgb, diff)
        loss, parts = losses(out, rgb_t, feat_t, disp_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss)  # synchronises the device, so the step time is honest
        peak = max(peak, device_memory(device))
        step += 1
        state["step"] = step
        hist.append((step, time.time() - t0, lv, parts["feat"], parts["motion"], parts["pix"]))
        if step == STEP_PROBE:
            t_probe = (time.time() - t0) / STEP_PROBE
            total = max(STEP_PROBE + 1, min(cfg["max_steps"], int(cfg["budget_s"] / t_probe)))
            warm = min(1000, max(1, int(0.1 * total)))
            log("train: %.2f s/step over the first %d steps -> S = %d steps, warm-up %d" % (t_probe, STEP_PROBE, total, warm))
        if step % cfg["log_every"] == 0:
            log("train: step %d/%d loss %.4f (feat %.4f motion %.4f pix %.4f) %.0f s, peak %.2f GB" % (step, total, lv, parts["feat"], parts["motion"], parts["pix"], time.time() - t0, peak / 1e9))
        if time.time() - t0 > cfg["budget_s"] * 1.05:
            log("train: wall-clock budget reached at step %d" % step)
            break
    wall = time.time() - t0
    guard.checkpoint_fn = None
    h = np.array(hist)
    return model, {
        "steps": int(step),
        "planned_steps": int(total),
        "warmup": int(warm),
        "wall_s": wall,
        "step_s": wall / max(1, step),
        "probe_step_s": t_probe,
        "data_wait_s": data_s,
        "peak_mem_bytes": int(peak),
        "history": h,
    }


def loss_slope(hist, frac=0.2):
    """OLS slope of the total loss on the step over the last `frac` of steps, per 1k steps,
    and the mean loss over that window (the pilot's "is it still learning" number)."""
    n = len(hist)
    k = max(2, int(n * frac))
    s = hist[-k:, 0]
    y = hist[-k:, 2]
    a = np.polyfit(s / 1000.0, y, 1)
    return float(a[0]), float(y.mean()), int(k)


@torch.no_grad()
def run_model(model, batches, device, guard, K_active_cells=4):
    """Per clip: argmax labels on the stride-4 grid for the last two frames (int16; `native`
    upsamples them), and the active slots (alpha mass >= K_active_cells cells)."""
    model.eval()
    gh, gw = model.grid
    outs = []
    t_model = 0.0
    n_frames = 0
    for frames, shifts in batches:
        guard.check()
        rgb, diff, _, _ = prepare(frames, shifts, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        out = model(rgb, diff, use_checkpoint=False)
        a_last = out[-1]["alpha"]
        a_prev = out[-2]["alpha"]
        lab = a_last.argmax(1).reshape(-1, gh, gw)
        lab_p = a_prev.argmax(1).reshape(-1, gh, gw)
        mass = a_last.sum(2)
        lab = lab.cpu().numpy()
        lab_p = lab_p.cpu().numpy()
        mass = mass.cpu().numpy()
        t_model += time.time() - t
        n_frames += rgb.shape[0] * rgb.shape[1]
        for i in range(len(lab)):
            outs.append(
                {
                    "grid": lab[i].astype(np.int16),
                    "grid_prev": lab_p[i].astype(np.int16),
                    "active": np.nonzero(mass[i] >= K_active_cells)[0],
                }
            )
    model.train()
    return outs, 1000.0 * t_model / max(1, n_frames)


def native(grid_labels):
    return np.repeat(np.repeat(grid_labels.astype(np.int32), CELL, 0), CELL, 1)
