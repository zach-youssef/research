"""Stage B's B1 (plan.md, "Stage B: implementation checks"): the bug check's checks 1, 2 and 4,
now against X4b's code (the code the ladder trains), with every rung's changes.

1. X4b's SlotAttention, Decoder (chunked, checkpointed; X4a's position table and R1's Fourier
   code) and the whole SlotVideoModel + losses against the independent reference (refsa.py and
   the reference counterparts below) with matched weights, in float64: outputs, attention,
   alpha, losses and every parameter's gradient. Model variants: X4a's path (R0), R1 (Fourier
   position code), the sampled init (D2 b; the noise passed in), R2 (feature input with the
   pooled diff).
2. Symmetry at init: mean off-diagonal slot cosine after Slot Attention at random weights, with
   X4a's learned per-slot init and with the reference's shared Gaussian init.
3. (known_answer.py)
4. Pipeline audit outside the model: frames, diff maps and targets of real clips; feature-target
   layout and target-id mapping; optimizer coverage and per-parameter gradients; loss parts and
   their gradient shares; the schedule.

Writes one JSON object per line to --out and prints a summary; exit 1 if a check fails.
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
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)

import ladder  # noqa: E402
import model as M  # noqa: E402  (X4b)
import train as TR  # noqa: E402  (X4b)
from motion import CELL, compensate  # noqa: E402
import refsa as R  # noqa: E402

TOL = 1e-5
FAIL = []
LOG = None


def rec(**kw):
    LOG.write(json.dumps(kw) + "\n")
    LOG.flush()
    print(json.dumps(kw))


def close(name, a, b, tol=TOL):
    a = a.detach().double()
    b = b.detach().double()
    err = float((a - b).abs().max())
    scale = float(b.abs().max())
    rel = err / max(scale, 1e-12)
    ok = rel <= tol or err <= tol * 1e-3
    if not ok:
        FAIL.append(name)
    return {"name": name, "max_abs": err, "max_rel": rel, "ok": ok}


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


# --- 1. reference comparison ----------------------------------------------------------------------


def ref_encoder(enc, x):
    """X4a's encoder architecture (plan of record: conv stack, + linear(position), LayerNorm,
    MLP) with its weights, written out with functional ops."""
    c = enc.conv
    f = F.relu(F.conv2d(x, c[0].weight, c[0].bias, stride=2, padding=2))
    f = F.relu(F.conv2d(f, c[2].weight, c[2].bias, stride=2, padding=1))
    f = F.relu(F.conv2d(f, c[4].weight, c[4].bias, padding=1))
    f = F.conv2d(f, c[6].weight, c[6].bias, padding=1)
    b, d, h, w = f.shape
    pos = torch.zeros(h, w, 4, dtype=x.dtype)
    for i in range(h):
        for j in range(w):
            y, xx = i / (h - 1), j / (w - 1)
            pos[i, j] = torch.tensor([y, xx, 1 - y, 1 - xx], dtype=x.dtype)
    tok = f.permute(0, 2, 3, 1).reshape(b, h * w, d) + R.linear(pos.reshape(h * w, 4), enc.pos.weight, enc.pos.bias)
    tok = R.layer_norm(tok, enc.norm.weight, enc.norm.bias)
    return R.linear(torch.relu(R.linear(tok, enc.mlp[0].weight, enc.mlp[0].bias)), enc.mlp[2].weight, enc.mlp[2].bias)


def ref_fourier(h, w, n_freq=8):
    """The Fourier position code written out per position: (y, x) on [-1, 1], frequencies
    2^i pi; per coordinate (y, then x) the 8 sines then the 8 cosines (the model's layout)."""
    out = torch.zeros(h * w, 4 * n_freq, dtype=torch.float64)
    for i in range(h):
        for j in range(w):
            y = -1 + 2 * i / (h - 1)
            x = -1 + 2 * j / (w - 1)
            row = []
            for c in (y, x):
                row += [math.sin(2 ** f * math.pi * c) for f in range(n_freq)]
                row += [math.cos(2 ** f * math.pi * c) for f in range(n_freq)]
            out[i * w + j] = torch.tensor(row, dtype=torch.float64)
    return out


def ref_dec_params(dec):
    """refsa's decoder parameters; for the Fourier variant, dec.pos is the reference code times
    the model's linear map."""
    sd = dict(dec.named_parameters())
    P = {r: sd[x] for r, x in R.DEC_MAP.items() if x in sd}
    if dec.pos_kind == "fourier":
        h, w = dec.grid_hw
        P["dec.pos"] = R.linear(ref_fourier(h, w).to(dec.pos_proj.weight.dtype), dec.pos_proj.weight, dec.pos_proj.bias)
    return P


def ref_pool4(x):
    """[B, 3, H, W] -> [B, H/4 * W/4, 3]: mean of each 4x4 cell, y-major."""
    b, c, h, w = x.shape
    out = torch.zeros(b, (h // 4) * (w // 4), c, dtype=x.dtype)
    for i in range(h // 4):
        for j in range(w // 4):
            out[:, i * (w // 4) + j] = x[:, :, 4 * i : 4 * i + 4, 4 * j : 4 * j + 4].mean((2, 3))
    return out


def ref_feature_input(fi, feats, dpool):
    z = R.layer_norm(torch.cat([feats, dpool], -1), fi.norm.weight, fi.norm.bias)
    return R.linear(torch.relu(R.linear(z, fi.mlp[0].weight, fi.mlp[0].bias)), fi.mlp[2].weight, fi.mlp[2].bias)


def ref_rollout(m, rgb, diff, feats_in=None, noise=None):
    P = dict(R.params_from_x4a(sa=m.sa))
    P.update(ref_dec_params(m.decoder))
    b, t = rgb.shape[:2]
    if m.init_kind == "learned":
        slots = m.init[None].expand(b, -1, -1)
    else:
        slots = m.mu + torch.exp(m.logsig) * noise
    s0 = slots
    out = []
    for j in range(t):
        if m.feat_in:
            feats = ref_feature_input(m.in_proj, feats_in[:, j], ref_pool4(diff[:, j]))
        else:
            feats = ref_encoder(m.encoder, torch.cat([rgb[:, j], diff[:, j]], 1))
        if j > 0:
            slots = m.predictor(slots)  # torch's TransformerEncoderLayer (library code)
        slots, attn = R.slot_attention(feats, slots, P)
        n_out = 3 + (m.decoder.feat_dim if j == t - 1 else 0)
        alpha, recon, vel = R.decode(slots, P, n_out)
        out.append({"slots": slots, "attn": attn, "alpha": alpha, "recon": recon, "vel": vel})
    del s0
    return out


def ref_losses(out, rgb_t, feat_t, disp_t):
    t = len(out)
    l_pix = sum(((o["recon"][..., :3] - rgb_t[:, j]) ** 2).mean() for j, o in enumerate(out)) / t
    l_feat = ((out[-1]["recon"][..., 3:] - feat_t) ** 2).mean()
    l_mot = 0
    for j in range(1, t):
        pred = (out[j]["alpha"][..., None] * out[j]["vel"][:, :, None, :]).sum(1)
        l_mot = l_mot + (pred - disp_t[:, j - 1] / 6.0).abs().mean()
    l_mot = l_mot / (t - 1)
    return l_feat + l_mot + 0.1 * l_pix


def check_reference(clips):
    torch.manual_seed(0)
    res = []
    # (a) Slot Attention alone, K = 7 and K = 128, random inputs and slots.
    for k in (7, 128):
        sa = M.SlotAttention(128).double()
        x = torch.randn(2, 300, 128, dtype=torch.float64, requires_grad=True)
        s0 = torch.randn(2, k, 128, dtype=torch.float64, requires_grad=True)
        s_x, a_x = sa(x, s0)
        s_r, a_r = R.slot_attention(x, s0, R.params_from_x4a(sa=sa))
        res.append(close("sa K=%d slots" % k, s_x, s_r))
        res.append(close("sa K=%d attn" % k, a_x, a_r + 1e-8))
        g = torch.randn_like(s_x)
        gx = torch.autograd.grad((s_x * g).sum(), [x, s0] + list(sa.parameters()))
        gr = torch.autograd.grad((s_r * g).sum(), [x, s0] + list(sa.parameters()))
        names = ["d inputs", "d slots"] + [n for n, _ in sa.named_parameters()]
        for n, a, b in zip(names, gx, gr):
            res.append(close("sa K=%d grad %s" % (k, n), a, b))
    # (b) Decoder: chunked + checkpointed (training path), X4a's table and R1's Fourier code,
    #     against the reference.
    for pos in ("table", "fourier"):
      torch.set_default_dtype(torch.float64)
      dec = M.Decoder(128, 12 * 10, 8, 64, chunk=5, pos=pos, grid=(12, 10))
      torch.set_default_dtype(torch.float32)
      s = torch.randn(2, 13, 128, dtype=torch.float64, requires_grad=True)
      for with_feat in (False, True):
        n_out = 3 + (8 if with_feat else 0)
        ax, rx, vx = dec(s, with_feat, use_checkpoint=True)
        ar, rr, vr = R.decode(s, ref_dec_params(dec), n_out)
        res.append(close("dec %s feat=%s alpha" % (pos, with_feat), ax, ar))
        res.append(close("dec %s feat=%s recon" % (pos, with_feat), rx, rr))
        res.append(close("dec %s feat=%s vel" % (pos, with_feat), vx, vr))
        g = torch.randn_like(rx)
        gv = torch.randn_like(vx)
        gx = torch.autograd.grad((rx * g).sum() + (ax * ax).sum() + (vx * gv).sum(), [s] + list(dec.parameters()))
        gr = torch.autograd.grad((rr * g).sum() + (ar * ar).sum() + (vr * gv).sum(), [s] + list(dec.parameters()))
        for n, a, b in zip(["d slots"] + [n for n, _ in dec.named_parameters()], gx, gr):
            res.append(close("dec %s feat=%s grad %s" % (pos, with_feat, n), a, b))
    # (c) Whole model + losses on real frames (2 clips, 4 frames, 224x320; X4a's sizes), K = 20,
    #     for each rung's model: X4a's path (R0), R1, the sampled init, R2.
    frames = torch.from_numpy(clips["frames"][:2])
    shifts = torch.from_numpy(clips["shifts"][:2])
    rgb, diff, rgb_t, disp_t = TR.prepare(frames, shifts, "cpu")
    rgb, diff, rgb_t, disp_t = rgb.double(), diff.double(), rgb_t.double(), disp_t.double()
    variants = (("R0", "table", "learned", False), ("R1", "fourier", "learned", False), ("sampled", "fourier", "sampled", False), ("R2", "fourier", "learned", True))
    for vname, pos, init, feat_in in variants:
        torch.manual_seed(1)
        torch.set_default_dtype(torch.float64)
        m = M.SlotVideoModel(20, (56, 80), 8, dec_chunk=6, pos=pos, init=init, feat_in=feat_in)
        torch.set_default_dtype(torch.float32)
        feat_t = torch.randn(2, 56 * 80, 8, dtype=torch.float64)
        feats_in = torch.randn(2, 4, 56 * 80, 8, dtype=torch.float64) if feat_in else None
        noise = torch.randn(2, 20, 128, dtype=torch.float64) if init == "sampled" else None
        if feat_in:
            feat_t = feats_in[:, -1]
        out_x = m(rgb, diff, feats_in=feats_in, init_noise=noise)
        lx, _ = M.losses(out_x, rgb_t, feat_t, disp_t)
        gx = torch.autograd.grad(lx, list(m.parameters()))
        out_r = ref_rollout(m, rgb, diff, feats_in, noise)
        lr = ref_losses(out_r, rgb_t, feat_t, disp_t)
        gr = torch.autograd.grad(lr, list(m.parameters()))
        res.append(close("%s model loss" % vname, lx, lr))
        for j in range(4):
            res.append(close("%s model frame %d slots" % (vname, j), out_x[j]["slots"], out_r[j]["slots"]))
            res.append(close("%s model frame %d alpha" % (vname, j), out_x[j]["alpha"], out_r[j]["alpha"]))
            res.append(close("%s model frame %d recon" % (vname, j), out_x[j]["recon"], out_r[j]["recon"]))
        for (n, _), a, b in zip(m.named_parameters(), gx, gr):
            res.append(close("%s model grad %s" % (vname, n), a, b))
    n_bad = sum(not r["ok"] for r in res)
    worst = max(res, key=lambda r: r["max_rel"])
    rec(check="1_reference", n_compared=len(res), n_mismatch=n_bad, worst=worst, mismatches=[r for r in res if not r["ok"]])


# --- 2. symmetry at init ------------------------------------------------------------------------


def offdiag_cos(s):
    s = F.normalize(s, dim=-1)
    c = s @ s.transpose(1, 2)
    k = c.shape[1]
    return float((c.sum((1, 2)) - k).mean() / (k * (k - 1)))


def check_symmetry(clips):
    frames = torch.from_numpy(clips["frames"][:4])
    shifts = torch.from_numpy(clips["shifts"][:4])
    rgb, diff, _, _ = TR.prepare(frames, shifts, "cpu")
    rows = []
    with torch.no_grad():
        for seed in range(3):
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(100 + seed)
            enc = M.Encoder(6, 128)
            sa = M.SlotAttention(128)
            P = R.params_from_x4a(sa=sa)
            feats_real, _ = enc(torch.cat([rgb[:, 1], diff[:, 1]], 1))
            feats_rand = torch.randn(4, 4480, 128, generator=gen)
            mu, ls = R.locatello_init(128, gen)
            for k in (7, 128):
                inits = {
                    "x4a_learned": (torch.randn(k, 128, generator=gen) / math.sqrt(128))[None].expand(4, -1, -1),
                    "ref_gaussian": R.sample_slots(mu, ls, 4, k, gen),
                }
                for iname, s0 in inits.items():
                    for fname, fe in (("x4a_encoder_real_frames", feats_real), ("gaussian_inputs", feats_rand)):
                        s1, attn = R.slot_attention(fe, s0, P, iters=1)
                        s3, attn3 = R.slot_attention(fe, s0, P, iters=3)
                        rows.append({
                            "seed": seed, "K": k, "init": iname, "inputs": fname,
                            "cos_init": offdiag_cos(s0), "cos_after_1": offdiag_cos(s1), "cos_after_3": offdiag_cos(s3),
                            # how far attention is from uniform over slots: mean |a - 1/K| * K
                            "attn_nonuniform": float((attn3 - 1.0 / k).abs().mean() * k),
                            "input_tok_cos": offdiag_cos(fe[:, ::37]),
                        })
    # aggregate over seeds
    agg = {}
    for r in rows:
        key = (r["K"], r["init"], r["inputs"])
        agg.setdefault(key, []).append(r)
    summary = []
    for (k, i, f), rs in sorted(agg.items()):
        summary.append({"K": k, "init": i, "inputs": f, **{m: float(np.mean([r[m] for r in rs])) for m in ("cos_init", "cos_after_1", "cos_after_3", "attn_nonuniform", "input_tok_cos")}})
    rec(check="2_symmetry", rows=summary)


# --- 4. pipeline audit --------------------------------------------------------------------------


class FakeCache:
    """rows(ids) -> [n, gh, gw, F] with channel 0 = row id, 1 = y / (gh-1), 2 = x / (gw-1)."""

    def __init__(self, gh, gw):
        self.gh, self.gw = gh, gw

    def rows(self, ids):
        out = np.zeros((len(ids), self.gh, self.gw, 3), np.float32)
        out[..., 0] = np.asarray(ids)[:, None, None]
        out[..., 1] = np.linspace(0, 1, self.gh)[None, :, None]
        out[..., 2] = np.linspace(0, 1, self.gw)[None, None, :]
        return out.astype(np.float16)


def check_pipeline(clips):
    out = {}
    frames = torch.from_numpy(clips["frames"])
    shifts = torch.from_numpy(clips["shifts"])
    rgb, diff, rgb_t, disp_t = TR.prepare(frames, shifts, "cpu")
    b, t = rgb.shape[:2]
    # frames distinct across the clip, diff = cur - compensated prev, frame 0's diff zero
    out["frame_step_mad"] = [float((rgb[:, j] - rgb[:, j - 1]).abs().mean()) for j in range(1, t)]
    out["diff0_max"] = float(diff[:, 0].abs().max())
    err = 0.0
    for i in range(b):
        for j in range(1, t):
            c, v = compensate(rgb[i, j - 1], shifts[i, j - 1])
            err = max(err, float(((rgb[i, j] - c) * v - diff[i, j]).abs().max()))
    out["diff_recompute_max_err"] = err
    out["diff_nonzero_frac"] = [float((diff[:, j].abs() > 1e-3).float().mean()) for j in range(1, t)]
    # rgb_t: 4x4 average of rgb, y-major positions
    i, j, y, x = 1, 2, 17, 33
    out["rgb_t_err"] = float((rgb_t[i, j, y * 80 + x] - rgb[i, j, :, 4 * y : 4 * y + 4, 4 * x : 4 * x + 4].mean((1, 2))).abs().max())
    out["rgb_t_distinct_frames"] = [float((rgb_t[:, j] - rgb_t[:, j - 1]).abs().mean()) for j in range(1, t)]
    out["disp_nonzero_frac"] = float((disp_t.abs().sum(-1) > 0).float().mean())
    out["disp_absmax_px"] = float(disp_t.abs().max())
    out["shifts_nonzero_frac"] = float((shifts.abs().sum(-1) > 0).float().mean())
    # feature targets: id -> row, y-major positions, orientation preserved by the resampling
    ft = TR.cache_feats(FakeCache(44, 64), np.array([[5], [9]]), (56, 80), "cpu")
    g = ft.reshape(2, 56, 80, 3)
    out["feat_ids"] = [float(g[0, ..., 0].mean()), float(g[1, ..., 0].mean())]
    out["feat_y_monotone_down_rows"] = bool((g[0, 1:, 40, 1] >= g[0, :-1, 40, 1] - 1e-3).all() and g[0, -1, 40, 1] > 0.95)
    out["feat_x_monotone_along_cols"] = bool((g[0, 28, 1:, 2] >= g[0, 28, :-1, 2] - 1e-3).all() and g[0, 28, -1, 2] > 0.95)
    # optimizer coverage and gradients, X4a's real config (K=128, grid 56x80, F=64), one step
    torch.manual_seed(0)
    cfg = {"K": 128, "grid": (56, 80), "feat_dim": 64, "dec_hidden": 64, "dec_chunk": 16}
    m = TR.build_model(dict(cfg, pos="table", init="learned", feat_in=False))
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4)
    in_opt = {id(p) for gr in opt.param_groups for p in gr["params"]}
    out["params_total"] = len(list(m.parameters()))
    out["params_not_in_opt"] = [n for n, p in m.named_parameters() if id(p) not in in_opt]
    out["params_no_grad_flag"] = [n for n, p in m.named_parameters() if not p.requires_grad]
    out["weight_decay"] = opt.param_groups[0]["weight_decay"]
    rgb2, diff2, rgb_t2, disp_t2 = rgb[:2], diff[:2], rgb_t[:2], disp_t[:2]
    feat_t = torch.randn(2, 56 * 80, 64)
    o = m(rgb2, diff2)
    total, parts = M.losses(o, rgb_t2, feat_t, disp_t2)
    out["loss_parts_at_init"] = parts
    # per-loss gradient norm on the groups that decide slot identity
    groups = {"init": [m.init], "sa": list(m.sa.parameters()), "encoder": list(m.encoder.parameters()), "decoder": list(m.decoder.parameters()), "predictor": list(m.predictor.parameters())}
    t2 = len(o)
    l_pix = sum(F.mse_loss(oo["recon"][..., :3], rgb_t2[:, j]) for j, oo in enumerate(o)) / t2
    l_feat = F.mse_loss(o[-1]["recon"][..., 3:], feat_t)
    l_mot = sum((torch.einsum("bkp,bkc->bpc", o[j]["alpha"], o[j]["vel"]) - disp_t2[:, j - 1] / 6.0).abs().mean() for j in range(1, t2)) / (t2 - 1)
    share = {}
    for lname, l, w in (("feat", l_feat, 1.0), ("motion", l_mot, 1.0), ("pix", l_pix, 0.1)):
        gs = torch.autograd.grad(w * l, [p for ps in groups.values() for p in ps], retain_graph=True, allow_unused=True)
        it = iter(gs)
        share[lname] = {}
        for gname, ps in groups.items():
            sq = 0.0
            for _ in ps:
                gg = next(it)
                sq += 0.0 if gg is None else float(gg.pow(2).sum())
            share[lname][gname] = math.sqrt(sq)
    out["grad_norm_by_loss_and_group"] = share
    opt.zero_grad()
    total.backward()
    gn = {n: (float(p.grad.norm()) if p.grad is not None else None) for n, p in m.named_parameters()}
    out["params_zero_or_none_grad"] = [n for n, v in gn.items() if v is None or v == 0.0]
    out["params_nonfinite_grad"] = [n for n, v in gn.items() if v is not None and not math.isfinite(v)]
    out["global_grad_norm_preclip"] = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    # init: per-slot gradients distinct? (identical grads would keep identical slots identical)
    gi = F.normalize(m.init.grad, dim=-1)
    out["init_grad_offdiag_cos"] = float(((gi @ gi.t()).sum() - 128) / (128 * 127))
    # schedule: the ladder's (linear warm-up over 1,000 steps, then constant; halved at most once)
    out["lr_schedule"] = {s: ladder.lr_at(s, 4e-4, 1000) for s in (0, 499, 999, 1000, 5000)}
    out["lr_schedule_halved"] = {s: ladder.lr_at(s, 4e-4, 1000, 0.5) for s in (1000, 5000)}
    if not (abs(out["lr_schedule"][999] - 4e-4) < 1e-12 and out["lr_schedule"][1000] == 4e-4 and out["lr_schedule_halved"][5000] == 2e-4):
        FAIL.append("pipeline schedule")
    for k in ("params_not_in_opt", "params_no_grad_flag", "params_zero_or_none_grad", "params_nonfinite_grad"):
        if out[k]:
            FAIL.append("pipeline " + k)
    if out["diff_recompute_max_err"] > 1e-6 or out["diff0_max"] != 0 or out["rgb_t_err"] > 1e-6:
        FAIL.append("pipeline targets")
    if not (out["feat_y_monotone_down_rows"] and out["feat_x_monotone_along_cols"]) or out["feat_ids"] != [5.0, 9.0]:
        FAIL.append("pipeline feature layout")
    rec(check="4_pipeline", **out)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="npz with frames [N, 4, 224, 320, 3] uint8 and shifts [N, 3, 2]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="1,2,4")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    LOG = open(a.out, "w", encoding="utf-8", newline="\n")
    clips = dict(np.load(a.clips))
    t0 = time.time()
    if "1" in a.only:
        check_reference(clips)
    if "2" in a.only:
        check_symmetry(clips)
    if "4" in a.only:
        check_pipeline(clips)
    rec(check="done", failed=FAIL, wall_s=time.time() - t0, peak_rss_gb=rss_gb())
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
