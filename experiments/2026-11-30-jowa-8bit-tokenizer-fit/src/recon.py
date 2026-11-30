"""Tokenizer reconstruction of every prepared item (plan.md, "Run" step 6, and the load check).

    python src/launch.py [--lib lib] recon --items DIR --out DIR --tokenizer real|standin|broken
        [--stage load|all] [--limit K]

`real` (gthbaselines' venv): `tokenizer.pt` from runs/<id>/weights, checked against
`jowa_weights.FILES`, built and loaded through `gthbaselines._jowa_upstream` as `JowaPolicy`
does; CPU, float32, 4 threads, batches of 64, `torch.no_grad()`,
`encode(x, should_preprocess=True)` then `decode(z_quantized, should_postprocess=True)
.clamp(0, 1)`. `standin` and `broken` are tokfit.StandIn (numpy; CI and the failure paths).

Each item DIR/<name>.npy (uint8, n x 84 x 84) gives OUT/<name>.json (per-frame ratios and
variances, the summary) and OUT/<name>.grid.npy (8 evenly spaced originals and their
reconstructions), written atomically when the item finishes, so a rerun resumes: items
already written are skipped. `--limit K` stops after K new items (the smoke's interruption).
`--stage load` runs only the load check (`noise`, `seaquest_gate`) and exits 3 if it fails.
"""

import argparse
import json
import os
import sys

import numpy as np

import config as C
import tokfit

LOAD_ITEMS = ("noise", "seaquest_gate")


def real_tokenizer():
    import torch

    from gthbaselines import _jowa_upstream as up
    from gthbaselines.jowa_weights import verified
    from pathlib import Path

    torch.set_num_threads(C.TOK_THREADS)
    jowa = Path("runs/gthbaselines/JOWA")
    up.install(jowa)
    path, sha = verified(Path(C.RUNS) / "weights", "tokenizer.pt")
    tok = up.build_tokenizer(jowa)
    up.load_tokenizer(tok, path)
    tok.eval()
    print("tokenizer: %s (SHA-256 %s), torch %s, %d threads" % (path, sha, torch.__version__,
                                                               torch.get_num_threads()))

    def reconstruct(x):
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(x)).view(len(x), 1, 84, 84)
            enc = tok.encode(t, should_preprocess=True)
            rec = tok.decode(enc.z_quantized, should_postprocess=True).clamp(0, 1)
        return rec.view(len(x), 84, 84).numpy()

    return reconstruct


def run_item(reconstruct, frames):
    x = tokfit.to_unit(frames)
    ratios, var, recs = [], [], []
    for i in range(0, len(x), C.TOK_BATCH):
        rec = reconstruct(x[i:i + C.TOK_BATCH])
        r, v = tokfit.frame_ratios(x[i:i + C.TOK_BATCH], rec)
        ratios.extend(r.tolist())
        var.extend(v.tolist())
        recs.append(rec)
    rec = np.concatenate(recs)
    pick = np.linspace(0, len(x) - 1, min(8, len(x))).round().astype(int)
    grid = np.stack([frames[pick], (rec[pick] * 255).round().astype(np.uint8)])
    return ratios, var, grid


def write(out, name, frames, ratios, var, grid):
    s = tokfit.summarise(ratios)
    doc = dict(s, item=name, n=len(frames), frame_ratios=[None if np.isnan(r) else r for r in ratios],
               frame_variance=var)
    np.save(os.path.join(out, name + ".grid.tmp.npy"), grid)
    os.replace(os.path.join(out, name + ".grid.tmp.npy"), os.path.join(out, name + ".grid.npy"))
    with open(os.path.join(out, name + ".json.tmp"), "w", encoding="utf-8") as f:
        json.dump(doc, f)
    os.replace(os.path.join(out, name + ".json.tmp"), os.path.join(out, name + ".json"))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", choices=("real", "standin", "broken"), required=True)
    ap.add_argument("--stage", choices=("load", "all"), default="all")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.tokenizer == "real":
        reconstruct = real_tokenizer()
    else:
        reconstruct = tokfit.StandIn(broken=a.tokenizer == "broken").reconstruct
    names = sorted(f[:-4] for f in os.listdir(a.items) if f.endswith(".npy"))
    if a.stage == "load":
        names = [n for n in LOAD_ITEMS if n in names]
        if len(names) != len(LOAD_ITEMS):
            raise SystemExit("the load check needs items %s" % (LOAD_ITEMS,))
    done = 0
    for name in names:
        if a.stage == "all" and os.path.exists(os.path.join(a.out, name + ".json")):
            continue
        if a.limit is not None and done >= a.limit:
            print("recon: stopped after %d new items (--limit)" % done)
            return 0
        frames = np.load(os.path.join(a.items, name + ".npy"))
        ratios, var, grid = run_item(reconstruct, frames)
        s = write(a.out, name, frames, ratios, var, grid)
        done += 1
        print("recon %s: %.4f over %d frames (%d flat)" % (name, s["ratio"], s["frames"],
                                                           s["flat_frames"]), flush=True)
    if a.stage == "load":
        res = {n: json.load(open(os.path.join(a.out, n + ".json"), encoding="utf-8"))["ratio"]
               for n in LOAD_ITEMS}
        ok = res["noise"] > C.NOISE_MIN and res["seaquest_gate"] < C.GATE_MAX
        print("load check: noise %.4f (> %g), seaquest_gate %.4f (< %g): %s" % (
            res["noise"], C.NOISE_MIN, res["seaquest_gate"], C.GATE_MAX, "ok" if ok else "FAILED"))
        if not ok:
            return 3
    print("recon: %d new items, %d in all" % (done, len(names)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
