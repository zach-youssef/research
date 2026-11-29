"""Tier 2, encode and probe (plan.md "Tier 2"; informational, `t2_` metrics, no verdicts).

Reads runs/<id>/tier2/<integration>.npz from generate.py, encodes every episode with the three
feature sets exactly as tier 1 does (full-frame 256 x 256), and probes the 5-class movement label.
Cross-tier transfer uses the shared {none, left, right} movement labels and tier 1's saved features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import features as fx
from analysis import FeatureAnalysis, Meta, make_resamples
from metrics import confusion, f1_from_confusion
from probe import fit_cv

T2_MOVES = ["none", "up", "down", "left", "right"]
SHARED_FROM_T2 = {0: 0, 3: 1, 4: 2}  # tier-2 move -> tier-1 move (none, left, right)
N_TRAIN_FRAC = 2 / 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_games(t2dir: Path, smoke: bool) -> list[dict]:
    files = sorted(t2dir.glob("*.npz"))
    games = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        eps = sorted(k[len("frames_"):] for k in z.files if k.startswith("frames_"))
        games.append({"name": meta["integration"], "meta": meta, "sha256": sha256(f), "file": f.name,
                      "frames": [z[f"frames_{e}"] for e in eps], "labels": [z[f"labels_{e}"] for e in eps]})
    if smoke and len(games) == 1:  # smoke only: one test ROM, used twice to exercise the cross-game path
        games.append(dict(games[0], name=games[0]["name"] + "#copy"))
    return games


def encode(games: list[dict], lam, vae, device, log) -> tuple[dict, Meta]:
    feats = {"adaworld": [], "pixdiff": []}
    if vae is not None:
        feats["wanvae"] = []
    rows = {"game": [], "ep": [], "y": [], "test": []}
    for gi, g in enumerate(games):
        n = len(g["frames"])
        n_train = int(round(n * N_TRAIN_FRAC))
        for e, (fr, lab) in enumerate(zip(g["frames"], g["labels"])):
            x = fx.preprocess(fr, "full", device)
            feats["adaworld"].append(fx.lam_z_mu(lam, fx.pairs_of(x)).cpu())
            if vae is not None:
                feats["wanvae"].append(fx.wan_diff_features(fx.wan_means(vae, x)).cpu())
            feats["pixdiff"].append(fx.pixdiff_features(fr, device).cpu())
            T = len(lab)
            rows["game"].append(np.full(T, gi))
            rows["ep"].append(np.full(T, e))
            rows["y"].append(lab.astype(np.int64))
            rows["test"].append(np.full(T, e >= n_train))
        log(f"tier 2 encoded {g['name']}: {n} episodes")
    meta = Meta(*(np.concatenate(rows[k]) for k in ("game", "ep", "y", "test")), len(games),
                [g["name"] for g in games])
    return {k: torch.cat(v).to(device) for k, v in feats.items()}, meta


def _cross_f1(Xtr, ytr, gtr, Xte, yte, n_classes) -> float:
    probe, _ = fit_cv(Xtr, torch.from_numpy(ytr).to(Xtr.device), gtr, n_classes)
    pred = probe.predict(Xte).cpu().numpy()
    return float(f1_from_confusion(confusion(yte, pred, n_classes)))


def cross_tier(X2: torch.Tensor, m2: Meta, t1: dict, key: str) -> dict:
    """Atari -> console and back on the shared movement labels; point estimates."""
    X1 = torch.from_numpy(t1[key]).to(X2.device).float()
    y1, test1 = t1["y"] % 3, t1["test"].astype(bool)
    g1 = t1["game"] * 1000 + t1["ep"]
    keep2 = np.isin(m2.y, list(SHARED_FROM_T2))
    y2 = np.vectorize(lambda v: SHARED_FROM_T2.get(int(v), -1))(m2.y)
    g2 = m2.game * 1000 + m2.ep
    dev = X2.device
    mask = lambda m: torch.from_numpy(m).to(dev)
    tr1, te2 = ~test1, keep2 & m2.test
    a = _cross_f1(X1[mask(tr1)], y1[tr1], g1[tr1], X2[mask(te2)], y2[te2], 3)
    tr2, te1 = keep2 & ~m2.test, test1
    b = _cross_f1(X2[mask(tr2)], y2[tr2], g2[tr2], X1[mask(te1)], y1[te1], 3)
    return {f"t2_xtier_atari_to_console_move3_f1_{key}": (a, int(te2.sum())),
            f"t2_xtier_console_to_atari_move3_f1_{key}": (b, int(te1.sum()))}


def run(games: list[dict], lam, vae, device, t1_features: Path | None, n_boot: int, log) -> tuple[dict, dict]:
    """Returns (metrics name -> analysis.Metric-like dict, provenance)."""
    X, meta = encode(games, lam, vae, device, log)
    rs = make_resamples(meta, n_boot, seed=0)
    t1 = dict(np.load(t1_features)) if t1_features is not None and t1_features.exists() else None
    out, pairs = {}, {}
    groups = {}
    for gi, g in enumerate(games):
        groups.setdefault(f"scroll_{g['meta']['scroll']}", []).append(gi)
        groups.setdefault(f"platform_{g['meta']['platform'].lower()}", []).append(gi)
    for key, Xk in X.items():
        fa = FeatureAnalysis(Xk, meta, rs, log)
        res = fa.probe_metrics(meta.y, len(T2_MOVES), "move_f1", key)
        knn = fa.knn_metrics(key, len(T2_MOVES))
        res[f"knn_xgame_move_acc_{key}"] = knn.pop(f"knn_xgame_action_acc_{key}")
        res.update(knn)
        tbl = res.pop(f"pairs_move_f1_{key}")
        res.pop(f"lambda_move_f1_{key}")
        pairs[key] = tbl
        for name, m in res.items():
            if "_to_" in name:
                continue  # tier 1's Galaxian split has no tier-2 counterpart
            out["t2_" + name] = {"value": m.value, "n": m.n, "ci": m.ci()}
        names = meta.game_names
        for gname, idx in groups.items():
            vals = [v for p, v in tbl.items() if p.split("->")[1] in {names[i] for i in idx}
                    and p.split("->")[0] != p.split("->")[1]]
            if vals:
                out[f"t2_xgame_move_f1_{key}_to_{gname}"] = {"value": float(np.mean(vals)), "n": len(vals), "ci": None}
        if t1 is not None and key in t1:
            for name, (v, n) in cross_tier(Xk, meta, t1, key).items():
                out[name] = {"value": v, "n": n, "ci": None}
        log(f"tier 2 analysis {key} done")
    prov = {"games": [{"integration": g["name"], "file": g["file"], "sha256": g["sha256"],
                       "scroll": g["meta"]["scroll"], "platform": g["meta"]["platform"],
                       "episodes_ended_early": sum(e["ended_early"] for e in g["meta"]["episodes"])}
                      for g in games],
            "pairs_move_f1": pairs, "labels": T2_MOVES, "n_boot": rs.n}
    return out, prov


def merge(out_dir: Path, metrics: dict, prov: dict) -> None:
    """Add the t2_ metrics to results.json and a tier-2 table to results.md (before ## Checks)."""
    rj = out_dir / "results.json"
    r = json.loads(rj.read_text(encoding="utf-8"))
    r["metrics"] = {k: v for k, v in r["metrics"].items() if not k.startswith("t2_")}
    for k in sorted(metrics):
        m = metrics[k]
        e = {"value": m["value"], "unit": "1", "n": m["n"]}
        if m["ci"] is not None:
            e["ci"] = m["ci"]
        r["metrics"][k] = e
    r.setdefault("provenance", {})["tier2"] = prov
    rj.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    md = out_dir / "results.md"
    text = md.read_text(encoding="utf-8")
    start = text.find("### Tier 2 (informational)")
    if start >= 0:
        text = text[:start] + text[text.index("## Checks", start):]
    lines = ["### Tier 2 (informational)", "",
             "Console shmups, 5-class movement label, `t2_` metrics: named by no criterion, no verdict.", "",
             "| Metric | Value | n | CI |", "|---|---|---|---|"]
    for k in sorted(metrics):
        m = metrics[k]
        ci = f"[{m['ci']['low']:.4f}, {m['ci']['high']:.4f}]" if m["ci"] else ""
        lines.append(f"| {k} | {m['value']:.4f} | {m['n']} | {ci} |")
    i = text.index("## Checks")
    md.write_text(text[:i] + "\n".join(lines) + "\n\n" + text[i:], encoding="utf-8")
