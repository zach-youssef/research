"""Metrics, the decision rules R1-R4, results.json, the tables results.md quotes, and the
figures (the experiment's venv; plan.md, "Success criteria").

    python src/launch.py aggregate --run DIR --out-json J --tables T --figures F [--full]

DIR holds recon/, frames/, prep.json and peaks.json. Without --full (the smoke) every rule is
computed over the games present and the output is marked partial.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

import config as C
from bootstrap import mean_ci

REL = "experiments/" + C.EXP_ID
OUTPUTS = ("results.json", "results.md", "figures/")
HARNESS_COMMIT = "b2d8aa31e845b242c2f3493fe62c87abffe65eb0"
JOWA_COMMIT = "8cb02c5e6768a948c566a9012ac8a4fc420c6970"
BANDS = ((0.1, "compatible"), (0.5, "partial"), (1.0, "poor"), (float("inf"), "blind"))


def git(*args):
    return subprocess.run(["git"] + list(args), check=True, capture_output=True,
                          text=True).stdout.strip()


def dirty():
    """`git status --porcelain` outside the experiment's outputs (docs/experiments.md)."""
    out = []
    for line in git("status", "--porcelain", "--untracked-files=all").splitlines():
        path = line[3:]
        rel = path[len(REL) + 1:] if path.startswith(REL + "/") else None
        if rel is not None and any(rel == o or (o.endswith("/") and rel.startswith(o))
                                   for o in OUTPUTS):
            continue
        out.append(line)
    return out


def near(value, boundary):
    return abs(value - boundary) <= 0.1 * boundary


def band(v):
    for hi, name in BANDS:
        if v < hi or (hi == 1.0 and v == 1.0):
            return name
    return BANDS[-1][1]


def r4_band(v):
    if v < 0.5:
        return "S3 as is"
    if v <= 1.0:
        return "S2 needed"
    return "S2, then JX10"


def load_recon(recon_dir):
    out = {}
    for f in sorted(os.listdir(recon_dir)):
        if f.endswith(".json"):
            out[f[:-5]] = json.load(open(os.path.join(recon_dir, f), encoding="utf-8"))
    return out


def ratio_metric(item):
    r = [x for x in item["frame_ratios"] if x is not None]
    m = {"value": item["ratio"], "unit": "1", "n": item["frames"]}
    if len(r) > 1:
        low, high = mean_ci(r, resamples=C.BOOT_RESAMPLES, seed=C.BOOT_SEED, confidence=0.95)
        m["ci"] = {"low": low, "high": high, "level": 0.95}
    return m


def analyse(recon, prep, metas, peaks):
    m = {}
    for name, item in recon.items():
        m["recon_ratio_" + name] = ratio_metric(item)
    for key, suffix in (("attract", "_attract"), ("attract_native", "_attract_native")):
        for g, offs in prep.get(key, {}).items():
            best = min(offs, key=lambda o: (offs[o], abs(int(o)), int(o)))
            m["pixel_maxdiff_%s%s" % (g, suffix)] = {"value": offs[best], "unit": "gray levels",
                                                     "n": C.ATTRACT_STEPS}
            m["pixel_offset_%s%s" % (g, suffix)] = {"value": int(best), "unit": "frames", "n": 1}
    for g, v in prep["resize_maxdiff"].items():
        m["resize_maxdiff_" + g] = {"value": v, "unit": "gray levels", "n": prep["n"][g]}
    for g, v in prep.get("cv2_maxdiff", {}).items():
        m["cv2_maxdiff_" + g] = {"value": v, "unit": "gray levels", "n": prep["n"][g]}
    for g, meta in metas.items():
        if "native_maxdiff" in meta:
            m["native_maxdiff_" + g] = {"value": meta["native_maxdiff"], "unit": "gray levels",
                                        "n": meta["episodes"][0]["samples"]}
    best = {}
    for s in C.SHOOTERS:
        vals = {v: m["recon_ratio_%s_%s" % (s, v)]["value"] for v in C.VARIANTS
                if "recon_ratio_%s_%s" % (s, v) in m}
        if len(vals) == len(C.VARIANTS):
            b = min(vals, key=lambda v: (vals[v], C.VARIANTS.index(v)))
            best[s] = b
            m["best_ratio_" + s] = {"value": vals[b], "unit": "1",
                                    "n": m["recon_ratio_%s_%s" % (s, b)]["n"]}
    plat = {}
    for p, gs in C.PLATFORMS.items():
        have = [g for g in gs if "best_ratio_" + g in m]
        if have:
            worst = max(have, key=lambda g: m["best_ratio_" + g]["value"])
            plat[p] = {"games": have, "worst": worst, "partial": len(have) < len(gs)}
            m["platform_ratio_" + p] = {"value": m["best_ratio_" + worst]["value"], "unit": "1",
                                        "n": len(have)}
    if peaks:
        m["peak_rss_gb"] = {"value": round(max(peaks.values()), 3), "unit": "GiB", "n": len(peaks)}

    # R1 split by cause (plan amendment, Supervisor 2026-11-30): R1-native decides "the paths
    # agree/differ" and is what R2 and R3 read; R1-resize is its own result and verdict line.
    rules = {"R1": {}, "R1_resize": {}, "R2": {}, "flags": []}
    for g in C.PRETRAIN:
        k = "pixel_maxdiff_%s_attract_native" % g
        if k in m:
            rules["R1"][g] = "the paths agree" if m[k]["value"] <= 2 else "the paths differ"
            if near(m[k]["value"], 2):
                rules["flags"].append("%s = %s is near R1-native's boundary 2" % (k, m[k]["value"]))
        k = "pixel_maxdiff_%s_attract" % g
        if k in m:
            rules["R1_resize"][g] = ("preprocessing agrees" if m[k]["value"] <= 2
                                     else "preprocess differs: Box vs INTER_AREA")
            if near(m[k]["value"], 2):
                rules["flags"].append("%s = %s is near R1-resize's boundary 2" % (k, m[k]["value"]))
        a, u = m.get("recon_ratio_%s_a" % g), m.get("recon_ratio_%s_upstream" % g)
        if a and u and g in rules["R1"]:
            for k2, mm in (("recon_ratio_%s_a" % g, a), ("recon_ratio_%s_upstream" % g, u)):
                if near(mm["value"], 0.1):
                    rules["flags"].append("%s = %.4f is near R2's boundary 0.1" % (k2, mm["value"]))
            if a["value"] < 0.1:
                rules["R2"][g] = "passes"
            elif u["value"] < 0.1 or rules["R1"][g] == "the paths differ":
                rules["R2"][g] = "fails, port suspect"
            else:
                rules["R2"][g] = "fails on both paths"
    rules["preprocessing"] = (
        "preprocessing mismatch: harness follow-up required before J8-2"
        if any(v != "preprocessing agrees" for v in rules["R1_resize"].values())
        else "preprocessing agrees" if len(rules["R1_resize"]) == len(C.PRETRAIN)
        else "partial (%d of 6 games)" % len(rules["R1_resize"]))
    have_all = len(rules["R2"]) == len(C.PRETRAIN) and len(rules["R1"]) == len(C.PRETRAIN)
    r2, r1 = rules["R2"].values(), rules["R1"].values()
    if "fails, port suspect" in r2 or "the paths differ" in r1:
        r3 = "port suspect, stop and fix"
    elif all(x == "passes" for x in r2) and all(x == "the paths agree" for x in r1):
        r3 = "port confirmed"
    else:
        r3 = "pretraining calibration fails on the upstream path too"
    rules["R3"] = r3 if have_all else "partial (%d of 6 games): %s" % (len(rules["R2"]), r3)
    rules["R4"] = {}
    for p, info in plat.items():
        v = m["platform_ratio_" + p]["value"]
        rules["R4"][p] = dict(info, value=v, band=r4_band(v),
                              decides_stage=p != "genesis")
        for b in (0.5, 1.0):
            if near(v, b):
                rules["flags"].append("platform_ratio_%s = %.4f is near R4's boundary %g"
                                      % (p, v, b))
    return {"metrics": m, "rules": rules, "best_variant": best}


def results_json(analysis, *, date, wall_clock_s, env):
    head = git("rev-parse", "HEAD")
    is_dirty = bool(dirty())
    inputs = {}
    for k in ("src", "run.sh", "requirements.txt"):
        try:
            inputs[k] = git("rev-parse", "HEAD:%s/%s" % (REL, k))
        except subprocess.CalledProcessError:
            if not is_dirty:
                raise SystemExit("can't fingerprint %s on a clean tree" % k)
            inputs[k] = "0" * 40
    return {
        "schema": 1, "experiment": C.EXP_ID, "date": date,
        "commits": [
            {"repo": "research", "sha": head, "dirty": is_dirty},
            {"repo": "game-transformer-harness", "sha": HARNESS_COMMIT, "dirty": False},
            {"repo": "JOWA (github.com/CJReinforce/JOWA, upstream; runs/gthbaselines/JOWA)",
             "sha": JOWA_COMMIT, "dirty": False},
        ],
        "inputs": inputs, "exploratory": is_dirty, "tests": [], "verdicts": {},
        "metrics": analysis["metrics"], "seeds": [C.UPSTREAM_SEED, C.NOISE_SEED],
        "wall_clock_s": wall_clock_s, "env": env,
    }


def _f(x, d=4):
    return ("%%.%df" % d) % x


def tables_md(analysis, prep, metas, partial):
    m, rules = analysis["metrics"], analysis["rules"]
    out = []
    if partial:
        out += ["**Partial (smoke):** only the games present; not a result.", ""]

    def cell(k):
        if k not in m:
            return "-"
        v = m[k]
        ci = " [%s, %s]" % (_f(v["ci"]["low"]), _f(v["ci"]["high"])) if "ci" in v else ""
        return "%s%s" % (_f(v["value"]), ci)

    out += ["### Port check (pretraining games)", "",
            "| Game | `_a` (harness) | `_upstream` | native maxdiff (offset) | R1-native | "
            "84x84 maxdiff (offset) | R1-resize | R2 |", "|---|---|---|---|---|---|---|---|"]

    def px(g, suffix):
        pm, po = m.get("pixel_maxdiff_%s%s" % (g, suffix)), m.get("pixel_offset_%s%s" % (g, suffix))
        return "%d (%+d)" % (pm["value"], po["value"]) if pm else "-"

    for g in C.PRETRAIN:
        if "recon_ratio_%s_a" % g not in m:
            continue
        out.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            g, cell("recon_ratio_%s_a" % g), cell("recon_ratio_%s_upstream" % g),
            px(g, "_attract_native"), rules["R1"].get(g, "-"), px(g, "_attract"),
            rules["R1_resize"].get(g, "-"), rules["R2"].get(g, "-")))
    out += ["", "**R3 (reads R1-native): %s**" % rules["R3"], "",
            "**Preprocessing (R1-resize): %s**" % rules["preprocessing"], ""]
    out += ["### Every Atari game, by source and variant (mean ratio [95% CI over frames])", "",
            "| Game | a | b_squash | b_letterbox | c | upstream | band (a) |",
            "|---|---|---|---|---|---|---|"]
    for g in C.ATARI:
        if "recon_ratio_%s_a" % g not in m:
            continue
        out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            g, *[cell("recon_ratio_%s_%s" % (g, v)) for v in C.VARIANTS],
            cell("recon_ratio_%s_upstream" % g), band(m["recon_ratio_%s_a" % g]["value"])))
    out += ["", "### Shooters", "", "| Game | Platform | a | b_squash | b_letterbox | c | best |",
            "|---|---|---|---|---|---|---|"]
    for s, (_, p, _, _) in C.SHOOTERS.items():
        if "recon_ratio_%s_a" % s not in m:
            continue
        b = analysis["best_variant"].get(s)
        out.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            s, p, *[cell("recon_ratio_%s_%s" % (s, v)) for v in C.VARIANTS],
            "%s (%s, %s)" % (_f(m["best_ratio_" + s]["value"]), b,
                             band(m["best_ratio_" + s]["value"])) if b else "-"))
    out += ["", "### The harness's resize against cv2 INTER_AREA (Supervisor, 2026-11-30)", "",
            "A is the harness's 84x84 export (Box convolution); a_cv2 is cv2 INTER_AREA of the same "
            "states' native export. Diagnostic only: neither the rules nor the bands use a_cv2.", "",
            "| Game | a | a_cv2 | a / a_cv2 | cv2 maxdiff |", "|---|---|---|---|---|"]
    for g in C.games():
        ka, kc = "recon_ratio_%s_a" % g, "recon_ratio_%s_a_cv2" % g
        if ka in m and kc in m:
            q = m[ka]["value"] / m[kc]["value"] if m[kc]["value"] else float("nan")
            out.append("| %s | %s | %s | %s | %s |" % (g, cell(ka), cell(kc), _f(q),
                                                       m.get("cv2_maxdiff_" + g, {}).get("value", "-")))
    out += ["", "### R4, per-platform band", "", "| Platform | Games | Worst | platform_ratio | "
            "Band | Decides a stage |", "|---|---|---|---|---|---|"]
    for p, r in rules["R4"].items():
        out.append("| %s | %s | %s | %s | **%s** | %s |" % (
            p, ", ".join(r["games"]), r["worst"], _f(r["value"]), r["band"],
            "yes" if r["decides_stage"] else "no (the 16-bit contrast)"))
    out += ["", "### Assault diagnostics (pretraining games)", "",
            "| Game | upstream | upstream_nopool | upstream_bt601 | early (< 256) | late (>= 256) |",
            "|---|---|---|---|---|---|"]
    for g in C.PRETRAIN:
        if "recon_ratio_%s_upstream" % g in m:
            out.append("| %s | %s |" % (g, " | ".join(cell("recon_ratio_%s_%s" % (g, s)) for s in (
                "upstream", "upstream_nopool", "upstream_bt601", "early", "late"))))
    out += ["", "- `recon_ratio_assault_macsmoke` (the mac-smoke's 8 steps; that run gave 1.04): %s"
            % cell("recon_ratio_assault_macsmoke"),
            "- load check: `recon_ratio_noise` %s (> 0.5), `recon_ratio_seaquest_gate` %s (< 0.1)"
            % (cell("recon_ratio_noise"), cell("recon_ratio_seaquest_gate")), ""]
    out += ["### Frames per game", "", "| Game | N | Steps | Episodes (seed: steps) | Terminal "
            "signal | Flat frames | Crop (x, y, w, h) | resize maxdiff |", "|---|---|---|---|---|---|---|---|"]
    for g in C.games():
        if g not in metas:
            continue
        mt = metas[g]
        eps = ", ".join("%s: %d%s" % (e["seed"] if e["seed"] is not None else "attract",
                                      e["length_steps"], "" if e["terminal_frame"] is not None
                                      else " (no end)") for e in mt["episodes"])
        flat = prep["flat_frames"].get(g, 0)
        n = prep["n"].get(g, mt["n"])
        out.append("| %s | %d%s | %s | %s | `%s` | %d%s | %s | %s |" % (
            g, n, " (SHORTFALL)" if "shortfall" in mt else "", "%d-%d" % tuple(prep["steps"][g]),
            eps, mt["terminate"], flat, " (**> 10%, flagged**)" if flat > 0.1 * n else "",
            tuple(prep["crops"][g]), prep["resize_maxdiff"][g]))
    if rules["flags"]:
        out += ["", "### Near a boundary", ""] + ["- " + f for f in rules["flags"]]
    if "peak_rss_gb" in m:
        out += ["", "Peak RSS (process tree, sampled every 2 s): %.2f GiB" % m["peak_rss_gb"]["value"]]
    return "\n".join(out) + "\n"


def tile(frames, cols):
    n, h, w = frames.shape
    rows = (n + cols - 1) // cols
    img = np.zeros((rows * (h + 2), cols * (w + 2)), np.uint8)
    for i, f in enumerate(frames):
        r, c = divmod(i, cols)
        img[r * (h + 2):r * (h + 2) + h, c * (w + 2):c * (w + 2) + w] = f
    return img


def contact_sheet(native, box, path):
    pick = np.linspace(0, len(native) - 1, min(16, len(native))).round().astype(int)
    fr = np.stack([f.copy() for f in native[pick]])
    x, y, w, h = box
    for f in fr:
        cv2.rectangle(f, (x, y), (x + w - 1, y + h - 1), 255, 1)
    cv2.imwrite(path, tile(fr, 4), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def recon_grid(game, run, path):
    rows = []
    for v in C.VARIANTS + ["upstream"]:
        p = os.path.join(run, "recon", "%s_%s.grid.npy" % (game, v))
        if os.path.exists(p):
            g = np.load(p)
            rows += [g[0], g[1]]
    if rows:
        cv2.imwrite(path, np.concatenate([tile(r, len(r)) for r in rows]),
                    [cv2.IMWRITE_PNG_COMPRESSION, 9])


def scatter(recon, path):
    W, H, P = 480, 320, 40
    img = np.full((H, W, 3), 255, np.uint8)
    pts = {}
    for g, col in (("assault", (40, 40, 200)), ("seaquest", (200, 120, 30))):
        it = recon.get(g + "_a")
        if it:
            pts[g] = (np.array(it["frame_variance"]), np.array(
                [np.nan if r is None else r for r in it["frame_ratios"]]), col)
    if not pts:
        return
    xmax = max(float(np.nanmax(v)) for v, _, _ in pts.values()) or 1.0
    ymax = max(float(np.nanmax(r)) for _, r, _ in pts.values()) or 1.0
    cv2.line(img, (P, H - P), (W - 10, H - P), (0, 0, 0), 1)
    cv2.line(img, (P, H - P), (P, 10), (0, 0, 0), 1)
    for g, (v, r, col) in pts.items():
        for xv, yv in zip(v, r):
            if np.isnan(yv):
                continue
            cv2.circle(img, (int(P + xv / xmax * (W - P - 20)), int(H - P - yv / ymax * (H - P - 20))),
                       2, col, -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "frame variance (0 to %.3f)" % xmax, (P + 60, H - 12), font, 0.4, (0, 0, 0), 1)
    cv2.putText(img, "ratio 0-%.2f" % ymax, (2, 20), font, 0.4, (0, 0, 0), 1)
    y = 30
    for g, (_, _, col) in pts.items():
        cv2.putText(img, g, (W - 110, y), font, 0.45, col, 1)
        y += 18
    cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def figures(run, recon, prep, out):
    os.makedirs(out, exist_ok=True)
    for g in C.games():
        p = os.path.join(run, "frames", g + ".npz")
        if os.path.exists(p):
            contact_sheet(np.load(p)["native"], C.CROPS[g], os.path.join(out, "frames-%s.png" % g))
            recon_grid(g, run, os.path.join(out, "recon-%s.png" % g))
    scatter(recon, os.path.join(out, "scatter-assault-seaquest.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--figures", required=True)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    recon = load_recon(os.path.join(a.run, "recon"))
    prep = json.load(open(os.path.join(a.run, "prep.json"), encoding="utf-8"))
    metas = {f[:-5]: json.load(open(os.path.join(a.run, "frames", f), encoding="utf-8"))
             for f in os.listdir(os.path.join(a.run, "frames")) if f.endswith(".json")}
    pk = os.path.join(a.run, "peaks.json")
    peaks = json.load(open(pk, encoding="utf-8")) if os.path.exists(pk) else {}
    analysis = analyse(recon, prep, metas, peaks)
    if a.full:
        t0 = float(os.environ.get("EXP_T0") or time.time())
        doc = results_json(analysis, date=time.strftime("%Y-%m-%d"),
                           wall_clock_s=round(time.time() - t0, 1),
                           env=json.loads(os.environ["EXP_ENV_JSON"]))
    else:
        doc = {"metrics": analysis["metrics"], "partial": True}
    doc_rules = analysis["rules"]
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    with open(os.path.join(os.path.dirname(a.tables), "rules.json"), "w", encoding="utf-8") as f:
        json.dump({"rules": doc_rules, "best_variant": analysis["best_variant"]}, f, indent=1)
    with open(a.tables, "w", encoding="utf-8") as f:
        f.write(tables_md(analysis, prep, metas, not a.full))
    figures(a.run, recon, prep, a.figures)
    print("aggregate: R3 %s; R4 %s; %d metrics; tables %s" % (
        doc_rules["R3"], {p: r["band"] for p, r in doc_rules["R4"].items()},
        len(analysis["metrics"]), a.tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())
