"""results.md and figures, generated from results.json values (no hand-copied numbers)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Reference categorical palette (dataviz skill, light surface), in fixed order.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FEATURE_SETS = [("adaworld", "AdaWorld z_mu"), ("adaworld_crop", "AdaWorld z_mu (centre crop)"),
                ("wanvae", "Wan2.1 VAE diff"), ("pixdiff", "Pixel diff")]
ACTION_NAMES = ["NOOP", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
CRITERION_METRICS = ["within_f1_adaworld", "xgame_f1_adaworld", "knn_xgame_action_acc_adaworld",
                     "proto_offdiag_cos_adaworld", "proto_match_acc_adaworld"]


def fmt(v: float) -> str:
    return f"{v:.4f}" if abs(v) < 1000 else f"{v:.1f}"


def _metric_key(feature: str, base: str) -> str:
    if feature == "adaworld_crop":
        return f"{base}_adaworld_crop"
    return f"{base}_{feature}"


def write_markdown(path: Path, r: dict, tolerances: list[str], checks: dict) -> None:
    m = r["metrics"]
    short = r["commits"][0]["sha"][:7]
    lines = [
        "# Do the released AdaWorld latent actions encode shmup actions within a game and transfer across shmups?: results",
        "",
        f"Experiment `{r['experiment']}`, run on {r['date']} at research `{short}` (code id `inputs.src` "
        f"`{r['inputs']['src'][:7]}`){', exploratory' if r['exploratory'] else ''}. Plan:",
        "[plan.md](plan.md). Machine-readable results: [results.json](results.json).",
        "",
        "## Verdicts",
        "",
        "| Claim | Verdict | Evidence |",
        "|---|---|---|",
    ]
    for c, v in r["verdicts"].items():
        lines.append(f"| {c} | {v['verdict']} | {v['evidence']} |")
    lines += ["", "## Metrics", "",
              "Criterion metrics first, then the comparison across feature sets (rows: feature set; "
              "every value is in `results.json`), then all metrics.", "",
              "| Metric | Value | Unit | n | CI |", "|---|---|---|---|---|"]

    def row(k):
        e = m[k]
        ci = f"[{fmt(e['ci']['low'])}, {fmt(e['ci']['high'])}] at {e['ci']['level']}" if "ci" in e else ""
        return f"| {k} | {fmt(e['value'])} | {e['unit']} | {e['n']} | {ci} |"

    lines += [row(k) for k in CRITERION_METRICS if k in m]
    bases = ["within_f1", "xgame_f1", "logo_f1", "within_move_f1", "xgame_move_f1", "within_fire_f1",
             "xgame_fire_f1", "knn_xgame_action_acc", "knn_game_acc", "within_f1_{}_shuffled"]
    lines += ["", "| Feature set | " + " | ".join(b.replace("_{}", "") for b in bases) + " |",
              "|---" * (len(bases) + 1) + "|"]
    for feat, label in FEATURE_SETS:
        cells = []
        for b in bases:
            k = b.format(feat) if "{}" in b else _metric_key(feat, b)
            cells.append(fmt(m[k]["value"]) if k in m else "")
        if any(cells):
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "<details><summary>All metrics</summary>", "", "| Metric | Value | Unit | n | CI |",
              "|---|---|---|---|---|"]
    lines += [row(k) for k in sorted(m)]
    lines += ["", "</details>", "", "Per-pair cross-game macro-F1 (train -> test) for AdaWorld:", "",
              "| Pair | macro-F1 |", "|---|---|"]
    for pair, v in r["details"]["pairs"].get("f1_adaworld", {}).items():
        lines.append(f"| {pair} | {fmt(v)} |")
    lines += ["", "## Checks", ""]
    for name, c in checks.items():
        lines.append(f"- src/checks/{name}.py ({c['kind']}): {c['what']}; {c['outcome']}")
    lines += ["", "## Deviations from the plan", "",
              "- Tier 1: the load sanity gate follows plan.md amendment 1 (approved by the user): replacing every "
              "latent with 5 * sd(z_mu) must cost more than 1 dB PSNR (`lam_sd5_replace_psnr_cost`); the "
              "original shuffle gate (`lam_recon_psnr_gain` > 0) failed at 7f22c4e and is now informational, "
              "as is `lam_sd5_add_psnr_cost`. The ALE episodes were played on the Mac by `run.sh --generate` "
              "with the one shared ale-py 0.12.1 install (its wheel ships the ROMs, so it is in no venv here) and "
              "read back from `.npz` files on TheaterPC (SHA-256 in `details.frames`); episodes, seeds and settings are "
              "the plan's. The correctness check `adaworld_port` also compares `z_mu` computed in split batches "
              "(equal within 1e-5, float summation order), beyond the plan's single-batch exact comparison.",
              "- Tier 2 (only if run): episode seeds are s = 1000 * (10 + g) + e instead of 1000 * g + e, so they "
              "never coincide with tier 1's seeds.", "", "## Figures", "",
              "- ![Within-game and cross-game macro-F1 per feature set, 95% bootstrap intervals](figures/f1_by_feature.png)",
              "- ![Cosine similarity of AdaWorld per-(game, action) prototypes](figures/proto_cos_adaworld.png)",
              "- ![PCA of AdaWorld test latents, colour = action, marker = game](figures/pca_adaworld.png)",
              "", "## Reproduce", "", "```sh", f"experiments/{r['experiment']}/run.sh", "```", "",
              f"Expected wall clock: this run took {r['wall_clock_s'] / 60:.0f} min on "
              f"{r['env']['gpu'] or r['env']['os']}, after the venv build and the first download of the weights "
              "(about 2.4 GB into `HF_HOME`). On TheaterPC run it under Git Bash with `UV`, `PYTHON_BASE`, "
              "`UV_CACHE_DIR` and `HF_HOME` set as in plan.md \"Compute\".", "",
              "Tolerances from plan.md's success criteria:", ""]
    lines += [f"- {t}" for t in tolerances]
    lines += ["", "A rerun reproduces when every criterion's verdict is unchanged and each toleranced metric is "
              "within its tolerance.", "", "## Notes", "", "- NOTES", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def figures(figdir: Path, r: dict, P: np.ndarray | None, Z: np.ndarray, meta) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": INK2, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    m = r["metrics"]

    # 1. within / cross-game macro-F1 per feature set
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=110)
    feats = [(f, l) for f, l in FEATURE_SETS if _metric_key(f, "within_f1") in m]
    x = np.arange(len(feats))
    w = 0.36
    for j, (base, label) in enumerate((("within_f1", "within game"), ("xgame_f1", "cross game"))):
        vals = [m[_metric_key(f, base)]["value"] for f, _ in feats]
        lo = [m[_metric_key(f, base)]["value"] - m[_metric_key(f, base)]["ci"]["low"] for f, _ in feats]
        hi = [m[_metric_key(f, base)]["ci"]["high"] - m[_metric_key(f, base)]["value"] for f, _ in feats]
        ax.bar(x + (j - 0.5) * w, vals, w - 0.03, color=SERIES[j], label=label, yerr=[lo, hi],
               error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.axhline(1 / 6, color=INK2, lw=1, ls="--")
    ax.text(len(feats) - 0.5, 1 / 6 + 0.01, "chance", color=INK2, ha="right", va="bottom", fontsize=8)
    ax.set_xticks(x, [l for _, l in feats], fontsize=8)
    ax.set_ylabel("macro-F1 (6 actions)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#e5e4e0", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(figdir / "f1_by_feature.png")
    plt.close(fig)

    games = r["provenance"]["games"]
    # 2. prototype cosine matrix
    if P is not None:
        from metrics import cos_blocks
        C = cos_blocks(P)
        n = C.shape[0]
        fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=110)
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        A = P.shape[1]
        for k in range(1, len(games)):
            ax.axhline(k * A - 0.5, color=INK, lw=1)
            ax.axvline(k * A - 0.5, color=INK, lw=1)
        ticks = [f"{g[:6]}:{a}" for g in games for a in ACTION_NAMES[:A]]
        ax.set_xticks(range(n), ticks, rotation=90, fontsize=6)
        ax.set_yticks(range(n), ticks, fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="cosine")
        ax.set_title("AdaWorld prototype cosine (raw)", fontsize=9)
        fig.tight_layout()
        fig.savefig(figdir / "proto_cos_adaworld.png")
        plt.close(fig)

    # 3. PCA of test latents
    t = meta.test
    Zt = Z[t] - Z[t].mean(0)
    _, _, Vt = np.linalg.svd(Zt, full_matrices=False)
    Y = Zt @ Vt[:2].T
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=110)
    markers = ["o", "s", "^", "D"]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Y))[:4000]
    for gi, g in enumerate(games):
        for a in range(6):
            sel = idx[(meta.game[t][idx] == gi) & (meta.y[t][idx] == a)]
            ax.scatter(Y[sel, 0], Y[sel, 1], s=9, marker=markers[gi % 4], color=SERIES[a], alpha=0.6,
                       linewidths=0, label=ACTION_NAMES[a] if gi == 0 else None)
    for gi, g in enumerate(games):
        ax.scatter([], [], marker=markers[gi % 4], color=INK2, s=12, label=g)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="best", markerscale=1.5)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("AdaWorld z_mu, test transitions", fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir / "pca_adaworld.png")
    plt.close(fig)
