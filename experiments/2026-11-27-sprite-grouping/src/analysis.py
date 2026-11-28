"""The full analysis (plan.md, "Grouping arms", "Scoring", "Success criteria"): every arm on the
labelled frames, the motion_table folds, the label metrics, readouts and decisions."""

import numpy as np

import grouping as G
import metrics as M
from labels import ROLES, FrameGT, validate_frame_label
from roles import majority

ARMS = G.ARMS
THRESH = {"f1": 0.90, "merge": 0.05, "oversplit": 0.10, "best_within": 0.02, "role_acc": 0.90,
          "unseen": 0.10, "hidden": 0.05, "unsprited": 0.05}
SWEEP_GAP = (0, 1, 2, 4)
SWEEP_VEL = (0, 1, 2)
READOUT_STRIDE = 4
N_BOOT = 2000


class LabelledFrame:
    def __init__(self, fl, shard):
        self.gt = FrameGT(fl)
        self.suggestions = fl.get("suggestions") or "before"
        self.shard = shard
        li = self.gt.list_index
        recs = shard.sprites(li)
        vis_ids = np.nonzero((recs["flags"] & G.FLAG_VISIBLE) != 0)[0]
        validate_frame_label(fl, vis_ids.tolist())
        self.ids = vis_ids
        self.sp = recs[vis_ids]
        self.prev1 = G.visible(shard.sprites(li - 1))
        self.prev2 = G.visible(shard.sprites(li - 2))
        b = G.boxes(self.sp)
        self.box = {int(i): tuple(int(v) for v in b[k]) for k, i in enumerate(vis_ids)}
        self.code = {int(i): int(self.sp["code"][k]) for k, i in enumerate(vis_ids)}
        self.screen = shard.screen

    def pred_objects(self, arm, tables=None, gap=G.GAP_PX, vel=G.VEL_PX):
        lab = G.group(arm, self.sp, self.prev1, self.prev2, tables, gap, vel)
        objs = {}
        for k, l in enumerate(lab.tolist()):
            objs.setdefault(l, set()).add(int(self.ids[k]))
        return [objs[l] for l in sorted(objs)]

    def score(self, preds):
        return M.score_frame(self.gt.gt, self.gt.hidden, self.gt.hud_sprites, preds, self.box, self.screen)

    def hidden_only_matches_unmasked(self, preds):
        return M.hidden_only_matches_unmasked(self.gt.gt, self.gt.hidden, self.gt.hud_sprites, preds, self.box, self.screen)

    def failures(self, preds, s):
        """Failing objects by kind (plan R1, "lists the failing objects by kind"): unmatched GT
        objects split into one-sprite and multi-sprite, unmatched predictions split into
        hidden-only (a listed-visible sprite group the user saw nothing of), holding GT sprites
        (wrong grouping or a box spoilt by merging), and the rest (hud mixed with hidden)."""
        pl = [p for p in preds if not (p and p <= self.gt.hud_sprites)]
        gi_m = {gi for gi, _ in s.matches}
        pi_m = {pi for _, pi in s.matches}
        gt_ids = set().union(*self.gt.gt) if self.gt.gt else set()
        k = {"fn_single": 0, "fn_multi": 0, "fp_hidden_only": 0, "fp_with_gt": 0, "fp_other": 0}
        for gi, o in enumerate(self.gt.gt):
            if gi not in gi_m:
                k["fn_multi" if len(o) >= 2 else "fn_single"] += 1
        for pi, p in enumerate(pl):
            if pi in pi_m:
                continue
            if p <= self.gt.hidden:
                k["fp_hidden_only"] += 1
            elif p & gt_ids:
                k["fp_with_gt"] += 1
            else:
                k["fp_other"] += 1
        return k

    def score_oracle_visibility(self, preds):
        """Readout only: the arm's groups with the user-hidden sprites removed, as if a perfect
        visibility filter ran after grouping; separates grouping errors from visibility ones."""
        kept = [p - self.gt.hidden for p in preds]
        return self.score([p for p in kept if p])


def learn_tables(frames):
    pair_obj = {}
    link_cnt = {}
    votes = {}
    for f in frames:
        for o, r in f.gt.objects:
            m = sorted(o)
            seen = set()
            for a in range(len(m)):
                for b in range(a + 1, len(m)):
                    seen.add(G.pair_key(f.code[m[a]], f.code[m[b]]))
            for k in seen:
                pair_obj[k] = pair_obj.get(k, 0) + 1
            for i in o:
                votes.setdefault(f.code[i], []).append(r)
        links = G.motion_links(f.sp, f.prev1, f.prev2)
        ii, jj = np.nonzero(np.triu(links, 1))
        for i, j in zip(ii.tolist(), jj.tolist()):
            k = G.pair_key(int(f.sp["code"][i]), int(f.sp["code"][j]))
            link_cnt[k] = link_cnt.get(k, 0) + 1
    merge = {k for k, c in pair_obj.items() if c >= G.TABLE_MIN}
    split = {k for k, c in link_cnt.items() if c >= G.TABLE_MIN and pair_obj.get(k, 0) == 0}
    code_role = {c: majority(v) for c, v in votes.items()}
    return G.Tables(merge, split, code_role)


def predict_role(obj, f, tables):
    votes = [tables.code_role.get(f.code[i], "unknown") for i in obj]
    c = {r: votes.count(r) for r in set(votes)}
    best = max(c.values())
    for r in list(ROLES) + ["unknown"]:
        if c.get(r) == best:
            return r


def metric(value, n, unit="1", ci=None):
    m = {"value": float(round(value, 6)), "unit": unit, "n": int(n)}
    if ci is not None:
        m["ci"] = {"low": float(round(ci[0], 6)), "high": float(round(ci[1], 6)), "level": 0.95}
    return m


def relabel_f1(primary, repeat):
    def objs(f):
        out = [M.clip_box(M.union_box(f.box[i] for i in o), f.screen) for o in f.gt.gt]
        for (x, y, w, h), r in f.gt.drawn_non_hud:
            out.append(M.clip_box((x, y, x + w, y + h), f.screen))
        return out

    a, b = objs(primary), objs(repeat)
    m = M.match(a, b)
    return len(m), len(b) - len(m), len(a) - len(m)


def relabel_agreement(primary, repeat):
    """Post-hoc readout (review 1): what relabel_object_f1 can't see. Returns counts for
    (matched sprite objects with the same role, matched sprite objects), (sprites with the same
    hidden mark, sprites), (sprites with the same label: hidden in both, or the same role, sprites)."""
    pa = [M.clip_box(M.union_box(primary.box[i] for i in o), primary.screen) for o, _ in primary.gt.objects]
    ra = [M.clip_box(M.union_box(repeat.box[i] for i in o), repeat.screen) for o, _ in repeat.gt.objects]
    m = M.match(pa, ra)
    role_same = sum(1 for i, j in m if primary.gt.objects[i][1] == repeat.gt.objects[j][1])
    ids = sorted(set(primary.gt.sprite_ids) & set(repeat.gt.sprite_ids))
    hid_same = sum(1 for i in ids if (i in primary.gt.hidden) == (i in repeat.gt.hidden))

    def lab(f, i):
        return "hidden" if i in f.gt.hidden else f.gt.sprite_role.get(i)

    lab_same = sum(1 for i in ids if lab(primary, i) == lab(repeat, i))
    return (role_same, len(m)), (hid_same, len(ids)), (lab_same, len(ids))


# Where each readout comes from (results.md splits the readouts table by it; review 1). The
# first matching prefix wins; a readout matching none is an error, so a new one must be placed.
READOUT_ORIGINS = (
    ("planned", "named in plan.md \"Scoring\" or \"The user's labelling\"",
     ("recall_", "sweep_object_f1_", "label_seconds_", "capture_", "role_table_coverage_")),
    ("before", "written before the first full run (adb0e62) but not named in the plan: counts, table sizes, labelling provenance",
     ("gt_objects_", "gt_multi_sprite_objects_", "labelled_visible_sprites_", "table_merge_pairs_", "table_split_pairs_", "label_")),
    ("post_hoc", "added after seeing the first full run's results (post hoc; R1 asked for failures by kind, but fail_* was written only then)",
     ("fail_", "oracle_vis_", "hidden_pure_code_share_", "hidden_top_code_share_", "codes_mixed_visibility_",
      "relabel_role_agreement_", "relabel_hidden_agreement_", "relabel_sprite_agreement_", "relabel_repeats_",
      "legacy_hidden_only_matches_")),
)


def readout_origin(name):
    if name.startswith("object_f1_"):
        # object_f1_<arm>_<g>_<capture>: the plan's per-capture F1
        return "planned"
    for origin, _, prefixes in READOUT_ORIGINS:
        if name.startswith(prefixes):
            return origin
    raise ValueError("readout %s has no origin in analysis.READOUT_ORIGINS" % name)


def analyse(shards_by_id, frames_json, labels, readouts=True, n_boot=N_BOOT, log=print):
    games = sorted({s["game"] for s in frames_json["shards"]})
    kind = {s["source_id"]: s["capture"] for s in frames_json["shards"]}
    game_of = {s["source_id"]: s["game"] for s in frames_json["shards"]}
    prim, reps = [], []
    for fl in labels["frames"]:
        if fl.get("practice"):
            continue
        lf = LabelledFrame(fl, shards_by_id[fl["capture"]])
        (reps if fl.get("repeat") else prim).append(lf)
    want = {(d["capture"], d["list_index"]) for d in frames_json["frames"]}
    got = {(f.gt.capture, f.gt.list_index) for f in prim}
    if want != got:
        raise SystemExit("labels.json's frames differ from frames.json's (%d vs %d)" % (len(got), len(want)))
    out = {}
    read = {}
    dec = {}
    for g in games:
        fr = [f for f in prim if game_of[f.gt.capture] == g]
        caps = sorted({f.gt.capture for f in fr}, key=lambda c: kind[c])
        per_arm = {}
        per_arm_preds = {a: {} for a in ARMS}
        for arm in ("singleton", "spatial", "motion"):
            per_arm[arm] = []
            for f in fr:
                pr = f.pred_objects(arm)
                per_arm_preds[arm][id(f)] = pr
                per_arm[arm].append((f, f.score(pr)))
        # motion_table: 2 folds by capture
        mt = []
        role_hits = role_n = 0
        unseen = unseen_n = 0
        for test in caps:
            train = [f for f in fr if f.gt.capture != test]
            tables = learn_tables(train)
            train_codes = {f.code[i] for f in train for i in f.ids.tolist()}
            for f in fr:
                if f.gt.capture != test:
                    continue
                preds = f.pred_objects("motion_table", tables)
                per_arm_preds["motion_table"][id(f)] = preds
                s = f.score(preds)
                mt.append((f, s))
                gb = [f.gt.gt[k] for k in range(len(f.gt.gt))]
                pl = [p for p in preds if not (p and p <= f.gt.hud_sprites)]
                for gi, pi in s.matches:
                    role_n += 1
                    role_hits += int(predict_role(pl[pi], f, tables) == f.gt.gt_roles[gi])
                for o in gb:
                    for i in o:
                        unseen_n += 1
                        unseen += int(f.code[i] not in train_codes)
            read["table_merge_pairs_%s_%s" % (g, kind[test])] = metric(len(tables.merge_pairs), len(train), unit="pairs")
            read["table_split_pairs_%s_%s" % (g, kind[test])] = metric(len(tables.split_pairs), len(train), unit="pairs")
        per_arm["motion_table"] = mt
        for arm in ARMS:
            sc = [s for _, s in per_arm[arm]]
            p = M.pooled(sc)
            ci = M.bootstrap_f1(sc, n_boot=n_boot, seed=0)
            out["object_f1_%s_%s" % (arm, g)] = metric(p["object_f1"], len(sc), ci=ci)
            out["oversplit_rate_%s_%s" % (arm, g)] = metric(
                p["oversplit_rate"], p["gt_multi"],
                ci=M.bootstrap_rate([s.oversplit for s in sc], [s.gt_multi for s in sc], n_boot=n_boot, seed=0))
            out["merge_rate_%s_%s" % (arm, g)] = metric(
                p["merge_rate"], p["pred_with_gt"],
                ci=M.bootstrap_rate([s.merged for s in sc], [s.pred_with_gt for s in sc], n_boot=n_boot, seed=0))
            # readouts: failing objects by kind, F1 with oracle visibility (post hoc, see results.md)
            fk = {}
            for f, s_ in per_arm[arm]:
                pr = per_arm_preds[arm][id(f)]
                for kk, vv in f.failures(pr, s_).items():
                    fk[kk] = fk.get(kk, 0) + vv
            for kk, vv in sorted(fk.items()):
                read["fail_%s_%s_%s" % (arm, g, kk)] = metric(vv, len(sc), unit="objects")
            leg = sum(f.hidden_only_matches_unmasked(per_arm_preds[arm][id(f)]) for f, _ in per_arm[arm])
            read["legacy_hidden_only_matches_%s_%s" % (arm, g)] = metric(leg, len(sc), unit="objects")
            so = [f.score_oracle_visibility(per_arm_preds[arm][id(f)]) for f, _ in per_arm[arm]]
            po = M.pooled(so)
            read["oracle_vis_object_f1_%s_%s" % (arm, g)] = metric(po["object_f1"], len(so), ci=M.bootstrap_f1(so, n_boot=n_boot, seed=0))
            read["oracle_vis_merge_rate_%s_%s" % (arm, g)] = metric(po["merge_rate"], po["pred_with_gt"])
            read["oracle_vis_oversplit_rate_%s_%s" % (arm, g)] = metric(po["oversplit_rate"], po["gt_multi"])
            # readouts: per capture F1, per-role recall
            for c in caps:
                scc = [s for f, s in per_arm[arm] if f.gt.capture == c]
                read["object_f1_%s_%s_%s" % (arm, g, kind[c])] = metric(M.pooled(scc)["object_f1"], len(scc))
            for r in ROLES:
                if r == "hud":
                    continue
                n_r = hit_r = 0
                for f, s in per_arm[arm]:
                    matched = {gi for gi, _ in s.matches}
                    for gi, rr in enumerate(f.gt.gt_roles):
                        if rr == r:
                            n_r += 1
                            hit_r += int(gi in matched)
                if n_r:
                    read["recall_%s_%s_%s" % (arm, g, r)] = metric(hit_r / n_r, n_r)
        out["role_acc_motion_table_%s" % g] = metric(role_hits / role_n if role_n else 0.0, role_n)
        out["unseen_code_rate_%s" % g] = metric(unseen / unseen_n if unseen_n else 0.0, unseen_n)
        n_vis = sum(len(f.ids) for f in fr)
        n_hid = sum(len(f.gt.hidden) for f in fr)
        out["hidden_rate_%s" % g] = metric(n_hid / n_vis if n_vis else 0.0, n_vis,
                                          ci=M.bootstrap_rate([len(f.gt.hidden) for f in fr], [len(f.ids) for f in fr], n_boot=n_boot, seed=0))
        n_obj = sum(len(f.gt.gt) + len(f.gt.drawn_non_hud) for f in fr)
        n_un = sum(len(f.gt.drawn_non_hud) for f in fr)
        out["unsprited_object_rate_%s" % g] = metric(n_un / n_obj if n_obj else 0.0, n_obj,
                                                    ci=M.bootstrap_rate([len(f.gt.drawn_non_hud) for f in fr], [len(f.gt.gt) + len(f.gt.drawn_non_hud) for f in fr], n_boot=n_boot, seed=0))
        # readouts: how code-specific the user's hidden marks are (a per-code visibility table's
        # ceiling): hidden sprites whose code is hidden in every labelled occurrence, and the
        # share held by the single most-hidden code
        cc = {}
        for f in fr:
            for i in f.ids.tolist():
                c = cc.setdefault(f.code[i], [0, 0])
                c[int(i in f.gt.hidden)] += 1
        pure = sum(h for v_, h in cc.values() if v_ == 0)
        top = max((h for _, h in cc.values()), default=0)
        read["hidden_pure_code_share_%s" % g] = metric(pure / n_hid if n_hid else 0.0, n_hid)
        read["hidden_top_code_share_%s" % g] = metric(top / n_hid if n_hid else 0.0, n_hid)
        read["codes_mixed_visibility_%s" % g] = metric(sum(1 for v_, h in cc.values() if v_ and h), len(cc), unit="codes")
        # sensitivity sweep of motion (readout)
        for gap in SWEEP_GAP:
            for vel in SWEEP_VEL:
                sc = [f.score(f.pred_objects("motion", gap=gap, vel=vel)) for f in fr]
                read["sweep_object_f1_motion_%s_gap%d_vel%d" % (g, gap, vel)] = metric(M.pooled(sc)["object_f1"], len(sc))
        read["gt_objects_%s" % g] = metric(sum(len(f.gt.gt) for f in fr), len(fr), unit="objects")
        read["gt_multi_sprite_objects_%s" % g] = metric(sum(1 for f in fr for o in f.gt.gt if len(o) >= 2), len(fr), unit="objects")
        read["labelled_visible_sprites_%s" % g] = metric(n_vis, len(fr), unit="sprites")
    # relabel agreement
    by_key = {(f.gt.capture, f.gt.list_index): f for f in prim}
    tp = fp = fn = 0
    for r in reps:
        a, b, c = relabel_f1(by_key[(r.gt.capture, r.gt.list_index)], r)
        tp, fp, fn = tp + a, fp + b, fn + c
    out["relabel_object_f1"] = metric(M.f1_of(tp, fp, fn), len(reps))
    # post-hoc relabel readouts (review 1): role and hidden-mark agreement, split by whether the
    # primary labelling had role suggestions on
    agg = {}
    for r in reps:
        p = by_key[(r.gt.capture, r.gt.list_index)]
        for state in ("all", p.suggestions):
            a = agg.setdefault(state, [[0, 0], [0, 0], [0, 0], 0])
            for k, (num, den) in enumerate(relabel_agreement(p, r)):
                a[k][0] += num
                a[k][1] += den
            a[3] += 1
    for state, (ro, hi, la, nf) in sorted(agg.items()):
        read["relabel_role_agreement_%s" % state] = metric(ro[0] / ro[1] if ro[1] else 0.0, ro[1])
        read["relabel_hidden_agreement_%s" % state] = metric(hi[0] / hi[1] if hi[1] else 0.0, hi[1])
        read["relabel_sprite_agreement_%s" % state] = metric(la[0] / la[1] if la[1] else 0.0, la[1])
        read["relabel_repeats_%s" % state] = metric(nf, nf, unit="frames")
    # labelling time
    secs = [float(fl.get("seconds", 0.0)) for fl in labels["frames"]]
    read["label_seconds_median"] = metric(float(np.median(secs)) if secs else 0.0, len(secs), unit="s")
    read["label_seconds_total"] = metric(float(np.sum(secs)), len(secs), unit="s")
    read.update(labelling_readouts(labels, game_of))
    if readouts:
        for sid, sh in sorted(shards_by_id.items()):
            read.update(capture_readouts(sh, "%s_%s" % (sh.game_id, kind[sid])))
    dec = decide(out, games)
    return out, read, dec


def labelling_readouts(labels, game_of):
    """How the labels were made (results.md, "Deviations"): role suggestions, added mid-labelling,
    and the force save. A sprite offered a suggestion counts as accepted unchanged when its final
    role equals the suggestion (accepted with A, or the same role key), and as changed otherwise
    (another role, or marked hidden)."""
    fr = labels["frames"]
    on = [k for k, f in enumerate(fr) if f.get("suggestions") == "on"]
    offered = unchanged = accepted_a = 0
    for f in fr:
        role_of = {o["id"]: o["role"] for o in f["objects"]}
        for s in f["sprites"]:
            if s.get("suggested") is None:
                continue
            offered += 1
            fin = None if s.get("hidden") else role_of.get(s.get("object"))
            unchanged += int(fin == s["suggested"])
            accepted_a += int(s.get("role_source") == "suggested")
    n_on = sum(1 for f in fr if f.get("suggestions") == "on")
    n_sp_on = sum(len(f["sprites"]) for f in fr if f.get("suggestions") == "on")
    out = {
        "label_first_suggestion_order_position": metric(on[0] if on else -1, len(fr), unit="position"),
        "label_frames_with_suggestions": metric(n_on, len(fr), unit="frames"),
        "label_suggestions_offered": metric(offered, n_sp_on, unit="sprites"),
        "label_suggestions_unchanged_share": metric(unchanged / offered if offered else 0.0, offered),
        "label_suggestions_accepted_with_a_share": metric(accepted_a / offered if offered else 0.0, offered),
    }
    for g in sorted(set(game_of.values())):
        gf = [f for f in fr if game_of[f["capture"]] == g and not f.get("practice")]
        hid = sum(1 for f in gf for s in f["sprites"] if s.get("hidden"))
        forced = sum(1 for f in gf for s in f["sprites"] if s.get("hidden") and s.get("forced"))
        out["label_forced_hidden_%s" % g] = metric(forced, hid, unit="sprites")
        out["label_forced_hidden_share_%s" % g] = metric(forced / hid if hid else 0.0, hid)
    return out


def capture_readouts(sh, tag, stride=READOUT_STRIDE):
    n_rec = np.diff(sh.sprite_offsets)
    vis_tot = obj_tot = flick = sp_tot = 0
    n = 0
    for li in range(2, sh.n_lists - 1, stride):
        if n_rec[li] >= 1000:
            continue
        sp = G.visible(sh.sprites(li))
        p1, p2 = G.visible(sh.sprites(li - 1)), G.visible(sh.sprites(li - 2))
        nx = G.visible(sh.sprites(li + 1))
        n += 1
        vis_tot += len(sp)
        if len(sp):
            obj_tot += int(G.group("motion", sp, p1, p2).max()) + 1
            _, kp, _ = G.displacement(sp, p1)
            _, kn, _ = G.displacement(sp, nx)
            flick += int(np.count_nonzero(~kp & ~kn))
            sp_tot += len(sp)
    return {
        "capture_mean_visible_%s" % tag: metric(vis_tot / n if n else 0.0, n, unit="sprites"),
        "capture_mean_motion_objects_%s" % tag: metric(obj_tot / n if n else 0.0, n, unit="objects"),
        "capture_flicker_share_%s" % tag: metric(flick / sp_tot if sp_tot else 0.0, sp_tot),
    }


def _flips_and(conds, noise):
    """An all-of decision ([(value, threshold, holds)]) is marginal when noise could flip it: when
    it holds, any condition within noise of its threshold; when it fails, every failing one."""
    if all(h for _, _, h in conds):
        return any(abs(x - t) <= noise for x, t, _ in conds)
    return all(abs(x - t) <= noise for x, t, h in conds if not h)


def decide(out, games):
    v = lambda k: out[k]["value"]  # noqa: E731
    noise = 1 - v("relabel_object_f1")
    d = {"noise_margin": noise, "games": {}}
    for g in games:
        arms = {}
        for arm in ARMS:
            f1, mr, osr = v("object_f1_%s_%s" % (arm, g)), v("merge_rate_%s_%s" % (arm, g)), v("oversplit_rate_%s_%s" % (arm, g))
            passes = f1 >= THRESH["f1"] and mr <= THRESH["merge"] and osr <= THRESH["oversplit"]
            marg = _flips_and([(f1, THRESH["f1"], f1 >= THRESH["f1"]), (mr, THRESH["merge"], mr <= THRESH["merge"]),
                               (osr, THRESH["oversplit"], osr <= THRESH["oversplit"])], noise)
            arms[arm] = {"passes": passes, "marginal": bool(marg), "f1": f1, "merge": mr, "oversplit": osr}
        best = max(a["f1"] for a in arms.values())
        rule = None
        for arm in ARMS:
            if arms[arm]["passes"] and arms[arm]["f1"] >= best - THRESH["best_within"]:
                rule = arm
                break
        ra, uc = v("role_acc_motion_table_%s" % g), v("unseen_code_rate_%s" % g)
        r2 = ra >= THRESH["role_acc"] and uc <= THRESH["unseen"]
        r2m = _flips_and([(ra, THRESH["role_acc"], ra >= THRESH["role_acc"]), (uc, THRESH["unseen"], uc <= THRESH["unseen"])], noise)
        hr, ur = v("hidden_rate_%s" % g), v("unsprited_object_rate_%s" % g)
        r3 = hr >= THRESH["hidden"] or ur >= THRESH["unsprited"]
        # R3 fires when either holds, so "no filter needed" is an all-of decision over the negations
        r3m = _flips_and([(hr, THRESH["hidden"], hr < THRESH["hidden"]), (ur, THRESH["unsprited"], ur < THRESH["unsprited"])], noise)
        # marginal: the chosen arm, or a simpler arm that failed, is within the noise margin
        upto = ARMS if rule is None else ARMS[: ARMS.index(rule) + 1]
        r1m = any(arms[a]["marginal"] for a in upto)
        d["games"][g] = {"arms": arms, "R1_rule": rule, "R1_marginal": bool(r1m),
                         "R2_role_tables": r2, "R2_marginal": bool(r2m), "R3_visibility_filter_needed": r3, "R3_marginal": bool(r3m)}
    rules = {d["games"][g]["R1_rule"] for g in games}
    only = next(iter(rules)) if len(rules) == 1 else None
    d["per_hardware_rule"] = only if only in ("singleton", "spatial", "motion") else None
    return d
