"""Probe, kNN and prototype metrics for one feature set, with an episode bootstrap.

Bootstrap (plan): 1000 resamples of the test episodes, stratified by game, probes not refitted;
kNN predictions are computed once and their queries resampled by episode; prototypes resample
all episodes of each game. The same resample indices are used for every metric and feature set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from metrics import (confusion, f1_from_confusion, knn_predict, percentile_ci, proto_metrics,
                     standardise_pooled)
from probe import fit_cv

K_NN = 10


@dataclass
class Meta:
    game: np.ndarray   # (N,) game index
    ep: np.ndarray     # (N,) episode index within the game
    y: np.ndarray      # (N,) shared 6-class label
    test: np.ndarray   # (N,) bool, test episode
    n_games: int
    game_names: list


@dataclass
class Resamples:
    test: list   # per game: (B, n_test_eps) episode ids
    all: list    # per game: (B, n_eps) episode ids
    n: int


def make_resamples(meta: Meta, n_boot: int, seed: int = 0) -> Resamples:
    rng = np.random.default_rng(seed)
    test, alls = [], []
    for g in range(meta.n_games):
        m = meta.game == g
        te = np.unique(meta.ep[m & meta.test])
        al = np.unique(meta.ep[m])
        test.append(te[rng.integers(0, len(te), (n_boot, len(te)))])
        alls.append(al[rng.integers(0, len(al), (n_boot, len(al)))])
    return Resamples(test, alls, n_boot)


@dataclass
class Metric:
    value: float
    n: int
    boot: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def ci(self):
        return None if self.boot is None else percentile_ci(self.boot)


def _ep_confusions(game: np.ndarray, ep: np.ndarray, y: np.ndarray, pred: np.ndarray, g: int, eps: np.ndarray,
                   n_classes: int) -> dict:
    out = {}
    for e in eps:
        m = (game == g) & (ep == e)
        out[int(e)] = confusion(y[m], pred[m], n_classes)
    return out


def _boot_f1(confs: dict, rs: np.ndarray) -> np.ndarray:
    """confs: episode -> (K, K); rs: (B, n) episode ids -> (B,) macro-F1."""
    keys = sorted(confs)
    stack = np.stack([confs[k] for k in keys])
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.vectorize(pos.__getitem__)(rs)
    return f1_from_confusion(stack[idx].sum(1))


def _point_f1(confs: dict) -> float:
    return float(f1_from_confusion(sum(confs.values())))


class FeatureAnalysis:
    def __init__(self, X: torch.Tensor, meta: Meta, rs: Resamples, log=print):
        self.X, self.meta, self.rs, self.log = X, meta, rs, log
        self.dev = X.device

    def _mask(self, m: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(m).to(self.dev)

    def _train(self, games: list, labels: np.ndarray, n_classes: int, shuffle_seed: int | None = None):
        mt = self.meta
        m = np.isin(mt.game, games) & ~mt.test
        y = labels[m]
        if shuffle_seed is not None:
            y = np.random.default_rng(shuffle_seed).permutation(y)
        groups = mt.game[m] * 1000 + mt.ep[m]
        probe, info = fit_cv(self.X[self._mask(m)], torch.from_numpy(y).to(self.dev), groups, n_classes)
        return probe, info

    def _test_confs(self, probe, g: int, labels: np.ndarray, n_classes: int) -> dict:
        mt = self.meta
        m = (mt.game == g) & mt.test
        pred = np.full(len(mt.y), -1)
        pred[m] = probe.predict(self.X[self._mask(m)]).cpu().numpy()
        eps = np.unique(mt.ep[m])
        return _ep_confusions(mt.game, mt.ep, labels, pred, g, eps, n_classes)

    def probe_metrics(self, labels: np.ndarray, n_classes: int, f1name: str, suffix: str, logo: bool = False,
                      shuffled: bool = False) -> dict:
        """within_<f1name>_<suffix>, xgame_<f1name>_<suffix> (and ..._to_<last game>), the per-pair table;
        optionally logo_<f1name>_<suffix> and within_<f1name>_<suffix>_shuffled."""
        tag = f"{f1name}_{suffix}"
        mt, rs, G = self.meta, self.rs, self.meta.n_games
        out = {}
        probes, lams = {}, {}
        for a in range(G):
            probes[a], info = self._train([a], labels, n_classes)
            lams[mt.game_names[a]] = info["lam"]
        confs = {(a, b): self._test_confs(probes[a], b, labels, n_classes) for a in range(G) for b in range(G)}
        pair_f1 = {(a, b): _point_f1(c) for (a, b), c in confs.items()}
        boot = {(a, b): _boot_f1(c, rs.test[b]) for (a, b), c in confs.items()}
        n_test = int(mt.test.sum())
        within = [(a, a) for a in range(G)]
        cross = [(a, b) for a in range(G) for b in range(G) if a != b]
        to_last = [(a, G - 1) for a in range(G - 1)]
        for name, pairs in ((f"within_{tag}", within), (f"xgame_{tag}", cross),
                            (f"xgame_{tag}_to_{mt.game_names[-1].lower()}", to_last)):
            out[name] = Metric(float(np.mean([pair_f1[p] for p in pairs])), n_test,
                                         np.mean([boot[p] for p in pairs], axis=0))
        out[f"pairs_{tag}"] = {f"{mt.game_names[a]}->{mt.game_names[b]}": pair_f1[(a, b)] for (a, b) in pair_f1}
        out[f"lambda_{tag}"] = lams
        if logo:
            vals, boots = [], []
            for h in range(G):
                p, _ = self._train([g for g in range(G) if g != h], labels, n_classes)
                c = self._test_confs(p, h, labels, n_classes)
                vals.append(_point_f1(c))
                boots.append(_boot_f1(c, rs.test[h]))
            out[f"logo_{tag}"] = Metric(float(np.mean(vals)), n_test, np.mean(boots, axis=0))
        if shuffled:
            vals, boots = [], []
            for a in range(G):
                p, _ = self._train([a], labels, n_classes, shuffle_seed=0)
                c = self._test_confs(p, a, labels, n_classes)
                vals.append(_point_f1(c))
                boots.append(_boot_f1(c, rs.test[a]))
            out[f"within_{tag}_shuffled"] = Metric(float(np.mean(vals)), n_test, np.mean(boots, axis=0))
        return out

    def knn_metrics(self, suffix: str, n_classes: int) -> dict:
        mt, rs, G = self.meta, self.rs, self.meta.n_games
        tm = mt.test
        Xt = standardise_pooled(self.X[self._mask(tm)])
        game_t, ep_t, y_t = mt.game[tm], mt.ep[tm], mt.y[tm]
        out = {}
        # action, cross-game: queries from game g, references from the other games
        accs, boots = [], []
        for g in range(G):
            q = game_t == g
            pred = knn_predict(Xt[self._mask(q)], Xt[self._mask(~q)], y_t[~q], K_NN, n_classes)
            ok = pred == y_t[q]
            accs.append(ok.mean())
            boots.append(self._boot_acc(ok, ep_t[q], rs.test[g]))
        out[f"knn_xgame_action_acc_{suffix}"] = Metric(float(np.mean(accs)), int(tm.sum()), np.mean(boots, axis=0))
        # game identity, leave-one-out over the pooled test set
        pred = knn_predict(Xt, Xt, game_t, K_NN, G, exclude_self=True)
        ok = pred == game_t
        accs, boots = [], []
        for g in range(G):
            q = game_t == g
            accs.append(ok[q].mean())
            boots.append(self._boot_acc(ok[q], ep_t[q], rs.test[g]))
        out[f"knn_game_acc_{suffix}"] = Metric(float(np.mean(accs)), int(tm.sum()), np.mean(boots, axis=0))
        return out

    @staticmethod
    def _boot_acc(ok: np.ndarray, eps: np.ndarray, rs: np.ndarray) -> np.ndarray:
        keys = np.unique(eps)
        corr = np.array([ok[eps == k].sum() for k in keys], np.float64)
        tot = np.array([(eps == k).sum() for k in keys], np.float64)
        pos = {k: i for i, k in enumerate(keys)}
        idx = np.vectorize(pos.__getitem__)(rs)
        return corr[idx].sum(1) / tot[idx].sum(1)

    def prototypes(self, n_classes: int) -> tuple[np.ndarray, dict]:
        """Prototype = mean feature per (game, action) over all episodes; plus per-episode sums for the bootstrap."""
        mt, G = self.meta, self.meta.n_games
        Xn = self.X.double().cpu().numpy()
        d = Xn.shape[1]
        sums, cnts = {}, {}
        P = np.zeros((G, n_classes, d))
        for g in range(G):
            for e in np.unique(mt.ep[mt.game == g]):
                m = (mt.game == g) & (mt.ep == e)
                s = np.zeros((n_classes, d))
                c = np.zeros(n_classes)
                np.add.at(s, mt.y[m], Xn[m])
                np.add.at(c, mt.y[m], 1)
                sums[(g, int(e))], cnts[(g, int(e))] = s, c
            S = sum(sums[(g, int(e))] for e in np.unique(mt.ep[mt.game == g]))
            C = sum(cnts[(g, int(e))] for e in np.unique(mt.ep[mt.game == g]))
            P[g] = S / np.maximum(C, 1)[:, None]
        return P, {"sums": sums, "cnts": cnts}

    def proto_metrics(self, suffix: str, n_classes: int) -> tuple[dict, np.ndarray]:
        mt, rs, G = self.meta, self.rs, self.meta.n_games
        P, parts = self.prototypes(n_classes)
        pm = proto_metrics(P)
        pc = proto_metrics(P - P.mean(1, keepdims=True))
        boots = {k: [] for k in ("offdiag_cos", "diag_cos", "match_acc", "c_offdiag_cos", "c_diag_cos", "c_match_acc")}
        for b in range(rs.n):
            Pb = np.zeros_like(P)
            for g in range(G):
                eps = rs.all[g][b]
                S = sum(parts["sums"][(g, int(e))] for e in eps)
                C = sum(parts["cnts"][(g, int(e))] for e in eps)
                Pb[g] = S / np.maximum(C, 1)[:, None]
            m1 = proto_metrics(Pb)
            m2 = proto_metrics(Pb - Pb.mean(1, keepdims=True))
            for k in ("offdiag_cos", "diag_cos", "match_acc"):
                boots[k].append(m1[k])
                boots["c_" + k].append(m2[k])
        n_items = pm["n_items"]
        out = {
            f"proto_offdiag_cos_{suffix}": Metric(pm["offdiag_cos"], n_items, np.array(boots["offdiag_cos"])),
            f"proto_diag_cos_{suffix}": Metric(pm["diag_cos"], n_items, np.array(boots["diag_cos"])),
            f"proto_match_acc_{suffix}": Metric(pm["match_acc"], n_items, np.array(boots["match_acc"])),
            f"proto_centred_offdiag_cos_{suffix}": Metric(pc["offdiag_cos"], n_items, np.array(boots["c_offdiag_cos"])),
            f"proto_centred_diag_cos_{suffix}": Metric(pc["diag_cos"], n_items, np.array(boots["c_diag_cos"])),
            f"proto_centred_match_acc_{suffix}": Metric(pc["match_acc"], n_items, np.array(boots["c_match_acc"])),
        }
        return out, P
