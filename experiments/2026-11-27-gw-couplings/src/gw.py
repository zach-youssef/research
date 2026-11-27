"""Exact GW couplings (POT, conditional gradient) and the role-pairing metrics (plan,
"Success criteria" and "Coupling")."""
import time
import warnings

import numpy as np
import ot
from scipy.spatial.distance import cdist

from features import ROLES, UNLABELLED

MAX_ITER = 1000
N_ROLES = len(ROLES)


def cost_matrix(z):
    return cdist(z, z)


def couple(C1, C2):
    """Exact GW between uniform weights: (coupling, gw_cost, iterations, seconds, warnings)."""
    p = np.full(len(C1), 1.0 / len(C1))
    q = np.full(len(C2), 1.0 / len(C2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        T, log = ot.gromov.gromov_wasserstein(
            C1, C2, p, q, loss_fun="square_loss", log=True, max_iter=MAX_ITER
        )
        secs = time.perf_counter() - t0
    msgs = sorted({str(w.message) for w in caught})
    return T, float(log["gw_dist"]), len(log["loss"]) - 1, secs, msgs


def one_hot(roles):
    """n x R one-hot of labelled roles; unlabelled rows are zero."""
    H = np.zeros((len(roles), N_ROLES))
    lab = roles != UNLABELLED
    H[np.nonzero(lab)[0], roles[lab]] = 1.0
    return H


def mm(a, b):
    """a @ b, checked finite. numpy 2.0's Accelerate matmul can raise spurious floating-point
    flags (divide/overflow/invalid) on finite inputs on macOS; they are silenced here and the
    result is checked instead."""
    with np.errstate(all="ignore"):
        out = a @ b
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("non-finite matrix product")
    return out


def confusion(T, ra, rb):
    """Role confusion mass M[r, s] (unnormalised) over pairs both labelled."""
    return mm(mm(one_hot(ra).T, T), one_hot(rb))


def kappa_of(M):
    """(kappa, accuracy, chance, labelled mass) of a confusion mass matrix."""
    mass = M.sum()
    if mass <= 0:
        return float("nan"), float("nan"), float("nan"), 0.0
    Mn = M / mass
    acc = float(np.trace(Mn))
    chance = float(Mn.sum(1) @ Mn.sum(0))
    kappa = (acc - chance) / (1.0 - chance) if chance < 1 else float("nan")
    return kappa, acc, chance, float(mass)


def swap_mass(M):
    """Share of the labelled mass on player_shot <-> enemy_bullet pairs."""
    a, b = ROLES.index("player_shot"), ROLES.index("enemy_bullet")
    mass = M.sum()
    return float((M[a, b] + M[b, a]) / mass) if mass > 0 else float("nan")


def bootstrap_mean_ci(values, resamples, seed, level=0.95):
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(resamples, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def permutation_p(pairs, perms, seed):
    """Permutation test of the mean kappa: couplings fixed, side-b role labels permuted among
    side b's labelled sampled sprites, independently per pair.

    `pairs` is a list of (T, ra, rb). Returns (p, observed mean kappa, null means).
    """
    rng = np.random.default_rng(seed)
    obs = np.mean([kappa_of(confusion(T, ra, rb))[0] for T, ra, rb in pairs])
    # Precompute A^T T (R x n_b) per pair: the confusion is that times one_hot(rb).
    pre = [(mm(one_hot(ra).T, T), rb) for T, ra, rb in pairs]
    null = np.empty(perms)
    for i in range(perms):
        ks = []
        for AT, rb in pre:
            lab = np.nonzero(rb != UNLABELLED)[0]
            rp = rb.copy()
            rp[lab] = rb[lab][rng.permutation(len(lab))]
            ks.append(kappa_of(mm(AT, one_hot(rp)))[0])
        null[i] = np.mean(ks)
    p = (1 + int(np.sum(null >= obs))) / (perms + 1)
    return float(p), float(obs), null
