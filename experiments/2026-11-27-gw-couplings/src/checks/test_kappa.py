"""Hypothesis checks of the role-pairing kappa (plan, "Correctness checks")."""
import numpy as np
from hypothesis import given, settings, strategies as st

import gw
from features import UNLABELLED

SET = settings(derandomize=True, database=None, max_examples=200, deadline=None)
N_R = gw.N_ROLES


def roles_st(n):
    return st.lists(st.integers(-1, N_R - 1), min_size=n, max_size=n).map(np.array)


@SET
@given(st.integers(2, 12), st.integers(2, 12), st.data())
def test_product_coupling_has_zero_kappa(na, nb, data):
    ra = data.draw(roles_st(na))
    rb = data.draw(roles_st(nb))
    a = np.array(data.draw(st.lists(st.floats(0.01, 1.0), min_size=na, max_size=na)))
    b = np.array(data.draw(st.lists(st.floats(0.01, 1.0), min_size=nb, max_size=nb)))
    T = np.outer(a / a.sum(), b / b.sum())
    M = gw.confusion(T, ra, rb)
    k, acc, chance, mass = gw.kappa_of(M)
    if mass > 0 and chance < 1 - 1e-9:
        assert abs(k) < 1e-9, k


@SET
@given(st.integers(1, 10), st.data())
def test_same_role_coupling_has_kappa_one(n, data):
    ra = data.draw(roles_st(n).filter(lambda r: len(set(r[r >= 0].tolist())) >= 2))
    perm = np.array(data.draw(st.permutations(list(range(n)))))
    rb = ra[perm]
    # Couple each a-point with its own image in b: only same-role (or unlabelled) pairs.
    T = np.zeros((n, n))
    T[perm, np.arange(n)] = 1.0 / n
    k, acc, _, _ = gw.kappa_of(gw.confusion(T, ra, rb))
    assert abs(k - 1.0) < 1e-12 and abs(acc - 1.0) < 1e-12


@SET
@given(st.integers(1, 8), st.integers(1, 8), st.data())
def test_matches_direct_computation(na, nb, data):
    ra = data.draw(roles_st(na))
    rb = data.draw(roles_st(nb))
    T = np.array(data.draw(st.lists(st.lists(st.floats(0, 1), min_size=nb, max_size=nb),
                                    min_size=na, max_size=na)))
    if T.sum() == 0:
        return
    T = T / T.sum()
    M = np.zeros((N_R, N_R))
    for i in range(na):
        for j in range(nb):
            if ra[i] != UNLABELLED and rb[j] != UNLABELLED:
                M[ra[i], rb[j]] += T[i, j]
    assert np.allclose(M, gw.confusion(T, ra, rb), atol=1e-15)
    k, acc, chance, mass = gw.kappa_of(M)
    if mass > 0:
        Mn = M / mass
        acc2 = sum(Mn[r, r] for r in range(N_R))
        ch2 = sum(Mn[r, :].sum() * Mn[:, r].sum() for r in range(N_R))
        assert abs(acc - acc2) < 1e-12 and abs(chance - ch2) < 1e-12
        if ch2 < 1:
            assert abs(k - (acc2 - ch2) / (1 - ch2)) < 1e-9
