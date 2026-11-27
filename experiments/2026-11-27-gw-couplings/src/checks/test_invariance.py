"""Hypothesis checks of the isometry invariances GW relies on (plan, "Correctness checks")."""
import numpy as np
from hypothesis import given, settings, strategies as st

import features as F
import gw

SET = settings(derandomize=True, database=None, max_examples=40, deadline=None)


def cloud(seed, n):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 6))


@SET
@given(st.integers(0, 2**31 - 1), st.integers(5, 25), st.integers(0, 3))
def test_reflections_and_time_reversal_leave_the_coupling_unchanged(seed, n, kind):
    za = cloud(seed, n)
    zb = cloud(seed + 1, n + 3)
    zb2 = zb.copy()
    if kind == 0:
        zb2[:, 0] = -zb2[:, 0]  # mirror x
    elif kind == 1:
        zb2[:, 1] = -zb2[:, 1]  # mirror y
    elif kind == 2:
        zb2[:, 2:4] = -zb2[:, 2:4]  # time reversal: velocities negate
    else:
        zb2[:, [0, 2]] = -zb2[:, [0, 2]]  # mirror x with its velocity
    C1 = gw.cost_matrix(za)
    C2, C2r = gw.cost_matrix(zb), gw.cost_matrix(zb2)
    assert np.array_equal(C2, C2r)
    T, cost, _, _, _ = gw.couple(C1, C2)
    Tr, costr, _, _, _ = gw.couple(C1, C2r)
    assert np.array_equal(T, Tr) and cost == costr


@SET
@given(st.integers(0, 2**31 - 1), st.integers(5, 25))
def test_translation_leaves_cost_matrix_and_gw_cost_unchanged(seed, n):
    rng = np.random.default_rng(seed)
    za, zb = cloud(seed, n), cloud(seed + 1, n + 2)
    t = rng.normal(size=6) * 3
    C2, C2t = gw.cost_matrix(zb), gw.cost_matrix(zb + t)
    assert np.max(np.abs(C2 - C2t)) < 1e-9
    C1 = gw.cost_matrix(za)
    _, cost, _, _, _ = gw.couple(C1, C2)
    _, costt, _, _, _ = gw.couple(C1, C2t)
    assert abs(cost - costt) < 1e-9


@SET
@given(st.integers(0, 2**31 - 1), st.integers(5, 25))
def test_point_permutation_permutes_the_coupling(seed, n):
    rng = np.random.default_rng(seed)
    za, zb = cloud(seed, n), cloud(seed + 1, n + 2)
    perm = rng.permutation(len(zb))
    C1 = gw.cost_matrix(za)
    C2 = gw.cost_matrix(zb)
    C2p = gw.cost_matrix(zb[perm])
    assert np.array_equal(C2p, C2[np.ix_(perm, perm)])
    T, cost, _, _, _ = gw.couple(C1, C2)
    Tp, costp, _, _, _ = gw.couple(C1, C2p)
    assert abs(cost - costp) < 1e-9
    assert np.max(np.abs(Tp - T[:, perm])) < 1e-9


@SET
@given(st.integers(0, 2**31 - 1), st.integers(0, 30), st.integers(1, 20))
def test_state_vector_and_set_distance_ignore_list_order(seed, m, K):
    rng = np.random.default_rng(seed)
    f = np.round(rng.normal(size=(m, 6)) * 4)  # rounded, so ties in (y, x) occur
    g = np.round(rng.normal(size=(m + 2, 6)) * 4)
    mu, sd = np.zeros(6), np.ones(6)
    pf, pg = f[rng.permutation(m)], g[rng.permutation(m + 2)]
    v = F.step_vectors([f], np.array([3]), np.array([1]), K, mu, sd)
    vp = F.step_vectors([pf], np.array([3]), np.array([1]), K, mu, sd)
    assert np.array_equal(v, vp)
    sf, sg = F.step_sets([f, g], K, mu, sd)
    spf, spg = F.step_sets([pf, pg], K, mu, sd)
    d = F.hungarian_set_distance(sf, sg)
    dp = F.hungarian_set_distance(spf, spg)
    assert abs(d - dp) < 1e-9
