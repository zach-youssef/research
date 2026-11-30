"""test_sampling: the sampled steps (plan.md, "Correctness checks")."""

import config as C
import harness


def main():
    for g in C.games():
        t = C.target_steps(g)
        assert len(t) == C.N_FRAMES == 256, (g, len(t))
        if g in C.SHOOTERS and C.SHOOTERS[g][2] == "attract":
            assert t[0] == C.DEMO_FIRST and t[-1] == C.DEMO_LAST
            assert all(b > a for a, b in zip(t, t[1:]))
        else:
            s = 64 if g in C.SHOOTERS else 8
            assert t == [s + 8 * i for i in range(256)], g
    assert tuple(C.OFFSETS) == (-3, -2, -1, 0, 1, 2, 3)
    # the nearest labelled sample within 2 steps; a gap of 3 is refused
    import numpy as np
    steps = np.array([3, 4, 5, 7, 8, 10, 12, 16, 17])
    assert harness.nearest(steps, [4, 8, 12, 16]).tolist() == [1, 4, 6, 7]
    assert steps[harness.nearest(steps, [6, 14])].tolist() == [5, 12]
    try:
        harness.nearest(np.array([1, 2, 9]), [5])
    except ValueError:
        pass
    else:
        raise AssertionError("a gap of 3 steps was accepted")
    # the demo-loop capture reaches the last target's window (review round 1)
    assert C.DEMO_FRAMES // C.FRAMESKIP > C.DEMO_LAST + C.MAX_GAP, C.DEMO_FRAMES
    # back-to-back episodes: cut before the terminal frame, offset by earlier lengths
    ef1, ef2 = np.arange(4, 41, 4), np.arange(4, 101, 4)
    keeps, lengths, st, total = harness.stitch([(ef1, 22, 400), (ef2, None, 100)])
    assert keeps[0].tolist() == [True] * 5 + [False] * 5  # frames 4..20 kept, 24.. cut
    assert lengths == [5, 25] and total == 30
    assert st.tolist() == [1, 2, 3, 4, 5] + list(range(6, 31)), st.tolist()
    # a target past the first episode's end lands on the second one's samples
    assert st[harness.nearest(st, [5, 6, 9])].tolist() == [5, 6, 9]
    for bad in ([(ef1, 0, 400)], [(np.array([8, 4]), None, 40)]):
        try:
            harness.stitch(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("stitch accepted %r" % (bad,))
    print("test_sampling: ok")


if __name__ == "__main__":
    main()
