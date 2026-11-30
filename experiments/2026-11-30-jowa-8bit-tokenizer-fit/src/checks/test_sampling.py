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
    print("test_sampling: ok")


if __name__ == "__main__":
    main()
