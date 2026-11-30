"""test_upstream_preprocess: variants.pool_resize against upstream's own
AtariPreprocessing._pool_and_resize, run from the pinned clone's source with a shim object; and
the bootstrap's reproducibility (plan.md, "Correctness checks"). The upstream half needs
runs/gthbaselines/JOWA (gthbaselines' setup); CI says it skipped it."""

import os
import textwrap

import cv2
import numpy as np

import bootstrap
import config as C
import variants as V

WRAPPER = os.path.join(C.REPO, "runs", "gthbaselines", "JOWA", "src", "envs",
                       "atari_env_wrapper.py")
LINES = (242, 264)  # `def _pool_and_resize` through its return, at JOWA 8cb02c5


def upstream_fn():
    src = open(WRAPPER, encoding="utf-8").read().splitlines()
    body = src[LINES[0] - 1:LINES[1]]
    assert body[0].strip() == "def _pool_and_resize(self):", body[0]
    assert body[-1].strip() == "return np.expand_dims(int_image, axis=2)", body[-1]
    ns = {"np": np, "cv2": cv2}
    exec(textwrap.dedent("\n".join(body)), ns)
    return ns["_pool_and_resize"]


class Shim:
    frame_skip = 4
    screen_size = 84

    def __init__(self, pair):
        self.screen_buffer = [pair[0].copy(), pair[1].copy()]


def main():
    a = bootstrap.mean_ci(np.arange(50.0), resamples=C.BOOT_RESAMPLES, seed=C.BOOT_SEED,
                          confidence=0.95)
    b = bootstrap.mean_ci(np.arange(50.0), resamples=C.BOOT_RESAMPLES, seed=C.BOOT_SEED,
                          confidence=0.95)
    assert a == b and a[0] < 24.5 < a[1], (a, b)
    if not os.path.isfile(WRAPPER):
        print("test_upstream_preprocess: bootstrap ok; upstream half skipped (no %s)" % WRAPPER)
        return
    fn = upstream_fn()
    rng = np.random.default_rng(7)
    for _ in range(20):
        pair = rng.integers(0, 256, (2, 210, 160), dtype=np.uint8)
        want = fn(Shim(pair))[..., 0]
        assert np.array_equal(V.pool_resize(pair), want)
    print("test_upstream_preprocess: ok (upstream lines %d-%d)" % LINES)


if __name__ == "__main__":
    main()
