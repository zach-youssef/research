"""Run every check module's test_* functions; exit non-zero on the first failure."""
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

MODULES = ("test_invariance", "test_kappa", "test_velocity")


def main():
    for name in MODULES:
        mod = importlib.import_module(name)
        for fn in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.perf_counter()
            getattr(mod, fn)()
            print(f"check {name}.{fn}: ok ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
