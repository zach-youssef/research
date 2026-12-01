import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
# lib/ (for gthrun), as an experiment's bootstrap puts it (README.md, "Use"), and tests/ (for
# helpers.py, imported by name here and in spawned loader workers, which get this sys.path).
sys.path[:0] = [TESTS, os.path.dirname(os.path.dirname(TESTS))]
# cuBLAS's deterministic workspace, before torch is imported, as the bootstrap sets it: tests that
# start CUDA run before test_resume's set_kernels(deterministic=True), which refuses once CUDA is
# up without it (gthrun.resume.CUBLAS_WORKSPACE).
if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):  # unset or empty
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: needs CUDA; skips without it, and fails without it under check.sh --cuda")


def pytest_runtest_setup(item):
    if item.get_closest_marker("cuda") is None:
        return
    import torch

    if torch.cuda.is_available():
        return
    if os.environ.get("GTHRUN_REQUIRE_CUDA") == "1":
        pytest.fail("check.sh --cuda: CUDA isn't available (torch %s)" % torch.__version__)
    pytest.skip("needs CUDA")
