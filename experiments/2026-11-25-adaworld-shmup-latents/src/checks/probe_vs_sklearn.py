"""The PyTorch L-BFGS probe against scikit-learn's LogisticRegression on seeded synthetic data."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from probe import fit_lr, standardiser

KIND = "reference comparison"
WHAT = ("PyTorch L-BFGS multinomial L2 probe vs scikit-learn LogisticRegression (lbfgs, C = 1/(lam n)) "
        "on seeded synthetic data, predicted probabilities")
TOL = 1e-3


def run() -> str:
    worst = 0.0
    cases = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        n, d, k = 300, 12, 4
        centres = rng.normal(0, 1.5, (k, d))
        y = rng.integers(0, k, n)
        X = centres[y] + rng.normal(0, 1, (n, d)) * rng.uniform(0.5, 3, d)
        for lam in (1e-3, 1e-1):
            for dtype in (torch.float64, torch.float32):
                Xt = torch.tensor(X, dtype=dtype)
                p = fit_lr(Xt, torch.tensor(y), lam, k)
                mean, std = standardiser(torch.tensor(X, dtype=torch.float64))
                Xs = ((torch.tensor(X) - mean) / std).numpy()
                sk = LogisticRegression(C=1.0 / (lam * n), solver="lbfgs", tol=1e-12, max_iter=100000).fit(Xs, y)
                diff = np.abs(p.proba(Xt).double().numpy() - sk.predict_proba(Xs)).max()
                worst = max(worst, float(diff))
                cases += 1
    if not worst < TOL:
        raise AssertionError(f"probe vs sklearn max |dp| {worst:.2e} >= {TOL}")
    return f"max abs probability difference {worst:.1e} over {cases} fits (float64 and float32), tolerance {TOL}"
