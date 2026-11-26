"""Linear probe: multinomial logistic regression with an L2 penalty, full-batch L-BFGS in PyTorch.

Objective: mean cross-entropy + (lam / 2) * ||W||^2 (bias unpenalised). This equals scikit-learn's
LogisticRegression objective (sum of losses * C + ||W||^2 / 2) divided by C * n, with C = 1 / (lam * n).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
DEFAULT_LAMBDA = 1e-2  # used only when there are too few training episodes to cross-validate (smoke)


@dataclass
class Probe:
    mean: torch.Tensor
    std: torch.Tensor
    W: torch.Tensor
    b: torch.Tensor
    lam: float

    def logits(self, X: torch.Tensor) -> torch.Tensor:
        Xs = (X.to(self.W) - self.mean) / self.std
        return Xs @ self.W + self.b

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return self.logits(X).argmax(1)

    def proba(self, X: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.logits(X), 1)


def standardiser(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = X.mean(0)
    std = X.std(0, unbiased=False)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    return mean, std


def fit_lr(X: torch.Tensor, y: torch.Tensor, lam: float, n_classes: int, max_iter: int = 500,
           standardise: bool = True) -> Probe:
    dtype, dev = X.dtype, X.device
    if standardise:
        mean, std = standardiser(X)
    else:
        mean = torch.zeros(X.shape[1], dtype=dtype, device=dev)
        std = torch.ones(X.shape[1], dtype=dtype, device=dev)
    Xs = (X - mean) / std
    W = torch.zeros(X.shape[1], n_classes, dtype=dtype, device=dev, requires_grad=True)
    b = torch.zeros(n_classes, dtype=dtype, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, max_eval=max_iter * 2, history_size=20,
                            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xs @ W + b, y) + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return Probe(mean, std, W.detach(), b.detach(), lam)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1 over all n_classes labels; a class with no true or predicted items scores 0."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        den = 2 * tp + fp + fn
        f1s.append(0.0 if den == 0 else 2 * tp / den)
    return float(np.mean(f1s))


def group_folds(groups: np.ndarray, n_folds: int, seed: int = 0) -> list[np.ndarray]:
    """Split the unique groups (episodes) into n_folds disjoint sets, seeded."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    return [np.sort(f) for f in np.array_split(perm, n_folds)]


def fit_cv(X: torch.Tensor, y: torch.Tensor, groups: np.ndarray, n_classes: int, seed: int = 0,
           lambdas=LAMBDAS) -> tuple[Probe, dict]:
    """Pick lam by 3-fold CV grouped by episode (macro-F1), then refit on all of X."""
    n_groups = len(np.unique(groups))
    n_folds = min(3, n_groups)
    if n_folds < 2:
        return fit_lr(X, y, DEFAULT_LAMBDA, n_classes), {"lam": DEFAULT_LAMBDA, "cv": None}
    folds = group_folds(groups, n_folds, seed)
    y_np = y.cpu().numpy()
    scores = {}
    for lam in lambdas:
        fs = []
        for held in folds:
            te = np.isin(groups, held)
            tr = ~te
            p = fit_lr(X[torch.from_numpy(tr).to(X.device)], y[torch.from_numpy(tr).to(X.device)], lam, n_classes)
            pred = p.predict(X[torch.from_numpy(te).to(X.device)]).cpu().numpy()
            fs.append(macro_f1(y_np[te], pred, n_classes))
        scores[lam] = float(np.mean(fs))
    best = max(lambdas, key=lambda l: (scores[l], -lambdas.index(l)))  # first best in list order
    return fit_lr(X, y, best, n_classes), {"lam": best, "cv": scores}
