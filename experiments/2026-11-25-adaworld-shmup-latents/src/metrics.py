"""Metrics: confusion-based macro-F1, kNN accuracy, prototype similarity, episode bootstrap."""
from __future__ import annotations

import numpy as np
import torch


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    c = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(c, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return c


def f1_from_confusion(c: np.ndarray) -> float:
    """Macro-F1 over all classes from a (true x pred) confusion matrix; a class with
    tp + fp + fn = 0 scores 0. Works on (..., K, K) stacks."""
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(np.float64)
    fp = c.sum(-2) - tp
    fn = c.sum(-1) - tp
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f1.mean(-1)


def knn_predict(Q: torch.Tensor, R: torch.Tensor, r_labels: np.ndarray, k: int, n_classes: int,
                exclude_self: bool = False, chunk: int = 1024) -> np.ndarray:
    """Majority label of the k nearest rows of R (Euclidean) for each row of Q. Neighbours are
    ordered by (distance, index); a vote tie goes to the tied class of the nearest neighbour.
    With exclude_self, Q is R and each row's own index is skipped."""
    r_lab = torch.as_tensor(r_labels, device=R.device)
    preds = []
    for i in range(0, Q.shape[0], chunk):
        d = torch.cdist(Q[i:i + chunk].double(), R.double())
        if exclude_self:
            idx = torch.arange(i, min(i + chunk, Q.shape[0]), device=R.device)
            d[torch.arange(len(idx), device=R.device), idx] = float("inf")
        order = torch.sort(d, dim=1, stable=True).indices[:, :k]
        lab = r_lab[order]  # (q, k)
        counts = torch.zeros(lab.shape[0], n_classes, dtype=torch.long, device=R.device)
        counts.scatter_add_(1, lab, torch.ones_like(lab))
        top = counts.max(1, keepdim=True).values
        tied = counts == top  # (q, K)
        is_tied_nb = torch.gather(tied, 1, lab)  # (q, k): neighbour's class is among the tied
        first = is_tied_nb.float().argmax(1)  # first (nearest) neighbour in a tied class
        preds.append(lab[torch.arange(lab.shape[0], device=R.device), first].cpu().numpy())
    return np.concatenate(preds)


def standardise_pooled(X: torch.Tensor) -> torch.Tensor:
    mean = X.mean(0)
    std = X.std(0, unbiased=False)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    return (X - mean) / std


def proto_metrics(P: np.ndarray) -> dict:
    """P: (G, A, d) prototypes. Over ordered pairs of different games, the A x A cosine matrix:
    mean off-diagonal, mean diagonal, and the fraction of (pair, action) whose most similar
    prototype in the other game is the same action."""
    G, A, _ = P.shape
    Pn = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-12)
    off, diag, match = [], [], []
    off_mask = ~np.eye(A, dtype=bool)
    for a in range(G):
        for b in range(G):
            if a == b:
                continue
            C = Pn[a] @ Pn[b].T
            off.append(C[off_mask].mean())
            diag.append(np.diag(C).mean())
            match.extend((C.argmax(1) == np.arange(A)).tolist())
    return {"offdiag_cos": float(np.mean(off)), "diag_cos": float(np.mean(diag)),
            "match_acc": float(np.mean(match)), "n_items": len(match)}


def cos_blocks(P: np.ndarray) -> np.ndarray:
    """(G*A, G*A) cosine matrix of all prototypes, for the figure."""
    flat = P.reshape(-1, P.shape[-1])
    flat = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-12)
    return flat @ flat.T


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> dict:
    lo, hi = np.percentile(samples, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"low": float(lo), "high": float(hi), "level": level}
