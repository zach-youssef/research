"""The vocabulary: which on-screen things count as one cluster, and their ``c<n>`` ids.

R0 groups sprites by object: the ``(code, palette)`` keys ``objects.groups`` merges into one
thing on screen (``SpriteGroupVocabulary``). R1 will key on X4a's
``points.json`` clusters (``PointsVocabulary``, not implemented: X4a hasn't produced them).
Extraction only needs ``cluster_of(key) -> cid or None`` and the id list, so a vocabulary
built on X4a's points slots in without touching the event code.

Ids are assigned in a seeded shuffled order, so an id says nothing about a cluster's codes,
exposure rank or order of appearance. The thresholds are required arguments (explicit choices
recorded in the output's ``params``): ``min_frames`` drops groups seen too briefly to learn
about, ``max_clusters`` keeps the most exposed ones so the prompt stays bounded. The cap
applies to objects, so it never keeps some of one object's frames and drops the others.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np


class Vocabulary:
    cluster_ids: List[str]

    def cluster_of(self, key: int) -> Optional[str]:
        raise NotImplementedError


class SpriteGroupVocabulary(Vocabulary):
    """Clusters are objects: groups of sprite keys (``objects.groups``; a lone key is a group
    of one). ``frames_by_group`` maps each group (a tuple of keys) to its frames on screen."""

    def __init__(self, frames_by_group: Mapping[Tuple[int, ...], int], exclude: Iterable[int],
                 *, min_frames: int, max_clusters: int, seed: int):
        if min_frames < 1 or max_clusters < 1:
            raise ValueError("min_frames and max_clusters must be >= 1")
        ex = set(int(k) for k in exclude)
        cand = []
        for g, n in frames_by_group.items():
            g = tuple(sorted(int(k) for k in g))
            if ex.intersection(g):
                raise ValueError("group %r holds an excluded key" % (g,))
            cand.append((int(n), g))
        kept = sorted((c for c in cand if c[0] >= min_frames), key=lambda c: (-c[0], c[1]))
        kept = kept[:max_clusters]
        order = np.random.default_rng([20261201, seed]).permutation(len(kept))
        self._cid: Dict[int, str] = {}
        self._keys: Dict[str, List[int]] = {}
        for i, j in enumerate(order):
            cid = "c%d" % (i + 1)
            self._keys[cid] = list(kept[int(j)][1])
            for k in kept[int(j)][1]:
                self._cid[k] = cid
        self.cluster_ids = ["c%d" % (i + 1) for i in range(len(kept))]
        total = sum(n for n, _ in cand)
        self.dropped = {"groups": len(cand) - len(kept),
                        "frames_share": round(1.0 - sum(n for n, _ in kept) / total, 4)
                        if total else 0.0}

    def cluster_of(self, key: int) -> Optional[str]:
        return self._cid.get(int(key))

    def keys(self) -> Dict[str, List[int]]:
        """cid -> its sprite keys (ROM-derived: write under ``runs/`` only)."""
        return {c: list(k) for c, k in self._keys.items()}


class PointsVocabulary(Vocabulary):
    """R1: X4a's ``points.json`` clusters (gunhed frames only). Not written yet."""

    def __init__(self, points_json: str):
        raise NotImplementedError("R1's vocabulary waits on X4a's points.json")
