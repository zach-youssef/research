"""A tiny synthetic training context for the checks: the smoke's synthetic sources, a random
feature cache over every clip frame, and the Ladder context interface (main.Ctx's) with a
constant G1 answer."""

import os

import numpy as np
import torch

import data as D
import recog
import synth
import train as TR
from gthrun import loader as L
from featcache import FeatureCache, FeatureCacheWriter

FEAT = 8


class TinyCtx:
    def __init__(self, tmp, guard, g1_recall=0.0, batch=2):
        self.sources = synth.synth_sources()
        self.shifts = [D.source_shifts(s) for s in self.sources]
        self.train = [D.split(s, 30, 4)[0] for s in self.sources]
        self.val = [D.even(e, 2) for e in self.train]
        self.rowmaps, order = D.row_index(self.sources, [self.train])
        gh, gw = recog.grid_for(5)
        path = os.path.join(tmp, "fixture_cache.npy")
        w = FeatureCacheWriter(path, (len(order), gh, gw, FEAT))
        w.append(np.random.default_rng(0).standard_normal((len(order), gh, gw, FEAT)).astype(np.float32))
        w.close()
        self.cache = FeatureCache(path)
        self.device = "cpu"
        self.guard = guard
        self.total_vram = float("inf")
        self.batch = batch
        self.g1_recall = g1_recall
        self.g1_calls = []
        self.log = lambda m: None

    def model_cfg(self, setting):
        base = {"seed": 0, "noise_anneal": 10, "grid": (56, 80), "feat_dim": FEAT, "dec_hidden": 8, "lr": 1e-3, "warmup": 2, "w_pix": 0.1, "w_motion": 1.0, "K": 4, "pos": "table", "init": "learned", "feat_in": False, "precision": "fp32", "recompute": True, "dec_chunk": 2, "compile": False, "workers": 0, "pin_memory": False, "sa_detach": False}
        return dict(base, **setting)

    def make_trainer(self, setting):
        return TR.Trainer(self.model_cfg(setting), self.device, self.cache)

    def make_loader(self, setting, start=0):
        make = D.ClipBatches(self.sources, self.train, self.shifts, self.rowmaps, self.batch, 2)
        return L.replay_loader(make, seed=0, start=start, workers=setting.get("workers", 0), pin=False, timeout_s=L.LOADER_TIMEOUT_S)

    def val_batches(self):
        _, gen = D.fixed_batches(self.sources, self.val, self.shifts, self.rowmaps, self.batch)
        return gen()

    def g1(self, trainer, which):
        self.g1_calls.append((trainer.step, which))
        m = {"obj_recall_large": {"value": self.g1_recall, "n": 10}, "merge_rate": {"value": 0.5, "n": 10}}
        return {"recall_large": self.g1_recall, "merge_rate": 0.5, "n": 10, "metrics": m}

    def close(self):
        self.cache.close()
