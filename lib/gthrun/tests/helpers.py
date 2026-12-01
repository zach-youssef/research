"""Test helpers: a synthetic shard the harness reader opens, and batch functions and trainers
importable by spawned loader workers (this module is on sys.path in every test process)."""

import io
import json
import time
import zipfile

import numpy as np
import torch
import zstandard

from gthrun.shards import SPRITE_DTYPE


def _npy(a):
    b = io.BytesIO()
    np.lib.format.write_array(b, np.ascontiguousarray(a))
    return b.getvalue()


def write_shard(path, *, samples=10, chunk_samples=4, h=6, w=8, ch=3, sprite_chunk_frames=4, screen=(5, 3), seed=0):
    """A version-5 shard of `samples` samples (one per frame): random frames, 0-2 sprites per
    frame and random owner planes over `screen` (width, height). Returns the arrays written."""
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 256, (samples, h, w, ch), dtype=np.uint8)
    sw, sh = screen
    masks = rng.integers(0, 9, (samples, sh, sw), dtype=np.uint16)
    counts = rng.integers(0, 3, samples)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.uint64)
    recs = np.zeros(int(offsets[-1]), dtype=SPRITE_DTYPE)
    recs["x"] = rng.integers(0, 100, len(recs))
    recs["code"] = np.arange(len(recs))
    n_fc = -(-samples // chunk_samples)
    n_sc = -(-samples // sprite_chunk_frames)
    zc = zstandard.ZstdCompressor(level=3)
    meta = {
        "shard_version": 5,
        "samples": samples,
        "obs_size": [h, w],
        "channels": ch,
        "frame_chunks": n_fc,
        "chunk_samples": chunk_samples,
        "frames": samples,
        "sprite_hw": "test",
        "sprite_screen": [sw, sh],
        "sprite_chunks": n_sc,
        "sprite_chunk_frames": sprite_chunk_frames,
        "sprite_mask_codes": {"backdrop": 0, "first_sprite": 1, "layers": {}},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("meta.json", json.dumps(meta))
        for c in range(n_fc):
            sl = slice(c * chunk_samples, (c + 1) * chunk_samples)
            z.writestr("frames_%05d.zst" % c, zc.compress(frames[sl].tobytes()))
            z.writestr("spritemask_%05d.zst" % c, zc.compress(masks[sl].astype("<u2").tobytes()))
        for c in range(n_sc):
            a, b = int(offsets[c * sprite_chunk_frames]), int(offsets[min((c + 1) * sprite_chunk_frames, samples)])
            z.writestr("sprites_%05d.zst" % c, zc.compress(recs[a:b].tobytes()))
        z.writestr("sprite_offsets.npy", _npy(offsets))
        z.writestr("episode_frame.npy", _npy(np.arange(1, samples + 1, dtype=np.uint64)))
        z.writestr("direction.npy", _npy(rng.integers(0, 9, samples, dtype=np.uint8)))
    return {"frames": frames, "masks": masks, "offsets": offsets, "sprites": recs}


def flip_member_byte(path, member, at=10):
    """Flips one stored byte of `member` on disk, so its CRC check fails on every read."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
    with open(path, "r+b") as f:
        f.seek(info.header_offset + 26)
        n, m = np.frombuffer(f.read(4), dtype="<u2")
        pos = info.header_offset + 30 + int(n) + int(m) + at
        f.seek(pos)
        b = f.read(1)
        f.seek(pos)
        f.write(bytes([b[0] ^ 0xFF]))


class FlakyZip:
    """Wraps a ZipFile: its first `fails` opens raise the transient CRC error X4b saw."""

    def __init__(self, inner, fails=1):
        self.inner = inner
        self.fails = fails
        self.opens = 0

    def open(self, name, *a, **k):
        self.opens += 1
        if self.opens <= self.fails:
            raise zipfile.BadZipFile("Bad CRC-32 for file %r" % name)
        return self.inner.open(name, *a, **k)

    def __getattr__(self, k):
        return getattr(self.inner, k)


# --- batches and trainers -----------------------------------------------------------------------

DIM = 6


def linear_batch(k, rng):
    """Batch k: 8 rows of DIM features and a linear target, from rng only."""
    x = rng.standard_normal((8, DIM)).astype(np.float32)
    y = x @ np.arange(1, DIM + 1, dtype=np.float32)[:, None] + 0.1 * rng.standard_normal((8, 1)).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


class SlowBatch:
    """linear_batch after `delay_s` from batch `from_k` on (a stuck loader)."""

    def __init__(self, delay_s, from_k=0):
        self.delay_s = delay_s
        self.from_k = from_k

    def __call__(self, k, rng):
        if k >= self.from_k:
            time.sleep(self.delay_s)
        return linear_batch(k, rng)


class SpikeBatch:
    """linear_batch, after touching and releasing `spike_bytes` of anonymous memory in the
    worker: a peak no sample taken between batches sees."""

    def __init__(self, spike_bytes):
        self.spike_bytes = spike_bytes

    def __call__(self, k, rng):
        import mmap
        import sys

        if sys.platform == "win32":
            # An anonymous mmap is a pagefile-backed section there, outside the commit charge
            # (memguard's known gap); a large heap block is private and goes back on free.
            a = np.ones(self.spike_bytes, np.uint8)
            del a
            return linear_batch(k, rng)
        m = mmap.mmap(-1, self.spike_bytes)
        chunk = b"\1" * 2**20  # small writes: a spike-sized bytes object would stay in malloc's heap
        for _ in range(self.spike_bytes // len(chunk)):
            m.write(chunk)
        m.close()
        return linear_batch(k, rng)


class MissingFileBatch:
    def __call__(self, k, rng):
        open("/nonexistent/gthrun-test/shard.npz", "rb")


def make_model(seed, conv=False):
    """A small MLP with dropout; conv=True puts a Conv1d (cuDNN on CUDA) in front."""
    torch.manual_seed(seed)
    if conv:
        return torch.nn.Sequential(torch.nn.Unflatten(1, (1, DIM)), torch.nn.Conv1d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Dropout(0.2), torch.nn.Linear(4 * DIM, 1))
    return torch.nn.Sequential(torch.nn.Linear(DIM, 16), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(16, 1))


class Trainer:
    """A tiny model and Adam; train_step draws dropout from torch's global RNG, so a resume
    replays only if the RNG state comes back too."""

    def __init__(self, seed=0, fail=None, device="cpu", conv=False):
        self.device = device
        self.model = make_model(seed, conv).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        self.fail = fail
        self.steps = 0

    def train_step(self, batch):
        if self.fail is not None:
            raise self.fail
        x, y = (t.to(self.device) for t in batch)
        loss = torch.nn.functional.mse_loss(self.model(x), y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        v = float(loss.detach())
        return {"loss": v, "finite": bool(np.isfinite(v))}
