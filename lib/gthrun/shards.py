"""Shard access through the harness's reader (`gtharness.shards.Shard`), with what a training
run adds on top: decoded chunks cached per process, and one retry of a member whose CRC check
fails.

The harness reader decodes in Rust (single-call zstd into a buffer of the expected size, the
"Feeding the GPU" lesson: docs/experiments.md) and caches nothing. A loader worker reads many
samples from the same chunk, so `Shard` keeps the last few decoded chunks of each kind. The
cache sizes are required: each decoded frame chunk is tens of MB in every loader worker, so the
choice is a memory one (memguard's preflight counts it with `cache_bytes`).

The retry: a transient bad read (X4b phase 2: a DataLoader worker got "Bad CRC-32 for file
'frames_00029.zst'" while the shard on disk passed zipfile.testzip afterwards) must not end a
12 h run. On a BadZipFile the shard is reopened and the read tried once more; a second failure
raises. Each retry is printed to stderr and, when the RETRY_LOG_ENV variable names a file,
appended to it as one JSON line with its outcome ("ok" or "failed"). Spawned loader workers
inherit the variable as it is when they start, so the main process can count its workers'
retries (`read_retries`, `retry_summary`).
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import sys
import time
import zipfile

from gtharness.shards import SPRITE_DTYPE, Shard as HarnessShard  # noqa: F401  (re-exported)

RETRY_LOG_ENV = "GTHRUN_READ_RETRY_LOG"


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _note_retry(path, what, err, outcome, retry_err=None):
    rec = {"t": round(time.time(), 3), "pid": os.getpid(), "shard": os.path.basename(str(path)), "member": what, "error": str(err), "outcome": outcome}
    if retry_err is not None:
        rec["retry_error"] = "%s: %s" % (type(retry_err).__name__, retry_err)
    print("gthrun.shards: retried %s in %s after: %s -> %s%s" % (what, rec["shard"], err, outcome, "" if retry_err is None else " (%s)" % rec["retry_error"]), file=sys.stderr, flush=True)
    log = os.environ.get(RETRY_LOG_ENV)
    if log:
        with open(log, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")


def read_retries(log):
    """The retries logged to `log` (one dict per retry), or [] when there were none."""
    if not log or not os.path.exists(log):
        return []
    with open(log, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retry_summary(log):
    """{"count", "ok", "failed", "log"} for the retries logged to `log`."""
    rl = read_retries(log)
    return {"count": len(rl), "ok": sum(r.get("outcome") == "ok" for r in rl), "failed": sum(r.get("outcome") != "ok" for r in rl), "log": rl}


class _Lru:
    def __init__(self, size):
        if size < 1:
            raise ValueError("a chunk cache holds at least 1 chunk, not %r" % (size,))
        self.size = int(size)
        self.d = collections.OrderedDict()

    def get(self, key, make):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        v = make()
        self.d[key] = v
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return v

    def clear(self):
        self.d.clear()


class Shard:
    """One shard through the harness reader, with per-process chunk caches and the CRC retry.

    frame_chunks, sprite_chunks, mask_chunks: how many decoded chunks of each kind to keep
    (X4b: 2, 4 and 3). `harness` is the underlying `gtharness.shards.Shard` (labels, meta and
    everything else the harness reads); reads that go through this class are retried.
    """

    def __init__(self, path, *, frame_chunks, sprite_chunks, mask_chunks):
        self.path = str(path)
        self.harness = self._retry("open", lambda: HarnessShard(self.path), reopen=False)
        self._frames = _Lru(frame_chunks)
        self._sprites = _Lru(sprite_chunks)
        self._masks = _Lru(mask_chunks)

    # The retry ----------------------------------------------------------------------------------

    def _retry(self, what, fn, reopen=True):
        try:
            return fn()
        except zipfile.BadZipFile as e:
            first = e
        if reopen:
            # The old reader is replaced only once the new one is open, so a failed reopen keeps
            # a valid (if suspect) reader and raises its own error.
            try:
                new = HarnessShard(self.path)
            except Exception as e:
                _note_retry(self.path, what, first, "failed", e)
                raise
            old, self.harness = self.harness, new
            try:
                old.close()
            except Exception:
                pass
        try:
            out = fn()
        except Exception as e:
            _note_retry(self.path, what, first, "failed", e)
            raise
        _note_retry(self.path, what, first, "ok")
        return out

    # What a run reads ---------------------------------------------------------------------------

    @property
    def meta(self):
        return self.harness.meta

    def __len__(self):
        return len(self.harness)

    @property
    def chunk_samples(self):
        return int(self.meta["chunk_samples"])

    def frames(self, chunk):
        """Frame chunk `chunk`, uint8[n, H, W, C] (read-only; cached)."""
        return self._frames.get(chunk, lambda: self._retry("frames_%05d.zst" % chunk, lambda: self.harness.frames(chunk)))

    def frame(self, sample):
        return self.frames(sample // self.chunk_samples)[sample % self.chunk_samples]

    def label(self, name):
        return self._retry(name, lambda: self.harness.label(name))

    @property
    def episode_frame(self):
        return self.label("episode_frame")

    @property
    def sprite_offsets(self):
        return self._retry("sprite_offsets.npy", lambda: self.harness.sprite_offsets)

    def sprite_chunk(self, chunk):
        return self._sprites.get(chunk, lambda: self._retry("sprites_%05d.zst" % chunk, lambda: self.harness.sprite_chunk(chunk)))

    def sprites(self, frame):
        """Frame index `frame`'s sprite list (frame `frame + 1`), through the cached chunk."""
        h = self.harness
        chunk_frames = int(h._sprite_meta("sprite_chunk_frames"))
        frames = int(h.meta["frames"])
        if not 0 <= frame < frames:
            raise IndexError("%s: no frame index %d of %d" % (self.path, frame, frames))
        chunk = frame // chunk_frames
        offsets = self.sprite_offsets
        base = int(offsets[chunk * chunk_frames])
        return self.sprite_chunk(chunk)[int(offsets[frame]) - base : int(offsets[frame + 1]) - base]

    def sample_sprites(self, sample):
        return self.sprites(int(self.episode_frame[sample]) - 1)

    def sprite_masks(self, chunk):
        return self._masks.get(chunk, lambda: self._retry("spritemask_%05d.zst" % chunk, lambda: self.harness.sprite_masks(chunk)))

    def sprite_mask(self, sample):
        return self.sprite_masks(sample // self.chunk_samples)[sample % self.chunk_samples]

    def cache_bytes(self):
        """The most bytes the caches can hold: (frame, mask) bytes at their sizes, for the
        memory preflight (sprite chunks are small and left out)."""
        h, w = self.harness.obs_size
        frames = self._frames.size * self.chunk_samples * h * w * self.harness.channels
        masks = 0
        if self.meta.get("sprite_mask_codes") is not None:
            sw, sh = self.harness.sprite_screen
            masks = self._masks.size * self.chunk_samples * sw * sh * 2
        return frames, masks

    def close(self):
        self._frames.clear()
        self._sprites.clear()
        self._masks.clear()
        self.harness.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
