"""Read the sprite members of a harness shard (docs/recording-format.md, "Sprite labels").

Only `meta.json`, `sprite_offsets.npy`, `sprites_*.zst` and the per-frame action arrays are
read: no frames (pixels) and no `ram.npy`. The 18-byte record layout is the documented
`gtharness.shards.SPRITE_DTYPE`.
"""
import hashlib
import io
import json
import zipfile

import numpy as np
import zstandard

SPRITE_DTYPE = np.dtype(
    [
        ("x", "<i2"),
        ("y", "<i2"),
        ("width", "<u2"),
        ("height", "<u2"),
        ("code", "<u4"),
        ("palette", "<u2"),
        ("cols", "u1"),
        ("rows", "u1"),
        ("priority", "u1"),
        ("flags", "u1"),
    ]
)
assert SPRITE_DTYPE.itemsize == 18
VISIBLE = 1 << 2


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class SpriteShard:
    """All sprite records of one shard, with per-frame offsets.

    Frame index i (0-based, frame i + 1 of the recording) holds records
    `records[offsets[i]:offsets[i + 1]]`, in the board's list order.
    """

    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            self.meta = json.loads(z.read("meta.json"))
            if self.meta.get("sprite_hw") is None:
                raise ValueError(f"{path}: shard has no sprite lists")
            self.offsets = np.load(io.BytesIO(z.read("sprite_offsets.npy")))
            self.frame_direction = np.load(io.BytesIO(z.read("frame_direction.npy")))
            self.frame_buttons = np.load(io.BytesIO(z.read("frame_buttons.npy")))
            dctx = zstandard.ZstdDecompressor()
            parts = []
            for c in range(self.meta["sprite_chunks"]):
                raw = z.read(f"sprites_{c:05d}.zst")
                parts.append(dctx.decompressobj().decompress(raw))
            buf = b"".join(parts)
        if len(buf) % SPRITE_DTYPE.itemsize:
            raise ValueError(f"{path}: sprite bytes not a multiple of 18")
        self.records = np.frombuffer(buf, dtype=SPRITE_DTYPE)
        self.frames = int(self.meta["frames"])
        if len(self.offsets) != self.frames + 1 or int(self.offsets[-1]) != len(self.records):
            raise ValueError(f"{path}: sprite offsets don't match the records")
        if len(self.frame_direction) != self.frames:
            raise ValueError(f"{path}: per-frame arrays don't match frames")
        self.screen = tuple(self.meta["sprite_screen"])  # (width, height)
        self.game = self.meta["game_id"]

    def frame(self, i):
        return self.records[self.offsets[i] : self.offsets[i + 1]]

    def visible(self, i):
        r = self.frame(i)
        return r[(r["flags"] & VISIBLE) != 0]


def write_sprite_shard(path, game, frame_lists, frame_direction, frame_buttons, screen=(320, 224),
                       chunk_frames=4096):
    """Write a shard holding only the members SpriteShard reads (for the synthetic smoke data)."""
    frames = len(frame_lists)
    counts = np.array([len(r) for r in frame_lists], dtype=np.uint64)
    offsets = np.zeros(frames + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum(counts)
    allrec = np.concatenate(frame_lists) if frames else np.zeros(0, SPRITE_DTYPE)
    cctx = zstandard.ZstdCompressor(level=3)
    chunks = (frames + chunk_frames - 1) // chunk_frames
    meta = {
        "shard_version": 2,
        "source_id": f"synthetic-{game}",
        "game_id": game,
        "fps": 60.0,
        "frameskip": 1,
        "frames": frames,
        "sprite_hw": "synthetic",
        "sprite_screen": list(screen),
        "sprite_chunk_frames": chunk_frames,
        "sprite_chunks": chunks,
        "recording": {"player": "synthetic"},
    }

    def npy(a):
        b = io.BytesIO()
        np.save(b, a)
        return b.getvalue()

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for c in range(chunks):
            lo, hi = int(offsets[c * chunk_frames]), int(offsets[min((c + 1) * chunk_frames, frames)])
            z.writestr(f"sprites_{c:05d}.zst", cctx.compress(allrec[lo:hi].tobytes()))
        z.writestr("sprite_offsets.npy", npy(offsets))
        z.writestr("frame_direction.npy", npy(np.asarray(frame_direction, dtype=np.uint8)))
        z.writestr("frame_buttons.npy", npy(np.asarray(frame_buttons, dtype=np.uint8)))
        z.writestr("meta.json", json.dumps(meta))
