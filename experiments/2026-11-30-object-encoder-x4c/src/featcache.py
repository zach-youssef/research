"""The DINOv2 feature cache on disk: an .npy file (np.load(path, mmap_mode="r") opens it as a
memory-mapped array) that is never held in RAM.

It is written row block by row block and read one batch of rows at a time with explicit seeks
and reads into a fresh buffer, rather than by indexing a memory map: pages of a map that a
random-access training loop touches stay in the process's resident set (macOS counts them, and
so does the Windows working set), which would let the cache (4.3 GB) creep into the memory the
guard watches. Reads go through the OS page cache either way.
"""

import os

import numpy as np

MAX_ABS_FP16 = 65504.0


class NonFiniteFeatures(RuntimeError):
    pass


class FeatureCacheWriter:
    def __init__(self, path, shape, dtype=np.float16):
        self.path = path
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.n = 0
        self.f = open(path, "wb")
        np.lib.format.write_array_header_1_0(self.f, {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": self.shape})

    def append(self, rows):
        rows = np.asarray(rows)
        if rows.shape[1:] != self.shape[1:]:
            raise ValueError("feature cache rows %s, expected %s" % (rows.shape[1:], self.shape[1:]))
        if not np.isfinite(rows).all() or np.abs(rows).max(initial=0) > MAX_ABS_FP16:
            raise NonFiniteFeatures("feature cache: non-finite or out-of-range (|x| > %g) values in rows %d..%d" % (MAX_ABS_FP16, self.n, self.n + len(rows) - 1))
        out = rows.astype(self.dtype)
        if not np.isfinite(out).all():
            raise NonFiniteFeatures("feature cache: rows %d..%d overflow %s" % (self.n, self.n + len(rows) - 1, self.dtype))
        self.f.write(np.ascontiguousarray(out).tobytes())
        self.n += len(rows)

    def close(self):
        self.f.close()
        if self.n != self.shape[0]:
            raise ValueError("feature cache: wrote %d rows of %d" % (self.n, self.shape[0]))


class FeatureCache:
    """Read-only access to rows of the cache by index, one batch at a time."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        version = np.lib.format.read_magic(self.f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(self.f)
        if fortran:
            raise ValueError("feature cache: Fortran order not supported")
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.offset = self.f.tell()
        self.row_shape = self.shape[1:]
        self.row_bytes = int(np.prod(self.row_shape)) * self.dtype.itemsize
        if os.path.getsize(path) != self.offset + self.shape[0] * self.row_bytes:
            raise ValueError("feature cache %s: size doesn't match its header" % path)

    def __len__(self):
        return self.shape[0]

    def rows(self, ids):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        out = np.empty((len(ids),) + self.row_shape, self.dtype)
        for i, r in enumerate(ids):
            if not 0 <= r < self.shape[0]:
                raise IndexError(r)
            self.f.seek(self.offset + int(r) * self.row_bytes)
            buf = self.f.read(self.row_bytes)
            out[i] = np.frombuffer(buf, self.dtype).reshape(self.row_shape)
        return out

    def close(self):
        self.f.close()
