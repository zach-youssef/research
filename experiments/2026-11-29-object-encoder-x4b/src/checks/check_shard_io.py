"""check_shard_io: the single-call zstd chunk decode (shard_io._decompress).

1. A chunk with its content size in the frame header decodes to the original bytes, with or
   without the expected size passed.
2. A chunk written without a content size decodes when the expected size is passed, and is
   refused (ValueError) without it.
3. A chunk whose length differs from the expected size is refused, whichever way it was written.
"""

import numpy as np
import zstandard

import shard_io


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def run():
    raw = np.random.default_rng(0).integers(0, 8, 3 * 2**20, dtype=np.uint8).tobytes()
    sized = zstandard.ZstdCompressor(level=3).compress(raw)
    unsized = zstandard.ZstdCompressor(level=3, write_content_size=False).compress(raw)
    assert zstandard.get_frame_parameters(unsized).content_size in (0, zstandard.CONTENTSIZE_UNKNOWN)
    assert shard_io._decompress(sized) == raw and shard_io._decompress(sized, len(raw)) == raw
    assert shard_io._decompress(unsized, len(raw)) == raw
    assert raises(lambda: shard_io._decompress(unsized))
    assert raises(lambda: shard_io._decompress(sized, len(raw) - 1))
    assert raises(lambda: shard_io._decompress(unsized, len(raw) - 1))
    assert raises(lambda: shard_io._decompress(unsized, len(raw) + 1))
    return "ok"
