"""check_shard_io: the single-call zstd chunk decode (shard_io._decompress) and the CRC retry (Shard._read).

1. A chunk with its content size in the frame header decodes to the original bytes, with or
   without the expected size passed.
2. A chunk written without a content size decodes when the expected size is passed, and is
   refused (ValueError) without it.
3. A chunk whose length differs from the expected size is refused, whichever way it was written.
4. The CRC retry (Shard._read): a read whose CRC check fails once (a transient bad read) is
   retried on a reopened zip and returns the member's bytes, logged once to the retry log; a
   member that is corrupt on disk fails the retry too and raises BadZipFile after one logged
   retry; reads that succeed log nothing.
"""

import os
import tempfile
import zipfile

import numpy as np
import zstandard

import shard_io


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def write_zip(path, data):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("frames_00000.zst", data)


def view(path, zf=None):
    sh = shard_io.Shard.__new__(shard_io.Shard)
    sh.path = path
    sh._zip = zf if zf is not None else zipfile.ZipFile(path)
    return sh


class FlakyZip:
    """A zip handle whose first read fails its CRC check, as the transient bad read did."""

    def __init__(self, path):
        self.inner = zipfile.ZipFile(path)
        self.reads = 0

    def read(self, name):
        self.reads += 1
        if self.reads == 1:
            raise zipfile.BadZipFile("Bad CRC-32 for file %r" % name)
        return self.inner.read(name)

    def close(self):
        self.inner.close()


def check_crc_retry():
    data = np.random.default_rng(1).integers(0, 256, 4096, dtype=np.uint8).tobytes()
    old = os.environ.get(shard_io.RETRY_LOG_ENV)
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "retries.jsonl")
        os.environ[shard_io.RETRY_LOG_ENV] = log
        try:
            good = os.path.join(tmp, "good.npz")
            write_zip(good, data)
            sh = view(good)
            assert sh._read("frames_00000.zst") == data and shard_io.read_retries(log) == []
            sh._zip.close()
            # Transient: the first read fails, the retry on a reopened zip succeeds.
            flaky = FlakyZip(good)
            sh = view(good, flaky)
            assert sh._read("frames_00000.zst") == data
            assert sh._zip is not flaky and flaky.reads == 1
            r = shard_io.read_retries(log)
            assert len(r) == 1 and r[0]["member"] == "frames_00000.zst" and r[0]["shard"] == "good.npz" and "CRC" in r[0]["error"], r
            sh._zip.close()
            # On disk: one byte of the stored member flipped; the retry fails too and raises.
            bad = os.path.join(tmp, "bad.npz")
            write_zip(bad, data)
            with zipfile.ZipFile(bad) as z:
                info = z.getinfo("frames_00000.zst")
            with open(bad, "r+b") as f:
                f.seek(info.header_offset + 26)
                n, m = np.frombuffer(f.read(4), dtype="<u2")
                at = info.header_offset + 30 + int(n) + int(m) + 100
                f.seek(at)
                b = f.read(1)
                f.seek(at)
                f.write(bytes([b[0] ^ 0xFF]))
            sh = view(bad)
            try:
                sh._read("frames_00000.zst")
                raise AssertionError("a corrupt member was read")
            except zipfile.BadZipFile:
                pass
            sh._zip.close()
            assert len(shard_io.read_retries(log)) == 2
        finally:
            if old is None:
                os.environ.pop(shard_io.RETRY_LOG_ENV, None)
            else:
                os.environ[shard_io.RETRY_LOG_ENV] = old
    assert shard_io.read_retries(None) == [] and shard_io.read_retries(os.path.join(tempfile.gettempdir(), "x4b-no-such-log")) == []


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
    check_crc_retry()
    return "ok"
