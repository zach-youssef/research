"""Shard access through the harness reader: the cached reads return the shard's data, and the
CRC retry (X4b's check_shard_io, part 4) recovers a transient bad read, fails a corrupt member,
keeps the old reader when the reopen fails, and logs each outcome."""

import os
import zipfile

import numpy as np
import pytest

from gthrun import shards
from helpers import FlakyZip, flip_member_byte, write_shard


@pytest.fixture
def log(tmp_path, monkeypatch):
    p = str(tmp_path / "retries.jsonl")
    monkeypatch.setenv(shards.RETRY_LOG_ENV, p)
    return p


def open_shard(path, **k):
    return shards.Shard(path, **dict({"frame_chunks": 2, "sprite_chunks": 2, "mask_chunks": 2}, **k))


def test_reads_match_what_was_written(tmp_path, log):
    p = str(tmp_path / "s.npz")
    ref = write_shard(p)
    with open_shard(p) as sh:
        assert len(sh) == 10 and sh.chunk_samples == 4
        for s in range(10):
            assert np.array_equal(sh.frame(s), ref["frames"][s])
            assert np.array_equal(sh.sprite_mask(s), ref["masks"][s])
            o = ref["offsets"]
            assert np.array_equal(sh.sample_sprites(s), ref["sprites"][int(o[s]) : int(o[s + 1])])
            assert np.array_equal(sh.sample_sprites(s), sh.harness.sample_sprites(s))
        assert sh.frames(1) is sh.frames(1)  # cached
        assert sh.cache_bytes() == (2 * 4 * 6 * 8 * 3, 2 * 4 * 5 * 3 * 2)
    assert shards.read_retries(log) == []


def test_cache_sizes_are_required_and_bounded(tmp_path):
    p = str(tmp_path / "s.npz")
    write_shard(p)
    with pytest.raises(TypeError):
        shards.Shard(p)
    with pytest.raises(ValueError):
        open_shard(p, frame_chunks=0)
    with open_shard(p, frame_chunks=1) as sh:
        a = sh.frames(0)
        sh.frames(1)
        assert sh.frames(0) is not a  # evicted
        assert len(sh._frames.d) == 1


def test_transient_bad_read_is_retried(tmp_path, log):
    p = str(tmp_path / "good.npz")
    ref = write_shard(p)
    sh = open_shard(p)
    old = sh.harness
    flaky = FlakyZip(old._npz.zip)
    old._npz.zip = flaky
    assert np.array_equal(sh.frames(0), ref["frames"][:4])
    assert sh.harness is not old and flaky.opens == 1
    r = shards.read_retries(log)
    assert len(r) == 1 and r[0]["member"] == "frames_00000.zst" and r[0]["shard"] == "good.npz" and "CRC" in r[0]["error"] and r[0]["outcome"] == "ok" and "retry_error" not in r[0], r
    sh.close()


def test_failed_reopen_keeps_the_old_reader(tmp_path, log):
    p = str(tmp_path / "good.npz")
    write_shard(p)
    sh = open_shard(p)
    old = sh.harness
    old._npz.zip = FlakyZip(old._npz.zip)
    sh.path = str(tmp_path / "gone.npz")
    with pytest.raises(FileNotFoundError):
        sh.frames(0)
    assert sh.harness is old
    r = shards.read_retries(log)
    assert len(r) == 1 and r[0]["outcome"] == "failed" and "retry_error" in r[0], r
    sh.path = p
    assert sh.harness.frames(0).shape == (4, 6, 8, 3)  # the old reader still works
    sh.close()


def test_corrupt_member_fails_the_retry(tmp_path, log):
    p = str(tmp_path / "bad.npz")
    write_shard(p)
    flip_member_byte(p, "frames_00001.zst")
    with open_shard(p) as sh:
        assert sh.frames(0).shape == (4, 6, 8, 3)  # other members read
        with pytest.raises(zipfile.BadZipFile):
            sh.frames(1)
    r = shards.read_retries(log)
    assert len(r) == 1 and r[0]["outcome"] == "failed" and "CRC" in r[0]["retry_error"] and r[0]["shard"] == "bad.npz", r
    sm = shards.retry_summary(log)
    assert (sm["count"], sm["ok"], sm["failed"]) == (1, 0, 1) and sm["log"] == r


def test_summaries_without_a_log(tmp_path):
    assert shards.retry_summary(None) == {"count": 0, "ok": 0, "failed": 0, "log": []}
    assert shards.read_retries(str(tmp_path / "none.jsonl")) == []


def test_sha256_file(tmp_path):
    import hashlib

    p = tmp_path / "f"
    p.write_bytes(os.urandom(5000))
    assert shards.sha256_file(str(p), bufsize=1000) == hashlib.sha256(p.read_bytes()).hexdigest()
