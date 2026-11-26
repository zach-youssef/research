"""Equivalence: the feature extractor and preprocessing against the vendored AdaWorld code paths."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

import features
from features import build_lam, lam_config, lam_z_mu, preprocess

KIND = "equivalence"
WHAT = ("on a small randomly initialised model, lam_z_mu equals LatentActionModel.encode()['z_mu'] exactly "
        "(within 1e-5 when split into batches); "
        "preprocessing equals AdaWorld's dataset.py recipe clamped to [0, 1], with shape (B, 2, 256, 256, 3); "
        "the config matches lam.yaml")


def adaworld_recipe(frames: np.ndarray) -> torch.Tensor:
    """lam/lam/dataset.py at the pinned commit, transcribed: /255, centre crop, bicubic to 256."""
    video = torch.from_numpy(frames).float() / 255.0
    if video.shape[1] != video.shape[2]:
        square_len = min(video.shape[1], video.shape[2])
        h_crop = (video.shape[1] - square_len) // 2
        w_crop = (video.shape[2] - square_len) // 2
        video = video[:, h_crop:h_crop + square_len, w_crop:w_crop + square_len]
    video = rearrange(video, "t h w c -> c t h w")
    video = F.interpolate(video, 256, mode="bicubic")
    return rearrange(video, "c t h w -> t h w c")


def run() -> str:
    cfg = lam_config()
    want = {"image_channels": 3, "lam_model_dim": 1024, "lam_latent_dim": 32, "lam_patch_size": 16,
            "lam_enc_blocks": 16, "lam_dec_blocks": 16, "lam_num_heads": 16}
    assert cfg == want, cfg
    torch.manual_seed(0)
    small = dict(want, lam_model_dim=64, lam_latent_dim=8, lam_enc_blocks=2, lam_dec_blocks=2, lam_num_heads=4)
    model = build_lam(small).eval()
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (5, 210, 160, 3), dtype=np.uint8)
    full = preprocess(frames, "full", torch.device("cpu"))
    crop = preprocess(frames, "crop", torch.device("cpu"))
    assert full.shape == (5, 256, 256, 3) and crop.shape == (5, 256, 256, 3)
    ref = adaworld_recipe(frames)
    overshoot = float(torch.maximum(-ref.min(), ref.max() - 1).clamp_min(0))
    assert torch.equal(crop, ref.clamp(0, 1)), "crop preprocessing differs from AdaWorld's recipe"
    for x in (full, crop):
        assert float(x.min()) >= 0 and float(x.max()) <= 1
    videos = features.pairs_of(full)
    assert videos.shape == (4, 2, 256, 256, 3)
    with torch.no_grad():
        direct = model.encode(videos)["z_mu"]
    model.mu_record = None
    mine = lam_z_mu(model, videos, batch=4)
    assert torch.equal(mine, direct), float((mine - direct).abs().max())
    # split batches change float summation order only
    split = lam_z_mu(model, videos, batch=3)
    split_diff = float((split - direct).abs().max())
    assert split_diff < 1e-5, split_diff
    return (f"z_mu identical (max diff 0) on 4 pairs in one batch, {split_diff:.0e} with split batches; crop preprocessing identical to AdaWorld's recipe "
            f"clamped to [0, 1] (recipe overshoot on random frames {overshoot:.2f}), shapes (B, 2, 256, 256, 3), "
            "values in [0, 1], config = lam.yaml")
