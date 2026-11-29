"""Feature extractors: AdaWorld latent actions, Wan2.1 VAE frame differences, raw pixel differences."""
from __future__ import annotations

import hashlib
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

VENDOR = Path(__file__).resolve().parent / "vendor" / "adaworld"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from lam.modules import LatentActionModel  # noqa: E402
from lam.modules import blocks as _lam_blocks  # noqa: E402
from lam.modules.blocks import unpatchify  # noqa: E402


def _pos_enc_forward(self, x):
    # Upstream: x + self.pos_enc[:x.shape[2]].cuda(). Same sum, on the input's device.
    return x + self.pos_enc[: x.shape[2]].to(x.device)


_lam_blocks.PositionalEncoding.forward = _pos_enc_forward

ADAWORLD_REPO = "Little-Podi/AdaWorld"
ADAWORLD_REV = "ae42b514c30fe80d9384528dcdd0f19e8d8a3909"
WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_REV = "0fad780a534b6463e45facd96134c9f345acfa5b"
RES = 256


def lam_config() -> dict:
    """The model section of the vendored lam.yaml (flat `key: int` lines)."""
    text = (VENDOR / "lam.yaml").read_text(encoding="utf-8")
    cfg = {k: int(v) for k, v in re.findall(r"^\s+(image_channels|lam_\w+):\s*(\d+)\s*$", text, re.M)}
    return cfg


def build_lam(cfg: dict | None = None) -> LatentActionModel:
    cfg = cfg or lam_config()
    return LatentActionModel(
        in_dim=cfg["image_channels"], model_dim=cfg["lam_model_dim"], latent_dim=cfg["lam_latent_dim"],
        patch_size=cfg["lam_patch_size"], enc_blocks=cfg["lam_enc_blocks"], dec_blocks=cfg["lam_dec_blocks"],
        num_heads=cfg["lam_num_heads"],
    )


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_released_lam(device: torch.device) -> tuple[LatentActionModel, dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(ADAWORLD_REPO, "lam.ckpt", revision=ADAWORLD_REV)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    sd = {k[len("lam."):]: v for k, v in sd.items() if k.startswith("lam.")}
    model = build_lam()
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    info = {"repo": ADAWORLD_REPO, "revision": ADAWORLD_REV, "file": "lam.ckpt", "sha256": sha256_file(path),
            "params": sum(p.numel() for p in model.parameters())}
    return model, info


# ---------------------------------------------------------------- preprocessing

def preprocess(frames: np.ndarray, mode: str, device: torch.device) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> float (N, 256, 256, 3), AdaWorld's recipe.

    AdaWorld (lam/lam/dataset.py): divide by 255, centre-crop to a square, then
    F.interpolate(..., 256, mode="bicubic") on a (c, t, h, w) tensor. AdaWorld doesn't clamp the
    bicubic overshoot; the plan fixes the encoder input to [0, 1], so this clamps after resizing.
    mode "full" skips the crop and stretches the whole frame to 256 x 256; mode "crop" keeps it.
    """
    x = torch.from_numpy(frames).to(device).float() / 255.0
    if mode == "crop":
        h, w = x.shape[1], x.shape[2]
        s = min(h, w)
        hc, wc = (h - s) // 2, (w - s) // 2
        x = x[:, hc:hc + s, wc:wc + s]
    elif mode != "full":
        raise ValueError(mode)
    x = rearrange(x, "t h w c -> c t h w")
    x = F.interpolate(x, (RES, RES), mode="bicubic").clamp(0.0, 1.0)
    return rearrange(x, "c t h w -> t h w c")


def pairs_of(x: torch.Tensor) -> torch.Tensor:
    """(T+1, H, W, C) -> (T, 2, H, W, C) consecutive pairs."""
    return torch.stack([x[:-1], x[1:]], dim=1)


def _autocast(device: torch.device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


@torch.no_grad()
def lam_z_mu(model: LatentActionModel, videos: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """videos (B, 2, 256, 256, 3) -> z_mu (B, latent) float32, eval mode."""
    out = []
    dev = next(model.parameters()).device
    for i in range(0, videos.shape[0], batch):
        with _autocast(dev):
            z = model.encode(videos[i:i + batch].to(dev))["z_mu"]
        model.mu_record = None  # upstream accumulates every eval z_mu; don't
        out.append(z.float())
    return torch.cat(out)


@torch.no_grad()
def lam_recon_psnr(model: LatentActionModel, videos: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
    """Per-pair PSNR (dB) of the decoder's frame t+1, with each pair's own latent, or with the given
    latents z (B, latent) in its place (as LatentActionModel.forward, eval mode)."""
    dev = next(model.parameters()).device
    videos = videos.to(dev)
    B, _, H, W, _ = videos.shape
    with _autocast(dev):
        enc = model.encode(videos)
        model.mu_record = None
        if z is None:
            z = enc["z_rep"]  # = z_mu in eval mode, (B, 1, 1, latent)
        else:
            z = z.to(dev).reshape(B, 1, 1, -1)
        vp = model.patch_up(enc["patches"][:, :-1])
        ap = model.action_up(z)
        recon = torch.sigmoid(model.decoder(vp + ap))
    recon = unpatchify(recon.float(), model.patch_size, H, W).clamp(0, 1)
    gt = videos[:, 1:].float().clamp(0, 1)
    mse = ((recon - gt) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-12))


# ---------------------------------------------------------------- Wan2.1 VAE

def load_wan_vae(device: torch.device):
    from diffusers import AutoencoderKLWan
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(WAN_REPO, "vae/diffusion_pytorch_model.safetensors", revision=WAN_REV)
    vae = AutoencoderKLWan.from_pretrained(WAN_REPO, subfolder="vae", revision=WAN_REV, torch_dtype=torch.float32)
    vae.eval().to(device)
    info = {"repo": WAN_REPO, "revision": WAN_REV, "file": "vae/diffusion_pytorch_model.safetensors",
            "sha256": sha256_file(path), "params": sum(p.numel() for p in vae.parameters())}
    return vae, info


@torch.no_grad()
def wan_means(vae, frames: torch.Tensor, batch: int = 8) -> torch.Tensor:
    """frames (N, 256, 256, 3) in [0, 1] -> posterior means (N, 16, 32, 32), each frame a one-frame clip."""
    dev = next(vae.parameters()).device
    out = []
    for i in range(0, frames.shape[0], batch):
        x = rearrange(frames[i:i + batch].to(dev), "n h w c -> n c 1 h w") * 2 - 1
        out.append(vae.encode(x).latent_dist.mean[:, :, 0].float())
    return torch.cat(out)


def wan_diff_features(means: torch.Tensor) -> torch.Tensor:
    """(T+1, 16, 32, 32) means -> (T, 4096): difference of consecutive frames, 2 x 2 average-pooled."""
    d = means[1:] - means[:-1]
    return F.avg_pool2d(d, 2).flatten(1)


# ---------------------------------------------------------------- raw pixels

GREY = (0.299, 0.587, 0.114)


def pixdiff_features(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 (T+1, H, W, 3) -> (T, 4096): greyscale, area-resized to 64 x 64, consecutive difference."""
    x = torch.from_numpy(frames).to(device).float() / 255.0
    g = (x * torch.tensor(GREY, device=device)).sum(-1, keepdim=True)
    g = F.interpolate(rearrange(g, "n h w c -> n c h w"), (64, 64), mode="area")[:, 0]
    return (g[1:] - g[:-1]).flatten(1)
