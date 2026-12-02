"""The frozen recognizer (plan.md, Method, "Model" target 1 and Stage 0's probe).

DINOv2 ViT-S/14 with registers (`dinov2_vits14_reg`), built from the hub code pinned in run.sh
(DINOV2_CODE) with weights from TORCH_HOME. A frame upsampled so a 14 px patch covers `stride`
native px: stride 5 -> 896x616 input (64x44 patches), stride 10 -> 448x308 (32x22).

The smoke replaces it with a randomly initialised tiny conv net with the same interface.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from featcache import NonFiniteFeatures

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PATCH = 14
DIM = 384


def grid_for(stride, h=224, w=320):
    """Patch grid (gh, gw) for native frames h x w at `stride` native px per patch."""
    return h // stride, w // stride  # 44x64 at 5 (896x616 input), 22x32 at 10 (448x308)


def load_dinov2(code_dir, name="dinov2_vits14_reg"):
    """The hub model by name, falling back to dinov2_vits14 when the name isn't in the hub code
    (the run brief's check). Returns (model, name used)."""
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from dinov2.hub import backbones

    if not hasattr(backbones, name):
        print("recognizer: %s not in the hub code, falling back to dinov2_vits14" % name, flush=True)
        name = "dinov2_vits14"
    model = getattr(backbones, name)(pretrained=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cpu_pos_encoding(model)
    return model, name


def cpu_pos_encoding(model):
    """DINOv2 resizes its position embedding with antialiased bicubic interpolation, which MPS
    doesn't implement. The result depends only on the input size and the (frozen) embedding,
    so compute it on CPU with the model's own method and cache it per size and device."""
    orig = type(model).interpolate_pos_encoding
    cache = {}

    def interp(x, w, h):
        key = (x.shape[1], w, h, x.dtype, str(x.device))
        if key not in cache:
            probe = torch.empty(1, x.shape[1], x.shape[2], dtype=x.dtype)
            pe = model.pos_embed
            model.pos_embed = nn.Parameter(pe.detach().cpu(), requires_grad=False)
            try:
                cache[key] = orig(model, probe, w, h).to(x.device)
            finally:
                model.pos_embed = pe
        return cache[key]

    model.interpolate_pos_encoding = interp
    # The cached path must equal the model's own on CPU at the run's sizes (strides 5, 10);
    # DINOv2 passes (w, h) = (x.shape[2], x.shape[3]), i.e. (height, width) of the input.
    for gh, gw in (grid_for(5), grid_for(10)):
        x = torch.zeros(1, gh * gw + 1, model.embed_dim)
        assert torch.equal(interp(x, gh * PATCH, gw * PATCH), orig(model, x, gh * PATCH, gw * PATCH))


class TinyRecognizer(nn.Module):
    """Smoke stand-in: random conv net, 14 px patches, DIM-d."""

    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.conv = nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.02)
            self.conv.bias.zero_()

    def forward_features(self, x):
        f = self.conv(x)
        return {"x_norm_patchtokens": f.flatten(2).transpose(1, 2)}


def patch_features(model, frames, stride, device, dtype=torch.float16):
    """frames uint8 [N, H, W, 3] -> float32 numpy [N, gh, gw, DIM] patch features."""
    n, h, w, _ = frames.shape
    gh, gw = grid_for(stride, h, w)
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(gh * PATCH, gw * PATCH), mode="bilinear", align_corners=False)
    x = (x - MEAN.to(device)) / STD.to(device)
    use = dtype if device != "cpu" else torch.float32
    with torch.no_grad():
        m = model.to(device=device, dtype=use)
        f = m.forward_features(x.to(use))["x_norm_patchtokens"]
    out = f.float().reshape(n, gh, gw, DIM).cpu().numpy()
    if not np.isfinite(out).all():
        # fp16 on the GPU can overflow inside the network; fail loudly rather than cache inf/nan.
        raise NonFiniteFeatures("recognizer: %d non-finite patch features in a batch of %d frames (%s, %s)" % (int((~np.isfinite(out)).sum()), n, device, use))
    return out


def patch_labels(owner, n_list, stride):
    """Per patch at `stride`: True when it holds any visible sprite pixel (owner code 1..n)."""
    o = owner.astype(np.int64)
    fg = ((o >= 1) & (o <= n_list)).astype(np.float32)
    h, w = fg.shape
    gh, gw = grid_for(stride, h, w)
    t = torch.from_numpy(fg)[None, None]
    # Each patch covers [i*h/gh, (i+1)*h/gh) native rows; adaptive max pooling is exactly that.
    return F.adaptive_max_pool2d(t, (gh, gw))[0, 0].numpy() > 0


def require_finite(x, what):
    if not np.isfinite(x).all():
        raise NonFiniteFeatures("%s: %d non-finite values of %d" % (what, int((~np.isfinite(x)).sum()), x.size))
    return x


class PCA:
    """PCA by SVD in float64, with explicit finiteness checks on inputs and outputs.

    The RuntimeWarnings the first full run logged at the projection ("divide by zero / overflow
    / invalid value encountered in matmul", also inside sklearn) were spurious: numpy 2.0.2's
    macOS wheels use Accelerate, whose matmul leaves floating-point exception flags set on
    finite inputs (they reproduce on a 10000x384 @ 384x64 product of standard normals, which
    matches einsum to 1e-13), and the 4.3 GB cache that run wrote held no non-finite value
    (max |x| 26.8). The projection therefore runs with those flags ignored and checks the
    values themselves, which fails loudly on any real inf or nan, on every platform.
    """

    def __init__(self, k):
        self.k = k

    def fit(self, x):
        x = require_finite(np.asarray(x, np.float64), "PCA fit input")
        self.mean = x.mean(0)
        u, s, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.components = require_finite(vt[: self.k], "PCA components")
        self.explained = float((s[: self.k] ** 2).sum() / (s ** 2).sum())
        return self

    def transform(self, x):
        x = require_finite(np.asarray(x, np.float64), "PCA projection input")
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            z = (x - self.mean) @ self.components.T
        return require_finite(z, "PCA projection output").astype(np.float32)


def env_dinov2_code():
    return os.environ.get("DINOV2_CODE", "")
