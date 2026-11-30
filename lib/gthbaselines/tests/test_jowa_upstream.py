"""Upstream JOWA loaded from the pinned clone, with the real JOWA-40M weights (check.sh sets
the GTHB_* variables)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gthbaselines import _jowa_upstream, jowa_weights


def env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is unset: run lib/gthbaselines/check.sh")
    return value


def test_refuses_a_clone_at_another_commit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a git checkout"):
        _jowa_upstream.check_clone(tmp_path)


def test_builds_and_loads_jowa_40m() -> None:
    jowa = Path(env("GTHB_JOWA_DIR"))
    weights = Path(env("GTHB_JOWA_WEIGHTS"))
    _jowa_upstream.install(jowa)
    tokenizer, model = _jowa_upstream.build(jowa, "JOWA_40M")
    skipped = _jowa_upstream.load(
        tokenizer,
        model,
        jowa_weights.verified(weights, "tokenizer.pt")[0],
        jowa_weights.verified(weights, "JOWA_40M.pt")[0],
    )
    assert skipped and all(name.endswith(".attn.mask") for name in skipped)
    model.eval()
    # functorch's ensemble keeps the Q heads' MLPs in training mode through .eval().
    ensembles = [m for m in model.modules() if hasattr(m, "vmap")]
    assert all(e.vmap.__wrapped__.stateless_model.training for e in ensembles)
    assert _jowa_upstream.set_q_dropout(model, False) == 2
    assert not any(e.vmap.__wrapped__.stateless_model.training for e in ensembles)


# The tokenizer's LPIPS loss, from tokenizer.pt's lpips.* keys (patch 3).

VGG_POOLS = {4, 9, 16, 23}  # torchvision vgg16.features' max-pools before relu5_3
VGG_TAPS = (3, 8, 15, 22, 29)  # relu1_2 .. relu5_3, the five LPIPS feature maps


def reference_lpips(saved: dict, x, y):
    """LPIPS (Zhang et al. 2018, VGG16, as taming-transformers computes it) written with
    torch.nn.functional over the checkpoint's raw tensors, sharing no code with upstream."""
    import torch
    import torch.nn.functional as F

    lp = {k.split("lpips.", 1)[1]: v for k, v in saved.items() if ".lpips." in "." + k}
    convs = {int(k.split(".")[2]): k.rsplit(".", 1)[0] for k in lp if k.startswith("net.slice")}

    def features(image):
        h = (image.repeat_interleave(3, dim=1) - lp["scaling_layer.shift"]) / lp["scaling_layer.scale"]
        out = []
        for index in range(30):
            if index in convs:
                h = F.conv2d(h, lp[convs[index] + ".weight"], lp[convs[index] + ".bias"], padding=1)
            elif index in VGG_POOLS:
                h = F.max_pool2d(h, 2, 2)
            else:
                h = F.relu(h)
            if index in VGG_TAPS:
                out.append(h)
        return out

    total = 0
    for k, (a, b) in enumerate(zip(features(x), features(y))):
        a = a / (a.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
        b = b / (b.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
        total = total + F.conv2d((a - b) ** 2, lp[f"lin{k}.model.1.weight"]).mean([2, 3], keepdim=True)
    return total


def fixed_pair():
    """Two 84x84 gray batches in [-1, 1] (the tokenizer's preprocessed range): random frames,
    and the same frames with noise, so the pairs span far and near."""
    import torch

    g = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 84, 84, generator=g) * 2 - 1
    y = torch.cat([torch.rand(1, 1, 84, 84, generator=g) * 2 - 1, x[1:] + 0.1 * torch.randn(2, 1, 84, 84, generator=g)])
    return x, y.clamp(-1, 1)


@pytest.fixture(scope="module")
def tokenizer_file() -> Path:
    return jowa_weights.verified(Path(env("GTHB_JOWA_WEIGHTS")), "tokenizer.pt")[0]


@pytest.fixture
def tokenizer(tokenizer_file: Path, monkeypatch: pytest.MonkeyPatch):
    """The tokenizer built and loaded with every socket refused: no VGG fetch."""
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("network access while building the tokenizer")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    _jowa_upstream.install(Path(env("GTHB_JOWA_DIR")))
    tokenizer = _jowa_upstream.build_tokenizer(Path(env("GTHB_JOWA_DIR")))
    _jowa_upstream.load_tokenizer(tokenizer, tokenizer_file)
    return tokenizer


def test_lpips_equals_the_reference_without_network(tokenizer, tokenizer_file: Path) -> None:
    import torch

    saved = torch.load(tokenizer_file, map_location="cpu", weights_only=True)
    x, y = fixed_pair()
    with torch.no_grad():
        got = tokenizer.lpips.eval()(x, y)
        want = reference_lpips(saved, x, y)
        same = tokenizer.lpips(x, x)
    assert got.shape == (3, 1, 1, 1)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert float(got[0]) > float(got[1]) > 0  # unrelated frames are farther than noisy ones
    assert float(same.abs().max()) < 1e-6
    # An untrained LPIPS (built, not loaded) gives other values: the keys are what's used.
    fresh = _jowa_upstream.build_tokenizer(Path(env("GTHB_JOWA_DIR"))).lpips.eval()
    with torch.no_grad():
        assert not torch.allclose(fresh(x, y), want, rtol=1e-3)


def test_lpips_is_frozen_and_passes_gradients(tokenizer) -> None:
    import torch

    _jowa_upstream.set_lpips_dropout(tokenizer, "off")
    tokenizer.train()
    x, y = fixed_pair()
    y = y.clone().requires_grad_(True)
    tokenizer.lpips(x, y).mean().backward()
    assert y.grad is not None and float(y.grad.abs().sum()) > 0
    assert all(not p.requires_grad and p.grad is None for p in tokenizer.lpips.parameters())
    # The tokenizer's own loss trains the encoder and decoder through it.
    batch = {"observations": (x[:, None] + 1) / 2}
    loss = tokenizer.compute_loss(batch).loss_total
    loss.backward()
    assert tokenizer.encoder.conv_in.weight.grad is not None
    assert tokenizer.decoder.conv_out.weight.grad is not None
    assert all(p.grad is None for p in tokenizer.lpips.parameters())


def test_lpips_dropout_modes(tokenizer, tokenizer_file: Path) -> None:
    import torch

    saved = torch.load(tokenizer_file, map_location="cpu", weights_only=True)
    x, y = fixed_pair()
    want = reference_lpips(saved, x, y)

    # Upstream's: tokenizer.train() puts the LPIPS in training mode, dropout live.
    _jowa_upstream.set_lpips_dropout(tokenizer, "upstream")
    tokenizer.train()
    assert tokenizer.lpips.training
    torch.manual_seed(0)
    with torch.no_grad():
        assert not torch.allclose(tokenizer.lpips(x, y), want, rtol=1e-3)
    tokenizer.eval()
    with torch.no_grad():
        torch.testing.assert_close(tokenizer.lpips(x, y), want, rtol=1e-5, atol=1e-6)

    # Off: eval mode whatever the tokenizer's, so the loss is the reference in training.
    tokenizer.train()
    _jowa_upstream.set_lpips_dropout(tokenizer, "off")
    assert tokenizer.training and not tokenizer.lpips.training
    tokenizer.eval()
    tokenizer.train()
    assert not tokenizer.lpips.training
    with torch.no_grad():
        torch.testing.assert_close(tokenizer.lpips(x, y), want, rtol=1e-5, atol=1e-6)

    # And back to upstream's, following the tokenizer's mode again.
    _jowa_upstream.set_lpips_dropout(tokenizer, "upstream")
    assert tokenizer.lpips.training
    with pytest.raises(ValueError, match="'upstream' or 'off'"):
        _jowa_upstream.set_lpips_dropout(tokenizer, "on")


def test_lpips_dropout_off_stays_with_its_instance(tokenizer) -> None:
    """A deepcopy or pickle of an "off" tokenizer gets its own override, bound to itself."""
    import copy
    import pickle

    _jowa_upstream.set_lpips_dropout(tokenizer, "off")
    copied = copy.deepcopy(tokenizer)
    lpips_copy = pickle.loads(pickle.dumps(tokenizer.lpips))
    _jowa_upstream.set_lpips_dropout(tokenizer, "upstream")
    tokenizer.train()
    assert tokenizer.lpips.training
    copied.train()
    lpips_copy.train()
    assert tokenizer.lpips.training  # the copies' train() didn't reach the original
    assert copied.training and not copied.lpips.training and not lpips_copy.training
    copied.eval()
    assert tokenizer.lpips.training
    tokenizer.eval()

