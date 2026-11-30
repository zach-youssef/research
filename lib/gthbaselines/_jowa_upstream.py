"""Upstream JOWA (github.com/CJReinforce/JOWA at JOWA_COMMIT, GPL-3.0) loaded for inference,
and the pieces fine-tuning it needs (the tokenizer's LPIPS loss).

The clone is never edited and never vendored: `check.sh` fetches it under ``runs/`` and
`install` patches it at import time (and `build`, patch 6, while building). The patches, each with its reason (the first four come
from the experiment ``2026-11-24-jowa-mac-smoke``, ``src/jowa_patch.py``):

1. ``gym``: upstream imports gym 0.19, which has no arm64 wheels. Only a type annotation in
   ``envs/world_model_env.py`` touches it, so ``gym`` is aliased to gymnasium.
2. ``envs``: its ``__init__`` imports upstream's Atari env wrapper, multiprocess env and
   gym 0.19 spaces, none of which inference needs; ``envs`` is registered as a bare package
   over the clone's directory so only ``envs.world_model_env`` loads.
3. LPIPS: the tokenizer builds a VGG16 LPIPS loss (training only) whose constructor downloads
   ~0.5 GB of pretrained VGG weights. The same architecture is built without downloading; the
   values come from ``tokenizer.pt``, which stores the ``lpips.*`` keys (the VGG16 features
   and the five ``lin`` layers), so `load_tokenizer` gives a tokenizer whose
   ``compute_loss`` perceptual term is upstream's trained LPIPS, with no network access
   (tested against a functional reimplementation from the raw keys). `set_lpips_dropout`
   picks the dropout mode of that loss in training.
4. Checkpoints lack the ``transformer.blocks.N.attn.mask`` buffers (trained with flash-attn,
   which has no mask buffer); the mask is the deterministic tril built at init, so `load`
   skips those keys and fails on any other missing key.
5. MPS empty slices: ``Head.forward`` runs a head on a zero-length slice for heads that apply
   to no token of a short input; MPS asserts inside relu on an empty tensor, so the head runs
   on one row and the result is cut back to zero rows (the same shape on every device).
6. Orthogonal init: the tokenizer's ``init_tokenizer_weights`` calls ``nn.init.orthogonal_``,
   whose QR (Accelerate's LAPACK, torch 2.14.1 on macOS 26 arm64) corrupts the heap or faults
   for the 512 x 576 weight in most fresh processes (42 of 60 runs of a bare
   ``orthogonal_(torch.empty(512, 576))`` crashed; the other shapes never did). `load`
   overwrites every tokenizer parameter, so `build` leaves those tensors uninitialised instead.

One upstream behaviour is kept but made switchable (`set_q_dropout`): the Q heads are
``utils.Ensemble``s built with functorch's ``combine_state_for_ensemble``, which copies the MLPs
in training mode, so ``.eval()`` never reaches them and their dropout (p = 0.01 on the first
layer, ``config/critic_head``) stays active at evaluation, drawn from torch's global generator.
Upstream's reported scores were played that way.

The LPIPS loss has a similar switch (`set_lpips_dropout`): its ``lin`` layers start with
``nn.Dropout(p=0.5)``, and upstream's trainer calls ``tokenizer.train()``, which puts the
``LPIPS().eval()`` it built back in training mode, so upstream trained the tokenizer with
that dropout live on the feature differences.

The upstream modules have generic top-level names (``models``, ``utils``, ``agent``,
``envs``), so `install` puts the clone first on ``sys.path`` and a process that imports this
module can't also import other packages with those names.
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

JOWA_COMMIT = "8cb02c5e6768a948c566a9012ac8a4fc420c6970"
"""The upstream commit the adapter is written and tested against (2024-12-02)."""

_installed: Path | None = None


def check_clone(jowa_dir: Path) -> None:
    """Raises ValueError unless ``jowa_dir`` is a git checkout of JOWA_COMMIT."""
    try:
        head = subprocess.run(
            ["git", "-C", str(jowa_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"jowa_dir {jowa_dir}: not a git checkout ({error})") from error
    if head != JOWA_COMMIT:
        raise ValueError(f"jowa_dir {jowa_dir}: HEAD is {head}, the adapter needs {JOWA_COMMIT}")


def install(jowa_dir: Path) -> None:
    """Makes the clone at ``jowa_dir`` (checked to be JOWA_COMMIT) importable, with the
    patches above. Idempotent; a second, different clone in one process is refused."""
    global _installed
    jowa_dir = Path(jowa_dir).resolve()
    if _installed is not None:
        if _installed != jowa_dir:
            raise ValueError(f"JOWA is already loaded from {_installed}, not {jowa_dir}")
        return
    check_clone(jowa_dir)
    src = jowa_dir / "src"
    sys.path.insert(0, str(src))

    import gymnasium

    sys.modules.setdefault("gym", gymnasium)
    envs = types.ModuleType("envs")
    envs.__path__ = [str(src / "envs")]
    sys.modules["envs"] = envs

    import torchvision

    import models.tokenizer.lpips as lpips  # type: ignore[import-not-found]

    lpips.models = types.SimpleNamespace(
        vgg16=lambda pretrained=True: torchvision.models.vgg16(weights=None)
    )
    lpips.LPIPS.load_from_pretrained = lambda self: None

    import models.slicer as slicer  # type: ignore[import-not-found]

    head_forward = slicer.Head.forward

    def forward(self, x, num_steps, prev_steps):
        if x.device.type == "mps" and self.compute_slice(num_steps, prev_steps).numel() == 0:
            return self.head_module(x[:, :1])[..., :0, :]
        return head_forward(self, x, num_steps, prev_steps)

    slicer.Head.forward = forward
    _installed = jowa_dir


def _config(jowa_dir: Path, size: str) -> Any:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(Path(jowa_dir).resolve() / "config"), version_base="1.3"):
        cfg = compose(
            config_name="eval", overrides=[f"transformer={size}", f"critic_head={size}"]
        )
    GlobalHydra.instance().clear()
    return cfg


def _tokenizer(cfg: Any) -> Any:
    import torch
    from hydra.utils import instantiate

    with mock.patch.object(torch.nn.init, "orthogonal_", lambda tensor, *a, **k: tensor):
        return instantiate(cfg.tokenizer)


def build_tokenizer(jowa_dir: Path) -> Any:
    """The tokenizer alone (the same for every size), on the CPU, from the clone's Hydra
    config, untrained and partly uninitialised (patch 6): call `load_tokenizer` before using
    it. Building it fetches nothing (patch 3)."""
    return _tokenizer(_config(jowa_dir, "JOWA_40M"))


def build(jowa_dir: Path, size: str) -> tuple[Any, Any]:
    """The tokenizer and JOWA model of ``size`` (``JOWA_40M``, ``JOWA_150M``), on the CPU,
    from the clone's own Hydra configs, with untrained weights (the tokenizer's orthogonally
    initialised ones uninitialised, patch 6): call `load` before using them."""
    import torch
    from hydra.utils import instantiate

    from action_tokenizer import ATARI_NUM_ACTIONS  # type: ignore[import-not-found]
    from models.jowa_model import JOWAModel  # type: ignore[import-not-found]

    cfg = _config(jowa_dir, size)
    tokenizer = _tokenizer(cfg)
    model = JOWAModel(
        obs_vocab_size=cfg.tokenizer.vocab_size,
        act_vocab_size=ATARI_NUM_ACTIONS,
        config_transformer=instantiate(cfg.transformer),
        config_critic_arch=cfg.critic_head,
        config_critic_train=cfg.action,
        device=torch.device("cpu"),
    )
    return tokenizer, model


def _find(name: str, checkpoint: dict[str, Any]) -> str:
    for prefix in ("_orig_mod.module.", "", "module.", "_orig_mod."):
        if prefix + name in checkpoint:
            return prefix + name
    raise KeyError(f"{name} isn't in the checkpoint")


def load_tokenizer(tokenizer: Any, tokenizer_file: Path) -> None:
    """Loads every tokenizer parameter and buffer from ``tokenizer_file``, the LPIPS loss's
    ``lpips.*`` included (patch 3). Raises KeyError for any key missing from it."""
    import torch

    # The files' SHA-256s are checked before this, so weights_only=True only guards against
    # a pickle that isn't a plain state dict.
    saved = torch.load(tokenizer_file, map_location="cpu", weights_only=True)
    state = tokenizer.state_dict()
    for name in state:
        state[name] = saved[_find(name, saved)]
    tokenizer.load_state_dict(state)


def load(tokenizer: Any, model: Any, tokenizer_file: Path, model_file: Path) -> list[str]:
    """Upstream ``Agent.load`` with the ``attn.mask`` buffers (patch 4) skipped; returns the
    skipped keys. Raises KeyError for any other key missing from a checkpoint."""
    import torch

    load_tokenizer(tokenizer, tokenizer_file)

    skipped = []
    saved = torch.load(model_file, map_location="cpu", weights_only=True)
    state = model.state_dict()
    for name in state:
        if name.endswith(".attn.mask"):
            skipped.append(name)
            continue
        state[name] = saved[_find(name, saved)]
    model.load_state_dict(state, strict=False)
    return skipped


def set_q_dropout(model: Any, active: bool) -> int:
    """Turns the Q heads' dropout (see above) on, as upstream evaluates, or off (eval mode).
    Returns how many ensembles it set; raises if the model has none."""
    from utils import Ensemble  # type: ignore[import-not-found]

    count = 0
    for module in model.modules():
        if isinstance(module, Ensemble):
            module.vmap.__wrapped__.stateless_model.train(active)
            count += 1
    if count == 0:
        raise ValueError("no utils.Ensemble in the model: upstream changed")
    return count


class _LpipsTrainOff:
    """`set_lpips_dropout`'s ``"off"`` ``train`` for one LPIPS module: eval mode whatever
    ``mode`` asks for. An object holding its module rather than a closure or bound method, so
    deepcopy and pickle give a copy one bound to the copied module (a bound method unpickles
    through ``getattr`` on the half-built module, which fails)."""

    def __init__(self, module: Any) -> None:
        self.module = module

    def __call__(self, mode: bool = True) -> Any:
        import torch

        return torch.nn.Module.train(self.module, False)


def set_lpips_dropout(tokenizer: Any, mode: str) -> None:
    """Picks the dropout mode of the tokenizer's LPIPS loss (see above) for training:
    ``"upstream"`` lets it follow the tokenizer's ``train()``/``eval()``, as upstream trained
    (dropout p = 0.5 live in training, drawn from torch's global generator), and ``"off"``
    keeps it in eval mode whatever the tokenizer's mode, so the loss is deterministic. The
    LPIPS weights stay frozen (``requires_grad=False``) either way; gradients reach its
    inputs."""
    lpips = tokenizer.lpips
    if mode == "upstream":
        lpips.__dict__.pop("train", None)
        lpips.train(tokenizer.training)
    elif mode == "off":
        # In the instance's dict, so nn.Module.train's recursion from the tokenizer reaches it.
        lpips.__dict__["train"] = _LpipsTrainOff(lpips)
        lpips.train()
    else:
        raise ValueError(f"lpips dropout mode {mode!r}: expected 'upstream' or 'off'")

