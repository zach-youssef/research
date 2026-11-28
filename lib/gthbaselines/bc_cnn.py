"""BC-CNN: a behaviour-cloning CNN over stacked frames, the baseline-comparison plan's D6 baseline
(README.md, "BC-CNN"), as a ``gtharness.policies.Policy``.

    gth evaluate DATA --protocol P --policy gthbaselines.bc_cnn:BcCnnPolicy \\
        --policy-kwargs '{"checkpoints": {"0": "run/model.pt"}, "action_set": "harness",
          "mask": "game", "sampling": "greedy", "device": "cpu", "threads": 1}' --jobs 4

The model reads the last ``frame_stack`` observations (``uint8[k, H, W, C]``, oldest first, as
the runner and `gtharness.train.Windows` give them), scales them to [0, 1], stacks them on the
channel axis and runs a torso, then a linear head of 144 logits: the harness's flat actions
(``direction * 16 + buttons``, docs/actions.md in the harness), one categorical head for every
game. Torsos:

- ``nature``: Mnih et al. 2015's DQN torso (conv 32x8x8/4, 64x4x4/2, 64x3x3/1, linear 512);
- ``impala``: Espeholt et al. 2018's residual torso (three stacks of conv, max-pool and two
  residual blocks, 16, 32 and 32 channels, then linear 256).

``mapped_slots`` masks the head: a flat action that holds a button slot outside the given
slots gets no probability (its logit is -inf). It is explicit at both ends: the trainer takes
the slots to train with (or None for all 144 actions), and the policy takes ``mask="game"``
(the evaluated game's ``GameInfo.mapped_slots``) or ``"none"``. A model trained with a mask has
never been pushed down on the masked actions' logits, so the policy refuses to play it unmasked,
or on a game that maps a slot the training mask lacked.

Checkpoints (`save` and `load`) are one ``torch.save`` file holding the model's config, its
weights and the trainer's summary; ``checkpoint_sha256`` is the file's SHA-256.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

N_ACTIONS = 144
"""The flat action space: 9 directions x 16 button combinations (docs/actions.md)."""
SLOTS = ("shot", "bomb", "aux1", "aux2")
"""The button slots, bit 0 to bit 3 of a flat action's buttons."""
TORSOS = ("nature", "impala")
ACTION_SETS = ("harness", "atari_full")
MASKS = ("game", "none")
SAMPLING = ("greedy", "sample")
DEVICES = ("cpu", "mps")
CHECKPOINT_FORMAT = 1

# ALE's 18 actions as (direction, shot), in ALE's order: the harness's table (docs/actions.md,
# "Atari"), which `GameConfig.from_atari` implements; tests/test_bc_cnn.py checks the two agree.
_ATARI = (
    (0, 0), (0, 1), (1, 0), (3, 0), (7, 0), (5, 0), (2, 0), (8, 0), (4, 0), (6, 0),
    (1, 1), (3, 1), (7, 1), (5, 1), (2, 1), (8, 1), (4, 1), (6, 1),
)  # fmt: skip
ATARI_FLAT = tuple(direction * 16 + shot for direction, shot in _ATARI)
"""The flat action of each ALE action number (``shot`` is bit 0)."""


def slot_mask(mapped_slots: tuple[str, ...] | list[str]) -> np.ndarray:
    """``bool[144]``: the flat actions that press only slots in ``mapped_slots``."""
    unknown = [slot for slot in mapped_slots if slot not in SLOTS]
    if unknown:
        raise ValueError(f"unknown slots {unknown}: slots are {SLOTS}")
    allowed = sum(1 << SLOTS.index(slot) for slot in mapped_slots)
    buttons = np.arange(N_ACTIONS) % 16
    return (buttons & ~allowed) == 0


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelConfig:
    """What a checkpoint's model is and the observations it was trained on.

    ``obs_size``, ``channels``, ``grayscale``, ``maxpool``, ``frameskip``, ``crop``,
    ``orientation`` and ``interpolation`` come from the training shards' ``meta.json``
    (``frameskip`` None when the recorded steps varied; ``crop`` the resolved ``(x, y, width,
    height)`` or None for the whole frame; ``orientation`` degrees clockwise).
    ``ObsRequirements`` has none of the last three, so the policy can't check them: a protocol
    should crop, rotate and resize the way the shards were;
    ``mapped_slots`` is the training mask (None: all 144 actions)."""

    torso: str
    frame_stack: int
    obs_size: tuple[int, int]
    channels: int
    grayscale: bool
    maxpool: bool
    frameskip: int | None
    crop: tuple[int, int, int, int] | None
    orientation: int
    interpolation: str
    mapped_slots: tuple[str, ...] | None

    def __post_init__(self) -> None:
        _choice("torso", self.torso, TORSOS)
        if self.frame_stack < 1:
            raise ValueError(f"frame_stack must be at least 1, not {self.frame_stack}")
        if self.mapped_slots is not None:
            slot_mask(self.mapped_slots)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ModelConfig:
        slots, crop = data["mapped_slots"], data["crop"]
        return cls(
            **{
                **data,
                "obs_size": tuple(data["obs_size"]),
                "crop": None if crop is None else tuple(crop),
                "mapped_slots": None if slots is None else tuple(slots),
            }
        )


def build_model(config: ModelConfig):
    """The torch module for ``config``: ``uint8[B, k, H, W, C]`` in, ``float[B, 144]`` logits
    out (unmasked)."""
    import torch
    from torch import nn

    class Residual(nn.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.conv0 = nn.Conv2d(channels, channels, 3, padding=1)
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.conv1(torch.relu(self.conv0(torch.relu(x))))

    def impala_stack(c_in: int, c_out: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.MaxPool2d(3, stride=2, padding=1),
            Residual(c_out),
            Residual(c_out),
        )

    class BcCnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c = config.frame_stack * config.channels
            if config.torso == "nature":
                self.conv = nn.Sequential(
                    nn.Conv2d(c, 32, 8, stride=4),
                    nn.ReLU(),
                    nn.Conv2d(32, 64, 4, stride=2),
                    nn.ReLU(),
                    nn.Conv2d(64, 64, 3, stride=1),
                    nn.ReLU(),
                    nn.Flatten(),
                )
                hidden = 512
            else:
                self.conv = nn.Sequential(
                    impala_stack(c, 16),
                    impala_stack(16, 32),
                    impala_stack(32, 32),
                    nn.ReLU(),
                    nn.Flatten(),
                )
                hidden = 256
            with torch.no_grad():
                flat = self.conv(torch.zeros(1, c, *config.obs_size)).shape[1]
            self.fc = nn.Sequential(nn.Linear(flat, hidden), nn.ReLU())
            self.head = nn.Linear(hidden, N_ACTIONS)

        def forward(self, frames: torch.Tensor) -> torch.Tensor:
            b, k, h, w, c = frames.shape
            x = frames.permute(0, 1, 4, 2, 3).reshape(b, k * c, h, w).float() / 255.0
            return self.head(self.fc(self.conv(x)))

    return BcCnn()


def save(path: Path, config: ModelConfig, model, summary: dict[str, Any]) -> str:
    """Writes the checkpoint; returns its SHA-256."""
    import torch

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "config": config.to_json(),
            "state_dict": state,
            "summary": summary,
        },
        path,
    )
    return sha256(path)


def load(path: Path, device: str):
    """``(config, model in eval mode on device, summary, sha256)`` of a checkpoint."""
    import torch

    digest = sha256(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"{path}: checkpoint format {data.get('format')!r}, not {CHECKPOINT_FORMAT}"
        )
    config = ModelConfig.from_json(data["config"])
    model = build_model(config)
    model.load_state_dict(data["state_dict"])
    return config, model.to(device).eval(), data["summary"], digest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class BcCnnPolicy:
    """A trained BC-CNN checkpoint playing one game.

    Required keywords:
        policy_seed: the protocol's: the training run whose checkpoint plays.
        checkpoints: ``{str(policy_seed): path}``, one checkpoint per training run.
        action_set: ``harness`` (flat actions, any game) or ``atari_full`` (ALE's 18: the
            policy plays the head's logits of the 18 flat actions ALE's actions map to, the
            direction and ``shot`` only, and returns the ALE number).
        mask: ``game`` (only actions within the game's ``mapped_slots``) or ``none`` (all
            144); under ``atari_full`` the 18 actions are the mask, so it must be ``none``.
        sampling: ``greedy`` (the most likely action) or ``sample`` (from the masked softmax,
            with numpy's PCG64 seeded at each seeded reset).
        device: ``cpu`` or ``mps`` (MPS needs the Mac GPU slot).
        threads: torch's CPU threads in this process.
    """

    def __init__(
        self,
        *,
        policy_seed: int,
        checkpoints: dict[str, str],
        action_set: str,
        mask: str,
        sampling: str,
        device: str,
        threads: int,
    ) -> None:
        _choice("action_set", action_set, ACTION_SETS)
        _choice("mask", mask, MASKS)
        _choice("sampling", sampling, SAMPLING)
        _choice("device", device, DEVICES)
        if not isinstance(threads, int) or threads < 1:
            raise ValueError(f"threads must be an integer >= 1, not {threads!r}")
        key = str(policy_seed)
        if key not in checkpoints:
            raise ValueError(
                f"no checkpoint for policy seed {policy_seed}:"
                f" checkpoints has {sorted(checkpoints)}"
            )

        import torch

        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("device 'mps': torch reports MPS unavailable")
        torch.set_num_threads(threads)
        self._torch = torch
        self.config, self._model, self.summary, digest = load(Path(checkpoints[key]), device)
        trained = self.config.mapped_slots
        if action_set == "atari_full":
            if mask != "none":
                raise ValueError(
                    "under atari_full the 18 ALE actions are the mask: pass mask='none'"
                )
            if trained is not None and "shot" not in trained:
                raise ValueError(
                    f"the checkpoint was trained with mapped_slots {trained}, without shot,"
                    " so half of ALE's actions were never trained"
                )
        elif mask == "none" and trained is not None:
            raise ValueError(
                f"the checkpoint was trained with mapped_slots {trained}: its masked logits"
                " were never trained, so play it with mask='game'"
            )
        self._device = device
        self._action_set, self._mask_kind, self._sampling = action_set, mask, sampling
        self.checkpoint_sha256 = digest
        self.id = (
            f"bc-cnn-v1 torso={self.config.torso} k={self.config.frame_stack}"
            f" action_set={action_set} mask={mask} sampling={sampling} device={device}"
        )
        from gtharness.policies import ObsRequirements

        self.obs_requirements = ObsRequirements(
            size=self.config.obs_size,
            grayscale=self.config.grayscale,
            maxpool=self.config.maxpool,
            frame_stack=self.config.frame_stack,
            frameskip=self.config.frameskip,
            action_set=action_set,
        )
        self._candidates: np.ndarray | None = None
        self._rng = np.random.Generator(np.random.PCG64(0))

    def reset(self, seed: int | None, game) -> None:
        if self._action_set == "atari_full":
            if game.n_actions != len(ATARI_FLAT):
                raise ValueError(f"atari_full needs 18 actions, the game has {game.n_actions}")
            candidates = np.array(ATARI_FLAT)
        else:
            if game.n_actions != N_ACTIONS:
                raise ValueError(f"harness needs 144 flat actions, the game has {game.n_actions}")
            if self._mask_kind == "game":
                trained = self.config.mapped_slots
                if trained is not None and not set(game.mapped_slots) <= set(trained):
                    raise ValueError(
                        f"{game.game_id} maps {game.mapped_slots}, but the checkpoint was"
                        f" trained with mapped_slots {trained} only"
                    )
                candidates = np.flatnonzero(slot_mask(game.mapped_slots))
            else:
                candidates = np.arange(N_ACTIONS)
        self._candidates = candidates
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(seed))

    def logits(self, obs: np.ndarray) -> np.ndarray:
        """The candidate actions' logits (float64) for one stacked observation."""
        expected = (self.config.frame_stack, *self.config.obs_size, self.config.channels)
        if obs.shape != expected or obs.dtype != np.uint8:
            raise ValueError(f"obs must be uint8{list(expected)}, not {obs.dtype}{list(obs.shape)}")
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(obs)[None]).to(self._device)
            # To the CPU first, then float64: MPS has no float64, and a combined
            # .to("cpu", torch.float64) from MPS returns garbage (torch 2.14.1).
            out = self._model(x)[0].cpu().double().numpy()
        return out[self._candidates]

    def act(self, obs: np.ndarray) -> int:
        if self._candidates is None:
            raise RuntimeError("act before reset")
        logits = self.logits(obs)
        if self._sampling == "greedy":
            index = int(np.argmax(logits))
        else:
            p = np.exp(logits - logits.max())
            index = int(self._rng.choice(len(p), p=p / p.sum()))
        if self._action_set == "atari_full":
            return index  # ALE's number: candidates are ATARI_FLAT in ALE's order
        return int(self._candidates[index])


def _choice(name: str, value: object, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, not {value!r}")
