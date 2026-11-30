"""Upstream JOWA (github.com/CJReinforce/JOWA at JOWA_COMMIT, GPL-3.0) loaded for inference,
and the pieces fine-tuning it needs (the tokenizer's LPIPS loss, the task-row registry).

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

Task rows (`TaskRows`): the model's two task-embedding tables have ``max_tasks`` rows (60 in
every released config), named by upstream's ``GAME_NAMES``, but only the 15 games of
`PRETRAINED_GAMES` were trained (their rows' norms stand far above the untouched rest in both
released checkpoints: tested on JOWA-40M's, checked by hand on 150M's); the other rows are
free for new games. `TaskRows` reads the row count from the model, never a constant, and
records which game owns which row, so a trainer can give new games rows and store the
assignment with its checkpoints. Upstream plays and fine-tunes its four held-out games
(`HELD_OUT_GAMES`) with a similar pretrained game's row, not their own; `TaskRows.add` makes
that a required choice (``row="upstream"`` or ``"fresh"``).

The upstream modules have generic top-level names (``models``, ``utils``, ``agent``,
``envs``), so `install` puts the clone first on ``sys.path`` and a process that imports this
module can't also import other packages with those names.
"""

from __future__ import annotations

import subprocess
import sys
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any
from unittest import mock

JOWA_COMMIT = "8cb02c5e6768a948c566a9012ac8a4fc420c6970"
"""The upstream commit the adapter is written and tested against (2024-12-02)."""

PRETRAINED_GAMES = (
    "Phoenix", "Centipede", "SpaceInvaders", "Carnival", "NameThisGame", "Assault", "Atlantis",
    "BeamRider", "Seaquest", "TimePilot", "Berzerk", "Zaxxon", "DemonAttack", "ChopperCommand",
    "StarGunner",
)
"""JOWA's 15 pretraining games (upstream ``config/train_150M.yaml``'s ``common.envs``, the
first six live and the rest commented out; paper Sec. 5.5), whose task rows were trained."""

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


HELD_OUT_GAMES = MappingProxyType({
    "Robotank": "Phoenix", "YarsRevenge": "ChopperCommand", "Gravitar": "TimePilot",
    "MsPacman": "Berzerk",
})
"""Upstream's held-out games and the pretrained game whose task row upstream gives each:
``batch_tokenize_envs``'s ``map_test_env_to_similar_train_env`` (``src/action_tokenizer.py``,
lines 294-312 at JOWA_COMMIT), which upstream's batches and fine-tuning use."""


@dataclass(frozen=True)
class TaskRows:
    """Which game owns which row of a JOWA model's task-embedding tables.

    ``games`` maps every game given a row to it: `from_model` starts with the pretrained
    games at their ``GAME_NAMES`` rows, and `add` gives new games rows. Serialise it with
    `to_json` next to a checkpoint and restore it with `from_json`, checked against the
    model's row count.

    Every registry (the constructor checks it, so `from_json` does too) puts each name in
    upstream's ``GAME_NAMES`` at its ``GAME_NAMES`` row, except that a `HELD_OUT_GAMES` game
    may instead share its similar game's row, as upstream's ``batch_tokenize_envs`` does; no
    other two games share a row. Needs `install` (it reads ``GAME_NAMES`` from the clone).
    """

    num_rows: int
    games: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from action_tokenizer import GAME_NAMES  # type: ignore[import-not-found]

        if self.num_rows <= 0:
            raise ValueError(f"num_rows {self.num_rows}: must be positive")
        owners: dict[int, list[str]] = {}
        for name, row in self.games.items():
            if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.num_rows:
                raise ValueError(f"{name}: row {row!r} isn't in 0..{self.num_rows - 1}")
            owners.setdefault(row, []).append(name)
        shares = {}  # held-out game -> the similar game whose row it shares
        for name, row in self.games.items():
            if name not in GAME_NAMES or row == GAME_NAMES.index(name):
                continue
            similar = HELD_OUT_GAMES.get(name)
            if similar is None or row != GAME_NAMES.index(similar):
                allowed = f"row {GAME_NAMES.index(name)}"
                if similar is not None:
                    allowed += f" or {similar}'s row {GAME_NAMES.index(similar)}"
                raise ValueError(f"{name} is at row {row}: upstream's is {allowed}")
            shares[name] = similar
        for row, names in owners.items():
            # A row's owners, besides held-out games at their similar game's row, are at most
            # that similar game.
            rest = [n for n in names if n not in shares]
            if len(rest) > 1 or (rest and any(shares[n] != rest[0] for n in names if n in shares)):
                raise ValueError(f"games share task row {row}: {sorted(names)}")
        object.__setattr__(self, "games", MappingProxyType(dict(self.games)))

    def __hash__(self) -> int:
        return hash((self.num_rows, tuple(sorted(self.games.items()))))

    @staticmethod
    def model_rows(model: Any) -> int:
        """The model's task-embedding row count (both tables', checked to agree)."""
        counts = {table.num_embeddings for table in model.task_emb.embedding_tables}
        if len(counts) != 1:
            raise ValueError(f"the task-embedding tables disagree on their rows: {counts}")
        return counts.pop()

    @classmethod
    def from_model(cls, model: Any) -> TaskRows:
        """The model's rows with the pretrained games at their ``GAME_NAMES`` rows."""
        from action_tokenizer import GAME_NAMES  # type: ignore[import-not-found]

        return cls(cls.model_rows(model), {g: GAME_NAMES.index(g) for g in PRETRAINED_GAMES})

    def free_rows(self) -> list[int]:
        """The rows no game owns, ascending."""
        taken = set(self.games.values())
        return [row for row in range(self.num_rows) if row not in taken]

    def add(self, names: Iterable[str], *, row: str) -> TaskRows:
        """A registry with ``names`` given rows, in order.

        ``row`` places upstream's `HELD_OUT_GAMES` (a required choice, since it decides which
        embedding they train and play with): ``"upstream"`` gives each the trained row of its
        similar pretrained game, as upstream's ``batch_tokenize_envs`` does (shared with that
        game; the similar game, if registered, must own it), and ``"fresh"`` gives each its
        own, untrained ``GAME_NAMES`` row. Any other name in ``GAME_NAMES`` gets its
        ``GAME_NAMES`` row, and any other name the lowest free row (an untrained Atari row,
        which that Atari game then can't have). Refuses a taken row, a name that already has a
        row, and a full table (growing the tables is a model change, not the registry's).
        """
        from action_tokenizer import GAME_NAMES  # type: ignore[import-not-found]

        if row not in ("upstream", "fresh"):
            raise ValueError(f"row {row!r}: expected 'upstream' or 'fresh'")
        games = dict(self.games)
        for name in names:
            if name in games:
                raise ValueError(f"{name} already has task row {games[name]}")
            owner = {r: g for g, r in games.items() if g not in HELD_OUT_GAMES}
            if name in HELD_OUT_GAMES and row == "upstream":
                similar = HELD_OUT_GAMES[name]
                place = GAME_NAMES.index(similar)
                if owner.get(place, similar) != similar:
                    raise ValueError(
                        f"{name}'s upstream row {place} ({similar}'s) is taken by {owner[place]}"
                    )
            elif name in GAME_NAMES:
                place = GAME_NAMES.index(name)
                # Held-out games sharing this row as their similar game's don't count, so
                # the order of `names` doesn't matter.
                taken_by = sorted(
                    g for g, r in games.items() if r == place and HELD_OUT_GAMES.get(g) != name
                )
                if taken_by:
                    raise ValueError(f"{name}'s upstream row {place} is taken by {', '.join(taken_by)}")
            else:
                free = [r for r in range(self.num_rows) if r not in games.values()]
                if not free:
                    raise ValueError(
                        f"no free task row for {name}: all {self.num_rows} are taken"
                    )
                place = free[0]
            games[name] = place
        return TaskRows(self.num_rows, games)

    def row(self, name: str) -> int:
        """``name``'s row; KeyError naming the registered games if it has none."""
        try:
            return self.games[name]
        except KeyError:
            raise KeyError(f"{name} has no task row (registered: {sorted(self.games)})") from None

    def check_model(self, model: Any) -> None:
        """Raises ValueError unless the model has ``num_rows`` task rows."""
        rows = self.model_rows(model)
        if rows != self.num_rows:
            raise ValueError(f"the registry has {self.num_rows} task rows, the model {rows}")

    def to_json(self) -> dict[str, Any]:
        """``{"num_rows": N, "games": {name: row}}``, the games in row order."""
        games = sorted(self.games.items(), key=lambda item: item[1])
        return {"num_rows": self.num_rows, "games": dict(games)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any], model: Any) -> TaskRows:
        """The registry `to_json` wrote, checked against ``model``'s row count (and, by the
        constructor, every upstream name's row)."""
        num_rows = data["num_rows"]
        if isinstance(num_rows, bool) or not isinstance(num_rows, int):
            raise ValueError(f"num_rows {num_rows!r}: expected an integer")
        rows = cls(num_rows, dict(data["games"]))
        rows.check_model(model)
        return rows
