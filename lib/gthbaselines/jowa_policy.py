"""JOWA (Cheng et al. 2025, ``cheng2025jointly`` in kb/) as a ``gtharness.policies.Policy``.

    gth evaluate DATA --protocol P --policy gthbaselines.jowa_policy:JowaPolicy \\
        --policy-kwargs '{"jowa_dir": ..., "weights_dir": ..., "size": "JOWA_40M", ...}' --jobs 1

Every setting that changes what the policy plays is a required keyword (README.md lists them
with the values that reproduce the paper's evaluation). Upstream JOWA, the model code, is
loaded from a pinned clone (`_jowa_upstream`); the weights from the README's Drive files,
checked by SHA-256 (`jowa_weights`).

What the policy does per step, as upstream's ``Agent.act`` and ``AgentEnv.step`` do:

- it encodes the newest observation (84x84 gray, scaled to [0, 1]) into 36 VQ tokens and
  appends them, after the previous step's action token, to a token context of the last
  ``context_steps`` steps (upstream's ``num_given_steps``, at most the model's 8 blocks);
  JOWA stacks no frames, so it ignores the older observations the protocol passes;
- with probability ``epsilon`` (upstream: 0.001, Table 16) it plays a uniformly random valid
  action, drawn from the policy's own seeded generator rather than torch's global one;
- otherwise it plays the greedy action of the Q head (C51 expectation, averaged over the
  ensemble) or, with ``planning="beam_search"``, the first action of upstream's beam search in
  the world model, over the valid actions. Upstream's world model masks its actions with the
  task game's minimal set whatever the agent's mask, so beam search takes
  ``mask_game=task_game`` only.

Precision: upstream evaluates under ``torch.cuda.amp.autocast(dtype=bfloat16)``
(``config/eval.yaml``), which is bfloat16 on CUDA and a no-op elsewhere; ``precision`` makes
the choice explicit on every device: ``bfloat16_autocast`` (``torch.autocast`` on the
policy's device: on CUDA that is upstream's autocast; on the CPU and MPS the tokenizer runs in
bfloat16, checked) or ``float32``.

The Q heads' dropout (p = 0.01) stays active in upstream's evaluation, so its greedy action
is stochastic; ``q_dropout="upstream"`` keeps that, with torch's generator seeded at each
seeded reset, and ``"off"`` makes the heads deterministic (`_jowa_upstream.set_q_dropout`).

Two keywords pick what JOWA is told and what it may play, independently: ``task_game`` the
task embedding (upstream's training game index, so a game JOWA never saw has to borrow one;
upstream itself maps its held-out games onto similar training games for this), and
``mask_game`` the valid actions: ``atari_full`` for JOWA's 18 (ALE's full set, in ALE's
order) or one of upstream's games, whose ALE minimal set is the mask (upstream's per-game
mask, Table 17; ``mask_game=task_game`` is upstream's evaluation). The mask is applied to the
Q head's output, the epsilon draws and beam search alike.

The protocol's action set is the ``action_set`` keyword: ``atari_full`` (``act`` returns the
ALE action number) or ``atari_minimal`` (the presets' v2, each game's minimal set: ``act``
returns the index of JOWA's ALE action in the runner's ``GameInfo.atari_actions``). Under
``atari_minimal`` the valid actions must all be in the game's minimal set, which `reset`
checks: ``mask_game="atari_full"`` can't play there, and ``mask_game``'s set must fit the
game's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gthbaselines import _jowa_upstream, jowa_weights

ATARI_ACTIONS = 18
PLANNING = ("greedy", "beam_search")
Q_DROPOUT = ("upstream", "off")
DEVICES = ("cpu", "mps", "cuda")
ACTION_SETS = ("atari_full", "atari_minimal")
PRECISIONS = ("bfloat16_autocast", "float32")


class JowaPolicy:
    """JOWA-40M or -150M playing one game with a fixed task embedding.

    Required keywords:
        policy_seed: the protocol's; JOWA has one released checkpoint, so every seed plays
            the same weights (the runner then reads several seeds as sampling seeds).
        jowa_dir: a clone of github.com/CJReinforce/JOWA at `_jowa_upstream.JOWA_COMMIT`.
        weights_dir: holds ``tokenizer.pt`` and ``<size>.pt`` (`jowa_weights`).
        size: ``JOWA_40M`` or ``JOWA_150M``.
        device: ``cpu``, ``mps`` (needs the Mac GPU slot) or ``cuda`` (TheaterPC, needs its
            GPU slot).
        precision: ``bfloat16_autocast`` (upstream's, on CUDA) or ``float32``.
        threads: torch's CPU threads in this process (`torch.set_num_threads`); with
            ``--jobs N`` the processes share the cores.
        task_game: one of upstream's ``GAME_NAMES`` (``Assault``); its task embedding is used.
        mask_game: the valid actions: ``atari_full`` (all 18) or one of upstream's
            ``GAME_NAMES``, whose ALE minimal set is the mask (``task_game``'s for upstream's
            evaluation).
        context_steps: steps of token context, 1 to 8 (upstream's ``num_given_steps``). The
            reported scores use a per-game value, ``buffer_size`` in upstream's
            ``eval/JOWA_<size>_raw_scores.json`` (Assault: 3 for 40M, 4 for 150M); 8 is
            only ``config/eval.yaml``'s default.
        epsilon: the probability of a random valid action each step (upstream: 0.001).
        q_dropout: ``upstream`` (the Q heads' dropout active, as upstream evaluates; torch's
            global generator is seeded from the reset seed) or ``off`` (deterministic heads).
        planning: ``greedy`` or ``beam_search``; beam search takes ``beam_width`` and
            ``horizon`` (upstream's per-game values are in its ``eval/*_raw_scores.json``)
            and about 1-2 s a step on the Mac (the jowa smoke), so it is for the PC.

        action_set: the protocol's, ``atari_full`` (`act` returns ALE action numbers) or
            ``atari_minimal`` (`act` returns indices into the game's minimal set,
            ``GameInfo.atari_actions``); `obs_requirements` names it, so the runner refuses
            another. The runner maps the ALE action onto the game's pad
            (``GameConfig.from_atari``).
    """

    def __init__(
        self,
        *,
        policy_seed: int,
        jowa_dir: str,
        weights_dir: str,
        size: str,
        device: str,
        precision: str,
        threads: int,
        task_game: str,
        mask_game: str,
        context_steps: int,
        epsilon: float,
        q_dropout: str,
        planning: str,
        action_set: str,
        beam_width: int | None = None,
        horizon: int | None = None,
    ) -> None:
        _choice("size", size, jowa_weights.SIZES)
        _choice("device", device, DEVICES)
        _choice("precision", precision, PRECISIONS)
        _choice("planning", planning, PLANNING)
        _choice("q_dropout", q_dropout, Q_DROPOUT)
        _choice("action_set", action_set, ACTION_SETS)
        if not isinstance(threads, int) or threads < 1:
            raise ValueError(f"threads must be an integer >= 1, not {threads!r}")
        if not isinstance(context_steps, int) or not 1 <= context_steps <= 8:
            raise ValueError(f"context_steps must be an integer in 1..8, not {context_steps!r}")
        if not 0 <= epsilon < 1:
            raise ValueError(f"epsilon must be in [0, 1), not {epsilon!r}")
        if planning == "beam_search":
            if mask_game != task_game:
                raise ValueError(
                    f"beam_search needs mask_game=task_game ({task_game!r}), not"
                    f" {mask_game!r}: upstream's world model plans over the task game's"
                    " minimal set only"
                )
            for name, value in (("beam_width", beam_width), ("horizon", horizon)):
                if not isinstance(value, int) or value < 1:
                    raise ValueError(f"beam_search needs {name}, an integer >= 1, not {value!r}")
            if horizon >= 8:
                raise ValueError(
                    f"horizon ({horizon}) must be below 8: upstream's beam search dreams"
                    " within the model's 8 blocks"
                )
        elif beam_width is not None or horizon is not None:
            raise ValueError("beam_width and horizon are for planning='beam_search' only")

        import torch

        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("device 'mps': torch reports MPS unavailable")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "device 'cuda': torch reports CUDA unavailable (a CPU-only torch build, or no"
                " usable GPU and driver)"
            )
        torch.set_num_threads(threads)
        jowa = Path(jowa_dir)
        _jowa_upstream.install(jowa)
        from action_tokenizer import (  # type: ignore[import-not-found]
            GAME_NAMES,
            LIMITED_ACTION_TO_FULL_ACTION,
            action_masks,
        )
        from agent import Agent  # type: ignore[import-not-found]

        _choice("task_game", task_game, tuple(GAME_NAMES))
        _choice("mask_game", mask_game, ("atari_full", *GAME_NAMES))
        tokenizer_file, _ = jowa_weights.verified(Path(weights_dir), "tokenizer.pt")
        model_file, model_sha = jowa_weights.verified(Path(weights_dir), f"{size}.pt")
        tokenizer, model = _jowa_upstream.build(jowa, size)
        _jowa_upstream.load(tokenizer, model, tokenizer_file, model_file)

        self._device = torch.device(device)
        tokenizer.to(self._device)
        model.to(self._device)
        # Plain tensor attributes (not buffers), which .to() leaves on the CPU.
        for attr in ("atoms_support", "log_alpha"):
            if hasattr(model, attr):
                setattr(model, attr, getattr(model, attr).to(self._device))
        self._agent = Agent(
            tokenizer,
            model,
            GAME_NAMES.index(task_game),
            num_envs=1,
            dtype=torch.bfloat16 if precision == "bfloat16_autocast" else torch.float32,
            buffer_size=context_steps,
            device=self._device,
            should_plan="beam_search" if planning == "beam_search" else False,
            beam_width=beam_width or 1,
            horizon=horizon or 0,
        ).eval()
        _jowa_upstream.set_q_dropout(model, q_dropout == "upstream")
        # Upstream's Agent masks with the task game's set (action_masks[env_token]); the mask
        # is mask_game's instead, set for every value so none falls back on upstream's.
        if mask_game == "atari_full":
            self._agent.action_mask = torch.ones(
                1, ATARI_ACTIONS, dtype=torch.bool, device=self._device
            )
            self._valid = np.arange(ATARI_ACTIONS)
        else:
            row = GAME_NAMES.index(mask_game)
            self._agent.action_mask = action_masks.to(self._device)[[row]]
            self._valid = np.sort(LIMITED_ACTION_TO_FULL_ACTION[mask_game])
        self._torch = torch
        self._planning = planning
        self._epsilon = float(epsilon)
        self._q_dropout = q_dropout
        self._autocast = precision == "bfloat16_autocast"
        self._rng: np.random.Generator | None = None
        self._last: int | None = None
        self._action_set = action_set
        self._index: dict[int, int] | None = None  # ALE action -> the policy's, per game

        from gtharness.policies import ObsRequirements

        plan = f"beam{beam_width}x{horizon}" if planning == "beam_search" else "greedy"
        self.id = (
            f"jowa-{size.split('_')[1].lower()}-{plan}-ctx{context_steps}-eps{epsilon:g}"
            f"-task{task_game}-mask{'all' if mask_game == 'atari_full' else mask_game}"
            f"-qdrop{q_dropout}-{'bf16' if precision == 'bfloat16_autocast' else 'fp32'}"
            f"-{device}-v2"
        )
        self.checkpoint_sha256 = model_sha
        self.obs_requirements = ObsRequirements(
            size=(84, 84),
            grayscale=True,
            maxpool=True,
            frame_stack=None,  # JOWA reads the newest observation; its context is tokens
            frameskip=4,
            action_set=action_set,
        )

    def reset(self, seed: int | None, game: Any) -> None:
        """Starts an episode: clears the token context; ``seed`` reseeds the epsilon draws
        and, with ``q_dropout="upstream"``, torch's global generator (the dropout masks)."""
        if seed is not None:
            self._rng = np.random.Generator(np.random.PCG64(seed))
            if self._q_dropout == "upstream":
                self._torch.manual_seed(seed)
        elif self._rng is None:
            raise ValueError("the first reset needs a seed")
        self._index = None  # set again once the game passes the checks below
        if game.atari_actions is None:
            raise ValueError(
                f"{game.game_id}: {game.n_actions} flat actions; JOWA plays ALE's actions"
                f" (action set {self._action_set})"
            )
        if self._action_set == "atari_full" and game.atari_actions != tuple(range(ATARI_ACTIONS)):
            raise ValueError(
                f"{game.game_id}: {len(game.atari_actions)} ALE actions, not atari_full's"
                f" {ATARI_ACTIONS}: the protocol's action set isn't the policy's"
            )
        missing = sorted(set(self._valid.tolist()) - set(game.atari_actions))
        if missing:
            raise ValueError(
                f"{game.game_id}: the valid ALE actions {missing} aren't in the game's"
                f" {self._action_set} set {list(game.atari_actions)}; under atari_minimal,"
                " take a mask_game whose set fits the game's"
            )
        self._index = {int(ale): i for i, ale in enumerate(game.atari_actions)}
        self._agent.reset(1)
        self._last = None

    def act(self, obs: np.ndarray) -> int:
        torch = self._torch
        agent = self._agent
        if self._rng is None or self._index is None:
            raise ValueError("act before the first reset")
        if obs.ndim != 4 or obs.shape[1:] != (84, 84, 1) or obs.dtype != np.uint8:
            raise ValueError(f"obs must be uint8[stack, 84, 84, 1], not {obs.dtype}{obs.shape}")
        with torch.no_grad(), torch.autocast(
            self._device.type, dtype=torch.bfloat16, enabled=self._autocast
        ):
            frame = torch.from_numpy(np.ascontiguousarray(obs[-1, :, :, 0]))
            x = frame.to(self._device, torch.float32).div(255).view(1, 1, 84, 84)
            if self._last is not None:
                agent.update_memory(torch.tensor([[self._last]], device=self._device))
            agent.update_memory(agent.tokenizer.encode(x, should_preprocess=True).tokens)
            if self._rng.random() < self._epsilon:
                action = int(self._rng.choice(self._valid))
            elif self._planning == "beam_search":
                action = int(agent.plan_beam_search().view(-1)[0])
            else:
                out = agent.jowa_model(
                    agent.token_buffer[:, : agent.used_token_idx], agent.env_token
                )
                action = int(agent.choose_action(out.logits_q)[0])
        self._last = action
        return self._index[action]


def _choice(name: str, value: object, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}")
