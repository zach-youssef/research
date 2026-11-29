"""The JOWA adapter's tests (run by ../check.sh, which sets the GTHB_* variables): argument
refusals, the policy with the real JOWA-40M weights on the CPU, and the testcore smoke."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pytest

from gthbaselines import jowa_smoke, jowa_weights
from gthbaselines.jowa_policy import ATARI_ACTIONS, JowaPolicy


def env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is unset: run lib/gthbaselines/check.sh")
    return value


def kwargs(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "policy_seed": 0,
        "jowa_dir": env("GTHB_JOWA_DIR"),
        "weights_dir": env("GTHB_JOWA_WEIGHTS"),
        "size": "JOWA_40M",
        "device": "cpu",
        "precision": "float32",
        "threads": 2,
        "task_game": "Assault",
        "mask_game": "atari_full",
        "context_steps": 8,
        "epsilon": 0.0,
        "q_dropout": "off",
        "planning": "greedy",
        "action_set": "atari_full",
    }
    base.update(changes)
    return base


def game_info(game_id: str = "testcore"):
    from gtharness.policies import GameInfo

    # As the runner makes it under atari_full: ALE's 18 actions.
    return GameInfo(game_id, ATARI_ACTIONS, tuple(range(ATARI_ACTIONS)), ("shot", "bomb", "aux1", "aux2"))


def minimal_game_info(game_id: str):
    """As the runner makes it under atari_minimal: the harness game's minimal set."""
    from gtharness import _native
    from gtharness.env import GAMES_DIR
    from gtharness.policies import GameInfo

    config = _native.GameConfig.load(GAMES_DIR / game_id / "game.toml")
    actions = tuple(config.atari_minimal_actions)
    return GameInfo(game_id, len(actions), actions, tuple(config.mapped_slots))


def frames(seed: int, n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (4, 84, 84, 1), dtype=np.uint8) for _ in range(n)]


def play(policy: JowaPolicy, seed: int, obs: list[np.ndarray]) -> list[int]:
    policy.reset(seed, game_info())
    return [policy.act(o) for o in obs]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"size": "JOWA_70M"}, "size must be one of"),
        ({"device": "tpu"}, "device must be one of"),
        ({"planning": "mcts"}, "planning must be one of"),
        ({"mask_game": "minimal"}, "mask_game must be one of"),
        ({"mask_game": None}, "mask_game must be one of"),
        ({"threads": 0}, "threads must be"),
        ({"context_steps": 9}, "context_steps must be"),
        ({"epsilon": 1.0}, "epsilon must be"),
        ({"precision": "float16"}, "precision must be one of"),
        ({"beam_width": 2}, "for planning='beam_search' only"),
        ({"planning": "beam_search", "beam_width": 2, "horizon": 1}, "mask_game=task_game"),
        (
            {"planning": "beam_search", "mask_game": "MsPacman", "beam_width": 2, "horizon": 1},
            "mask_game=task_game",
        ),
        (
            {"planning": "beam_search", "mask_game": "Assault", "horizon": 2},
            "beam_search needs beam_width",
        ),
        (
            {"planning": "beam_search", "mask_game": "Assault", "beam_width": 2, "horizon": 8},
            "must be below 8",
        ),
        ({"q_dropout": "on"}, "q_dropout must be one of"),
        ({"task_game": "Gradius"}, "task_game must be one of"),
        ({"action_set": "harness"}, "action_set must be one of"),
    ],
)
def test_refuses_bad_arguments(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        JowaPolicy(**kwargs(**changes))


def test_every_setting_is_required() -> None:
    for name in kwargs():
        if name == "policy_seed":
            continue
        partial = kwargs()
        del partial[name]
        with pytest.raises(TypeError, match=name):
            JowaPolicy(**partial)


@pytest.fixture(scope="module")
def greedy() -> JowaPolicy:
    return JowaPolicy(**kwargs())


def test_identity_and_obs_requirements(greedy: JowaPolicy) -> None:
    from gtharness.policies import check_identity

    check_identity(greedy, "JowaPolicy")
    assert greedy.checkpoint_sha256 == jowa_weights.FILES["JOWA_40M.pt"][0]
    assert greedy.id == "jowa-40m-greedy-ctx8-eps0-taskAssault-maskall-qdropoff-fp32-cpu-v2"
    req = greedy.obs_requirements
    assert (req.size, req.grayscale, req.maxpool, req.frameskip) == ((84, 84), True, True, 4)
    assert req.frame_stack is None and req.action_set == "atari_full"


def test_greedy_is_deterministic_and_reset_clears_the_context(greedy: JowaPolicy) -> None:
    obs = frames(1, 12)  # past the 8-step context, so the buffer slides
    first = play(greedy, 0, obs)
    assert all(0 <= a < ATARI_ACTIONS for a in first)
    assert play(greedy, 5, obs) == first  # greedy with epsilon 0: the seed doesn't matter
    assert greedy._agent.used_token_idx <= 8 * 37
    agent = greedy._agent
    tokens = agent.token_buffer[:, : agent.used_token_idx]
    with greedy._torch.no_grad():
        q = [agent.jowa_model(tokens, agent.env_token).logits_q for _ in range(4)]
    assert all(greedy._torch.equal(q[0], other) for other in q[1:])


def test_act_before_reset_is_refused() -> None:
    policy = JowaPolicy(**kwargs())
    with pytest.raises(ValueError, match="before the first reset"):
        policy.act(frames(0, 1)[0])


def test_matches_upstreams_agent_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same frames through upstream's Agent.act, then AgentEnv.step's update_memory of the
    action, play the same actions (epsilon 0 on both sides, deterministic heads)."""
    import torch
    from action_tokenizer import GAME_NAMES  # type: ignore[import-not-found]
    from agent import Agent  # type: ignore[import-not-found]

    policy = JowaPolicy(**kwargs(mask_game="Assault"))
    obs = frames(9, 12)
    ours = play(policy, 0, obs)
    upstream = Agent(
        policy._agent.tokenizer,
        policy._agent.jowa_model,
        GAME_NAMES.index("Assault"),
        num_envs=1,
        dtype=torch.float32,
        buffer_size=8,
        device=torch.device("cpu"),
        should_plan=False,
    ).eval()
    rand = torch.rand
    monkeypatch.setattr(  # upstream's epsilon draw: never below 0.001
        torch, "rand", lambda *size, **kw: torch.ones(*size) if size == (1,) else rand(*size, **kw)
    )
    theirs = []
    for o in obs:
        x = torch.from_numpy(o[-1, :, :, 0].copy()).float().div(255).view(1, 1, 84, 84)
        act = upstream.act(x)
        upstream.update_memory(act.view(-1, 1))
        theirs.append(int(act[0]))
    assert ours == theirs


def test_beam_search_plays_within_the_mask() -> None:
    from action_tokenizer import LIMITED_ACTION_TO_FULL_ACTION  # type: ignore[import-not-found]

    policy = JowaPolicy(
        **kwargs(planning="beam_search", beam_width=2, horizon=1, mask_game="Assault")
    )
    assert policy.id.startswith("jowa-40m-beam2x1-")
    actions = play(policy, 0, frames(10, 2))
    assert set(actions) <= set(LIMITED_ACTION_TO_FULL_ACTION["Assault"])


def test_bfloat16_autocast_plays() -> None:
    policy = JowaPolicy(**kwargs(precision="bfloat16_autocast"))
    assert "-bf16-cpu-" in policy.id
    dtypes = set()
    conv = policy._agent.tokenizer.encoder.conv_in
    conv.register_forward_hook(lambda module, args, out: dtypes.add(out.dtype))
    actions = play(policy, 0, frames(11, 10))
    assert dtypes == {policy._torch.bfloat16}
    assert all(0 <= a < ATARI_ACTIONS for a in actions)


def test_cuda_is_refused_without_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA available: check.sh --cuda runs the JOWA smokes on it")
    with pytest.raises(ValueError, match="torch reports CUDA unavailable"):
        JowaPolicy(**kwargs(device="cuda"))


def test_only_the_newest_frame_counts(greedy: JowaPolicy) -> None:
    obs = frames(2, 6)
    first = play(greedy, 0, obs)
    noisy = [np.concatenate([np.zeros_like(f[:3]), f[-1:]]) for f in obs]
    assert play(greedy, 0, noisy) == first


def test_upstream_q_dropout_follows_the_reset_seed() -> None:
    policy = JowaPolicy(**kwargs(q_dropout="upstream"))
    obs = frames(6, 30)
    a, b = play(policy, 7, obs), play(policy, 7, obs)
    assert a == b
    # The dropout is live: one context, many forward passes, different Q values.
    agent = policy._agent
    tokens = agent.token_buffer[:, : agent.used_token_idx]
    with policy._torch.no_grad():
        q = [agent.jowa_model(tokens, agent.env_token).logits_q for _ in range(4)]
    assert any(not policy._torch.equal(q[0], other) for other in q[1:])


def test_epsilon_draws_follow_the_reset_seed() -> None:
    policy = JowaPolicy(**kwargs(epsilon=0.9))
    obs = frames(3, 20)
    a, b, c = play(policy, 7, obs), play(policy, 7, obs), play(policy, 8, obs)
    assert a == b and a != c


def test_mask_game_limits_the_actions() -> None:
    from action_tokenizer import LIMITED_ACTION_TO_FULL_ACTION  # type: ignore[import-not-found]

    policy = JowaPolicy(**kwargs(mask_game="Assault", epsilon=0.5))
    allowed = set(LIMITED_ACTION_TO_FULL_ACTION["Assault"])
    assert len(allowed) < ATARI_ACTIONS
    assert set(play(policy, 0, frames(4, 40))) <= allowed


@pytest.mark.parametrize("epsilon", [0.0, 0.5])
def test_the_mask_not_the_task_game_decides_the_actions(epsilon: float) -> None:
    """Berzerk's embedding (18 actions) masked with MsPacman's 9 plays only MsPacman's, from
    the Q head (epsilon 0) and the random draws alike; masked with atari_full it plays outside
    them on the same frames, so the mask, not task_game's set, is what limits the actions."""
    import torch
    from action_tokenizer import LIMITED_ACTION_TO_FULL_ACTION  # type: ignore[import-not-found]

    allowed = set(LIMITED_ACTION_TO_FULL_ACTION["MsPacman"].tolist())
    assert len(LIMITED_ACTION_TO_FULL_ACTION["Berzerk"]) == ATARI_ACTIONS > len(allowed)
    masked = JowaPolicy(**kwargs(task_game="Berzerk", mask_game="MsPacman", epsilon=epsilon))
    assert "-taskBerzerk-maskMsPacman-" in masked.id
    expected = torch.tensor([[a in allowed for a in range(ATARI_ACTIONS)]])
    assert torch.equal(masked._agent.action_mask.cpu(), expected)
    obs = frames(14, 40)
    assert set(play(masked, 0, obs)) <= allowed
    full = JowaPolicy(**kwargs(task_game="Berzerk", mask_game="atari_full", epsilon=epsilon))
    assert "-taskBerzerk-maskall-" in full.id
    assert not set(play(full, 0, obs)) <= allowed


def test_reset_refuses_flat_actions() -> None:
    from gtharness.policies import GameInfo

    policy = JowaPolicy(**kwargs())
    with pytest.raises(ValueError, match="JOWA plays ALE's actions"):
        policy.reset(0, GameInfo("testcore", 144, None, ("shot",)))


def test_harness_minimal_sets_match_upstreams() -> None:
    """The harness's atari_minimal_actions (ALE's getMinimalActionSet) are upstream's
    per-game masks (Table 17) for the games both have, so task_game's set is the game's."""
    from action_tokenizer import LIMITED_ACTION_TO_FULL_ACTION  # type: ignore[import-not-found]

    pairs = {"atari-alien": "Alien", "atari-assault": "Assault", "atari-seaquest": "Seaquest"}
    pairs |= {"atari-demon-attack": "DemonAttack", "atari-space-invaders": "SpaceInvaders"}
    pairs |= {"atari-phoenix": "Phoenix", "atari-star-gunner": "StarGunner"}
    # jowa2025-v2's games, the held-out five
    pairs |= {"atari-gravitar": "Gravitar", "atari-ms-pacman": "MsPacman", "atari-pong": "Pong"}
    pairs |= {"atari-robotank": "Robotank", "atari-yars-revenge": "YarsRevenge"}
    for game_id, name in pairs.items():
        ours = minimal_game_info(game_id).atari_actions
        assert ours == tuple(sorted(LIMITED_ACTION_TO_FULL_ACTION[name].tolist())), game_id


@pytest.mark.parametrize(
    "game_id, task_game, mask_game, fits",
    [
        ("atari-ms-pacman", "Berzerk", "Berzerk", False),  # 18 actions on MsPacman's 9
        ("atari-ms-pacman", "Berzerk", "MsPacman", True),  # borrowed embedding, game's mask
        ("atari-ms-pacman", "MsPacman", "MsPacman", True),
        ("atari-gravitar", "TimePilot", "TimePilot", True),
        ("atari-robotank", "Phoenix", "Phoenix", True),
        ("atari-yars-revenge", "ChopperCommand", "ChopperCommand", True),
    ],
)
def test_upstreams_borrowed_task_games_under_atari_minimal(
    game_id: str, task_game: str, mask_game: str, fits: bool
) -> None:
    """Upstream borrows a training game's embedding for four held-out games
    (action_tokenizer.map_test_env_to_similar_train_env). With the borrowed game's mask too,
    MsPacman's borrowing (Berzerk, 18 actions) doesn't fit its minimal set and is refused; with
    MsPacman's mask it fits."""
    policy = JowaPolicy(
        **kwargs(mask_game=mask_game, task_game=task_game, action_set="atari_minimal")
    )
    game = minimal_game_info(game_id)
    if fits:
        policy.reset(0, game)
        assert 0 <= policy.act(frames(13, 1)[0]) < game.n_actions
    else:
        with pytest.raises(ValueError, match="aren't in the game's atari_minimal set"):
            policy.reset(0, game)


def test_borrowed_embedding_plays_all_18_under_atari_full() -> None:
    """Berzerk's embedding with all 18 actions plays atari-ms-pacman under atari_full (the
    protocol's 18), and is refused under atari_minimal (MsPacman's 9)."""
    full = JowaPolicy(**kwargs(task_game="Berzerk", mask_game="atari_full"))
    full.reset(0, game_info("atari-ms-pacman"))
    assert 0 <= full.act(frames(15, 1)[0]) < ATARI_ACTIONS
    minimal = JowaPolicy(
        **kwargs(task_game="Berzerk", mask_game="atari_full", action_set="atari_minimal")
    )
    with pytest.raises(ValueError, match="aren't in the game's atari_minimal set"):
        minimal.reset(0, minimal_game_info("atari-ms-pacman"))


def test_atari_minimal_plays_indices_into_the_games_set() -> None:
    """Under atari_minimal `act` returns the index of the ALE action atari_full plays on the
    same frames (task game Assault on Assault's minimal set)."""
    full = JowaPolicy(**kwargs(mask_game="Assault", epsilon=0.5))
    minimal = JowaPolicy(
        **kwargs(mask_game="Assault", epsilon=0.5, action_set="atari_minimal")
    )
    assert minimal.obs_requirements.action_set == "atari_minimal"
    game = minimal_game_info("atari-assault")
    assert len(game.atari_actions) < ATARI_ACTIONS
    obs = frames(12, 30)
    minimal.reset(3, game)
    indices = [minimal.act(o) for o in obs]
    ale = play(full, 3, obs)
    assert all(0 <= i < game.n_actions for i in indices)
    assert [game.atari_actions[i] for i in indices] == ale
    assert len(set(ale)) > 1  # epsilon 0.5: more than one action, so the map is exercised


@pytest.mark.parametrize(
    "changes, game_id, message",
    [
        ({"action_set": "atari_minimal"}, "atari-assault", r"valid ALE actions \[5, 6, 7"),
        (  # Assault's set has actions Pong's lacks
            {"action_set": "atari_minimal", "mask_game": "Assault"},
            "atari-pong",
            "aren't in the game's atari_minimal set",
        ),
        ({}, "atari-assault", "not atari_full's 18"),
    ],
)
def test_reset_refuses_actions_outside_the_games_set(
    changes: dict[str, object], game_id: str, message: str
) -> None:
    policy = JowaPolicy(**kwargs(**changes))
    with pytest.raises(ValueError, match=message):
        policy.reset(0, minimal_game_info(game_id))
    with pytest.raises(ValueError, match="before the first reset"):
        policy.act(frames(0, 1)[0])  # a refused reset leaves no action map behind


def smoke_argv(out: Path, *planning: str, steps: int = 50) -> list[str]:
    return [
        "--out", str(out),
        "--jowa-dir", env("GTHB_JOWA_DIR"),
        "--weights-dir", env("GTHB_JOWA_WEIGHTS"),
        "--core-path", env("GTHB_TESTCORE"),
        "--size", "JOWA_40M",
        "--device", "cpu",
        "--precision", "float32",
        *planning,
        "--steps", str(steps),
        "--threads", "2",
    ]  # fmt: skip


def test_testcore_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    status = jowa_smoke.main(smoke_argv(tmp_path / "smoke", "--planning", "greedy"))
    assert status == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["checked"] and summary["truncated"] and summary["steps"] > 40
    assert summary["policy_id"].startswith("jowa-40m-greedy-ctx8-eps0.001-taskAssault-maskAssault-")
    protocol = (tmp_path / "smoke" / "protocol.toml").read_text(encoding="utf-8")
    assert 'action_set = "atari_minimal"' in protocol and "frameskip = 4" in protocol
    assert 'later_episodes = "chain"' in protocol  # jowa2025-v2's, unchanged


@pytest.mark.parametrize(
    "planning",
    [
        ["--planning", "greedy", "--beam-width", "2"],
        ["--planning", "greedy", "--horizon", "0"],
        ["--planning", "greedy", "--beam-width", "2", "--horizon", "2"],
        ["--planning", "beam_search"],
        ["--planning", "beam_search", "--beam-width", "2"],
        ["--planning", "beam_search", "--horizon", "2"],
    ],
)
def test_smoke_refuses_beam_flags_that_do_not_match_the_planning(
    tmp_path: Path, planning: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_:
        jowa_smoke.main(smoke_argv(tmp_path / "smoke", *planning))
    assert exit_.value.code == 2
    assert "--beam-width and --horizon go with --planning beam_search" in capsys.readouterr().err
    assert not (tmp_path / "smoke").exists()  # refused before writing anything


def test_smoke_policy_kwargs_follow_the_planning() -> None:
    def args(**changes: object) -> argparse.Namespace:
        base = {"jowa_dir": "J", "weights_dir": "W", "size": "JOWA_40M", "device": "cpu"}
        base |= {"precision": "float32", "threads": 1, "beam_width": None, "horizon": None}
        return argparse.Namespace(**(base | changes))

    greedy = jowa_smoke.policy_kwargs(args(planning="greedy"))
    assert greedy["planning"] == "greedy" and greedy["mask_game"] == "Assault"
    assert greedy["action_set"] == "atari_minimal"
    assert "beam_width" not in greedy and "horizon" not in greedy
    beam = jowa_smoke.policy_kwargs(args(planning="beam_search", beam_width=3, horizon=2))
    assert beam["planning"] == "beam_search" and beam["mask_game"] == "Assault"
    assert (beam["beam_width"], beam["horizon"]) == (3, 2)


def test_testcore_smoke_beam_search(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = smoke_argv(
        tmp_path / "smoke",
        *["--planning", "beam_search", "--beam-width", "2", "--horizon", "2"],
        steps=6,
    )
    assert jowa_smoke.main(argv) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["checked"] and summary["planning"] == "beam_search"
    policy_id = summary["policy_id"]
    assert policy_id.startswith("jowa-40m-beam2x2-ctx8-eps0.001-taskAssault-maskAssault-")
