"""The BC-CNN's tests (run by ../check.sh, which sets GTHB_TESTCORE): the model and its
mask, the policy's refusals and action sets, and training on a testcore expert's shard on the
CPU, played back closed-loop and through ``gth evaluate``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from gthbaselines import bc_cnn, bc_smoke, bc_train
from gthbaselines.bc_cnn import BcCnnPolicy, ModelConfig


def core_path() -> Path:
    value = os.environ.get("GTHB_TESTCORE")
    if not value:
        raise RuntimeError("GTHB_TESTCORE is unset: run lib/gthbaselines/check.sh")
    return Path(value)


def config(**changes: object) -> ModelConfig:
    base: dict[str, object] = {
        "torso": "nature",
        "frame_stack": 4,
        "obs_size": (84, 84),
        "channels": 1,
        "grayscale": True,
        "maxpool": True,
        "frameskip": 4,
        "crop": (0, 0, 320, 232),
        "orientation": 90,
        "interpolation": "area",
        "mapped_slots": None,
    }
    base.update(changes)
    return ModelConfig(**base)


def untrained(tmp_path: Path, name: str = "model.pt", **changes: object) -> Path:
    """A checkpoint of a freshly initialised model (seeded)."""
    import torch

    torch.manual_seed(0)
    path = tmp_path / name
    cfg = config(**changes)
    bc_cnn.save(path, cfg, bc_cnn.build_model(cfg), {"untrained": True})
    return path


def policy_kwargs(checkpoint: Path, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "policy_seed": 0,
        "checkpoints": {"0": str(checkpoint)},
        "action_set": "harness",
        "mask": "game",
        "sampling": "greedy",
        "device": "cpu",
        "threads": 1,
    }
    base.update(changes)
    return base


def game(n_actions: int = 144, slots: tuple[str, ...] = ("shot", "bomb", "aux1", "aux2")):
    from gtharness.policies import GameInfo

    # As the runner makes it: ALE's numbers under atari_full (18 actions), none under harness.
    atari = tuple(range(18)) if n_actions == 18 else None
    return GameInfo("testcore", n_actions, atari, slots)


def observations(seed: int, n: int, shape=(4, 84, 84, 1)) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, shape, dtype=np.uint8) for _ in range(n)]


# The model and the mask.


def test_slot_mask_keeps_the_actions_within_the_slots() -> None:
    mask = bc_cnn.slot_mask(("shot", "aux1"))
    assert mask.sum() == 9 * 4
    for action in range(144):
        assert mask[action] == ((action % 16) & ~0b0101 == 0)
    assert bc_cnn.slot_mask(bc_cnn.SLOTS).all()
    assert bc_cnn.slot_mask(()).sum() == 9
    with pytest.raises(ValueError, match="unknown slots"):
        bc_cnn.slot_mask(("start",))


def test_atari_table_matches_the_harness_s() -> None:
    from gtharness import _native
    from gtharness.env import GAMES_DIR

    testcore = _native.GameConfig.load(GAMES_DIR / "testcore" / "game.toml")
    assert bc_cnn.ATARI_FLAT == tuple(testcore.from_atari(a) for a in range(18))


@pytest.mark.parametrize("torso", bc_cnn.TORSOS)
@pytest.mark.parametrize("shape", [(84, 84, 1), (60, 80, 3)])
def test_model_shapes(torso: str, shape: tuple[int, int, int]) -> None:
    import torch

    cfg = config(torso=torso, frame_stack=2, obs_size=shape[:2], channels=shape[2])
    model = bc_cnn.build_model(cfg)
    out = model(torch.zeros((3, 2, *shape), dtype=torch.uint8))
    assert out.shape == (3, 144)


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    import torch

    path = untrained(tmp_path, torso="impala", mapped_slots=("shot",), frameskip=None)
    cfg, model, summary, digest = bc_cnn.load(path, "cpu")
    assert cfg == config(torso="impala", mapped_slots=("shot",), frameskip=None)
    assert summary == {"untrained": True}
    assert digest == bc_cnn.sha256(path)
    torch.manual_seed(0)
    fresh = bc_cnn.build_model(cfg)
    for key, value in fresh.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value)


def test_config_refuses_bad_values() -> None:
    with pytest.raises(ValueError, match="torso must be one of"):
        config(torso="resnet")
    with pytest.raises(ValueError, match="frame_stack"):
        config(frame_stack=0)
    with pytest.raises(ValueError, match="unknown slots"):
        config(mapped_slots=("fire",))


# The policy.


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"action_set": "atari_minimal"}, "action_set must be one of"),
        ({"mask": "checkpoint"}, "mask must be one of"),
        ({"sampling": "top_k"}, "sampling must be one of"),
        ({"device": "cuda"}, "device must be one of"),
        ({"threads": 0}, "threads must be"),
        ({"policy_seed": 1}, "no checkpoint for policy seed 1"),
        ({"action_set": "atari_full"}, "pass mask='none'"),
    ],
)
def test_policy_refuses_bad_arguments(tmp_path: Path, changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BcCnnPolicy(**policy_kwargs(untrained(tmp_path), **changes))


def test_a_masked_checkpoint_plays_masked_only(tmp_path: Path) -> None:
    path = untrained(tmp_path, mapped_slots=("shot", "bomb"))
    with pytest.raises(ValueError, match="play it with mask='game'"):
        BcCnnPolicy(**policy_kwargs(path, mask="none"))
    policy = BcCnnPolicy(**policy_kwargs(path))
    with pytest.raises(ValueError, match="trained with mapped_slots"):
        policy.reset(0, game(slots=("shot", "aux1")))
    policy.reset(0, game(slots=("shot",)))
    no_shot = untrained(tmp_path, "no-shot.pt", mapped_slots=("bomb",))
    with pytest.raises(ValueError, match="without shot"):
        BcCnnPolicy(**policy_kwargs(no_shot, action_set="atari_full", mask="none"))


def test_identity_and_obs_requirements(tmp_path: Path) -> None:
    from gtharness.policies import ObsRequirements, check_identity

    path = untrained(tmp_path)
    policy = check_identity(BcCnnPolicy(**policy_kwargs(path)), "BcCnnPolicy")
    assert policy.checkpoint_sha256 == bc_cnn.sha256(path)
    assert policy.id == (
        "bc-cnn-v1 torso=nature k=4 action_set=harness mask=game sampling=greedy device=cpu"
    )
    assert policy.obs_requirements == ObsRequirements(
        size=(84, 84), grayscale=True, maxpool=True, frame_stack=4, frameskip=4,
        action_set="harness",
    )  # fmt: skip


def test_game_mask_limits_the_actions(tmp_path: Path) -> None:
    policy = BcCnnPolicy(**policy_kwargs(untrained(tmp_path), sampling="sample"))
    policy.reset(3, game(slots=("shot",)))
    actions = {policy.act(o) for o in observations(0, 200)}
    assert all(a % 16 in (0, 1) for a in actions)
    assert len(actions) > 2


def test_greedy_is_the_argmax_and_sampling_follows_the_seed(tmp_path: Path) -> None:
    path = untrained(tmp_path)
    greedy = BcCnnPolicy(**policy_kwargs(path, mask="none"))
    greedy.reset(0, game())
    obs = observations(1, 30)
    for o in obs:
        assert greedy.act(o) == int(np.argmax(greedy.logits(o)))
    sample = BcCnnPolicy(**policy_kwargs(path, mask="none", sampling="sample"))

    def play(seed: int | None) -> list[int]:
        sample.reset(seed, game())
        return [sample.act(o) for o in obs]

    first = play(5)
    assert play(5) == first
    assert play(6) != first
    assert play(None) != first  # runs on from the last episode's draws


def test_atari_full_plays_ale_numbers(tmp_path: Path) -> None:
    policy = BcCnnPolicy(**policy_kwargs(untrained(tmp_path), action_set="atari_full", mask="none"))
    with pytest.raises(ValueError, match="atari_full needs 18"):
        policy.reset(0, game())
    policy.reset(0, game(n_actions=18))
    harness = BcCnnPolicy(**policy_kwargs(untrained(tmp_path, "same.pt"), mask="none"))
    harness.reset(0, game())
    for o in observations(2, 20):
        ale = policy.act(o)
        assert 0 <= ale < 18
        full = harness.logits(o)
        assert bc_cnn.ATARI_FLAT[ale] == max(bc_cnn.ATARI_FLAT, key=lambda a: full[a])


def test_act_checks_the_observation(tmp_path: Path) -> None:
    policy = BcCnnPolicy(**policy_kwargs(untrained(tmp_path)))
    with pytest.raises(RuntimeError, match="before reset"):
        policy.act(observations(0, 1)[0])
    policy.reset(0, game())
    with pytest.raises(ValueError, match=r"obs must be uint8\[4, 84, 84, 1\]"):
        policy.act(np.zeros((2, 84, 84, 1), np.uint8))


# Training on the testcore expert.


@pytest.fixture(scope="module")
def testcore(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The test core's files and one shard of 400 expert steps (chunks of 64 samples, so
    shuffled batches cross chunks)."""
    root = tmp_path_factory.mktemp("testcore")
    data, roms = bc_smoke.write_testcore_data(root)
    os.environ["GTH_ROM_DIR"] = str(roms)
    shard = bc_smoke.record_expert(
        data, core_path(), root, 400, chunk_samples=64, orientation="game", interpolation="area"
    )
    return {"root": root, "data": data, "shard": shard}


def train(out: Path, shard: Path, **changes: object) -> dict:
    base: dict[str, object] = {
        "out": out,
        "shards": [shard],
        "torso": "nature",
        "frame_stack": 4,
        "mapped_slots": bc_smoke.MAPPED_SLOTS,
        "reward": "score_delta",
        "batch_size": 32,
        "steps": 300,
        "lr": 5e-4,
        "weight_decay": 0.0,
        "buffer_chunks": 2,
        "seed": 0,
        "device": "cpu",
        "threads": 2,
    }
    base.update(changes)
    return bc_train.train(**base)


def test_nature_clones_the_expert_and_plays_through_gth_evaluate(
    testcore: dict[str, Path], tmp_path: Path
) -> None:
    # 600 steps, where 300 still saw loss spikes: CPU float rounding differs between platforms
    # (the runs agree to about step 70, then part), so a check at a step where training hasn't
    # settled passes or fails by the platform's luck (Windows: loss 0.34 at step 300, the Mac
    # under 0.05, with 0.12 at step 200). Every loss logged in the second half must be low.
    steps = 600
    summary = train(tmp_path / "run", testcore["shard"], steps=steps)
    assert summary["train"]["windows"] == 397  # 400 steps, 399 samples, k = 4
    # A pass is 13 batches, the last of 13 windows: 46 passes and two batches of the 47th.
    assert (summary["passes"], summary["samples"]) == (47, 46 * 397 + 2 * 32)
    late = {r["step"]: r["loss"] for r in summary["log"] if r["step"] > steps // 2}
    assert len(late) == 6 and max(late.values()) < 0.05, late
    assert summary["samples_per_s"] > 0
    checkpoint = tmp_path / "run" / "model.pt"
    assert summary["checkpoint_sha256"] == bc_cnn.sha256(checkpoint)
    assert json.loads((tmp_path / "run" / "train.json").read_text())["log"] == summary["log"]

    policy = BcCnnPolicy(**policy_kwargs(checkpoint))
    agreement = bc_smoke.agreement(policy, testcore["data"], core_path(), 100)
    assert agreement >= bc_smoke.MIN_AGREEMENT

    protocol = tmp_path / "protocol.toml"
    protocol.write_text(bc_smoke.smoke_protocol(60), encoding="utf-8")
    played = bc_smoke.evaluate(
        tmp_path / "eval", testcore["data"], core_path(), checkpoint, "cpu", 1, protocol
    )
    episode = played["episode"]
    assert episode["policy_id"] == policy.id
    assert episode["checkpoint_sha256"] == summary["checkpoint_sha256"]
    assert episode["truncated"] and not episode["terminated"]
    assert episode["mapped_slots_used"] == ["bomb"]  # the expert's button, and no shot


def test_impala_trains(testcore: dict[str, Path], tmp_path: Path) -> None:
    summary = train(tmp_path / "run", testcore["shard"], torso="impala", steps=100)
    assert summary["config"]["torso"] == "impala"
    assert summary["log"][-1]["loss"] < 0.5  # from ln(144) = 5.0


def test_training_is_deterministic_on_the_cpu(testcore: dict[str, Path], tmp_path: Path) -> None:
    a = train(tmp_path / "a", testcore["shard"], steps=20)
    b = train(tmp_path / "b", testcore["shard"], steps=20)
    c = train(tmp_path / "c", testcore["shard"], steps=20, seed=1)
    import torch

    # The checkpoints' summaries hold wall-clock rates, so compare the weights and losses.
    weights = {
        name: bc_cnn.load(tmp_path / name / "model.pt", "cpu")[1].state_dict() for name in "abc"
    }
    assert weights["a"].keys() == weights["c"].keys()
    assert all(torch.equal(weights["a"][k], weights["b"][k]) for k in weights["a"])
    assert not all(torch.equal(weights["a"][k], weights["c"][k]) for k in weights["a"])
    assert [r["loss"] for r in a["log"]] == [r["loss"] for r in b["log"]]
    assert [r["loss"] for r in a["log"]] != [r["loss"] for r in c["log"]]


def test_training_refusals(testcore: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="outside mapped_slots"):
        train(tmp_path / "shot-only", testcore["shard"], mapped_slots=("shot",))
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("")
    with pytest.raises(ValueError, match="isn't empty"):
        train(tmp_path / "used", testcore["shard"])
    with pytest.raises(ValueError, match="reward must be one of"):
        train(tmp_path / "r", testcore["shard"], reward="clipped")
    with pytest.raises(ValueError, match="no window of 500"):
        train(tmp_path / "long", testcore["shard"], frame_stack=500)
    bilinear = bc_smoke.record_expert(
        testcore["data"], core_path(), tmp_path / "bilinear", 20, 64, "game", "bilinear"
    )
    with pytest.raises(ValueError, match="'interpolation': \\['area', 'bilinear'\\]"):
        train(tmp_path / "mixed", testcore["shard"], shards=[testcore["shard"], bilinear])
    unrotated = bc_smoke.record_expert(
        testcore["data"], core_path(), tmp_path / "unrotated", 20, 64, 0, "area"
    )
    # Unrotated, the 320x232 screen keeps its width: the crop is the same, the orientation not.
    with pytest.raises(ValueError, match="'orientation': \\['0', '90'\\]"):
        train(tmp_path / "rotations", testcore["shard"], shards=[testcore["shard"], unrotated])
