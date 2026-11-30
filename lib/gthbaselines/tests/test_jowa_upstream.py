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


# The task-row registry.


@pytest.fixture(scope="module")
def model_40m():
    """JOWA-40M built (no weights; the registry reads only its tables' shapes)."""
    jowa = Path(env("GTHB_JOWA_DIR"))
    _jowa_upstream.install(jowa)
    return _jowa_upstream.build(jowa, "JOWA_40M")[1]


def test_pretrained_rows_are_the_trained_ones() -> None:
    """The 15 rows whose norms stand out in JOWA-40M's task tables are PRETRAINED_GAMES."""
    import torch

    _jowa_upstream.install(Path(env("GTHB_JOWA_DIR")))
    from action_tokenizer import GAME_NAMES

    saved = torch.load(
        jowa_weights.verified(Path(env("GTHB_JOWA_WEIGHTS")), "JOWA_40M.pt")[0],
        map_location="cpu",
        weights_only=True,
    )
    for table in (0, 1):
        norms = saved[f"_orig_mod.module.task_emb.embedding_tables.{table}.weight"].norm(dim=1)
        trained = {GAME_NAMES[row] for row in range(len(norms)) if norms[row] > 1.0}
        assert trained == set(_jowa_upstream.PRETRAINED_GAMES)
        assert float(norms[[GAME_NAMES.index(g) for g in _jowa_upstream.PRETRAINED_GAMES]].min()) > 2 * float(
            norms[[r for r in range(len(norms)) if GAME_NAMES[r] not in trained]].max()
        )


def test_task_rows_from_the_model(model_40m) -> None:
    from action_tokenizer import GAME_NAMES

    rows = _jowa_upstream.TaskRows.from_model(model_40m)
    assert rows.num_rows == model_40m.task_emb.embedding_tables[0].num_embeddings == 60
    assert rows.row("Assault") == GAME_NAMES.index("Assault")
    assert len(rows.free_rows()) == rows.num_rows - 15
    with pytest.raises(KeyError, match="Zanac has no task row"):
        rows.row("Zanac")


def test_task_rows_add(model_40m) -> None:
    from action_tokenizer import GAME_NAMES

    rows = _jowa_upstream.TaskRows.from_model(model_40m)
    grown = rows.add(["Zanac", "MsPacman", "Gunhed"], row="fresh")
    assert rows.free_rows() != grown.free_rows()  # rows itself is unchanged
    assert "Zanac" not in rows.games
    free = rows.free_rows()
    assert grown.row("Zanac") == free[0]
    assert grown.row("MsPacman") == GAME_NAMES.index("MsPacman")  # fresh: its own row
    assert grown.row("Gunhed") == free[1]
    with pytest.raises(ValueError, match="already has task row"):
        grown.add(["Zanac"], row="fresh")
    with pytest.raises(ValueError, match="AirRaid's upstream row 0 is taken by Zanac"):
        grown.add(["AirRaid"], row="upstream")
    with pytest.raises(ValueError, match="Assault already has"):
        rows.add(["Assault"], row="fresh")
    with pytest.raises(ValueError, match="'upstream' or 'fresh'"):
        rows.add(["Zanac"], row="similar")

    # Upstream's placement shares the similar game's trained row, and only with that game.
    shared = rows.add(["MsPacman"], row="upstream")
    assert shared.row("MsPacman") == shared.row("Berzerk") == GAME_NAMES.index("Berzerk")
    assert shared.free_rows() == rows.free_rows()
    # ... in either order, and likewise for "fresh" after the held-out game is registered.
    both = _jowa_upstream.TaskRows(60, {}).add(["Berzerk", "MsPacman"], row="upstream")
    assert both.games == _jowa_upstream.TaskRows(60, {}).add(["MsPacman", "Berzerk"], row="upstream").games
    assert both.row("MsPacman") == both.row("Berzerk")
    late = _jowa_upstream.TaskRows(60, {"MsPacman": GAME_NAMES.index("Berzerk")})
    assert late.add(["Berzerk"], row="fresh").row("Berzerk") == GAME_NAMES.index("Berzerk")
    squatted = _jowa_upstream.TaskRows(60, {"Zanac": GAME_NAMES.index("Berzerk")})
    with pytest.raises(ValueError, match=r"MsPacman's upstream row 10 \(Berzerk's\) is taken by Zanac"):
        squatted.add(["MsPacman"], row="upstream")


def test_task_rows_upstream_agrees_with_batch_tokenize_envs(model_40m) -> None:
    """row="upstream" places every GAME_NAMES game where upstream's batches put it, and
    row="fresh" differs exactly for the four held-out games."""
    from action_tokenizer import GAME_NAMES, batch_tokenize_envs

    upstream = {name: int(r) for name, r in zip(GAME_NAMES, batch_tokenize_envs(GAME_NAMES))}
    moved = {name for name, r in upstream.items() if r != GAME_NAMES.index(name)}
    assert moved == {"MsPacman", "Gravitar", "Robotank", "YarsRevenge"}
    assert {g: GAME_NAMES[upstream[g]] for g in moved} == dict(_jowa_upstream.HELD_OUT_GAMES)

    rows = _jowa_upstream.TaskRows.from_model(model_40m)
    new = [g for g in GAME_NAMES if g not in rows.games]
    assert len(GAME_NAMES) <= rows.num_rows
    by_upstream = rows.add(new, row="upstream")
    assert dict(by_upstream.games) == upstream
    by_fresh = rows.add(new, row="fresh")
    assert {g for g in GAME_NAMES if by_fresh.row(g) != upstream[g]} == moved
    assert all(by_fresh.row(g) == GAME_NAMES.index(g) for g in GAME_NAMES)


def test_task_rows_full_and_invalid(model_40m) -> None:
    from action_tokenizer import GAME_NAMES

    rows = _jowa_upstream.TaskRows(2, {"A": 0})
    full = rows.add(["B"], row="fresh")
    assert full.free_rows() == []
    with pytest.raises(ValueError, match="no free task row for C: all 2 are taken"):
        full.add(["C"], row="fresh")
    with pytest.raises(ValueError, match="share task row 1"):
        _jowa_upstream.TaskRows(3, {"A": 1, "B": 1})
    with pytest.raises(ValueError, match="isn't in 0..2"):
        _jowa_upstream.TaskRows(3, {"A": 3})
    with pytest.raises(ValueError, match="isn't in 0..2"):
        _jowa_upstream.TaskRows(3, {"A": True})
    with pytest.raises(ValueError, match="must be positive"):
        _jowa_upstream.TaskRows(0)

    # Upstream names sit at their GAME_NAMES rows, held-out games also at their similar's.
    berzerk, phoenix = GAME_NAMES.index("Berzerk"), GAME_NAMES.index("Phoenix")
    with pytest.raises(ValueError, match="Assault is at row 0: upstream's is row 3"):
        _jowa_upstream.TaskRows(60, {"Assault": 0})
    with pytest.raises(ValueError, match="MsPacman is at row 37: upstream's is row 35 or Berzerk's row 10"):
        _jowa_upstream.TaskRows(60, {"MsPacman": phoenix})
    assert _jowa_upstream.TaskRows(60, {"MsPacman": berzerk, "Berzerk": berzerk}).row("MsPacman") == berzerk
    assert _jowa_upstream.TaskRows(60, {"MsPacman": berzerk}).free_rows() == [
        r for r in range(60) if r != berzerk
    ]
    with pytest.raises(ValueError, match="share task row 10"):
        _jowa_upstream.TaskRows(60, {"MsPacman": berzerk, "Zanac": berzerk})
    with pytest.raises(ValueError, match="share task row 10"):
        _jowa_upstream.TaskRows(60, {"MsPacman": berzerk, "Berzerk": berzerk, "Zanac": berzerk})

    # Hashable and equal by content.
    assert hash(_jowa_upstream.TaskRows(3, {"A": 1})) == hash(_jowa_upstream.TaskRows(3, {"A": 1}))
    assert len({_jowa_upstream.TaskRows(3, {"A": 1}), _jowa_upstream.TaskRows(3, {"A": 1})}) == 1


def test_task_rows_json_round_trip(model_40m) -> None:
    import json

    rows = _jowa_upstream.TaskRows.from_model(model_40m).add(["Zanac"], row="fresh")
    rows = rows.add(["MsPacman"], row="upstream")
    data = json.loads(json.dumps(rows.to_json()))
    assert list(data["games"].values()) == sorted(data["games"].values())
    assert _jowa_upstream.TaskRows.from_json(data, model_40m) == rows
    with pytest.raises(ValueError, match="the registry has 61 task rows, the model 60"):
        _jowa_upstream.TaskRows.from_json({**data, "num_rows": 61}, model_40m)
    stale = {**data, "games": {**data["games"], "Assault": data["games"]["Zanac"] + 1}}
    with pytest.raises(ValueError, match="Assault is at row"):
        _jowa_upstream.TaskRows.from_json(stale, model_40m)
    with pytest.raises(ValueError, match="expected an integer"):
        _jowa_upstream.TaskRows.from_json({**data, "num_rows": 60.5}, model_40m)
