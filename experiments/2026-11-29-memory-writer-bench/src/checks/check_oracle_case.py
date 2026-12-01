"""R0 extraction on the hand-built synthetic shard (``shard_fixture``): a kill with a score
delta, a pickup and a death on overlap must come out as tier S's records and as the oracle's
labels, with the player, its shots and the sideways playfield found from the inputs alone. An
animated, blinking sprite on the player is one contact and no pickup; an animated pickup is
credited to one cluster in the summary, the oracle and C; the attract demo is no attempt.
Hand-built cases pin the kill window (a target drawn after its last shot overlap), and a
synthetic world (``_owned_world``) checks the player-owned keys (a trail, side shots), the
proximity ``near`` with the player box often missing, and an animated enemy as one object; the
same world with scenery added (``_objects_world``) checks the objects (``extract.objects``): a
HUD that gets no cluster, scrolling ground, a hit-flash palette and a two-sprite enemy merged.
Hand-built cases check the death's cause with ground under the player and a still sprite that
fits the inputs but isn't the player, a bullet removed on the death's sample (the cause
lookback, and the out-of-vocabulary count), the collect rules (an enemy shot or a kill's debris
vanishing on the ship isn't a pickup; the evidence minimum) and a bomb blast as player-owned."""

import os
import tempfile

import _util  # noqa: F401
import numpy as np

import prompt
import shard_fixture as fx
import synth
from extract import events, observe, r0, roles as roles_mod, shard
from extract.observe import Obs
from score import baselines, tables


def _t(frame: int) -> float:
    return round((frame - 1) / fx.FPS, 2)


def run() -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fixture.npz")
        st = fx.write(path)
        out = r0.build([path], seed=0, min_frames=1, max_clusters=40,
                       pickup_min_collects=1)
        again = r0.build([path], seed=0, min_frames=1, max_clusters=40,
                       pickup_min_collects=1)
        assert out == again, "extraction isn't deterministic"

        # A shard without the RAM map is refused, not silently given zero lives.
        bad = os.path.join(d, "nostage.npz")
        _rewrite_meta(path, bad, ram_names=["lives", "score", "zzz"])
        try:
            shard.Shard(bad)
        except shard.ShardError:
            pass
        else:
            raise AssertionError("a shard without the stage variable was accepted")

    roles = out["roles"]
    assert roles["player_keys"] == [[fx.ROLE_CODES["player"], 0]], roles["player_keys"]
    assert roles["shot_keys"] == [[fx.ROLE_CODES["shot"], 0]], roles["shot_keys"]
    assert np.allclose(roles["up"], [1, 0], atol=0.1), roles["up"]      # up is native +x
    assert np.allclose(roles["right"], [0, 1], atol=0.1), roles["right"]
    assert all(len(kk) == 1 for kk in roles["clusters"].values()), roles["clusters"]
    cid = {kk[0][0]: c for c, kk in roles["clusters"].items()}
    role = {c: r for r, code in fx.ROLE_CODES.items() for cc, c in cid.items() if cc == code}
    assert sorted(role.values()) == ["anim_a", "anim_b", "bullet", "decoy", "enemy", "explosion",
                                     "item", "item_b"], role
    by = {r: c for c, r in role.items()}

    # The attract demo (lives 3, the player flying a circle whatever the inputs, then lives
    # 3 -> 0) is neither an attempt nor a death; the cut-off credit is counted.
    st_out = out["stats"]
    assert (st_out["attempts"], st_out["attempts_cut"], st_out["attempts_uncontrolled"]) == \
        (1, 1, 1), st_out
    hist = out["history"]
    assert hist["cluster_ids"] == ["c%d" % i for i in range(1, 9)]
    (att,) = hist["attempts"]
    s, p = att["summary"], att["privileged"]
    prompt.render_summary(s)                    # the exact tier S field sets

    # The death: the player's last sample is the frame before it vanished; RAM's lives drop
    # RAM_LAG frames later. The bullet overlaps the player then.
    (death,) = s["deaths"]
    t_death = _t(st["player_gone"] - 1)
    assert death["t"] == t_death and death["stage"] == 1, death
    assert death["overlap"] == by["bullet"] and death["near"][0]["cluster"] == by["bullet"]
    assert death["near"][0]["dist"] == 0.0 and death["near"][0]["closing"] > 0, death
    assert p["deaths"] == [{"t": t_death, "cause": by["bullet"]}], p["deaths"]
    assert s["survival_s"] == t_death and s["stage_reached"] == 1 and not s["cleared"]

    # The kill: no shot is drawn over the enemy (the hit is tested before drawing), the enemy
    # is drawn KILL_HOLD frames after the last hit; the score rises 2 frames after it goes.
    (ev,) = s["score_events"]
    assert ev == {"t": _t(st["score_frame"]), "delta": fx.SCORE,
                  "vanished": [{"cluster": by["enemy"], "shot_overlap": True}]}, ev
    assert p["kills"] == [{"t": _t(st["score_frame"]), "cluster": by["enemy"], "by_shot": True,
                           "score": fx.SCORE, "hits": fx.HITS}], p["kills"]

    assert st_out["score_events_unexplained"] == 0, st_out
    # The pickup: a contact that vanished, no life lost. The item switches to item_b during the
    # contact; the contact and the collect both name item_b, the frame shown as it vanished.
    # The animated sprite (its code switching every ANIM_EVERY frames, blinking out for BLINK
    # frames) is one contact that doesn't vanish: it leaves through the edge. The bullet's
    # contact is the death's, so it isn't a contact.
    anim_c = s["contacts"][1]["cluster"]
    assert anim_c in (by["anim_a"], by["anim_b"]), s["contacts"]
    assert s["contacts"] == [
        {"t": _t(st["item_touch"]), "cluster": by["item_b"], "vanished": True},
        {"t": _t(st["anim_touch"]), "cluster": anim_c, "vanished": False}], s["contacts"]
    assert p["collects"] == [{"t": _t(st["item_gone"]), "cluster": by["item_b"],
                              "life_lost": False}], p["collects"]

    # The oracle.
    want = {by["bullet"]: ("death", "no"), by["enemy"]: ("harmless", "yes"),
            by["item"]: ("harmless", "no"), by["item_b"]: ("pickup", "no"),
            by["decoy"]: ("harmless", "no"),
            by["explosion"]: ("harmless", "no"), by["anim_a"]: ("harmless", "no"),
            by["anim_b"]: ("harmless", "no")}
    table = out["oracle"]["table"]
    got = {c: (v["contact"], v["shootable"]) for c, v in table["clusters"].items()}
    assert got == want, got
    assert table == tables.oracle_table([p], hist["cluster_ids"])
    assert st_out["sprite_cue_deaths"]["matched"] == 1, st_out["sprite_cue_deaths"]
    # The sprite-only oracle (deaths from the player track's loss) names the same killer: its
    # death timing agrees with RAM's.
    assert st_out["death_timing_agreement"] == {"agree": 1.0, "kappa": 1.0, "ram": 1,
                                                "sprite": 1}, st_out["death_timing_agreement"]
    assert st_out["shootable_and_contact"] == 0, st_out
    assert r0.label_agreement([True, False, False, True], [True, True, False, False]) == \
        {"agree": 0.5, "kappa": 0.0}

    # Descriptors in the game frame: the bullet is red, fast and heading down.
    game = out["game"]
    desc = synth.descriptors(game, hist, 1)
    b = desc[by["bullet"]]
    assert b["colours"] == ["red"] and b["size"] == [5, 5], b
    assert abs(b["speed_mean"] - 3 * fx.FPS) < 1 and abs(b["heading_deg"] - 180) <= 5, b
    assert desc[by["item"]]["colours"] == ["yellow"], desc[by["item"]]
    assert desc[by["enemy"]]["frequency"] == att["exposure"][by["enemy"]] > 0
    prompt.render_descriptors(desc)

    # The baselines read R0 summaries as they read tier S's.
    c_table = baselines.counting_table([s], hist["cluster_ids"])
    # C reads the pickup from the summary's contacts: it must name the oracle's pickup cluster.
    assert c_table["clusters"][by["item_b"]]["contact"] == "pickup", c_table["clusters"]
    assert tables.f1(c_table, table, hist["exposure"]) >= 0.0
    assert tables.f1(table, table, hist["exposure"]) == 1.0

    n_kill = _kill_window_cases()
    _reset_case()
    _gaps_case()
    owned = _owned_case()
    objs = _objects_case()
    _cause_case()
    _still_key_case()
    _vanish_cause_case()
    n_collect = _collect_cases()
    _bomb_case()
    return ("player, shots and up found from the inputs; death on overlap, a %d-hit kill with "
            "+%d and an animated pickup extracted and labelled; animation, blink and attract demo "
            "excluded; %d kill-window cases; player-owned world: %s; objects world: %s; ground "
            "never the cause; a still key fitting the inputs rejected; a bullet gone on the "
            "death sample still the cause (out of vocabulary: counted); %d collect cases; a "
            "bomb blast owned" % (fx.HITS, fx.SCORE, n_kill, owned, objs, n_collect))


# The player-owned world (``_owned_world``): codes (palette in the low 16 bits).
W_PLAYER, W_SHOT, W_SIDE = 11 * 65536, 12 * 65536 + 1, 13 * 65536 + 1
W_TRAIL = (14 * 65536 + 5, 15 * 65536 + 5, 16 * 65536 + 5)
W_ENEMY = (21 * 65536 + 3, 22 * 65536 + 3)


def _owned_world(seed: int = 0) -> Obs:
    """A shooter on a 320x224 screen (up is native -y) with 5 lives. The player (12x12, 2 px per
    frame along the held direction) fires a shot up every 6 frames, a side shot sideways every
    12, and leaves a trail: a particle under it every 6 frames that drifts down, its code
    changing 14 -> 15 -> 16 every 3 frames in place. It blinks (7 of every 10 frames) until
    frame 600, so half the shots spawn with no player box. From frame 700 an animated
    enemy (codes 21/22 alternating every 8 frames) homes in every 50 frames; on overlap the
    player vanishes for 40 frames and lives drop 5 frames later, with its trail on it."""
    rng = np.random.default_rng(seed)
    n, lag = 2400, 5
    keys, boxes, off = [], [], [0]
    lives = np.zeros(n, np.int64)
    direction = np.zeros(n, np.int64)
    pos = np.array([150.0, 180.0])
    cur, gone_until, drop_at = 5, -1, None
    shots, sides, trail, enemies = [], [], [], []     # [x, y] / [x, y, age] / [x, y, age]
    for f in range(n):
        if f % 10 == 0:
            d = int(rng.integers(0, 9))
        direction[f] = d
        if drop_at == f:
            cur -= 1
        lives[f] = cur
        alive = cur > 0 and f >= gone_until
        visible = alive and not (f < 600 and f % 10 >= 3)
        if alive and f % 6 == 0:
            shots.append([pos[0] + 4, pos[1] - 8])
            trail.append([pos[0] + 2, pos[1] + 6, 0])
        if alive and f % 12 == 0:
            sides.append([pos[0] + 12, pos[1] + 3])
        if cur > 0 and f >= 700 and f % 50 == 0:
            enemies.append([pos[0] + float(rng.integers(-40, 41)), 10.0, 0])
        if visible:
            keys.append(W_PLAYER)
            boxes.append([int(pos[0]), int(pos[1]), 12, 12])
        for x, y in shots:
            keys.append(W_SHOT)
            boxes.append([int(x), int(y), 4, 8])
        for x, y in sides:
            keys.append(W_SIDE)
            boxes.append([int(x), int(y), 6, 4])
        for x, y, age in trail:
            keys.append(W_TRAIL[age // 3])
            boxes.append([int(x), int(y), 8, 8])
        hit = None
        for e in enemies:
            keys.append(W_ENEMY[(e[2] // 8) % 2])
            boxes.append([int(e[0]), int(e[1]), 14, 14])
            if visible and int(e[0]) < pos[0] + 12 and pos[0] < int(e[0]) + 14 and \
                    int(e[1]) < pos[1] + 12 and pos[1] < int(e[1]) + 14:
                hit = e
        off.append(len(keys))
        # Move everything for the next frame.
        if hit is not None and drop_at is None or (hit is not None and drop_at < f):
            enemies.remove(hit)
            gone_until, drop_at = f + 40, f + lag
            pos = np.array([150.0, 180.0])
        elif alive:
            pos = np.clip(pos + 2 * roles_mod.DIR_VEC[d], [0, 0], [308, 212])
        shots = [[x, y - 6] for x, y in shots if y > 6]
        sides = [[x + 4, y] for x, y in sides if x < 310]
        trail = [[x, y + 1, a + 1] for x, y, a in trail if a + 1 < 9]
        for e in enemies:
            e[0] += float(np.clip(pos[0] - e[0], -1.5, 1.5))
            e[1] += float(np.clip(pos[1] - e[1], -1.5, 1.5))
            e[2] += 1
        if cur == 0:
            enemies = []
    return Obs("world", "g", 60.0, (320, 224), np.arange(1, n + 1), direction,
               np.ones(n, bool), lives, np.zeros(n, np.int64), np.zeros(n, np.int64),
               np.array(off), np.array(keys, np.int64), np.array(boxes, np.int32).reshape(-1, 4))


def _owned_case() -> str:
    """The trail, the side shots and the shots are the player's: no clusters, no deaths' cause
    (the trail overlaps the player more than the enemy does when it dies). The shot is found
    though under 65% of its spawns have a player box (the old rule, near over all spawns,
    rejected it) (``near`` counts those with one). The enemy's two animation frames are one
    object: one cluster, the only killer."""
    out = r0.build_obs([_owned_world()], [None], seed=0, min_frames=1, max_clusters=40,
                       pickup_min_collects=1)
    ro, st = out["roles"], out["stats"]
    pk = observe.key_parts
    assert ro["player_keys"] == [list(pk(W_PLAYER))], ro["player_keys"]
    assert ro["shot_keys"] == [list(pk(W_SHOT))], (ro["shot_keys"], ro["shots"])
    shot = ro["shots"]["%d:%d" % pk(W_SHOT)]
    assert shot["coverage"] < 0.65 and shot["near"] == 1.0, shot
    owned = sorted(tuple(k) for k in ro["owned_keys"])
    assert owned == sorted(pk(k) for k in (W_SIDE,) + W_TRAIL), (owned, ro["owned"])
    assert ro["clusters"] == {"c1": [list(pk(k)) for k in W_ENEMY]}, ro["clusters"]
    assert ro["links"]["animation"] == [["%d:%d" % pk(k) for k in W_ENEMY]], ro["links"]
    deaths = [d for a in out["history"]["attempts"] for d in a["privileged"]["deaths"]]
    assert len(deaths) == 5 and st["deaths_without_cause"] == 0, deaths
    assert {d["cause"] for d in deaths} == {"c1"}, deaths
    assert st["oracle"]["deadly"] == 1, st
    return "%d deaths, 1 killer of 2 keys" % len(deaths)


# The objects world's scenery and enemy parts (palette in the low 16 bits).
W_HUD = 40 * 65536 + 7                       # the score frame, drawn every sample
W_DIGITS = tuple((41 + i) * 65536 + 7 for i in range(4))   # the score's digits
W_FLASH = 9                                  # the enemy's hit-flash palette
W_BODY, W_TURRET = 60 * 65536 + 4, 61 * 65536 + 4   # a carrier: a turret on its body
W_GROUND = 30 * 65536 + 6                    # 8x8 scenery scrolling down 1 px every 2 frames


def _objects_world() -> Obs:
    """``_owned_world`` with scenery added to every sample: the score frame (fixed, every
    sample), four digit places cycling codes (each code in every place), ground tiles scrolling
    down (a column of them every 48 px, 32 px apart) and, on every enemy, its hit-flash palette
    in 2 of every 8 frames (starting and ending on odd frames, so it never changes with the
    code, which changes on even ones); a harmless carrier (a body and a turret touching it)
    sweeps across the top. The flash (same codes, palette ``W_FLASH``) merges with the enemy and
    the turret with the body; the score frame and digits get no cluster; the tiles are
    ground."""
    o = _owned_world()
    keys, boxes, off = [], [], [0]
    for s in range(o.n):
        f = int(o.frame[s]) - 1
        for k, b in zip(o.keys[o.off[s]:o.off[s + 1]].tolist(),
                        o.boxes[o.off[s]:o.off[s + 1]].tolist()):
            if k in W_ENEMY and f % 8 in (3, 4):
                k = (k & ~0xFFFF) | W_FLASH
            keys.append(k)
            boxes.append(b)
        keys += [W_HUD] + [W_DIGITS[(f // 30 + p) % 4] for p in range(4)]
        boxes += [[4, 4, 60, 10]] + [[70 + 8 * p, 4, 8, 10] for p in range(4)]
        x = abs((f % 520) - 260)
        keys += [W_BODY, W_TURRET]
        boxes += [[x, 20, 40, 20], [x + 10, 8, 20, 12]]
        for x in range(8, 320, 48):
            for y0 in range(0, 224 + 32, 32):
                y = (y0 + f // 2) % (224 + 32) - 32
                if y > -8:
                    keys.append(W_GROUND)
                    boxes.append([x, y, 8, 8])
        off.append(len(keys))
    return Obs("objects", "g", o.fps, o.screen, o.frame, o.direction, o.shot, o.lives,
               o.score, o.stage, np.array(off), np.array(keys, np.int64),
               np.array(boxes, np.int32).reshape(-1, 4))


def _objects_case() -> str:
    out = r0.build_obs([_objects_world()], [None], seed=0, min_frames=1, max_clusters=40,
                       pickup_min_collects=1)
    ro, st = out["roles"], out["stats"]
    pk = observe.key_parts
    hud = sorted(tuple(k) for k in ro["hud_keys"])
    assert hud == sorted(pk(k) for k in (W_HUD,) + W_DIGITS), (hud, ro["hud"])
    in_cluster = {tuple(k): c for c, kk in ro["clusters"].items() for k in kk}
    assert not set(hud) & set(in_cluster), ro["clusters"]
    enemy = {pk(k) for k in W_ENEMY} | {(pk(k)[0], W_FLASH) for k in W_ENEMY}
    (c_enemy,) = {in_cluster.get(k) for k in enemy}
    assert c_enemy is not None, (enemy, ro["clusters"])
    assert sorted(map(tuple, ro["clusters"][c_enemy])) == sorted(enemy), ro["clusters"]
    assert ro["links"]["parts"] == [["%d:%d" % pk(W_BODY), "%d:%d" % pk(W_TURRET)]], ro["links"]
    assert in_cluster[pk(W_BODY)] == in_cluster[pk(W_TURRET)], ro["clusters"]
    c_ground = in_cluster[pk(W_GROUND)]
    assert ro["ground"] == [c_ground], (ro["ground"], ro["ground_windows"])
    deaths = [d for a in out["history"]["attempts"] for d in a["privileged"]["deaths"]]
    assert len(deaths) == 5 and {d["cause"] for d in deaths} == {c_enemy}, deaths
    assert st["oracle"]["deadly"] == 1, st["oracle"]
    return "HUD %d keys, enemy object of %d keys, ground %s" % (len(hud), len(enemy), c_ground)


def _cause_case() -> None:
    """The death's cause is the overlapping cluster with the most of its box on the player,
    ground excluded: a ground tile wholly under the player loses to a bullet that only grazes
    it."""
    G, B = 300 * 65536, 301 * 65536
    up = roles_mod.Frame(up=np.array([0.0, -1.0]), right=np.array([1.0, 0.0]))
    n = 100
    keys, boxes, off = [], [], [0]
    for s in range(n):
        keys += [G, B]
        boxes += [[52, 52, 6, 6], [60, 30 + s * 3 // 10 if s < 80 else 60, 6, 6]]
        off.append(len(keys))
    lives = np.full(n, 2, np.int64)
    lives[85:] = 1
    obs = Obs("cause", "g", 60.0, (160, 120), np.arange(1, n + 1), np.zeros(n, np.int64),
              np.zeros(n, bool), lives, np.zeros(n, np.int64), np.zeros(n, np.int64),
              np.array(off), np.array(keys, np.int64), np.array(boxes, np.int32).reshape(-1, 4))
    pb = np.tile(np.array([50, 50, 12, 12], np.int32), (n, 1))
    pb[80:] = -1
    tr = events.track(obs, {G: 0, B: 1}, [])
    for ground, want in (((), "c1"), ((0,), "c2")):
        a = events.extract_attempt(obs, (0, n - 1), tr, ["c1", "c2"], pb, [], up, 1,
                                   ground=ground)
        (d,) = a["privileged"]["deaths"]
        assert d["cause"] == want, (ground, a["summary"]["deaths"])


def _still_key_case() -> None:
    """A sprite that fits the inputs but stays within a few pixels (scenery's jitter) isn't the
    player: the inputs change every 3 frames, each direction followed by its opposite (so
    the sprites come back); the player moves 12 px per frame along them, the still key 1 px."""
    P, J = 50 * 65536, 51 * 65536
    n = 1200
    rng = np.random.default_rng(0)
    d = rng.integers(0, 9, n // 6)
    opposite = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])
    direction = np.repeat(np.stack([d, opposite[d]], axis=1).ravel(), 3)
    pos, jit = np.array([100.0, 100.0]), np.array([20.0, 20.0])
    keys, boxes, off = [], [], [0]
    for f in range(n):
        keys += [P, J]
        boxes += [[int(pos[0]), int(pos[1]), 12, 12], [int(jit[0]), int(jit[1]), 8, 8]]
        off.append(len(keys))
        pos = pos + 12 * roles_mod.DIR_VEC[direction[f]]
        jit = jit + roles_mod.DIR_VEC[direction[f]]
    obs = Obs("still", "g", 60.0, (320, 224), np.arange(1, n + 1), direction,
              np.zeros(n, bool), np.ones(n, np.int64), np.zeros(n, np.int64),
              np.zeros(n, np.int64), np.array(off), np.array(keys, np.int64),
              np.array(boxes, np.int32).reshape(-1, 4))
    ro = roles_mod.identify([obs], [np.ones(n, bool)])
    assert list(ro.player_keys) == [P], (ro.player_keys, ro.fit)
    j = ro.fit[J]
    assert j["r2"] >= roles_mod.PLAYER_R2 and j["range_px"] < roles_mod.PLAYER_MIN_RANGE_PX, \
        (j, ro.fit[P])


def _vanish_cause_case() -> None:
    """The bullet is removed on the hit's sample while the ship is still drawn (Strikers 1945):
    the death's last player sample shows no bullet, the sample before it does. The cause comes
    from that one (``CAUSE_LOOKBACK``), for RAM's deaths and the sprite cue alike; with the
    bullet outside the vocabulary the death has no cause and counts in ``_deaths_oov``."""
    B = 301 * 65536
    up = roles_mod.Frame(up=np.array([0.0, -1.0]), right=np.array([1.0, 0.0]))
    n = 150
    keys, boxes, off = [], [], [0]
    for s in range(n):
        if s < 80:                       # falls onto the ship, overlapping from sample 70
            keys.append(B)
            boxes.append([53, s - 18 if s < 70 else 53, 6, 6])
        off.append(len(keys))
    lives = np.full(n, 2, np.int64)
    lives[90:] = 1
    obs = Obs("vanish", "g", 60.0, (160, 120), np.arange(1, n + 1), np.zeros(n, np.int64),
              np.zeros(n, bool), lives, np.zeros(n, np.int64), np.zeros(n, np.int64),
              np.array(off), np.array(keys, np.int64), np.array(boxes, np.int32).reshape(-1, 4))
    pb = np.tile(np.array([50, 50, 12, 12], np.int32), (n, 1))
    pb[81:] = -1                         # drawn one sample after the bullet went
    a = events.extract_attempt(obs, (0, n - 1), events.track(obs, {B: 0}, []), ["c1"], pb, [],
                               up, 1)
    (d,) = a["summary"]["deaths"]
    assert d["t"] == _t(81) and d["overlap"] == "c1", a["summary"]["deaths"]
    assert [c["cause"] for c in a["_cue"]] == ["c1"], a["_cue"]
    assert a["_deaths_oov"] == 0
    keep = events.CAUSE_LOOKBACK
    try:                                 # the case needs the lookback
        events.CAUSE_LOOKBACK = 0
        a0 = events.extract_attempt(obs, (0, n - 1), events.track(obs, {B: 0}, []), ["c1"], pb,
                                    [], up, 1)
    finally:
        events.CAUSE_LOOKBACK = keep
    assert a0["summary"]["deaths"][0]["overlap"] is None, a0["summary"]["deaths"]
    a = events.extract_attempt(obs, (0, n - 1), events.track(obs, {}, []), ["c1"], pb, [], up, 1,
                               oov_keys=[B])
    assert a["summary"]["deaths"][0]["overlap"] is None and a["_deaths_oov"] == 1, a


def _collect_cases() -> int:
    """An object that vanishes while touching the ship is collected only when no shot
    overlapped it in the ``VANISH_WINDOW`` frames before and no score rise follows within that
    window: an enemy shot point-blank and a kill's debris aren't pickups."""
    E, S = 200 * 65536, 12 * 65536
    up = roles_mod.Frame(up=np.array([0.0, -1.0]), right=np.array([1.0, 0.0]))
    cases = 0
    for shot, scored, want in ((False, False, True), (True, False, False), (False, True, False)):
        n = 100
        keys, boxes, off = [], [], [0]
        for s in range(n):
            if 10 <= s <= 40:               # on the ship, gone from sample 41
                keys.append(E)
                boxes.append([52, 52, 6, 6])
            if shot and 35 <= s <= 40:       # flies up into it from below
                keys.append(S)
                boxes.append([53, 52 + (40 - s) * 3, 4, 4])
            off.append(len(keys))
        lives = np.ones(n, np.int64)
        lives[-1] = 0
        score = np.zeros(n, np.int64)
        if scored:
            score[43:] = 100
        obs = Obs("collect", "g", 60.0, (160, 120), np.arange(1, n + 1), np.zeros(n, np.int64),
                  np.ones(n, bool), lives, score, np.zeros(n, np.int64), np.array(off),
                  np.array(keys, np.int64), np.array(boxes, np.int32).reshape(-1, 4))
        pb = np.tile(np.array([50, 50, 12, 12], np.int32), (n, 1))
        a = events.extract_attempt(obs, (0, n - 1), events.track(obs, {E: 0}, [S]), ["c1"], pb,
                                   [S], up, 1)
        assert a["summary"]["contacts"] == [{"t": _t(11), "cluster": "c1", "vanished": True}], \
            (shot, scored, a["summary"]["contacts"])
        assert bool(a["privileged"]["collects"]) == want, (shot, scored, a["privileged"])
        cases += 1
    # The evidence rule: c1 (3 collects of 4 vanishing contacts, 9 contacts) is a pickup; c2
    # (2 collects) and c3 (3 of 10 vanishing contacts) aren't, and lose their collects.
    att = {"summary": {"contacts": [{"cluster": c, "vanished": v} for c, v in
                                    [("c1", True)] * 4 + [("c1", False)] * 5 +
                                    [("c2", True)] * 2 + [("c3", True)] * 10]},
           "privileged": {"collects": [{"t": 0.0, "cluster": c, "life_lost": False}
                                       for c in ["c1"] * 3 + ["c2"] * 2 + ["c3"] * 3]}}
    ev = events.pickup_evidence([att], 3)
    assert {c: v["pickup"] for c, v in ev.items()} == {"c1": True, "c2": False, "c3": False}, ev
    assert {c["cluster"] for c in att["privileged"]["collects"]} == {"c1"}, att
    return cases + 1


def _bomb_case() -> None:
    """A key that spawns only in the ``BOMB_WINDOW`` frames after an isolated bomb press (a
    blast, far from the ship) is player-owned; an enemy spawning all along isn't, and spawns
    after a run of presses (a random policy's) don't count."""
    P, X, Y = 50 * 65536, 60 * 65536, 61 * 65536
    n = 1500
    rng = np.random.default_rng(0)
    d = rng.integers(0, 9, n // 6)
    opposite = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])
    direction = np.repeat(np.stack([d, opposite[d]], axis=1).ravel(), 3)
    bomb = np.zeros(n, bool)
    presses = [100, 400, 700, 1000]
    for f in presses:
        bomb[f:f + 3] = True
    bomb[1250:1490:6] = True              # a run of presses: spawns after them say nothing
    pos = np.array([100.0, 100.0])
    keys, boxes, off = [], [], [0]
    for f in range(n):
        keys.append(P)
        boxes.append([int(pos[0]), int(pos[1]), 12, 12])
        since = [f - p for p in presses if 2 <= f - p < 22]
        if since or 1260 <= f < 1300:     # the blast: a new spot every sample
            keys.append(X)
            boxes.append([200 + (f % 4) * 20, 20, 16, 16])
        if f % 37 == 0:
            keys.append(Y)
            boxes.append([20 + (f % 5) * 20, 180, 8, 8])
        off.append(len(keys))
        pos = pos + 12 * roles_mod.DIR_VEC[direction[f]]
    obs = Obs("bomb", "g", 60.0, (320, 224), np.arange(1, n + 1), direction,
              np.zeros(n, bool), np.ones(n, np.int64), np.zeros(n, np.int64),
              np.zeros(n, np.int64), np.array(off), np.array(keys, np.int64),
              np.array(boxes, np.int32).reshape(-1, 4), bomb=bomb)
    ro = roles_mod.identify([obs], [np.ones(n, bool)])
    assert list(ro.player_keys) == [P], ro.fit
    assert X in ro.owned_keys and Y not in ro.owned_keys, (ro.owned_keys, ro.owned)
    assert ro.owned[X]["bomb_spawns"] == 80 and ro.owned[X]["after_bomb"] == 1.0, ro.owned[X]
    # Without a bomb slot recorded, the rule says nothing.
    obs.bomb = None
    assert X not in roles_mod.identify([obs], [np.ones(n, bool)]).owned_keys


def _gaps_case() -> None:
    """``roles.gaps``: edge to edge, 0 on touch or overlap, Euclidean past a corner."""
    a = np.array([10, 10, 10, 10])
    b = np.array([[15, 15, 4, 4], [20, 10, 5, 5], [30, 10, 5, 5], [23, 24, 2, 2]])
    assert np.allclose(roles_mod.gaps(a, b), [0, 0, 10, 5]), roles_mod.gaps(a, b)


def _kill_window_cases() -> int:
    """A shot overlaps an enemy, then is gone; the enemy is still drawn ``lag`` samples after
    the last overlap and the score rises 3 samples after the overlap's end plus ``lag``. A kill
    within VANISH_WINDOW frames after the overlap, none later (the plan's rule)."""
    E, S = 200 * 65536, 12 * 65536
    up = roles_mod.Frame(up=np.array([0.0, -1.0]), right=np.array([1.0, 0.0]))
    cases = 0
    for lag, want in ((0, True), (1, True), (3, True), (events.VANISH_WINDOW - 1, True),
                      (events.VANISH_WINDOW + 2, False)):
        n = 200
        keys, boxes, off = [], [], [0]
        for s in range(n):
            if s <= 40 + lag:
                keys.append(E)
                boxes.append([60, 40, 14, 14])
            if 30 <= s <= 40:                # flies up into the enemy, overlapping at its end
                keys.append(S)
                boxes.append([64, 44 + (40 - s) * 3, 4, 4])
            off.append(len(keys))
        lives = np.ones(n, np.int64)
        lives[-1] = 0
        score = np.zeros(n, np.int64)
        score[40 + lag + 3:] = 100
        obs = Obs("case", "g", 60.0, (160, 120), np.arange(1, n + 1), np.zeros(n, np.int64),
                  np.ones(n, bool), lives, score, np.zeros(n, np.int64), np.array(off),
                  np.array(keys, np.int64), np.array(boxes, np.int32).reshape(-1, 4))
        tr = events.track(obs, {E: 0}, [S])
        a = events.extract_attempt(obs, (0, n - 1), tr, ["c1"], np.full((n, 4), -1, np.int32),
                                   [S], up, 1)
        (ev,) = a["summary"]["score_events"]
        assert ev["vanished"] == [{"cluster": "c1", "shot_overlap": want}], (lag, ev)
        assert bool(a["privileged"]["kills"]) == want, (lag, a["privileged"])
        cases += 1
    return cases


def _reset_case() -> None:
    """Lives dropping 3 -> 0 at once (a demo's or a credit's reset) is no death, even with a
    sprite on the player; a single-life drop is one."""
    E = 200 * 65536
    up = roles_mod.Frame(up=np.array([0.0, -1.0]), right=np.array([1.0, 0.0]))
    for drop, want in ((3, 0), (1, 1)):
        n = 100
        keys, boxes, off = [], [], [0]
        for s in range(n):
            keys.append(E)
            boxes.append([52, 52, 6, 6])
            off.append(len(keys))
        lives = np.full(n, drop, np.int64)
        lives[-1] = 0
        obs = Obs("reset", "g", 60.0, (160, 120), np.arange(1, n + 1), np.zeros(n, np.int64),
                  np.zeros(n, bool), lives, np.zeros(n, np.int64), np.zeros(n, np.int64),
                  np.array(off), np.array(keys, np.int64),
                  np.array(boxes, np.int32).reshape(-1, 4))
        pb = np.tile(np.array([50, 50, 12, 12], np.int32), (n, 1))
        a = events.extract_attempt(obs, (0, n - 1), events.track(obs, {E: 0}, []), ["c1"], pb,
                                   [], up, 1)
        assert len(a["summary"]["deaths"]) == want, (drop, a["summary"]["deaths"])


def _rewrite_meta(src: str, dst: str, **changes) -> None:
    import json
    import zipfile
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
        for name in zi.namelist():
            data = zi.read(name)
            if name == "meta.json":
                meta = json.loads(data)
                meta.update(changes)
                data = json.dumps(meta).encode()
            zo.writestr(name, data)
