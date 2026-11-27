"""Type-agnostic sprite features: box centre, velocity and size (plan, "Points and roles").

Tile code and palette are never features; they only look up role labels for scoring.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_PX = 16.0
ROLES = ("player", "player_shot", "enemy", "enemy_bullet", "pickup", "other")
ROLE_INDEX = {r: i for i, r in enumerate(ROLES)}
UNLABELLED = -1
FEATURES = ("x", "y", "vx", "vy", "w", "h")


def centres(rec):
    """Box centres (x, y) and sizes (w, h) as float64 arrays."""
    w = rec["width"].astype(np.float64)
    h = rec["height"].astype(np.float64)
    cx = rec["x"].astype(np.float64) + w / 2.0
    cy = rec["y"].astype(np.float64) + h / 2.0
    return cx, cy, w, h


def match_velocity(cur, prev, gate=GATE_PX):
    """Velocity of each sprite in `cur` from its match in `prev` (the frame before).

    Sprites are matched by Hungarian assignment on centre distance among sprites of the same
    box size; a match farther than `gate` pixels is no match. Each sprite may stay unmatched at
    cost `gate` (augmented assignment), so a far forced pairing never displaces a near one.
    Returns (vx, vy, matched) for `cur`'s sprites, in `cur`'s order; unmatched get zero.
    """
    n = len(cur)
    vx = np.zeros(n)
    vy = np.zeros(n)
    matched = np.zeros(n, dtype=bool)
    if n == 0 or len(prev) == 0:
        return vx, vy, matched
    cx, cy, cw, ch = centres(cur)
    px, py, pw, ph = centres(prev)
    big = 1e9
    cur_keys = cw * 4096.0 + ch
    prev_keys = pw * 4096.0 + ph
    for key in np.unique(cur_keys):
        ci = np.nonzero(cur_keys == key)[0]
        pi = np.nonzero(prev_keys == key)[0]
        if len(pi) == 0:
            continue
        d = np.hypot(cx[ci, None] - px[None, pi], cy[ci, None] - py[None, pi])
        d = np.where(d <= gate, d, big)
        m, k = len(ci), len(pi)
        a = np.full((m + k, k + m), big)
        a[:m, :k] = d
        a[:m, k:] = np.where(np.eye(m, dtype=bool), gate, big)
        a[m:, :k] = np.where(np.eye(k, dtype=bool), gate, big)
        a[m:, k:] = 0.0
        r, c = linear_sum_assignment(a)
        for rr, cc in zip(r, c):
            if rr < m and cc < k and d[rr, cc] <= gate:
                j, q = ci[rr], pi[cc]
                vx[j] = cx[j] - px[q]
                vy[j] = cy[j] - py[q]
                matched[j] = True
    return vx, vy, matched


def role_lookup(table):
    """{(code, palette): role index} from a roles_<game>.json dict."""
    out = {}
    for e in table["entries"]:
        role = e["x6_role"]
        if role not in ROLE_INDEX:
            raise ValueError(f"unknown role {role!r}")
        out[(int(e["code"]), int(e["palette"]))] = ROLE_INDEX[role]
    return out


def frame_points(shard, i, lookup):
    """Visible sprites of frame index i: features (m x 6), roles (m,), matched flags (m,)."""
    cur = shard.visible(i)
    prev = shard.visible(i - 1) if i > 0 else cur[:0]
    vx, vy, matched = match_velocity(cur, prev)
    cx, cy, w, h = centres(cur)
    feats = np.stack([cx, cy, vx, vy, w, h], axis=1) if len(cur) else np.zeros((0, 6))
    roles = np.array(
        [lookup.get((int(c), int(p)), UNLABELLED) for c, p in zip(cur["code"], cur["palette"])],
        dtype=np.int64,
    )
    return feats, roles, matched


def window_frames(k, window, stride):
    """Frame indices of window k: window*k .. window*k + window - 1, every stride-th."""
    return np.arange(window * k, window * (k + 1), stride)


class Window:
    """Every visible sprite of a window's sampled frames, with its step index."""

    def __init__(self, shard, k, window, stride, lookup):
        self.k = k
        self.frames = window_frames(k, window, stride)
        feats, roles, matched, step = [], [], [], []
        self.per_step = []
        for s, i in enumerate(self.frames):
            f, r, m = frame_points(shard, int(i), lookup)
            self.per_step.append(f)
            feats.append(f)
            roles.append(r)
            matched.append(m)
            step.append(np.full(len(r), s))
        self.feats = np.concatenate(feats) if feats else np.zeros((0, 6))
        self.roles = np.concatenate(roles)
        self.matched = np.concatenate(matched)
        self.step = np.concatenate(step)
        # The action after each sampled frame: the next frame's (the shard's sample label rule).
        nxt = np.minimum(self.frames + 1, shard.frames - 1)
        self.direction = shard.frame_direction[nxt].astype(np.int64)
        self.buttons = shard.frame_buttons[nxt].astype(np.int64)

    def sample(self, n, seed):
        """n points uniformly without replacement (all of them when fewer)."""
        rng = np.random.default_rng(seed)
        total = len(self.roles)
        idx = np.sort(rng.choice(total, size=min(n, total), replace=False))
        return idx


def pooled_zscore(a, b):
    """z-score both sides with the mean and std of their union (per feature)."""
    u = np.concatenate([a, b])
    mu = u.mean(axis=0)
    sd = u.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (a - mu) / sd, (b - mu) / sd, mu, sd


# Direction 0 neutral, 1-8 clockwise from up (harness docs/actions.md); screen y grows down.
_ANG = np.deg2rad(np.arange(8) * 45.0)
DIR_VEC = np.vstack([[0.0, 0.0], np.stack([np.sin(_ANG), -np.cos(_ANG)], axis=1)])


def reading_order(f):
    """Sprite order by (y, x), ties broken by the other features, so list order can't matter."""
    return np.lexsort((f[:, 5], f[:, 4], f[:, 3], f[:, 2], f[:, 0], f[:, 1]))


def step_vectors(per_step, direction, buttons, K, mu, sd):
    """GWIL-style state-action vectors (T x (6K + 4)) for the cost arm.

    State: the K visible sprites nearest the top-left in (y, x) order, z-scored with (mu, sd),
    zero-padded to K. Action: direction as a unit vector, shot and bomb bits.
    """
    T = len(per_step)
    out = np.zeros((T, 6 * K + 4))
    for t, f in enumerate(per_step):
        if len(f):
            order = reading_order(f)[:K]
            z = (f[order] - mu) / sd
            out[t, : 6 * len(order)] = z.ravel()
        out[t, 6 * K : 6 * K + 2] = DIR_VEC[direction[t]]
        out[t, 6 * K + 2] = buttons[t] & 1
        out[t, 6 * K + 3] = (buttons[t] >> 1) & 1
    return out


def step_sets(per_step, K, mu, sd):
    """Each step's selected sprites as a z-scored (m x 6) set, m <= K, for the set distance."""
    sets = []
    for f in per_step:
        if len(f):
            order = reading_order(f)[:K]
            sets.append((f[order] - mu) / sd)
        else:
            sets.append(np.zeros((0, 6)))
    return sets


def hungarian_set_distance(a, b, unmatched=1.0):
    """Assignment distance between two sprite sets; each unmatched sprite costs `unmatched`."""
    m, k = len(a), len(b)
    if m == 0 or k == 0:
        return unmatched * (m + k)
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    r, c = linear_sum_assignment(d)
    return float(d[r, c].sum()) + unmatched * abs(m - k)


def set_distance_matrix(sets, unmatched=1.0):
    T = len(sets)
    D = np.zeros((T, T))
    for i in range(T):
        for j in range(i + 1, T):
            D[i, j] = D[j, i] = hungarian_set_distance(sets[i], sets[j], unmatched)
    return D
