"""check_labeller (Hypothesis): the display rotation maps native coordinates to the upright view
and back exactly (and agrees with the rotated image); labels.json and roles_<game>.json
round-trip through the exporter and loader, every role is in the vocabulary, the X3 -> X6 role
map is total, and coverage recomputed from the capture equals the stored value. Role
suggestions: strict majority (ties give none), gallery neighbours (group span first, then the
nearest known code of the palette, disagreement gives none, no chaining), and the label
validator's rules for role_source / suggested."""

import os
import tempfile

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import roles as R
import view
from labels import ROLES, X6_MAP, X6_ROLES, FrameGT, dump_json, load_json, validate_frame_label, validate_roles

N_EXAMPLES = 300
SCREEN = (320, 224)


@settings(max_examples=N_EXAMPLES, derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
@given(st.sampled_from(view.MODES), st.integers(0, SCREEN[0] - 1), st.integers(0, SCREEN[1] - 1),
       st.integers(1, 64), st.integers(1, 64))
def _rotation(mode, x, y, w, h):
    # a pixel lands where the rotated image puts it
    img = np.zeros((SCREEN[1], SCREEN[0]), np.uint8)
    img[y, x] = 1
    r = view.rotate_image(img, mode)
    (_, size) = view.affine(mode, SCREEN)
    assert r.shape == (size[1], size[0])
    u, v = view.to_display((x + 0.5, y + 0.5), mode, SCREEN)
    vv, uu = np.argwhere(r == 1)[0]
    assert (int(np.floor(u)), int(np.floor(v))) == (int(uu), int(vv))
    # boxes round-trip
    b = (x, y, x + w, y + h)
    assert view.box_to_native(view.box_to_display(b, mode, SCREEN), mode, SCREEN) == b
    assert view.to_native(view.to_display((x, y), mode, SCREEN), mode, SCREEN) == (x, y)


def _vocab():
    assert set(X6_MAP) == set(ROLES), "X3 -> X6 map not total"
    assert set(X6_MAP.values()) <= set(X6_ROLES)


def _suggest():
    assert R.strict_majority(["enemy", "enemy", "effect"]) == "enemy"
    assert R.strict_majority(["enemy", "effect"]) is None and R.strict_majority([]) is None
    assert R.strict_majority(["hud", R.HIDDEN, R.HIDDEN]) == R.HIDDEN
    known = {(10, 1): "enemy", (15, 1): "effect", (40, 1): "enemy", (42, 1): "effect", (19, 2): "hud"}
    spans = [(2, 18, 22, "player")]
    keys = [(10, 1), (11, 1), (12, 1), (13, 1), (20, 2), (30, 1), (41, 1), (17, 1)]
    got = {k: v[0] for k, v in R.neighbour_suggestions(keys, known, spans).items()}
    assert got == {(11, 1): "enemy", (12, 1): "enemy", (13, 1): "effect", (20, 2): "player", (17, 1): "effect"}, got
    base = {"capture": "c", "list_index": 0, "suggestions": "on", "objects": [{"id": 1, "role": "enemy"}], "drawn": []}
    ok = dict(base, sprites=[{"i": 0, "object": 1, "role_source": "suggested", "suggested": "enemy"},
                             {"i": 1, "hidden": True, "object": None, "suggested": "effect"}])
    validate_frame_label(ok, [0, 1])
    bad = [dict(base, sprites=[{"i": 0, "object": 1, "role_source": "suggested", "suggested": "effect"}]),
           dict(base, suggestions="off", sprites=[{"i": 0, "object": 1, "role_source": "user", "suggested": "enemy"}]),
           dict(base, sprites=[{"i": 0, "object": 1, "role_source": "guess"}])]
    for b in bad:
        try:
            validate_frame_label(b, [0])
        except ValueError:
            continue
        raise AssertionError("accepted %r" % b)


def _roundtrip(labels, shards_by_id, roles_states, tmp):
    p = os.path.join(tmp, "labels.json")
    dump_json(labels, p)
    back = load_json(p)
    assert back == labels
    for fl in back["frames"]:
        recs = shards_by_id[fl["capture"]].sprites(int(fl["list_index"]))
        vis = np.nonzero((recs["flags"] & 4) != 0)[0].tolist()
        validate_frame_label(fl, vis)
        g = FrameGT(fl)
        assert all(r in ROLES for _, r in g.objects)
    out = []
    for game, (shard, sha, state) in roles_states.items():
        t = R.pair_table(shard)
        rf = R.roles_file(game, shard, sha, t, state)
        q = os.path.join(tmp, "roles_%s.json" % game)
        dump_json(rf, q)
        back = load_json(q)
        validate_roles(back)
        assert abs(R.coverage_of(back, t) - back["coverage"]) < 1e-12
        out.append(back)
    return out


def check_roles_files(paths, shards_by_capture):
    """For the committed roles files (full run): valid, and coverage recomputed from the capture."""
    res = []
    for p in paths:
        r = load_json(p)
        validate_roles(r)
        t = R.pair_table(shards_by_capture[r["capture"]])
        cov = R.coverage_of(r, t)
        assert abs(cov - r["coverage"]) < 1e-9, "%s: coverage %.6f stored, %.6f recomputed" % (p, r["coverage"], cov)
        res.append((r["game"], cov, len(r["entries"])))
    return res


def run(labels=None, shards_by_id=None, roles_states=None):
    _rotation()
    _vocab()
    _suggest()
    msg = "%d rotation examples, role map total, suggestion rules" % N_EXAMPLES
    if labels is not None:
        with tempfile.TemporaryDirectory() as tmp:
            _roundtrip(labels, shards_by_id, roles_states or {}, tmp)
        msg += ", %d frame labels and %d roles files round-trip" % (len(labels["frames"]), len(roles_states or {}))
    return msg
