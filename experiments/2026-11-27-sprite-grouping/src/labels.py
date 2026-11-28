"""The user's labels: vocabulary, the labels.json and roles_<game>.json formats, loading and
validation (plan.md, "The user's labelling")."""

import json

ROLES = ("player", "player_shot", "enemy", "enemy_bullet", "pickup", "effect", "hud", "other")
ROLE_KEYS = {str(k + 1): r for k, r in enumerate(ROLES)}
X6_ROLES = ("player", "player_shot", "enemy", "enemy_bullet", "pickup", "other")
X6_MAP = {
    "player": "player",
    "player_shot": "player_shot",
    "enemy": "enemy",
    "enemy_bullet": "enemy_bullet",
    "pickup": "pickup",
    "effect": "other",
    "hud": "other",
    "other": "other",
}
LABELS_VERSION = 1
# Role suggestions (added mid-labelling at the user's request, 2026-11-27): a frame label's
# "suggestions" says whether the labeller offered them on that frame ("on"), withheld them
# ("off": the blind repeats), or predates them ("before"; filled in by the export for frames
# saved earlier). Each sprite in an object has "role_source": "user" (a role key) or
# "suggested" (an accepted suggestion, unchanged), and "suggested": the role offered on it,
# if any. Gallery entries' "source" is "frames", "gallery" or "suggested" (a neighbour's role).
# A hidden sprite may carry "forced": true: the user force-saved the frame (Shift+Enter, added
# at her request 2026-11-28), which marks every sprite still unlabelled as hidden.
SUGGESTIONS = ("on", "off", "before")
ROLE_SOURCES = ("user", "suggested")
GALLERY_SOURCES = ("frames", "gallery", "suggested")
ROLES_VERSION = 1


def frame_key(capture, list_index):
    return "%s@%d" % (capture, int(list_index))


class FrameGT:
    """One labelled frame, in the form the scorer wants."""

    def __init__(self, fl):
        self.capture = fl["capture"]
        self.list_index = int(fl["list_index"])
        self.repeat = bool(fl.get("repeat", False))
        self.practice = bool(fl.get("practice", False))
        self.seconds = float(fl.get("seconds", 0.0))
        role_of = {o["id"]: o["role"] for o in fl["objects"]}
        members = {}
        self.hidden = set()
        self.sprite_ids = []
        for s in fl["sprites"]:
            i = int(s["i"])
            self.sprite_ids.append(i)
            if s.get("hidden"):
                self.hidden.add(i)
            elif s.get("object") is not None:
                members.setdefault(s["object"], set()).add(i)
        self.objects = [(members[k], role_of[k]) for k in sorted(members, key=lambda k: min(members[k]))]
        self.gt = [o for o, r in self.objects if r != "hud"]
        self.gt_roles = [r for o, r in self.objects if r != "hud"]
        self.hud_sprites = set().union(*[o for o, r in self.objects if r == "hud"]) if self.objects else set()
        self.drawn = [(tuple(d["box"]), d["role"]) for d in fl.get("drawn", [])]
        self.drawn_non_hud = [d for d in self.drawn if d[1] != "hud"]
        self.sprite_role = {}
        for o, r in self.objects:
            for i in o:
                self.sprite_role[i] = r


def validate_frame_label(fl, visible_ids):
    """Every listed-visible sprite is in exactly one object or hidden; roles in the vocabulary."""
    ids = [int(s["i"]) for s in fl["sprites"]]
    if sorted(ids) != sorted(int(i) for i in visible_ids):
        raise ValueError("%s: labelled sprites differ from the list's visible ones" % frame_key(fl["capture"], fl["list_index"]))
    obj_ids = {o["id"] for o in fl["objects"]}
    used = set()
    for s in fl["sprites"]:
        if s.get("hidden"):
            if s.get("object") is not None:
                raise ValueError("hidden sprite in an object")
        else:
            if "forced" in s:
                raise ValueError("sprite %s: forced on a sprite that is not hidden" % s["i"])
            if s.get("object") not in obj_ids:
                raise ValueError("%s: sprite %s has no object" % (frame_key(fl["capture"], fl["list_index"]), s["i"]))
            used.add(s["object"])
        if s.get("forced", True) is not True:
            raise ValueError("sprite %s: bad forced %r" % (s["i"], s.get("forced")))
    for o in fl["objects"]:
        if o["role"] not in ROLES:
            raise ValueError("unknown role %r" % o["role"])
    role_of = {o["id"]: o["role"] for o in fl["objects"]}
    if fl.get("suggestions", "before") not in SUGGESTIONS:
        raise ValueError("bad suggestions %r" % fl.get("suggestions"))
    for s in fl["sprites"]:
        src, sug = s.get("role_source", "user"), s.get("suggested")
        if src not in ROLE_SOURCES or (sug is not None and sug not in ROLES):
            raise ValueError("sprite %s: bad role_source or suggested" % s["i"])
        if src == "suggested" and (s.get("hidden") or sug != role_of.get(s.get("object"))):
            raise ValueError("sprite %s: role_source suggested but its role is not the suggestion" % s["i"])
        if sug is not None and fl.get("suggestions") != "on":
            raise ValueError("sprite %s: a suggestion on a frame without suggestions" % s["i"])
    if used != obj_ids:
        raise ValueError("empty object")
    for d in fl.get("drawn", []):
        if d["role"] not in ROLES or len(d["box"]) != 4:
            raise ValueError("bad drawn box")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def dump_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def validate_roles(r):
    if r.get("version") != ROLES_VERSION:
        raise ValueError("roles version")
    for k in ("game", "capture", "shard_sha256", "coverage", "entries"):
        if k not in r:
            raise ValueError("roles: missing %s" % k)
    seen = set()
    for e in r["entries"]:
        if e["role"] not in ROLES or e["x6_role"] != X6_MAP[e["role"]] or e["source"] not in GALLERY_SOURCES:
            raise ValueError("roles: bad entry %r" % e)
        k = (int(e["code"]), int(e["palette"]))
        if k in seen:
            raise ValueError("roles: duplicate entry %r" % (k,))
        seen.add(k)
    inst = [e["instances"] for e in r["entries"]]
    if inst != sorted(inst, reverse=True):
        raise ValueError("roles: entries not sorted by instances")
