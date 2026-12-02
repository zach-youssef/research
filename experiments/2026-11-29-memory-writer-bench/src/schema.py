"""Affordance table v0, its edit operations, and the JSON schemas every writer client uses.

A table is a plain JSON-native dict, so it serialises byte-stably with
``json.dumps(..., sort_keys=True)``:

    {"version": 0,
     "clusters": {"c17": {"contact": "death", "shootable": "yes", "hits": 3,
                          "conf": {"contact": 0.8, "shootable": 0.6, "hits": 0.5}}},
     "strategy": {"text": "...", "priority_targets": ["c3"], "collect": ["all"],
                  "bomb": "when_cornered"}}

A field that was never set (or was cleared) is absent. The three scored affordances are read
off two fields: deadly is ``contact == "death"``, pickup is ``contact == "pickup"``, shootable
is ``shootable == "yes"``. ``hits`` and the strategy are X18's and the writer's own use; they
aren't in ``f1``.

Edits (the writer's and X18's output) are a list of:

    {"op": "set", "cluster": "c17", "field": "contact", "value": "death", "confidence": 0.8}
    {"op": "clear", "cluster": "c17", "field": "contact"}
    {"op": "set_strategy", "field": "bomb", "value": "never"}

``parse_output`` is the authority on validity. The exported JSON schema is what the model
server constrains generation with; it accepts a superset of what ``parse_output`` accepts in one
respect only, insights that mention a cluster id (a negative pattern llama.cpp's grammar can't
express), and ``checks/check_schema_export`` holds the two to that.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VERSION = 0

CONTACT_VALUES = ("death", "harmless", "pickup", "unknown")
SHOOTABLE_VALUES = ("yes", "no", "unknown")
BOMB_VALUES = ("never", "when_cornered", "on_boss", "on_timer", "freely")
CLUSTER_FIELDS = ("contact", "shootable", "hits")
STRATEGY_FIELDS = ("text", "priority_targets", "collect", "bomb")
COLLECT_ALL = "all"

HITS_MIN, HITS_MAX = 1, 999
STRATEGY_TEXT_MAX = 300
INSIGHTS_MAX = 5
INSIGHT_LEN_MAX = 200
QUESTION_LEN_MAX = 300
EDITS_MAX = 200
LIST_MAX = 40
VISION_OBJECTS_MAX = 40     # the Lv probe's positions per frame
VISION_COORD_MAX = 1000     # px; native Psikyo frames are 320 x 224

CLUSTER_ID_RE = re.compile(r"c[0-9]{1,4}")   # used with fullmatch
CLUSTER_ID_PATTERN = "^c[0-9]{1,4}$"
# A cluster id anywhere in free text: insights must be generic, in descriptor terms.
CLUSTER_ID_IN_TEXT_RE = re.compile(r"\bc[0-9]{1,4}\b")

AFFORDANCES = ("deadly", "shootable", "pickup")


class SchemaError(ValueError):
    """An output or edit that doesn't follow schema v0."""


# --------------------------------------------------------------------------------- tables

def empty_table() -> Dict[str, Any]:
    return {"version": VERSION, "clusters": {}, "strategy": {}}


def affordance(table: Dict[str, Any], cluster: str, name: str) -> bool:
    """Whether ``table`` predicts affordance ``name`` for ``cluster`` (unset or unknown: no)."""
    c = table["clusters"].get(cluster, {})
    if name == "deadly":
        return c.get("contact") == "death"
    if name == "pickup":
        return c.get("contact") == "pickup"
    if name == "shootable":
        return c.get("shootable") == "yes"
    raise KeyError(name)


def canonical(obj: Any) -> str:
    """Byte-stable JSON text of a table, edit list or any JSON-native value."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# ---------------------------------------------------------------------------------- edits

def _is_int(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and v.is_integer()


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_keys(obj: Dict[str, Any], required: Sequence[str], optional: Sequence[str] = ()) -> None:
    missing = [k for k in required if k not in obj]
    if missing:
        raise SchemaError("missing %s" % ", ".join(missing))
    extra = sorted(set(obj) - set(required) - set(optional))
    if extra:
        raise SchemaError("unexpected %s" % ", ".join(extra))


def _check_cluster(cid: Any, cluster_ids: Optional[Iterable[str]]) -> str:
    if not isinstance(cid, str) or not CLUSTER_ID_RE.fullmatch(cid):
        raise SchemaError("bad cluster id %r" % (cid,))
    if cluster_ids is not None and cid not in cluster_ids:
        raise SchemaError("unknown cluster id %s" % cid)
    return cid


def _check_cluster_list(v: Any, cluster_ids: Optional[Iterable[str]], allow_all: bool) -> List[str]:
    if not isinstance(v, list) or len(v) > LIST_MAX:
        raise SchemaError("expected a list of at most %d cluster ids" % LIST_MAX)
    out: List[str] = []
    for x in v:
        if allow_all and x == COLLECT_ALL:
            item = COLLECT_ALL
        else:
            item = _check_cluster(x, cluster_ids)
        if item not in out:  # duplicates collapse; order kept
            out.append(item)
    return out


def parse_edit(e: Any, cluster_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Validate one edit and return its normalised copy (ints as int, lists deduplicated)."""
    if not isinstance(e, dict):
        raise SchemaError("edit is not an object")
    op = e.get("op")
    if op == "set":
        _check_keys(e, ("op", "cluster", "field", "value", "confidence"))
        cid = _check_cluster(e["cluster"], cluster_ids)
        field, value, conf = e["field"], e["value"], e["confidence"]
        if field == "contact":
            if value not in CONTACT_VALUES:
                raise SchemaError("bad contact value %r" % (value,))
        elif field == "shootable":
            if value not in SHOOTABLE_VALUES:
                raise SchemaError("bad shootable value %r" % (value,))
        elif field == "hits":
            if not _is_int(value) or not HITS_MIN <= value <= HITS_MAX:
                raise SchemaError("bad hits value %r" % (value,))
            value = int(value)
        else:
            raise SchemaError("bad field %r" % (field,))
        if not _is_number(conf) or not 0.0 <= conf <= 1.0:
            raise SchemaError("bad confidence %r" % (conf,))
        return {"op": "set", "cluster": cid, "field": field, "value": value,
                "confidence": float(conf)}
    if op == "clear":
        _check_keys(e, ("op", "cluster", "field"))
        cid = _check_cluster(e["cluster"], cluster_ids)
        if e["field"] not in CLUSTER_FIELDS:
            raise SchemaError("bad field %r" % (e["field"],))
        return {"op": "clear", "cluster": cid, "field": e["field"]}
    if op == "set_strategy":
        _check_keys(e, ("op", "field", "value"))
        field, value = e["field"], e["value"]
        if field == "text":
            if not isinstance(value, str) or len(value) > STRATEGY_TEXT_MAX:
                raise SchemaError("strategy text must be a string of <= %d characters"
                                  % STRATEGY_TEXT_MAX)
        elif field == "priority_targets":
            value = _check_cluster_list(value, cluster_ids, allow_all=False)
        elif field == "collect":
            value = _check_cluster_list(value, cluster_ids, allow_all=True)
        elif field == "bomb":
            if value not in BOMB_VALUES:
                raise SchemaError("bad bomb value %r" % (value,))
        else:
            raise SchemaError("bad strategy field %r" % (field,))
        return {"op": "set_strategy", "field": field, "value": value}
    raise SchemaError("bad op %r" % (op,))


def apply_edits(table: Dict[str, Any], edits: Iterable[Dict[str, Any]],
                cluster_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Apply validated edits in order to a copy of ``table`` and return it."""
    out = copy.deepcopy(table)
    for raw in edits:
        e = parse_edit(raw, cluster_ids)
        if e["op"] == "set":
            c = out["clusters"].setdefault(e["cluster"], {})
            c[e["field"]] = e["value"]
            c.setdefault("conf", {})[e["field"]] = e["confidence"]
        elif e["op"] == "clear":
            c = out["clusters"].get(e["cluster"])
            if c is not None:
                c.pop(e["field"], None)
                c.get("conf", {}).pop(e["field"], None)
                if not c.get("conf"):
                    c.pop("conf", None)
                if not c:
                    del out["clusters"][e["cluster"]]
        else:
            out["strategy"][e["field"]] = e["value"]
    return out


def table_to_edits(table: Dict[str, Any], default_confidence: float) -> List[Dict[str, Any]]:
    """The edit list that builds ``table`` from an empty one (sorted, so it is canonical).
    A set field without a stored confidence gets ``default_confidence``."""
    edits: List[Dict[str, Any]] = []
    for cid in sorted(table["clusters"]):
        c = table["clusters"][cid]
        for field in CLUSTER_FIELDS:
            if field in c:
                edits.append({"op": "set", "cluster": cid, "field": field, "value": c[field],
                              "confidence": c.get("conf", {}).get(field, default_confidence)})
    for field in STRATEGY_FIELDS:
        if field in table["strategy"]:
            edits.append({"op": "set_strategy", "field": field,
                          "value": table["strategy"][field]})
    return edits


def edit_target(e: Dict[str, Any]) -> Tuple[str, ...]:
    """The field an edit writes: ("cluster", id, field) or ("strategy", field)."""
    if e["op"] == "set_strategy":
        return ("strategy", e["field"])
    return ("cluster", e["cluster"], e["field"])


# --------------------------------------------------------------------------------- output

def parse_output(obj: Any, cluster_ids: Optional[Iterable[str]], kind: str) -> Dict[str, Any]:
    """Validate a whole model output and return its normalised copy. ``cluster_ids`` is the
    set of ids the output may name (None: any ``c<n>`` id).

    ``kind`` is ``"writer"`` (edits and insights, both required), ``"x18"`` (edits and an
    optional clarifying question) or ``"vision"`` (the Lv probe: ``objects``, a list of
    ``{"x", "y"}`` pixel positions; ``cluster_ids`` is unused).
    """
    if isinstance(obj, (str, bytes)):
        try:
            obj = json.loads(obj)
        except ValueError as exc:
            raise SchemaError("not JSON: %s" % exc)
    if not isinstance(obj, dict):
        raise SchemaError("output is not an object")
    if kind == "vision":
        return _parse_vision(obj)
    if kind == "writer":
        _check_keys(obj, ("edits", "insights"))
    elif kind == "x18":
        _check_keys(obj, ("edits",), ("question",))
    else:
        raise ValueError(kind)
    ids = set(cluster_ids) if cluster_ids is not None else None
    edits = obj["edits"]
    if not isinstance(edits, list) or len(edits) > EDITS_MAX:
        raise SchemaError("edits must be a list of at most %d" % EDITS_MAX)
    out: Dict[str, Any] = {"edits": [parse_edit(e, ids) for e in edits]}
    if kind == "writer":
        ins = obj["insights"]
        if not isinstance(ins, list) or len(ins) > INSIGHTS_MAX:
            raise SchemaError("insights must be a list of at most %d" % INSIGHTS_MAX)
        for s in ins:
            if not isinstance(s, str) or len(s) > INSIGHT_LEN_MAX:
                raise SchemaError("an insight must be a string of <= %d characters"
                                  % INSIGHT_LEN_MAX)
            if CLUSTER_ID_IN_TEXT_RE.search(s):
                raise SchemaError("an insight names a cluster id: %r" % s)
        out["insights"] = list(ins)
    elif "question" in obj:
        q = obj["question"]
        if not isinstance(q, str) or len(q) > QUESTION_LEN_MAX:
            raise SchemaError("question must be a string of <= %d characters"
                              % QUESTION_LEN_MAX)
        out["question"] = q
    return out


def _parse_vision(obj: Dict[str, Any]) -> Dict[str, Any]:
    _check_keys(obj, ("objects",))
    objs = obj["objects"]
    if not isinstance(objs, list) or len(objs) > VISION_OBJECTS_MAX:
        raise SchemaError("objects must be a list of at most %d" % VISION_OBJECTS_MAX)
    out = []
    for o in objs:
        if not isinstance(o, dict):
            raise SchemaError("an object is not an object")
        _check_keys(o, ("x", "y"))
        for c in ("x", "y"):
            if not _is_number(o[c]) or not 0 <= o[c] <= VISION_COORD_MAX:
                raise SchemaError("%s must be a number in [0, %d]" % (c, VISION_COORD_MAX))
        out.append({"x": float(o["x"]), "y": float(o["y"])})
    return {"objects": out}


# ---------------------------------------------------------------------------- JSON schema

def _cluster_schema(cluster_ids: Optional[Sequence[str]]) -> Dict[str, Any]:
    if cluster_ids is None:
        return {"type": "string", "pattern": CLUSTER_ID_PATTERN}
    return {"type": "string", "enum": sorted(cluster_ids)}


def _obj(props: Dict[str, Any], required: Sequence[str]) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required),
            "additionalProperties": False}


def edit_schema(cluster_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    cl = _cluster_schema(cluster_ids)
    conf = {"type": "number", "minimum": 0, "maximum": 1}
    cl_list = {"type": "array", "items": cl, "maxItems": LIST_MAX}
    collect_item = {"anyOf": [cl, {"const": COLLECT_ALL}]}
    variants = [
        _obj({"op": {"const": "set"}, "cluster": cl, "field": {"const": "contact"},
              "value": {"enum": list(CONTACT_VALUES)}, "confidence": conf},
             ("op", "cluster", "field", "value", "confidence")),
        _obj({"op": {"const": "set"}, "cluster": cl, "field": {"const": "shootable"},
              "value": {"enum": list(SHOOTABLE_VALUES)}, "confidence": conf},
             ("op", "cluster", "field", "value", "confidence")),
        _obj({"op": {"const": "set"}, "cluster": cl, "field": {"const": "hits"},
              "value": {"type": "integer", "minimum": HITS_MIN, "maximum": HITS_MAX},
              "confidence": conf},
             ("op", "cluster", "field", "value", "confidence")),
        _obj({"op": {"const": "clear"}, "cluster": cl,
              "field": {"enum": list(CLUSTER_FIELDS)}},
             ("op", "cluster", "field")),
        _obj({"op": {"const": "set_strategy"}, "field": {"const": "text"},
              "value": {"type": "string", "maxLength": STRATEGY_TEXT_MAX}},
             ("op", "field", "value")),
        _obj({"op": {"const": "set_strategy"}, "field": {"const": "priority_targets"},
              "value": cl_list},
             ("op", "field", "value")),
        _obj({"op": {"const": "set_strategy"}, "field": {"const": "collect"},
              "value": {"type": "array", "items": collect_item, "maxItems": LIST_MAX}},
             ("op", "field", "value")),
        _obj({"op": {"const": "set_strategy"}, "field": {"const": "bomb"},
              "value": {"enum": list(BOMB_VALUES)}},
             ("op", "field", "value")),
    ]
    return {"anyOf": variants}


def output_schema(cluster_ids: Optional[Sequence[str]], kind: str) -> Dict[str, Any]:
    """JSON schema (draft 2020-12) of a ``kind`` output (``"writer"`` or ``"x18"``), pinned to
    the known cluster ids, or any ``c<n>`` id when ``cluster_ids`` is None. ``"vision"`` (the
    Lv probe's positions) ignores ``cluster_ids``."""
    if kind == "vision":
        coord = {"type": "number", "minimum": 0, "maximum": VISION_COORD_MAX}
        s = _obj({"objects": {"type": "array", "maxItems": VISION_OBJECTS_MAX,
                              "items": _obj({"x": coord, "y": coord}, ("x", "y"))}},
                 ("objects",))
        s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        s["title"] = "memory-writer vision probe output"
        return s
    edits = {"type": "array", "items": edit_schema(cluster_ids), "maxItems": EDITS_MAX}
    if kind == "writer":
        props = {"edits": edits,
                 "insights": {"type": "array", "maxItems": INSIGHTS_MAX,
                              "items": {"type": "string", "maxLength": INSIGHT_LEN_MAX}}}
        required: Tuple[str, ...] = ("edits", "insights")
    elif kind == "x18":
        props = {"edits": edits,
                 "question": {"type": "string", "maxLength": QUESTION_LEN_MAX}}
        required = ("edits",)
    else:
        raise ValueError(kind)
    s = _obj(props, required)
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    s["title"] = "memory-writer table v%d %s output" % (VERSION, kind)
    return s
