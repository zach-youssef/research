"""The exported JSON schema agrees with ``schema.parse_output``, the authority on validity.

On an exhaustive sweep (one valid edit of each variant with each key set to every value in a
boundary pool, or dropped; insights at every length to one past the limit), and on valid
outputs with one random mutation (a key dropped or added, a value
replaced, a list item added), for the writer and the X18 output kinds, with cluster ids pinned
and unpinned (Hypothesis, ``derandomize=True``):
- whatever ``parse_output`` accepts, the JSON schema accepts;
- whatever the JSON schema accepts, ``parse_output`` accepts, unless an insight names a
  cluster id (the one rule the schema can't express);
- ``parse_output`` is idempotent on its own output.
"""

from __future__ import annotations

import copy

from hypothesis import given, settings
from hypothesis import strategies as st
import re

from jsonschema import Draft202012Validator, ValidationError, validators

from _util import PROPS

import schema

IDS = ["c1", "c2", "c7", "c10"]
POOL = ["c1", "c7", "c99", "x1", "death", "harmless", "pickup", "unknown", "yes", "no", "all",
        "never", "set", "clear", "set_strategy", "contact", "shootable", "hits", "text", "bomb",
        "collect", "priority_targets", 0, 1, 3, 999, 1000, 3.0, 999.0, 1000.0, 2.5, -0.1, 0.5,
        1.5, True, False, None, [], {}, ["c1"], ["all", "c2"], "x" * 201, "x" * 301,
        "dodge c4 first", ""]

# Values at and just past each rule's boundary, and of the wrong type.
VALUE_POOL = [0, 1, 999, 1000, 999.0, 1000.0, 2.5, True, False, None, "3", "maybe", "death",
              "harmless", "pickup", "unknown", "yes", "no", "all", "never", "freely", "c1",
              "c99", "c12345", "c12\n", [], ["all"], ["c1", "all"], ["c99"], ["c12345"],
              ["c1", "c1"], "x" * 300, "x" * 301]


def _ecma_pattern(validator, pattern, instance, schema_):
    """``pattern`` with ECMA-262 semantics, as clients (llama.cpp's grammar, the API) read it:
    a trailing ``$`` matches only at the very end. Python's ``$`` also matches before a final
    newline, which would make jsonschema accept ``"c12\n"`` as a cluster id."""
    if not validator.is_type(instance, "string"):
        return
    py = pattern
    if pattern.endswith("$") and not pattern.endswith("\\$"):
        py = pattern[:-1] + r"\Z"
    if not re.search(py, instance):
        yield ValidationError("%r does not match %r" % (instance, pattern))


Validator = validators.extend(Draft202012Validator, {"pattern": _ecma_pattern})
_VALIDATORS = {}


def _validator(ids, kind):
    key = (tuple(ids) if ids is not None else None, kind)
    if key not in _VALIDATORS:
        s = schema.output_schema(ids, kind)
        Draft202012Validator.check_schema(s)
        _VALIDATORS[key] = Validator(s)
    return _VALIDATORS[key]


cl = st.sampled_from(IDS)
conf = st.one_of(st.floats(0, 1, allow_nan=False), st.sampled_from([0, 1]))
edit = st.one_of(
    st.fixed_dictionaries({"op": st.just("set"), "cluster": cl, "field": st.just("contact"),
                           "value": st.sampled_from(schema.CONTACT_VALUES), "confidence": conf}),
    st.fixed_dictionaries({"op": st.just("set"), "cluster": cl, "field": st.just("shootable"),
                           "value": st.sampled_from(schema.SHOOTABLE_VALUES),
                           "confidence": conf}),
    st.fixed_dictionaries({"op": st.just("set"), "cluster": cl, "field": st.just("hits"),
                           "value": st.integers(1, 999), "confidence": conf}),
    st.fixed_dictionaries({"op": st.just("clear"), "cluster": cl,
                           "field": st.sampled_from(schema.CLUSTER_FIELDS)}),
    st.fixed_dictionaries({"op": st.just("set_strategy"), "field": st.just("text"),
                           "value": st.text(max_size=300)}),
    st.fixed_dictionaries({"op": st.just("set_strategy"), "field": st.just("priority_targets"),
                           "value": st.lists(cl, max_size=5)}),
    st.fixed_dictionaries({"op": st.just("set_strategy"), "field": st.just("collect"),
                           "value": st.lists(st.sampled_from(IDS + ["all"]), max_size=5)}),
    st.fixed_dictionaries({"op": st.just("set_strategy"), "field": st.just("bomb"),
                           "value": st.sampled_from(schema.BOMB_VALUES)}),
)
insight = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 ,.", max_size=60)
writer_out = st.fixed_dictionaries({"edits": st.lists(edit, max_size=6),
                                    "insights": st.lists(insight, max_size=5)})
x18_out = st.fixed_dictionaries({"edits": st.lists(edit, max_size=6)},
                                optional={"question": st.text(max_size=80)})


def _paths(obj, prefix=()):
    yield prefix
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _paths(v, prefix + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _paths(v, prefix + (i,))


def _get(obj, path):
    for p in path:
        obj = obj[p]
    return obj


@st.composite
def case(draw):
    kind = draw(st.sampled_from(["writer", "x18"]))
    obj = draw(writer_out if kind == "writer" else x18_out)
    if draw(st.integers(0, 3)):            # three in four cases get one mutation
        obj = copy.deepcopy(obj)
        paths = list(_paths(obj))
        path = draw(st.sampled_from(paths))
        # Most rules are per edit value, so half the mutations aim at one.
        action = draw(st.sampled_from(["replace", "drop", "add_key", "append", "edit_key",
                                       "grow_insights", "edit_value", "edit_value",
                                       "edit_value", "edit_value", "edit_value",
                                       "edit_value"]))
        if action == "edit_value" and obj["edits"]:
            e = draw(st.sampled_from(obj["edits"]))
            e["value"] = draw(st.sampled_from(VALUE_POOL))
        elif action == "edit_key" and obj["edits"]:
            e = draw(st.sampled_from(obj["edits"]))
            e[draw(st.sampled_from(sorted(e)))] = draw(st.sampled_from(POOL))
        elif action == "grow_insights" and kind == "writer":
            obj["insights"] = ["fast small things kill"] * draw(st.integers(4, 7))
        elif action == "replace" and path:
            _get(obj, path[:-1])[path[-1]] = draw(st.sampled_from(POOL))
        elif action == "drop" and path and isinstance(_get(obj, path[:-1]), dict):
            del _get(obj, path[:-1])[path[-1]]
        elif action == "add_key" and isinstance(_get(obj, path), dict):
            _get(obj, path)[draw(st.sampled_from(["extra", "question", "insights",
                                                  "confidence", "value"]))] = \
                draw(st.sampled_from(POOL))
        elif action == "append" and isinstance(_get(obj, path), list):
            lst = _get(obj, path)
            item = copy.deepcopy(lst[0]) if lst and draw(st.booleans()) else draw(
                st.sampled_from(POOL))
            lst.extend([item] * draw(st.integers(1, 6)))
    pinned = draw(st.booleans())
    return kind, obj, (IDS if pinned else None)


def _names_cluster(obj):
    ins = obj.get("insights") if isinstance(obj, dict) else None
    return isinstance(ins, list) and any(
        isinstance(s, str) and schema.CLUSTER_ID_IN_TEXT_RE.search(s) for s in ins)


# Mutations hit many paths, so this property gets three times the usual examples.
AGREE = settings(PROPS, max_examples=3 * PROPS.max_examples)


def _agree(kind, obj, ids):
    js_ok = _validator(ids, kind).is_valid(obj)
    try:
        parsed = schema.parse_output(obj, ids, kind)
        py_ok = True
    except schema.SchemaError:
        py_ok = False
    if py_ok and not js_ok:
        raise AssertionError("parse_output accepts what the schema rejects: %r" % (obj,))
    if js_ok and not py_ok and not _names_cluster(obj):
        raise AssertionError("the schema accepts what parse_output rejects: %r" % (obj,))
    if py_ok:
        again = schema.parse_output(parsed, ids, kind)
        if schema.canonical(again) != schema.canonical(parsed):
            raise AssertionError("parse_output isn't idempotent on %r" % (obj,))
    return py_ok


@AGREE
@given(case())
def prop_agree(c):
    _agree(*c)


# One valid edit of each variant, for the exhaustive single-field sweep.
BASE_EDITS = [
    {"op": "set", "cluster": "c1", "field": "contact", "value": "death", "confidence": 0.5},
    {"op": "set", "cluster": "c1", "field": "shootable", "value": "yes", "confidence": 1},
    {"op": "set", "cluster": "c1", "field": "hits", "value": 3, "confidence": 0.0},
    {"op": "clear", "cluster": "c7", "field": "hits"},
    {"op": "set_strategy", "field": "text", "value": "bomb when cornered"},
    {"op": "set_strategy", "field": "priority_targets", "value": ["c2"]},
    {"op": "set_strategy", "field": "collect", "value": ["all"]},
    {"op": "set_strategy", "field": "bomb", "value": "never"},
]


def sweep():
    """Every base edit with each of its keys set to every pool value, or dropped, and the
    writer output's insights at every length up to one past the limit."""
    n = accepted = 0
    for base in BASE_EDITS:
        for key in sorted(base) + ["extra"]:
            for v in POOL + VALUE_POOL + [_DROP]:
                e = dict(base)
                if v is _DROP:
                    if key not in e:
                        continue
                    del e[key]
                else:
                    e[key] = v
                for kind in ("writer", "x18"):
                    obj = {"edits": [e]}
                    if kind == "writer":
                        obj["insights"] = []
                    for ids in (IDS, None):
                        accepted += _agree(kind, obj, ids)
                        n += 1
    for k in range(schema.INSIGHTS_MAX + 2):
        for text in ("small fast red things kill", "x" * schema.INSIGHT_LEN_MAX,
                     "x" * (schema.INSIGHT_LEN_MAX + 1), "avoid c3"):
            obj = {"edits": [], "insights": [text] * k}
            accepted += _agree("writer", obj, None)
            n += 1
    return n, accepted


_DROP = object()


def run() -> str:
    n, accepted = sweep()
    prop_agree()
    return ("schema export vs parse_output: sweep %d cases (%d valid), %d random examples"
            % (n, accepted, AGREE.max_examples))
