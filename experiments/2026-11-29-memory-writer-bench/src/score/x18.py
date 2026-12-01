"""X18 scoring: prompt -> table-edit fidelity.

An output is scored by its **net effect on the prompt's base table**. The output's edits and
the expected edits are each applied to the base table, and the two resulting tables are
compared field by field. Confidence is ignored, and list values compare as sets. So:
- "set c12.hits = 2, then = 3" counts as the single edit "c12.hits = 3";
- an edit that restates what the base table already holds changes nothing. It is neither
  required nor penalised. That matters on R0, where the base is the real oracle and a
  templated fact can already be in it.

- exact: the output's resulting table equals the expected resulting table.
- no collateral: every field the output changes is one of the expected edits' targets.
- ambiguous prompts are scored for asking or abstaining: correct when the output leaves the
  base table unchanged (with or without a clarifying ``question``).

Each prompt's sampling repeats are scored separately and averaged per prompt; the arm's
metric is the mean over prompts (``x18_exact_<arm>`` and ``x18_no_collateral_<arm>`` over the
unambiguous ones).

**No-op prompts** are unambiguous prompts whose expected edits change nothing on their base
(``x18.build.run_bases``' ``r0_noop``: R0 facts the real oracle already holds, such as its
default ``harmless`` / ``shootable no``). An empty output is exact on them, so they test only
not contradicting the table. ``score_set`` leaves them out of ``exact`` and ``no_collateral``
and reports them apart (``noop``: their ids and the same two rates, read as "no
contradiction"). Partly held prompts stay in: their changing edit still has to be made.
"""

from __future__ import annotations

from typing import Any, Collection, Dict, FrozenSet, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

import schema


def _value_key(v: Any) -> Any:
    if isinstance(v, list):
        return ("set", frozenset(v))
    return ("v", v)


def _value(table: Mapping[str, Any], target: Tuple[str, ...]) -> Any:
    if target[0] == "strategy":
        v = table["strategy"].get(target[1])
    else:
        v = table["clusters"].get(target[1], {}).get(target[2])
    return _value_key(v) if v is not None else None


def changed(base: Mapping[str, Any], edits: Iterable[Mapping[str, Any]]
            ) -> Dict[Tuple[str, ...], Any]:
    """Target -> value key, for the targets whose value ``edits`` change in ``base``
    (None: cleared)."""
    edits = list(edits)
    after = schema.apply_edits(base, edits)
    out = {}
    for t in net_edits(edits):
        v = _value(after, t)
        if v != _value(base, t):
            out[t] = v
    return out


def net_edits(edits: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, ...], Any]:
    """Target -> (op, value) after applying ``edits`` in order (validated by schema v0)."""
    out: Dict[Tuple[str, ...], Any] = {}
    for raw in edits:
        e = schema.parse_edit(raw)
        t = schema.edit_target(e)
        out[t] = ("clear", None) if e["op"] == "clear" else ("set", _value_key(e["value"]))
    return out


def score_output(base: Mapping[str, Any], expected: Sequence[Mapping[str, Any]],
                 edits: Sequence[Mapping[str, Any]]) -> Dict[str, bool]:
    """``base`` is the table the prompt is about (required: the same edits can be right on
    one table and a no-op on another)."""
    exp, got = changed(base, expected), changed(base, edits)
    return {"exact": exp == got, "no_collateral": set(got) <= set(net_edits(expected))}


def score_prompt(prompt: Mapping[str, Any], base: Mapping[str, Any],
                 outputs: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Score one prompt's repeats against its ``base`` table. ``prompt`` has
    ``expected_edits`` and ``ambiguous``; each output is a parsed X18 output (``edits`` and
    optionally ``question``)."""
    if not outputs:
        raise ValueError("no outputs for prompt %s" % prompt.get("id"))
    if prompt["ambiguous"]:
        ok = [not changed(base, o["edits"]) for o in outputs]
        return {"abstain": float(np.mean(ok))}
    s = [score_output(base, prompt["expected_edits"], o["edits"]) for o in outputs]
    return {"exact": float(np.mean([x["exact"] for x in s])),
            "no_collateral": float(np.mean([x["no_collateral"] for x in s]))}


def score_set(prompts: Sequence[Mapping[str, Any]], bases: Mapping[str, Mapping[str, Any]],
              outputs: Mapping[str, Sequence[Mapping[str, Any]]], noop: Collection[str]
              ) -> Dict[str, Any]:
    """Arm-level X18 metrics over a prompt set. ``bases`` and ``outputs`` map prompt id to
    its base table and to its repeats. ``noop`` (required; ``run_bases``' ``r0_noop``, or
    empty on S) names the no-op prompts, scored apart."""
    noop = set(noop)
    for i in noop:
        p = next((p for p in prompts if p["id"] == i), None)
        if p is None or p["ambiguous"] or changed(bases[i], p["expected_edits"]):
            raise ValueError("%s is not an unambiguous no-op prompt of this set" % i)
    exact: List[float] = []
    collateral: List[float] = []
    abstain: List[float] = []
    n_exact: List[float] = []
    n_collateral: List[float] = []
    for p in prompts:
        s = score_prompt(p, bases[p["id"]], outputs[p["id"]])
        if p["ambiguous"]:
            abstain.append(s["abstain"])
        elif p["id"] in noop:
            n_exact.append(s["exact"])
            n_collateral.append(s["no_collateral"])
        else:
            exact.append(s["exact"])
            collateral.append(s["no_collateral"])
    mean = lambda xs: float(np.mean(xs)) if xs else None  # noqa: E731
    return {"exact": mean(exact), "no_collateral": mean(collateral),
            "ambiguous_ok": mean(abstain), "n_unambiguous": len(exact),
            "n_ambiguous": len(abstain),
            "noop": {"ids": sorted(noop), "n": len(n_exact), "exact": mean(n_exact),
                     "no_collateral": mean(n_collateral)}}


def expected_targets(expected: Sequence[Mapping[str, Any]]) -> FrozenSet[Tuple[str, ...]]:
    return frozenset(net_edits(expected))
