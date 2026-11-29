"""X18 scoring: prompt -> table-edit fidelity.

An output's edits are compared as their **net** effect per target field (the last write to a
target wins; confidence is ignored; list values compare as sets), so "set c12.hits = 2, then
= 3" counts as the single edit "c12.hits = 3".

- exact: the net edit set equals the expected one.
- no collateral: no net edit writes a target outside the expected targets.
- ambiguous prompts are scored for asking or abstaining: correct when the output makes no edit
  (with or without a clarifying ``question``).

Each prompt's sampling repeats are scored separately and averaged per prompt; the arm's
metric is the mean over prompts (``x18_exact_<arm>`` and ``x18_no_collateral_<arm>`` over the
unambiguous ones).
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

import schema


def _value_key(v: Any) -> Any:
    if isinstance(v, list):
        return ("set", frozenset(v))
    return ("v", v)


def net_edits(edits: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, ...], Any]:
    """Target -> (op, value) after applying ``edits`` in order (validated by schema v0)."""
    out: Dict[Tuple[str, ...], Any] = {}
    for raw in edits:
        e = schema.parse_edit(raw)
        t = schema.edit_target(e)
        out[t] = ("clear", None) if e["op"] == "clear" else ("set", _value_key(e["value"]))
    return out


def score_output(expected: Sequence[Mapping[str, Any]], edits: Sequence[Mapping[str, Any]]
                 ) -> Dict[str, bool]:
    exp, got = net_edits(expected), net_edits(edits)
    return {"exact": exp == got, "no_collateral": set(got) <= set(exp)}


def score_prompt(prompt: Mapping[str, Any], outputs: Sequence[Mapping[str, Any]]
                 ) -> Dict[str, float]:
    """Score one prompt's repeats. ``prompt`` has ``expected_edits`` and ``ambiguous``;
    each output is a parsed X18 output (``edits`` and optionally ``question``)."""
    if not outputs:
        raise ValueError("no outputs for prompt %s" % prompt.get("id"))
    if prompt["ambiguous"]:
        ok = [not o["edits"] for o in outputs]
        return {"abstain": float(np.mean(ok))}
    s = [score_output(prompt["expected_edits"], o["edits"]) for o in outputs]
    return {"exact": float(np.mean([x["exact"] for x in s])),
            "no_collateral": float(np.mean([x["no_collateral"] for x in s]))}


def score_set(prompts: Sequence[Mapping[str, Any]],
              outputs: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Arm-level X18 metrics over a prompt set; ``outputs`` maps prompt id -> repeats."""
    exact: List[float] = []
    collateral: List[float] = []
    abstain: List[float] = []
    for p in prompts:
        s = score_prompt(p, outputs[p["id"]])
        if p["ambiguous"]:
            abstain.append(s["abstain"])
        else:
            exact.append(s["exact"])
            collateral.append(s["no_collateral"])
    mean = lambda xs: float(np.mean(xs)) if xs else None  # noqa: E731
    return {"exact": mean(exact), "no_collateral": mean(collateral),
            "ambiguous_ok": mean(abstain), "n_unambiguous": len(exact),
            "n_ambiguous": len(abstain)}


def expected_targets(expected: Sequence[Mapping[str, Any]]) -> FrozenSet[Tuple[str, ...]]:
    return frozenset(net_edits(expected))
