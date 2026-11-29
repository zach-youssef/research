"""The plan's pre-registered D6 decision rule, and the prior-leakage flag.

An arm passes when all five conditions hold (R0, name withheld, after 8 attempts):
1. ``f1_at8_<arm>`` >= max(0.75 x ``f1_at8_e``, ``f1_at8_c`` + 0.10);
2. ``deadly_recall_<arm>`` >= 0.85 and ``false_harmless_<arm>`` <= 0.10;
3. ``learning_gain_<arm>_lo`` > 0;
4. ``x18_exact_<arm>`` >= 0.90 and ``x18_no_collateral_<arm>`` >= 0.95;
5. ``schema_valid_<arm>`` >= 0.98.
A missing metric fails its condition.

The thresholds are stated in real numbers, so ``>=``, ``<=`` and the leakage ``>`` compare with
a slack of ``FLOAT_SLACK`` (1e-12): a metric exactly at a threshold (49/50 schema-valid outputs,
an f1 equal to ``c + 0.10``, a gap of 0.75 - 0.60) is decided as the real numbers would, not by
the last bit of a float sum. The slack is far below any metric's resolution, so it moves no
other decision. Condition 3's ``> 0`` is strict and exact: 0 is representable.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

E_SHARE = 0.75
C_MARGIN = 0.10
DEADLY_RECALL_MIN = 0.85
FALSE_HARMLESS_MAX = 0.10
X18_EXACT_MIN = 0.90
X18_NO_COLLATERAL_MIN = 0.95
SCHEMA_VALID_MIN = 0.98
LEAKAGE_GAP = 0.15
FLOAT_SLACK = 1e-12


def _ge(a: Optional[float], b: Optional[float]) -> bool:
    return a is not None and b is not None and a >= b - FLOAT_SLACK


def _le(a: Optional[float], b: Optional[float]) -> bool:
    return a is not None and b is not None and a <= b + FLOAT_SLACK


def evaluate(metrics: Mapping[str, Optional[float]], arm: str) -> Dict[str, Any]:
    """The rule's five conditions for ``arm`` (lower-case metric suffix, e.g. ``l``)."""
    def m(name: str) -> Optional[float]:
        v = metrics.get(name)
        return None if v is None else float(v)

    f1, e, c = m("f1_at8_%s" % arm), m("f1_at8_e"), m("f1_at8_c")
    rec, fh = m("deadly_recall_%s" % arm), m("false_harmless_%s" % arm)
    lg = m("learning_gain_%s_lo" % arm)
    xe, xc = m("x18_exact_%s" % arm), m("x18_no_collateral_%s" % arm)
    sv = m("schema_valid_%s" % arm)
    bar = None if e is None or c is None else max(E_SHARE * e, c + C_MARGIN)
    conds = {
        "f1": _ge(f1, bar),
        "deadly": _ge(rec, DEADLY_RECALL_MIN) and _le(fh, FALSE_HARMLESS_MAX),
        "learning": lg is not None and lg > 0.0,
        "x18": _ge(xe, X18_EXACT_MIN) and _ge(xc, X18_NO_COLLATERAL_MIN),
        "schema": _ge(sv, SCHEMA_VALID_MIN),
    }
    return {"arm": arm, "conditions": conds, "f1_bar": bar, "passes": all(conds.values())}


def leakage(f1_known: float, f1_unknown: float) -> Dict[str, Any]:
    """Known games (s1945, gunbird) against tier S: a gap above 0.15 F1 is prior leakage."""
    gap = f1_known - f1_unknown
    return {"gap": gap, "leakage": gap > LEAKAGE_GAP + FLOAT_SLACK}
