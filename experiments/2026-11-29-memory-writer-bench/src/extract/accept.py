"""The plan's R0 acceptance check ("Tiers"), run when both games are extracted and before any
writer call: per game, at least ``MIN_KILLERS`` distinct killer clusters, ``MIN_DEATHS`` deaths
and ``MIN_CLUSTERS`` clusters (the X18 runner needs c1-c12).

Usage, from ``src/``::

    python -m extract.accept --runs ../../../runs/2026-11-29-memory-writer-bench

It reads ``tiers/r0/<game>/stats.json`` and ``oracle.json`` under ``--runs``, prints one line
per game and the X18 prompts the R0 tables leave without an effect (``x18.build.run_bases``),
and exits 1 when a game fails. It prints counts only, never per-cluster rows (``README.md``).
Both games failed it on 2026-12-01; under the plan's Decision D6-R0, tier S is the main tier
and the result is reported with R0's descriptive metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

GAMES = ("gunbird", "s1945")
MIN_KILLERS = 5
MIN_DEATHS = 30
MIN_CLUSTERS = 12


def check(stats: Dict[str, Any]) -> bool:
    return (stats["oracle"]["deadly"] >= MIN_KILLERS and stats["events"]["deaths"] >= MIN_DEATHS
            and stats["clusters"] >= MIN_CLUSTERS)


def line(game: str, st: Dict[str, Any]) -> str:
    return ("%s: attempts %d (cut %d, uncontrolled %d), killers %d, deaths %d (no cause %d), "
            "clusters %d, pickup %d, shootable %d, peak RSS %.0f MB -> %s" % (
                game, st["attempts"], st["attempts_cut"], st["attempts_uncontrolled"],
                st["oracle"]["deadly"], st["events"]["deaths"], st["deaths_without_cause"],
                st["clusters"], st["oracle"]["pickup"], st["oracle"]["shootable"],
                st["peak_rss_mb"], "PASS" if check(st) else "FAIL"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="runs/<experiment>")
    a = ap.parse_args(argv)
    ok, tables = True, {}
    for g in GAMES:
        d = os.path.join(a.runs, "tiers", "r0", g)
        with open(os.path.join(d, "stats.json"), encoding="utf-8") as f:
            st = json.load(f)
        with open(os.path.join(d, "oracle.json"), encoding="utf-8") as f:
            tables[g] = json.load(f)["table"]
        ok &= check(st)
        print(line(g, st))
    from x18 import build
    rb = build.run_bases(build.load(), tables)
    for k in ("r0_unambiguous", "r0_noop", "r0_partial_noop"):
        print(k, rb[k])
    print("R0 acceptance: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
