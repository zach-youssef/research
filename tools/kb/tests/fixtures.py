"""Small experiment and topic fixtures (the notes come from helpers.RepoTest)."""

import json

EXP = "2026-01-02-grid-timing"

PLAN = """---
id: %(id)s
title: Grid sampler run time
claims: [example2000jittered#C1]
assumptions: [example2000jittered#A1]
status: %(status)s
gpu: no
budget_wall_min: 5
budget_downloads_mb: 0
ci_smoke: false
approved: %(approved)s
---

# Grid sampler run time

## Hypothesis

Run time is linear in the cell count ([[example2000jittered#C1]]).

## Success criteria

- example2000jittered#C1: supports if time_slope within 0.9-1.1; contradicts if time_slope > 1.3; otherwise inconclusive.
- tolerance time_slope: 5%%

## Method

Time the sampler at five grid sizes.

## Budget

A few seconds per size.
"""


def plan(exp_id=EXP, status="done", approved="zach-youssef 2026-01-02"):
    return PLAN % {"id": exp_id, "status": status, "approved": approved}


def results(exp_id=EXP, verdict="inconclusive", exploratory=True, date="2026-01-03", inputs=None):
    return json.dumps({
        "schema": 1,
        "experiment": exp_id,
        "date": date,
        "commits": [{"repo": "research", "sha": "a" * 40, "dirty": False}],
        "inputs": inputs or {"src": "b" * 40, "run.sh": "c" * 40, "requirements.txt": "d" * 40},
        "exploratory": exploratory,
        "tests": ["example2000jittered#C1"],
        "verdicts": {"example2000jittered#C1": {"verdict": verdict, "evidence": "time_slope 1.01"}},
        "metrics": {"time_slope": {"value": 1.01, "unit": "1", "n": 5}},
        "seeds": [0],
        "wall_clock_s": 3.0,
        "env": {"python": "3.9.6", "os": "macOS 15 arm64", "packages": [], "gpu": None},
    }, indent=2) + "\n"


TOPIC = """---
id: sampling
title: Sampling
tags: [sampling]
updated: 2026-01-04
---

# Sampling

Links [[example2000jittered]].

### Compatibility: grid timing with spacing

Assume:
- S1: The grid fits in memory.

| Claim | Assumptions |
|---|---|
| [[example2000jittered#C1]] | [[example2000jittered#A1]] |
| [[sample1999grid#C4]] | [[sample1999grid#A2]], [[sample1999grid#A3]] |

Union: [[example2000jittered#A1]], [[sample1999grid#A2]], [[sample1999grid#A3]], S1

| Pair | Status | Gap | What would close it |
|---|---|---|---|
| [[example2000jittered#A1]] / [[sample1999grid#A2]] | unverified | dimension vs unit square | assume: S1 |
"""
