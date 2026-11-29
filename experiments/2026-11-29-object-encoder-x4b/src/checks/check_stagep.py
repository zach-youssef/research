"""check_stagep: Stage P's decision rules on constructed tables (plan.md, "Stage P").

1. numeric_check: a candidate whose 50-step block means are within 2% of the reference's and
   whose final spread_slot is within a factor 2 passes; a 3% block, a spread ratio of 2.5, a
   non-finite step or too few steps fail.
2. fits: a row passes only when its peak reserved memory leaves 1.5 GB of the card free.
3. choose: the fastest fitting row that passes the check is picked; a failing fastest row is
   replaced by the next (at most 2 replacements, then the fp32 baseline); the baseline needs no
   check; a row that doesn't fit is never picked however fast.
"""

import stagep

GB = stagep.GB


def check_numeric():
    ref = {"losses": [1.0] * 200, "finite": True, "spread_slot": 0.4}
    ok, d = stagep.numeric_check(ref, {"losses": [1.019] * 200, "finite": True, "spread_slot": 0.7})
    assert ok and len(d["blocks"]) == 4, d
    bad = [1.0] * 150 + [1.03] * 50
    assert not stagep.numeric_check(ref, {"losses": bad, "finite": True, "spread_slot": 0.4})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 200, "finite": True, "spread_slot": 1.0})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 200, "finite": False, "spread_slot": 0.4})[0]
    assert not stagep.numeric_check(ref, {"losses": [1.0] * 40, "finite": True, "spread_slot": 0.4})[0]


def row(name, step_s, reserved_gb, status="ok"):
    return {"name": name, "step_s": step_s, "peak_reserved": reserved_gb * GB, "status": status}


def check_fits_and_choose():
    total = 12 * GB
    assert stagep.fits(row("a", 1, 10.5), total) and not stagep.fits(row("b", 1, 10.6), total)
    assert not stagep.fits(row("c", 1, 1, status="oom"), total)
    base = row("fp32", 4.0, 8)
    rows = [base, row("bf16-norecompute", 1.0, 11), row("bf16", 2.0, 8), row("tf32", 3.0, 8), row("bf16-c64", 2.5, 9)]
    passing = {"bf16": True, "tf32": True, "bf16-c64": True}
    pick, tried, _ = stagep.choose(rows, total, lambda r: (passing.get(r["name"], False), {}), base)
    assert pick["name"] == "bf16" and [t["name"] for t in tried] == ["bf16"], (pick, tried)
    passing = {"tf32": True}
    pick, tried, _ = stagep.choose(rows, total, lambda r: (passing.get(r["name"], False), {}), base)
    assert pick["name"] == "tf32" and [t["name"] for t in tried] == ["bf16", "bf16-c64", "tf32"], (pick, tried)
    rows2 = [base] + [row("x%d" % i, 1.0 + i * 0.1, 8) for i in range(5)]
    pick, tried, why = stagep.choose(rows2, total, lambda r: (False, {}), base)
    assert pick is base and len(tried) == 1 + stagep.MAX_REPLACEMENTS, (tried, why)
    pick, tried, _ = stagep.choose([base, row("slow", 9.0, 8)], total, lambda r: (True, {}), base)
    assert pick is base and tried == []


def run():
    check_numeric()
    check_fits_and_choose()
    return "ok"
