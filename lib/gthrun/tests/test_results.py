"""The results writer against docs/experiments.md: results.json's fields, results.md's sections
in order, provenance (dirty outside the outputs, inputs, the empty tree), the wall clock over
invocations and provenance per invocation, `inputs.lib` for the libraries the plan declares,
the Reproduce template with the plan's tolerances."""

import importlib
import json
import os
import subprocess
import sys
import time

import pytest

from gthrun import results as RS

SECTIONS = ["## Verdicts", "## Metrics", "## Checks", "## Deviations from the plan", "## Figures", "## Reproduce", "## Notes"]


def git(repo, *a):
    return subprocess.check_output(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t"] + list(a), text=True).strip()


PLAN = "---\nid: 2026-12-01-x\nci_smoke: false\n%sapproved: t 2026-12-01\n---\n\n# plan\n\n- tolerance top_share: 0.05\n- tolerance step_s: 10%%\n"


@pytest.fixture
def exp(tmp_path):
    repo = str(tmp_path / "research")
    e = os.path.join(repo, "experiments", "2026-12-01-x")
    os.makedirs(os.path.join(e, "src"))
    for p, t in (("src/main.py", "print(1)\n"), ("run.sh", "#!/bin/sh\n"), ("requirements.txt", "numpy==2.4.1\n"), ("plan.md", PLAN % "")):
        put(e, p, t)
    put(repo, ".gitignore", "runs/\n")
    git(str(tmp_path), "init", "-q", repo)
    commit(repo)
    return e


def put(base, rel, text):
    os.makedirs(os.path.dirname(os.path.join(base, rel)) or base, exist_ok=True)
    with open(os.path.join(base, rel), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def commit(repo, msg="x"):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", msg)


def ledger(exp, fresh=True, exploratory=False):
    os.makedirs(os.path.join(exp, "..", "..", "runs"), exist_ok=True)
    return RS.Invocations(os.path.join(exp, "..", "..", "runs", "invocations.jsonl"), exp, fresh=fresh, exploratory=exploratory)


def write(exp, **k):
    exploratory = k.get("exploratory", False)
    a = dict(
        experiment="2026-12-01-x",
        title="X",
        exp_dir=exp,
        tests=["p#C1"],
        verdicts={"p#C1": {"verdict": "supports", "evidence": "top_share 0.9 | criterion >= 0.8"}},
        metrics={"top_share": RS.metric(0.9, "1", 40, ci=(0.85, 0.95, 0.95)), "steps": RS.metric(10, "steps", 1)},
        seeds=[0],
        invocations=k.pop("invocations", None) or ledger(exp, exploratory=exploratory).start(),
        env=RS.env_block("cpu", None, ["numpy==2.4.1"]),
        exploratory=False,
        checks=["- check_x (known answer): ok"],
        deviations=[],
        figures=[("figures/a.png", "loss")],
        reproduce=RS.reproduce_lines("experiments/2026-12-01-x/run.sh", 7300, RS.tolerances(os.path.join(exp, "plan.md")), extra=["On a 16 GB machine add `--ram-cap-gb 6`."]),
        notes=["none worth running"],
    )
    a.update(k)
    return RS.write_results(exp, **a)


def test_results_files(exp):
    inv = ledger(exp).start()
    inv.t0 -= 7300  # as if the run had taken two hours
    with open(inv.path, encoding="utf-8") as f:
        rec = json.loads(f.readline())
    rec["start"] = inv.t0
    with open(inv.path, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    res = write(exp, invocations=inv, sections=[("Ladder", ["| rung |", "|---|"])])
    repo = os.path.dirname(os.path.dirname(exp))
    j = json.load(open(os.path.join(exp, "results.json"), encoding="utf-8"))
    assert j == res
    assert list(j)[:13] == ["schema", "experiment", "date", "commits", "inputs", "exploratory", "tests", "verdicts", "metrics", "seeds", "wall_clock_s", "env", "invocations"]
    assert j["commits"] == [{"repo": "research", "sha": git(repo, "rev-parse", "HEAD"), "dirty": False}]
    assert j["inputs"] == {p: git(repo, "rev-parse", "HEAD:experiments/2026-12-01-x/" + p) for p in RS.INPUT_PATHS}
    assert 7300 <= j["wall_clock_s"] < 7310 and "lib" not in j["inputs"]
    assert [(i["sha"], i["dirty"]) for i in j["invocations"]] == [(j["commits"][0]["sha"], False)]
    assert j["metrics"]["top_share"]["ci"] == {"low": 0.85, "high": 0.95, "level": 0.95}
    md = open(os.path.join(exp, "results.md"), encoding="utf-8").read()
    pos = [md.index(s + "\n") for s in SECTIONS]
    assert pos == sorted(pos)
    assert md.index("## Ladder") < md.index("## Checks")
    assert "| p#C1 | supports | top_share 0.9 \\| criterion >= 0.8 |" in md
    assert "| top_share | 0.9 | 1 | 40 | [0.85, 0.95] at 0.95 |" in md
    assert "Expected wall clock: about 2.0 h." in md and "`top_share: 0.05`; `step_s: 10%`" in md
    assert "--ram-cap-gb 6" in md and "![loss](figures/a.png)" in md
    # A rerun over committed outputs, figures and eval files is still clean.
    commit(repo, "results")
    os.makedirs(os.path.join(exp, "figures"), exist_ok=True)
    os.makedirs(os.path.join(exp, "eval"), exist_ok=True)
    open(os.path.join(exp, "figures", "b.png"), "wb").close()
    open(os.path.join(exp, "eval", "run.json"), "wb").close()
    assert write(exp)["commits"][0]["dirty"] is False


def test_dirty_tree(exp):
    inv = ledger(exp).start()
    with open(os.path.join(exp, "src", "main.py"), "a", encoding="utf-8") as f:
        f.write("# edit\n")
    with pytest.raises(ValueError, match="dirty"):
        write(exp, invocations=inv)
    with pytest.raises(RS.ProvenanceChanged, match="dirty"):
        ledger(exp).start()  # a run that isn't exploratory doesn't start on a dirty tree
    with pytest.raises(ValueError, match="inconclusive"):
        write(exp, exploratory=True)
    res = write(exp, exploratory=True, verdicts={"p#C1": {"verdict": "inconclusive", "evidence": "exploratory"}})
    assert res["commits"][0]["dirty"] is True and res["exploratory"] is True


def test_code_changed_between_invocations(exp):
    """M2: an edit committed between two invocations (or while one runs) binds nothing."""
    repo = os.path.dirname(os.path.dirname(exp))
    inv = ledger(exp).start()
    inv.end()
    put(exp, "src/main.py", "print(2)\n")
    commit(repo, "edit")
    with pytest.raises(RS.ProvenanceChanged, match="changed since"):
        ledger(exp, fresh=False).start()  # the resume is refused
    with pytest.raises(RS.ProvenanceChanged, match="other code"):
        write(exp, invocations=inv)  # and so are the results of the run that started before
    fresh = ledger(exp).start()  # a fresh start removes the old ledger
    assert len(fresh.records()) == 1
    assert write(exp, invocations=fresh)["inputs"]["src"] == git(repo, "rev-parse", "HEAD:experiments/2026-12-01-x/src")
    with pytest.raises(RS.ProvenanceChanged, match="nothing to resume"):
        RS.Invocations(os.path.join(exp, "none.jsonl"), exp, fresh=False, exploratory=False).start()
    with pytest.raises(TypeError):
        RS.Invocations(fresh.path, exp)  # fresh or resumed is the caller's choice


def test_resume_at_the_same_code_keeps_both_invocations(exp):
    a = ledger(exp).start()
    a.end()
    b = ledger(exp, fresh=False).start()
    res = write(exp, invocations=b)
    assert len(res["invocations"]) == 2 and len({i["sha"] for i in res["invocations"]}) == 1


def test_lib_fingerprint(exp):
    """H1: a declared library's tree id is part of `inputs`; importing an undeclared one from
    lib/ is refused."""
    repo = os.path.dirname(os.path.dirname(exp))
    put(repo, "lib/fakelib/__init__.py", "X = 1\n")
    put(exp, "plan.md", PLAN % "uses_lib: [fakelib]\n")
    commit(repo)
    assert RS.declared_libs(exp) == ("fakelib",)
    res = write(exp)
    assert res["inputs"]["lib"] == {"fakelib": git(repo, "rev-parse", "HEAD:lib/fakelib")}
    put(exp, "plan.md", PLAN % "")
    commit(repo)
    sys.path.insert(0, os.path.join(repo, "lib"))
    try:
        importlib.import_module("fakelib")
        assert RS.imported_libs(exp) == ("fakelib",)
        with pytest.raises(ValueError, match="uses_lib: \\[fakelib\\]"):
            write(exp)
    finally:
        sys.path.remove(os.path.join(repo, "lib"))
        sys.modules.pop("fakelib", None)


def test_empty_checks_need_a_reason(exp):
    with pytest.raises(ValueError, match="none"):
        write(exp, checks=[])


def test_verdicts_checked(exp):
    with pytest.raises(ValueError, match="no verdict"):
        write(exp, tests=["p#C1", "p#C2"])
    with pytest.raises(ValueError, match="verdict"):
        write(exp, verdicts={"p#C1": {"verdict": "maybe", "evidence": ""}})


def test_empty_src_is_the_empty_tree(tmp_path):
    repo = str(tmp_path / "r")
    e = os.path.join(repo, "experiments", "y")
    os.makedirs(e)
    for p in ("run.sh", "requirements.txt"):
        open(os.path.join(e, p), "w").close()
    git(str(tmp_path), "init", "-q", repo)
    commit(repo)
    assert RS.provenance(e)[2]["src"] == RS.EMPTY_TREE
    os.remove(os.path.join(e, "run.sh"))
    git(repo, "commit", "-qam", "rm")
    with pytest.raises(subprocess.CalledProcessError):
        RS.provenance(e)  # a missing input on a clean tree


def test_wall_clock_over_invocations(exp):
    a = ledger(exp).start()
    p = a.path
    time.sleep(0.2)
    a.end()
    b = ledger(exp, fresh=False).start()  # a resume
    time.sleep(0.1)
    b.beat()
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"id": "cut')  # the end of a crashed invocation's line
    tot = b.total_s()
    assert 0.3 <= tot < 1.5 and len(b.records()) == 2


def test_reproduce_without_tolerances():
    L = RS.reproduce_lines("run.sh", 45, [])
    assert L[:3] == ["```sh", "run.sh", "```"] and "about 45 s." in L[4] and "none" in L[5]
