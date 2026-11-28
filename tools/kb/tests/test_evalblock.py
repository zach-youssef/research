import copy
import hashlib
import json
import os

from kb.tests import fixtures
from kb.tests.helpers import RepoTest

PROTO = "7c4e3f02dd52cb41daa736f7d91227f9cc178851"
HARNESS = {"git_dirty": "false", "git_sha": "e" * 40, "profile": "release", "rustc": "1.80",
           "target": "aarch64-apple-darwin", "version": "0.1.0"}
CSV_HEADER = ("paper,claim,model,preset,preset_sha1,harness,split,n_games,game,normalisation,reference,"
              "aggregate,score,ci_low,ci_high,ci_level,note\n")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EvalTest(RepoTest):
    def setUp(self):
        super().setUp()
        self.exp = "experiments/" + fixtures.EXP
        self.files = {}
        block = {"protocol_sha1": PROTO, "runs": {}, "aggregates": {}, "published": []}
        raw = {"model": [100.0, 200.0], "random-v1": [10.0, 30.0]}
        for arm, scores in raw.items():
            policy = {"spec": "m:P", "kwargs": {"checkpoint": "runs/x/c.pt"}, "seeds": {"0": {"id": arm}}}
            run_json = json.dumps({"protocol_sha1": PROTO, "harness": HARNESS, "recorded": False, "policy": policy})
            d = "eval/ours-v1/" + arm
            contents = {"protocol.toml": "games = ['g']\n", "run.json": run_json, "episodes.jsonl": "{}\n"}
            for name, text in contents.items():
                self.files["%s/%s" % (d, name)] = text
            block["runs"][arm] = {
                "dir": d, "sha256": {k: sha(v) for k, v in contents.items()}, "variant": arm,
                "policy": policy, "harness": HARNESS, "seeds_are": "independent_runs",
                "games": {"g": {"episodes": 2, "truncated": 0, "raw": scores}},
            }
        reference = json.dumps({"protocol": {"sha1": PROTO}, "games": {"g": {"mean": 420.0, "median": 400.0}}})
        self.files["eval/ours-v1/human-reference.json"] = reference
        low = 20.0  # mean of random-v1's raw scores
        for arm, scores in raw.items():
            block["runs"][arm]["games"]["g"]["normalised"] = [round((x - low) / 400.0, 4) for x in scores]
        block["normalisation"] = {
            "name": "hns", "low_source": "runs.random-v1", "high_source": "eval/ours-v1/human-reference.json",
            "high_statistic": "mean", "sha256": {"eval/ours-v1/human-reference.json": sha(reference)},
            "games": {"g": {"low": low, "high": 420.0}},
        }
        block["aggregates"]["iqm_hns_ours_v1"] = {
            "statistic": "iqm", "params": {}, "runs": ["model"], "scores": "normalised", "point": 0.3,
            "ci": {"low": 0.1, "high": 0.5, "confidence": 0.95, "method": "stratified_bootstrap_percentile",
                   "resamples": 2000, "rng_seed": 0}}
        block["published"].append({
            "claim": "example2000jittered#C4", "model": "Grid-1", "protocol_sha1": PROTO,
            "normalisation": "hns", "aggregate": "iqm", "score": 0.4, "kind": "reproduction",
            "arm": "model", "compare": "iqm_hns_ours_v1"})
        block["runs"]["model"]["variant"] = "Grid-1"
        self.block = block
        self.csv = CSV_HEADER + ("example2000jittered,example2000jittered#C4,Grid-1,ours-v1,%s,gth,test,1,,hns,"
                                 "human,iqm,0.4,,,,\n" % PROTO)

    def write_all(self, block=None, csv=None, mirror=None, edit_results=None):
        """`mirror`: the metrics entry for iqm_hns_ours_v1, which a criterion then names."""
        results = json.loads(fixtures.results())
        results["commits"].append({"repo": "game-transformer-harness", "sha": "e" * 40, "dirty": False})
        results["eval"] = {"ours-v1": block or self.block}
        plan = fixtures.plan()
        if mirror is not None:
            plan = plan.replace("supports if time_slope within 0.9-1.1",
                                "supports if time_slope within 0.9-1.1 and iqm_hns_ours_v1 > 0.2")
            if mirror != "missing":
                results["metrics"]["iqm_hns_ours_v1"] = mirror
        if edit_results:
            edit_results(results)
        self.write(self.exp + "/plan.md", plan)
        self.write(self.exp + "/results.json", json.dumps(results, indent=2))
        for rel, text in self.files.items():
            self.write("%s/%s" % (self.exp, rel), text)
        self.write("experiments/_reference/published-atari.csv", csv or self.csv)
        self.index()

    def mutated(self, fn):
        block = copy.deepcopy(self.block)
        fn(block)
        return block

    def test_good_block(self):
        self.write_all()
        self.assertClean()

    def test_file_changed(self):
        self.files["eval/ours-v1/model/episodes.jsonl"] = "{\"x\": 1}\n"
        self.write_all()
        self.assertError("doesn't match its sha256")

    def test_rejections(self):
        def set_(path, value):
            def fn(b):
                d = b
                for k in path[:-1]:
                    d = d[k]
                d[path[-1]] = value
            return fn
        cases = (
            (set_(["runs", "model", "dir"], "eval/x/model"), "expected eval/ours-v1/model"),
            (set_(["runs", "model", "games", "g", "normalised"], [0.5, 0.45]), "isn't (raw - low)"),
            (set_(["normalisation", "games", "g", "low"], 15.0), "its source gives 20"),
            (set_(["normalisation", "games", "g", "high"], 500.0), "its source gives 420"),
            (set_(["runs", "model", "policy", "kwargs"], {"checkpoint": "/Users/x/c.pt"}), "absolute path"),
            (set_(["runs", "model", "harness"], dict(HARNESS, git_sha="f" * 40)), "isn't the game-transformer-harness entry"),
            (set_(["runs", "model", "seeds_are"], "seeds"), "seeds_are must be"),
            (set_(["aggregates", "iqm_hns_ours_v1", "statistic"], "max"), "statistic must be one of"),
            (set_(["aggregates", "iqm_hns_ours_v1", "runs"], ["nobody"]), "isn't an arm"),
            (set_(["published"], [dict(self.block["published"][0], score=0.5)]), "matches no row"),
            (set_(["published"], [dict(self.block["published"][0], claim="example2000jittered#C9")]), "has no C9"),
            (set_(["runs", "model", "variant"], "Other"), "a reproduction's arm variant"),
            (set_(["protocol_sha1"], "1" * 40), "protocol_sha1"),
        )
        for fn, fragment in cases:
            with self.subTest(fragment=fragment):
                self.setUp()
                self.write_all(self.mutated(fn))
                self.assertError(fragment)

    def test_recorded_run(self):
        rel = "eval/ours-v1/model/run.json"
        run = json.loads(self.files[rel])
        run["recorded"] = True
        self.files[rel] = json.dumps(run)
        self.block["runs"]["model"]["sha256"]["run.json"] = sha(self.files[rel])
        self.write_all()
        self.assertError("recorded: True")

    def test_missing_file(self):
        self.write_all()
        os.remove(self.path(self.exp + "/eval/ours-v1/model/protocol.toml"))
        self.assertError("protocol.toml is missing")


class EvalConsistencyTest(EvalTest):
    MIRROR = {"value": 0.3, "unit": "1", "n": 2, "ci": {"low": 0.1, "high": 0.5, "level": 0.95}}

    def test_mirrored_metric(self):
        self.write_all(mirror=self.MIRROR)
        self.assertClean()

    def test_mirrored_metric_rules(self):
        cases = (
            ("missing", "metrics.iqm_hns_ours_v1 is missing"),
            (dict(self.MIRROR, value=0.31), "metrics.iqm_hns_ours_v1.value is 0.31"),
            (dict(self.MIRROR, n=4), "reads 2 scores"),
            (dict(self.MIRROR, ci={"low": 0.1, "high": 0.5, "level": 0.9}), "metrics.iqm_hns_ours_v1.ci must be"),
        )
        for mirror, fragment in cases:
            with self.subTest(fragment=fragment):
                self.setUp()
                self.write_all(mirror=mirror)
                self.assertError(fragment)

    def _one_run_per_game(self):
        """The model arm keeps one run, so the aggregate's ci is null."""
        run = self.block["runs"]["model"]["games"]["g"]
        run.update(episodes=1, raw=run["raw"][:1], normalised=run["normalised"][:1])
        self.block["aggregates"]["iqm_hns_ours_v1"]["ci"] = None

    def test_null_ci_with_one_run_per_game(self):
        self._one_run_per_game()
        mirror = dict(self.MIRROR, n=1)
        del mirror["ci"]
        self.write_all(mirror=mirror)
        self.assertClean()
        self.setUp()
        self._one_run_per_game()
        self.write_all(mirror=dict(self.MIRROR, n=1))
        self.assertError("ci is set but")

    def test_ci_matches_runs_per_game(self):
        self.block["aggregates"]["iqm_hns_ours_v1"]["ci"] = None
        self.write_all()
        self.assertError("ci is null, but its arms have more than one run per game")
        self.setUp()
        self._one_run_per_game()
        self.block["aggregates"]["iqm_hns_ours_v1"]["ci"] = dict(self.block_ci())
        self.write_all()
        self.assertError("ci must be null with one run per game")

    def block_ci(self):
        return {"low": 0.1, "high": 0.5, "confidence": 0.95, "method": "stratified_bootstrap_percentile",
                "resamples": 2000, "rng_seed": 0}

    def test_published_matches_compare(self):
        entry = self.block["published"][0]
        for change, fragment in (({"aggregate": "median"}, "isn't the statistic 'iqm'"),
                                 ({"normalisation": "dns"}, "normalisation 'dns' isn't 'hns'")):
            with self.subTest(change=change):
                self.setUp()
                self.block["published"] = [dict(entry, **change)]
                self.write_all()
                self.assertError(fragment)

    def test_low_source_file_reads_mean(self):
        low_ref = json.dumps({"protocol": {"sha1": PROTO}, "games": {"g": {"mean": 20.0, "median": 5.0}}})
        rel = "eval/ours-v1/random-reference.json"
        self.files[rel] = low_ref
        norm = self.block["normalisation"]
        norm["low_source"] = rel
        norm["sha256"][rel] = sha(low_ref)
        self.write_all()
        self.assertClean()

    def test_malformed_values_are_errors(self):
        def commits_null(r):
            r["commits"] = None
        cases = (
            (None, commits_null, "isn't the game-transformer-harness entry"),
            (lambda b: b["runs"]["model"].update(dir=5), None, "dir is 5"),
            (lambda b: b["aggregates"]["iqm_hns_ours_v1"].update(runs=[[]]), None, "isn't an arm"),
            (lambda b: b["published"][0].update(arm=[]), None, "isn't an arm of the block"),
        )
        for fn, edit, fragment in cases:
            with self.subTest(fragment=fragment):
                self.setUp()
                self.write_all(self.mutated(fn) if fn else None, edit_results=edit)
                self.assertError(fragment)

    def test_short_csv_row(self):
        # A row cut short after `aggregate` (no score) comes first; it's skipped, not a crash.
        short = ("example2000jittered,example2000jittered#C4,Grid-1,ours-v1,%s,gth,test,1,,hns,human,iqm\n"
                 % PROTO)
        self.write_all(csv=CSV_HEADER + short + self.csv[len(CSV_HEADER):])
        self.assertClean()
