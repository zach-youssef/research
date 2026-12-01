"""Measurements stored as they complete, so a rerun after a crash measures only what is missing
(X4b's Stage P RowStore)."""

import hashlib
import json
import os


class RowStore:
    """Results, one JSON line each, appended (and flushed to disk) as they complete.
    A record's key hashes the code's inputs fingerprint, its kind, its name and its parameters
    (the setting and the step counts), so a rerun at the same code reuses exactly the
    measurements it would repeat; anything else is measured again. The last record of a key
    wins."""

    def __init__(self, path, inputs, log=lambda m: None, what="rows"):
        self.path = path
        self.inputs = inputs
        self.log = log
        self.what = what  # the log lines' prefix
        self.recs = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:  # a line cut short by a crash
                        continue
                    self.recs[d["key"]] = d["value"]

    def key(self, kind, name, params):
        return hashlib.sha256(json.dumps({"inputs": self.inputs, "kind": kind, "name": name, "params": params}, sort_keys=True, default=str).encode()).hexdigest()

    def get(self, kind, name, params):
        """The stored value, or None. Only successful measurements are reused (review L4): a
        failed one (oom, ram, timeout, error) is measured again on a rerun, since what made it
        fail (another process's memory, a transient stall) may be gone."""
        v = self.recs.get(self.key(kind, name, params))
        if isinstance(v, dict) and v.get("status", "ok") != "ok":
            self.log("%s: %s %s stored as %s; measuring it again" % (self.what, kind, name, v["status"]))
            v = None
        if v is not None:
            self.log("%s: %s %s reused from %s" % (self.what, kind, name, os.path.basename(self.path)))
        return v

    def put(self, kind, name, params, value):
        k = self.key(kind, name, params)
        self.recs[k] = value
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": k, "kind": kind, "name": name, "value": value}, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return value


