"""results.json's `env` from run.sh's runs/<id>/env.txt (key=value lines), as JSON on stdout.
`gpu` is null: the run is CPU only (plan.md, gpu: no)."""

import json
import sys

d = {}
for line in open(sys.argv[1], encoding="utf-8"):
    if "=" in line:
        k, v = line.rstrip("\n").split("=", 1)
        d.setdefault(k, []).append(v)
print(json.dumps({"python": d["python"][0], "os": d["os"][0],
                  "packages": sorted(set(d.get("pkg", []))), "gpu": None}))
