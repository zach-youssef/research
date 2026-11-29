"""results.json's `env` from run.sh's runs/<id>/env.txt (key=value lines), as JSON on stdout."""

import json
import sys

d = {}
for line in open(sys.argv[1], encoding="utf-8"):
    if "=" in line:
        k, v = line.rstrip("\n").split("=", 1)
        d.setdefault(k, []).append(v)
gpu = None
if "torch" in d:
    gpu = "%s GPU via torch %s MPS" % (d["cpu"][0], d["torch"][0])
print(json.dumps({"python": d["python"][0], "os": d["os"][0],
                  "packages": sorted(set(d.get("pkg", []))), "gpu": gpu}))
