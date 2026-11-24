#!/usr/bin/env python3
"""Merge the equal-memory arms measured later (backend_s50_b<b>.json) into backend_s50.json of timing_v5 and timing_v6
(the DiskANN-only arm itself, and its per-request latencies backend_s50_lat.npy, stay as first measured)."""
import json
import sys
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
for w in sys.argv[1:] or ["rc-diffusiondb"]:
    for root in ("timing_v5", "timing_v6"):
        main = RES / root / w / "backend_s50.json"
        if not main.exists():
            continue
        d = json.loads(main.read_text())
        for f in sorted((RES / "timing_v5" / w).glob("backend_s50_b*.json")):
            b = f.stem.split("_b")[1]
            e = json.loads(f.read_text())["per_budget"]
            if b in e:
                d["per_budget"][b] = e[b]
                print(w, root, "merged", b, e[b]["mean_ms"], "ms")
        main.write_text(json.dumps(d, indent=1))
