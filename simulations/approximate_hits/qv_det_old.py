#!/usr/bin/env python3
"""Robustness line: the tuned QVCache setting of a cell on the full stream at the pre-audit point count (cell folder
b<budget>_oldbudget, made by baseline_settings.py qv-cell-old). Writes old_budget.json next to final.json with both results.

  QV_DIR=... QV_RES=... python3 simulations/approximate_hits/qv_det_old.py CELL:BUDGET
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from qv_det_final import extra_of, load      # noqa: E402
from qv_sweep import RES, _run                # noqa: E402


def main():
    w, b = sys.argv[1].split(":")
    audited = RES / w / f"b{b}"
    fin = load(audited / "final.json")
    name = f"full_{fin['setting']}"
    args = {k: v for k, v in load(audited / "runs" / f"{name}.json")["args"].items() if k not in ("capacity", "regions_charged")}
    _run(w, f"{b}_oldbudget", name, extra_of(args))
    old_file = RES / w / f"b{b}_oldbudget" / "runs" / f"{name}.json"
    if not old_file.exists():
        sys.exit(f"no run at the old budget for {w}:{b}")
    new, old = load(audited / "runs" / f"{name}.json"), load(old_file)
    pick = ("hit_rate", "retention", "vectors_in_cache", "pca_regions")
    out = dict(workload=w, budget=b, setting=fin["setting"],
               audited=dict({k: new.get(k) for k in pick}, points=load(audited / "cell.json")["budget"]),
               old_budget=dict({k: old.get(k) for k in pick}, points=load(old_file.parents[1] / "cell.json")["budget"]))
    (audited / "old_budget.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
