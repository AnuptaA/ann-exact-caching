#!/usr/bin/env python3
"""Robustness lines: the tuned QVCache setting of a cell on the full stream at another point count, with the audited result
next to it. Default: the pre-audit count (cell folder b<budget>_oldbudget, baseline_settings.py qv-cell-old, old_budget.json);
vectoronly: the vector-only count (b<budget>_vectoronly, qv-cell-vec, vector_only.json).

  QV_DIR=... QV_RES=... python3 simulations/approximate_hits/qv_det_old.py CELL:BUDGET [vectoronly]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from qv_det_final import extra_of, load      # noqa: E402
from qv_sweep import RES, _run                # noqa: E402


def main():
    w, b = sys.argv[1].split(":")
    rule = sys.argv[2] if len(sys.argv) > 2 else "oldbudget"
    suffix, key = (f"_{rule}", "old_budget" if rule == "oldbudget" else "vector_only")
    audited = RES / w / f"b{b}"
    fin = load(audited / "final.json")
    name = f"full_{fin['setting']}"
    args = {k: v for k, v in load(audited / "runs" / f"{name}.json")["args"].items() if k not in ("capacity", "regions_charged")}
    _run(w, f"{b}{suffix}", name, extra_of(args))
    old_file = RES / w / f"b{b}{suffix}" / "runs" / f"{name}.json"
    if not old_file.exists():
        sys.exit(f"no run at the {rule} point count for {w}:{b}")
    new, old = load(audited / "runs" / f"{name}.json"), load(old_file)
    pick = ("hit_rate", "retention", "vectors_in_cache", "pca_regions")
    out = dict(workload=w, budget=b, setting=fin["setting"],
               audited=dict({k: new.get(k) for k in pick}, points=load(audited / "cell.json")["budget"]),
               **{key: dict({k: old.get(k) for k in pick}, points=load(old_file.parents[1] / "cell.json")["budget"])})
    (audited / f"{key}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
