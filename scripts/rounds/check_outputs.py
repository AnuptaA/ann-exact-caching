"""python scripts/rounds/check_outputs.py <round> <dataset> [--runs DIR]: compare the files a round's expected() lists with the run
folder. Folders that ran are checked file by file; folders that did not run are counted per kind (a dry run trims to one job per kind)."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common


def load(rnd):
    spec = importlib.util.spec_from_file_location("jobs", common.REPO / "scripts" / "rounds" / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(rnd, dataset, runs):
    mod = load(rnd)
    cells = mod.cells(dataset) if hasattr(mod, "cells") else [common.CELLS[dataset]]
    if not hasattr(mod, "expected") or not cells:
        return {"round": rnd, "dataset": dataset, "status": "no cells" if not cells else "no expected()"}
    root = Path(runs) / rnd / dataset
    if common.DRY:
        cells = cells[:1]
    expect, outside = {}, []
    for cell, budget in cells:
        for rel in mod.expected(dataset, cell, budget):
            path = Path(rel)
            if path.is_absolute() and root in path.parents:
                rel = str(path.relative_to(root))
            elif path.is_absolute() or rel.startswith("simulations/"):
                outside.append(path if path.is_absolute() else common.REPO / rel)
                continue
            folder, _, name = rel.partition("/")
            expect.setdefault((cell, folder), []).append(name)
    ran, missing, skipped = [], {}, {}
    for (cell, folder), names in expect.items():
        if (root / folder).exists():
            ran.append(folder)
            gone = [n for n in names if not (root / folder / n).exists()]
            if gone:
                missing[folder] = gone
        else:
            skipped.setdefault(common.job_kind(cell, folder), []).append(folder)
    run_kinds = {common.job_kind(c, f) for (c, f) in expect if (root / f).exists()}
    return {"round": rnd, "dataset": dataset, "folders_expected": len(expect), "folders_ran": len(ran),
            "kinds_expected": len({common.job_kind(c, f) for (c, f) in expect}), "kinds_ran": len(run_kinds),
            "kinds_not_run": sorted(k for k in skipped if k not in run_kinds), "missing_files": missing,
            "outside_expected": len(outside), "outside_missing": [str(p) for p in outside if not p.exists()]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("dataset")
    ap.add_argument("--runs", default=str(common.RUNS))
    a = ap.parse_args()
    print(json.dumps(check(a.round, a.dataset, a.runs), indent=1))
