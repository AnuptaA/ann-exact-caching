"""Rerun a scaling cell's Aker and Proximity+ baselines with a smaller pool so the charge stays within the limit.

The settings are the ones scale_baselines.py ranks (top 3 per mode, then batches until a pass); only the pool changes. The pool
scale is TARGET / (largest charge ratio of the cell's existing top-3 runs), then re-derived from the observed charge (the method of
pbc7b-aker-budget-rerun). Results go to trace_b<b>_pool<n> next to the original folder, which is not touched.

  python scripts/rounds/scale_pool.py CELL:BUDGET ... [--workers 8] [--dry]
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("RECAL_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "simulations/approximate_hits/aker_real"))
sys.path.insert(0, str(Path(__file__).parent))

import aker_series  # noqa: E402
import aker_tune  # noqa: E402
import scale_baselines as sb  # noqa: E402

TARGET = 0.995
ATTEMPTS = 2
DRY_MAX_REQUESTS = 30000


def original_ratio(prep, budget, k, geom):
    folder = aker_tune.cell_dir(prep, f"{budget:g}")
    ratios = []
    for f in sorted(folder.glob("*.json")):
        sx = aker_series.split(f.stem)
        r = sx and sb.row(folder, sx[0], sx[1], None, budget, k, geom)
        if r:
            ratios.append(r["charge"])
    if not ratios:
        raise SystemExit(f"{folder}: no full-stream runs to read the charge from")
    return max(ratios)


def attempt(prep, budget, n, scale, base_pool, workers, k, geom, tag):
    suffix = f"_pool{tag}{n}"
    aker_tune.POOL_FRAC = f"{base_pool * scale:.8f}"
    out = dict(attempt=n, pool_scale=round(scale, 6), pool_frac=aker_tune.POOL_FRAC, folder=f"trace_b{budget:g}{suffix}")
    for mode in ("aker", "prox"):
        ranked, tried, new = sb.confirm_mode(prep, budget, mode, workers, k, geom, suffix)
        folder = aker_tune.cell_dir(prep, f"{budget:g}")
        best = sb.best_passing(folder, budget, k, geom, mode)
        out[mode] = dict(ranked=len(ranked), tried=len(tried), new_runs=new, passed=best is not None, best=best,
                         max_charge=max((r["charge"] for r in tried.values()), default=None),
                         runs=sorted(tried.values(), key=lambda r: r["rank"]))
        print(json.dumps({mode: {a: b for a, b in out[mode].items() if a != "runs"}}), flush=True)
    return out


def run_cell(prep, budget, workers, dry, k=10):
    base = aker_tune.cell_dir(prep, f"{budget:g}")
    base_pool = float((base / "POOL_FRAC").read_text().strip())
    geom = sb.geometry(prep)
    tag = "dry" if dry else ""
    scale = TARGET / original_ratio(prep, budget, k, geom)
    history = []
    for n in range(1, ATTEMPTS + 1):
        res = attempt(prep, budget, n, scale, base_pool, workers, k, geom, tag)
        history.append(res)
        ratios = [res[m]["max_charge"] for m in ("aker", "prox") if res[m]["max_charge"] is not None]
        if res["aker"]["passed"] and res["prox"]["passed"]:
            break
        scale = scale * TARGET / max(ratios)
    result = dict(cell=prep, budget=budget, floor=sb.FLOOR, charge_tol=sb.CHARGE_TOL, target=TARGET, base_pool_frac=base_pool,
                  accepted=bool(res["aker"]["passed"] and res["prox"]["passed"]), history=history)
    (base / f"RESIZE{tag}.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry", action="store_true", help="short streams, own folders")
    a = ap.parse_args()
    os.chdir(REPO)
    aker_tune.TARGET = sb.FLOOR
    aker_tune.NO_PIN = True
    if a.dry:
        aker_tune.MAXREQ = DRY_MAX_REQUESTS
        aker_tune.PREFIX_REQ = DRY_MAX_REQUESTS      # run_one reads this one when a folder suffix is set
    for cell in a.cells:
        prep, b = cell.split(":")
        aker_tune.BACKEND = ["--backend-file", f"simulations/approximate_hits/results/backends/{prep}/diskann.npz",
                             "--backend-target", "0.95"]
        run_cell(prep, float(b), a.workers, a.dry)


if __name__ == "__main__":
    main()
