"""Full-rule Aker and Proximity+ baselines of the scaling cells.

Per cell and mode: the ranked prefix settings (retention >= 0.89 on the prefix, best prefix hit rate first) run on the full stream,
the top 3 first, then batches of `workers`, until a batch holds a passing run. A run passes with retention vs the backend
>= FLOOR and logical bytes <= CHARGE_TOL x M. Result files whose stream is not the full one are moved aside.

  python scripts/rounds/scale_baselines.py CELL:BUDGET ... [--workers 8]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(os.environ.get("RECAL_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "simulations/approximate_hits/aker_real"))
sys.path.insert(0, str(REPO / "simulations/approximate_hits"))
sys.path.insert(0, str(Path(__file__).parent))

import aker_bytes  # noqa: E402
import aker_series  # noqa: E402
import aker_tune  # noqa: E402

FLOOR = 0.89
CHARGE_TOL = 1.01
FIRST_BATCH = 3
STALE_DIR = "stale_not_full_stream"


def geometry(prep):
    import baseline_settings
    return baseline_settings.cell_geometry(prep)


def load_summary(path):
    try:
        data = json.loads(path.read_text())
        return data
    except (OSError, ValueError):
        return None


def move_stale(folder):
    """Move result files that are not a full-stream run (max_requests set or no scored requests) into a subfolder."""
    moved = []
    for f in sorted(folder.glob("*.json")):
        if not aker_series.split(f.stem):
            continue
        data = load_summary(f)
        args = (data or {}).get("args", {})
        if data is None or args.get("max_requests") is not None or "summary" not in data:
            (folder / STALE_DIR).mkdir(exist_ok=True)
            shutil.move(str(f), str(folder / STALE_DIR / f.name))
            moved.append(f.name)
    return moved


def charge_ratio(data, series, budget, k, geom):
    n_db, d, coord = geom
    mode = aker_series.parse(series)["mode"]
    status = aker_bytes.parse_status(data["status"])
    return aker_bytes.bytes_of(status, d, coord, k, mode == "aker") / (budget * n_db * d * coord)


def row(folder, series, x, rank, budget, k, geom):
    data = load_summary(folder / f"{aker_tune.tag(series, x)}.json")
    if data is None or "summary" not in data:
        return None
    s = data["summary"]
    ratio = charge_ratio(data, series, budget, k, geom)
    return dict(rank=rank, series=series, x=x, hit=s["hit_rate"], ret=s["retention_vs_backend"], queries=s["queries"],
                charge=round(ratio, 5), passes=bool(s["retention_vs_backend"] >= FLOOR and ratio <= CHARGE_TOL))


def confirm_mode(prep, budget, mode, workers, k, geom, suffix=""):
    """suffix: result folder tail (a resized-pool attempt); the ranking always comes from the prefix stage."""
    ranked = aker_tune.ranked_aker(prep, f"{budget:g}", mode)
    aker_tune.DIRSUF = suffix
    folder = aker_tune.cell_dir(prep, f"{budget:g}")
    tried = {}
    start, size = 0, FIRST_BATCH
    new = 0
    while start < len(ranked):
        batch = ranked[start:start + size]
        todo = [(prep, f"{budget:g}", s, x) for s, x in batch if aker_tune.result(prep, f"{budget:g}", s, x) is None]
        print(f"{prep} {budget:g} {mode}: ranks {start}-{start + len(batch) - 1}, {len(todo)} new runs", flush=True)
        aker_tune.run_jobs(todo, workers, 0)
        new += len(todo)
        for rank, (s, x) in enumerate(batch, start=start):
            r = row(folder, s, x, rank, budget, k, geom)
            if r:
                tried[(s, x)] = r
        if any(tried[(s, x)]["passes"] for s, x in batch if (s, x) in tried):
            break
        start, size = start + len(batch), workers
    return ranked, tried, new


def best_passing(folder, budget, k, geom, mode):
    """Best hit rate among every full-stream run of the mode that passes."""
    best = None
    for f in sorted(folder.glob("*.json")):
        sx = aker_series.split(f.stem)
        if not sx or aker_series.parse(sx[0])["mode"] != mode:
            continue
        r = row(folder, sx[0], sx[1], None, budget, k, geom)
        if r and r["passes"] and (best is None or r["hit"] > best["hit"]):
            best = r
    return best


def run_cell(prep, budget, workers, k=10):
    folder = aker_tune.cell_dir(prep, f"{budget:g}")
    moved = move_stale(folder)
    if moved:
        print(f"{prep} {budget:g}: {len(moved)} non-full-stream files moved to {STALE_DIR}: {moved}", flush=True)
    aker_tune.POOL_FRAC = (folder / "POOL_FRAC").read_text().strip()
    geom = geometry(prep)
    out = dict(cell=prep, budget=budget, floor=FLOOR, charge_tol=CHARGE_TOL, k=k, stale_moved=moved)
    for mode in ("aker", "prox"):
        ranked, tried, new = confirm_mode(prep, budget, mode, workers, k, geom)
        best = best_passing(folder, budget, k, geom, mode)
        out[mode] = dict(ranked=len(ranked), tried=len(tried), new_runs=new, remaining=len(ranked) - len(tried),
                         passed=best is not None, best=best, runs=sorted(tried.values(), key=lambda r: r["rank"]))
        print(json.dumps({mode: {a: b for a, b in out[mode].items() if a != "runs"}}), flush=True)
    (folder / "BASELINES.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.chdir(REPO)
    aker_tune.TARGET = FLOOR
    aker_tune.NO_PIN = True
    backend = os.environ.get("SCALE_BASELINES_BACKEND_FILE")
    for cell in a.cells:
        prep, b = cell.split(":")
        if backend is None:
            backend_file = f"simulations/approximate_hits/results/backends/{prep}/diskann.npz"
        else:
            backend_file = backend
        aker_tune.BACKEND = ["--backend-file", backend_file, "--backend-target", "0.95"]
        run_cell(prep, float(b), a.workers)


if __name__ == "__main__":
    main()
