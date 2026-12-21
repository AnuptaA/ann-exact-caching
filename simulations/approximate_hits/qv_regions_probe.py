#!/usr/bin/env python3
"""Round p02b-qvregions: QVCache's region count against its settings on a stream prefix, the points the logical-bytes rule leaves
at that count, and the hit rate and retention there. Pass 1 measures the active PCA regions per (dims, buckets) at the cell
capacity; pass 2 sizes each configuration (optionally with a max_regions cap) at its own count and runs three deviation factors.
Also runs the vector-only point count (the paper's sizing) for comparison. Writes regions_probe.json and regions_probe.md.

  QV_DIR=... QV_RES=... python3 simulations/approximate_hits/qv_regions_probe.py CELL:BUDGET [--workers 6]
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import qv_bytes                      # noqa: E402
from qv_det_final import extra_of    # noqa: E402
from qv_sweep import RES, _run       # noqa: E402

GRIDS = [(16, 8), (32, 16)]
CAPS = [0, 20000, 5000, 1000]
D_VALUES = [0.05, 0.15, 0.3]
FLOOR = 0.89


def load(path):
    return json.loads(Path(path).read_text())


def base_args(dims, buckets, D):
    return dict(D=D, mini=4, p=0.9, pca_dim=dims, buckets=buckets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-queries", type=int, default=40000)
    a = ap.parse_args()
    w, b = a.cell.split(":")
    cell_dir = RES / w / f"b{b}"
    cell = load(cell_dir / "cell.json")
    runs = cell_dir / "runs"
    q = f"--max-queries {a.max_queries}".split()
    suffix = f"_q{a.max_queries}"

    def run(name, extra):
        _run(w, b, name + suffix, extra + q)
        f = runs / f"{name}{suffix}.json"
        return load(f) if f.exists() else None

    with ThreadPoolExecutor(a.workers) as ex:
        counted = list(ex.map(lambda g: run(f"count_r{g[0]}x{g[1]}", extra_of(base_args(*g, 0.15))), GRIDS))
    counts = {}
    for g, r in zip(GRIDS, counted):
        if r is None or (r.get("pca_regions") or {}).get("end") is None:
            sys.exit(f"no region count for {g}")
        counts[g] = r["pca_regions"]["end"]
    d, coord, budget_bytes = cell["dim"], cell["native_coord_bytes"], cell["budget_bytes"]
    configs, infeasible = [], []
    for g in GRIDS:
        seen = set()
        for cap in CAPS:
            charged = min(counts[g], cap) if cap else counts[g]
            if charged in seen:
                continue
            seen.add(charged)
            try:
                capacity = qv_bytes.capacity(budget_bytes, d, coord, g[0], charged, cell=a.cell)
            except qv_bytes.InfeasibleBudget as e:
                infeasible.append(dict(dims=g[0], buckets=g[1], cap=cap, regions=charged, reason=str(e)))
                continue
            configs.append(dict(dims=g[0], buckets=g[1], cap=cap, regions=charged, capacity=capacity))
        configs.append(dict(dims=g[0], buckets=g[1], cap=0, regions=counts[g], capacity=int(cell["budget_frac"] * cell["n_db"]) // 4 * 4, rule="vector-only"))
    jobs = []
    for c in configs:
        for D in D_VALUES:
            args = dict(base_args(c["dims"], c["buckets"], D), capacity=c["capacity"], regions_charged=c["regions"])
            if c["cap"]:
                args["max_regions"] = c["cap"]
            name = f"r{c['dims']}x{c['buckets']}_cap{c['cap']}_{c.get('rule', 'bytes')}_D{D:g}"
            jobs.append((c, D, name, extra_of(args)))
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(lambda j: run(j[2], j[3]), jobs))
    table = []
    for c in configs:
        rows = [(D, r) for (cc, D, _, _), r in zip(jobs, results) if cc is c and r is not None]
        ok = [(D, r) for D, r in rows if r["retention"] >= FLOOR]
        best = max(ok, key=lambda t: t[1]["hit_rate"]) if ok else None
        table.append(dict(c, regions_end=[(r.get("pca_regions") or {}).get("end") for _, r in rows],
                          runs=[dict(D=D, hit=r["hit_rate"], retention=r["retention"]) for D, r in rows],
                          best=dict(D=best[0], hit=best[1]["hit_rate"], retention=best[1]["retention"]) if best else None))
    out = dict(cell=w, budget=b, max_queries=a.max_queries, floor=FLOOR, regions_per_grid={f"{g[0]}x{g[1]}": n for g, n in counts.items()},
               table=table, infeasible=infeasible)
    (cell_dir / "regions_probe.json").write_text(json.dumps(out, indent=1))
    lines = [f"{w} at {b}, prefix {a.max_queries}, floor {FLOOR}", "",
             "| grid | rule | cap | regions charged | points | best D | hit | retention |", "|---|---|---|---|---|---|---|---|"]
    for t in table:
        bst = t["best"]
        lines.append(f"| {t['dims']}x{t['buckets']} | {t.get('rule', 'bytes')} | {t['cap'] or 'none'} | {t['regions']} | {t['capacity']} | "
                     + (f"{bst['D']:g} | {bst['hit']:.4f} | {bst['retention']:.4f} |" if bst else "none meets | | |"))
    for t in infeasible:
        lines.append(f"| {t['dims']}x{t['buckets']} | bytes | {t['cap'] or 'none'} | {t['regions']} | infeasible | | | |")
    (cell_dir / "regions_probe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
