#!/usr/bin/env python3
"""Stage 2 of the real-QVCache tuning (qv_sweep.py stage 1 ran the grid on the first 40K requests):
  a  per cell, the 3 settings with the highest prefix hit rate among those with prefix retention >= 0.9 (none: the 2 highest-retention
     settings, reported as 'cannot meet the target') run on the full stream, twice each (names full_<tag>_r<i>);
  b  the setting with the best mean full-stream hit rate whose runs all have retention >= 0.9 (none: the highest mean retention) is
     chosen, and run 3 more times on fresh runs (names final_<tag>_r<i>); those fresh runs are what is reported.
Writes results/qvcache_real/<workload>/b<size>/final.json.

  python3 simulations/approximate_hits/qv_stage2.py CELL ... [--workers 36]    (CELL = workload:size)
"""
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from qv_sweep import RES, _run          # noqa: E402

TARGET = 0.9
SETTLE = 40.0


def extra_of(args, q=None):
    e = ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
         "--buckets", str(args["buckets"]), "--settle-ms", str(SETTLE)]
    return e


def load(f):
    return json.loads(Path(f).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--prefix", default="_q40000")
    a = ap.parse_args()
    plan = {}
    for c in a.cells:
        w, b = c.split(":")
        runs = [(f, load(f)) for f in sorted((RES / w / f"b{b}" / "runs").glob(f"*{a.prefix}.json"))
                if not f.name.startswith(("full_", "final_"))]
        ok = sorted([r for r in runs if r[1]["retention"] >= TARGET], key=lambda r: -r[1]["hit_rate"])[:3]
        cand = ok if ok else sorted(runs, key=lambda r: -r[1]["retention"])[:2]
        plan[(w, b)] = [(f.stem[:len(f.stem) - len(a.prefix)], r["args"]) for f, r in cand]
    jobs = [(w, b, f"full_{tag}_r{i}", extra_of(args)) for (w, b), cs in plan.items() for tag, args in cs for i in (1, 2)]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: _run(*j), jobs))
    fin, out = [], {}
    for (w, b), cs in plan.items():
        best = None
        for tag, args in cs:
            rs = [load(RES / w / f"b{b}" / "runs" / f"full_{tag}_r{i}.json") for i in (1, 2)
                  if (RES / w / f"b{b}" / "runs" / f"full_{tag}_r{i}.json").exists()]
            if not rs:
                continue
            meets = all(r["retention"] >= TARGET for r in rs)
            key = (meets, sum(r["hit_rate"] for r in rs) / len(rs) if meets else sum(r["retention"] for r in rs) / len(rs))
            if best is None or key > best[0]:
                best = (key, tag, args)
        if best:
            out[(w, b)] = best
            fin += [(w, b, f"final_{best[1]}_r{i}", extra_of(best[2])) for i in (1, 2, 3)]
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: _run(*j), fin))
    for (w, b), (key, tag, args) in out.items():
        rs = [load(f) for f in sorted((RES / w / f"b{b}" / "runs").glob(f"final_{tag}_r*.json")) if "perq" not in f.name]
        hit = [r["hit_rate"] for r in rs]
        ret = [r["retention"] for r in rs]
        res = dict(workload=w, budget=b, setting=tag, meets_target_in_selection=bool(key[0]), hit_rate=hit, retention=ret,
                   hit_mean=sum(hit) / max(len(hit), 1), retention_mean=sum(ret) / max(len(ret), 1),
                   meets_target_fresh=bool(ret) and all(x >= TARGET for x in ret))
        (RES / w / f"b{b}" / "final.json").write_text(json.dumps(res, indent=1))
        print(f"{w:18s} {b:6s} {tag:22s} hit {100 * res['hit_mean']:.1f}% retention {res['retention_mean']:.3f} "
              f"{'meets target on fresh runs' if res['meets_target_fresh'] else 'DOES NOT meet the target on fresh runs'}")


if __name__ == "__main__":
    main()
