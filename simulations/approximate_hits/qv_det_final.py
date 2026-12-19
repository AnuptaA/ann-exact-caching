#!/usr/bin/env python3
"""Stage 2 of the deterministic QVCache tuning (qv_det_tune.py ran the grid on a prefix of the stream). Per cell: the 3 settings with the
highest prefix hit rate among those with prefix retention >= 0.9 (none: the 2 highest-retention settings) run on the FULL stream once
(runs are deterministic, so one run is the result: names full_<tag>); the setting with the best full-stream hit rate whose retention is
>= 0.9 (none: the highest retention) is the cell's result -> final.json, with 'meets_target'.
With --timed: then that setting runs once more with the cache-path time of every search recorded (names timed_<tag>.json, key 'timing';
needs a quiet machine, run with few workers on pinned cores), the arm throughput_replay.py replays.

  QV_DIR=... QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=60-95 python3 simulations/approximate_hits/qv_det_final.py CELL ... [--workers 20] [--timed]
"""
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from qv_sweep import RES, _run          # noqa: E402

TARGET = 0.9


def load(f):
    return json.loads(Path(f).read_text())


def extra_of(args, more=()):
    return ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
            "--buckets", str(args["buckets"]), "--memory-L", str(args.get("memory_L", 128)),
            "--strategy", args.get("strategy", "SEQUENTIAL_LRU_ADAPTIVE"), "--det", *more]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--prefix", default="_q40000")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--target", type=float, default=0.9, help="11-27, T sweep: the retention target the settings are chosen for; "
                    "the result goes to final_T<target>.json (0.9: final.json); full-stream runs are shared across targets")
    ap.add_argument("--tol", type=float, default=0.0, help="selection floor = target - tol (the file name keeps the target)")
    ap.add_argument("--top", type=int, default=3, help="prefix settings confirmed on the full stream per cell")
    a = ap.parse_args()
    global TARGET
    TARGET = a.target - a.tol
    out_name = "final.json" if abs(a.target - 0.9) < 1e-9 else f"final_T{a.target:g}.json"
    runs_dir = lambda w, b: RES / w / f"b{b}" / "runs"
    if not a.timed:
        plan = {}
        for c in a.cells:
            w, b = c.split(":")
            runs = [(f, load(f)) for f in sorted(runs_dir(w, b).glob(f"*{a.prefix}.json")) if not f.name.startswith(("full_", "timed_"))]
            ok = sorted([r for r in runs if r[1]["retention"] >= TARGET], key=lambda r: -r[1]["hit_rate"])[:a.top]
            cand = ok if ok else sorted(runs, key=lambda r: -r[1]["retention"])[:2]
            plan[(w, b)] = [(f.stem[:len(f.stem) - len(a.prefix)], r["args"]) for f, r in cand]
        jobs = [(w, b, f"full_{tag}", extra_of(args)) for (w, b), cs in plan.items() for tag, args in cs]
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(lambda j: _run(*j), jobs))
        missing = []
        for (w, b), cs in plan.items():
            best = None
            for tag, args in cs:
                f = runs_dir(w, b) / f"full_{tag}.json"
                if not f.exists():
                    continue
                r = load(f)
                meets = r["retention"] >= TARGET
                key = (meets, r["hit_rate"] if meets else r["retention"])
                if best is None or key > best[0]:
                    best = (key, tag, args, r)
            if best:
                key, tag, args, r = best
                res = dict(workload=w, budget=b, setting=tag, hit_rate=[r["hit_rate"]], retention=[r["retention"]], hit_mean=r["hit_rate"],
                           retention_mean=r["retention"], meets_target_fresh=bool(r["retention"] >= TARGET), meets_target_in_selection=bool(key[0]),
                           deterministic=True)
                (RES / w / f"b{b}" / out_name).write_text(json.dumps(dict(res, target=TARGET), indent=1))
                print(f"{w:18s} {b:6s} {tag:22s} hit {100 * r['hit_rate']:.1f}% retention {r['retention']:.3f} "
                      f"{'meets target' if res['meets_target_fresh'] else 'DOES NOT meet the target'}")
            else:
                missing.append(f"{w}:{b}")
        if missing:
            sys.exit(f"no full-stream run finished for {', '.join(missing)}")
    else:
        def one(c):
            w, b = c.split(":")
            fin = load(RES / w / f"b{b}" / out_name)      # 11-30: the T sweep times the setting chosen for --target
            args = load(runs_dir(w, b) / f"full_{fin['setting']}.json")["args"]
            _run(w, b, f"timed_{fin['setting']}", extra_of(args, ["--timed"]))
            print("timed", w, b, fin["setting"], flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, a.cells))


if __name__ == "__main__":
    main()
