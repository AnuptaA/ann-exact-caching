#!/usr/bin/env python3
"""Stage 2 of the deterministic QVCache tuning (qv_det_tune.py ran the grid on a prefix of the stream). Per cell: the 3 settings with the
highest prefix hit rate among those with prefix retention >= 0.9 (none: the 2 highest-retention settings) run on the FULL stream once
(runs are deterministic, so one run is the result: names full_<tag>; each configuration is sized at the region count of its prefix
run and re-run once at the full-stream count if that is larger, see qv_bytes.py); the setting with the best full-stream hit rate whose retention is
>= 0.9 (none: the highest retention) is the cell's result -> final.json, with 'meets_target'.
With --timed: then that setting runs once more with the cache-path time of every search recorded (names timed_<tag>.json, key 'timing';
needs a quiet machine, run with few workers on pinned cores), the arm throughput_replay.py replays.

  QV_DIR=... QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=60-95 python3 simulations/approximate_hits/qv_det_final.py CELL ... [--workers 20] [--timed]
"""
import sys
import json
import argparse
import functools
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qv_bytes                          # noqa: E402
import qv_charge                         # noqa: E402
from qv_sweep import REPO, RES, _run     # noqa: E402

TARGET = 0.9
CHARGE_LIMIT = None


def load(f):
    return json.loads(Path(f).read_text())


def extra_of(args, more=()):
    sized = ["--capacity", str(args["capacity"]), "--regions-charged", str(args.get("regions_charged", 0))] if args.get("capacity") else []
    sized += ["--max-regions", str(args["max_regions"])] if args.get("max_regions") else []
    return ["--D", str(args["D"]), "--mini", str(args["mini"]), "--p", str(args["p"]), "--pca-dim", str(args["pca_dim"]),
            "--buckets", str(args["buckets"]), "--memory-L", str(args.get("memory_L", 128)),
            "--strategy", args.get("strategy", "SEQUENTIAL_LRU_ADAPTIVE"), "--det", *sized, *more]


def end_regions(run):
    """Active PCA regions at the end of a run (None: the run did not log them)."""
    return (run.get("pca_regions") or {}).get("end")


def sized_args(w, b, args, regions):
    """args with the capacity that fits the byte budget at this configuration's PCA dimension and region count."""
    cell = load(RES / w / f"b{b}" / "cell.json")
    d = cell.get("dim") or int(__import__("numpy").load(cell["q"].replace("/ann", str(REPO)), mmap_mode="r").shape[1])
    if args.get("max_regions"):
        regions = min(regions, args["max_regions"])
    cap = qv_bytes.capacity(cell["budget_bytes"], d, cell["native_coord_bytes"], args["pca_dim"], regions, cell=f"{w}:b{b}")
    return dict(args, capacity=cap, regions_charged=regions)


def resize_plan(w, b, args, prefix_run):
    """Full-stream job for one prefix candidate, sized at the full-stream region count of its (dims, buckets) pair when the cell
    has one (region_counts.json), else at the region count of its prefix run."""
    regions = qv_charge.regions_for(w, b, args["pca_dim"], args["buckets"]) or end_regions(prefix_run) or qv_bytes.QV_REGIONS_ALLOWANCE
    return sized_args(w, b, args, regions)


def feasible_candidates(w, b, cand, prefix, top):
    """The first `top` candidates whose size at their prefix region count leaves room for points; the others are infeasible."""
    plan, infeasible = [], []
    for f, r in cand:
        tag = f.stem[:len(f.stem) - len(prefix)]
        runs = runs_dir(w, b)
        if (runs / f"first_full_{tag}.json").exists() and not (runs / f"full_{tag}.json").exists():
            infeasible.append(dict(setting=tag, max_regions=r["args"].get("max_regions") or 0,
                                   reason="full-stream region count left no room for points (first_full run, no resized run)"))
            continue
        try:
            sized = resize_plan(w, b, r["args"], r)
        except qv_bytes.InfeasibleBudget as e:
            infeasible.append(dict(setting=tag, max_regions=r["args"].get("max_regions") or 0, reason=str(e)))
            continue
        if len(plan) < top:
            plan.append((tag, sized))
    return plan, infeasible


def write_infeasible(w, b, infeasible):
    """Adds the entries to infeasible_configs.json; entries already in the file stay."""
    path = RES / w / f"b{b}" / "infeasible_configs.json"
    merged = json.loads(path.read_text()) if path.exists() else []
    known = {e["setting"] for e in merged}
    merged += [e for e in infeasible if e["setting"] not in known]
    path.write_text(json.dumps(merged, indent=1))


def runs_dir(w, b):
    return RES / w / f"b{b}" / "runs"


def confirm(plan, workers):
    """Full-stream runs of the planned settings; a run whose full-stream region count exceeds its charge is re-run once at the
    measured count, and dropped from the plan when that count leaves no room for points."""
    jobs = [(w, b, f"full_{tag}", extra_of(args)) for (w, b), cs in plan.items() for tag, args in cs]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _run(*j), jobs))
    redo = []
    for (w, b), cs in plan.items():
        for i, item in enumerate(list(cs)):
            if item is None:
                continue
            tag, args = item
            f = runs_dir(w, b) / f"full_{tag}.json"
            if not f.exists():
                continue
            done = load(f)
            n_end = end_regions(done)
            if n_end is not None and n_end > done["args"].get("regions_charged", 0):
                f.rename(f.with_name(f"first_full_{tag}.json"))
                try:
                    cs[i] = (tag, sized_args(w, b, args, n_end))
                except qv_bytes.InfeasibleBudget as e:
                    cs[i] = None
                    write_infeasible(w, b, json.loads((RES / w / f"b{b}" / "infeasible_configs.json").read_text())
                                     + [dict(setting=tag, max_regions=args.get("max_regions") or 0, reason=str(e))])
                    continue
                redo.append((w, b, f"full_{tag}", extra_of(cs[i][1])))
        cs[:] = [x for x in cs if x is not None]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _run(*j), redo))


def finished(f):
    """A full-stream file with a result (a copy may hold a file that only has its args)."""
    return f.exists() and "retention" in load(f)


@functools.lru_cache(maxsize=None)
def cell_geometry(w, b):
    """(cell.json, query dimension) of a cell."""
    cell = load(RES / w / f"b{b}" / "cell.json")
    d = cell.get("dim") or int(np.load(cell["q"].replace("/ann", str(REPO)), mmap_mode="r").shape[1])
    return cell, d


def charge_share(w, b, run):
    """Logical bytes of the run's cache (points at its capacity, PCA state, measured region records) over the budget."""
    cell, d = cell_geometry(w, b)
    args = run["args"]
    regions = end_regions(run) or args.get("regions_charged", 0)
    used = (args["capacity"] * qv_bytes.point_bytes(d, cell["native_coord_bytes"])
            + qv_bytes.fixed_bytes(d, args["pca_dim"], regions))
    return used / cell["budget_bytes"]


def meets_floor(w, b, tag):
    f = runs_dir(w, b) / f"full_{tag}.json"
    if not finished(f):
        return False
    run = load(f)
    return run["retention"] >= TARGET and (CHARGE_LIMIT is None or charge_share(w, b, run) <= CHARGE_LIMIT)


def confirm_until_floor(plan, batch, workers, stop_at=None, batch_minutes=0.0, new_only=False, max_batches=None,
                        skip_batches=0, first_setting=None):
    """Full-stream runs of each cell's ordered candidates, `batch` at a time, until a batch holds a setting that meets the floor
    (or the candidates run out). A cell that already has a passing full run among its candidates is not run again. With stop_at
    (epoch seconds) no batch starts that would not end by then (batch_minutes). plan is cut to the candidates that were run
    or already had a run; returns whether the deadline stopped it.
    new_only: candidates that already have a full run count as tried and are skipped, and a stored passing run does not end the
    cell: the next batches of untried candidates run until one batch holds a pass (the selection then pools every full run).
    max_batches caps the batches started in this call. skip_batches drops the first skip_batches * batch of the untried candidates
    (with new_only), so another run can take them. first_setting drops the candidates before that setting in the candidate
    order, whatever has run."""
    rest = {k: list(cs) for k, cs in plan.items()}
    plan.clear()
    if first_setting is not None:
        rest = {k: cs[[tag for tag, _ in cs].index(first_setting):] for k, cs in rest.items()}
    if new_only:
        rest = {k: [c for c in cs if not finished(runs_dir(*k) / f"full_{c[0]}.json")] for k, cs in rest.items()}
        rest = {k: cs[skip_batches * batch:] for k, cs in rest.items()}
        done = {k for k, cs in rest.items() if not cs}
    else:
        done = {k for k, cs in rest.items() if any(meets_floor(*k, tag) for tag, _ in cs)}
    for k in done:
        plan[k] = [c for c in rest[k] if finished(runs_dir(*k) / f"full_{c[0]}.json")]
    if new_only:
        plan.update({k: [] for k in done})
    active = set(rest) - done
    stopped = False
    started = 0
    while active:
        if stop_at is not None and time.time() + batch_minutes * 60 > stop_at:
            stopped = True
            break
        if max_batches is not None and started >= max_batches:
            stopped = True
            break
        started += 1
        step = {k: rest[k][:batch] for k in active}
        for k in active:
            rest[k] = rest[k][batch:]
        confirm(step, workers)
        for k in list(active):
            plan.setdefault(k, []).extend(step[k])
            if any(meets_floor(*k, tag) for tag, _ in step[k]) or not rest[k]:
                active.discard(k)
    return stopped


def write_tried(plan, out_suffix, stopped):
    """Per cell: candidates that have a full-stream run, and whether any meets the floor."""
    for (w, b), cs in plan.items():
        tried = [tag for tag, _ in cs if finished(runs_dir(w, b) / f"full_{tag}.json")]
        (RES / w / f"b{b}" / f"ext_tried{out_suffix}.json").write_text(json.dumps(
            dict(settings_tried=len(tried), passed=any(meets_floor(w, b, t) for t in tried), stopped_at_deadline=stopped,
                 settings=tried), indent=1))


def select(plan, out_name):
    """Write the final file of each planned cell from its full-stream runs; the cells with no finished run."""
    missing = []
    for (w, b), cs in plan.items():
        best = None
        for tag, args in cs:
            f = runs_dir(w, b) / f"full_{tag}.json"
            if not finished(f):
                continue
            r = load(f)
            meets = meets_floor(w, b, tag)
            key = (meets, r["hit_rate"] if meets else r["retention"])
            if best is None or key > best[0]:
                best = (key, tag, args, r)
        if best:
            key, tag, args, r = best
            res = dict(workload=w, budget=b, setting=tag, hit_rate=[r["hit_rate"]], retention=[r["retention"]], hit_mean=r["hit_rate"],
                       retention_mean=r["retention"], meets_target_fresh=bool(key[0]), meets_target_in_selection=bool(key[0]),
                       deterministic=True, capacity=r["args"].get("capacity"), max_regions=r["args"].get("max_regions") or 0,
                       regions_charged=r["args"].get("regions_charged"), regions_measured=end_regions(r),
                       regions_within_charge=end_regions(r) is not None
                       and end_regions(r) <= r["args"].get("regions_charged", 0))
            (RES / w / f"b{b}" / out_name).write_text(json.dumps(dict(res, target=TARGET), indent=1))
            print(f"{w:18s} {b:6s} {tag:22s} hit {100 * r['hit_rate']:.1f}% retention {r['retention']:.3f} "
                  f"{'meets target' if res['meets_target_fresh'] else 'DOES NOT meet the target'}")
        else:
            missing.append(f"{w}:{b}")
    return missing


def with_all_full_runs(w, b, settings):
    """settings plus every other full-stream run of the cell (they are shared across targets), for the selection only."""
    known = {tag for tag, _ in settings}
    extra = [(f.stem[len("full_"):], None) for f in sorted(runs_dir(w, b).glob("full_*.json"))
             if f.stem[len("full_"):] not in known and finished(f)]
    return settings + extra


def capped_plan(w, b, prefix, top):
    """Full-stream plan of the best region-capped prefix settings, chosen like the uncapped ones; None if there is none.
    A cap bounds the region records, so these fit the budget at any full-stream region count."""
    runs = [(f, load(f)) for f in sorted(runs_dir(w, b).glob(f"*{prefix}.json"))
            if not f.name.startswith(("full_", "first_full_", "timed_")) and load(f)["args"].get("max_regions")]
    ok = sorted([r for r in runs if r[1]["retention"] >= TARGET], key=lambda r: -r[1]["hit_rate"])
    cand = ok if ok else sorted(runs, key=lambda r: -r[1]["retention"])
    plan, infeasible = feasible_candidates(w, b, cand, prefix, top if ok else 2)
    if infeasible:
        write_infeasible(w, b, json.loads((RES / w / f"b{b}" / "infeasible_configs.json").read_text()) + infeasible)
    return plan or None


def write_candidate_list(cells, prefix, out):
    """Read-only: the confirm order of --until-floor for each cell. Never starts a run."""
    listing = {}
    for c in cells:
        w, b = c.split(":")
        runs = [(f, load(f)) for f in sorted(runs_dir(w, b).glob(f"*{prefix}.json")) if not f.name.startswith(("full_", "first_full_", "timed_"))]
        if not runs:
            sys.exit(f"{c}: no prefix runs ({prefix}) in {runs_dir(w, b)}; nothing is regenerated")
        ok = sorted([r for r in runs if r[1]["retention"] >= TARGET], key=lambda r: -r[1]["hit_rate"])
        rest = sorted([r for r in runs if r[1]["retention"] < TARGET], key=lambda r: -r[1]["retention"])
        listing[c] = [dict(setting=f.stem[:len(f.stem) - len(prefix)], prefix_hit=r["hit_rate"], prefix_retention=r["retention"],
                           meets_prefix_floor=r["retention"] >= TARGET,
                           full_run=(runs_dir(w, b) / f"full_{f.stem[:len(f.stem) - len(prefix)]}.json").exists()) for f, r in ok + rest]
    Path(out).write_text(json.dumps(dict(floor=TARGET, cells=listing), indent=1))
    print({c: len(v) for c, v in listing.items()}, "candidates;", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--prefix", default="_q40000")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--target", type=float, default=0.9, help="11-27, T sweep: the retention target the settings are chosen for; "
                    "the result goes to final_T<target>.json (0.9: final.json); full-stream runs are shared across targets")
    ap.add_argument("--tol", type=float, default=0.0, help="selection floor = target - tol (the file name keeps the target)")
    ap.add_argument("--pool-full", action="store_true", help="select among every full-stream run of the cell, not only the ones "
                    "confirmed for this target (a setting chosen for another target may meet this one)")
    ap.add_argument("--out-suffix", default="", help="appended to the final file name (before .json), so an earlier file is kept")
    ap.add_argument("--top", type=int, default=3, help="prefix settings confirmed on the full stream per cell")
    ap.add_argument("--until-floor", action="store_true", help="confirm candidates in batches of --top, in order of prefix hit rate "
                    "(prefix retention at the floor first, then the rest by prefix retention), until one meets the floor on the "
                    "full stream; at most --max-confirm candidates")
    ap.add_argument("--new-runs-only", action="store_true", help="with --until-floor: skip candidates that already have a full run "
                    "and ignore stored passing runs; stop at the first batch of new runs that holds a pass")
    ap.add_argument("--ranked-only", action="store_true", help="with --until-floor: only the candidates whose prefix retention "
                    "meets the floor (the cell's ranked list)")
    ap.add_argument("--skip-batches", type=int, default=0, help="with --new-runs-only: leave out the first N batches of untried candidates")
    ap.add_argument("--first-setting", help="with --until-floor: leave out the candidates before this setting in the candidate order")
    ap.add_argument("--max-batches", type=int, help="with --until-floor: start at most this many batches")
    ap.add_argument("--charge-limit", type=float, help="with --until-floor: a pass also needs a charge share of the budget at "
                    "most this (see charge_share)")
    ap.add_argument("--max-confirm", type=int, default=12)
    ap.add_argument("--stop-at", help="UTC time (ISO, e.g. 2026-12-27T13:00:00Z) after which --until-floor starts no new batch")
    ap.add_argument("--batch-minutes", type=float, default=0.0, help="with --stop-at: a batch starts only if it can end by then")
    ap.add_argument("--list-out", help="write the cell's candidates in confirm order (prefix hit rate, retention, whether a "
                    "full-stream run exists) to this file and exit; runs nothing; exits with an error when no prefix run exists")
    a = ap.parse_args()
    global TARGET, CHARGE_LIMIT
    TARGET = a.target - a.tol
    CHARGE_LIMIT = a.charge_limit
    if a.list_out:
        write_candidate_list(a.cells, a.prefix, a.list_out)
        return
    out_name = "final.json" if abs(a.target - 0.9) < 1e-9 else f"final_T{a.target:g}.json"
    out_name = out_name[:-len(".json")] + a.out_suffix + ".json"
    if not a.timed:
        plan = {}
        for c in a.cells:
            w, b = c.split(":")
            runs = [(f, load(f)) for f in sorted(runs_dir(w, b).glob(f"*{a.prefix}.json")) if not f.name.startswith(("full_", "timed_"))]
            ok = sorted([r for r in runs if r[1]["retention"] >= TARGET], key=lambda r: -r[1]["hit_rate"])
            if a.until_floor:
                rest = sorted([r for r in runs if r[1]["retention"] < TARGET], key=lambda r: -r[1]["retention"])
                plan[(w, b)], infeasible = feasible_candidates(w, b, ok if a.ranked_only else ok + rest, a.prefix, a.max_confirm)
            else:
                cand = ok if ok else sorted(runs, key=lambda r: -r[1]["retention"])
                plan[(w, b)], infeasible = feasible_candidates(w, b, cand, a.prefix, a.top if ok else 2)
            write_infeasible(w, b, infeasible)
            if not plan[(w, b)]:
                sys.exit(f"{c}: every candidate setting is infeasible at this budget")
        if a.until_floor:
            stop_at = datetime.fromisoformat(a.stop_at.replace("Z", "+00:00")).timestamp() if a.stop_at else None
            stopped = confirm_until_floor(plan, a.top, a.workers, stop_at, a.batch_minutes, a.new_runs_only, a.max_batches,
                                          a.skip_batches, a.first_setting)
            write_tried(plan, a.out_suffix, stopped)
        else:
            confirm(plan, a.workers)
        pool = {k: with_all_full_runs(*k, cs) for k, cs in plan.items()} if a.pool_full else plan
        missing = select(pool, out_name)
        # every uncapped candidate outgrew the budget on the full stream: confirm the region-capped candidates
        fallback = {}
        for m in missing:
            w, b = m.split(":")
            if (capped := capped_plan(w, b, a.prefix, a.top)) is not None:
                fallback[(w, b)] = capped
        if fallback:
            confirm(fallback, a.workers)
            done = select(fallback, out_name)
            missing = [m for m in missing if tuple(m.split(":")) not in fallback] + done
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
