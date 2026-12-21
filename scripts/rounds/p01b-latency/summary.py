"""Phase 1 summary tables from the round's output folders (RUNS/p01b-latency/<dataset>, or a download of runs/final/p01b-latency):
per cell and budget, DiskANN alone, the equal-memory node cache (phi = 0) and ReCal (phi = 1) on latency and 16-client throughput,
the phi sweep at the decision budget, the stop rule (node cache ahead of ReCal at the decision budget) and the disk-share check.

  python scripts/rounds/p01b-latency/summary.py ROOT [ROOT ...]     (ROOT = the folder of one dataset)
Latency of ReCal is the composed mean of its timed run (cache path plus the miss share's DiskANN time); throughput is the replay's."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def alone_ms(folder):
    r = load(folder / "backend_s50.json")
    return r["backend"]["mean_ms"] if r else None


def qps16(folder):
    r = load(folder / "throughput.json")
    return next((x["qps"] for x in r["runs"] if x["threads"] == 16), None) if r else None


def ours_ms(folder):
    r = load(folder / "ogreedy.json")
    if not r:
        return None, None
    t = r["timing"]
    return float(np.mean(t["lat_ms"])), float(np.mean(t["hit"]))


def maint_ms(folder):
    r = load(folder / "ogreedy.json")
    return (r.get("maintenance_cpu") or {}).get("ms_per_query") if r else None


def replay_arms(path):
    r = load(path)
    return {x["arm"]: x for x in r} if r else {}


def share_warnings(path):
    return [x["arm"] for x in replay_arms(path).values() if x.get("io") and x["io"].get("backend_share") is not None
            and x["io"]["device_gb"] > 0.05 and x["io"]["backend_share"] < 0.9]


def fmt(x, spec=".2f"):
    return "-" if x is None else format(x, spec)


def decision_inputs(root, cell, b):
    """Every value the stop rule needs: name -> value (None when missing). A step without DONE counts as missing.
    The qps values all come from one replay file, so one backend session."""
    root = Path(root)
    multi = replay_arms(root / f"{cell}_replay_ours" / "replay.json")
    oms, hit = ours_ms(root / f"{cell}_b{b:g}_ours")
    steps = (f"{cell}_base", f"{cell}_b{b:g}_node", f"{cell}_b{b:g}_ours", f"{cell}_replay_ours")
    unfinished = {f"step_{n}": None for n in steps if not (root / n / "DONE").exists()}
    return {**unfinished, "base_ms": alone_ms(root / f"{cell}_base"), "node_ms": alone_ms(root / f"{cell}_b{b:g}_node"),
            "ours_ms": oms, "hit": hit, "none_qps": multi.get("none", {}).get("qps"),
            "node_qps": multi.get(f"node@{b:g}", {}).get("qps"), "ours_qps": multi.get(f"ours@{b:g}", {}).get("qps")}


def decision_check(root, cell, b):
    """ReCal and the equal-memory node cache at one budget: latency and replay throughput speedups, and the stop rule.

    status is "incomplete" (with the missing inputs) unless every input exists; stop is then None, never False."""
    v = decision_inputs(root, cell, b)
    missing = sorted(k for k, x in v.items() if x is None or (isinstance(x, float) and not np.isfinite(x)))
    res = {"cell": cell, "budget": b, "hit": v["hit"], "status": "incomplete" if missing else "complete", "missing": missing,
           "stop": None, "node_lat_x": None, "ours_lat_x": None, "node_qps_x": None, "ours_qps_x": None}
    if missing:
        return res
    res.update(node_lat_x=v["base_ms"] / v["node_ms"], ours_lat_x=v["base_ms"] / v["ours_ms"],
               node_qps_x=v["node_qps"] / v["none_qps"], ours_qps_x=v["ours_qps"] / v["none_qps"])
    res["stop"] = bool(res["node_lat_x"] >= res["ours_lat_x"] or res["node_qps_x"] >= res["ours_qps_x"])
    return res


def write_stop_rule(root, cell, b, out):
    """Write stop.json for the decision budget and print the outcome; an incomplete check prints an error."""
    res = decision_check(root, cell, b)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    if res["status"] == "incomplete":
        print(f"!!! STOP RULE INCOMPLETE at {cell} {b:g}: missing {', '.join(res['missing'])}", file=sys.stderr, flush=True)
    else:
        print(("!!! STOP RULE TRIGGERED: node cache not behind ReCal at " if res["stop"] else "stop rule clear at ") + f"{cell} {b:g}: {res}",
              flush=True)
    return res


def miss_fetch_record(root, cell):
    """Miss-fetch rule on the cell's DiskANN-alone latencies (normal: k = 10 at L; deep: k = R at max(L, R)).

    DiskANN returns the whole deep list from one query, so the timed runs charge the deep query (applied: sync); "rule" is what
    miss_fetch.mode says for these latencies. Raises ValueError when a latency is missing."""
    from simulations.approximate_hits.miss_fetch import mode
    r = load(Path(root) / f"{cell}_base" / "backend_s50.json")
    if not r or "deep" not in r or not (Path(root) / f"{cell}_base" / "backend_deep_lat.npy").exists():
        raise ValueError(f"{cell}: normal or deep DiskANN latency missing in {cell}_base")
    normal, deep = r["backend"]["mean_ms"], r["deep"]["mean_ms"]
    return {"cell": cell, "normal_ms": normal, "deep_ms": deep, "deep_k": r["deep"]["k"], "deep_complexity": r["deep"]["complexity"],
            "rule": mode(normal, deep), "applied": "sync"}


def cell_tables(root):
    root = Path(root)
    cells = sorted({m.group(1) for p in root.iterdir() if (m := re.match(r"(.+)_base$", p.name))})
    flags = []
    for cell in cells:
        base_ms, base_q = alone_ms(root / f"{cell}_base"), qps16(root / f"{cell}_base")
        multi = replay_arms(root / f"{cell}_replay_ours" / "replay.json")
        print(f"\n## {cell}: DiskANN alone {fmt(base_ms)} ms, {fmt(base_q, '.1f')} qps (16 clients)")
        print("budget | node lat x | node qps x | ReCal lat x | ReCal qps x (replay) | hit | node replay qps x (same session as ReCal and none) | "
              "ReCal upkeep CPU ms/query")
        budgets = sorted({float(m.group(1)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_node$", p.name))})
        phis = sorted({float(m.group(2)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_phi([\d.]+)_ours$", p.name))})
        b0 = next((float(m.group(1)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_phi[\d.]+_ours$", p.name))), None)
        for b in budgets:
            nms, nq = alone_ms(root / f"{cell}_b{b:g}_node"), qps16(root / f"{cell}_b{b:g}_node")
            oms, hit = ours_ms(root / f"{cell}_b{b:g}_ours")
            none_q = multi.get("none", {}).get("qps")
            ours_q = multi.get(f"ours@{b:g}", {}).get("qps")
            node_r = multi.get(f"node@{b:g}", {}).get("qps")
            lat_x = base_ms / oms if base_ms and oms else None
            nlat_x = base_ms / nms if base_ms and nms else None
            q_x = ours_q / none_q if ours_q and none_q else None
            nq_x = node_r / none_q if node_r and none_q else None
            print(f"{b:g} | {fmt(nlat_x, '.3f')} | {fmt(nq / base_q if nq and base_q else None, '.3f')} | {fmt(lat_x, '.3f')} | "
                  f"{fmt(q_x, '.3f')} | {fmt(hit, '.3f')} | {fmt(nq_x, '.3f')} | {fmt(maint_ms(root / f'{cell}_b{b:g}_ours'), '.3f')}")
            if b == b0:
                check = decision_check(root, cell, b)
                if check["status"] == "incomplete":
                    flags.append(f"STOP RULE INCOMPLETE: {cell} {b:g} missing {', '.join(check['missing'])}")
                elif check["stop"]:
                    flags.append(f"STOP RULE: node cache not behind ReCal at {cell} {b:g}")
        if phis:
            print(f"phi sweep at {b0:g}: phi | composed lat x | replay qps x (vs none at its node count)")
            for phi in phis:
                oms, _ = ours_ms(root / f"{cell}_b{b0:g}_phi{phi:g}_ours")
                arms = replay_arms(root / f"{cell}_b{b0:g}_phi{phi:g}_replay" / "replay.json")
                nodes_ms = alone_ms(root / f"{cell}_b{b0:g}_phi{phi:g}_node")
                print(f"{phi:g} | {fmt(base_ms / oms if base_ms and oms else None, '.3f')} | "
                      f"{fmt(arms.get(f'ours_phi{phi:g}', {}).get('qps', 0) / none_q if none_q and arms else None, '.3f')} (node-only lat {fmt(nodes_ms)} ms)")
        for path in sorted(root.glob(f"{cell}_*replay*/replay.json")):
            for arm in share_warnings(path):
                flags.append(f"backend_share < 0.9: {path.parent.name} arm {arm}")
    return flags


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--stop-rule", nargs=3, metavar=("CELL", "BUDGET", "OUT"), help="write the decision-budget check of one cell and exit")
    ap.add_argument("--miss-fetch", nargs=2, metavar=("CELL", "OUT"), help="write the miss-fetch decision of one cell and exit")
    args = ap.parse_args(argv)
    if args.miss_fetch:
        cell, out = args.miss_fetch
        try:
            rec = miss_fetch_record(args.roots[0], cell)
        except ValueError as e:
            print(f"!!! MISS FETCH INCOMPLETE: {e}", file=sys.stderr, flush=True)
            return 1
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rec, indent=1))
        print(f"miss fetch {cell}: {rec}", flush=True)
        return 0
    if args.stop_rule:
        cell, b, out = args.stop_rule
        res = write_stop_rule(args.roots[0], cell, float(b), out)
        return 1 if res["status"] == "incomplete" else 0
    flags = []
    for root in args.roots:
        flags += cell_tables(root)
    print("\n" + ("\n".join(sorted(set(flags))) if flags else "no flags"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
