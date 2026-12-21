"""Phase 1 summary tables from the round's output folders (RUNS/f01-latency/<dataset>, or a download of runs/final/f01-latency):
per cell and budget, DiskANN alone, the equal-memory node cache (phi = 0) and ReCal (phi = 1) on latency and 16-client throughput,
the phi sweep at the decision budget, the stop rule (node cache ahead of ReCal at the decision budget) and the disk-share check.

  python scripts/rounds/f01-latency/summary.py ROOT [ROOT ...]     (ROOT = the folder of one dataset)
Latency of ReCal is the composed mean of its timed run (cache path plus the miss share's DiskANN time); throughput is the replay's."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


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


def decision_check(root, cell, b):
    """ReCal and the equal-memory node cache at one budget: latency and replay throughput speedups, and the stop rule."""
    root = Path(root)
    base_ms = alone_ms(root / f"{cell}_base")
    multi = replay_arms(root / f"{cell}_replay_ours" / "replay.json")
    none_q = multi.get("none", {}).get("qps")
    nms = alone_ms(root / f"{cell}_b{b:g}_node")
    oms, hit = ours_ms(root / f"{cell}_b{b:g}_ours")
    ours_q = multi.get(f"ours@{b:g}", {}).get("qps")
    node_q = replay_arms(root / f"{cell}_b{b:g}_replay_node" / "replay.json").get("none", {}).get("qps")
    res = {"cell": cell, "budget": b, "hit": hit,
           "node_lat_x": base_ms / nms if base_ms and nms else None, "ours_lat_x": base_ms / oms if base_ms and oms else None,
           "node_qps_x": node_q / none_q if node_q and none_q else None, "ours_qps_x": ours_q / none_q if ours_q and none_q else None}
    res["stop"] = bool((res["node_lat_x"] and res["ours_lat_x"] and res["node_lat_x"] >= res["ours_lat_x"])
                       or (res["node_qps_x"] and res["ours_qps_x"] and res["node_qps_x"] >= res["ours_qps_x"]))
    return res


def write_stop_rule(root, cell, b, out):
    """STOP.json-style record of the decision budget's check; prints a prominent line when the rule triggers."""
    res = decision_check(root, cell, b)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(("!!! STOP RULE TRIGGERED: node cache not behind ReCal at " if res["stop"] else "stop rule clear at ") + f"{cell} {b:g}: {res}",
          flush=True)
    return res


def cell_tables(root):
    root = Path(root)
    cells = sorted({m.group(1) for p in root.iterdir() if (m := re.match(r"(.+)_base$", p.name))})
    flags = []
    for cell in cells:
        base_ms, base_q = alone_ms(root / f"{cell}_base"), qps16(root / f"{cell}_base")
        multi = replay_arms(root / f"{cell}_replay_ours" / "replay.json")
        print(f"\n## {cell}: DiskANN alone {fmt(base_ms)} ms, {fmt(base_q, '.1f')} qps (16 clients)")
        print("budget | node lat x | node qps x | ReCal lat x | ReCal qps x (replay) | hit | node replay qps x | ReCal upkeep CPU ms/query")
        budgets = sorted({float(m.group(1)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_node$", p.name))})
        phis = sorted({float(m.group(2)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_phi([\d.]+)_ours$", p.name))})
        b0 = next((float(m.group(1)) for p in root.iterdir() if (m := re.match(re.escape(cell) + r"_b([\d.e-]+)_phi[\d.]+_ours$", p.name))), None)
        for b in budgets:
            nms, nq = alone_ms(root / f"{cell}_b{b:g}_node"), qps16(root / f"{cell}_b{b:g}_node")
            oms, hit = ours_ms(root / f"{cell}_b{b:g}_ours")
            none_q = multi.get("none", {}).get("qps")
            ours_q = multi.get(f"ours@{b:g}", {}).get("qps")
            node_r = replay_arms(root / f"{cell}_b{b:g}_replay_node" / "replay.json").get("none", {}).get("qps")
            lat_x = base_ms / oms if base_ms and oms else None
            nlat_x = base_ms / nms if base_ms and nms else None
            q_x = ours_q / none_q if ours_q and none_q else None
            nq_x = node_r / none_q if node_r and none_q else None
            print(f"{b:g} | {fmt(nlat_x, '.3f')} | {fmt(nq / base_q if nq and base_q else None, '.3f')} | {fmt(lat_x, '.3f')} | "
                  f"{fmt(q_x, '.3f')} | {fmt(hit, '.3f')} | {fmt(nq_x, '.3f')} | {fmt(maint_ms(root / f'{cell}_b{b:g}_ours'), '.3f')}")
            if b == b0 and decision_check(root, cell, b)["stop"]:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--stop-rule", nargs=3, metavar=("CELL", "BUDGET", "OUT"), help="write the decision-budget check of one cell and exit")
    args = ap.parse_args()
    if args.stop_rule:
        cell, b, out = args.stop_rule
        write_stop_rule(args.roots[0], cell, float(b), out)
        return 0
    flags = []
    for root in args.roots:
        flags += cell_tables(root)
    print("\n" + ("\n".join(sorted(set(flags))) if flags else "no flags"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
