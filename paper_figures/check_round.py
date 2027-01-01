#!/usr/bin/env python3
"""Read-only checks of ReCal result folders on S3 (no compute, nothing written to S3).

  python check_round.py ROUND [ROUND ...]        e.g. p94-v6-headline p98za-headline-v6
  python check_round.py runs/final/p91-headline-v6/triviaqa2
  python check_round.py ROUND --quiet            flags only

Checks: (a) recall of hits per run (< 0.90), (b) recall per 5,000-request window (< target), (c) headline cells: ReCal vs
Aker, Proximity+ and QVCache hit rate, (d) abstention restarts in headline, latency and replay rounds, (e) disk reads per second
in replays against the 16,000/s limit, (f) hit rate against the same cell and seed of p02-headline when R and max_ball_k match.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_v2 as data

P = data.P
WINDOW = 5000
IOPS = 16000.0
READ_BYTES = 4096
HEADLINE_RE = re.compile(r"headline|latency|replay|throughput")
RUN_RE = re.compile(r"^(?P<cell>.+)_b(?P<b>[0-9.]+)_s(?P<seed>\d+)$")
FAMILY = (("spacev", "spacev"), ("rc-diffusiondb", "laion"), ("triviaqa", "triviaqa"), ("medrag", "medrag"))
FLAGS = []


def flag(msg):
    FLAGS.append(msg)
    print(f"  FLAG {msg}")


def family(cell):
    return next(f for p, f in FAMILY if cell.startswith(p))


def list_keys(prefix):
    out = []
    for r in data.s3().get_paginator("list_objects_v2").paginate(Bucket=data.BUCKET, Prefix=prefix):
        out += [o["Key"] for o in r.get("Contents", [])]
    return out


def windows(log, size=WINDOW):
    out, cur = [], [0, 0, 0.0]
    for b in log:
        cur[0] += b["n"]
        cur[1] += b["served"]
        cur[2] += b["served_retention_sum"]
        if cur[0] >= size:
            out.append(cur)
            cur = [0, 0, 0.0]
    return out + ([cur] if cur[0] else [])


def run_stats(d):
    log, T = d["log"], d["args"]["target"]
    n = sum(b["n"] for b in log)
    served = sum(b["served"] for b in log)
    ret = sum(b["served_retention_sum"] for b in log)
    w = [x[2] / x[1] for x in windows(log) if x[1]]
    restarts = sum(e["event"] == "abstain_restart" for e in d.get("events", [])) or sum(1 for b in log if b.get("abstain_restart"))
    return dict(hit=served / n, rec=ret / served if served else float("nan"), T=T, below=[x for x in w if x < T],
                nw=len(w), worst=min(w) if w else float("nan"), restarts=restarts, R=d["args"].get("R"),
                cap=d["args"].get("max_ball_k"), seed=d["args"].get("seed"))


def baselines(cell, b):
    """{system: (hit, recall or None)} from the final baseline results; None when there is no hit rate."""
    fam, out = family(cell), {}
    for mode in ("aker", "prox"):
        try:
            d, s = data.baseline_timed(fam, cell, b, mode)
        except Exception:
            d, s = None, None
        if d:
            out[mode] = (s["hit"], s["ret"])
    q = data.QV_FINAL.get((cell, b))
    d = data.jget(q) if q else None
    if d:
        ok = d.get("meets_target_fresh", True) and d.get("hit_mean") is not None
        out["qvcache"] = (d["hit_mean"], d.get("retention_mean")) if ok else (None, None)
    return out


def check_runs(rnd, keys, quiet):
    runs = defaultdict(dict)
    for k in keys:
        if k.endswith("/ogreedy.json"):
            p = k.split("/")
            runs[p[3]][p[4]] = k
    head = bool(HEADLINE_RE.search(rnd))
    cells = defaultdict(list)
    for inst, rs in sorted(runs.items()):
        for name, k in sorted(rs.items()):
            d = data.jget(k)
            if not d or "log" not in d:
                print(f"{inst}/{name}: unreadable")
                continue
            r = run_stats(d)
            line = (f"{inst}/{name}: hit {r['hit'] * 100:5.1f}  recall {r['rec']:.4f}  windows<T {len(r['below'])}/{r['nw']}"
                    f" worst {r['worst']:.3f}  restarts {r['restarts']}")
            if not quiet:
                print(line)
            if not r["rec"] >= 0.90:
                if quiet:
                    print(line)
                flag(f"(a) recall of hits {r['rec']:.4f} < 0.90 (run target T={r['T']}{', met' if r['rec'] >= r['T'] else ', NOT met'}): {inst}/{name}")
            if r["below"]:
                flag(f"(b) {len(r['below'])}/{r['nw']} windows below T={r['T']} (worst {r['worst']:.3f}): {inst}/{name}")
            if head and r["restarts"]:
                flag(f"(d) {r['restarts']} abstention restart(s) in a headline/latency/throughput round: {inst}/{name}")
            m = RUN_RE.match(name)
            if m:
                cell, b, seed = m["cell"], float(m["b"]), int(m["seed"])
                cells[(cell, b)].append((seed, r))
                if rnd != "p02-headline":
                    check_previous(inst, name, cell, b, seed, r)
    if head or "headline" in rnd:
        check_baselines(cells)


def check_previous(inst, name, cell, b, seed, r):
    fam = family(cell)
    old = None
    for d_inst in {inst, fam, "triviaqa" if fam == "triviaqa" else fam}:
        old = data.jget(f"{P}p02-headline/{d_inst}/{cell}_b{b:g}_s{seed}/ogreedy.json")
        if old:
            break
    if not old:
        return
    o = run_stats(old)
    if (o["R"], o["cap"]) != (r["R"], r["cap"]):
        return
    diff = (r["hit"] - o["hit"]) * 100
    print(f"  (f) vs p02-headline {name}: {o['hit'] * 100:.1f} -> {r['hit'] * 100:.1f} ({diff:+.1f}), R {r['R']} cap {r['cap']}")
    if abs(diff) > 2:
        flag(f"(f) hit rate moved {diff:+.1f} points against p02-headline with the same R and cap: {inst}/{name}")


def check_baselines(cells):
    if not cells:
        return
    print("(c) headline cells, ReCal (mean over seeds in this round) vs baselines:")
    for (cell, b), rs in sorted(cells.items()):
        hit = float(np.mean([r["hit"] for _, r in rs]))
        base = baselines(cell, b)
        txt = ", ".join(f"{k} {'none' if v[0] is None else f'{v[0] * 100:.1f}'}"
                        + ("" if v[1] is None else f" (rec {v[1]:.3f})") for k, v in base.items()) or "no baseline files"
        print(f"  {cell} b{b:g}: ReCal {hit * 100:.1f} (n={len(rs)}); {txt}")
        for k, v in base.items():
            if v[0] is not None and v[0] > hit:
                flag(f"(c) {k} hit rate {v[0] * 100:.1f} beats ReCal {hit * 100:.1f} at {cell} b{b:g}")


def check_replays(keys, quiet):
    for k in keys:
        if not k.endswith("/replay.json"):
            continue
        d = data.jget(k)
        if not isinstance(d, list):
            d = [d] if d else []
        for x in d:
            gb = (x.get("io") or {}).get("device_gb")
            if gb is None or not x.get("wall_s"):
                continue
            rate = gb * 1e9 / READ_BYTES / x["wall_s"]
            if not quiet:
                print(f"  (e) {k.split('/', 3)[3]} {x['arm']}: {rate:,.0f} reads/s ({rate / IOPS * 100:.0f}% of limit)")
            if rate < 0.8 * IOPS and x["arm"] != "none":
                flag(f"(e) {rate:,.0f} reads/s is well below {IOPS:,.0f}: {k.split('/', 3)[3]} {x['arm']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+", help="round name or an S3 prefix under runs/final/")
    ap.add_argument("--quiet", action="store_true", help="print only flagged runs and the summary")
    a = ap.parse_args()
    for t in a.targets:
        prefix = t if t.startswith("runs/") else f"{P}{t}/"
        rnd = prefix.split("/")[2]
        print(f"== {prefix}")
        keys = list_keys(prefix)
        if not keys:
            print("  nothing found")
            continue
        check_runs(rnd, keys, a.quiet)
        check_replays(keys, a.quiet)
    print(f"\n{len(FLAGS)} flag(s)")


if __name__ == "__main__":
    main()
