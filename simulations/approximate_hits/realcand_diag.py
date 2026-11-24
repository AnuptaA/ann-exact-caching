#!/usr/bin/env python3
"""Table of the DiffusionDB continuous-greedy diagnosis runs (doc 9av): hit rate / mean hit retention / entries /
cached vectors / memory use at the end, per variant and cache size; the final config and our LRU variant as references.

  python3 simulations/approximate_hits/realcand_diag.py [prep]
"""
import sys
import json
from pathlib import Path

RES = Path("simulations/approximate_hits/results/realcand")
prep = sys.argv[1] if len(sys.argv) > 1 else "rc-diffusiondb"
VAR = ["ogreedy", "k10", "k50", "evlru", "nomini", "fresh", "adm10", "adm10_k10", "span50k", "span100k", "span100k_adm10", "lru_k10_none"]


def stat(f):
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    log = d["log"]
    n, s = sum(b["n"] for b in log), sum(b["served"] for b in log)
    last = log[-1]
    return (100 * s / n, sum(b["served_retention_sum"] for b in log) / max(s, 1), last.get("entries"),
            last.get("cached"), last.get("memory"), d.get("cost", {}).get("admit_all"))


for b in (0.01, 0.03, 0.1):
    print(f"\nbudget {100*b:g}%   {'variant':14s} hit%   ret   entries cached  memory  admitted-all")
    for v in VAR:
        f = RES / prep / (f"b{b:g}/{v}.json" if v in ("ogreedy", "lru_k10_none") else f"diag/{v}/b{b:g}/ogreedy.json")
        s = stat(f)
        print(f"           {v:14s} " + ("(pending)" if s is None else f"{s[0]:5.1f}  {s[1]:.3f}  {s[2]}  {s[3]}  {s[4]:.0f}  {s[5] or ''}"))
