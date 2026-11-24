#!/usr/bin/env python3
"""Summary of the periodic-repopulation comparison (doc 9aw): Rebuild vs Patch, plus the old exchange (the headline
r2 run, over the same request prefix), per cell, mean over seeds.

  python3 simulations/approximate_hits/repop_summary.py [--cap 50k|full]

Columns: served hit rate and served retention after warm-up; window (requests) and scoring-side size; predicted
(in-sample) vs realized (next batch) oracle hit rate; selection and apply seconds per repopulation; churn per 1K
requests (entries added + removed + resized; vectors inserted); entry / vector Jaccard between consecutive caches.
"""
import argparse
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results/online"
CELLS = [("rc-diffusiondb", b) for b in (0.003, 0.01, 0.03, 0.1)] + \
        [("spacev-aker-0.6", b) for b in (0.01, 0.1)] + [("triviaqa-ip-0.6", b) for b in (0.01, 0.1)]
NAMES = {"rc-diffusiondb": "LAION-Prompts", "spacev-aker-0.6": "SPACEV Z0.6", "triviaqa-ip-0.6": "TriviaQA Z0.6"}


def served(d, upto):
    log = [b for b in d["log"] if upto is None or b["t"] <= upto]
    n = sum(b["n"] for b in log)
    s = sum(b["served"] for b in log)
    r = sum(b["served_retention_sum"] for b in log)
    return s / max(n, 1), r / max(s, 1), (log[-1]["t"] if log else 0)


def stats(d):
    L = [r for r in d.get("og_log", []) if "select_s" in r]
    if not L:
        return {}
    m = lambda k: float(np.mean([r[k] for r in L]))
    real = [(r["realized_prev"], p["predicted"]) for p, r in zip(L[:-1], L[1:]) if r.get("realized_prev") is not None]
    per1k = lambda k: 1000 * sum(r[k] for r in L) / max(L[-1]["t"] - L[0]["t"] + 1000, 1)
    return {"win": m("window_requests"), "nsc": m("n_scoring"), "half": m("half"),
            "pred": float(np.mean([p for _, p in real])) if real else None,
            "real": float(np.mean([x for x, _ in real])) if real else None,
            "sel": m("select_s"), "app": m("apply_s"),
            "ent": per1k("added") + per1k("removed") + per1k("resized"), "vin": per1k("vec_in"),
            "je": m("jaccard_entries"), "jv": m("jaccard_vectors")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", default="50k")
    ap.add_argument("--suffixes", default="", help="comma list of run-folder suffixes (e.g. _w20k_c0.2); '' = the adaptive rule")
    a = ap.parse_args()
    upto = None if a.cap == "full" else int(a.cap.rstrip("k")) * 1000
    hdr = ("| Workload | Size | Variant | seeds | hit rate | retention | window | pred / real oracle | select s | apply s "
           "| entry changes / 1K req | vectors in / 1K req | Jaccard entries / vectors |")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for w, b in CELLS:
        rows = {}
        modes = ["exchange_old"] + [m + sfx for sfx in a.suffixes.split(",") for m in ("rebuild", "patch")]
        for mode in modes:
            res = []
            for seed in (0, 1):
                if mode == "exchange_old":
                    f = RES / w / (f"r2_trace_s{seed}" if b == 0.01 else f"r2_trace_b{b}_s{seed}") / "ogreedy_utility.json"
                else:
                    m0, sfx = (mode.split("_", 1) + [""])[:2]
                    f = RES / w / (f"repop_{m0}_{a.cap}_b{b}_s{seed}" + (f"_{sfx}" if sfx else "")) / "ogreedy.json"
                if f.exists():
                    res.append(json.loads(f.read_text()))
            if not res:
                continue
            hr = [served(d, upto) for d in res]
            st = [stats(d) for d in res]
            st = [s for s in st if s]
            avg = (lambda k: float(np.mean([s[k] for s in st if s.get(k) is not None]))
                   if st and any(s.get(k) is not None for s in st) else None)
            f2 = lambda v, p=3: "" if v is None else f"{v:.{p}f}"
            rows[mode] = float(np.mean([h[0] for h in hr]))
            print(f"| {NAMES[w]} | {b:g} | {mode} | {len(res)} | {np.mean([h[0] for h in hr]):.3f} | "
                  f"{np.mean([h[1] for h in hr]):.3f} | {f2(avg('win'), 0)} | {f2(avg('pred'))} / {f2(avg('real'))} | "
                  f"{f2(avg('sel'), 1)} | {f2(avg('app'), 1)} | {f2(avg('ent'), 0)} | {f2(avg('vin'), 0)} | "
                  f"{f2(avg('je'), 2)} / {f2(avg('jv'), 2)} |")
        for sfx in a.suffixes.split(","):
            r, p_ = "rebuild" + sfx, "patch" + sfx
            if r in rows and p_ in rows:
                print(f"| {NAMES[w]} | {b:g} | Rebuild - Patch{sfx} | | {rows[r] - rows[p_]:+.3f} | | | | | | | | |")


if __name__ == "__main__":
    main()
