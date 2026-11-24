#!/usr/bin/env python3
"""Latency table of the candidate workloads (doc 9av), from the timing plot's loaders (plot_timing.load_v6): per cache size
the DiskANN-only arm, DiskANN with the cache's memory as extra node cache, ours (final config) and the best-reaching
Aker / QVCache settings; mean latency in ms (hit rate, mean retention of hits), speedup over DiskANN alone, and ours
relative to the best alternative.

  .venv/bin/python simulations/approximate_hits/rc_latency_summary.py [rc-diffusiondb rc-nq]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from simulations.approximate_hits import plot_timing as pt          # noqa: E402
from simulations.approximate_hits.workloads import WORKLOADS        # noqa: E402


def main():
    names = sys.argv[1:] or ["rc-diffusiondb", "rc-nq"]
    for name in names:
        w = WORKLOADS[name]
        print(f"\n{w.title} ({name})")
        print(f"{'size':>6} {'alone':>7} {'node$':>7} | {'ours':>7} {'hit':>5} {'ret':>5} | {'aker':>7} {'hit':>5} {'ret':>5} | "
              f"{'qvcache':>7} {'hit':>5} {'ret':>5} | ours vs best alternative")
        for b in w.budgets:
            r = pt.load_v6(name, b)
            if not r:
                print(f"{100 * b:5.1f}%  (no results)")
                continue
            ref = next(iter(r.values()))
            alone = ref["backend"]["mean_ms"]
            node = ref.get("backend_mem", {}).get("mean_ms")

            def cell(k):
                x = r.get(k)
                if not x:
                    return f"{'—':>7} {'':>5} {'':>5}"
                rt = x["retention_vs_backend_hits"]
                star = "" if (rt or 0) >= 0.89 else "*"
                return f"{x['cache']['mean_ms']:7.2f} {100 * x['hit_rate']:5.1f} {rt or 0:5.2f}{star}"

            alts = [x["cache"]["mean_ms"] for k, x in r.items() if k in ("aker", "qvcache")
                    and (x["retention_vs_backend_hits"] or 0) >= 0.89] + ([node] if node else [])
            ours = r.get("ours_final")
            ratio = f"{min(alts) / ours['cache']['mean_ms']:.2f}x (over DiskANN alone {alone / ours['cache']['mean_ms']:.2f}x)" \
                if ours and alts else "—"
            print(f"{100 * b:5.1f}% {alone:7.2f} {node or float('nan'):7.2f} | {cell('ours_final')} | {cell('aker')} | "
                  f"{cell('qvcache')} | {ratio}")
    print("\n* mean retention of hits below 0.89 (the setting does not meet the target in this run)")


if __name__ == "__main__":
    main()
