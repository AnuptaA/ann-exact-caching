#!/usr/bin/env python3
"""The official QVCache (deterministic build) at its paper's own settings, for the headline's "untuned" line (11-27, Jialin: show how
low the baselines' recall can be without tuning to a recall target).

QVCache's paper (arXiv 2602.02057) fixes alpha 0.9, 4 mini-indexes and a PCA of 16 dimensions x 8 buckets, and chooses the deviation
factor D by starting at 0 and raising it by 0.025 while the hit ratio keeps improving meaningfully; recall is watched, not targeted.
Here, per cell: runs on the first 40K requests at D = 0, 0.025, 0.05, ... (up to 0.5, the paper's "practical regime"); the chosen D is
the last one before a step that gains less than 5% relative hit ratio (the rule of the earlier headline draft); that D then runs on the
full stream. -> results/qvcache_det/<w>/b<b>/untuned.json (setting, D, steps, hit_rate, retention).

  QV_DIR=$HOME/third_party/qvcache-det QV_RES=qvcache_det QV_PCA_SAMPLE_RATE=10 QV_CPUSET=68-79 \
      python3 simulations/approximate_hits/qv_untuned.py [--workers 10]
"""
import sys
import json
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from qv_sweep import RES, _run, tag          # noqa: E402

CELLS = [(w, b) for w in ("spacev-aker-0.6", "spacev-aker-0.99", "rc-diffusiondb", "triviaqa-ip-0.6", "triviaqa-ip-0.99")
         for b in ("0.003", "0.01", "0.03", "0.1")] + [("medrag-ip-100k", b) for b in ("0.0001", "0.0003", "0.001", "0.003")]
M, P, DIMS, BK = 4, 0.9, 16, 8
STEP, D_MAX, GAIN, PREFIX = 0.025, 0.5, 1.05, 40000


def extra(D, prefix):
    e = ["--D", f"{D:g}", "--mini", str(M), "--p", str(P), "--pca-dim", str(DIMS), "--buckets", str(BK), "--det"]
    return e + (["--max-queries", str(PREFIX)] if prefix else [])


def result(w, b, name):
    f = RES / w / f"b{b}" / "runs" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def cell(w, b):
    out = RES / w / f"b{b}" / "untuned.json"
    if out.exists() or not (RES / w / f"b{b}" / "cell.json").exists():
        return
    steps, D = [], 0.0
    while True:
        name = f"{tag(round(D, 4), M, P, DIMS, BK)}_q{PREFIX}"
        _run(w, b, name, extra(round(D, 4), True))
        r = result(w, b, name)
        if r is None:
            print(f"{w} {b}: run {name} failed", flush=True)
            return
        steps.append((round(D, 4), r["hit_rate"], r["retention"]))
        if len(steps) >= 2 and steps[-1][1] < GAIN * max(steps[-2][1], 1e-9):
            chosen = steps[-2][0]
            break
        if D + STEP > D_MAX + 1e-9:
            chosen = steps[-1][0]
            break
        D += STEP
    setting = tag(chosen, M, P, DIMS, BK)
    _run(w, b, f"full_{setting}", extra(chosen, False))
    r = result(w, b, f"full_{setting}")
    if r is None:
        print(f"{w} {b}: full run failed", flush=True)
        return
    res = dict(workload=w, budget=b, setting=setting, D=chosen, steps=steps, hit_rate=r["hit_rate"], retention=r["retention"],
               rule=f"paper's settings (alpha {P}, {M} mini-indexes, PCA {DIMS} x {BK}); D raised by {STEP} from 0 until the next step "
                    f"gains < {round(100 * (GAIN - 1))}% relative hit ratio on the first {PREFIX} requests; full-stream result")
    out.write_text(json.dumps(res, indent=1))
    print(f"{w:18s} {b:7s} D {chosen:g}: hit {100 * r['hit_rate']:.1f}% retention {r['retention']:.3f} ({len(steps)} steps)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda c: cell(*c), CELLS))


if __name__ == "__main__":
    main()
