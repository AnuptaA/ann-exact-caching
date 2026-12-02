#!/usr/bin/env python3
"""Ablation table (11-29): hit-rate change when one part of the default is switched off, on the six T-sweep cells (1% caches;
MedRAG 100K 0.1%), exact backend, k = 10, T = 0.9, mean of seeds 0 and 1 against the default's two seeds.

  default   final_v9 / final_v8 /<w>/<b>/headline_s{0,1} (v9 / v8) or final_v7_noaudcand (v7)
  ablations ablate_<v>/<name>/<w>/<b> (seed 0) and ablate_<v>_s1/... (seed 1); v8 has no "nodebt" runs: switching the debt technique
            off gives the same configuration in v7 and v8 (the noise-scaled budget acts only through the debt technique), so the
            v7 runs (ablate_v7_noaudcand[_s1]/nodebt) stand in for it, against the v7 default

-> results/latest/ablations.md (and printed)
  python3 simulations/approximate_hits/analyze_ablations.py [--version v8]
"""
import json
import argparse
from pathlib import Path

RES = Path("simulations/approximate_hits/results")
CELLS = [("SPACEV 0.6", "spacev-aker-0.6", "0.01"), ("SPACEV 0.99", "spacev-aker-0.99", "0.01"), ("LAION", "rc-diffusiondb", "0.01"),
         ("TriviaQA 0.6", "triviaqa-ip-0.6", "0.01"), ("TriviaQA 0.99", "triviaqa-ip-0.99", "0.01"), ("MedRAG 0.1%", "medrag-ip-100k", "0.001")]
NAMES = [("mini", "mini cache on (2% of memory)"), ("nodebt", "debt technique off"), ("noadmit", "misses not admitted into free memory"),
         ("noshell", "no shell sample"), ("k20", "entries of 20 vectors (no larger balls)"), ("nocal", "no recalibration")]


def sim(f):
    f = Path(f)
    if not (f.parent / "DONE").exists():
        return None
    L = json.loads(f.read_text())["log"]
    n, s = sum(b["n"] for b in L), sum(b["served"] for b in L)
    return 100 * s / n, sum(b["served_retention_sum"] for b in L) / max(s, 1)


def mean2(fs):
    v = [x for x in (sim(f) for f in fs) if x]
    return (sum(x[0] for x in v) / len(v), min(x[1] for x in v), len(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v8", choices=["v7", "v8", "v9"])
    a = ap.parse_args()
    roots = {"v7": ("final_v7_noaudcand", "ablate_v7_noaudcand"), "v8": ("final_v8", "ablate_v8"), "v9": ("final_v9", "ablate_v9")}
    lines = ["| ablation | " + " | ".join(c[0] for c in CELLS) + " | mean |", "|---" * (len(CELLS) + 2) + "|"]
    base_row = []
    for _, w, b in CELLS:
        d = mean2([RES / roots[a.version][0] / w / f"b{b}" / f"headline_s{s}" / "ogreedy.json" for s in (0, 1)])
        base_row.append(f"{d[0]:.1f} ({d[1]:.3f})" if d else "-")
    lines.append(f"| default ({a.version}): hit % (recall) | " + " | ".join(base_row) + " | |")
    for name, label in NAMES:
        ver = "v7" if (a.version in ("v8", "v9") and name == "nodebt") else a.version
        fin, abl = roots[ver]
        row, diffs, seeds = [], [], set()
        for _, w, b in CELLS:
            base = mean2([RES / fin / w / f"b{b}" / f"headline_s{s}" / "ogreedy.json" for s in (0, 1)])
            x = mean2([RES / r / name / w / f"b{b}" / "ogreedy.json" for r in (abl, abl + "_s1")])
            if base and x:
                diffs.append(x[0] - base[0])
                seeds.add(x[2])
                row.append(f"{x[0] - base[0]:+.1f} ({x[1]:.3f})")
            else:
                row.append("-")
        mean = f"{sum(diffs) / len(diffs):+.2f}" if diffs else "-"
        note = " [v7 runs]" if ver != a.version else ""
        lines.append(f"| {label}{note} ({'/'.join(str(s) for s in sorted(seeds))} seeds) | " + " | ".join(row) + f" | {mean} |")
    txt = (f"Ablations of the {a.version} default: hit-rate change in points when one part is switched off (recall of hits in brackets, "
           "the lower seed), six cells, exact backend, T = 0.9, k = 10, mean of the available seeds against the default's two.\n\n"
           + "\n".join(lines) + "\n")
    (RES / "latest").mkdir(exist_ok=True)
    (RES / "latest" / "ablations.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
