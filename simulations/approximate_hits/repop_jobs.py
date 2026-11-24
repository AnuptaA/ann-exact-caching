#!/usr/bin/env python3
"""Job lists for the periodic-repopulation comparison (doc 9aw): --og-repop rebuild vs patch.

Each job reruns a headline cell's recorded ogreedy command (results/online/<w>/r2_trace[_b<b>]_s<seed>/ogreedy_utility.json)
with --og-repop <mode>, a request cap and its own output folder results/online/<w>/repop_<mode>_<cap>_b<b>_s<seed>/.

  python3 simulations/approximate_hits/repop_jobs.py --set matrix > jobs.txt      # 50K requests, 7 cells
  python3 simulations/approximate_hits/repop_jobs.py --set laion_full > jobs.txt  # full stream, LAION-Prompts paper cells
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "simulations/approximate_hits/results/online"

SETS = {
    "matrix": dict(cap=50000, cells=[("rc-diffusiondb", b) for b in (0.003, 0.01, 0.03)]
                   + [("spacev-aker-0.6", b) for b in (0.01, 0.1)] + [("triviaqa-ip-0.6", b) for b in (0.01, 0.1)]),
    "laion_full": dict(cap=None, cells=[("rc-diffusiondb", b) for b in (0.003, 0.01, 0.03, 0.1)]),
    "other_full": dict(cap=None, cells=[("spacev-aker-0.6", b) for b in (0.01, 0.1)]
                       + [("triviaqa-ip-0.6", b) for b in (0.01, 0.1)]),
}


def cell_dir(w, b, seed):
    return RES / w / (f"r2_trace_s{seed}" if b == 0.01 else f"r2_trace_b{b}_s{seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), required=True)
    ap.add_argument("--modes", default="rebuild,patch")
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    S = SETS[a.set]
    capname = f"{S['cap'] // 1000}k" if S["cap"] else "full"
    for w, b in S["cells"]:
        for seed in (int(s) for s in a.seeds.split(",")):
            base = cell_dir(w, b, seed) / "ogreedy_utility.json"
            if not base.exists():
                print(f"# missing {base}", file=sys.stderr)
                continue
            for mode in a.modes.split(","):
                out = RES / w / f"repop_{mode}_{capname}_b{b}_s{seed}"
                if (out / "ogreedy.json").exists():
                    continue
                sets = [f"og_repop={mode}", f"out={out.relative_to(ROOT)}", "tag=", f"seed={seed}"]
                sets.append(f"max_queries={S['cap']}" if S["cap"] else "max_queries=none")
                cmd = subprocess.run([sys.executable, str(ROOT / "simulations/approximate_hits/rerun_cmd.py"), str(base)]
                                     + sum([["--set", s] for s in sets], []), capture_output=True, text=True,
                                     cwd=ROOT, check=True).stdout.strip()
                print(f"mkdir -p {out.relative_to(ROOT)} && cd {ROOT} && {cmd} > {out.relative_to(ROOT)}/log.txt 2>&1")


if __name__ == "__main__":
    main()
