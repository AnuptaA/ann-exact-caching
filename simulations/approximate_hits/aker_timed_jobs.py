#!/usr/bin/env python3
"""Job lines for timed runs of the authors' Aker (adaptive thresholds, initial threshold exposed) and Proximity+ (fixed global threshold)
as two separate baselines (11-27), at the settings tuned on the stationary trace (results/aker_v2, the headline rule: best hit rate with
retention >= 0.89), reserve 0, in the same timed setting as ours (the cache path timed for every request, misses charged DiskANN's
measured time (--timing-compose), DiskANN answers as the backend). These are the arms throughput_replay.py replays.

  final   every cell of results/final/<w>/b<b>/timed (MedRAG 10K excluded) -> results/final_aker/<w>/b<b>/{aker,prox}_timed/aker.json
  drift   the four drift streams, from our timed drift run's arguments -> results/drift_base/<w>/<stream>/{aker,prox}_timed/aker.json

  python3 simulations/approximate_hits/aker_timed_jobs.py final|drift > /tmp/mx/aker_timed.txt
  (each line sets its own environment: library path, shim, initial-threshold fraction)
"""
import sys
import glob
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from drift_baselines import aker_settings, CELLS as DRIFT_CELLS          # noqa: E402

RES = "simulations/approximate_hits/results"
HOME = str(Path.home())
B = f"{HOME}/third_party/boost-install/lib:{HOME}/third_party/faiss-install/lib64"


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def lines_for(src, w, b, out_dir):
    out = []
    for mode, s in sorted(aker_settings(w, b).items()):
        series, x = s[0], s[1]
        o = f"{out_dir}/{mode}_timed"
        sets = ["method=aker", "aker_real=True", "aker_real_delta=0", "mini_cache_share=0", "debt_budget=none", f"out={o}"]
        if mode == "prox":
            sets += [f"aker_real_prox={x}"]
            env = f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={HOME}/third_party/aker_prox/build/lib:{B}"
        else:
            sets += ["aker_real_prox=none", f"aker_real_at={series.split('at')[1]}", "aker_real_al=1.1"]
            env = (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={HOME}/third_party/aker_init/build/lib:{B} AKER_SHIM=libakershim_init.so "
                   f"AKER_INIT_FRAC={x}")
        c = cmd(src, sets).replace("PYTHONPATH=. ", f"PYTHONPATH=. {env} ", 1)
        out.append(f"mkdir -p {o} && [ -f {o}/DONE ] || {{ {c} > {o}/log.txt 2>&1 && touch {o}/DONE; }}")
    return out


def main():
    g = sys.argv[1] if len(sys.argv) > 1 else "final"
    lines = []
    if g == "final":
        for f in sorted(glob.glob(f"{RES}/final/*/b*/timed/ogreedy.json")):
            w, b = f.split("/")[-4], f.split("/")[-3]
            if w == "medrag-ip":                     # MedRAG 10K: comparison only, not timed for the baselines
                continue
            lines += lines_for(f, w, float(b[1:]), f"{RES}/final_aker/{w}/{b}")
    else:
        for w, st in DRIFT_CELLS:
            src = f"{RES}/drift_v5_timed/{w}/{st}/none_s0/ogreedy.json"
            if not Path(src).exists():
                src = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
            import json
            b = float(json.load(open(src))["args"]["budget"])
            lines += lines_for(src, w, b, f"{RES}/drift_base/{w}/{st}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
