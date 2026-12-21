#!/usr/bin/env python3
"""Job lines for timed runs of the authors' Aker (adaptive thresholds, initial threshold exposed) and Proximity+ (fixed global threshold)
as two separate baselines (11-27), at the settings tuned on the stationary trace (results/aker_v2, the headline rule: best hit rate with
retention >= 0.89), reserve 0, in the same timed setting as ours (the cache path timed for every request, misses charged DiskANN's
measured time (--timing-compose), DiskANN answers as the backend). These are the arms throughput_replay.py replays.

  final   every cell of results/final/<w>/b<b>/timed (MedRAG 10K excluded) -> results/final_aker/<w>/b<b>/{aker,prox}_timed/aker.json
  tsweep  11-30: the T sweep's six cells at T = 0.8 / 0.85 / 0.95 (settings chosen for each T) -> results/tsweep_aker/T<T>/<w>/b<b>/...
  varyk   11-30: the vary-k cells at k = 1 / 5 / 100 (settings tuned at each k, aker_v2_k<k>) -> results/varyk_aker/k<k>/<w>/b<b>/...
  drift   the four drift streams, from our timed drift run's arguments -> results/drift_base/<w>/<stream>/{aker,prox}_timed/aker.json

  python3 simulations/approximate_hits/aker_timed_jobs.py final|tsweep|varyk|drift > /tmp/mx/aker_timed.txt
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
VARYK_CELLS = [("spacev-aker-0.99", "b0.01"), ("triviaqa-ip-0.6", "b0.01"), ("medrag-ip-100k", "b0.001")]


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def lines_for(src, w, b, out_dir, target=None, root="aker_v2", extra=()):
    out = []
    for mode, s in sorted(aker_settings(w, b, target, root).items()):
        series, x = s[0], s[1]
        o = f"{out_dir}/{mode}_timed"
        sets = ["method=aker", "aker_real=True", "aker_real_delta=0", "mini_cache_share=0", "debt_budget=none", f"out={o}", *extra]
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
    elif g == "tsweep":
        # 11-30: the T sweep's six cells at T = 0.8 / 0.85 / 0.95, each mode at its setting for that target (the T-sweep figure's rule)
        from v7_jobs import TSWEEP_CELLS
        for T in ("0.8", "0.85", "0.95"):
            for w, b in TSWEEP_CELLS:
                lines += lines_for(f"{RES}/final/{w}/{b}/timed/ogreedy.json", w, float(b[1:]), f"{RES}/tsweep_aker/T{T}/{w}/{b}", T)
    elif g == "varyk":
        # 11-30: the vary-k cells at k = 1 / 5 / 100, each mode at its setting tuned at that k (aker_v2_k<k>); k = 100 with DiskANN
        # at its k = 100 search list (k_backend.py: answers and latency)
        for k in (1, 5, 100):
            for w, b in VARYK_CELLS:
                ex = [f"k={k}"]
                if k == 100:
                    ex += [f"backend_file={RES}/backends/{w}-k100/diskann.npz", f"timing_compose={RES}/timing_v6/{w}-k100/backend_s50_lat.npy"]
                lines += lines_for(f"{RES}/final/{w}/{b}/timed/ogreedy.json", w, float(b[1:]), f"{RES}/varyk_aker/k{k}/{w}/{b}",
                                   root=f"aker_v2_k{k}", extra=ex)
    elif g == "scale":
        # 11-30: dataset scaling, SPACEV Zipf 0.6 / 0.99 at 1% / 10% on the 1M-100M prefixes, each mode at its setting tuned on that
        # prefix (aker_v2/<w>-n<N>), the 10M timed run's arguments with the prefix's prep, DiskANN answers and latency
        for n in (100000000, 30000000, 3000000, 1000000):
            for z in ("0.6", "0.99"):
                for b in ("b0.1", "b0.01"):
                    w = f"spacev-aker-{z}-n{n}"
                    ex = [f"prep={RES}/online/{w}", f"backend_file={RES}/backends/{w}/diskann.npz",
                          f"timing_compose={RES}/timing_v6/{w}/backend_s50_lat.npy"]
                    lines += lines_for(f"{RES}/final/spacev-aker-{z}/{b}/timed/ogreedy.json", w, float(b[1:]), f"{RES}/scale_aker/{w}/{b}",
                                       extra=ex)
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
