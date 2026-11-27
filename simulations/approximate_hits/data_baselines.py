#!/usr/bin/env python3
"""Aker and Proximity+ on the data-change runs (11-27, Jialin: "add Aker and Proximity+ to our update runs"; QVCache has no update
handling and stays out). Same cells, stream, warm-up, cache size and exact backend as ours (data_v7: SPACEV / TriviaQA Zipf 0.6 at 1%,
the shell change = 11% of the database inserted around the warm-up queries' answers and as many vectors deleted, at once (burst, at
request 40,000) or spread over the stream (gradual)). The authors' library (eval_aker_real.py run_quality) receives every change as it
happens: inserts through its write log (fast path), deletes through markVectorDeleted, the write-log slow path after every request.

Settings: each baseline keeps the setting tuned on the stationary trace at this cache size (the headline rule: best hit rate with
retention >= 0.89, results/aker_v2), as ours keeps its single configuration:
  aker      Aker's adaptive thresholds, tuned setting, no reserve (Delta = 0, as tuned)
  aker_d10  the same with Delta = 10 (the reserve its paper uses under updates: AK-D10 in its Section 5.4)
  prox      Proximity+ (Aker's code with one fixed global threshold), tuned setting
-> results/data_base/<w>/shell_<schedule>/<variant>.json (+ .log): per-batch log in the simulator's format, after the warm-up;
   summary['mean_ms'] has Aker's per-operation times (write = an insert, delete, process = the slow path per request)

  python3 simulations/approximate_hits/data_baselines.py run [--cores 80-87]
"""
import os
import sys
import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from drift_baselines import aker_settings, REPO, RES, B, HOME          # noqa: E402

OUT = RES / "data_base"
CELLS = [("spacev-aker-0.6", 0.01), ("triviaqa-ip-0.6", 0.01)]
SCHEDULES = ("burst", "gradual")
VARIANTS = (("aker", "aker", 0), ("aker_d10", "aker", 10), ("prox", "prox", 0))
WARMUP = 19996            # as ours (data_v6 / data_v7)


def run_one(w, b, sched, name, mode, delta, setting, core):
    out = OUT / w / f"shell_{sched}" / f"{name}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    series, x = setting[0], setting[1]
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO))
    cmd = [".venv-ann/bin/python", "-u", "simulations/approximate_hits/aker_real/eval_aker_real.py",
           "--prep", str(RES / "online" / w), "--budget", str(b), "--delta", str(delta), "--stream", "trace",
           "--warmup", str(WARMUP), "--data-change", "shell", "--schedule", sched, "--out", str(out)]
    if mode == "prox":
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_prox/build/lib:{B}"
        cmd += ["--prox-frac", str(x)]
    else:
        env["LD_LIBRARY_PATH"] = f"{HOME}/third_party/aker_init/build/lib:{B}"
        env["AKER_SHIM"] = "libakershim_init.so"
        env["AKER_INIT_FRAC"] = str(x)
        cmd += ["--alpha-tighten", series.split("at")[1], "--alpha-loosen", "1.1"]
    with open(out.with_suffix(".log"), "w") as lf:
        lf.write(f"setting {setting}\n")
        lf.flush()
        subprocess.run(["taskset", "-c", str(core)] + cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT)


def cores(spec):
    lo, hi = spec.split("-")
    return list(range(int(lo), int(hi) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "settings"])
    ap.add_argument("--cores", default="80-87")
    a = ap.parse_args()
    jobs = []
    for w, b in CELLS:
        st = aker_settings(w, b)
        for sched in SCHEDULES:
            for name, mode, delta in VARIANTS:
                jobs.append((w, b, sched, name, mode, delta, st[mode]))
    if a.cmd == "settings":
        for j in jobs:
            print(j[0], j[2], j[3], "delta", j[5], "setting", j[6][:2], f"hit {100 * j[6][2]:.1f}% ret {j[6][3]:.3f}")
        return
    cs = cores(a.cores)
    free = list(cs)
    import threading
    lock = threading.Lock()

    def go(j):
        with lock:
            core = free.pop(0)
        try:
            run_one(*j, core)
        finally:
            with lock:
                free.append(core)
    with ThreadPoolExecutor(len(cs)) as ex:
        list(ex.map(go, jobs))


if __name__ == "__main__":
    main()
