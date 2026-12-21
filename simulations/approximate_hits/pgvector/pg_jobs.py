#!/usr/bin/env python3
"""Job lines for the pgvector benchmark (11-28): SPACEV Zipf 0.6 / 0.99 at the four cache sizes, pgvector HNSW as the backend
(results/backends/<w>/pgvector.npz from pg_answers.py; recall 0.95 at its tuned hnsw.ef_search).

  ours   the v7 default (exact-backend headline settings, so the shell samples are our own 4-bit codes: there are no DiskANN PQ codes
         in front of pgvector) with pgvector's answers as the backend:
           timed       seed 0, every request's cache path timed, misses charged pgvector's measured latency (timing_pg/<w>/
                       backend_s50_lat.npy, pg_latency.py) -> results/pg_v7/<w>/b<b>/timed
           headline_s1 seed 1, untimed (the hit rate's second seed) -> results/pg_v7/<w>/b<b>/headline_s1
  aker   Aker and Proximity+ timed at their tuned settings (aker_v2, as aker_timed_jobs.py), same backend and timing
         -> results/pg_aker/<w>/b<b>/{aker,prox}_timed

  python3 simulations/approximate_hits/pgvector/pg_jobs.py ours|aker [--v8] [--workloads all | w ...] > /tmp/mx/pg_<group>.txt
"""
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from drift_baselines import aker_settings          # noqa: E402

RES = "simulations/approximate_hits/results"
HOME = str(Path.home())
B = f"{HOME}/third_party/boost-install/lib:{HOME}/third_party/faiss-install/lib64"
BUDGETS = {"medrag-ip-100k": ("b0.003", "b0.001", "b0.0003", "b0.0001"),
           "triviaqa-ip-0.6": ("b0.1", "b0.01"), "triviaqa-ip-0.99": ("b0.1", "b0.01")}   # TriviaQA: the DiskANN timed cells
ALL = ("triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb", "medrag-ip-100k", "spacev-aker-0.6", "spacev-aker-0.99")
CELLS = [(w, b) for w in ("spacev-aker-0.6", "spacev-aker-0.99") for b in ("b0.1", "b0.03", "b0.01", "b0.003")]
V8 = ["debt_auto=True", "debt_auto_rule=var", "debt_ref_sd=0.163"]     # 11-28 v8: the noise-scaled debt budget


def pg(w, timed):
    s = [f"backend_file={RES}/backends/{w}/pgvector.npz", "backend_target=0.95"]
    if timed:
        s += [f"timing_compose={RES}/timing_pg/{w}/backend_s50_lat.npy", "timing_every=1", "log_served=True"]
    return s


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def wrap(o, c):
    return f"mkdir -p {o} && [ -f {o}/DONE ] || {{ {c} > {o}/log.txt 2>&1 && touch {o}/DONE; }}"


def ours(v8=False):
    out = []
    rt, ex = ("pg_v8", V8) if v8 else ("pg_v7", [])
    for w, b in CELLS:
        o = f"{RES}/{rt}/{w}/{b}/timed"
        out.append(wrap(o, cmd(f"{RES}/final_v7_noaudcand/{w}/{b}/headline_s0/ogreedy.json", pg(w, True) + ex + [f"out={o}"])))
    for w, b in CELLS:
        o = f"{RES}/{rt}/{w}/{b}/headline_s1"
        out.append(wrap(o, cmd(f"{RES}/final_v7_noaudcand/{w}/{b}/headline_s1/ogreedy.json", pg(w, False) + ex + [f"out={o}"])))
    return out


def aker():
    out = []
    for w, b in CELLS:
        src = f"{RES}/final/{w}/{b}/timed/ogreedy.json"
        for mode, s in sorted(aker_settings(w, float(b[1:])).items()):
            series, x = s[0], s[1]
            o = f"{RES}/pg_aker/{w}/{b}/{mode}_timed"
            sets = ["method=aker", "aker_real=True", "aker_real_delta=0", "mini_cache_share=0", "debt_budget=none", f"out={o}"] + pg(w, True)
            if mode == "prox":
                sets += [f"aker_real_prox={x}"]
                env = f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={HOME}/third_party/aker_prox/build/lib:{B}"
            else:
                sets += ["aker_real_prox=none", f"aker_real_at={series.split('at')[1]}", "aker_real_al=1.1"]
                env = (f"OMP_NUM_THREADS=1 LD_LIBRARY_PATH={HOME}/third_party/aker_init/build/lib:{B} AKER_SHIM=libakershim_init.so "
                       f"AKER_INIT_FRAC={x}")
            out.append(wrap(o, cmd(src, sets).replace("PYTHONPATH=. ", f"PYTHONPATH=. {env} ", 1)))
    return out


if __name__ == "__main__":
    # 11-28: pg_jobs.py ours|aker [--v8] [--workloads w ...] (default: the two SPACEV workloads; all = every workload, four sizes each)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["ours", "aker"])
    ap.add_argument("--v8", action="store_true")
    ap.add_argument("--workloads", nargs="+", default=None)
    a = ap.parse_args()
    if a.workloads:
        ws = ALL if a.workloads == ["all"] else a.workloads
        CELLS[:] = [(w, b) for w in ws for b in BUDGETS.get(w, ("b0.1", "b0.03", "b0.01", "b0.003"))]
    print("\n".join(ours(a.v8) if a.group == "ours" else aker()))
