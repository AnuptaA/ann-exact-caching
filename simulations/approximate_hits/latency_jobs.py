#!/usr/bin/env python3
"""Job lines for ours' timed DiskANN-backed runs of the extra latency / throughput experiments (11-30, Jialin: latency and throughput for
the T sweep, vary k and scaling too). Each line reruns the v8 timed run of the cell (results/final_v8/<w>/<b>/timed: DiskANN answers,
PQ shells, per-request timing composed with DiskANN's measured latency) with one change:

  tsweep [--auto]   the six T-sweep cells at T = 0.8 / 0.85 / 0.95 -> results/tsweep_v8_timed[_auto]/T<T>/<w>/<b>/timed
                    (T = 0.9: the v8 timed runs themselves)
  varyk [--auto]    the vary-k cells (SPACEV 0.99 1%, TriviaQA 0.6 1%, MedRAG 0.1%) at k = 1 / 5 / 100 with the vary-k settings
                    of the untimed runs (varyk_v8: the 1-2-5 ball menu, misses admitted at 2k, k = 100: balls up to 500); k = 100 with
                    DiskANN at its k = 100 search list (k_backend.py) -> results/varyk_v8_timed[_auto]/k<k>/<w>/<b>/timed
  scale [--auto]    SPACEV Zipf 0.6 / 0.99 at 1% / 10% on the 1M / 3M / 30M / 100M prefixes (the 10M timed configuration, the
                    size's own DiskANN backend: scale_backend.py) -> results/scale_v8_timed[_auto]/<w>-n<N>/<b>/timed
--auto adds the automatic serving search list (--core-ef2 2048 --core-ef2-auto 0.99; ef2auto_jobs.py) instead of the cell's
offline-tuned ef2.

  python3 simulations/approximate_hits/latency_jobs.py tsweep [--auto] > /tmp/mx/tsweep_timed.txt
"""
import argparse
import subprocess

from v7_jobs import TSWEEP_CELLS, order
from ef2auto_jobs import AUTO

RES = "simulations/approximate_hits/results"


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def tsweep(auto):
    root = f"{RES}/tsweep_v8_timed" + ("_auto" if auto else "")
    return [line(f"{RES}/final_v8/{w}/{b}/timed/ogreedy.json", f"{root}/T{T}/{w}/{b}/timed", [f"target={T}"] + (AUTO if auto else []))
            for w, b in order(TSWEEP_CELLS) for T in ("0.8", "0.85", "0.95")]


VARYK_CELLS = [("triviaqa-ip-0.6", "b0.01"), ("spacev-aker-0.99", "b0.01"), ("medrag-ip-100k", "b0.001")]


def varyk(auto):
    """the varyk_v8 runs' settings (ball_k_series, og_admit_all = 2k, k = 100: R / max_ball_k 500) on the v8 timed run; without --auto
    the serving search list at k = 100 is the untimed runs' 200 (SPACEV, MedRAG) or the cell's tuned one, at least k"""
    import json
    root = f"{RES}/varyk_v8_timed" + ("_auto" if auto else "")
    out = []
    for k in (1, 5, 100):
        for w, b in VARYK_CELLS:
            v = json.load(open(f"{RES}/varyk_v8/k{k}/{w}/{b}/headline_s0/ogreedy.json"))["args"]
            sets = [f"k={k}", "ball_k_series=True", f"og_admit_all={v['og_admit_all']}", f"max_ball_k={v['max_ball_k']}", f"R={v['R']}"]
            if k == 100:
                sets += [f"backend_file={RES}/backends/{w}-k100/diskann.npz",
                         f"timing_compose={RES}/timing_v6/{w}-k100/backend_s50_lat.npy"]
                if not auto:
                    t = json.load(open(f"{RES}/final_v8/{w}/{b}/timed/ogreedy.json"))["args"]
                    sets += [f"core_ef2={max(int(t['core_ef2']), int(v['core_ef2']))}"]
            out.append(line(f"{RES}/final_v8/{w}/{b}/timed/ogreedy.json", f"{root}/k{k}/{w}/{b}/timed", sets + (AUTO if auto else [])))
    return out


SIZES = (1000000, 3000000, 30000000, 100000000)


def scale(auto):
    root = f"{RES}/scale_v8_timed" + ("_auto" if auto else "")
    out = []
    for n in sorted(SIZES, reverse=True):              # the largest first: the longest runs
        for z in ("0.6", "0.99"):
            for b in ("b0.1", "b0.01"):
                w = f"spacev-aker-{z}-n{n}"
                sets = [f"prep={RES}/online/{w}", f"backend_file={RES}/backends/spacev-n{n}/diskann.npz",
                        f"timing_compose={RES}/timing_v6/{w}/backend_s50_lat.npy", f"core_pq_dir={RES}/backends/spacev-n{n}/diskann"]
                out.append(line(f"{RES}/final_v8/spacev-aker-{z}/{b}/timed/ogreedy.json", f"{root}/{w}/{b}/timed",
                                sets + (AUTO if auto else [])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["tsweep", "varyk", "scale"])
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    print("\n".join({"tsweep": lambda: tsweep(a.auto), "varyk": lambda: varyk(a.auto), "scale": lambda: scale(a.auto)}[a.group]()))


if __name__ == "__main__":
    main()
