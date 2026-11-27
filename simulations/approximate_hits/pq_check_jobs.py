#!/usr/bin/env python3
"""Job lines for the PQ-shell check (11-27): the design's "compressed shells" option, where the shell samples point to the backend's
in-memory PQ codes (DiskANN keeps them for every vector) instead of our own 4-bit codes. Nothing is read from disk for a sample and a
sample costs one 4-byte id. Throughput replays showed that re-reading the vectors of new shell samples is most of our extra I/O
(SPACEV Zipf 0.6 1%: 15 of 18.7 re-read vectors per query). This check asks what the PQ codes cost in hit rate.

Each line reruns a headline cell (exact backend, age-aware credit, seed 0; results/final_agesplit/<w>/<b>/headline_s0) with
  pq85   --core-shell-code pq, balls still capped at 85% of the budget (the 15% reserve is then mostly unused);
  pq99   --core-shell-code pq, balls may take 99% (the reserve only holds the samples' ids).
-> results/pq_check/<variant>/<w>/<b>

  python3 simulations/approximate_hits/pq_check_jobs.py > /tmp/mx/pq_check.txt
"""
import subprocess

RES = "simulations/approximate_hits/results"
CELLS = [("spacev-aker-0.6", "b0.01"), ("spacev-aker-0.99", "b0.01"), ("medrag-ip-100k", "b0.001"),
         ("rc-diffusiondb", "b0.01"), ("triviaqa-ip-0.6", "b0.01"), ("triviaqa-ip-0.99", "b0.01")]
PQ_DIR = {"spacev-aker-0.6": "backends/spacev10m/diskann", "spacev-aker-0.99": "backends/spacev10m/diskann",
          "triviaqa-ip-0.6": "backends/index_study/aker_tqa/index", "triviaqa-ip-0.99": "backends/index_study/aker_tqa/index",
          "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}
VARIANTS = [("pq85", []), ("pq99", ["f=0.99"])]


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def main():
    for v, extra in VARIANTS:
        for w, b in CELLS:
            src = f"{RES}/final_agesplit/{w}/{b}/headline_s0/ogreedy.json"
            sets = ["core_shell_code=pq", f"core_pq_dir={RES}/{PQ_DIR[w]}"] + extra
            print(line(src, f"{RES}/pq_check/{v}/{w}/{b}", sets))


if __name__ == "__main__":
    main()
