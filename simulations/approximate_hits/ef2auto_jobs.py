#!/usr/bin/env python3
"""Job lines for the automatic serving search list test (11-30, Jialin approved testing it): every timed DiskANN cell of the v8
default twice, side by side under the same load:
  default  the v8 timed run as recorded (ef1 / ef2 chosen per cell beforehand by tune_core.py on the warm-up cache: stage 2 halved
           from 2048 while the served answers' retention stays within 0.003 of 2048's)
  auto     the same with --core-ef2 2048 --core-ef2-auto 0.99: the cache itself picks ef2 as the smallest search list on a ladder
           (16 ... 2048) whose answers share >= 99% of their k results with an exact search over the cached vectors, in the
           warm-up (before any label) and again every 10 batches; no offline tuning step, no backend answers needed
-> results/ef2auto_test/{default,auto}/<w>/<b>/timed. Pairs are adjacent (they start 25 s apart on two core blocks), longest first.

  python3 simulations/approximate_hits/ef2auto_jobs.py > /tmp/mx/ef2auto_test.txt
"""
import glob
import subprocess

RES = "simulations/approximate_hits/results"
AUTO = ["core_ef2=2048", "core_ef2_auto=0.99", "core_ef2_auto_every=10", "core_ef2_auto_n=200"]
# rough durations of the v8 timed runs (minutes), longest first
ORDER = ["triviaqa-ip-0.6/b0.1", "triviaqa-ip-0.99/b0.1", "rc-diffusiondb/b0.1", "rc-diffusiondb/b0.03", "triviaqa-ip-0.6/b0.01",
         "triviaqa-ip-0.99/b0.01", "rc-diffusiondb/b0.01", "rc-diffusiondb/b0.003"]


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def main():
    cells = sorted("/".join(f.split("/")[-4:-2]) for f in glob.glob(f"{RES}/final_v8/*/b*/timed/ogreedy.json"))
    cells.sort(key=lambda c: (ORDER.index(c) if c in ORDER else len(ORDER), c))
    out = []
    for c in cells:
        src = f"{RES}/final_v8/{c}/timed/ogreedy.json"
        out.append(line(src, f"{RES}/ef2auto_test/default/{c}/timed", []))
        out.append(line(src, f"{RES}/ef2auto_test/auto/{c}/timed", AUTO))
    print("\n".join(out))


if __name__ == "__main__":
    main()
