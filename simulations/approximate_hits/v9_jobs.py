#!/usr/bin/env python3
"""Job lines for v9 = v8 + the automatic serving search list (decided with Jialin 12-01: --core-ef2 2048 --core-ef2-auto 0.99 instead
of the ef2 tune_core.py chose per cell offline; test 11-30, ef2auto_test/, analyze_ef2auto.py). Every v8 run is rerun from its own
recorded arguments with only that change, into the same layout under the v9 root:

  timed     drift_v8_timed -> drift_v9_timed, pg_v8/*/timed -> pg_v9/*/timed (the v8 final timed runs' v9 versions are the 11-30
            test's auto runs: final_v9/<w>/<b>/timed links to ef2auto_test/auto/<w>/<b>/timed)
  untimed   final_v8 headline_s0/s1, tsweep_v8(_s1), varyk_v8, data_v8, drift_v8 (seed 1, oracle), ablate_v8(_s1), scale_v8, pg_v8
            headline_s1 -> the same paths with v8 -> v9

  python3 simulations/approximate_hits/v9_jobs.py timed|untimed > /tmp/mx/v9_<group>.txt
"""
import sys
import glob
import subprocess

RES = "simulations/approximate_hits/results"
AUTO = ["core_ef2=2048", "core_ef2_auto=0.99", "core_ef2_auto_every=10", "core_ef2_auto_n=200"]
UNTIMED = ["final_v8/*/b*/headline_s*", "tsweep_v8/T*/*/b*", "tsweep_v8_s1/T*/*/b*", "varyk_v8/k*/*/b*/headline_s*",
           "data_v8/*/shell_*/*", "drift_v8/*/*/*", "ablate_v8/*/*/b*", "ablate_v8_s1/*/*/b*", "scale_v8/*/b*/headline_s*",
           "pg_v8/*/b*/headline_s*"]
TIMED = ["drift_v8_timed/*/*/*", "pg_v8/*/b*/timed"]
SLOW = ("triviaqa", "rc-diffusiondb", "n100000000", "n30000000", "b0.1")          # long runs first


def line(src, out):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in AUTO + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def main():
    pats = TIMED if sys.argv[1] == "timed" else UNTIMED
    dirs = sorted({d for p in pats for d in glob.glob(f"{RES}/{p}") if glob.glob(f"{d}/ogreedy.json")})
    dirs.sort(key=lambda d: (-sum(s in d for s in SLOW), d))
    out = []
    for d in dirs:
        rel = d[len(RES) + 1:]
        root, rest = rel.split("/", 1)
        out.append(line(f"{d}/ogreedy.json", f"{RES}/{root.replace('_v8', '_v9')}/{rest}"))
    print("\n".join(out))


if __name__ == "__main__":
    main()
