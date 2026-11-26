#!/usr/bin/env python3
"""Drift study (doc 9aw): the continuous-greedy policy (legacy exchange, split credit, audited hits as candidates) under workload
shifts, with and without the score alarm. Prints one job line per run; outputs under results/drift_v3/<workload>/<stream>/.

  variants   base1    no alarm, patch every batch (1K)
             baseE    no alarm, patch every 20K (random candidate / scoring split of the window)
             A_audit  alarm, patch every 1K;  after an alarm every hit is audited for one batch, lambda held, then calibrated
             A_hold   alarm, patch every 1K;  after an alarm nothing is served for one batch, then calibrated
             B_audit  alarm, patch every 20K, reference = 1,000 requests of the window re-scored against the patched cache
             B_hold   the same with the zero-risk response
  oracle     orA / orB  the base1 policy on a stationary stream (the shift stream's phase A or B alone), 20K warm-up

  python3 simulations/approximate_hits/drift_v3_jobs.py > /tmp/mx/drift_v3.txt
"""
import re
import sys
from pathlib import Path

RES = "simulations/approximate_hits/results"
POL = "--og-repop exchange --no-og-marginal --no-og-score-all --og-cand-audits --og-credit-mode split"
DET = "--detect score --drift-queries 1000 --min-ref 1000 --alarm-audit-span 1000"
VARIANTS = {
    "base1": POL,
    "baseE": f"{POL} --og-every 20000",
    "A_audit": f"{POL} {DET} --alarm-audit-rate 1.0 --alarm-mode audit",
    "A_hold": f"{POL} {DET} --alarm-mode hold",
    "B_audit": f"{POL} {DET} --alarm-audit-rate 1.0 --alarm-mode audit --og-every 20000",
    "B_hold": f"{POL} {DET} --alarm-mode hold --og-every 20000",
}
CELLS = [("spacev-aker-0.6", 0.01, "multishift"), ("spacev-aker-0.6", 0.01, "shift"), ("triviaqa-ip-0.6", 0.01, "shift"),
         ("rc-diffusiondb", 0.01, "shift")]
SEEDS = (0, 1)
headline = [l for l in open("/tmp/mx/v2_headline.txt") if l.strip()]


def base_cmd(w, b):
    l = next(x for x in headline if f"/final/{w}/b{b:g}/headline " in x)
    return re.sub(r".*\|\| \{ ", "", l).split(" > ")[0].strip()


def line(w, b, stream, name, extra, seed, stream_arg=None):
    out = f"{RES}/drift_v3/{w}/{stream}/{name}_s{seed}"
    cmd = base_cmd(w, b).replace("--stream trace", f"--stream {stream_arg or stream}")
    cmd = re.sub(r"--out \S+", f"{extra} --out {out}", cmd)
    cmd = re.sub(r"--seed \d+", f"--seed {seed}", cmd)
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ CORE_SEQ_BUILD=1 {cmd} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def main():
    for w, b, stream in CELLS:
        for seed in SEEDS:
            for name, extra in VARIANTS.items():
                print(line(w, b, stream, name, extra, seed))
    done = set()
    for w, b, stream in CELLS:                       # stationary oracles: once per workload
        if w in done:
            continue
        done.add(w)
        for seed in SEEDS:
            for ph, sname in (("A", "shiftA"), ("B", "shiftB")):
                print(line(w, b, "oracle", f"or{ph}", f"{POL} --warmup 20000", seed, stream_arg=sname))


if __name__ == "__main__":
    main()
