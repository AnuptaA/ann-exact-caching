#!/usr/bin/env python3
"""Job lines of the candidate workloads' timing experiments (doc 9av), from the registry (workloads.py) and the v6 / final
generators (jobs_v6.py, final_jobs.py):

  --set tune     stage-1 / stage-2 search lists of the cache core per cache size (tune_core.py; CPU only)
  --set quiet    node-cache curve (where the workload has none of its own) and the DiskANN-only arm; needs a quiet machine
                 (run through run_timing_batch2.sh-style suspension)
  --set timing   the timed runs (CPU only, composed: misses charged the measured DiskANN time): ours (final config), and
                 per cache size the best --n-alt settings of Aker and QVCache from the headline, as in jobs_v6 (a
                 headline-best setting does not always meet the target in the timed run, so the plot picks among them)

  python3 simulations/approximate_hits/rc_timing_jobs.py --set timing [--only rc-diffusiondb]
"""
import re
import sys
import argparse
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from simulations.approximate_hits import jobs_v6, timing_jobs                      # noqa: E402
from simulations.approximate_hits.workloads import WORKLOADS, RES                  # noqa: E402

RC = ("rc-diffusiondb",)       # NQ dropped 11-24 (Jialin)
MAXQ = {"rc-nq": 50000}
S = "simulations/approximate_hits"


def of(line):
    m = re.search(r"/(?:timing_v6|tuning_core|final)/(rc-[a-z]+)/", line)
    return m.group(1) if m else None


def tune(only):
    return [l for l in jobs_v6.tune_lines() if (of(l) or "") in only or any(f"--workload {w} " in l for w in only)]


def quiet(only):
    out = []
    for w in only:
        wl = WORKLOADS[w]
        nc = wl.backend_dir / "node_cache.json"
        try:
            wl.node_cache()
        except (KeyError, FileNotFoundError):
            out.append(f"mkdir -p {wl.backend_dir}/logs && [ -f {nc} ] || .venv-ann/bin/python -u {S}/node_cache_curve.py "
                       f"--prep {wl.prep_dir} --stream {wl.stream} --target-recall {wl.target} --wait-quiet 30 --out {nc} "
                       f"> {wl.backend_dir}/logs/node_cache.txt 2>&1")
        arm = RES / "timing_v5" / wl.prep / "backend_s50.json"
        if not arm.exists():
            out += timing_jobs.arm_lines(wl.prep, 50, stream=wl.stream, out_root="timing_v5", state_root="timing_v4")
            continue
        # arm measured earlier for some cache sizes: add the others (equal-memory arm only; merged by rc_merge_arm.py)
        import json
        have = json.loads(arm.read_text())["per_budget"]
        for b in wl.budgets:
            st = RES / "timing_v4" / wl.prep / f"state_b{b:g}.npz"
            if f"{b:g}" in have or not st.exists():
                continue
            js = RES / "timing_v5" / wl.prep / f"backend_s50_b{b:g}.json"
            out.append(f"[ -f {js} ] || .venv-ann/bin/python -u {S}/eval_timing_backend.py --prep {wl.prep_dir} --states {st} "
                       f"--target-recall {timing_jobs.target_of(wl.prep)} --stream {wl.stream} --sample-every 50 --wait-quiet 30 "
                       f"--node-cache auto --out {js} > {RES}/timing_v5/{wl.prep}/logs/backend_s50_b{b:g}.txt 2>&1")
    return out


def timing(only, n_alt):
    out, cp, comp = [], [], []
    for l in jobs_v6.timing_lines():
        w = of(l)
        if w not in only:
            continue
        if "cp -n" in l:
            cp.append(l)
            continue
        m = re.search(r"/timing_v6/(rc-[a-z]+)/([^ ]+)_b([0-9.e-]+)/DONE", l)
        tag, b = m.group(2), m.group(3)
        fam = tag.split("_")[0] if tag.split("_")[0] in ("qvcache", "aker") else "other_" + tag
        comp.append((w, b, fam, l))
    seen = {}
    for w, b, fam, l in comp:
        k = (w, b, fam)
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= n_alt:
            out.append(l.replace(" --out ", f" --max-queries {MAXQ[w]} --out ", 1) if w in MAXQ else l)
    # ours: the final config, timed (final_jobs.py)
    ours = []
    for w in only:
        r = subprocess.run(["python3", f"{S}/final_jobs.py", "timed", w], capture_output=True, text=True, check=True)
        ours += [x for x in r.stdout.splitlines() if x.strip()]
    return cp + ours + out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["tune", "quiet", "timing"], required=True)
    ap.add_argument("--only", nargs="*", default=list(RC))
    ap.add_argument("--n-alt", type=int, default=2)
    a = ap.parse_args()
    lines = {"tune": lambda: tune(a.only), "quiet": lambda: quiet(a.only),
             "timing": lambda: timing(a.only, a.n_alt)}[a.set]()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
