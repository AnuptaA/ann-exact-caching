#!/usr/bin/env python3
"""Job lines for the age-aware credit (--og-credit-age, 11-27) as the candidate default, everything downstream of the headline, each
rebuilt from the recorded arguments of the corresponding current-default run (rerun_cmd.py) with --og-credit-age added, so the only
difference is the credit:

  timed    headline cells, timed (latency; the arms of the throughput replays): from results/final/<w>/b<b>/timed
           -> results/final_agesplit/<w>/b<b>/timed
  drift    the four drift streams, timed, seed 0: none (recalibration only) and debt (budget 60): from drift_v4_timed base1_s0
           -> results/drift_v6_timed/<w>/<stream>/{none,debt}_s0; untimed seed 1 -> results/drift_v6/<w>/<stream>/{none,debt}_s1
  oracle   the drift figure's oracle line -> results/drift_v6/<w>/oracle/or{A,B}_s0
  steady   the six final_check cells with the debt technique -> results/final_check_agesplit[_debt]/<w>/<b>
  data     shell burst on SPACEV / TriviaQA Zipf 0.6 at 1%: frozen threshold, recalibration only, debt, known-change hold
           -> results/data_v6/<w>/shell_burst/<variant>_s0

  python3 simulations/approximate_hits/v6_jobs.py timed|drift|oracle|steady|data > /tmp/mx/v6_<group>.txt
"""
import sys
import glob
import subprocess

RES = "simulations/approximate_hits/results"
BUDGET = 60
AGE = ["og_credit_age=True"]
DRIFT = [("triviaqa-ip-0.6", "shift"), ("rc-diffusiondb", "shift"), ("medrag-ip-100k", "shift"), ("spacev-aker-0.6", "multishift")]


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def line(src, out, sets):
    c = cmd(src, AGE + sets + [f"out={out}"])
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def timed():
    out = []
    slow = ["triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"]
    fs = [f for f in glob.glob(f"{RES}/final/*/b*/timed/ogreedy.json") if f.split("/")[-4] != "medrag-ip"]
    fs.sort(key=lambda f: (slow.index(f.split("/")[-4]) if f.split("/")[-4] in slow else 9, f))
    for f in fs:
        w, b = f.split("/")[-4], f.split("/")[-3]
        out.append(line(f, f"{RES}/final_agesplit/{w}/{b}/timed", []))
    return out


def drift():
    out = []
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        for v, fl in (("none", []), ("debt", [f"debt_budget={BUDGET}"])):
            out.append(line(base, f"{RES}/drift_v6_timed/{w}/{st}/{v}_s0", fl))
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        un = ["seed=1", "timing_compose=none", "timing_every=50", "log_served=False"]
        for v, fl in (("none", []), ("debt", [f"debt_budget={BUDGET}"])):
            out.append(line(base, f"{RES}/drift_v6/{w}/{st}/{v}_s1", un + fl))
    return out


def oracle():
    return [line(f"{RES}/drift_v4/{w}/oracle/or{ph}_s0/ogreedy.json", f"{RES}/drift_v6/{w}/oracle/or{ph}_s0", [])
            for w, _ in DRIFT for ph in ("A", "B")]


def steady():
    cells = [("triviaqa-ip-0.99", "b0.01"), ("rc-diffusiondb", "b0.01"), ("medrag-ip-100k", "b0.001"), ("spacev-aker-0.6", "b0.01"),
             ("spacev-aker-0.6", "b0.1"), ("spacev-aker-0.99", "b0.01")]
    out = []
    for w, b in cells:
        src = f"{RES}/final_check/{w}/{b}/ogreedy.json"
        out.append(line(src, f"{RES}/final_check_agesplit/{w}/{b}", []))
        out.append(line(src, f"{RES}/final_check_agesplit_debt/{w}/{b}", [f"debt_budget={BUDGET}"]))
    return out


def data():
    sp = f"{RES}/data_shell_new/spacev-aker-0.6/b0.01/none_s0/ogreedy.json"
    trivia = ["prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6", "R=500", "core_ef1=64", "max_ball_k=500"]
    var = {"frozen": ["freeze_lambda_at=40000"], "none": [], "known_hold": ["reset_on_change=0.001", "alarm_mode=hold"],
           "debt": [f"debt_budget={BUDGET}"],
           "known_hold_debt": ["reset_on_change=0.001", "alarm_mode=hold", f"debt_budget={BUDGET}"]}
    out = []
    for w, ws in (("triviaqa-ip-0.6", trivia), ("spacev-aker-0.6", [])):
        for v, fl in var.items():
            out.append(line(sp, f"{RES}/data_v6/{w}/shell_burst/{v}_s0", ws + ["schedule=burst", "data_change=shell"] + fl))
    return out


def headline_debt(seed):
    """the headline with the age-aware credit AND the debt technique (budget 60): final_agesplit_debt/<w>/b<b>/headline_s<seed>"""
    out = []
    slow = {("triviaqa-ip-0.6", "b0.03"): 0, ("triviaqa-ip-0.6", "b0.1"): 1, ("triviaqa-ip-0.6", "b0.01"): 2,
            ("triviaqa-ip-0.6", "b0.003"): 3, ("triviaqa-ip-0.99", "b0.03"): 4, ("rc-diffusiondb", "b0.003"): 5}
    cells = [(f.split("/")[-4], f.split("/")[-3]) for f in glob.glob(f"{RES}/final/*/b*/headline/ogreedy.json")]
    cells = sorted([c for c in cells if c[0] != "medrag-ip"], key=lambda c: (slow.get(c, 99), c))
    for w, b in cells:
        out.append(line(f"{RES}/final/{w}/{b}/headline/ogreedy.json", f"{RES}/final_agesplit_debt/{w}/{b}/headline_s{seed}",
                        [f"debt_budget={BUDGET}", f"seed={seed}"]))
    return out


def timed_debt():
    """timed headline cells with the age-aware credit and the debt technique -> final_agesplit/<w>/b<b>/timed_debt"""
    out = []
    slow = ["triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"]
    fs = [f for f in glob.glob(f"{RES}/final/*/b*/timed/ogreedy.json") if f.split("/")[-4] != "medrag-ip"]
    fs.sort(key=lambda f: (slow.index(f.split("/")[-4]) if f.split("/")[-4] in slow else 9, f))
    for f in fs:
        w, b = f.split("/")[-4], f.split("/")[-3]
        out.append(line(f, f"{RES}/final_agesplit/{w}/{b}/timed_debt", [f"debt_budget={BUDGET}"]))
    return out


def ablate():
    """ablations of the v6 design (age-aware credit, no debt) on the six final_check cells, seed 0, one switch each; reference:
    final_check_agesplit. -> results/ablate_v6/<variant>/<w>/<b>
      nomini     no mini cache (exact-repeat second tier; final config: 2% of the budget)
      noadmit    misses are not admitted into free memory (only by the utility greedy)
      noshell    no shell sample: its 15% of the budget goes to balls (f = 1); the intruder feature then has no sample (constant)
      k20        every entry holds 20 vectors (no larger balls; continuous greedy only chooses which queries)
      nocal      no recalibration: the hit threshold stays at its warm-up value
      noaudcand  audited hits are not candidates (only misses)"""
    cells = [("triviaqa-ip-0.99", "b0.01"), ("rc-diffusiondb", "b0.01"), ("medrag-ip-100k", "b0.001"), ("spacev-aker-0.6", "b0.01"),
             ("spacev-aker-0.6", "b0.1"), ("spacev-aker-0.99", "b0.01")]
    out = []
    for w, b in cells:
        src = f"{RES}/final_check/{w}/{b}/ogreedy.json"
        import json
        warm = json.load(open(src))["args"]["warmup"]
        var = {"nomini": ["mini_cache_share=0"], "noadmit": ["og_admit_all=0"], "noshell": ["f=1.0"], "k20": ["max_ball_k=20"],
               "nocal": [f"freeze_lambda_at={warm}"], "noaudcand": ["og_cand_audits=False"]}
        for v, fl in var.items():
            out.append(line(src, f"{RES}/ablate_v6/{v}/{w}/{b}", fl))
    return out


if __name__ == "__main__":
    g = sys.argv[1]
    print("\n".join({"timed": timed, "drift": drift, "oracle": oracle, "steady": steady, "data": data,
                     "headline_debt0": lambda: headline_debt(0), "headline_debt1": lambda: headline_debt(1),
                     "timed_debt": timed_debt, "ablate": ablate}[g]()))
