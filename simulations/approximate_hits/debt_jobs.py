#!/usr/bin/env python3
"""Job lines for testing the debt technique (11-27; online_sim --debt-budget): measured shortfall from audits, the cache gets stricter as
the debt grows and stops (serves nothing for a batch, recalibrates on fresh queries, restarts) when the debt reaches the budget.
Every run uses the current core (11-27: intruder estimate count / p, shrinking balls on inserts, in-place updates, shell reserve).
Commands are rebuilt from the recorded arguments of earlier runs (rerun_cmd.py), so flags match exactly.

  timed      workload drift, seed 0, timed (drift figure): none (per-batch recalibration only) / debt / hold (score alarm, zero risk)
  untimed    the same, seed 1, untimed
  data       data drift (informed updates), SPACEV / TriviaQA Zipf 0.6 at 1%: shell burst and gradual; benign targeted / outside
  steady     steady-state cost: the six final_check cells with the debt technique
  oracle     the drift figure's oracle line (stationary stream of each phase's mix), current core

  python3 simulations/approximate_hits/debt_jobs.py timed|untimed|data|steady > /tmp/mx/debt_<group>.txt
"""
import sys
import subprocess

RES = "simulations/approximate_hits/results"
BUDGET = 60
DRIFT = [("triviaqa-ip-0.6", "shift"), ("rc-diffusiondb", "shift"), ("medrag-ip-100k", "shift"), ("spacev-aker-0.6", "multishift")]


def cmd(src, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets], [])
    return subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()


def line(src, out, sets):
    c = cmd(src, sets + [f"out={out}"])
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def drift(timed):
    out = []
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        hold = f"{RES}/drift_v4_timed/{w}/{st}/A_hold_s0/ogreedy.json"
        extra = [] if timed else ["seed=1", "timing_compose=none", "timing_every=50", "log_served=False"]
        s = "s0" if timed else "s1"
        d = f"{RES}/drift_v5{'_timed' if timed else ''}/{w}/{st}"
        out.append(line(base, f"{d}/none_{s}", extra))
        out.append(line(base, f"{d}/debt_{s}", extra + [f"debt_budget={BUDGET}"]))
        out.append(line(hold, f"{d}/hold_{s}", extra))
    return out


def data():
    sp = f"{RES}/data_shell_new/spacev-aker-0.6/b0.01/none_s0/ogreedy.json"
    trivia = ["prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6", "R=500", "core_ef1=64", "max_ball_k=500"]
    var = {"frozen": None, "none": [], "known_hold": ["reset_on_change=0.001", "alarm_mode=hold"], "debt": [f"debt_budget={BUDGET}"]}
    out = []
    for w, ws in (("triviaqa-ip-0.6", trivia), ("spacev-aker-0.6", [])):
        for sched in ("burst", "gradual"):
            for v, fl in var.items():
                if w == "spacev-aker-0.6" and sched == "burst" and v != "debt":
                    continue                        # SPACEV burst none / frozen / known_hold exist (data_shell_new)
                if sched == "gradual" and v == "known_hold":
                    continue                        # a gradual change has no single large batch to react to
                if v == "frozen":
                    fl = [f"freeze_lambda_at={40000 if sched == 'burst' else 20000}"]
                o = f"{RES}/data_v5/{w}/shell_{sched}/{v}_s0"
                out.append(line(sp, o, ws + [f"schedule={sched}", "data_change=shell"] + fl))
    for kind in ("targeted", "outside"):             # benign changes: the technique should not cost hits
        for v in ("none", "debt"):
            fl = [f"debt_budget={BUDGET}"] if v == "debt" else []
            out.append(line(sp, f"{RES}/data_v5/spacev-aker-0.6/{kind}_burst/{v}_s0", ["schedule=burst", f"data_change={kind}"] + fl))
    return out


def steady():
    cells = [("triviaqa-ip-0.99", "b0.01"), ("rc-diffusiondb", "b0.01"), ("medrag-ip-100k", "b0.001"), ("spacev-aker-0.6", "b0.01"),
             ("spacev-aker-0.6", "b0.1"), ("spacev-aker-0.99", "b0.01")]
    return [line(f"{RES}/final_check/{w}/{b}/ogreedy.json", f"{RES}/final_check_debt/{w}/{b}", [f"debt_budget={BUDGET}"])
            for w, b in cells]


def oracle():
    """the drift figure's oracle line (the same policy on a stationary stream of each phase's mix) with the current core"""
    out = []
    for w, _ in DRIFT:
        for ph in ("A", "B"):
            src = f"{RES}/drift_v4/{w}/oracle/or{ph}_s0/ogreedy.json"
            out.append(line(src, f"{RES}/drift_v5/{w}/oracle/or{ph}_s0", []))
    return out


def flat():
    """11-27 ablation of the rising aim: the debt technique with the calibration target fixed at T (--debt-max-aim = T), so the only
    response is the stop at the budget. Steady-state cells (final_check) and the drift streams (untimed, seed 0)."""
    out = [line(f"{RES}/final_check/{w}/{b}/ogreedy.json", f"{RES}/final_check_debtflat/{w}/{b}",
                [f"debt_budget={BUDGET}", "debt_max_aim=0.9"])
           for w, b in [("triviaqa-ip-0.99", "b0.01"), ("rc-diffusiondb", "b0.01"), ("medrag-ip-100k", "b0.001"),
                        ("spacev-aker-0.6", "b0.01"), ("spacev-aker-0.6", "b0.1"), ("spacev-aker-0.99", "b0.01")]]
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        extra = ["timing_compose=none", "timing_every=50", "log_served=False"]
        out.append(line(base, f"{RES}/drift_v5/{w}/{st}/debtflat_s0", extra + [f"debt_budget={BUDGET}", "debt_max_aim=0.9"]))
    sp = f"{RES}/data_shell_new/spacev-aker-0.6/b0.01/none_s0/ogreedy.json"
    out.append(line(sp, f"{RES}/data_v5/spacev-aker-0.6/shell_burst/debtflat_s0",
                    ["schedule=burst", "data_change=shell", f"debt_budget={BUDGET}", "debt_max_aim=0.9"]))
    return out


def credfull():
    """11-27: the population fix candidates on the drift streams, without and with the debt technique (untimed, seed 0): full credit
    instead of split credit, and age-aware split credit (--og-credit-age); TriviaQA's post-shift adaptation collapses with split
    credit (entries 1,900 -> 727)"""
    out = []
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        for v, fl in (("credfull", ["og_credit_mode=full"]), ("agesplit", ["og_credit_age=True"])):
            extra = ["timing_compose=none", "timing_every=50", "log_served=False"] + fl
            out.append(line(base, f"{RES}/drift_v5/{w}/{st}/{v}_s0", extra))
            out.append(line(base, f"{RES}/drift_v5/{w}/{st}/{v}_debt_s0", extra + [f"debt_budget={BUDGET}"]))
    return out


if __name__ == "__main__":
    g = sys.argv[1]
    lines = {"timed": lambda: drift(True), "untimed": lambda: drift(False), "data": data, "steady": steady, "oracle": oracle,
             "flat": flat, "credfull": credfull}[g]()
    print("\n".join(lines))
