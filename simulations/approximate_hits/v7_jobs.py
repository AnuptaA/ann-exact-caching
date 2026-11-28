#!/usr/bin/env python3
"""Job lines for the v7 default (decided 11-27): the v6 design (age-aware credit) with the debt technique ON (budget 60) and the
mini cache OFF (optional, not part of the default). Every line is rebuilt from the recorded arguments of an earlier run
(rerun_cmd.py) with the v7 settings added, so nothing else changes.

Audited-hit candidates (--og-cand-audits): DROPPED from the v7 default (Jialin, 11-27 17:05; v6 ablation neutral, -0.7 to +0.7 points).
The v7 default is therefore the noaudcand variant; audcand (on) is kept as its ablation. Directories: <group root>_noaudcand for the
default, <group root> for the ablation (named before the decision; not renamed so running jobs keep their paths).

Exact-backend groups (own 4-bit shell samples):
  headline <variant> <seed>   the 24 headline cells -> results/final_v7[_noaudcand]/<w>/b<b>/headline_s<seed>
  tsweep <variant> [seed]     six cells x target 0.8 / 0.85 / 0.95 -> results/tsweep_v7[_noaudcand][_s<seed>]/T<T>/<w>/b<b>
                              (seed 0: no _s suffix; the same for ablate)
  data <variant>              shell burst and shell gradual on SPACEV / TriviaQA Zipf 0.6 at 1%: frozen threshold, recalibration only,
                              debt only, known-change hold only (burst), hold + debt (the v7 default for informed updates)
                              -> results/data_v7[_noaudcand]/<w>/shell_<schedule>/<variant>_s<seed>
DiskANN-backed groups (shell samples on DiskANN's in-memory PQ codes, after the PQ check; --pq-f = the balls' share of the budget):
  timed <variant> --pq-f F    the 20 timed cells -> results/final_v7[_noaudcand]/<w>/b<b>/timed
  drift <variant> --pq-f F    the four drift streams, timed seed 0 and untimed seed 1 -> results/drift_v7[_noaudcand](_timed)/...
  oracle <variant> --pq-f F   the drift figure's oracle line -> results/drift_v7[_noaudcand]/<w>/oracle/or{A,B}_s0

  python3 simulations/approximate_hits/v7_jobs.py headline audcand 0 > /tmp/mx/v7_headline_audcand_s0.txt
"""
import argparse
import json
import glob
import subprocess

RES = "simulations/approximate_hits/results"
BUDGET = 60
V7 = ["og_credit_age=True", f"debt_budget={BUDGET}", "mini_cache_share=0"]
NO_DEBT = ["debt_budget=0"]
VARIANT = {"audcand": ["og_cand_audits=True"], "noaudcand": ["og_cand_audits=False"],
           # 11-28 v8 = the v7 default (noaudcand) + the noise-scaled debt budget (variance rule; ref sd 0.163 = the median k = 10 cell's
           # spread of hit retention in the warm-up calibration labels) and no known-change hold (data changes: the debt technique only)
           "v8": ["og_cand_audits=False", "debt_auto=True", "debt_auto_rule=var", "debt_ref_sd=0.163"]}
PQ_DIR = {"spacev-aker-0.6": "backends/spacev10m/diskann", "spacev-aker-0.99": "backends/spacev10m/diskann",
          "triviaqa-ip-0.6": "backends/index_study/aker_tqa/index", "triviaqa-ip-0.99": "backends/index_study/aker_tqa/index",
          "rc-diffusiondb": "backends/rc-diffusiondb/diskann", "medrag-ip-100k": "backends/medrag-ip/diskann"}
TSWEEP_CELLS = [("medrag-ip-100k", "b0.001"), ("spacev-aker-0.6", "b0.01"), ("spacev-aker-0.99", "b0.01"),
                ("rc-diffusiondb", "b0.01"), ("triviaqa-ip-0.99", "b0.01"), ("triviaqa-ip-0.6", "b0.01")]
SLOW = ["triviaqa-ip-0.6", "triviaqa-ip-0.99", "rc-diffusiondb"]          # started first, so the long runs do not finish last
DRIFT = [("triviaqa-ip-0.6", "shift"), ("rc-diffusiondb", "shift"), ("medrag-ip-100k", "shift"), ("spacev-aker-0.6", "multishift")]


def root(name, variant):
    if variant == "v8":
        return f"{RES}/{name.replace('_v7', '_v8')}"
    return f"{RES}/{name}" + ("" if variant == "audcand" else "_noaudcand")


def line(src, out, sets):
    a = ["python3", "simulations/approximate_hits/rerun_cmd.py", src] + sum([["--set", s] for s in sets + [f"out={out}"]], [])
    c = subprocess.run(a, capture_output=True, text=True, check=True).stdout.strip()
    return f"mkdir -p {out} && [ -f {out}/DONE ] || {{ {c} > {out}/log.txt 2>&1 && touch {out}/DONE; }}"


def pq(w, f):
    return ["core_shell_code=pq", f"core_pq_dir={RES}/{PQ_DIR[w]}", f"f={f}"]


def order(cells):
    return sorted(cells, key=lambda c: (SLOW.index(c[0]) if c[0] in SLOW else 9, c))


def headline(variant, seed):
    cells = [(f.split("/")[-4], f.split("/")[-3]) for f in glob.glob(f"{RES}/final/*/b*/headline/ogreedy.json")]
    cells = order([c for c in cells if c[0] != "medrag-ip"])
    return [line(f"{RES}/final/{w}/{b}/headline/ogreedy.json", f"{root('final_v7', variant)}/{w}/{b}/headline_s{seed}",
                 V7 + VARIANT[variant] + [f"seed={seed}"]) for w, b in cells]


def seeded(r, seed):
    """11-28: seed 0 keeps the original group roots; another seed gets its own root (<root>_s<seed>, same layout below it)"""
    return r if seed == 0 else f"{r}_s{seed}"


def tsweep(variant, seed=0):
    return [line(f"{RES}/final/{w}/{b}/headline/ogreedy.json", f"{seeded(root('tsweep_v7', variant), seed)}/T{T}/{w}/{b}",
                 V7 + VARIANT[variant] + [f"target={T}", f"seed={seed}"])
            for w, b in order(TSWEEP_CELLS) for T in ("0.8", "0.85", "0.95")]


def data(variant, seed=0):
    sp = f"{RES}/data_shell_new/spacev-aker-0.6/b0.01/none_s0/ogreedy.json"
    trivia = ["prep=simulations/approximate_hits/results/online/triviaqa-ip-0.6", "R=500", "core_ef1=64", "max_ball_k=500"]
    hold = ["reset_on_change=0.001", "alarm_mode=hold"]
    out = []
    for w, ws in (("triviaqa-ip-0.6", trivia), ("spacev-aker-0.6", [])):
        for sched in ("burst", "gradual"):
            var = {"known_hold_debt": hold, "debt": [], "none": NO_DEBT,
                   "frozen": NO_DEBT + [f"freeze_lambda_at={40000 if sched == 'burst' else 20000}"]}
            if sched == "burst":
                var["known_hold"] = hold + NO_DEBT        # a gradual change has no single large batch to react to
            if variant == "v8":                           # the hold is dropped; none / frozen do not use the debt (v7 runs stand)
                var = {"debt": []}
            for v, fl in var.items():
                out.append(line(sp, f"{root('data_v7', variant)}/{w}/shell_{sched}/{v}_s{seed}",
                                ws + [f"schedule={sched}", "data_change=shell"] + V7 + VARIANT[variant] + fl + [f"seed={seed}"]))
    return out


def timed(variant, f):
    fs = [x for x in glob.glob(f"{RES}/final/*/b*/timed/ogreedy.json") if x.split("/")[-4] != "medrag-ip"]
    cells = order([(x.split("/")[-4], x.split("/")[-3]) for x in fs])
    return [line(f"{RES}/final/{w}/{b}/timed/ogreedy.json", f"{root('final_v7', variant)}/{w}/{b}/timed",
                 V7 + VARIANT[variant] + pq(w, f)) for w, b in cells]


def drift(variant, f):
    out = []
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        out.append(line(base, f"{root('drift_v7_timed', variant)}/{w}/{st}/ours_s0", V7 + VARIANT[variant] + pq(w, f)))
    for w, st in DRIFT:
        base = f"{RES}/drift_v4_timed/{w}/{st}/base1_s0/ogreedy.json"
        un = ["seed=1", "timing_compose=none", "timing_every=50", "log_served=False"]
        out.append(line(base, f"{root('drift_v7', variant)}/{w}/{st}/ours_s1", V7 + VARIANT[variant] + pq(w, f) + un))
    return out


def oracle(variant, f):
    """the drift figure's oracle line (the same policy on a stationary stream of each phase's mix). 11-27: with the drift runs' backend
    (DiskANN answers); the v4 / v6 oracle runs used the exact backend for TriviaQA, LAION and SPACEV (MedRAG: DiskANN), so their line
    was not quite comparable with the drift runs."""
    return [line(f"{RES}/drift_v4/{w}/oracle/or{ph}_s0/ogreedy.json", f"{root('drift_v7', variant)}/{w}/oracle/or{ph}_s0",
                 V7 + VARIANT[variant] + pq(w, f) + [f"backend_file={RES}/backends/{w}/diskann.npz", "backend_target=0.95"])
            for w, _ in DRIFT for ph in ("A", "B")]


def ablate(variant, seed=0):
    """11-28: ablations of the v7 default (one switch each, seed 0) on the six T-sweep cells, exact backend -> results/ablate_v7/<name>/<w>/<b>
      mini      the mini cache on (2% of the budget: the earlier default)
      nodebt    the debt technique off (per-batch recalibration only)
      noadmit   misses not admitted into free memory
      noshell   no shell sample (its reserve goes to balls, f = 1; the intruder feature has no sample)
      k20       every entry holds 20 vectors (no larger balls)
      nocal     no recalibration (the threshold stays at its warm-up value)
    (audited-hit candidates on: final_v7 vs final_v7_noaudcand, 24 cells x 2 seeds)"""
    var = {"mini": ["mini_cache_share=0.02"], "nodebt": NO_DEBT, "noadmit": ["og_admit_all=0"], "noshell": ["f=1.0"],
           "k20": ["max_ball_k=20"], "nocal": None}
    if variant == "v8":
        var.pop("nodebt")                                 # no debt: unchanged from v7
    out = []
    for w, b in order(TSWEEP_CELLS):
        src = f"{RES}/final/{w}/{b}/headline/ogreedy.json"
        warm = json.load(open(src))["args"]["warmup"]
        for name, fl in var.items():
            fl = [f"freeze_lambda_at={warm}"] if fl is None else fl
            out.append(line(src, f"{seeded(root('ablate_v7', variant), seed)}/{name}/{w}/{b}",
                            V7 + VARIANT[variant] + fl + [f"seed={seed}"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["headline", "tsweep", "data", "timed", "drift", "oracle", "ablate"])
    ap.add_argument("variant", choices=list(VARIANT))
    ap.add_argument("seed", nargs="?", type=int, default=0)
    ap.add_argument("--pq-f", type=float, default=None)
    a = ap.parse_args()
    if a.group in ("timed", "drift", "oracle") and a.pq_f is None:
        ap.error("timed / drift need --pq-f (from the PQ check)")
    g = {"headline": lambda: headline(a.variant, a.seed), "tsweep": lambda: tsweep(a.variant, a.seed),
         "data": lambda: data(a.variant, a.seed), "timed": lambda: timed(a.variant, a.pq_f), "drift": lambda: drift(a.variant, a.pq_f),
         "oracle": lambda: oracle(a.variant, a.pq_f), "ablate": lambda: ablate(a.variant, a.seed)}[a.group]
    print("\n".join(g()))


if __name__ == "__main__":
    main()
