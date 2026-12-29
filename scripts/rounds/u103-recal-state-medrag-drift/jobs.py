"""u103-recal-state-medrag-drift: MedRAG drift arms with the complete state taken out of the budget.

The ReCal arms of p9zzm6-drift-v13 and p9zzm7-drift-extra-v13 as plotted (drift debt and without B, the stationary oracle lines,
multishift debt and hold, unservable), seeds 0-2, with only the budget changed: M minus the arm's largest complete state in the
source run plus a 10% margin. The stream prep steps are the sources' own. Untimed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import state_rerun as sr

RUN = "u103-recal-state-medrag-drift"
SOURCES = ("p9zzm6-drift-v13", "p9zzm7-drift-extra-v13")
STOP_ON_FAILURE = False
SEEDS = (0, 1, 2)
GROWTH = 0.10
# arm -> complete state in the source run (bytes)
STATE = {
    "medrag-ip-100k_drift_debt": 3_925_772,
    "medrag-ip-100k_drift_none": 3_902_740,
    "medrag-ip-100k_oracleA": 1_425_208,
    "medrag-ip-100k_oracleB": 1_073_496,
    "medrag-ip-100k_multishift_debt": 2_991_912,
    "medrag-ip-100k_multishift_hold": 3_664_000,
    "medrag-ip-100k_unservable_ours": 3_895_368,
}
_SRC = [sr.load_source(r) for r in SOURCES]


def cells(dataset):
    return _SRC[0].cells(dataset) if dataset == "medrag" else []


def _reduced(group, budget, dataset):
    return sr.reduced_budget(budget, STATE[group], GROWTH, dataset)


def jobs(dataset, cell, budget, threads):
    out = []
    for src in _SRC:
        if not hasattr(src, "jobs"):
            continue
        for name, sets in src.jobs(dataset, cell, budget, threads):
            if sr.group_of(name) not in STATE:
                continue
            reduced = _reduced(sr.group_of(name), float(sr.get_set(sets, "budget")), dataset)
            for new_name, new_sets in sr.with_seeds(name, sets, SEEDS):
                out.append((new_name, sr.rewrite(new_sets, reduced, RUN, dataset, new_name)))
    return out


def meta(dataset, cell, budget):
    return [(n, budget, STATE[sr.group_of(n)] * (1 + GROWTH)) for n in _names(dataset, cell, budget)]


def _steps(dataset, cell, budget, threads):
    """Source post steps: prep steps unchanged, ReCal runs of the listed arms with the reduced budget, other steps dropped."""
    out = []
    for src in _SRC:
        for name, cmd, expect, rest in src.post(dataset, cell, budget, threads):
            group = sr.group_of(name)
            if name.endswith("_prep"):
                out.append((name, cmd, expect, rest))
            elif group in STATE:
                reduced = _reduced(group, sr.command_budget(cmd), dataset)
                for new_name, new_cmd in sr.with_seeds_step(name, cmd, SEEDS):
                    run_dir = common.RUNS / RUN / dataset / new_name
                    out.append((new_name, sr.rewrite_command(new_cmd, reduced, run_dir), str(run_dir / "ogreedy.json"), rest))
    return out


def _names(dataset, cell, budget):
    return [n for n, _ in jobs(dataset, cell, budget, 1)] + [n for n, _, e, _ in _steps(dataset, cell, budget, 1)
                                                            if e.endswith("ogreedy.json") and not n.endswith("_prep")]


def report_step(dataset, cell, budget):
    out = common.RUNS / RUN / dataset / f"{cell}_b{budget:g}_report" / "report.json"
    cmd = f"{common.PY} scripts/rounds/state_rerun_report.py {RUN} --dataset {dataset} --cell {cell} --budget {budget:g} --out {out}"
    return (f"{cell}_b{budget:g}_report", cmd, str(out), [])


def post(dataset, cell, budget, threads):
    return _steps(dataset, cell, budget, threads) + [report_step(dataset, cell, budget)]


def expected(dataset, cell, budget):
    return [f"{n}/ogreedy.json" for n in _names(dataset, cell, budget)] + [f"{cell}_b{budget:g}_report/report.json"]
