"""p99zzs2-v6-spacev-drift-replay: p12-drift on SPACEV Zipf 0.6 under final-v6 (R = 128, max_ball_k = 100). The ReCal drift runs
(none, debt) run again with log_served; Aker, Proximity+ and QVCache are p16f-drift-rerun's, reused, and the closed-loop replay
runs again with them. Timed steps, serial on an idle instance."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import v6rounds

RUN = "p99zzs2-v6-spacev-drift-replay"
OLD_RUN = "p16f-drift-rerun"
P12 = v6rounds.load("p12-drift")


def final_root():
    return Path(os.environ.get("RECAL_FINAL_RUNS", "/data/runs/final"))


def read_final_aker(mod):
    """Aker and Proximity+ drift runs are inputs from the timed-Aker round: a dry run reads the real ones."""
    def phase7_aker(dataset, cell, budget, mode, stream):
        name = f"{cell}_b{budget:g}_{mode}_timed_{stream}"
        return final_root() / v6rounds.common.aker_timed_run(dataset) / dataset / name / "out" / "aker.json"

    mod.phase7_aker = phase7_aker
    mod.R = v6rounds.common.deep_for(v6rounds.CELL)[0]


globals().update(v6rounds.derive("p12-drift", RUN, patch=read_final_aker))
_post = post
_expected = expected


def _old_qv(dataset, cell):
    return final_root() / OLD_RUN / dataset / P12.qv_name(cell, dataset) / "runs" / "qv.json"


def post(dataset, cell, budget, threads):
    qv_name = P12.qv_name(cell, dataset)
    new_qv = v6rounds.common.RUNS / RUN / dataset / qv_name / "runs" / "qv.json"
    steps = []
    for name, command, marker, keep in _post(dataset, cell, budget, threads):
        if name == qv_name:
            continue
        steps.append((name, command.replace(str(new_qv), str(_old_qv(dataset, cell))), marker, keep))
    return steps


def expected(dataset, cell, budget):
    qv_name = P12.qv_name(cell, dataset)
    return [f for f in _expected(dataset, cell, budget) if not f.startswith(f"{qv_name}/")]
