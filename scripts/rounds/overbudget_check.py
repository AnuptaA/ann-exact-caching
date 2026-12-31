"""Over-budget test of state-counted ReCal runs: excess = charged bytes + complete state - M.
Usage: overbudget_check.py RUN DATASET OUT NOMINAL JOB=REDUCED [JOB=REDUCED ...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common
import state_rerun

MARGIN = 0.005


def audit_bound(run: dict, vec_bytes: int) -> int | None:
    """Worst case state: the largest of each working part plus a whole batch of miss vectors."""
    logs = [e for e in run["log"] if e.get("aux_bytes")]
    if not logs:
        return None
    parts = sum(max(e["aux_bytes"].get(k, 0) for e in logs) for k in common.WORKING_STATE)
    return parts + max(e["n"] for e in run["log"]) * vec_bytes


def check_job(run_dir: Path, dataset: str, nominal: float, reduced: float) -> dict | None:
    path = run_dir / "ogreedy.json"
    if not path.exists():
        return None
    n_db, vec_bytes = state_rerun.geometry(dataset, run_dir.name)
    m_bytes = nominal * n_db * vec_bytes
    run = json.loads(path.read_text())
    state = state_rerun.complete_state(run, vec_bytes)
    charged = state_rerun.charged_bytes(run)
    judged = state["total"] > 0
    bound = audit_bound(run, vec_bytes)
    excess = charged + state["total"] - m_bytes if judged else None
    second = None
    if excess is not None and excess > 0:
        second = reduced - (excess + MARGIN * m_bytes) / (n_db * vec_bytes)
    return dict(job=run_dir.name, nominal=nominal, reduced=reduced, charged_bytes=charged, state_bytes=state["total"],
                excess_over_m=None if excess is None else excess / m_bytes, over_budget=bool(excess is not None and excess > 0),
                judged=judged, second_pass_budget=second, audit_bound_state_bytes=bound,
                audit_bound_excess_over_m=None if bound is None else (charged + bound - m_bytes) / m_bytes)


def main() -> int:
    run, dataset, out, nominal = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    rows = []
    for item in sys.argv[5:]:
        job, reduced = item.rsplit("=", 1)
        row = check_job(common.RUNS / run / dataset / job, dataset, nominal, float(reduced))
        if row is None:
            continue
        rows.append(row)
        tag = "OVER" if row["over_budget"] else ("ok" if row["judged"] else "NOT JUDGED")
        print(f"OVERBUDGET {tag} {job}: excess/M {row['excess_over_m']} audit bound excess/M {row['audit_bound_excess_over_m']} "
              f"second pass budget {row['second_pass_budget']}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
