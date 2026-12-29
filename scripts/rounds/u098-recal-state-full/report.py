"""Per seed: reduced budget, charged bytes and complete state of the rerun against the original M."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

spec = importlib.util.spec_from_file_location("state_full_jobs", Path(__file__).parent / "jobs.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)


def seed_row(dataset, cell, budget, seed):
    n_db, vec_bytes = J.GEOMETRY[dataset]
    m_bytes = budget * n_db * vec_bytes
    done = common.RUNS / J.RUN / dataset / f"{cell}_b{budget:g}_s{seed}" / "ogreedy.json"
    if not done.exists():
        return None
    run = json.loads(done.read_text())
    name = done.parent.name
    same = J.same_command(J.SOURCES[(cell, budget)], dataset, name, json.loads((done.parent / "job.json").read_text()))
    budget_vec = next(e["aux"]["budget_vec"] for e in run["og_log"] if e.get("aux") and "budget_vec" in e["aux"])
    state = J.complete_state(run, vec_bytes)
    charged = J.charged_bytes(run)
    return dict(seed=seed, original_budget_bytes=m_bytes, state_subtracted_bytes=J.CELL_STATE[(cell, budget)][1], margin_bytes=J.subtracted_bytes(cell, budget) - J.CELL_STATE[(cell, budget)][1],
                reduced_budget_bytes=budget_vec * vec_bytes, charged_bytes=charged, state_bytes=state["total"],
                command_same_as_headline=same,
                state_parts=state, sum_over_original=(charged + state["total"]) / m_bytes,
                over_by_bytes=max(0.0, charged + state["total"] - m_bytes))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for seed in J.SEEDS:
        row = seed_row(a.dataset, a.cell, a.budget, seed)
        if row is None:
            continue
        rows.append(row)
        print(f"seed {seed}: reduced {row['reduced_budget_bytes']:.0f} charged {row['charged_bytes']:.0f} "
              f"state {row['state_bytes']:.0f} sum/M {row['sum_over_original']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(cell=a.cell, budget=a.budget, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
