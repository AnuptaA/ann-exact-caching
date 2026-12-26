"""Per seed: the reduced budget, charged bytes and design-level state of the rerun against the original M."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

spec = importlib.util.spec_from_file_location("pbc8b_jobs", Path(__file__).parent / "jobs.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_db, vec_bytes = J.GEOMETRY[a.dataset]
    m_bytes = a.budget * n_db * vec_bytes
    rnd = J.SOURCES[(a.cell, a.budget)]
    rows = []
    for seed in J.SEEDS:
        name = f"{a.cell}_b{a.budget:g}_s{seed}"
        done = common.RUNS / J.RUN / a.dataset / name / "ogreedy.json"
        if not done.exists() and common.DRY:
            continue
        new = json.loads(done.read_text())
        orig_path = J.source_run(rnd, a.dataset, name)
        orig = json.loads(orig_path.read_text()) if orig_path.exists() else None
        state = J.design_state(new, vec_bytes)
        charged = J.charged_bytes(new)
        rows.append(dict(seed=seed, original_budget_bytes=m_bytes,
                         reduced_budget_bytes=next(e["aux"]["budget_vec"] for e in new["og_log"] if e.get("aux") and "budget_vec" in e["aux"]) * vec_bytes,
                         charged_bytes=charged, state_bytes=state["total"], state_parts=state, sum_bytes=charged + state["total"],
                         sum_over_original=(charged + state["total"]) / m_bytes, over_by_bytes=max(0.0, charged + state["total"] - m_bytes),
                         original_state_bytes=J.design_state(orig, vec_bytes)["total"] if orig else None))
        print(f"seed {seed}: reduced {rows[-1]['reduced_budget_bytes']:.0f} charged {charged:.0f} state {state['total']:.0f} "
              f"sum/M {rows[-1]['sum_over_original']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(cell=a.cell, budget=a.budget, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
