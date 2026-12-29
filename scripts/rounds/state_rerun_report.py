"""Per job: reduced budget, charged bytes and complete state of a state rerun against the original M.
Usage: state_rerun_report.py <round> --dataset D --cell C --budget B --out FILE"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common
import state_rerun


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("rerun_jobs", Path(__file__).parent / a.round / "jobs.py")
    J = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(J)
    rows = []
    for name, original, subtracted in J.meta(a.dataset, a.cell, a.budget):
        row = state_rerun.report_row(common.RUNS / J.RUN / a.dataset / name, a.dataset, original, subtracted)
        if row is None:
            continue
        rows.append(row)
        print(f"{name}: reduced {row['reduced_budget_bytes']:.0f} charged {row['charged_bytes']:.0f} "
              f"state {row['state_bytes']:.0f} sum/M {row['sum_over_original']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(cell=a.cell, budget=a.budget, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
