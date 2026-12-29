"""Per seed: charged bytes and complete state of the second-pass rerun against the original M."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

HERE = Path(__file__).parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, HERE / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    J = load("u100_jobs", "u100-recal-state-full2/jobs.py")
    R = load("u098_report", "u098-recal-state-full/report.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R.J.RUN = J.RUN
    rows = []
    for seed in J.SEEDS:
        row = R.seed_row(a.dataset, a.cell, a.budget, seed)
        if row is not None:
            rows.append(row)
            print(f"seed {seed}: charged {row['charged_bytes']:.0f} state {row['state_bytes']:.0f} "
                  f"sum/M {row['sum_over_original']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(cell=a.cell, budget=a.budget, rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
