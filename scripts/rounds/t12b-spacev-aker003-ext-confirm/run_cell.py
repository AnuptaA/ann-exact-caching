"""One step of t12b-spacev-aker003-ext-confirm: copy the cell's Aker tuning folders, confirm the ranked prefix settings on the
full stream until one meets the retention floor, select the best passing run and time it. result.json is written in every
outcome; "passed" false means the list ran out (no timed run). A timed run above the charge limit fails the step."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

CHARGE_LIMIT = 1.01
WORKERS = 8
DRY_MAX_NEW = "RECAL_T12_MAX_NEW"
DRY_TARGET = "RECAL_T12_TARGET"      # dry runs: a lower floor, so the timed step runs


def seed(cell: str, budget: float) -> Path:
    """Copies trace_b<b> and trace_b<b>_pre of the untagged tuning into the tagged folder; existing files stay."""
    src = common.REPO / common.RES / "baselines" / f"aker_tune_{bs.LABELS}" / cell
    dst = common.REPO / bs.aker_tune_dir(10) / cell
    for name in (f"trace_b{budget:g}", f"trace_b{budget:g}_pre"):
        shutil.copytree(src / name, dst / name, dirs_exist_ok=True, copy_function=shutil.copy2)
    return dst / f"trace_b{budget:g}"


def confirm_command(cell: str, budget: float, pool_frac: str, max_new: str, target: str = "") -> str:
    env = (f"RECAL_REPO={common.REPO} RECAL_PY={common.PY} AKER_TUNE_OUT={bs.aker_tune_dir(10)} AKER_POOL_FRAC={pool_frac} "
           f"AKER_PREFIX_REQ={bs.AKER_PREFIX} ")
    cmd = (f"{env}{common.PY} simulations/approximate_hits/aker_real/aker_tune.py {cell}:{budget:g} --workers {WORKERS} --no-pin "
           f"--target {target or format(bs.T0 - bs.AKER_TOL, 'g')} --k 10 --confirm-until-floor --backend-file {bs.backend_file(cell, 10)} "
           f"--backend-target 0.95")
    return cmd + (f" --max-new {max_new}" if max_new else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    folder = seed(a.cell, a.budget)
    pool_frac = (folder / "POOL_FRAC").read_text().strip()
    rc = subprocess.run(confirm_command(a.cell, a.budget, pool_frac, os.environ.get(DRY_MAX_NEW, ""),
                                         os.environ.get(DRY_TARGET, "")), shell=True, cwd=common.REPO).returncode
    if rc != 0:
        raise SystemExit(f"confirm failed with rc {rc}")
    confirm = json.loads((folder / "CONFIRM.json").read_text())
    shutil.copy(folder / "CONFIRM.json", out / "CONFIRM.json")
    result = dict(cell=a.cell, budget=a.budget, floor=confirm["target"], ranked=confirm["ranked"], tried=confirm["tried"],
                  new_runs=confirm["new_runs"], remaining=confirm["remaining"], passed=confirm["passed"])
    if confirm["passed"]:
        chosen = bs.select_aker(a.cell, a.budget, bs.T0, 10)["aker"]
        result["selected"] = chosen
        rc = bs.timed_aker("aker", a.cell, a.budget, bs.T0, 10, out / "aker")
        if rc != 0:
            raise SystemExit(f"timed run failed with rc {rc}")
        check = json.loads((out / "aker" / "bytes_check.json").read_text())
        result["charge_ratio"] = check["ratio"]
        if check["ratio"] > CHARGE_LIMIT:
            (out / "FAILED.json").write_text(json.dumps(result, indent=1))
            raise SystemExit(f"charge {check['ratio']:.4f} x budget above {CHARGE_LIMIT}")
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
