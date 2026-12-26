"""One step of pbc7b-aker-budget-rerun: a cell whose Aker or Proximity+ charge went over 1.01 x budget, rerun with a smaller pool.

kind full: tune, select and time Aker and Proximity+ with the pool scaled down (tuning and tuned files under their own tag).
kind shift: time both on the shift stream at the stored tuned setting with the pool scaled down.
An attempt is accepted when both charges are within the limit; otherwise the pool shrinks again from the observed charge.
Two attempts at most; the step then fails."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import baseline_settings as bs
import common

TARGET = 0.995
ATTEMPTS = 2
MODES = ("aker", "prox")
# Largest charge ratio of the original runs of each cell (one pool serves both modes).
ORIGINAL_RATIO = {
    ("spacev-aker-0.6", 0.1, "full"): 1.0367,
    ("rc-diffusiondb", 0.03, "full"): 1.0203,
    ("triviaqa-ip-0.6", 0.03, "full"): 1.0107,
    ("triviaqa-ip-0.99", 0.03, "full"): 1.0446,
    ("medrag-ip-100k", 0.001, "shift"): 1.1505,
}


def charge_limit() -> float:
    return float(os.environ.get("RECAL_CHARGE_LIMIT", 1.01))


def first_scale(cell: str, budget: float, kind: str) -> float:
    return TARGET / ORIGINAL_RATIO[(cell, budget, kind)]


def next_scale(scale: float, ratios: dict) -> float:
    return scale * TARGET / max(ratios.values())


def accepted(ratios: dict, limit: float) -> bool:
    return max(ratios.values()) <= limit


def step_dir(dataset: str, cell: str, budget: float, kind: str) -> Path:
    tail = "shift_rerun_timed" if kind == "shift" else "rerun_timed"
    return common.RUNS / "pbc7b-aker-budget-rerun" / dataset / f"{cell}_b{budget:g}_{tail}"


def run_stage(cmd: str) -> None:
    import subprocess
    rc = subprocess.run(cmd, shell=True, cwd=common.REPO).returncode
    if rc != 0:
        raise SystemExit(f"stage failed with rc {rc}: {cmd[:300]}")


def link_dry_tuned(cell: str, budget: float) -> None:
    """Dry runs read a dry-tagged tuned dir that no tuning fills; copy the real file there with the dry stamp."""
    dry = common.REPO / bs.tuned_path("aker", cell, budget)
    if dry.exists():
        return
    real = Path(str(dry).replace(f"tuned{bs.dry_tag()}", "tuned"))
    data = json.loads(real.read_text())
    data["stamp"] = bs.baseline_stamp.digest(bs.aker_stamp(cell, budget, 10))
    dry.parent.mkdir(parents=True, exist_ok=True)
    dry.write_text(json.dumps(data, indent=1))


def read_ratio(out: Path) -> float:
    check = json.loads((out / "bytes_check.json").read_text())
    if "ratio" not in check:
        raise SystemExit(f"{out / 'bytes_check.json'}: {check}")
    return check["ratio"]


def run_attempt(dataset, cell, budget, kind, n, scale, work):
    """One attempt under work/; returns {mode: charge ratio}."""
    if kind == "full":
        os.environ["RECAL_AKER_TAG"] = f"_pbc7r{n}"
        os.environ["RECAL_POOL_SCALE"] = f"{scale:.6f}"
        run_stage(bs.aker_tune_cmd(cell, budget))
        bs.select_aker(cell, budget, bs.T0, 10)
        tuned = common.REPO / bs.tuned_path("aker", cell, budget, bs.T0, 10)
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy(tuned, work / "tuned.json")
    elif common.DRY:
        link_dry_tuned(cell, budget)
    ratios = {}
    for mode in MODES:
        out = work / mode / "out"
        shift = dict(stream="shift", timed=True, pool_scale=scale) if kind == "shift" else {}
        rc = bs.timed_aker(mode, cell, budget, bs.T0, 10, out, **shift)
        if rc != 0:
            raise SystemExit(f"{mode} run failed with rc {rc}")
        ratios[mode] = read_ratio(out)
    return ratios


def run(dataset, cell, budget, kind, limit=None):
    limit = charge_limit() if limit is None else limit
    root = step_dir(dataset, cell, budget, kind)
    scale = first_scale(cell, budget, kind)
    history = []
    for n in range(1, ATTEMPTS + 1):
        work = root / f"attempt{n}"
        ratios = run_attempt(dataset, cell, budget, kind, n, scale, work)
        history.append(dict(attempt=n, pool_scale=scale, ratios=ratios))
        print(f"attempt {n}: pool scale {scale:.4f}, charge ratios {ratios}", flush=True)
        if accepted(ratios, limit):
            for mode in MODES:
                shutil.move(str(work / mode), str(root / mode))
            (root / "result.json").write_text(json.dumps(dict(cell=cell, budget=budget, kind=kind, limit=limit, accepted=n,
                                                              history=history), indent=1))
            return 0
        scale = next_scale(scale, ratios)
    (root / "FAILED.json").write_text(json.dumps(dict(cell=cell, budget=budget, kind=kind, limit=limit, history=history), indent=1))
    print(f"FAILED: charge above {limit} x budget after {ATTEMPTS} attempts: {history}", flush=True)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--kind", required=True, choices=("full", "shift"))
    a = ap.parse_args()
    return run(a.dataset, a.cell, a.budget, a.kind)


if __name__ == "__main__":
    sys.exit(main())
