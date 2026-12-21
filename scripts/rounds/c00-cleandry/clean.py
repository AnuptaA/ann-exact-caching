#!/usr/bin/env python3
"""List, and with --delete remove, the outputs that dry runs left in the real results tree.

Only paths matching the allowlist below are touched. Inputs (online, backends, diskann), real run
results and real tunings are never matched.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

DRY_DIR = re.compile(
    r"^(qvcache_det(_diskann|_exact)?_dry\d*(_k\d+)?|(timing_v4|tuning_core)_dry\d*)$")
DRY_BASELINE_DIR = re.compile(r"^(aker_tune_(diskann|exact)_dry\d*(_k\d+)?|tuned_dry\d*)$")
K100_FILE = re.compile(r"_k100\.(npz|json)$")


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def real_k100_done(runs: Path) -> bool:
    return (runs / "f03a-k100prep").exists() and any((runs / "f03a-k100prep").rglob("DONE"))


def find_targets(res: Path, runs: Path) -> list:
    targets = []
    if res.is_dir():
        targets += [p for p in res.iterdir() if p.is_dir() and DRY_DIR.match(p.name)]
    base = res / "baselines"
    if base.is_dir():
        targets += [p for p in base.iterdir() if p.is_dir() and DRY_BASELINE_DIR.match(p.name)]
    if not real_k100_done(runs):
        for folder, prefix in (("timing_v4", "state_b"), ("tuning_core", "b")):
            top = res / folder
            if top.is_dir():
                targets += [p for cell in top.iterdir() if cell.is_dir() for p in cell.iterdir()
                            if p.is_file() and p.name.startswith(prefix) and K100_FILE.search(p.name)]
    return sorted(targets)


def inside(path: Path, res: Path) -> bool:
    return res.resolve() in path.resolve().parents


def report_kept(res: Path, targets: list) -> None:
    gone = {t.resolve() for t in targets}
    for folder in (res, res / "baselines"):
        if folder.is_dir():
            kept = sorted(p.name for p in folder.iterdir() if p.resolve() not in gone)
            print(f"KEEP {folder}: {' '.join(kept)}")
    for folder in ("timing_v4", "tuning_core"):
        top = res / folder
        if top.is_dir():
            n = sum(1 for cell in top.iterdir() if cell.is_dir() for p in cell.iterdir()
                    if p.resolve() not in gone)
            print(f"KEEP {top}: {n} files in cell folders")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=Path("simulations/approximate_hits/results"))
    ap.add_argument("--runs", type=Path, default=Path("/data/runs/final"))
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    targets = find_targets(args.res, args.runs)
    for t in targets:
        if not inside(t, args.res):
            sys.exit(f"refusing {t}: outside {args.res}")
    report_kept(args.res, targets)
    for t in targets:
        print(f"{'REMOVE' if args.delete else 'WOULD REMOVE'} {t} ({size_of(t)} bytes)")
        if args.delete:
            shutil.rmtree(t) if t.is_dir() else t.unlink()
    print(f"{len(targets)} entries {'removed' if args.delete else 'matched'}")


if __name__ == "__main__":
    main()
