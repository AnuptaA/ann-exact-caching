#!/usr/bin/env python3
"""List, and with --delete remove, the untagged baseline leftovers of the dry rounds d01..d08 in the real results tree.

c00-cleandry removes the folders that carry a dry tag. The first dry rounds wrote untagged folders, recognised here by content:
- Aker tuning folders (baselines/aker_tune_*/<cell>/trace_b<budget>) without a STAMP.json whose runs all stopped at
  --max-requests <= the dry stream length (a real prefix run stops at 40,000, a real full run has no limit);
- QVCache cell folders (qvcache_det*/<cell>/b<budget>) without a STAMP.json whose stream.npy is at most the dry stream length;
- the tuned-setting files of those cells (baselines/tuned/{aker,qvcache}_<cell>_b<budget>_T*_k*.json) without a stamp.
Stamped folders, real folders and inputs are never matched. A folder mixing dry and real runs is kept and reported.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

DRY_MAX_REQUESTS = 30000
AKER_DIR = re.compile(r"^aker_tune_(diskann|exact)(_k\d+)?$")
QV_DIR = re.compile(r"^qvcache_det(_diskann|_exact)?(_k\d+)?$")
BUDGET_DIR = re.compile(r"^(trace_)?b([0-9.]+)$")
STAMP = "STAMP.json"


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_limits(folder: Path) -> list:
    """max_requests of every run result in the folder (0: no limit)."""
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            args = json.loads(f.read_text()).get("args")
        except ValueError:
            continue
        if isinstance(args, dict) and "max_requests" in args:
            out.append(args["max_requests"] or 0)
    return out


def is_dry_aker(folder: Path, limit: int) -> bool:
    limits = run_limits(folder)
    return bool(limits) and all(0 < x <= limit for x in limits)


def stream_length(folder: Path):
    f = folder / "stream.npy"
    if not f.exists():
        return None
    import numpy as np
    return int(np.load(f, mmap_mode="r").shape[0])


def is_dry_qv(folder: Path, limit: int) -> bool:
    n = stream_length(folder)
    return n is not None and n <= limit


def budget_folders(root: Path, pattern: re.Pattern):
    for cell in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        for b in sorted(p for p in cell.iterdir() if p.is_dir()):
            m = BUDGET_DIR.match(b.name)
            if m:
                yield cell.name, float(m.group(2)), b


def find_targets(res: Path, limit: int = DRY_MAX_REQUESTS):
    """(targets, kept): paths to remove and (path, reason) of untagged folders that are not dry."""
    targets, kept = [], []
    cells = set()
    base = res / "baselines"
    for top in sorted(base.iterdir()) if base.is_dir() else []:
        if top.is_dir() and AKER_DIR.match(top.name):
            for cell, budget, folder in budget_folders(top, AKER_DIR):
                if (folder / STAMP).exists():
                    continue
                if is_dry_aker(folder, limit):
                    targets.append(folder)
                    cells.add(("aker", cell, budget))
                else:
                    kept.append((folder, "untagged, not a dry run"))
    for top in sorted(res.iterdir()) if res.is_dir() else []:
        if top.is_dir() and QV_DIR.match(top.name):
            for cell, budget, folder in budget_folders(top, QV_DIR):
                if (folder / STAMP).exists():
                    continue
                if is_dry_qv(folder, limit):
                    targets.append(folder)
                    cells.add(("qvcache", cell, budget))
                else:
                    kept.append((folder, "untagged, not a dry run"))
    tuned = base / "tuned"
    for f in sorted(tuned.glob("*.json")) if tuned.is_dir() else []:
        m = re.match(r"^(aker|qvcache)_(.+)_b([0-9.]+)_T[0-9.]+_k\d+\.json$", f.name)
        if m and (m.group(1), m.group(2), float(m.group(3))) in cells and "stamp" not in json.loads(f.read_text()):
            targets.append(f)
    return targets, kept


def inside(path: Path, res: Path) -> bool:
    return res.resolve() in path.resolve().parents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, default=Path("simulations/approximate_hits/results"))
    ap.add_argument("--limit", type=int, default=DRY_MAX_REQUESTS, help="longest dry stream (requests)")
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    targets, kept = find_targets(args.res, args.limit)
    for t in targets:
        if not inside(t, args.res):
            sys.exit(f"refusing {t}: outside {args.res}")
    for path, why in kept:
        print(f"KEEP {path} ({why})")
    for t in targets:
        print(f"{'REMOVE' if args.delete else 'WOULD REMOVE'} {t} ({size_of(t)} bytes)")
        if args.delete:
            shutil.rmtree(t) if t.is_dir() else t.unlink()
    print(f"{len(targets)} entries {'removed' if args.delete else 'matched'}")


if __name__ == "__main__":
    main()
