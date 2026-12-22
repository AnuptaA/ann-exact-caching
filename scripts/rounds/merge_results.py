#!/usr/bin/env python3
"""Merge the result folders of one round that two instances wrote under different labels (triviaqa and triviaqa2) into one folder,
for the figure and table code: merge_results.py ROOT/p04-qvcache OUT triviaqa triviaqa2. A step folder present under two labels
is an error: the instances were meant to run different steps."""
import shutil
import sys
from pathlib import Path


def merge(round_dir: Path, labels: list[str], out: Path) -> int:
    seen = {}
    for label in labels:
        for step in sorted((round_dir / label).iterdir()):
            if step.name in seen:
                raise SystemExit(f"{step.name} is in both {seen[step.name]} and {label}")
            seen[step.name] = label
    out.mkdir(parents=True, exist_ok=True)
    for name, label in seen.items():
        src = round_dir / label / name
        dst = out / name
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    return len(seen)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    print(merge(Path(sys.argv[1]), sys.argv[3:], Path(sys.argv[2])), "step folders")
