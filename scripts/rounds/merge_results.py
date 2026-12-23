#!/usr/bin/env python3
"""Merge the result folders of one round that two instances wrote under different labels (triviaqa and triviaqa2) into one folder,
for the figure and table code: merge_results.py ROOT/p04-qvcache OUT triviaqa triviaqa2. A step folder present under two labels
is an error unless one copy is a placeholder (skip marker) or the step is built on every instance or both copies are identical."""
import json
import shutil
import sys
from pathlib import Path


BUILT_ON_EVERY_INSTANCE = ("build_qvcache",)


def is_placeholder(path: Path) -> bool:
    """A skip-marker folder: no file but '{}' files or a job.json with skipped true."""
    files = [f for f in path.rglob("*") if f.is_file()] if path.is_dir() else [path]
    if not files:
        return False
    for f in files:
        text = f.read_text(errors="replace").strip()
        if text == "{}":
            continue
        try:
            if f.name == "job.json" and json.loads(text).get("skipped") is True:
                continue
        except ValueError:
            pass
        return False
    return True


def same_files(a: Path, b: Path) -> bool:
    files_a = sorted(f.relative_to(a) for f in a.rglob("*") if f.is_file())
    files_b = sorted(f.relative_to(b) for f in b.rglob("*") if f.is_file())
    return files_a == files_b and all((a / f).read_bytes() == (b / f).read_bytes() for f in files_a)


def merge(round_dir: Path, labels: list[str], out: Path) -> int:
    seen = {}
    for label in labels:
        for step in sorted((round_dir / label).iterdir()):
            if step.name in seen:
                old = round_dir / seen[step.name] / step.name
                if is_placeholder(step):
                    continue
                if is_placeholder(old):
                    seen[step.name] = label
                    continue
                if step.name.endswith(BUILT_ON_EVERY_INSTANCE) or (step.is_dir() and same_files(old, step)):
                    continue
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
