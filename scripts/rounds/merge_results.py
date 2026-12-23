#!/usr/bin/env python3
"""Merge the result folders of one round that several instances wrote under different labels (triviaqa, triviaqa2,
triviaqa-medrag, triviaqa-laion) into one folder, for the figure and table code:
merge_results.py ROOT/p04-qvcache OUT triviaqa2 triviaqa-medrag.
A step folder present under two labels is merged when one copy has no result file (a skipped step or a step that only
has its job record, log and DONE marker) or when the result files of one copy are byte-identical to the same files of the
other; otherwise it is an error: the instances were meant to run different steps."""
import shutil
import sys
from pathlib import Path

BOOKKEEPING = ("DONE", "job.json", "job.skipped.json", "log.txt")


def result_files(path: Path) -> dict[str, bytes]:
    """Files that carry a result: not the run bookkeeping and not a skip marker ('{}')."""
    if not path.is_dir():
        return {path.name: path.read_bytes()}
    found = {}
    for f in sorted(path.rglob("*")):
        if f.is_file() and f.name not in BOOKKEEPING:
            data = f.read_bytes()
            if data.strip() != b"{}":
                found[str(f.relative_to(path))] = data
    return found


def count_files(path: Path) -> int:
    return sum(1 for f in path.rglob("*") if f.is_file()) if path.is_dir() else 1


def preferred(old: Path, new: Path) -> Path | None:
    """The copy to keep of one step found twice, or None when they conflict."""
    old_files, new_files = result_files(old), result_files(new)
    if not new_files:
        return old
    if not old_files:
        return new
    old_in_new = all(new_files.get(name) == data for name, data in old_files.items())
    new_in_old = all(old_files.get(name) == data for name, data in new_files.items())
    if old_in_new and new_in_old:
        return old if count_files(old) >= count_files(new) else new
    if new_in_old:
        return old
    return new if old_in_new else None


def merge(round_dir: Path, labels: list[str], out: Path) -> int:
    seen: dict[str, Path] = {}
    for label in labels:
        for step in sorted((round_dir / label).iterdir()):
            if step.name in seen:
                keep = preferred(seen[step.name], step)
                if keep is None:
                    raise SystemExit(f"{step.name} is in both {seen[step.name].parent.name} and {label} with different results")
                seen[step.name] = keep
            else:
                seen[step.name] = step
    out.mkdir(parents=True, exist_ok=True)
    for name, src in seen.items():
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
