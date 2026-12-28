"""Move aside the tuning, cold-start state and Aker tuned files of the chosen scaling cells that an earlier round left,
so the scale-cache rounds make their own with DiskANN labels. Nothing is deleted."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import baseline_settings as bs
import common
import scale_cache_common as sc

E01 = sc.load("e01-tune-budgets")


def candidates(cell, budget):
    name = E01.final_variant("spacev")[0]
    yield common.REPO / common.tuning_file(cell, budget, name)
    yield common.REPO / common.state_file(cell, budget, name)
    yield common.REPO / bs.tuned_path("aker", cell, budget, bs.T0, 10)


def job_folders(cell, budget):
    """Run folders of the tuning jobs of a cell; a DONE marker there makes the round skip the job."""
    folder = common.RUNS / "scale-cache-tune" / "spacev"
    return sorted(folder.glob(f"*_{cell}_b{budget:g}_*")) if folder.exists() else []


def full_run_folders(cell, budget):
    """Run folders of the ReCal final runs of a cell (their DONE markers would make a rerun skip them)."""
    folder = common.RUNS / "scale-full-runs" / "spacev"
    return sorted(folder.glob(f"{cell}_b{budget:g}_s*")) if folder.exists() else []


def aker_paths(cell, budget):
    """Tuned setting and tuning folder of Aker and Proximity+ (earlier runs there are capped at 40,000 requests)."""
    yield common.REPO / bs.tuned_path("aker", cell, budget, bs.T0, 10)
    yield common.REPO / bs.calib_dir(cell, budget, 10)


def main(dest: Path, aker_only: bool = False, with_aker_dirs: bool = False, recal_only: bool = False) -> None:
    moved = 0
    for cell, budget in sc.cells("spacev"):
        if aker_only:
            for path in aker_paths(cell, budget):
                if path.exists():
                    target = dest / path.relative_to(common.REPO)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(target))
                    print(f"moved {path.relative_to(common.REPO)}")
                    moved += 1
            continue
        paths = list(candidates(cell, budget))[:2] if recal_only else list(candidates(cell, budget))
        paths += list(aker_paths(cell, budget)) if with_aker_dirs else []
        for path in paths:
            if not path.exists():
                continue
            target = dest / path.relative_to(common.REPO)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
            print(f"moved {path.relative_to(common.REPO)}")
            moved += 1
        for folder in job_folders(cell, budget) + (full_run_folders(cell, budget) if recal_only else []):
            target = dest / "runs" / folder.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(target))
            print(f"moved {folder}")
            moved += 1
    print(f"{moved} files moved to {dest}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--aker-only" in sys.argv, "--all" in sys.argv, "--recal-only" in sys.argv)
