"""r08d-lancepq: the PQ arm of r08b-lancepq (shell samples from a PQ trained with LanceDB's IVF_PQ settings, built by r08c; a 4-byte
id per sample, f 0.99), rerun because the r08a build failed. Final preset, R = 50 and 100 with K'max 50, LanceDB's answers as
labels, full streams, seed 0, six cells."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "r08d-lancepq"
R_VALUES = (50, 100)
MAX_BALL_K = 50
ARMS = {
    "lancepq": ["core_shell_code=pq", "f=0.99"],
}


def _module(rnd):
    spec = importlib.util.spec_from_file_location(rnd.replace("-", "_"), Path(__file__).parent.parent / rnd / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _module("r04-deeplist")
BUILD = _module("r08c-lancepq-build")


def cells(dataset):
    return DEEP.cells(dataset)


def lance_sets(sets, cell):
    out = [s for s in sets if not s.startswith("backend_file=")]
    return out + [f"backend_file={common.RES}/backends/{cell}-lance/lance.npz"]


def jobs(dataset, cell, budget, threads):
    out = []
    for r in R_VALUES:
        for arm, extra in ARMS.items():
            name = f"{cell}_R{r}_{arm}_s0"
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=0,
                                    variant=DEEP.variant(dataset))
            sets = lance_sets(sets, cell) + [f"R={r}", f"max_ball_k={MAX_BALL_K}"] + extra
            if arm == "lancepq":
                sets.append(f"core_pq_dir={BUILD.pq_dir(cell)}")
            out.append((name, ["preset=final"] + sets))
    return out
