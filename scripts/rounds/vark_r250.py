"""K reruns at R = 250 and max_ball_k = 200 on the final-v6 preset (untimed, seed 0).

Same cells, budgets and k-dependent settings as p09-vark. ef1 is the cell's value at k = 10 (table EF1; equals the cell's tuning file where one exists).
k = 100 uses the backends/<cell>-k100 labels; k = 5 uses the cell's k = 10 labels."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common

DEEP = (250, 200)
EF1 = {"spacev-aker-0.99": 16, "medrag-ip-100k": 32, "triviaqa-ip-0.6": 64}     # the k = 1, 5 and 10 runs of each cell
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")
CELLS = {
    "spacev": [("spacev-aker-0.99", 0.01, (100,))],
    "medrag": [("medrag-ip-100k", 0.001, (100,))],
    "triviaqa": [("triviaqa-ip-0.6", 0.01, (100, 5))],
}


def cells(dataset):
    return [(cell, budget) for cell, budget, _ in CELLS.get(dataset, [])]


def k_sets(k):
    return [f"k={k}", "ball_k_series=True", f"og_admit_all={2 * k}", f"core_ef2={max(2048, 2 * k)}"]


def label_sets(cell, k):
    return [f"backend_file={common.RES}/backends/{cell}-k100/diskann.npz"] if k == 100 else []


def run_name(cell, k, seed=0):
    return f"{cell}_k{k}_s{seed}"


def make_jobs(run):
    def jobs(dataset, cell, budget, threads):
        ks = next(ks for c, _, ks in CELLS[dataset] if c == cell)
        out = []
        for k in ks:
            name = run_name(cell, k)
            sets = common.base_sets(cell, budget, common.RUNS / run / dataset / name, None, threads, seed=0, deep=DEEP,
                                    design_ef1=True)
            sets = [f"core_ef1={EF1[cell]}" if s.startswith("core_ef1=") else s for s in sets]
            out.append((name, [f"preset={common.PRESET_V6}"] + sets + k_sets(k) + label_sets(cell, k)))
        return out
    return jobs


def make_expected(run):
    def expected(dataset, cell, budget):
        ks = next(ks for c, _, ks in CELLS[dataset] if c == cell)
        return [f"{run_name(cell, k)}/{f}" for k in ks for f in FILES]
    return expected
