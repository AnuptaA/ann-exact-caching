"""p09-vark (Phase 3): hit rate and recall of hits at k = 1, 5 and 100 (k = 10 is p02-headline) on SPACEV 0.99 (1%), TriviaQA 0.6
(1%) and MedRAG (0.1%), final preset, seeds 0, 1 and 2, DiskANN labels. Every k-dependent setting scales with k as in the reference design's v8/v9
vary-k runs (vary_k_jobs.py, ball-k series): ball menu k x (1, 2, 5, ... 500), admission at 2k, deep list R = max(R at k = 10,
min(500, 5k)), K'max the largest menu size below R, stage-2 search list at least 2k.
k = 1 and 5 reuse the k = 10 DiskANN labels (recall@1/5 >= 0.958 there). k = 100 needs its own labels (backends/<cell>-k100) and
its own tuned core_ef1: round p08-k100prep makes both and must run first."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common

RUN = "p09-vark"
KS = (1, 5, 100)
SEEDS = (0, 1, 2)
MENU = (1, 2, 5, 10, 20, 50, 100, 200, 500)
CELLS = {
    "spacev": [("spacev-aker-0.99", 0.01)],
    "triviaqa": [("triviaqa-ip-0.6", 0.01)],
    "laion": [],
    "medrag": [("medrag-ip-100k", 0.001)],
}
FILES = ("ogreedy.json", "DONE", "job.json", "log.txt")


def _head():
    spec = importlib.util.spec_from_file_location("f02_headline", Path(__file__).parent.parent / "p02-headline" / "jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DEEP = _head().DEEP


def cells(dataset):
    return CELLS[dataset]


def k_sets(k, cell):
    """The k-dependent options of a run (R and K'max replace the k = 10 values of common.base_sets)."""
    r10 = min(common.DEEP_R, common.L[common.family(cell)])
    deep = max(r10, min(500, 5 * k))
    sizes = [m * k for m in MENU if m * k <= 500]
    kmax = max(sizes) if deep >= 500 else max([s for s in sizes if s < deep] or [min(sizes)])
    return [f"k={k}", "ball_k_series=True", f"og_admit_all={2 * k}", f"R={deep}", f"max_ball_k={kmax}",
            f"core_ef2={max(2048, 2 * k)}"]


def label_sets(cell, k):
    return [f"backend_file={common.RES}/backends/{cell}-k100/diskann.npz"] if k == 100 else []


def variant(dataset, k):
    return f"{DEEP.variant(dataset)}_k100" if k == 100 else DEEP.variant(dataset)


def run_name(cell, k, seed):
    return f"{cell}_k{k}_s{seed}"


def jobs(dataset, cell, budget, threads):
    out = []
    for k in KS:
        for seed in SEEDS:
            name = run_name(cell, k, seed)
            sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, threads, seed=seed,
                                    variant=variant(dataset, k))
            out.append((name, ["preset=final"] + sets + k_sets(k, cell) + label_sets(cell, k)))
    return out


def expected(dataset, cell, budget):
    return [f"{run_name(cell, k, s)}/{f}" for k in KS for s in SEEDS for f in FILES]
