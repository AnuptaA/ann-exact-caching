"""p98zcn-nondet: is a ReCal run reproducible? One MedRAG cell (0.1%, seed 0, final-v6) run twice at the default threads and twice
at core_threads=1, with PYTHONHASHSEED=0 and --fingerprint (per-batch hashes of scores, features, answers, model and entries in the
log, to find where two runs first differ). Untimed. Instance: medrag."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import common
import v6wrap

RUN = "p98zcn-nondet"
_M = v6wrap.load("p02-headline", RUN)
CELL = ("medrag-ip-100k", 0.001)
ARMS = [("def_a", None), ("def_b", None), ("thr1_a", 1), ("thr1_b", 1)]


def cells(dataset):
    return [CELL] if dataset == "medrag" else []


def name_of(cell, budget, arm):
    return f"{cell}_b{budget:g}_{arm}_s0"


def jobs(dataset, cell, budget, threads):
    out = []
    for arm, thr in ARMS:
        name = name_of(cell, budget, arm)
        sets = common.base_sets(cell, budget, common.RUNS / RUN / dataset / name, None, thr or threads, seed=0,
                                variant=_M.DEEP.variant(dataset))
        out.append((name, v6wrap.to_v6(["preset=final"] + sets) + ["fingerprint=True"]))
    return out


def expected(dataset, cell, budget):
    return [str(common.RUNS / RUN / dataset / name_of(cell, budget, arm) / "ogreedy.json") for arm, _ in ARMS]
